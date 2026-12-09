import os
import time
from typing import Any, Mapping
from urllib.parse import quote_plus

import requests
from loguru import logger

from app.config import config
from app.models.schema import VideoAspect
from app.utils.request_logging import trace_http_call


DEFAULT_BASE_URL = "https://api.dev.runwayml.com"
API_VERSION = "2024-11-06"
DEFAULT_MODEL_ID = "gen4.5"
MIN_DURATION_SECONDS = 2
MAX_DURATION_SECONDS = 10
DEFAULT_POLL_INTERVAL_SECONDS = 5.0
DEFAULT_RUN_TIMEOUT_SECONDS = 1800.0
MAX_POLL_RETRIES = 5
MAX_ERROR_TEXT_LENGTH = 500
RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
ACTIVE_STATUSES = frozenset({"PENDING", "THROTTLED", "RUNNING"})
# gen4.5 文生视频只接受这两个比例；方形画面没有对应规格，必须明确拒绝，
# 否则会静默改变用户要求的画幅。
RATIO_BY_ASPECT = {
    VideoAspect.landscape: "1280:720",
    VideoAspect.portrait: "720:1280",
}


class RunwayError(RuntimeError):
    """确定性的配置、请求或响应错误。"""

    def __init__(self, message: str, task_id: str = ""):
        super().__init__(message)
        self.task_id = task_id


class RunwayUnconfirmedTaskError(RunwayError):
    """远端可能已创建付费任务，但本机无法确认其最终状态。"""


def get_api_key(settings: Mapping[str, Any] | None = None) -> str:
    settings = config.app if settings is None else settings
    configured = str(settings.get("runway_api_key", "") or "").strip()
    return configured or os.getenv("RUNWAYML_API_SECRET", "").strip()


def is_enabled(settings: Mapping[str, Any] | None = None) -> bool:
    return bool(get_api_key(settings))


def _base_url() -> str:
    return str(
        config.app.get("runway_base_url", DEFAULT_BASE_URL) or DEFAULT_BASE_URL
    ).rstrip("/")


def _model_id() -> str:
    return str(
        config.app.get("runway_model", DEFAULT_MODEL_ID) or DEFAULT_MODEL_ID
    ).strip()


def _tls_verify() -> bool:
    value = config.app.get("tls_verify", True)
    if isinstance(value, str):
        return value.strip().lower() not in {"0", "false", "no", "off", ""}
    return bool(value)


def _status_code(response: Any) -> int:
    try:
        return int(getattr(response, "status_code", 200))
    except (TypeError, ValueError):
        return 200


def _redact_secret(value: Any, secret: str) -> str:
    text = str(value or "")
    if secret:
        text = text.replace(secret, "***")
        encoded = quote_plus(secret)
        if encoded != secret:
            text = text.replace(encoded, "***")
    for proxy_url in config.proxy.values():
        proxy_secret = str(proxy_url or "")
        if proxy_secret:
            text = text.replace(proxy_secret, "***")
    return text[:MAX_ERROR_TEXT_LENGTH]


def _response_error(response: Any, api_key: str) -> str:
    try:
        payload = response.json()
    except Exception:
        return f"HTTP {_status_code(response)}"
    if not isinstance(payload, dict):
        return f"HTTP {_status_code(response)}"
    detail = payload.get("error") or payload.get("message") or ""
    return _redact_secret(detail or f"HTTP {_status_code(response)}", api_key)


def _headers(api_key: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {api_key}",
        "X-Runway-Version": API_VERSION,
        "Content-Type": "application/json",
    }


def _clamp_duration(minimum_duration: int) -> int:
    try:
        requested = int(minimum_duration)
    except (TypeError, ValueError, OverflowError) as exc:
        raise RunwayError("Runway clip duration must be a positive integer") from exc
    return min(max(requested, MIN_DURATION_SECONDS), MAX_DURATION_SECONDS)


def generate_video(
    search_term: str,
    minimum_duration: int,
    video_aspect: VideoAspect = VideoAspect.portrait,
) -> tuple[str, str, int]:
    """提交一个 Runway 文生视频任务，返回 (视频地址, 任务 ID, 实际时长)。"""
    api_key = get_api_key()
    if not api_key:
        raise RunwayError("Runway requires an API key")

    term = str(search_term or "").strip()
    if not term:
        # 空提示词会产生无效但已计费的任务，必须在提交前拦截。
        raise RunwayError("Runway prompt must not be empty")

    aspect = VideoAspect(video_aspect)
    ratio = RATIO_BY_ASPECT.get(aspect)
    if ratio is None:
        raise RunwayError(
            "Runway gen4.5 supports only landscape (16:9) and portrait (9:16) clips"
        )

    duration = _clamp_duration(minimum_duration)
    payload = {
        "model": _model_id(),
        "promptText": term[:1000],
        "ratio": ratio,
        "duration": duration,
    }
    base_url = _base_url()
    logger.info(
        f"generating video with Runway: model={payload['model']}, "
        f"term={term!r}, duration={duration}s"
    )

    # 提交接口不做自动重试：超时或 5xx 可能发生在付费任务已经创建之后，
    # 盲目重试会造成重复扣费。
    try:
        response = trace_http_call(
            "POST", requests.post,
            f"{base_url}/v1/text_to_video",
            json=payload,
            headers=_headers(api_key),
            proxies=config.proxy,
            verify=_tls_verify(),
            timeout=(30, 60),
            allow_redirects=False,
        )
    except Exception as exc:
        raise RunwayUnconfirmedTaskError(
            "Runway submission returned no response; a paid task may already exist "
            f"remotely: error={type(exc).__name__}, "
            f"detail={_redact_secret(exc, api_key)}"
        ) from exc

    status_code = _status_code(response)
    if status_code >= 500 or 300 <= status_code < 400:
        raise RunwayUnconfirmedTaskError(
            f"Runway submission returned HTTP {status_code}; a paid task may already "
            "exist remotely and the request was not replayed"
        )
    if not 200 <= status_code < 300:
        raise RunwayError(
            "Runway video generation request rejected: "
            f"HTTP {status_code}, {_response_error(response, api_key)}"
        )
    try:
        body = response.json()
    except Exception as exc:
        raise RunwayUnconfirmedTaskError(
            "Runway submission returned an unreadable response; a paid task may "
            f"already exist remotely: error={type(exc).__name__}"
        ) from exc
    task_id = str(body.get("id") or "").strip() if isinstance(body, dict) else ""
    if not task_id:
        raise RunwayUnconfirmedTaskError(
            "Runway accepted the submission without returning a task id"
        )
    logger.info(f"Runway task created: id={task_id}")

    video_url = _wait_for_output(task_id=task_id, api_key=api_key, base_url=base_url)
    return video_url, task_id, duration


def _wait_for_output(
    *,
    task_id: str,
    api_key: str,
    base_url: str,
    run_timeout: float = DEFAULT_RUN_TIMEOUT_SECONDS,
    poll_interval: float = DEFAULT_POLL_INTERVAL_SECONDS,
) -> str:
    deadline = time.monotonic() + run_timeout
    consecutive_failures = 0
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RunwayUnconfirmedTaskError(
                "Runway task is still running after the configured local wait "
                f"timeout: id={task_id}",
                task_id=task_id,
            )
        phase_timeout = max(min(remaining / 2.0, 30.0), 0.001)
        try:
            response = trace_http_call(
                "GET", requests.get,
                f"{base_url}/v1/tasks/{task_id}",
                headers=_headers(api_key),
                proxies=config.proxy,
                verify=_tls_verify(),
                timeout=(phase_timeout, phase_timeout),
                allow_redirects=False,
            )
            status_code = _status_code(response)
            if status_code in RETRYABLE_STATUS_CODES:
                raise requests.exceptions.HTTPError(f"HTTP {status_code}")
            if not 200 <= status_code < 300:
                raise RunwayUnconfirmedTaskError(
                    "Runway task status is unknown: "
                    f"http_status={status_code}, detail={_response_error(response, api_key)}",
                    task_id=task_id,
                )
            body = response.json()
            if not isinstance(body, dict):
                raise RunwayUnconfirmedTaskError(
                    "Runway task status response is malformed", task_id=task_id
                )
        except RunwayUnconfirmedTaskError:
            raise
        except Exception as exc:
            consecutive_failures += 1
            if consecutive_failures > MAX_POLL_RETRIES:
                raise RunwayUnconfirmedTaskError(
                    "Runway polling failed after retries; the paid task may still be "
                    f"running remotely: id={task_id}, "
                    f"error={type(exc).__name__}",
                    task_id=task_id,
                ) from exc
            logger.warning(
                "Runway polling hit a transient error; retrying the same task: "
                f"id={task_id}, attempt={consecutive_failures}/{MAX_POLL_RETRIES}"
            )
            time.sleep(min(float(consecutive_failures), max(deadline - time.monotonic(), 0)))
            continue

        consecutive_failures = 0
        status = str(body.get("status") or "").strip().upper()
        if status == "SUCCEEDED":
            output = body.get("output")
            video_url = output[0] if isinstance(output, list) and output else None
            if not isinstance(video_url, str) or not video_url.startswith(
                ("http://", "https://")
            ):
                raise RunwayError(
                    f"Runway task succeeded without a downloadable video: id={task_id}",
                    task_id=task_id,
                )
            return video_url
        if status in {"FAILED", "CANCELLED"}:
            raise RunwayError(
                "Runway task did not produce a video: "
                f"id={task_id}, status={status}, "
                f"detail={_redact_secret(body.get('failure') or body.get('failureCode'), api_key)}",
                task_id=task_id,
            )
        if status not in ACTIVE_STATUSES:
            raise RunwayUnconfirmedTaskError(
                f"Runway returned an unknown task status: id={task_id}, status={status!r}",
                task_id=task_id,
            )
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RunwayUnconfirmedTaskError(
                "Runway task is still running after the configured local wait "
                f"timeout: id={task_id}",
                task_id=task_id,
            )
        time.sleep(min(poll_interval, remaining))
