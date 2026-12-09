import time
from dataclasses import dataclass
from typing import Any

import requests
from loguru import logger

FORMAT_OPENAI_COMPATIBLE = "openai_compatible"
SUPPORTED_FORMATS = frozenset({FORMAT_OPENAI_COMPATIBLE})
REQUIRED_FIELDS = ("name", "base_url", "api_key", "model", "format")
TERMINAL_SUCCESS = frozenset({"completed", "succeeded"})
TERMINAL_FAILURE = frozenset({"failed", "error", "cancelled", "canceled", "expired"})


class CustomVideoConfigError(ValueError):
    """Invalid custom video endpoint configuration."""


class CustomVideoError(RuntimeError):
    """Remote generation failure. Carries the remote task id when one exists."""

    def __init__(self, message: str, task_id: str = ""):
        super().__init__(message)
        self.task_id = task_id


@dataclass(frozen=True)
class CustomVideoEndpoint:
    name: str
    base_url: str
    api_key: str
    model: str
    format: str

    @property
    def source_key(self) -> str:
        return f"custom:{self.name}"


def parse_endpoints(raw: Any) -> list[CustomVideoEndpoint]:
    """Validate the raw `custom_video_endpoints` list from config.toml."""
    if not isinstance(raw, list):
        return []
    endpoints: list[CustomVideoEndpoint] = []
    seen: set[str] = set()
    for index, entry in enumerate(raw):
        if not isinstance(entry, dict):
            continue
        values = {key: str(entry.get(key, "") or "").strip() for key in REQUIRED_FIELDS}
        for key in REQUIRED_FIELDS:
            if not values[key]:
                raise CustomVideoConfigError(
                    f"custom video endpoint #{index + 1} is missing {key}"
                )
        if values["format"] not in SUPPORTED_FORMATS:
            raise CustomVideoConfigError(
                f"custom video endpoint {values['name']!r} has unknown format "
                f"{values['format']!r}"
            )
        if values["name"] in seen:
            raise CustomVideoConfigError(
                f"duplicate custom video endpoint name {values['name']!r}"
            )
        seen.add(values["name"])
        endpoints.append(
            CustomVideoEndpoint(
                name=values["name"],
                base_url=values["base_url"].rstrip("/"),
                api_key=values["api_key"],
                model=values["model"],
                format=values["format"],
            )
        )
    return endpoints


def _redact(text: Any, secret: str) -> str:
    value = str(text or "")
    return value.replace(secret, "***") if secret else value


def _error_detail(response: Any, secret: str) -> str:
    fallback = f"HTTP {response.status_code}"
    try:
        payload = response.json()
    except Exception:
        return fallback
    if not isinstance(payload, dict):
        return fallback
    error = payload.get("error")
    if isinstance(error, dict):
        message = error.get("message")
    else:
        message = error or payload.get("message")
    return _redact(message or fallback, secret)[:500]


def _output_url(body: dict) -> str:
    for key in ("url", "video_url"):
        if isinstance(body.get(key), str) and body[key].startswith(("http://", "https://")):
            return body[key]
    for item in body.get("unsigned_urls") or []:
        if isinstance(item, str) and item.startswith(("http://", "https://")):
            return item
    return ""


def generate_video(
    endpoint: CustomVideoEndpoint,
    *,
    prompt: str,
    duration: int,
    aspect_ratio: str,
    poll_interval: float = 5.0,
    timeout: float = 1800.0,
) -> str:
    """Submit one job, poll until finished, and return the output video URL.

    Submission is never retried automatically to avoid double billing.
    """
    headers = {"Authorization": f"Bearer {endpoint.api_key}", "Content-Type": "application/json"}
    videos_url = f"{endpoint.base_url}/videos"
    payload = {
        "model": endpoint.model,
        "prompt": prompt,
        "duration": duration,
        "aspect_ratio": aspect_ratio,
    }
    try:
        response = requests.post(videos_url, json=payload, headers=headers, timeout=(30, 60))
    except requests.RequestException as exc:
        raise CustomVideoError(
            f"submission to {endpoint.name!r} failed; a paid job may already exist: "
            f"{_redact(exc, endpoint.api_key)}"
        ) from exc
    if not 200 <= response.status_code < 300:
        raise CustomVideoError(
            f"{endpoint.name!r} rejected the request: HTTP {response.status_code}, "
            f"{_error_detail(response, endpoint.api_key)}"
        )
    body = response.json()
    job_id = str(body.get("id") or "").strip() if isinstance(body, dict) else ""
    if not job_id:
        raise CustomVideoError(f"{endpoint.name!r} accepted the request without a job id")

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        poll = requests.get(f"{videos_url}/{job_id}", headers=headers, timeout=(30, 60))
        if not 200 <= poll.status_code < 300:
            raise CustomVideoError(f"status check failed: HTTP {poll.status_code}", task_id=job_id)
        status_body = poll.json()
        status = str(status_body.get("status", "")).lower()
        if status in TERMINAL_SUCCESS:
            url = _output_url(status_body)
            if not url:
                raise CustomVideoError("job completed without a video url", task_id=job_id)
            logger.info(f"custom video job completed: endpoint={endpoint.name}, id={job_id}")
            return url
        if status in TERMINAL_FAILURE:
            raise CustomVideoError(
                f"job {status}: {_error_detail(poll, endpoint.api_key)}", task_id=job_id
            )
        time.sleep(poll_interval)
    raise CustomVideoError("job still running after the local wait timeout", task_id=job_id)
