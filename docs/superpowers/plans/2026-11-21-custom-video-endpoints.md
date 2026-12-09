# Custom Video Endpoints Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let users register their own OpenAI-compatible video-generation endpoints and select them as a video source, one script segment per generated clip.

**Architecture:** A new `app/services/custom_video.py` holds the endpoint model, parsing/validation, and the OpenAI-compatible client (submit, poll, return output URL). `app/config/config.py` loads and saves a top-level `custom_video_endpoints` list. `app/services/material.py` gets a `custom:<name>` branch that mirrors the existing on-demand ofox/muapi loops and stops submitting paid jobs once audio is covered. `webui/Main.py` adds one dropdown entry per endpoint, pre-task validation, and a settings editor.

**Tech Stack:** Python, `requests`, `loguru`, `toml`, pytest (existing `test/` layout), Streamlit (WebUI).

**Spec:** `docs/superpowers/specs/2026-11-21-custom-video-endpoints-design.md`

---

### Task 1: Endpoint model, parsing, and validation

**Files:**
- Create: `app/services/custom_video.py`
- Test: `test/services/test_custom_video.py`

- [ ] **Step 1: Write the failing tests**

```python
# test/services/test_custom_video.py
import pytest

from app.services import custom_video


def test_parse_endpoints_reads_valid_entries():
    raw = [
        {
            "name": "openrouter-video",
            "base_url": "https://openrouter.ai/api/v1/",
            "api_key": "k",
            "model": "m",
            "format": "openai_compatible",
        }
    ]
    endpoints = custom_video.parse_endpoints(raw)
    assert len(endpoints) == 1
    assert endpoints[0].name == "openrouter-video"
    assert endpoints[0].base_url == "https://openrouter.ai/api/v1"


def test_parse_endpoints_rejects_unknown_format():
    raw = [{"name": "x", "base_url": "https://a", "api_key": "k", "model": "m", "format": "nope"}]
    with pytest.raises(custom_video.CustomVideoConfigError, match="unknown format"):
        custom_video.parse_endpoints(raw)


def test_parse_endpoints_rejects_missing_field_and_duplicate_name():
    missing = [{"name": "x", "base_url": "https://a", "api_key": "", "model": "m", "format": "openai_compatible"}]
    with pytest.raises(custom_video.CustomVideoConfigError, match="api_key"):
        custom_video.parse_endpoints(missing)

    entry = {"name": "dup", "base_url": "https://a", "api_key": "k", "model": "m", "format": "openai_compatible"}
    with pytest.raises(custom_video.CustomVideoConfigError, match="duplicate"):
        custom_video.parse_endpoints([entry, dict(entry)])
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest test/services/test_custom_video.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app.services.custom_video'`

- [ ] **Step 3: Write minimal implementation**

```python
# app/services/custom_video.py
from dataclasses import dataclass
from typing import Any

FORMAT_OPENAI_COMPATIBLE = "openai_compatible"
SUPPORTED_FORMATS = frozenset({FORMAT_OPENAI_COMPATIBLE})
REQUIRED_FIELDS = ("name", "base_url", "api_key", "model", "format")


class CustomVideoConfigError(ValueError):
    """Invalid custom video endpoint configuration."""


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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest test/services/test_custom_video.py -v`
Expected: PASS (3 tests)

- [ ] **Step 5: Commit**

```bash
git add app/services/custom_video.py test/services/test_custom_video.py
git commit -m "feat: add custom video endpoint model and validation"
```

---

### Task 2: OpenAI-compatible client (submit, poll, output URL)

**Files:**
- Modify: `app/services/custom_video.py`
- Test: `test/services/test_custom_video.py`

Request/response fields follow the OpenAI-style video shape used by `app/services/ofox.py` (`POST {base}/videos`, `GET {base}/videos/{id}`). Confirm against the target provider before release.

- [ ] **Step 1: Write the failing tests**

Append to `test/services/test_custom_video.py`:

```python
from unittest import mock

from app.services.custom_video import CustomVideoEndpoint, CustomVideoError


def _endpoint():
    return CustomVideoEndpoint(
        name="demo", base_url="https://api.example.com/v1", api_key="secret",
        model="vid-1", format="openai_compatible",
    )


def _resp(status=200, body=None):
    response = mock.Mock()
    response.status_code = status
    response.json.return_value = body or {}
    return response


def test_generate_video_submits_polls_and_returns_url():
    submit = _resp(200, {"id": "job1", "status": "queued"})
    poll = _resp(200, {"id": "job1", "status": "completed", "url": "https://cdn/v.mp4"})
    with mock.patch.object(custom_video.requests, "post", return_value=submit) as post, \
         mock.patch.object(custom_video.requests, "get", return_value=poll), \
         mock.patch.object(custom_video.time, "sleep"):
        url = custom_video.generate_video(
            _endpoint(), prompt="a sunrise", duration=5, aspect_ratio="9:16",
            poll_interval=0.0, timeout=60,
        )
    assert url == "https://cdn/v.mp4"
    assert post.call_args.args[0] == "https://api.example.com/v1/videos"
    assert post.call_args.kwargs["headers"]["Authorization"] == "Bearer secret"
    assert post.call_args.kwargs["json"]["prompt"] == "a sunrise"


def test_generate_video_raises_on_failed_job_and_redacts_key():
    submit = _resp(200, {"id": "job2", "status": "queued"})
    poll = _resp(200, {"id": "job2", "status": "failed", "error": {"message": "bad secret"}})
    with mock.patch.object(custom_video.requests, "post", return_value=submit), \
         mock.patch.object(custom_video.requests, "get", return_value=poll), \
         mock.patch.object(custom_video.time, "sleep"):
        with pytest.raises(CustomVideoError) as exc:
            custom_video.generate_video(
                _endpoint(), prompt="p", duration=5, aspect_ratio="9:16",
                poll_interval=0.0, timeout=60,
            )
    assert "secret" not in str(exc.value)
    assert exc.value.task_id == "job2"


def test_generate_video_rejects_submit_error_without_polling():
    with mock.patch.object(custom_video.requests, "post", return_value=_resp(401, {"error": {"message": "no"}})), \
         mock.patch.object(custom_video.requests, "get") as get:
        with pytest.raises(CustomVideoError, match="HTTP 401"):
            custom_video.generate_video(
                _endpoint(), prompt="p", duration=5, aspect_ratio="9:16",
                poll_interval=0.0, timeout=60,
            )
    get.assert_not_called()
```

Also update the import at the top of the file to `from app.services import custom_video` (keep the existing `custom_video` import; the new import line above adds `CustomVideoEndpoint` and `CustomVideoError`).

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest test/services/test_custom_video.py -v`
Expected: FAIL with `ImportError: cannot import name 'CustomVideoError'`

- [ ] **Step 3: Write minimal implementation**

Add these imports at the top of `app/services/custom_video.py`: `import time`, `import requests`, `from loguru import logger`. Then add this code:

```python
import time

import requests
from loguru import logger

TERMINAL_SUCCESS = frozenset({"completed", "succeeded"})
TERMINAL_FAILURE = frozenset({"failed", "error", "cancelled", "canceled", "expired"})


class CustomVideoError(RuntimeError):
    """Remote generation failure. Carries the remote task id when one exists."""

    def __init__(self, message: str, task_id: str = ""):
        super().__init__(message)
        self.task_id = task_id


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
    message = error.get("message") if isinstance(error, dict) else error or payload.get("message")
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
            raise CustomVideoError(
                f"status check failed: HTTP {poll.status_code}", task_id=job_id
            )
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
```

Note: `_error_detail` is called on a poll response with a 2xx status in the failure branch. That is intentional: the failure reason sits in the body, and `_error_detail` handles a body with no `error` key by falling back to the HTTP code.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest test/services/test_custom_video.py -v`
Expected: PASS (6 tests)

- [ ] **Step 5: Commit**

```bash
git add app/services/custom_video.py test/services/test_custom_video.py
git commit -m "feat: add OpenAI-compatible custom video client"
```

---

### Task 3: Load and save the endpoint list in config

**Files:**
- Modify: `app/config/config.py` (`save_config` near line 613; the `_cfg`/`app` block near line 670)
- Modify: `config.example.toml`
- Test: `test/services/test_custom_video.py`

- [ ] **Step 1: Write the failing test**

Append to `test/services/test_custom_video.py`:

```python
def test_config_list_round_trips_through_toml(tmp_path):
    import toml

    raw = [{"name": "a", "base_url": "https://x", "api_key": "k", "model": "m", "format": "openai_compatible"}]
    text = toml.dumps({"custom_video_endpoints": raw})
    loaded = toml.loads(text)["custom_video_endpoints"]
    assert custom_video.parse_endpoints(loaded)[0].name == "a"
```

- [ ] **Step 2: Run test to verify it fails or passes**

Run: `pytest test/services/test_custom_video.py::test_config_list_round_trips_through_toml -v`
Expected: PASS already (confirms the `toml` library handles array-of-tables). This test guards the format; keep it.

- [ ] **Step 3: Wire the list into config**

In `app/config/config.py`, after the `_cfg = load_config()` line (around 670), add:

```python
custom_video_endpoints = _cfg.get("custom_video_endpoints", [])
```

In `save_config()`, after `config_to_save["diagnostics"] = dict(diagnostics)` (around line 624), add:

```python
        config_to_save["custom_video_endpoints"] = list(
            _cfg.get("custom_video_endpoints", [])
        )
```

Writing back from `_cfg` (not the module-level variable) keeps the list in sync with the WebUI editor, which updates `_cfg["custom_video_endpoints"]` and calls `save_config()`.

In `config.example.toml`, add a commented example at the end:

```toml
# Custom video endpoints (OpenAI-compatible video APIs).
# [[custom_video_endpoints]]
# name = "openrouter-video"
# base_url = "https://openrouter.ai/api/v1"
# api_key = ""
# model = "<model-id>"
# format = "openai_compatible"
```

- [ ] **Step 4: Verify config still loads**

Run: `python -c "from app.config import config; print(config.custom_video_endpoints)"`
Expected: prints `[]` with the current config.

- [ ] **Step 5: Commit**

```bash
git add app/config/config.py config.example.toml test/services/test_custom_video.py
git commit -m "feat: load and save custom video endpoints in config"
```

---

### Task 4: `custom:<name>` branch in material.py

**Files:**
- Modify: `app/services/material.py` (dispatch near line 2547; new function after `_download_videos_ofox_on_demand` near line 2973)
- Test: `test/services/test_custom_video.py`

- [ ] **Step 1: Write the failing test**

Append to `test/services/test_custom_video.py`:

```python
from app.services import material


def test_custom_source_stops_after_audio_is_covered(tmp_path):
    endpoint = CustomVideoEndpoint(
        name="demo", base_url="https://a", api_key="k", model="m", format="openai_compatible"
    )
    with mock.patch.object(material, "_resolve_custom_endpoint", return_value=endpoint), \
         mock.patch.object(custom_video, "generate_video", return_value="https://cdn/v.mp4") as gen, \
         mock.patch.object(material, "_save_generated_video_with_retry", side_effect=lambda url, d, p: str(tmp_path / "a.mp4")), \
         mock.patch.object(material, "_persist_material_sources"):
        paths = material._download_videos_custom_on_demand(
            task_id="t1",
            endpoint_name="demo",
            search_terms=["one", "two", "three"],
            video_aspect=VideoAspect.portrait,
            audio_duration=5.0,
            max_clip_duration=5,
            material_directory=str(tmp_path),
        )
    assert gen.call_count == 1
    assert len(paths) == 1
```

Add the import at the top of the file: `from app.models.schema import VideoAspect`.

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest test/services/test_custom_video.py::test_custom_source_stops_after_audio_is_covered -v`
Expected: FAIL with `AttributeError: module 'app.services.material' has no attribute '_download_videos_custom_on_demand'`

- [ ] **Step 3: Implement the branch**

Add `custom_video` to the `from app.services import (...)` block near line 35 in `material.py`.

In `download_videos`, next to the `if source == "ofox":` branch near line 2547, add:

```python
    if source.startswith("custom:"):
        # 与 OFox 相同的按需付费语义：每段提交一个远端任务，覆盖配音时长后停止。
        return _download_videos_custom_on_demand(
            task_id=task_id,
            endpoint_name=source.split(":", 1)[1],
            search_terms=search_terms,
            video_aspect=video_aspect,
            audio_duration=audio_duration,
            max_clip_duration=max_clip_duration,
            material_directory=material_directory,
        )
```

Add this function after `_download_videos_ofox_on_demand`:

```python
def _resolve_custom_endpoint(endpoint_name: str) -> custom_video.CustomVideoEndpoint:
    endpoints = custom_video.parse_endpoints(
        config._cfg.get("custom_video_endpoints", [])
    )
    for endpoint in endpoints:
        if endpoint.name == endpoint_name:
            return endpoint
    raise custom_video.CustomVideoConfigError(
        f"custom video endpoint {endpoint_name!r} is not configured"
    )


def _download_videos_custom_on_demand(
    *,
    task_id: str,
    endpoint_name: str,
    search_terms: List[str],
    video_aspect: VideoAspect,
    audio_duration: float,
    max_clip_duration: int,
    material_directory: str,
) -> List[str]:
    """Generate one clip per segment through a custom endpoint, stopping once audio is covered."""
    video_paths: List[str] = []
    material_sources: list[dict[str, Any]] = []
    required_duration = float(audio_duration)
    if not math.isfinite(required_duration) or required_duration <= 0:
        _persist_material_sources(task_id, material_sources)
        return video_paths

    endpoint = _resolve_custom_endpoint(endpoint_name)
    clip_duration = max(int(max_clip_duration), 1)
    total_duration = 0.0
    for search_term in search_terms:
        term = str(search_term or "").strip()
        if not term:
            continue
        try:
            url = custom_video.generate_video(
                endpoint,
                prompt=term,
                duration=clip_duration,
                aspect_ratio=video_aspect.value,
            )
        except custom_video.CustomVideoError as exc:
            logger.error(f"custom video generation failed: endpoint={endpoint_name}, detail={exc}")
            _persist_material_sources(task_id, material_sources)
            raise

        saved_path = _save_generated_video_with_retry(url, material_directory, "custom")
        if not saved_path:
            _persist_material_sources(task_id, material_sources)
            raise custom_video.CustomVideoError(
                f"generated video could not be downloaded: endpoint={endpoint_name}"
            )
        video_paths.append(saved_path)
        material_sources.append(
            {
                "provider": f"custom:{endpoint_name}",
                "search_term": term,
                "saved_path": saved_path,
            }
        )
        total_duration += clip_duration
        if total_duration >= required_duration:
            break

    logger.success(f"generated {len(video_paths)} custom videos via {endpoint_name}")
    _persist_material_sources(task_id, material_sources)
    return video_paths
```

`_resolve_custom_endpoint` reads the live list from `config._cfg`, so endpoints saved in the WebUI take effect without restarting.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest test/services/test_custom_video.py -v`
Expected: PASS (all tests in the file)

- [ ] **Step 5: Commit**

```bash
git add app/services/material.py test/services/test_custom_video.py
git commit -m "feat: add custom endpoint video source to material pipeline"
```

---

### Task 5: Dropdown entries and pre-task validation in WebUI

**Files:**
- Modify: `webui/Main.py` (video source options near lines 6084-6130; pre-task validation near lines 9252-9400)
- Test: `test/services/test_custom_video.py`

- [ ] **Step 1: Read the existing source selector**

Open `webui/Main.py` lines 6080-6135 and locate `video_source_labels` and the `grouped_selectbox` that builds `video_source_select`. Note how each built-in option value is mapped to a label, and how the selected value is stored into task params.

- [ ] **Step 2: Add one option per endpoint**

Directly after the built-in options are built, append one entry per configured endpoint:

```python
for endpoint in custom_video.parse_endpoints(config._cfg.get("custom_video_endpoints", [])):
    video_source_labels[endpoint.source_key] = f"Custom: {endpoint.name}"
```

Use the same dictionary and value shape as the existing built-in entries. Invalid config should not crash the page, so wrap the parse call in `try/except custom_video.CustomVideoConfigError` and show `st.warning` with the error message.

- [ ] **Step 3: Add pre-task validation**

Where the WebUI validates the selected video source before starting a task, add:

```python
if video_source.startswith("custom:"):
    names = {e.name for e in custom_video.parse_endpoints(config._cfg.get("custom_video_endpoints", []))}
    if video_source.split(":", 1)[1] not in names:
        st.error(f"Custom video endpoint {video_source!r} is not configured.")
        return
```

Use the same error-handling style as the adjacent ofox checks.

- [ ] **Step 4: Add a test for the dropdown and validation**

Append to `test/services/test_custom_video.py`:

```python
def test_custom_source_key_format():
    endpoint = custom_video.parse_endpoints(
        [{"name": "grok", "base_url": "https://a", "api_key": "k", "model": "m", "format": "openai_compatible"}]
    )[0]
    assert endpoint.source_key == "custom:grok"
```

- [ ] **Step 5: Run the tests and the existing ofox WebUI tests**

Run: `pytest test/services/test_custom_video.py test/services/test_webui_ofox.py test/services/test_webui_ofox_placement.py -v`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add webui/Main.py test/services/test_custom_video.py
git commit -m "feat: show custom video endpoints in source dropdown"
```

---

### Task 6: Settings editor in WebUI

**Files:**
- Modify: `webui/Main.py` (settings dialog near lines 3375-3530; the ofox provider branch near line 3723 is the pattern to copy)

- [ ] **Step 1: Read the ofox settings block**

Open `webui/Main.py` lines 3700-3760 to see how the ofox fields are rendered and saved with `config.save_config()`.

- [ ] **Step 2: Add the editor**

Render one row per endpoint with inputs for `name`, `base_url`, `model`, `format` (select box with `openai_compatible`), and a masked `api_key` (`type="password"`). Provide an add and a delete button. On save, write the list back to `config._cfg["custom_video_endpoints"]`, call `parse_endpoints` to validate, and call `config.save_config()`. On validation error show `st.error` and do not save.

- [ ] **Step 3: Verify manually**

Run the WebUI (`python webui/Main.py` or the project's usual launch command), add one endpoint, restart, and confirm it appears in the video source dropdown and in `config.toml` as `[[custom_video_endpoints]]`.

- [ ] **Step 4: Commit**

```bash
git add webui/Main.py
git commit -m "feat: add custom video endpoint settings editor"
```

---

### Task 7: Final verification

- [ ] **Step 1: Run the focused tests**

Run: `pytest test/services/test_custom_video.py test/services/test_webui_ofox.py test/services/test_webui_ofox_placement.py -v`
Expected: all PASS

- [ ] **Step 2: Confirm no regressions in material tests**

Run: `pytest test/services -q -k "material or video"`
Expected: PASS (no new failures compared with `main`)

- [ ] **Step 3: Review the diff**

Run: `git --no-pager diff main --stat`
Expected: only the files listed in this plan are changed. `docker-compose.release.yml` must not appear.

---

## Self-Review Notes

- **Spec coverage:** Configuration (Tasks 1, 3), client (Task 2), material branch (Task 4), dropdown and validation (Task 5), settings editor (Task 6), error handling and tests (Tasks 1-4), docs (Task 3). Google Flow and Grok are out of scope per the spec.
- **Known gaps to resolve during execution:** Task 5 and Task 6 reference WebUI locations that must be read first. The OpenAI-compatible request/response field names are assumptions and must be checked against the chosen provider.
- **Type consistency:** `CustomVideoEndpoint`, `CustomVideoConfigError`, `CustomVideoError`, `parse_endpoints`, `generate_video`, and `source_key` are used consistently across tasks.
