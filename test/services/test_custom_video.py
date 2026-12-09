from unittest import mock

import pytest
import toml

from app.models.schema import VideoAspect
from app.services import custom_video, material
from app.services.custom_video import CustomVideoEndpoint, CustomVideoError


def _raw(**overrides):
    entry = {
        "name": "demo",
        "base_url": "https://api.example.com/v1/",
        "api_key": "secret",
        "model": "vid-1",
        "format": "openai_compatible",
    }
    entry.update(overrides)
    return entry


def _endpoint():
    return custom_video.parse_endpoints([_raw()])[0]


def _resp(status=200, body=None):
    response = mock.Mock()
    response.status_code = status
    response.json.return_value = body or {}
    return response


def test_parse_endpoints_reads_valid_entries():
    endpoints = custom_video.parse_endpoints([_raw(name="openrouter-video")])
    assert endpoints[0].name == "openrouter-video"
    assert endpoints[0].base_url == "https://api.example.com/v1"
    assert endpoints[0].source_key == "custom:openrouter-video"


def test_parse_endpoints_rejects_unknown_format():
    with pytest.raises(custom_video.CustomVideoConfigError, match="unknown format"):
        custom_video.parse_endpoints([_raw(format="nope")])


def test_parse_endpoints_rejects_missing_field_and_duplicate_name():
    with pytest.raises(custom_video.CustomVideoConfigError, match="api_key"):
        custom_video.parse_endpoints([_raw(api_key="")])
    with pytest.raises(custom_video.CustomVideoConfigError, match="duplicate"):
        custom_video.parse_endpoints([_raw(), _raw()])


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
    rejected = _resp(401, {"error": {"message": "no"}})
    with mock.patch.object(custom_video.requests, "post", return_value=rejected), \
         mock.patch.object(custom_video.requests, "get") as get:
        with pytest.raises(CustomVideoError, match="HTTP 401"):
            custom_video.generate_video(
                _endpoint(), prompt="p", duration=5, aspect_ratio="9:16",
                poll_interval=0.0, timeout=60,
            )
    get.assert_not_called()


def test_config_list_round_trips_through_toml():
    text = toml.dumps({"custom_video_endpoints": [_raw()]})
    loaded = toml.loads(text)["custom_video_endpoints"]
    assert custom_video.parse_endpoints(loaded)[0].name == "demo"


def test_custom_source_stops_after_audio_is_covered(tmp_path):
    endpoint = CustomVideoEndpoint(
        name="demo", base_url="https://a", api_key="k", model="m", format="openai_compatible"
    )
    with mock.patch.object(material, "_resolve_custom_endpoint", return_value=endpoint), \
         mock.patch.object(custom_video, "generate_video", return_value="https://cdn/v.mp4") as gen, \
         mock.patch.object(material, "_save_generated_video_with_retry",
                           side_effect=lambda url, d, p: str(tmp_path / "a.mp4")), \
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
