import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app.config import config
from app.models.schema import VideoAspect
from app.services import runway_video


class TestRunwayVideoService(unittest.TestCase):
    def setUp(self):
        self.original_app = dict(config.app)
        self.original_proxy = dict(config.proxy)
        config.app.update({"runway_api_key": "runway-test-key"})
        config.proxy.clear()

    def tearDown(self):
        config.app.clear()
        config.app.update(self.original_app)
        config.proxy.clear()
        config.proxy.update(self.original_proxy)

    @staticmethod
    def _response(payload, status_code=200):
        return SimpleNamespace(status_code=status_code, json=lambda: payload)

    def test_square_aspect_is_rejected_before_submission(self):
        with patch.object(runway_video.requests, "post") as post:
            with self.assertRaises(runway_video.RunwayError):
                runway_video.generate_video("sunrise", 5, VideoAspect.square)
        post.assert_not_called()

    def test_submission_body_uses_clamped_duration_and_runway_headers(self):
        submitted = self._response({"id": "task-1"})
        status = self._response({"status": "SUCCEEDED", "output": ["https://cdn.example/v.mp4"]})
        with (
            patch.object(runway_video.requests, "post", return_value=submitted) as post,
            patch.object(runway_video.requests, "get", return_value=status),
        ):
            url, task_id, duration = runway_video.generate_video("sunrise", 1, VideoAspect.portrait)

        self.assertEqual((url, task_id, duration), ("https://cdn.example/v.mp4", "task-1", 2))
        _, kwargs = post.call_args
        self.assertEqual(kwargs["json"]["ratio"], "720:1280")
        self.assertEqual(kwargs["json"]["duration"], 2)
        self.assertEqual(kwargs["json"]["promptText"], "sunrise")
        self.assertEqual(kwargs["headers"]["X-Runway-Version"], runway_video.API_VERSION)
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer runway-test-key")

    def test_server_error_on_submit_is_not_replayed(self):
        with patch.object(runway_video.requests, "post", return_value=self._response({}, 503)) as post:
            with self.assertRaises(runway_video.RunwayUnconfirmedTaskError):
                runway_video.generate_video("sunrise", 5, VideoAspect.landscape)
        self.assertEqual(post.call_count, 1)

    def test_failed_task_raises_deterministic_error(self):
        submitted = self._response({"id": "task-2"})
        status = self._response({"status": "FAILED", "failure": "content moderated"})
        with (
            patch.object(runway_video.requests, "post", return_value=submitted),
            patch.object(runway_video.requests, "get", return_value=status),
            patch.object(runway_video.time, "sleep"),
        ):
            with self.assertRaises(runway_video.RunwayError) as ctx:
                runway_video.generate_video("sunrise", 5, VideoAspect.landscape)
        self.assertNotIsInstance(ctx.exception, runway_video.RunwayUnconfirmedTaskError)
        self.assertEqual(ctx.exception.task_id, "task-2")

    def test_unknown_task_status_is_treated_as_unconfirmed(self):
        submitted = self._response({"id": "task-3"})
        status = self._response({"status": "MYSTERY"})
        with (
            patch.object(runway_video.requests, "post", return_value=submitted),
            patch.object(runway_video.requests, "get", return_value=status),
        ):
            with self.assertRaises(runway_video.RunwayUnconfirmedTaskError):
                runway_video.generate_video("sunrise", 5, VideoAspect.landscape)


if __name__ == "__main__":
    unittest.main()
