import base64
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import tempfile
from threading import Thread
import time
import unittest
from unittest.mock import patch

from PIL import Image

import api_server
import deploy


class VideoAPITests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.cli = self.root / "sd-cli"
        self.cli.write_text(
            "#!/usr/bin/env python3\n"
            "import pathlib,sys\n"
            "pathlib.Path(sys.argv[sys.argv.index('--output')+1]).write_bytes(b'video fixture')\n",
        )
        self.cli.chmod(0o755)
        environment = patch.dict(os.environ, {
            "MINIMAX_H3_MODEL_DIR": str(self.root / "models"),
            "MINIMAX_H3_RUNTIME_DIR": str(self.root),
            "MINIMAX_H3_SD_CLI": str(self.cli),
            "MINIMAX_H3_PROFILE": "standard", "MINIMAX_H3_BACKEND": "cuda",
        })
        environment.start()
        self.addCleanup(environment.stop)
        for profile in deploy.PROFILES:
            for path in deploy.model_paths(deploy.settings(profile)):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"model fixture")
        self.config = deploy.settings()
        self.api = api_server.VideoAPI(self.config, "http://127.0.0.1:8080", "test-only-token-not-a-secret")
        self.addCleanup(self.api.close)

    def request_body(self, **changes):
        return {
            "model": "MiniMax-H3", "content": [{"type": "text", "text": "A fox walks."}],
            "resolution": "local", "duration": 5, "ratio": "16:9",
            "local": {"width": 640, "height": 384, "profile": "hyperflow", "seed": 42},
            **changes,
        }

    def test_image_http_lifecycle_reference_queue_and_authenticated_png(self):
        for path in deploy.model_paths(deploy.settings("image")):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"fixture")
        buffer = BytesIO()
        Image.new("RGB", (512, 512), "red").save(buffer, format="PNG")
        payload = buffer.getvalue()
        self.cli.write_text(
            "#!/usr/bin/env python3\nimport pathlib,sys\n"
            f"pathlib.Path(sys.argv[sys.argv.index('--output')+1]).write_bytes({payload!r})\n"
        )
        server = ThreadingHTTPServer(("127.0.0.1", 0), api_server.handler(self.api))
        thread = Thread(target=server.serve_forever)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)

        def http(method, route, body=None, authorized=True):
            connection = HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
            headers = {"Content-Type": "application/json"}
            if authorized:
                headers["Authorization"] = f"Bearer {self.api.token}"
            connection.request(method, route, json.dumps(body) if body else None, headers)
            response = connection.getresponse()
            result = response.status, response.getheader("Content-Type"), response.read()
            connection.close()
            return result

        body = {"model": "MiniMax-H3-Image", "prompt": "edit <Picture 1>",
                "references": ["data:image/png;base64," + base64.b64encode(payload).decode()]}
        status, _, data = http("POST", "/local/image_generation", body)
        self.assertEqual(status, 200, data)
        task_id = json.loads(data)["task_id"]
        with self.api.database() as db:
            command = self.api.load(task_id, db)["command"]
        self.assertIn("--ref-image", command)
        self.assertTrue(Path(command[command.index("--ref-image") + 1]).is_file())
        self.assertEqual(self.api.list_tasks({})["total"], 0)
        self.assertEqual(json.loads(http("GET", "/local/tasks")[2])["total"], 1)
        with deploy.generation_lock(self.config):
            self.assertFalse(self.api.run_once())
        self.assertTrue(self.api.run_once())
        result = json.loads(http("GET", f"/local/tasks/{task_id}")[2])["task"]
        self.assertEqual(result["status"], "succeeded")
        self.assertEqual(result["modality"], "image")
        self.assertNotIn("duration", result)
        self.assertEqual(http("GET", f"/local/files/{task_id}"), (200, "image/png", payload))
        self.assertEqual(http("GET", f"/local/files/{task_id}", authorized=False)[0], 401)
        self.assertEqual(http("DELETE", f"/local/tasks/{task_id}")[0], 200)

    def test_image_invalid_fields_and_missing_weights_create_no_tasks(self):
        body = {"model": "MiniMax-H3-Image", "prompt": "fox"}
        for change in ({"width": 511}, {"height": 2049}, {"seed": True}, {"model": "image-01"},
                       {"steps": 20}, {"references": ["https://example.test/image.png"]},
                       {"references": [None] * 17}, {"response_format": "url"}):
            with self.subTest(change=change), self.assertRaises(api_server.APIError):
                self.api.create({**body, **change}, image=True)
        with self.assertRaisesRegex(api_server.APIError, "Missing or empty"):
            self.api.create(body, image=True)
        self.assertEqual(self.api.list_tasks({}, include_images=True)["total"], 0)

    def task(self, body=None):
        task_id = self.api.create(body or self.request_body())["task_id"]
        return task_id

    def set_status(self, task_id, status):
        with self.api.database() as db:
            db.execute("UPDATE tasks SET status=? WHERE id=?", (status, task_id))

    def test_official_create_query_flat_and_audio_output_url(self):
        task_id = self.task()
        queued = self.api.query(task_id)["task"]
        self.assertEqual(queued["status"], "queued")
        self.assertNotIn("content", queued)
        self.assertNotIn("usage", queued)
        self.assertEqual(queued["model"], "MiniMax-H3")
        self.assertEqual(queued["local"]["profile"], "hyperflow")
        self.assertTrue(self.api.run_once())
        result = self.api.query(task_id)["task"]
        self.assertEqual(result["status"], "succeeded")
        self.assertEqual(result["content"]["url"], f"http://127.0.0.1:8080/local/files/{task_id}")
        self.assertEqual(self.api.output(task_id).read_bytes(), b"video fixture")
        flat_id = self.task(self.request_body(response_format="flat"))
        self.assertEqual(self.api.query(flat_id)["id"], flat_id)
        self.assertNotIn("task", self.api.query(flat_id))

    def test_queue_cancel_and_delete_match_official_states(self):
        task_id = self.task()
        self.assertEqual(self.api.delete(task_id), {"task_id": task_id, "action": "cancelled", "status": "cancelled"})
        self.assertFalse(self.api.run_once())
        with self.assertRaisesRegex(api_server.APIError, "cannot"):
            self.api.delete(task_id)
        other_id = self.task()
        self.set_status(other_id, "running")
        with self.assertRaisesRegex(api_server.APIError, "cannot"):
            self.api.delete(other_id)
        self.set_status(other_id, "failed")
        self.assertEqual(self.api.delete(other_id)["action"], "deleted")
        with self.assertRaisesRegex(api_server.APIError, "invalid task_id"):
            self.api.query(other_id)

    def test_queue_waits_for_cli_or_mcp_lock(self):
        task_id = self.task()
        with deploy.generation_lock(self.config):
            self.assertFalse(self.api.run_once())
            self.assertEqual(self.api.query(task_id)["task"]["status"], "queued")
        self.assertTrue(self.api.run_once())
        self.assertEqual(self.api.query(task_id)["task"]["status"], "succeeded")

    def test_list_filters_pagination_and_seven_day_window(self):
        first, second, third = self.task(), self.task(), self.task()
        self.set_status(first, "cancelled")
        self.set_status(second, "failed")
        self.assertEqual(self.api.list_tasks({})["total"], 3)
        result = self.api.list_tasks({"filter.status": ["failed"]})
        self.assertEqual([item["id"] for item in result["items"]], [second])
        self.assertEqual(self.api.list_tasks({"page_size": ["1"]})["total"], 3)
        self.assertEqual(len(self.api.list_tasks({"page_size": ["1"]})["items"]), 1)
        self.assertEqual(self.api.list_tasks({"filter.task_ids": [first, third]})["total"], 2)
        with self.api.database() as db:
            db.execute("UPDATE tasks SET created_at=? WHERE id=?", (int(time.time()) - api_server.WINDOW - 1, first))
        self.assertEqual(self.api.list_tasks({})["total"], 2)
        with self.assertRaisesRegex(api_server.APIError, "invalid task_id"):
            self.api.query(first)
        for parameters in (
            {"page_num": ["0"]}, {"filter.status": ["completed"]}, {"page_size": ["1", "2"]},
            {"filter.task_type": ["generation"]}, {"filter.model": ["MiniMax-H3"]},
        ):
            with self.subTest(parameters=parameters), self.assertRaises(api_server.APIError):
                self.api.list_tasks(parameters)

    def test_invalid_or_unavailable_features_never_become_success(self):
        changes = [
            {"model": "MiniMax-H3-Highspeed"}, {"resolution": "2K"}, {"resolution": "480P"},
            {"duration": 4}, {"generate_audio": False}, {"aigc_watermark": True},
            {"generate_audio": True}, {"aigc_watermark": False},
            {"callback_url": "https://example.test/callback"}, {"extra": {}},
            {"content": [{"type": "video_url", "video_url": {"url": "file:///etc/passwd"}}]},
        ]
        for change in changes:
            with self.subTest(change=change), self.assertRaises(api_server.APIError) as context:
                self.api.create(self.request_body(**change))
            self.assertEqual(context.exception.status, 400)
        for change in ({"duration": True}, {"ratio": "adaptive"}, {"response_format": "invalid"},
                       {"model": "MiniMax-H3", "local": {"backend": "vulkan"}},
                       {"content": [{"type": "text", "text": ""}]}):
            with self.subTest(change=change), self.assertRaises(api_server.APIError):
                self.api.create(self.request_body(**change))
        self.assertEqual(self.api.list_tasks({})["total"], 0)

    def test_first_last_frame_data_uris_map_to_inference_arguments(self):
        buffer = BytesIO()
        Image.new("RGB", (640, 384), "red").save(buffer, format="PNG")
        uri = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
        body = self.request_body(content=[
            {"type": "text", "text": "A moving fox."},
            {"type": "image_url", "image_url": {"url": uri}, "role": "first_frame"},
            {"type": "image_url", "image_url": {"url": uri}, "role": "last_frame"},
        ], ratio="adaptive", local={"profile": "hyperflow"})
        task_id = self.task(body)
        with self.api.database() as db:
            task = self.api.load(task_id, db)
        self.assertIn("--init-img", task["command"])
        self.assertIn("--end-img", task["command"])
        self.assertEqual(task["ratio"], "5:3")
        self.assertEqual(task["frames"], 124)
        for flag in ("--init-img", "--end-img"):
            self.assertTrue(Path(task["command"][task["command"].index(flag) + 1]).is_file())
        self.assertTrue(self.api.run_once())

    def test_invalid_images_and_network_sources_are_rejected(self):
        for uri in (
            "https://127.0.0.1/private.png", "file:///etc/passwd", "mm_file://123",
            "data:image/png;base64,not-an-image", "data:image/png;base64," + base64.b64encode(b"text").decode(),
        ):
            body = self.request_body(content=[
                {"type": "text", "text": "fox"}, {"type": "image_url", "image_url": {"url": uri}},
            ])
            with self.subTest(uri=uri), self.assertRaises(api_server.APIError):
                self.api.create(body)

    def test_official_prompt_length_boundary_is_shared_with_inference(self):
        body = self.request_body(content=[{"type": "text", "text": "x" * 7000}])
        task_id = self.task(body)
        with self.api.database() as db:
            command = self.api.load(task_id, db)["command"]
        self.assertEqual(len(command[command.index("--prompt") + 1]), 7000)
        body["content"][0]["text"] += "x"
        with self.assertRaisesRegex(api_server.APIError, "7000"):
            self.api.create(body)

    def test_no_resolution_downgrade_and_actual_duration_is_reported(self):
        with self.assertRaisesRegex(api_server.APIError, "width"):
            api_server.parse_request(self.request_body(resolution="768P", ratio="21:9", local={"profile": "hyperflow"}))
        widescreen = api_server.parse_request(self.request_body(resolution="768P", local={"profile": "hyperflow"}))
        self.assertEqual((widescreen["width"], widescreen["height"]), (1344, 768))
        request = api_server.parse_request(self.request_body(
            resolution="768P", ratio="4:3", local={"profile": "hyperflow"},
        ))
        self.assertEqual((request["width"], request["height"]), (1024, 768))
        task_id = self.task(self.request_body(duration=15))
        task = self.api.query(task_id)["task"]
        self.assertEqual(task["duration"], 15)
        self.assertEqual(task["local"]["frames"], 345)
        self.assertEqual(task["local"]["actual_duration"], 345 / 24)

    def test_generation_failure_and_restart_reconciliation(self):
        task_id = self.task()
        with patch("api_server.subprocess.run", return_value=subprocess.CompletedProcess([], 2)):
            self.api.run_once()
        result = self.api.query(task_id)["task"]
        self.assertEqual(result["status"], "failed")
        self.assertIn("exit 2", result["error"]["message"])
        other_id = self.task()
        self.set_status(other_id, "running")
        reopened = api_server.VideoAPI(self.config, self.api.base_url, self.api.token)
        reopened.run_once()
        self.assertEqual(reopened.query(other_id)["task"]["status"], "failed")
        self.assertIn("interrupted", reopened.query(other_id)["task"]["error"]["message"])

    def test_queue_limit_and_invalid_task_download(self):
        for _ in range(16):
            self.task()
        with self.assertRaises(api_server.APIError) as context:
            self.task()
        self.assertEqual(context.exception.status, 429)
        with self.assertRaises(api_server.APIError):
            self.api.output("../README.md")

    def test_authenticated_http_lifecycle_and_error_shapes(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), api_server.handler(self.api))
        port = server.server_address[1]
        self.api.base_url = f"http://127.0.0.1:{port}"
        thread = Thread(target=server.serve_forever)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)

        def http(method, path, body=None, authorized=True):
            connection = HTTPConnection("127.0.0.1", port, timeout=5)
            headers = {"Content-Type": "application/json"}
            if authorized:
                headers["Authorization"] = f"Bearer {self.api.token}"
            data = json.dumps(body) if body is not None else None
            connection.request(method, path, data, headers)
            response = connection.getresponse()
            content = response.read()
            status = response.status
            connection.close()
            return status, content

        status, content = http("GET", "/local/capabilities", authorized=False)
        self.assertEqual(status, 401)
        self.assertEqual(json.loads(content)["error"]["http_code"], "401")
        status, content = http("GET", "/local/capabilities")
        self.assertEqual(status, 200)
        capabilities = json.loads(content)
        self.assertNotIn("unsupported", capabilities)
        self.assertNotIn("generate_audio", capabilities["request_fields"])
        self.assertNotIn("callback_url", capabilities["request_fields"])
        self.assertNotIn("POST /v2/h3_context_ir", capabilities["routes"])
        self.assertNotIn("POST /v2/video_regeneration", capabilities["routes"])
        status, content = http("POST", "/v2/video_generation", self.request_body())
        self.assertEqual(status, 200)
        task_id = json.loads(content)["task_id"]
        self.api.run_once()
        result = json.loads(http("GET", f"/v2/query/video_generation/{task_id}")[1])
        self.assertEqual(result["task"]["status"], "succeeded")
        self.assertEqual(http("GET", f"/local/files/{task_id}"), (200, b"video fixture"))
        self.assertEqual(http("GET", f"/local/files/{task_id}", authorized=False)[0], 401)
        self.assertEqual(http("DELETE", f"/v2/video_generation/{task_id}")[0], 200)
        self.assertEqual(http("GET", f"/local/files/{task_id}")[0], 400)
        self.assertEqual(http("POST", "/v2/h3_context_ir", {})[0], 404)
        self.assertEqual(http("POST", "/v2/video_regeneration", {})[0], 404)
        self.assertEqual(http("GET", "/v1/chat/completions")[0], 404)

    def test_http_body_errors_are_json_and_do_not_create_tasks(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), api_server.handler(self.api))
        thread = Thread(target=server.serve_forever)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        for body, extra_headers, expected in (
            ("{", {}, 400),
            ("{}", {"Content-Type": "text/plain"}, 415),
            ("", {"Content-Length": str(api_server.MAX_BODY + 1)}, 413),
            ("{}", {"Transfer-Encoding": "chunked"}, 400),
        ):
            with self.subTest(expected=expected):
                connection = HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
                headers = {"Authorization": f"Bearer {self.api.token}", "Content-Type": "application/json", **extra_headers}
                connection.request("POST", "/v2/video_generation", body, headers)
                response = connection.getresponse()
                self.assertEqual(response.status, expected)
                data = json.loads(response.read())
                self.assertEqual(data["type"], "error")
                self.assertEqual(data["error"]["http_code"], str(expected))
                self.assertTrue(data["request_id"])
                connection.close()
        self.assertEqual(self.api.list_tasks({})["total"], 0)


if __name__ == "__main__":
    unittest.main()
