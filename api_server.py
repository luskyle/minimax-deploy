#!/usr/bin/env python3
"""Local CUDA video generation and task management API."""

from __future__ import annotations

import argparse
import base64
import binascii
from contextlib import closing, contextmanager
import fcntl
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
import signal
import sqlite3
import subprocess
import sys
from threading import Event, Lock, Thread
import time
from typing import Any, Generator
from urllib.parse import parse_qs, urlsplit
import uuid
import warnings

from PIL import Image, UnidentifiedImageError

from deploy import MAX_PROMPT_CHARACTERS, GenerationBusyError, Settings, cuda_environment, generation_command, image_generation_command, generation_lock, settings, validate_generation, validate_image_generation

MAX_BODY = 64 * 1024 * 1024
WINDOW = 7 * 86400
STATUSES = ("queued", "running", "succeeded", "failed", "cancelled")
RATIOS = ("21:9", "16:9", "4:3", "1:1", "3:4", "9:16")
REQUEST_FIELDS = ("model", "content", "resolution", "duration", "ratio", "response_format", "local")
CAPABILITIES = {
    "implementation": "local-quantized-FL2VA",
    "backend": "cuda",
    "models": ["MiniMax-H3"],
    "profiles": ["standard", "hyperflow"],
    "routes": [
        "POST /v2/video_generation", "GET /v2/query/video_generation/{task_id}",
        "GET /v2/query/video_generation", "DELETE /v2/video_generation/{task_id}",
        "GET /local/files/{task_id}", "GET /local/capabilities",
    ],
    "request_fields": list(REQUEST_FIELDS),
    "generation_controls": ["profile", "width", "height", "seed", "steps"],
    "inputs": ["text", "image_url:first_frame", "image_url:last_frame"],
    "image_sources": ["data:image/png;base64,...", "data:image/jpeg;base64,...", "data:image/webp;base64,..."],
    "resolutions": ["local", "768P"],
    "duration_seconds": {"minimum": 5, "maximum": 15},
    "image_generation": {
        "model": "MiniMax-H3-Image", "profile": "image", "output": "png",
        "width_height": {"minimum": 512, "maximum": 2048, "multiple": 32},
        "steps": 6, "max_references": 16,
        "routes": ["POST /local/image_generation", "GET /local/tasks", "GET /local/tasks/{task_id}", "DELETE /local/tasks/{task_id}"],
    },
}


class APIError(ValueError):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def integer(value: Any, name: str, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise APIError(f"{name} must be an integer between {minimum} and {maximum}.")
    return value


def frame_count(duration: int) -> int:
    return max(124, min(345, 5 + 17 * round((duration * 24 - 5) / 17)))


def image_bytes(url: Any) -> tuple[bytes, tuple[int, int]]:
    if not isinstance(url, str):
        raise APIError("image_url.url must be a string.")
    match = re.fullmatch(r"data:image/(png|jpeg|jpg|webp);base64,([A-Za-z0-9+/=\r\n]+)", url)
    if not match:
        raise APIError("Images must be PNG/JPEG/WEBP base64 data URIs.")
    try:
        content = base64.b64decode(match[2].replace("\n", "").replace("\r", ""), validate=True)
    except binascii.Error as error:
        raise APIError(f"Invalid image base64: {error}") from error
    if len(content) > 30 * 1024 * 1024:
        raise APIError("Each input image must be no larger than 30 MiB.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(content)) as image:
                width, height = image.size
                if image.format not in ("PNG", "JPEG", "WEBP"):
                    raise APIError("Decoded image must be PNG, JPEG or WEBP.")
                if not 256 <= width <= 5760 or not 256 <= height <= 5760 or not 0.4 <= width / height <= 2.5:
                    raise APIError("Input image dimensions must be 256–5760 and ratio between 0.4 and 2.5.")
                image.verify()
            with Image.open(BytesIO(content)) as image:
                image.load()
                converted = BytesIO()
                image.convert("RGB").save(converted, format="PNG")
                return converted.getvalue(), (width, height)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
        raise APIError(f"Invalid image: {error}") from error


def parse_request(body: Any) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise APIError("Request must be a JSON object.")
    allowed = set(REQUEST_FIELDS)
    if body.keys() - allowed:
        raise APIError(f"Unknown request fields: {sorted(body.keys() - allowed)}")
    for name in ("model", "content", "resolution", "duration"):
        if name not in body:
            raise APIError(f"Missing required field: {name}")
    if body["model"] != "MiniMax-H3":
        raise APIError("model must be MiniMax-H3; select local weights with local.profile.")
    response_format = body.get("response_format", "task")
    if response_format not in ("task", "flat"):
        raise APIError("response_format must be task or flat.")
    duration = integer(body["duration"], "duration", 5, 15)
    local = body.get("local", {})
    if not isinstance(local, dict) or local.keys() - {"profile", "width", "height", "seed", "steps"}:
        raise APIError("local accepts only profile, width, height, seed, steps.")
    profile = local.get("profile")
    if profile is not None and profile not in ("standard", "hyperflow"):
        raise APIError("local.profile must be standard or hyperflow.")
    config = settings(profile)
    content = body["content"]
    if not isinstance(content, list) or not 1 <= len(content) <= 3:
        raise APIError("content must contain one text item and at most one first/last frame each.")
    texts: list[str] = []
    images: dict[str, bytes] = {}
    dimensions: list[tuple[int, int]] = []
    for item in content:
        if not isinstance(item, dict):
            raise APIError("Each content item must be an object.")
        kind = item.get("type")
        if kind == "text":
            if item.keys() - {"type", "text"}:
                raise APIError("text items accept only type and text.")
            prompt = item.get("text")
            if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > MAX_PROMPT_CHARACTERS:
                raise APIError(f"prompt must contain 1–{MAX_PROMPT_CHARACTERS} characters.")
            texts.append(prompt.strip())
        elif kind == "image_url":
            if item.keys() - {"type", "image_url", "role"}:
                raise APIError("image_url item has unknown fields.")
            role = item.get("role", "first_frame")
            if role not in ("first_frame", "last_frame"):
                raise APIError("image_url.role must be first_frame or last_frame.")
            if role in images:
                raise APIError(f"Only one {role} image is allowed.")
            image_url = item.get("image_url")
            if not isinstance(image_url, dict) or set(image_url) != {"url"}:
                raise APIError("image_url must be an object containing only url.")
            image, size = image_bytes(image_url["url"])
            images[role] = image
            dimensions.append(size)
        else:
            raise APIError("content.type must be text or image_url.")
    if len(texts) != 1:
        raise APIError("content must include exactly one non-empty text item.")
    ratio = body.get("ratio", "adaptive")
    if not isinstance(ratio, str) or ratio not in (*RATIOS, "adaptive"):
        raise APIError("Invalid ratio.")
    if not images and ratio == "adaptive":
        raise APIError("Text-to-video requires a concrete ratio.")
    # Image-to-video adapts the canvas to the input.
    if images:
        actual_ratio = dimensions[0][0] / dimensions[0][1]
    else:
        numerator, denominator = ratio.split(":")
        actual_ratio = int(numerator) / int(denominator)
    if len(dimensions) == 2 and abs(dimensions[0][0] / dimensions[0][1] - dimensions[1][0] / dimensions[1][1]) > 0.01:
        raise APIError("First and last frames must have matching aspect ratios.")
    resolution = body["resolution"]
    if resolution not in ("local", "768P"):
        raise APIError("resolution must be local or 768P.")
    if resolution == "768P" and ({"width", "height"} & local.keys()):
        raise APIError("local width/height overrides are only valid with resolution=local.")
    if resolution == "768P":
        width = math.floor(768 * max(1, actual_ratio) / 32) * 32
        height = math.floor(768 * max(1, 1 / actual_ratio) / 32) * 32
    else:
        height = local.get("height", 384)
        integer(height, "local.height", 256, 1344)
        width = local.get("width", round(height * actual_ratio / 32) * 32)
    frames = frame_count(duration)
    steps = local.get("steps", 6 if config.profile == "hyperflow" else 20)
    seed = local.get("seed", -1)
    try:
        validate_generation(width, height, frames, steps, seed, config.profile)
    except ValueError as error:
        raise APIError(str(error)) from error
    return {
        "config": config, "prompt": texts[0], "images": images,
        "width": width, "height": height, "frames": frames, "steps": steps, "seed": seed,
        "resolution": resolution, "duration": duration,
        "ratio": f"{width // math.gcd(width, height)}:{height // math.gcd(width, height)}",
        "response_format": response_format,
    }


def parse_image_request(body: Any) -> dict[str, Any]:
    if not isinstance(body, dict) or body.keys() - {"model", "prompt", "width", "height", "seed", "references", "response_format"}:
        raise APIError("Image request accepts only model, prompt, width, height, seed, references, response_format.")
    if body.get("model") != "MiniMax-H3-Image":
        raise APIError("model must be MiniMax-H3-Image (not the cloud image-01 model).")
    prompt = body.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > MAX_PROMPT_CHARACTERS:
        raise APIError(f"prompt must contain 1–{MAX_PROMPT_CHARACTERS} characters.")
    width, height, seed = body.get("width", 1024), body.get("height", 1024), body.get("seed", -1)
    try:
        validate_image_generation(width, height, seed)
    except ValueError as error:
        raise APIError(str(error)) from error
    refs = body.get("references", [])
    if not isinstance(refs, list) or len(refs) > 16:
        raise APIError("references must be a list of at most 16 PNG/JPEG/WEBP data URIs.")
    response_format = body.get("response_format", "task")
    if response_format not in ("task", "flat"):
        raise APIError("response_format must be task or flat.")
    return {
        "config": settings("image"), "prompt": prompt.strip(), "width": width, "height": height, "seed": seed,
        "images": {f"reference_{index}": image_bytes(url)[0] for index, url in enumerate(refs)},
        "steps": 6, "modality": "image", "response_format": response_format,
    }


class VideoAPI:
    def __init__(self, config: Settings, base_url: str, token: str):
        if len(token) < 16:
            raise APIError("MINIMAX_LOCAL_API_KEY must contain at least 16 characters.")
        self.config, self.base_url, self.token = config, base_url.rstrip("/"), token
        self.directory = config.runtime_dir / "api"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.mutex = Lock()
        self.stop = Event()
        self.worker: Thread | None = None
        with self.database() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS tasks "
                "(id TEXT PRIMARY KEY,status TEXT NOT NULL,created_at INTEGER NOT NULL,"
                "updated_at INTEGER NOT NULL,data TEXT NOT NULL)"
            )

    @contextmanager
    def database(self) -> Generator[sqlite3.Connection, None, None]:
        with self.mutex, closing(sqlite3.connect(self.directory / "tasks.sqlite3", timeout=10)) as db:
            with db:
                db.row_factory = sqlite3.Row
                yield db

    def load(self, task_id: str, db: sqlite3.Connection) -> dict[str, Any]:
        if not re.fullmatch(r"[0-9a-f]{32}", task_id):
            raise APIError("invalid task_id")
        row = db.execute(
            "SELECT * FROM tasks WHERE id=? AND created_at>=?", (task_id, int(time.time()) - WINDOW),
        ).fetchone()
        if row is None:
            raise APIError("invalid task_id")
        data = json.loads(row["data"])
        return {**data, "id": row["id"], "status": row["status"],
                "created_at": row["created_at"], "updated_at": row["updated_at"]}

    def public_task(self, task: dict[str, Any]) -> dict[str, Any]:
        if task.get("modality") == "image":
            result = {key: task[key] for key in ("id", "status", "created_at", "updated_at")}
            result.update(model="MiniMax-H3-Image", modality="image", task_type="generation",
                          local={"profile": "image", "width": task["width"], "height": task["height"], "steps": 6})
            if task["status"] == "succeeded":
                result["content"] = {"url": f"{self.base_url}/local/files/{task['id']}", "mime_type": "image/png"}
            if task["status"] == "failed":
                result["error"] = {"code": "local_generation_failed", "message": task.get("error", "Generation failed.")}
            return result
        result = {name: task[name] for name in (
            "id", "status", "created_at", "updated_at", "resolution", "duration", "ratio",
        )}
        result.update(
            model="MiniMax-H3", task_type="generation", modality="video",
            local={
                "implementation": "quantized-FL2VA", "profile": task["profile"],
                "width": task["width"], "height": task["height"], "frames": task["frames"],
                "fps": 24, "actual_duration": task["frames"] / 24,
            },
        )
        if task["status"] == "succeeded":
            result["content"] = {"url": f"{self.base_url}/local/files/{task['id']}"}
        if task["status"] == "failed":
            result["error"] = {"code": "local_generation_failed", "message": task.get("error", "Generation failed.")}
        return result

    def create(self, body: Any, image: bool = False) -> dict[str, str]:
        request = parse_image_request(body) if image else parse_request(body)
        config = request.pop("config")
        images = request.pop("images")
        if config.runtime_dir != self.config.runtime_dir:
            raise APIError("Runtime configuration changed; restart the API server.")
        task_id = uuid.uuid4().hex
        output = self.directory / task_id / ("output.png" if image else "output.webm")
        extra = []
        for role in images:
            flag = "--ref-image" if image else "--init-img" if role == "first_frame" else "--end-img"
            extra.extend([flag, str(output.parent / f"{role}.png")])
        try:
            command = image_generation_command(
                config, request["prompt"], output, request["width"], request["height"], request["seed"],
            ) + extra if image else generation_command(
                config, request["prompt"], output, request["width"], request["height"],
                request["frames"], request["steps"], request["seed"], extra,
            )
        except ValueError as error:
            raise APIError(str(error)) from error
        now = int(time.time())
        data = {**request, "profile": config.profile, "command": command, "output": str(output)}
        with self.database() as db:
            count = db.execute("SELECT count(*) FROM tasks WHERE status IN ('queued','running')").fetchone()[0]
            if count >= 16:
                raise APIError("Local queue is full; retry after a task completes.", 429)
            output.parent.mkdir()
            try:
                for role, image_data in images.items():
                    (output.parent / f"{role}.png").write_bytes(image_data)
                db.execute("INSERT INTO tasks VALUES (?,?,?,?,?)", (task_id, "queued", now, now, json.dumps(data)))
            except (OSError, sqlite3.Error):
                for image_path in output.parent.iterdir():
                    image_path.unlink()
                output.parent.rmdir()
                raise
        return {"task_id": task_id}

    def query(self, task_id: str) -> dict[str, Any]:
        with self.database() as db:
            task = self.load(task_id, db)
        result = self.public_task(task)
        return {"task": result} if task["response_format"] == "task" else result

    def list_tasks(self, parameters: dict[str, list[str]], include_images: bool = False) -> dict[str, Any]:
        allowed = {"page_num", "page_size", "filter.status", "filter.task_ids"}
        if parameters.keys() - allowed:
            raise APIError("Unknown query parameter.")
        for name, values in parameters.items():
            if name != "filter.task_ids" and len(values) != 1:
                raise APIError(f"Duplicate query parameter: {name}")
        try:
            page = int(parameters.get("page_num", ["1"])[0])
            size = int(parameters.get("page_size", ["20"])[0])
        except ValueError as error:
            raise APIError("page_num/page_size must be integers.") from error
        integer(page, "page_num", 1, 1000000)
        integer(size, "page_size", 1, 100)
        status = parameters.get("filter.status", [None])[0]
        if status is not None and status not in STATUSES:
            raise APIError("Invalid filter.status.")
        ids = parameters.get("filter.task_ids", [])
        with self.database() as db:
            rows = db.execute(
                "SELECT id FROM tasks WHERE created_at>=? ORDER BY created_at DESC,id DESC",
                (int(time.time()) - WINDOW,),
            ).fetchall()
            tasks = [self.load(row["id"], db) for row in rows]
        tasks = [task for task in tasks if (status is None or task["status"] == status) and (not ids or task["id"] in ids)]
        if not include_images:
            tasks = [task for task in tasks if task.get("modality", "video") == "video"]
        start = (page - 1) * size
        return {"items": [self.public_task(task) for task in tasks[start:start + size]], "total": len(tasks)}

    def delete(self, task_id: str) -> dict[str, str]:
        with self.database() as db:
            task = self.load(task_id, db)
            if task["status"] == "queued":
                db.execute("UPDATE tasks SET status='cancelled',updated_at=? WHERE id=?", (int(time.time()), task_id))
                action = "cancelled"
            elif task["status"] in ("succeeded", "failed"):
                db.execute("DELETE FROM tasks WHERE id=?", (task_id,))
                action = "deleted"
            else:
                raise APIError("running/cancelled tasks cannot be cancelled or deleted.")
        return {"task_id": task_id, "action": action, "status": action}

    def output(self, task_id: str) -> Path:
        with self.database() as db:
            task = self.load(task_id, db)
        if task["status"] != "succeeded":
            raise APIError("Task has no downloadable result.", 409)
        output = Path(task["output"])
        if not output.is_file():
            raise APIError("Output file is missing.", 404)
        return output

    def run_once(self) -> bool:
        try:
            with generation_lock(self.config) as lock_fd:
                with self.database() as db:
                    # A former server's inference may outlive it; only reconcile once its GPU lock is free.
                    for row in db.execute("SELECT id,data FROM tasks WHERE status='running'").fetchall():
                        data = json.loads(row["data"])
                        data["error"] = "API worker interrupted before recording its result; inspect its log."
                        db.execute(
                            "UPDATE tasks SET status='failed',updated_at=?,data=? WHERE id=?",
                            (int(time.time()), json.dumps(data), row["id"]),
                        )
                    row = db.execute(
                        "SELECT id FROM tasks WHERE status='queued' ORDER BY created_at,id LIMIT 1",
                    ).fetchone()
                    if row is None:
                        return False
                    task_id = row["id"]
                    selected = db.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone()
                    task = {**json.loads(selected["data"]), "id": task_id}
                    db.execute("UPDATE tasks SET status='running',updated_at=? WHERE id=?", (int(time.time()), task_id))
                error = None
                try:
                    output = Path(task["output"])
                    with (output.parent / "generation.log").open("ab") as log:
                        result = subprocess.run(
                            task["command"], env=cuda_environment(), stdin=subprocess.DEVNULL,
                            stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock_fd,), check=False,
                        )
                    if result.returncode != 0 or not output.is_file() or output.stat().st_size == 0:
                        error = f"Generator failed (exit {result.returncode}) or output missing; inspect task generation.log."
                except OSError as exception:
                    error = f"Could not run generator: {exception}"
                if error:
                    print(f"Task {task_id}: {error}", file=sys.stderr)
                with self.database() as db:
                    data = json.loads(db.execute("SELECT data FROM tasks WHERE id=?", (task_id,)).fetchone()[0])
                    if error:
                        data["error"] = error
                    db.execute(
                        "UPDATE tasks SET status=?,updated_at=?,data=? WHERE id=?",
                        ("failed" if error else "succeeded", int(time.time()), json.dumps(data), task_id),
                    )
                return True
        except GenerationBusyError:
            return False

    def work(self) -> None:
        try:
            while not self.stop.is_set():
                if not self.run_once():
                    self.stop.wait(0.25)
        except (OSError, ValueError, sqlite3.Error) as error:
            print(f"API queue worker failed: {error}", file=sys.stderr)
            self.stop.set()

    def start(self) -> None:
        self.worker = Thread(target=self.work, name="cuda-api-worker")
        self.worker.start()

    def close(self) -> None:
        self.stop.set()
        if self.worker:
            self.worker.join()


def handler(api: VideoAPI) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def setup(self) -> None:
            super().setup()
            self.connection.settimeout(30)

        def respond(self, status: int, body: dict[str, Any]) -> None:
            data = json.dumps(body, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def dispatch(self) -> None:
            try:
                authorization = self.headers.get("Authorization", "")
                if not hmac.compare_digest(authorization.encode(), f"Bearer {api.token}".encode()):
                    raise APIError("Invalid local Bearer token.", 401)
                if api.stop.is_set():
                    raise APIError("API worker is stopped; inspect server logs and restart.", 503)
                url = urlsplit(self.path)
                path = url.path
                if self.command == "GET" and path == "/local/capabilities":
                    self.respond(200, CAPABILITIES)
                elif self.command == "POST" and path in ("/v2/video_generation", "/local/image_generation"):
                    if self.headers.get_content_type() != "application/json":
                        raise APIError("Content-Type must be application/json.", 415)
                    if self.headers.get("Transfer-Encoding"):
                        raise APIError("Chunked request bodies are not supported.", 400)
                    length_header = self.headers.get("Content-Length")
                    if length_header is None or not length_header.isdigit():
                        raise APIError("Content-Length is required.", 411)
                    length = int(length_header)
                    if not 0 < length <= MAX_BODY:
                        raise APIError("Request body must be 1 byte to 64 MiB.", 413)
                    raw = self.rfile.read(length)
                    if len(raw) != length:
                        raise APIError("Incomplete request body.")
                    try:
                        body = json.loads(raw)
                    except (UnicodeDecodeError, json.JSONDecodeError) as error:
                        raise APIError(f"Invalid JSON: {error}") from error
                    self.respond(200, api.create(body, image=path == "/local/image_generation"))
                elif self.command == "GET" and path == "/local/tasks":
                    self.respond(200, api.list_tasks(parse_qs(url.query, keep_blank_values=True), include_images=True))
                elif self.command == "GET" and path.startswith("/local/tasks/"):
                    self.respond(200, api.query(path.removeprefix("/local/tasks/")))
                elif self.command == "DELETE" and path.startswith("/local/tasks/"):
                    self.respond(200, api.delete(path.removeprefix("/local/tasks/")))
                elif self.command == "GET" and path == "/v2/query/video_generation":
                    self.respond(200, api.list_tasks(parse_qs(url.query, keep_blank_values=True)))
                elif self.command == "GET" and path.startswith("/v2/query/video_generation/"):
                    self.respond(200, api.query(path.removeprefix("/v2/query/video_generation/")))
                elif self.command == "DELETE" and path.startswith("/v2/video_generation/"):
                    self.respond(200, api.delete(path.removeprefix("/v2/video_generation/")))
                elif self.command == "GET" and path.startswith("/local/files/"):
                    output = api.output(path.removeprefix("/local/files/"))
                    with output.open("rb") as file:
                        self.send_response(200)
                        self.send_header("Content-Type", "image/png" if output.suffix == ".png" else "video/webm")
                        self.send_header("Content-Length", str(output.stat().st_size))
                        self.send_header("Content-Disposition", f'attachment; filename="{output.name}"')
                        self.end_headers()
                        while chunk := file.read(1024 * 1024):
                            self.wfile.write(chunk)
                else:
                    raise APIError("Unknown local endpoint; see /local/capabilities.", 404)
            except APIError as error:
                types = {401: "authorized_error", 429: "rate_limit_error"}
                self.respond(error.status, {
                    "type": "error",
                    "error": {"type": types.get(error.status, "bad_request_error"),
                              "message": str(error), "http_code": str(error.status)},
                    "request_id": uuid.uuid4().hex,
                })
            except (BrokenPipeError, ConnectionResetError, TimeoutError) as error:
                self.log_error("Request connection interrupted: %s", error)
            except (OSError, ValueError, sqlite3.Error) as error:
                self.log_error("Request failed: %s", error)
                self.respond(500, {
                    "type": "error", "error": {"type": "server_error", "message": "Local server error; inspect logs.",
                                               "http_code": "500"}, "request_id": uuid.uuid4().hex,
                })

        do_GET = dispatch
        do_POST = dispatch
        do_DELETE = dispatch

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    integer(args.port, "port", 1, 65535)
    config = settings()
    token = os.environ.get("MINIMAX_LOCAL_API_KEY", "")
    api = VideoAPI(config, f"http://127.0.0.1:{args.port}", token)
    with (api.directory / "server.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise APIError("An API server already owns this runtime directory.") from error
        with ThreadingHTTPServer(("127.0.0.1", args.port), handler(api)) as server:
            api.start()

            def stop_server(*_: Any) -> None:
                raise KeyboardInterrupt

            signal.signal(signal.SIGTERM, stop_server)
            print(f"Local CUDA API: {api.base_url} (Bearer authentication required)", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                print("Stopping API; waiting for the active generation to finish.", file=sys.stderr)
            finally:
                api.close()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, sqlite3.Error) as error:
        print(f"MiniMax local API: {error}", file=sys.stderr)
        sys.exit(1)
