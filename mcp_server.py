#!/usr/bin/env python3
"""Expose the local MiniMax H3 video generator as VS Code Copilot MCP tools."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import uuid
from pathlib import Path
from threading import Thread
from typing import Any

from deploy import MAX_PROMPT_CHARACTERS, GenerationBusyError, cuda_environment, generation_command, image_generation_command, generation_lock, settings, validate_generation, validate_image_generation

ROOT = Path(__file__).resolve().parent
CONFIG = settings()
JOBS = CONFIG.runtime_dir / "agent-jobs"
OUTPUTS = CONFIG.runtime_dir / "outputs"
LOGS = CONFIG.runtime_dir / "logs"
PROTOCOL_VERSION = "2024-11-05"
SUPPORTED_PROTOCOL_VERSIONS = {PROTOCOL_VERSION, "2025-03-26", "2025-06-18"}


def save_job(job: dict[str, Any]) -> None:
    JOBS.mkdir(parents=True, exist_ok=True)
    temporary = JOBS / f"{job['id']}.tmp"
    temporary.write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, JOBS / f"{job['id']}.json")


def load_job(job_id: str) -> dict[str, Any]:
    if not re.fullmatch(r"[0-9a-f]{32}", job_id):
        raise ValueError("Invalid job ID.")
    path = JOBS / f"{job_id}.json"
    if not path.is_file():
        raise ValueError(f"Unknown job ID: {job_id}")
    return json.loads(path.read_text(encoding="utf-8"))


def start_generation(arguments: dict[str, Any], image: bool = False) -> str:
    if image and arguments.keys() - {"prompt", "width", "height", "seed", "filename"}:
        raise ValueError("Image generation accepts only prompt, width, height, seed and filename.")
    prompt = arguments.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string.")
    if len(prompt) > MAX_PROMPT_CHARACTERS:
        raise ValueError(f"prompt must be no more than {MAX_PROMPT_CHARACTERS} characters.")

    config = settings("image" if image else arguments.get("profile"))
    if config.runtime_dir != CONFIG.runtime_dir:
        raise ValueError("Runtime configuration changed; restart the MCP server before generating.")
    frames = 1 if image else arguments.get("frames", 124)
    width = arguments.get("width", 1024 if image else 640)
    height = arguments.get("height", 1024 if image else 384)
    steps = arguments.get("steps", 6 if config.profile == "hyperflow" else 20)
    seed = arguments.get("seed", -1)
    if image:
        validate_image_generation(width, height, seed)
        steps = 6
    else:
        validate_generation(width, height, frames, steps, seed, config.profile)

    job_id = uuid.uuid4().hex
    suffix = ".png" if image else ".webm"
    requested_name = arguments.get("filename", f"minimax-h3-{job_id[:8]}{suffix}")
    if not isinstance(requested_name, str) or Path(requested_name).name != requested_name:
        raise ValueError("filename must be a plain filename, not a path.")
    if Path(requested_name).suffix.lower() != suffix:
        raise ValueError(f"filename must end in {suffix}.")

    OUTPUTS.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    output = OUTPUTS / requested_name
    if output.exists():
        raise ValueError(f"Output already exists; choose another filename: {requested_name}")
    command = image_generation_command(config, prompt, output, width, height, seed) if image else generation_command(config, prompt, output, width, height, frames, steps, seed)

    job = {
        "id": job_id,
        "status": "running",
        "prompt": prompt.strip(),
        "output": str(output),
        "log": str(LOGS / f"{job_id}.log"),
        "width": width,
        "height": height,
        "frames": frames,
        "steps": steps,
        "seed": seed,
        "profile": config.profile,
        "modality": "image" if image else "video",
        "command": command,
    }
    with generation_lock(config) as lock_fd:
        if output.exists():
            raise ValueError(f"Output already exists; choose another filename: {requested_name}")
        save_job(job)
        try:
            with Path(job["log"]).open("ab") as log_file:
                worker = subprocess.Popen(
                    [sys.executable, str(Path(__file__).resolve()), "--worker", job_id, str(lock_fd)],
                    cwd=ROOT,
                    stdin=subprocess.DEVNULL,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    close_fds=True,
                    pass_fds=(lock_fd,),
                    env=cuda_environment(),
                )
                Thread(target=worker.wait, daemon=True).start()
        except OSError as error:
            job.update(status="failed", error=f"Could not start worker: {error}")
            save_job(job)
            raise
    return json.dumps(
        {
            "job_id": job_id,
            "status": "running",
            "output": str(output),
            "message": "Generation started. Call generation_status with this job_id to check progress.",
        },
        ensure_ascii=False,
    )


def run_worker(job_id: str, lock_fd: int | None = None) -> int:
    job = load_job(job_id)
    job["pid"] = os.getpid()
    save_job(job)
    try:
        result = subprocess.run(
            job["command"], cwd=ROOT, check=False, env=cuda_environment(),
            pass_fds=() if lock_fd is None else (lock_fd,),
        )
        output_exists = Path(job["output"]).is_file() and Path(job["output"]).stat().st_size > 0
        job["status"] = "completed" if result.returncode == 0 and output_exists else "failed"
        job["return_code"] = result.returncode
        if result.returncode == 0 and not output_exists:
            job["return_code"] = 1
            job["error"] = "The generator exited successfully without creating the output file."
    except OSError as error:
        job.update(status="failed", return_code=1, error=f"Generator could not run: {error}")
        print(job["error"], file=sys.stderr)
    save_job(job)
    return job["return_code"]


def generation_status(arguments: dict[str, Any]) -> str:
    job_id = arguments.get("job_id")
    if not isinstance(job_id, str):
        raise ValueError("job_id must be a string.")
    job = load_job(job_id)
    if job["status"] == "running":
        try:
            with generation_lock(CONFIG):
                # Re-read after taking the lock so a just-completed worker is not overwritten.
                job = load_job(job_id)
                if job["status"] == "running":
                    job["status"] = "failed"
                    job["error"] = "Worker exited before recording its result; inspect the log."
                    save_job(job)
        except GenerationBusyError:
            pass

    result = {
        "job_id": job["id"],
        "status": job["status"],
        "output": job["output"],
        "profile": job.get("profile", "standard"),
    }
    if "return_code" in job:
        result["return_code"] = job["return_code"]
    if "error" in job:
        result["error"] = job["error"]
    log_path = Path(job["log"])
    if job["status"] != "completed" and log_path.exists():
        with log_path.open("rb") as log_file:
            log_file.seek(max(0, log_path.stat().st_size - 65536))
            lines = log_file.read().decode("utf-8", errors="replace").splitlines()
        result["recent_log"] = "\n".join(lines[-20:])
    elif job["status"] == "completed":
        result["message"] = "Generation finished successfully."
    return json.dumps(result, ensure_ascii=False)


TOOLS = [
    {
        "name": "generate_image",
        "description": "Generate one local MiniMax-H3-Image PNG using CUDA and dedicated image weights. Fixed six steps; returns a job ID for generation_status. Not the cloud image-01 API.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string"},
                "width": {"type": "integer", "minimum": 512, "maximum": 2048, "multipleOf": 32},
                "height": {"type": "integer", "minimum": 512, "maximum": 2048, "multipleOf": 32},
                "seed": {"type": "integer", "minimum": -1, "maximum": 2147483647},
                "filename": {"type": "string", "description": "PNG filename saved under outputs/."},
            },
            "required": ["prompt"],
            "additionalProperties": False,
        },
    },
    {
        "name": "generate_video",
        "description": "Generate a MiniMax H3 video with stereo audio using local CUDA. Larger canvases may exhaust VRAM. Returns a job ID; poll generation_status.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "Describe the scene, subject, action, camera and sound."},
                "profile": {"type": "string", "enum": ["standard", "hyperflow"], "description": "standard: original pruned Q4, 20 steps; hyperflow: distilled Q4, matching 6-step schedule. Defaults to local configuration."},
                "filename": {"type": "string", "description": "Optional WebM output filename, saved under outputs/."},
                "width": {"type": "integer", "description": "Canvas width, a multiple of 32 (default 640; larger sizes may exceed this GPU's VRAM)."},
                "height": {"type": "integer", "description": "Canvas height, a multiple of 32 (default 384; larger sizes may exceed this GPU's VRAM)."},
                "frames": {"type": "integer", "description": "H3-compatible frame count 124, 141, ..., 345 (default 124)."},
                "steps": {"type": "integer", "description": "standard: 1 to 20, default 20; hyperflow: must be 6."},
                "seed": {"type": "integer", "description": "-1 for random or a non-negative fixed seed (default -1)."},
            },
            "required": ["prompt"],
            "additionalProperties": False,
        },
    },
    {
        "name": "generation_status",
        "description": "Check a MiniMax H3 generation job and read its recent log or final output path.",
        "inputSchema": {
            "type": "object",
            "properties": {"job_id": {"type": "string", "description": "Job ID returned by generate_video."}},
            "required": ["job_id"],
            "additionalProperties": False,
        },
    },
]


def handle_message(message: dict[str, Any]) -> dict[str, Any] | None:
    method = message.get("method")
    request_id = message.get("id")
    if method == "notifications/initialized" or method == "notifications/cancelled":
        return None

    if method == "initialize":
        params = message.get("params", {})
        requested_version = params.get("protocolVersion", PROTOCOL_VERSION)
        version = requested_version if requested_version in SUPPORTED_PROTOCOL_VERSIONS else "2025-06-18"
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "result": {
                "protocolVersion": version,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "minimax-h3-local", "version": "1.0.0"},
            },
        }

    if method == "ping":
        result: dict[str, Any] = {}
    elif method == "tools/list":
        result = {"tools": TOOLS}
    elif method == "tools/call":
        params = message.get("params", {})
        name = params.get("name")
        arguments = params.get("arguments", {})
        try:
            if name == "generate_image":
                text = start_generation(arguments, image=True)
            elif name == "generate_video":
                text = start_generation(arguments)
            elif name == "generation_status":
                text = generation_status(arguments)
            else:
                raise ValueError(f"Unknown tool: {name}")
            result = {"content": [{"type": "text", "text": text}]}
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
            result = {"content": [{"type": "text", "text": str(error)}], "isError": True}
    else:
        if request_id is None:
            return None
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    if request_id is None:
        return None
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def main() -> int:
    if len(sys.argv) == 4 and sys.argv[1] == "--worker":
        try:
            lock_fd = int(sys.argv[3])
            with os.fdopen(lock_fd, "a"):
                return run_worker(sys.argv[2], lock_fd)
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
            print(f"MiniMax H3 worker failed: {error}", file=sys.stderr)
            return 1

    for line in sys.stdin:
        try:
            message = json.loads(line)
        except json.JSONDecodeError as error:
            response = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {error}"},
            }
            sys.stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
            sys.stdout.flush()
            continue
        if not isinstance(message, dict):
            response = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32600, "message": "Request must be a JSON object."},
            }
            sys.stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
            sys.stdout.flush()
            continue
        try:
            response = handle_message(message)
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as error:
            sys.stderr.write(f"MCP request failed: {error}\n")
            sys.stderr.flush()
            if "id" in message:
                response = {
                    "jsonrpc": "2.0",
                    "id": message["id"],
                    "error": {"code": -32602, "message": str(error)},
                }
            else:
                response = None
        if response is not None:
            sys.stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
