#!/usr/bin/env python3
"""CUDA-only deployment and generation helpers; Python 3.10+, standard library."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Generator

ROOT = Path(__file__).resolve().parent
ENGINE_REPOSITORY = "https://github.com/leejet/stable-diffusion.cpp.git"
ENGINE_COMMIT = "532d2c15c430a785a712b2d94281f04e733008a4"
PROFILES = ("standard", "hyperflow")
MAX_PROMPT_CHARACTERS = 7000
MODEL_NAMES = {
    "standard": "minimax_h3_fl2va_pruned-Q4_K_M.gguf",
    "hyperflow": "minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf",
    "image": "minimax_h3_image_pruned-Q4_K_M.gguf",
}


class GenerationBusyError(ValueError):
    pass


@dataclass(frozen=True)
class Settings:
    profile: str
    model_dir: Path
    source_dir: Path
    build_dir: Path
    sd_cli: Path
    runtime_dir: Path
    diffusion_model: Path
    text_encoder: Path
    video_vae: Path
    audio_vae: Path
    image_model: Path
    image_vae: Path


def settings(profile: str | None = None) -> Settings:
    config_path = ROOT / "config.local.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    if not isinstance(config, dict) or any(not isinstance(value, str) for value in config.values()):
        raise ValueError("config.local.json must be an object with string values.")
    allowed = {
        "profile", "model_dir", "source_dir", "build_dir", "sd_cli", "runtime_dir",
        "diffusion_model", "text_encoder", "video_vae", "audio_vae", "image_model", "image_vae",
    }
    if config.keys() - allowed:
        raise ValueError(f"Unknown configuration keys: {sorted(config.keys() - allowed)}")
    if os.environ.get("MINIMAX_H3_BACKEND", "cuda") != "cuda":
        raise ValueError("Only CUDA is supported. Remove MINIMAX_H3_BACKEND or set it to cuda.")

    def value(key: str, default: str) -> str:
        return os.environ.get(f"MINIMAX_H3_{key.upper()}", config.get(key, default))

    def path(key: str, default: Path) -> Path:
        candidate = Path(value(key, str(default))).expanduser()
        return (ROOT / candidate).resolve() if not candidate.is_absolute() else candidate.resolve()

    selected = profile if profile is not None else value("profile", "standard")
    if selected not in (*PROFILES, "image"):
        raise ValueError("profile must be standard, hyperflow or image.")
    models = path("model_dir", ROOT / "models")
    source = path("source_dir", ROOT / "stable-diffusion.cpp")
    build = path("build_dir", source / "build-cuda")
    return Settings(
        selected, models, source, build, path("sd_cli", build / "bin/sd-cli"),
        path("runtime_dir", ROOT),
        path("diffusion_model", models / "diffusion_models" / MODEL_NAMES[selected]),
        path("text_encoder", models / "text_encoders/qwen3vl_32b_minimax_h3-Q4_K_M.gguf"),
        path("video_vae", models / "vae/minimax_h3_video_vae_fp16.safetensors"),
        path("audio_vae", models / "vae/minimax_h3_audio_vae_fp32.safetensors"),
        path("image_model", models / "diffusion_models" / MODEL_NAMES["image"]),
        path("image_vae", models / "vae/minimax_h3_image_vae_fp16.safetensors"),
    )


def model_paths(config: Settings) -> tuple[Path, ...]:
    if config.profile == "image":
        return config.image_model, config.text_encoder, config.image_vae
    return config.diffusion_model, config.text_encoder, config.video_vae, config.audio_vae


def inspect_configuration(config: Settings) -> dict:
    """Describe effective configuration without requiring an installed engine."""
    return {
        "schema_version": 1,
        "settings": {key: str(value) for key, value in asdict(config).items()},
        "engine_commit": ENGINE_COMMIT,
        "capabilities": {
            "backend": "cuda",
            "profiles": {
                "standard": {"default_steps": 20, "min_steps": 1, "max_steps": 20},
                "hyperflow": {"default_steps": 6, "min_steps": 6, "max_steps": 6},
            },
            "fps": 24, "width_height": {"min": 256, "max": 1344, "multiple": 32},
            "frames": {"min": 124, "max": 345, "multiple": 17, "offset": 5},
            "max_prompt_characters": MAX_PROMPT_CHARACTERS,
            "first_frame": True, "last_frame": True, "audio_generated": True,
            "image_generation": {
                "model": "MiniMax-H3-Image", "profile": "image", "steps": 6,
                "width_height": {"min": 512, "max": 2048, "multiple": 32},
                "format": "png", "reference_images": 16,
            },
        },
    }


def require_models(config: Settings) -> None:
    for path in model_paths(config):
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Missing or empty model: {path}. Run deploy.py download --profile {config.profile}.")


def validate_generation(width: int, height: int, frames: int, steps: int, seed: int, profile: str) -> None:
    if profile not in PROFILES:
        raise ValueError("profile must be standard or hyperflow.")
    for name, value in (("width", width), ("height", height)):
        if isinstance(value, bool) or not isinstance(value, int) or not 256 <= value <= 1344 or value % 32:
            raise ValueError(f"{name} must be a multiple of 32 between 256 and 1344.")
    if isinstance(frames, bool) or not isinstance(frames, int) or not 124 <= frames <= 345 or (frames - 5) % 17:
        raise ValueError("frames must be H3-compatible (124, 141, ..., 345).")
    if isinstance(steps, bool) or not isinstance(steps, int) or not 1 <= steps <= 20:
        raise ValueError("steps must be an integer between 1 and 20.")
    if profile == "hyperflow" and steps != 6:
        raise ValueError("The hyperflow profile requires 6 steps and its matching sigma schedule.")
    if isinstance(seed, bool) or not isinstance(seed, int) or not -1 <= seed <= 2**31 - 1:
        raise ValueError("seed must be -1 or a non-negative 32-bit integer.")


def generation_command(
    config: Settings, prompt: str, output: Path, width: int = 640, height: int = 384,
    frames: int = 124, steps: int | None = None, seed: int = -1, extra: list[str] | None = None,
) -> list[str]:
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > MAX_PROMPT_CHARACTERS:
        raise ValueError(f"prompt must be a non-empty string of no more than {MAX_PROMPT_CHARACTERS} characters.")
    count = steps if steps is not None else (6 if config.profile == "hyperflow" else 20)
    validate_generation(width, height, frames, count, seed, config.profile)
    if output.suffix.lower() != ".webm":
        raise ValueError("Output must end in .webm to retain generated audio.")
    if output.exists():
        raise ValueError(f"Output already exists; choose another filename: {output}")
    if not config.sd_cli.is_file() or not os.access(config.sd_cli, os.X_OK):
        raise ValueError(f"Inference executable not found or not executable: {config.sd_cli}. Run deploy.py build.")
    require_models(config)
    forbidden = {
        "-M", "--mode", "-m", "--model", "--backend", "--params-backend", "--diffusion-model",
        "--llm", "--qwen2vl", "--vae", "--audio-vae", "--fps", "--cfg-scale",
        "-o", "--output", "-p", "--prompt", "--video-frames", "--width", "--height", "--steps", "--seed",
    }
    if config.profile == "hyperflow":
        forbidden.update(("--sampling-method", "--sigmas", "--flow-shift"))
    extra = extra or []
    for option in extra:
        if option.split("=", 1)[0] in forbidden:
            raise ValueError(f"Use the wrapper's options/configuration instead of overriding {option}.")
    command = [
        str(config.sd_cli), "--mode", "vid_gen", "--diffusion-model", str(config.diffusion_model),
        "--llm", str(config.text_encoder), "--vae", str(config.video_vae),
        "--audio-vae", str(config.audio_vae), "--prompt", prompt.strip(), "--output", str(output),
        "--width", str(width), "--height", str(height), "--video-frames", str(frames),
        "--fps", "24", "--steps", str(count), "--seed", str(seed), "--cfg-scale", "1.0",
        "--backend", "te=cpu,diffusion=cuda0,vae=cuda0",
        "--offload-to-cpu", "--vae-tiling", "--flash-attn", "off,diffusion=on",
    ]
    if config.profile == "hyperflow":
        command += ["--sampling-method", "euler", "--sigmas", "hyperflow-h3-flash-6"]
    return command + extra


def validate_image_generation(width: int, height: int, seed: int) -> None:
    for name, value in (("width", width), ("height", height)):
        if isinstance(value, bool) or not isinstance(value, int) or not 512 <= value <= 2048 or value % 32:
            raise ValueError(f"image {name} must be a multiple of 32 between 512 and 2048.")
    if isinstance(seed, bool) or not isinstance(seed, int) or not -1 <= seed <= 2**31 - 1:
        raise ValueError("seed must be -1 or a non-negative 32-bit integer.")


def image_generation_command(
    config: Settings, prompt: str, output: Path, width: int = 1024, height: int = 1024,
    seed: int = -1, references: list[Path] | None = None,
) -> list[str]:
    if config.profile != "image":
        raise ValueError("Image generation requires the image profile and its dedicated model/VAE.")
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > MAX_PROMPT_CHARACTERS:
        raise ValueError(f"prompt must contain 1–{MAX_PROMPT_CHARACTERS} characters.")
    validate_image_generation(width, height, seed)
    if output.suffix.lower() != ".png" or "%" in str(output):
        raise ValueError("Image output must be a single .png path without printf placeholders.")
    if output.exists():
        raise ValueError(f"Output already exists; choose another filename: {output}")
    if not config.sd_cli.is_file() or not os.access(config.sd_cli, os.X_OK):
        raise ValueError(f"Inference executable not found or not executable: {config.sd_cli}. Run deploy.py build.")
    require_models(config)
    references = references or []
    if len(references) > 16:
        raise ValueError("At most 16 reference images are supported.")
    command = [
        str(config.sd_cli), "--mode", "img_gen", "--diffusion-model", str(config.image_model),
        "--llm", str(config.text_encoder), "--vae", str(config.image_vae),
        "--prompt", prompt.strip(), "--output", str(output), "--width", str(width), "--height", str(height),
        "--steps", "6", "--seed", str(seed), "--cfg-scale", "1.0",
        "--sampling-method", "euler", "--sigmas", "minimax-h3-image", "--rng", "cpu",
        "--backend", "te=cpu,diffusion=cuda0,vae=cuda0", "--offload-to-cpu",
        "--vae-tiling", "--flash-attn", "off,diffusion=on",
    ]
    for reference in references:
        if not reference.is_file() or reference.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
            raise ValueError(f"Reference must be an existing PNG/JPEG/WEBP file: {reference}")
        command += ["--ref-image", str(reference.resolve())]
    return command


@contextmanager
def generation_lock(config: Settings) -> Generator[int, None, None]:
    config.runtime_dir.mkdir(parents=True, exist_ok=True)
    with (config.runtime_dir / "generation.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise GenerationBusyError("Another generation is running. Wait for it to finish.") from error
        yield lock.fileno()


def cuda_environment() -> dict[str, str]:
    env = os.environ.copy()
    cuda_home = env.get("CUDA_HOME")
    if cuda_home:
        home = Path(cuda_home).expanduser().resolve()
        env["PATH"] = f"{home / 'bin'}:{env.get('PATH', '')}"
        env["LD_LIBRARY_PATH"] = f"{home / 'lib64'}:{env.get('LD_LIBRARY_PATH', '')}"
    return env


def run(command: list[str], **kwargs) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, check=True, text=True, **kwargs)


def build(config: Settings, jobs: int, architectures: str | None) -> None:
    if jobs < 1:
        raise ValueError("--jobs must be positive.")
    env = cuda_environment()
    for tool in ("git", "cmake", "c++", "nvcc", "nvidia-smi"):
        if not shutil.which(tool, path=env["PATH"]):
            raise ValueError(f"Missing build tool: {tool}. See README.md prerequisites.")
    run(["nvidia-smi"], env=env)
    if config.source_dir.exists():
        if not (config.source_dir / ".git").exists():
            raise ValueError(f"Existing source directory is not a Git checkout: {config.source_dir}")
        head = run(["git", "-C", str(config.source_dir), "rev-parse", "HEAD"], capture_output=True).stdout.strip()
        dirty = run(["git", "-C", str(config.source_dir), "status", "--porcelain"], capture_output=True).stdout.strip()
        if head != ENGINE_COMMIT or dirty:
            raise ValueError("Existing engine is modified or at a different commit. Use a new MINIMAX_H3_SOURCE_DIR.")
    else:
        config.source_dir.parent.mkdir(parents=True, exist_ok=True)
        run(["git", "clone", "--no-checkout", ENGINE_REPOSITORY, str(config.source_dir)])
        run(["git", "-C", str(config.source_dir), "checkout", "--detach", ENGINE_COMMIT])
    run([
        "git", "-C", str(config.source_dir), "submodule", "update", "--init", "--recursive",
        "ggml", "thirdparty/cutlass", "thirdparty/libwebm", "thirdparty/libwebp",
    ])
    arch = architectures or os.environ.get("MINIMAX_H3_CUDA_ARCHITECTURES")
    if not arch:
        capabilities = run(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            capture_output=True, env=env,
        ).stdout.splitlines()
        arch = ";".join(sorted({capability.strip().replace(".", "") for capability in capabilities}))
    if not arch or any(not part.isdigit() for part in arch.split(";")):
        raise ValueError("CUDA architectures must be numeric CMake values, e.g. 86 or 86;89.")
    nvcc = shutil.which("nvcc", path=env["PATH"])
    if nvcc is None:
        raise ValueError("nvcc disappeared from PATH.")
    run([
        "cmake", "-S", str(config.source_dir), "-B", str(config.build_dir),
        "-DCMAKE_BUILD_TYPE=Release", "-DSD_CUDA=ON", "-DSD_VULKAN=OFF",
        "-DSD_WEBM=ON", "-DSD_WEBP=ON", f"-DCMAKE_CUDA_ARCHITECTURES={arch}",
        f"-DCMAKE_CUDA_COMPILER={nvcc}",
    ], env=env)
    run(["cmake", "--build", str(config.build_dir), "--target", "sd-cli", "--parallel", str(jobs)], env=env)
    devices = run([str(config.build_dir / "bin/sd-cli"), "--list-devices"], capture_output=True, env=env).stdout
    if not any(line.startswith("CUDA") and "\t" in line for line in devices.splitlines()):
        raise ValueError(f"Build finished but no CUDA device is available:\n{devices}")
    print(devices, end="")
    print(f"CUDA build ready: {config.build_dir / 'bin/sd-cli'}")


@dataclass(frozen=True)
class Model:
    path: str
    repo: str
    revision: str
    remote_path: str
    size: int
    sha256: str
    profiles: list[str]


def manifest(profile: str) -> list[Model]:
    entries = json.loads((ROOT / "models.json").read_text(encoding="utf-8"))
    return [Model(**entry) for entry in entries if (
        (profile == "all" and any(name in PROFILES for name in entry["profiles"])) or profile in entry["profiles"]
    )]


def verify_model(path: Path, model: Model, checksum: bool) -> None:
    if not path.is_file() or path.stat().st_size != model.size:
        raise ValueError(f"Missing model or incorrect size: {path} (expected {model.size} bytes).")
    if checksum:
        digest = hashlib.sha256()
        with path.open("rb") as file:
            for chunk in iter(lambda: file.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != model.sha256:
            raise ValueError(f"SHA256 mismatch: {path}. Move the corrupt file aside before downloading again.")


def download_model(directory: Path, model: Model, endpoint: str) -> None:
    target = directory / model.path
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    if target.exists():
        verify_model(target, model, True)
        print(f"Verified existing: {target}")
        return
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > model.size:
        raise ValueError(f"Oversized partial download: {partial}. Move it aside and retry.")
    if shutil.disk_usage(target.parent).free < model.size - offset + 1024**3:
        raise ValueError(f"Not enough disk space to download {target}; keep at least 1 GiB spare.")
    if offset < model.size:
        url = f"{endpoint.rstrip('/')}/{model.repo}/resolve/{model.revision}/{model.remote_path}"
        run([
            "curl", "--fail", "--location", "--retry", "3", "--retry-delay", "2",
            "--connect-timeout", "15", "--speed-time", "120", "--speed-limit", "1024",
            "--continue-at", "-", "--output", str(partial), url,
        ])
    verify_model(partial, model, True)
    partial.replace(target)
    print(f"Downloaded and verified: {target}")


def download(config: Settings, profile: str, accept_license: bool) -> None:
    if not accept_license:
        raise ValueError("Read the model licenses linked in README.md, then pass --accept-license.")
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
    if not endpoint.startswith("https://"):
        raise ValueError("HF_ENDPOINT must use HTTPS.")
    if not shutil.which("curl"):
        raise ValueError("curl is required for resumable downloads.")
    config.model_dir.mkdir(parents=True, exist_ok=True)
    with (config.model_dir / ".download.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("Another model download is running.") from error
        for model in manifest(profile):
            download_model(config.model_dir, model, endpoint)


def doctor(config: Settings, checksum: bool) -> int:
    errors: list[str] = []
    print(f"Profile: {config.profile}; engine commit: {ENGINE_COMMIT}")
    print(f"Models: {config.model_dir}\nRuntime files: {config.runtime_dir}")
    env = cuda_environment()
    try:
        gpu = run([
            "nvidia-smi", "--query-gpu=name,compute_cap,memory.total,memory.free",
            "--format=csv,noheader",
        ], capture_output=True, env=env).stdout
        print(f"GPU / capability / total VRAM / free VRAM:\n{gpu}", end="")
        for row in gpu.splitlines():
            columns = row.split(",")
            if len(columns) == 4 and int(columns[3].split()[0]) < 10 * 1024:
                print("WARNING: less than 10 GiB VRAM free; close other GPU workloads or expect OOM.")
        devices = run([str(config.sd_cli), "--list-devices"], capture_output=True, env=env).stdout
        if not any(line.startswith("CUDA") and "\t" in line for line in devices.splitlines()):
            errors.append("No CUDA backend device found.")
        print(devices, end="")
    except subprocess.CalledProcessError as error:
        errors.append(f"CUDA binary/driver check failed: {error}\n{error.stderr or error.stdout or ''}")
    except OSError as error:
        errors.append(f"CUDA binary/driver check failed: {error}")
    memory = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    available = int(memory["MemAvailable"].split()[0]) / 1024**2
    print(f"Available system RAM: {available:.1f} GiB")
    if available < 40:
        print("WARNING: less than 40 GiB RAM available; CPU offload may exhaust memory. 64 GiB+ is recommended.")
    existing = config.model_dir
    while not existing.exists():
        existing = existing.parent
    print(f"Free disk space: {shutil.disk_usage(existing).free / 1024**3:.1f} GiB")
    entries = {model.path: model for model in manifest(config.profile)}
    relative_paths = (
        f"diffusion_models/{MODEL_NAMES[config.profile]}",
        "text_encoders/qwen3vl_32b_minimax_h3-Q4_K_M.gguf",
        "vae/minimax_h3_video_vae_fp16.safetensors", "vae/minimax_h3_audio_vae_fp32.safetensors",
    ) if config.profile != "image" else (
        f"diffusion_models/{MODEL_NAMES['image']}",
        "text_encoders/qwen3vl_32b_minimax_h3-Q4_K_M.gguf", "vae/minimax_h3_image_vae_fp16.safetensors",
    )
    for path, relative in zip(model_paths(config), relative_paths):
        try:
            verify_model(path, entries[relative], checksum)
            print(f"OK ({'SHA256' if checksum else 'size only'}): {path.name}")
        except ValueError as error:
            errors.append(str(error))
    for error in errors:
        print(f"ERROR: {error}", file=sys.stderr)
    print("Checks failed." if errors else "Checks passed. Run a real generation to validate memory and output.")
    return 1 if errors else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)
    build_parser = subparsers.add_parser("build", help="Build the pinned CUDA engine; never installs system packages")
    build_parser.add_argument("--jobs", type=int, default=2)
    build_parser.add_argument("--cuda-architectures")
    download_parser = subparsers.add_parser("download", help="Resume downloads and verify size/SHA256")
    download_parser.add_argument("--profile", choices=(*PROFILES, "image", "all"))
    download_parser.add_argument("--accept-license", action="store_true")
    doctor_parser = subparsers.add_parser("doctor", help="Check CUDA, memory, disk and model files")
    doctor_parser.add_argument("--profile", choices=(*PROFILES, "image"))
    doctor_parser.add_argument("--checksum", action="store_true")
    inspect_parser = subparsers.add_parser("inspect", help="Print effective configuration and capabilities as JSON; no GPU or model access")
    inspect_parser.add_argument("--profile", choices=(*PROFILES, "image"))
    image_parser = subparsers.add_parser("generate-image", help="Generate a PNG with the dedicated MiniMax-H3-Image model")
    image_parser.add_argument("prompt")
    image_parser.add_argument("output", nargs="?")
    image_parser.add_argument("--width", type=int, default=1024)
    image_parser.add_argument("--height", type=int, default=1024)
    image_parser.add_argument("--seed", type=int, default=-1)
    image_parser.add_argument("--ref-image", type=Path, action="append", default=[])
    image_parser.add_argument("--dry-run", action="store_true")
    generate_parser = subparsers.add_parser("generate", help="Generate a WebM with CUDA")
    generate_parser.add_argument("prompt")
    generate_parser.add_argument("output", nargs="?")
    generate_parser.add_argument("--profile", choices=PROFILES)
    generate_parser.add_argument("--width", type=int, default=640)
    generate_parser.add_argument("--height", type=int, default=384)
    generate_parser.add_argument("--video-frames", type=int, default=124)
    generate_parser.add_argument("--steps", type=int)
    generate_parser.add_argument("--seed", type=int, default=-1)
    generate_parser.add_argument("--dry-run", action="store_true", help="Print exact argv without running inference")
    args, extra = parser.parse_known_args()
    if extra and args.action != "generate":
        parser.error(f"unrecognized arguments: {' '.join(extra)}")
    profile = getattr(args, "profile", None)
    config = settings("image" if args.action == "generate-image" else None if profile == "all" else profile)
    if args.action == "inspect":
        print(json.dumps(inspect_configuration(config)))
    elif args.action == "build":
        build(config, args.jobs, args.cuda_architectures)
    elif args.action == "download":
        download(config, profile or config.profile, args.accept_license)
    elif args.action == "doctor":
        return doctor(config, args.checksum)
    else:
        image = args.action == "generate-image"
        output = Path(args.output).expanduser().resolve() if args.output else config.runtime_dir / ("output.png" if image else "output.webm")
        command = image_generation_command(config, args.prompt, output, args.width, args.height, args.seed, args.ref_image) if image else generation_command(
            config, args.prompt, output, args.width, args.height, args.video_frames, args.steps, args.seed, extra,
        )
        if args.dry_run:
            print(json.dumps(command))
        else:
            output.parent.mkdir(parents=True, exist_ok=True)
            with generation_lock(config) as lock_fd:
                if output.exists():
                    raise ValueError(f"Output already exists; choose another filename: {output}")
                run(command, env=cuda_environment(), pass_fds=(lock_fd,))
                if not output.is_file() or output.stat().st_size == 0:
                    raise ValueError("Generator exited successfully but did not create a non-empty output.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"MiniMax H3: {error}", file=sys.stderr)
        sys.exit(1)
