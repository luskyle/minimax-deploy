import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import deploy
import mcp_server


class DeploymentTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.cli = self.root / "fake-sd-cli"
        self.cli.write_text(
            "#!/usr/bin/env python3\n"
            "import pathlib, sys\n"
            "pathlib.Path(sys.argv[sys.argv.index('--output') + 1]).write_bytes(b'test output')\n",
            encoding="utf-8",
        )
        self.cli.chmod(0o755)
        environment = {
            "MINIMAX_H3_SD_CLI": str(self.cli),
            "MINIMAX_H3_MODEL_DIR": str(self.root / "models"),
            "MINIMAX_H3_RUNTIME_DIR": str(self.root),
            "MINIMAX_H3_PROFILE": "standard",
            "MINIMAX_H3_BACKEND": "cuda",
        }
        self.environment = patch.dict(os.environ, environment)
        self.environment.start()
        self.addCleanup(self.environment.stop)
        self.root_patch = patch.object(deploy, "ROOT", self.root)
        self.root_patch.start()
        self.addCleanup(self.root_patch.stop)
        self.config = deploy.settings()
        for profile in deploy.PROFILES:
            for path in deploy.model_paths(deploy.settings(profile)):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"fixture")
        for name, value in (
            ("CONFIG", self.config), ("JOBS", self.root / "agent-jobs"),
            ("LOGS", self.root / "logs"), ("OUTPUTS", self.root / "outputs"),
        ):
            mock = patch.object(mcp_server, name, value)
            mock.start()
            self.addCleanup(mock.stop)

    def test_cuda_only_and_matching_profiles(self):
        for profile, steps in (("standard", "20"), ("hyperflow", "6")):
            command = deploy.generation_command(deploy.settings(profile), "fox", self.root / "fox.webm")
            self.assertEqual(command[command.index("--steps") + 1], steps)
            self.assertEqual(command[command.index("--backend") + 1], "te=cpu,diffusion=cuda0,vae=cuda0")
            if profile == "hyperflow":
                self.assertEqual(command[command.index("--sigmas") + 1], "hyperflow-h3-flash-6")
                self.assertIn(deploy.MODEL_NAMES[profile], command[command.index("--diffusion-model") + 1])
        with patch.dict(os.environ, {"MINIMAX_H3_BACKEND": "vulkan"}):
            with self.assertRaisesRegex(ValueError, "Only CUDA"):
                deploy.settings()

    def test_configuration_is_portable_and_environment_wins(self):
        (self.root / "config.local.json").write_text(json.dumps({"profile": "hyperflow", "model_dir": "weights"}))
        with patch.dict(os.environ):
            del os.environ["MINIMAX_H3_PROFILE"]
            del os.environ["MINIMAX_H3_MODEL_DIR"]
            config = deploy.settings()
            self.assertEqual(config.profile, "hyperflow")
            self.assertEqual(config.model_dir, self.root / "weights")
        self.assertEqual(deploy.settings().profile, "standard")

    def test_invalid_parameters_and_incompatible_schedule(self):
        for changes in ({"frames": 25}, {"frames": 125}, {"width": 641}, {"steps": True}, {"seed": -2}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                deploy.generation_command(self.config, "fox", self.root / "fox.webm", **changes)
        with self.assertRaisesRegex(ValueError, "requires 6 steps"):
            deploy.generation_command(deploy.settings("hyperflow"), "fox", self.root / "fox.webm", steps=20)
        with self.assertRaisesRegex(ValueError, "overriding"):
            deploy.generation_command(
                deploy.settings("hyperflow"), "fox", self.root / "fox.webm", extra=["--sigmas", "wrong"],
            )
        with self.assertRaisesRegex(ValueError, "overriding"):
            deploy.generation_command(self.config, "fox", self.root / "fox.webm", extra=["--backend=vulkan0"])

    def test_inspect_resolves_configuration_without_requiring_models(self):
        self.config.video_vae.unlink()
        with patch.dict(os.environ, {"MINIMAX_H3_MODEL_DIR": "custom-models"}):
            info = deploy.inspect_configuration(deploy.settings("hyperflow"))
        self.assertEqual(info["schema_version"], 1)
        self.assertEqual(info["settings"]["model_dir"], str(self.root / "custom-models"))
        self.assertEqual(info["settings"]["profile"], "hyperflow")
        caps = info["capabilities"]
        for profile, rule in caps["profiles"].items():
            deploy.validate_generation(256, 1344, 345, rule["default_steps"], -1, profile)
            for steps in (rule["min_steps"] - 1, rule["max_steps"] + 1):
                with self.assertRaises(ValueError):
                    deploy.validate_generation(256, 1344, 345, steps, -1, profile)
        self.assertEqual(json.loads(json.dumps(info)), info)

    def test_larger_canvas_is_not_artificially_capped(self):
        command = deploy.generation_command(
            deploy.settings("hyperflow"), "fox", self.root / "fox.webm", width=1088, height=608,
        )
        self.assertEqual(command[command.index("--width") + 1], "1088")

    def test_missing_models_and_existing_output_fail_before_inference(self):
        self.config.video_vae.unlink()
        with self.assertRaisesRegex(ValueError, "Missing or empty"):
            deploy.generation_command(self.config, "fox", self.root / "fox.webm")
        output = self.root / "fox.webm"
        output.write_bytes(b"existing")
        with self.assertRaisesRegex(ValueError, "already exists"):
            deploy.generation_command(self.config, "fox", output)
        self.assertEqual(output.read_bytes(), b"existing")

    def test_lock_excludes_other_process_and_releases_after_exit(self):
        code = (
            "import deploy; "
            "lock=deploy.generation_lock(deploy.settings()); "
            "lock.__enter__()"
        )
        with deploy.generation_lock(self.config):
            result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Another generation", result.stderr)
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def fixture_model(self, content=b"download fixture"):
        return deploy.Model(
            "weights.gguf", "owner/repo", "pinned", "remote.gguf", len(content),
            hashlib.sha256(content).hexdigest(), ["standard"],
        )

    def test_download_resumes_checksums_and_atomically_publishes(self):
        content = b"download fixture"
        model = self.fixture_model(content)
        partial = self.root / "weights.gguf.part"
        partial.write_bytes(content[:4])

        def transfer(command):
            self.assertIn("--continue-at", command)
            self.assertIn("https://example.test/owner/repo/resolve/pinned/remote.gguf", command)
            with partial.open("ab") as file:
                file.write(content[4:])

        with patch.object(deploy, "run", side_effect=transfer) as runner:
            deploy.download_model(self.root, model, "https://example.test")
            self.assertEqual(runner.call_count, 1)
        self.assertFalse(partial.exists())
        self.assertEqual((self.root / model.path).read_bytes(), content)
        with patch.object(deploy, "run") as runner:
            deploy.download_model(self.root, model, "https://example.test")
            runner.assert_not_called()

    def test_download_never_publishes_or_overwrites_corrupt_weights(self):
        model = self.fixture_model()
        partial = self.root / "weights.gguf.part"
        partial.write_bytes(b"x" * model.size)
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            deploy.download_model(self.root, model, "https://example.test")
        self.assertFalse((self.root / model.path).exists())
        partial.replace(self.root / model.path)
        with patch.object(deploy, "run") as runner, self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            deploy.download_model(self.root, model, "https://example.test")
        runner.assert_not_called()

    def test_download_requires_license_acknowledgement(self):
        with self.assertRaisesRegex(ValueError, "accept-license"):
            deploy.download(self.config, "standard", False)

    def test_build_refuses_to_modify_existing_engine(self):
        source = self.config.source_dir
        source.mkdir()
        (source / ".git").mkdir()

        def command_result(command, **_):
            if "rev-parse" in command:
                return subprocess.CompletedProcess(command, 0, "other-commit\n", "")
            return subprocess.CompletedProcess(command, 0, "", "")

        with patch("deploy.shutil.which", return_value="/fake/tool"):
            with patch.object(deploy, "run", side_effect=command_result) as runner:
                with self.assertRaisesRegex(ValueError, "different commit"):
                    deploy.build(self.config, 2, "86")
                self.assertFalse(any("checkout" in call.args[0] for call in runner.call_args_list))

    def test_mcp_async_worker_profile_and_completion(self):
        response = json.loads(mcp_server.start_generation({"prompt": "fox", "profile": "hyperflow"}))
        job_id = response["job_id"]
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            job = mcp_server.load_job(job_id)
            if job["status"] != "running":
                break
            time.sleep(0.05)
        self.assertEqual(job["status"], "completed", job)
        self.assertEqual(job["profile"], "hyperflow")
        self.assertEqual(job["steps"], 6)
        self.assertTrue(Path(job["output"]).is_file())
        status = json.loads(mcp_server.generation_status({"job_id": job_id}))
        self.assertEqual(status["status"], "completed")
        with deploy.generation_lock(self.config):
            with self.assertRaises(deploy.GenerationBusyError):
                mcp_server.start_generation({"prompt": "second"})

    def test_mcp_worker_failure_is_persisted(self):
        for return_code in (0, 3):
            job_id = "a" * 32
            output = self.root / "missing.webm"
            mcp_server.save_job({
                "id": job_id, "status": "running", "output": str(output),
                "log": str(self.root / "worker.log"), "command": ["/missing"],
            })
            with patch("mcp_server.subprocess.run", return_value=subprocess.CompletedProcess([], return_code)):
                self.assertNotEqual(mcp_server.run_worker(job_id), 0)
            self.assertEqual(mcp_server.load_job(job_id)["status"], "failed")
        with patch("mcp_server.subprocess.run", side_effect=FileNotFoundError("missing")):
            self.assertEqual(mcp_server.run_worker(job_id), 1)
        self.assertIn("could not run", mcp_server.load_job(job_id)["error"])

    def test_mcp_spawn_failure_and_stale_job_status(self):
        with patch("mcp_server.subprocess.Popen", side_effect=OSError("spawn failed")):
            with self.assertRaisesRegex(OSError, "spawn failed"):
                mcp_server.start_generation({"prompt": "fox"})
        jobs = list(mcp_server.JOBS.glob("*.json"))
        self.assertEqual(len(jobs), 1)
        self.assertEqual(json.loads(jobs[0].read_text())["status"], "failed")
        job_id = "b" * 32
        mcp_server.save_job({
            "id": job_id, "status": "running", "output": "missing.webm", "log": "missing.log",
        })
        self.assertEqual(json.loads(mcp_server.generation_status({"job_id": job_id}))["status"], "failed")


if __name__ == "__main__":
    unittest.main()
