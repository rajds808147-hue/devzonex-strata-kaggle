import os
import hashlib
import json
import contextlib
import io
import sys
import tempfile
import tarfile
import unittest
from unittest.mock import patch
from pathlib import Path

from scripts.strata_kaggle import redact, safe_extract_runtime, _sha256, opencode_config_snippet, _cached_model_path, run_streaming, restore_model_cache, _copy_verified


class StrataKaggleTests(unittest.TestCase):
    def test_redacts_strata_key(self):
        text = "API key sk-strata-very-secret123\n"
        self.assertIn("sk-strata-<redacted>", redact(text))
        self.assertNotIn("very-secret123", redact(text))

    def test_sha256(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "f"
            path.write_bytes(b"hello")
            self.assertEqual(_sha256(path), hashlib.sha256(b"hello").hexdigest())

    def test_runtime_extractor_rejects_traversal(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            archive = td_path / "bad.tar"
            with tarfile.open(archive, "w:") as tf:
                info = tarfile.TarInfo("../evil")
                info.size = 1
                import io
                tf.addfile(info, io.BytesIO(b"x"))
            with self.assertRaises(RuntimeError):
                safe_extract_runtime(archive, td_path / "out")
            self.assertFalse((td_path / "evil").exists())

    def test_runtime_extractor_rejects_cross_tree_symlink(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            archive = td_path / "cross-tree.tar"
            with tarfile.open(archive, "w:") as tf:
                info = tarfile.TarInfo("terminal/escape")
                info.type = tarfile.SYMTYPE
                info.linkname = "../../components/engine"
                tf.addfile(info)
            with self.assertRaises(RuntimeError):
                safe_extract_runtime(archive, td_path / "out")


    def test_runtime_extractor_rewrites_internal_absolute_symlink(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            runtime_root = td_path / "strata-root"
            archive = td_path / "runtime.tar"
            with tarfile.open(archive, "w:") as tf:
                for directory in (
                    "terminal/0.2.6",
                    "terminal/0.2.6/bin",
                ):
                    info = tarfile.TarInfo(directory)
                    info.type = tarfile.DIRTYPE
                    tf.addfile(info)

                binary = tarfile.TarInfo("terminal/0.2.6/bin/strata")
                payload = b"strata-binary"
                binary.size = len(payload)
                tf.addfile(binary, io.BytesIO(payload))

                link = tarfile.TarInfo("terminal/current")
                link.type = tarfile.SYMTYPE
                link.linkname = str(runtime_root / "terminal" / "0.2.6")
                tf.addfile(link)

            destination = td_path / "staging"
            with patch("scripts.strata_kaggle.STRATA_ROOT", runtime_root):
                safe_extract_runtime(archive, destination)

            current = destination / "terminal" / "current"
            self.assertTrue(current.is_symlink())
            self.assertEqual(os.readlink(current), "0.2.6")
            self.assertEqual(
                (current / "bin" / "strata").read_bytes(),
                b"strata-binary",
            )

    def test_runtime_extractor_rejects_external_absolute_symlink(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            archive = td_path / "external-link.tar"
            with tarfile.open(archive, "w:") as tf:
                link = tarfile.TarInfo("terminal/escape")
                link.type = tarfile.SYMTYPE
                link.linkname = "/etc/passwd"
                tf.addfile(link)

            with patch("scripts.strata_kaggle.STRATA_ROOT", td_path / "strata-root"):
                with self.assertRaisesRegex(RuntimeError, "Unsafe absolute link"):
                    safe_extract_runtime(archive, td_path / "out")

    def test_cached_model_path_selects_expected_model(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            model_dir = root / "models" / "gyro-Gyro-S"
            model_dir.mkdir(parents=True)
            (model_dir / "model.gguf").write_bytes(b"model")
            found = _cached_model_path(root, "gyro", "gyro-s")
            self.assertEqual(found, model_dir)


    def test_run_streaming_prints_subprocess_output(self):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            result = run_streaming(
                [sys.executable, "-c", "print('progress-visible'); print('done')"],
                timeout=10,
            )
        self.assertIn("progress-visible", buffer.getvalue())
        self.assertIn("done", result.stdout)


    def test_run_streaming_reports_heartbeat(self):
        with tempfile.TemporaryDirectory() as td:
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                result = run_streaming(
                    [sys.executable, "-c", "import time; time.sleep(0.7)"],
                    timeout=10,
                    heartbeat_interval=0.1,
                    heartbeat_label="test launch",
                    progress_paths=[Path(td)],
                )
            self.assertEqual(result.returncode, 0)
            self.assertIn("test launch still running", buffer.getvalue())
            self.assertIn("0.00 GiB", buffer.getvalue())


    def test_copy_verified_reports_byte_progress_events(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "source.bin"
            dst = root / "dest.bin"
            payload = b"progress-bytes-123"
            src.write_bytes(payload)
            events = []

            _copy_verified(
                src,
                dst,
                lambda amount, path, event: events.append((amount, path, event)),
            )

            self.assertEqual(dst.read_bytes(), payload)
            self.assertEqual(
                sum(amount for amount, _path, event in events if event == "progress"),
                len(payload),
            )
            self.assertEqual(events[0][2], "start")
            self.assertEqual(events[-1][2], "complete")

    def test_restore_model_cache_copy_mode_reports_byte_progress(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            input_root = root / "input" / "datasets"
            dataset = input_root / "test-owner" / "strata-model-gyro-gyro-s"
            dataset.mkdir(parents=True)
            payload = b"model-progress-data"
            flattened = dataset / "0001__model.gguf"
            flattened.write_bytes(payload)
            manifest = {
                "format": "devzonex.strata-model-cache.v1",
                "model": {"family": "gyro", "variant": "gyro-s"},
                "files": [{
                    "dataset_name": flattened.name,
                    "relative_path": "models/gyro-Gyro-S/model.gguf",
                    "size": len(payload),
                }],
            }
            (dataset / "manifest.json").write_text(
                __import__("json").dumps(manifest), encoding="utf-8"
            )
            output = io.StringIO()
            with patch("scripts.strata_kaggle.INPUT_ROOT", input_root):
                with contextlib.redirect_stdout(output):
                    restored = restore_model_cache(
                        "test-owner",
                        "strata-model-gyro-gyro-s",
                        root / "local-model",
                        family="gyro",
                        variant="gyro-s",
                        restore_mode="copy",
                    )

            self.assertTrue(restored)
            self.assertIn("Model restore:", output.getvalue())
            self.assertIn("100.0%", output.getvalue())
            self.assertIn("MiB/s", output.getvalue())

    def test_restore_model_cache_symlink_mode_avoids_copy(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            input_root = root / "input" / "datasets"
            dataset = input_root / "test-owner" / "strata-model-gyro-gyro-s"
            dataset.mkdir(parents=True)
            payload = b"model-bytes"
            flattened = dataset / "0001__model.gguf"
            flattened.write_bytes(payload)
            manifest = {
                "format": "devzonex.strata-model-cache.v1",
                "model": {"family": "gyro", "variant": "gyro-s"},
                "files": [{
                    "dataset_name": flattened.name,
                    "relative_path": "models/gyro-Gyro-S/model.gguf",
                    "size": len(payload),
                }],
            }
            (dataset / "manifest.json").write_text(__import__("json").dumps(manifest), encoding="utf-8")
            target_root = root / "local-model"
            with patch("scripts.strata_kaggle.INPUT_ROOT", input_root):
                restored = restore_model_cache(
                    "test-owner", "strata-model-gyro-gyro-s", target_root,
                    family="gyro", variant="gyro-s", restore_mode="symlink",
                )
            linked = target_root / "models" / "gyro-Gyro-S" / "model.gguf"
            self.assertTrue(restored)
            self.assertTrue(linked.is_symlink())
            self.assertEqual(linked.read_bytes(), payload)
            self.assertEqual(linked.resolve(), flattened.resolve())

    def test_open_code_snippet_has_provider_wrapper_and_no_key(self):
        value = opencode_config_snippet("https://sample.trycloudflare.com", "qwen3.8-flash-next-gyro-gyro-s")
        import json
        parsed = json.loads(value)
        self.assertIn("strata", parsed)
        self.assertEqual(parsed["strata"]["settings"]["apiKey"], "{file:~/.config/opencode/strata-key.txt}")
        self.assertEqual(
            parsed["strata"]["models"]["qwen3.8-flash-next-gyro-gyro-s"]["reasoningEffort"],
            "none",
        )
        self.assertNotIn("sk-strata-", value)

    def test_official_filename_symlink_points_at_real_file(self):
        from scripts.strata_kaggle import ensure_official_filename_symlink
        with tempfile.TemporaryDirectory() as td:
            model_dir = Path(td)
            real = model_dir / "Qwen3.8-Flash-Next-Gyro-S-abliterated-TQ1_0.gguf"
            real.write_bytes(b"weights")
            link = ensure_official_filename_symlink(model_dir)
            self.assertTrue(link.is_symlink())
            self.assertEqual(link.name, "Qwen3.8-Flash-Next-Gyro-S-TQ1_0.gguf")
            self.assertFalse(os.path.isabs(os.readlink(link)))
            self.assertEqual(link.resolve(), real.resolve())
            self.assertEqual(link.stat().st_size, 7)
            # Idempotent.
            ensure_official_filename_symlink(model_dir)
            self.assertEqual(link.resolve(), real.resolve())
            # Existing real official file is left alone.
            (model_dir / "other").mkdir()
            second = model_dir / "Qwen3.8-Flash-Next-Gyro-S-TQ1_0.gguf"
            second.unlink()
            second.write_bytes(b"official")
            ensure_official_filename_symlink(model_dir)
            self.assertEqual(second.read_bytes(), b"official")

    def test_seed_run_config_aliases_merges_and_preserves(self):
        from scripts.strata_kaggle import seed_run_config_aliases
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            path = root / "strata-gyro-gyro-s.json"
            path.write_text(json.dumps({"model": "gyro-s", "args": ["--x"]}), encoding="utf-8")
            seed_run_config_aliases("gyro", "gyro-s", ["qwen3.8-27b"], root=root)
            first = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(first["aliases"], ["qwen3.8-27b"])
            self.assertEqual(first["model"], "gyro-s")
            self.assertEqual(first["args"], ["--x"])
            seed_run_config_aliases("gyro", "gyro-s", ["extra", "qwen3.8-27b"], root=root)
            second = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(second["aliases"], ["qwen3.8-27b", "extra"])
            self.assertEqual(second["args"], ["--x"])

    def test_parse_props_context_strict(self):
        from scripts.strata_kaggle import parse_props_context
        self.assertEqual(parse_props_context({"default_generation_settings": {"n_ctx": 131072}}), 131072)
        self.assertEqual(parse_props_context({"n_ctx": 131072, "context_length": 131072}), 131072)
        self.assertEqual(parse_props_context({"n_ctx": 32768}), 32768)
        with self.assertRaises(ValueError):
            parse_props_context({"n_ctx": 131072, "context_length": 65536})
        with self.assertRaises(ValueError):
            parse_props_context({"n_ctx": "131072"})
        with self.assertRaises(ValueError):
            parse_props_context({})
        with self.assertRaises(ValueError):
            parse_props_context({"n_ctx": True})

    def test_redact_hides_registered_secret_and_api_key_line(self):
        from scripts.strata_kaggle import register_secret
        register_secret("0123456789abcdef-secret-value")
        text = "token=0123456789abcdef-secret-value\napi_key: anothersecret123\nAuthorization: Bearer zzz"
        cleaned = redact(text)
        self.assertNotIn("0123456789abcdef-secret-value", cleaned)
        self.assertNotIn("anothersecret123", cleaned)
        self.assertNotIn(" zzz", cleaned)

    def test_load_secrets_env_redacts_values(self):
        from scripts.strata_kaggle import load_secrets_env
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "secrets.env"
            path.write_text("API_KEY=abcdef0123456789xyz\nPUBLIC_HOSTNAME=qwen-worker.screenshare.bond\n", encoding="utf-8")
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                values = load_secrets_env(path)
            self.assertEqual(values["PUBLIC_HOSTNAME"], "qwen-worker.screenshare.bond")
            self.assertNotIn("abcdef0123456789xyz", buffer.getvalue())
            self.assertNotIn("abcdef0123456789xyz", redact("leaked abcdef0123456789xyz"))

    def test_launch_args_include_required_flags(self):
        from scripts.strata_kaggle import _launch_args
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            model_dir = root / "models" / "gyro-Gyro-S"
            model_dir.mkdir(parents=True)
            (model_dir / "Qwen3.8-Flash-Next-Gyro-S-abliterated-TQ1_0.gguf").write_bytes(b"x")
            args = _launch_args("gyro", "gyro-s", "131072", "off", "0,1", root,
                                access="local", port=8080, kv="int8",
                                api_key_env="STRATA_API_KEY", extra=["kv-resident=32768"])
            self.assertIn("--model-path", args)
            self.assertIn(str(model_dir), args)
            self.assertIn("--data-dir", args)
            self.assertIn("--access", args)
            self.assertEqual(args[args.index("--access") + 1], "local")
            self.assertEqual(args[args.index("--port") + 1], "8080")
            self.assertEqual(args[args.index("--context") + 1], "131072")
            self.assertEqual(args[args.index("--vision") + 1], "off")
            self.assertEqual(args[args.index("--mtp") + 1], "off")
            self.assertEqual(args[args.index("--kv") + 1], "int8")
            self.assertEqual(args[args.index("--api-key-env") + 1], "STRATA_API_KEY")
            self.assertIn("kv-resident=32768", args)
            self.assertEqual(args[args.index("--gpu") + 1], "0,1")

    def test_verify_public_endpoint_uses_explicit_key_and_checks_alias(self):
        import scripts.strata_kaggle as sk
        key = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
        os.environ["TEST_STRATA_KEY"] = key
        try:
            class FakeResponse:
                def __init__(self, status, payload):
                    self.status_code = status
                    self._payload = payload
                    self.ok = 200 <= status < 300
                    self.text = json.dumps(payload)
                def json(self):
                    return self._payload

            calls = []
            def fake_get(url, **kwargs):
                calls.append(("GET", url, kwargs.get("headers")))
                if "Authorization" not in (kwargs.get("headers") or {}):
                    return FakeResponse(401, {"error": "auth"})
                return FakeResponse(200, {"data": [{"id": "qwen3.8-27b"}]})
            def fake_post(url, **kwargs):
                calls.append(("POST", url, kwargs.get("headers")))
                return FakeResponse(200, {"choices": [{"message": {"content": "Strata connection working."}}]})

            out = io.StringIO()
            with patch("requests.get", fake_get), patch("requests.post", fake_post):
                with contextlib.redirect_stdout(out):
                    result = sk.verify_public_endpoint("https://example.test", expected_model="qwen3.8-27b",
                                                       api_key_env="TEST_STRATA_KEY")
            self.assertEqual(result["model_id"], "qwen3.8-27b")
            printed = out.getvalue()
            self.assertNotIn(key, printed)
            self.assertIn("API key was not printed", printed)
            self.assertTrue(any(c[0] == "GET" and c[2] is None for c in calls))
            # Missing alias fails.
            with patch("requests.get", fake_get), patch("requests.post", fake_post):
                with self.assertRaises(RuntimeError):
                    sk.verify_public_endpoint("https://example.test", expected_model="other-model",
                                              api_key_env="TEST_STRATA_KEY")
        finally:
            os.environ.pop("TEST_STRATA_KEY", None)

    def test_opencode_snippet_context_is_128k(self):
        value = opencode_config_snippet("https://example.test", "qwen3.8-27b")
        parsed = json.loads(value)
        limit = parsed["strata"]["models"]["qwen3.8-27b"]["limit"]
        self.assertEqual(limit["context"], 131072)

    def test_start_named_tunnel_rewrites_credentials_and_never_prints_them(self):
        import scripts.strata_kaggle as sk
        with tempfile.TemporaryDirectory() as td:
            secrets = Path(td)
            cred = secrets / "tunnel-credentials.json"
            cred.write_text('{"AccountTag":"acct","TunnelSecret":"supersecretvalue123","TunnelID":"tid"}', encoding="utf-8")
            (secrets / "cloudflared.yml").write_text(
                "tunnel: qwen38-worker\ncredentials-file: /tmp/replaced-by-cell5.json\ningress:\n  - hostname: qwen-worker.screenshare.bond\n    service: http://127.0.0.1:8080\n  - service: http_status:404\n",
                encoding="utf-8")
            class FakeResponse:
                status_code = 200
            out = io.StringIO()
            with patch("requests.get", return_value=FakeResponse()):
                with contextlib.redirect_stdout(out):
                    result = sk.start_named_tunnel(secrets, expected_hostname="qwen-worker.screenshare.bond")
            self.assertEqual(result["hostname"], "qwen-worker.screenshare.bond")
            self.assertFalse(result["started"])
            runtime = Path("/tmp/cloudflared-runtime.yml").read_text(encoding="utf-8")
            self.assertIn("credentials-file: " + str(cred.resolve()), runtime)
            self.assertNotIn("/tmp/replaced-by-cell5.json", runtime)
            self.assertNotIn("supersecretvalue123", out.getvalue())
            self.assertNotIn("supersecretvalue123", sk.redact("x supersecretvalue123 y"))
            Path("/tmp/cloudflared-runtime.yml").unlink(missing_ok=True)

    def test_ensure_pack_matches_source_removes_other_build(self):
        import scripts.strata_kaggle as sk
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            model_dir = root / "models" / "gyro-Gyro-S"
            model_dir.mkdir(parents=True)
            model = model_dir / "model.gguf"
            model.write_bytes(b"new-weights")
            pack = root / "packs" / "gyro-gyro-s"
            pack.mkdir(parents=True)
            (pack / "experts.bin").write_bytes(b"old")
            self.assertTrue(sk.ensure_pack_matches_source(root, "gyro", "gyro-s", model_dir))
            self.assertFalse(pack.exists())
            pack.mkdir(parents=True)
            (pack / "experts.bin").write_bytes(b"x")
            sk.record_pack_source(root, "gyro", "gyro-s", model_dir)
            self.assertFalse(sk.ensure_pack_matches_source(root, "gyro", "gyro-s", model_dir))
            self.assertTrue(pack.exists())


    def test_install_strata_pins_feed_when_version_given(self):
        import scripts.strata_kaggle as sk
        calls = []
        class Result:
            returncode = 0
            stdout = "strata 0.2.33\n"
        with tempfile.TemporaryDirectory() as td:
            def fake_run(cmd, **kwargs):
                calls.append((cmd, kwargs.get("env")))
                return Result()
            def fake_which(name):
                return "/root/.local/bin/strata" if any(c[0][0] in ("sh",) for c in calls) else None
            with patch.object(sk, "run_command", fake_run), patch.object(sk.shutil, "which", fake_which):
                sk.install_strata_if_missing(version="v0.2.33")
        sh_calls = [c for c in calls if c[0][0] == "sh"]
        self.assertTrue(sh_calls)
        env = sh_calls[0][1]
        self.assertEqual(env["STRATA_FEED"], "https://github.com/Niko1221/Strata/releases/download/v0.2.33")
        self.assertEqual(env["STRATA_UPDATE_FEED"], "https://github.com/Niko1221/Strata/releases/download/v0.2.33/strata-feed.json")

    def test_verify_long_context_calibrates_and_retries_when_short(self):
        import scripts.strata_kaggle as sk
        key = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
        os.environ["TEST_STRATA_KEY"] = key
        try:
            class FakeResponse:
                status_code = 200
                ok = True
                text = ""
                def __init__(self, payload):
                    self._payload = payload
                def json(self):
                    return self._payload

            posts = []
            def fake_post(url, **kwargs):
                payload = kwargs["json"]
                chars = len(payload["messages"][0]["content"])
                posts.append((chars, payload.get("max_tokens")))
                if len(posts) == 1:  # calibration
                    return FakeResponse({"usage": {"prompt_tokens": int(chars / 6.0)}})
                if len(posts) == 2:  # deliberately short measurement
                    return FakeResponse({"usage": {"prompt_tokens": 69000},
                                         "choices": [{"message": {"content": "READY"}}]})
                return FakeResponse({"usage": {"prompt_tokens": 71001},
                                     "choices": [{"message": {"content": "READY"}}]})

            out = io.StringIO()
            with patch("requests.post", fake_post):
                with contextlib.redirect_stdout(out):
                    result = sk.verify_long_context("https://example.test", "qwen3.8-27b",
                                                    api_key_env="TEST_STRATA_KEY",
                                                    required_prompt_tokens=70000, timeout=60)
            self.assertEqual(result["prompt_tokens"], 71001)
            self.assertEqual(len(posts), 3)
            self.assertGreater(posts[2][0], posts[1][0])
            self.assertNotIn(key, out.getvalue())
        finally:
            os.environ.pop("TEST_STRATA_KEY", None)


if __name__ == "__main__":
    unittest.main()
