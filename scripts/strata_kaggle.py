"""Guided Kaggle helpers for running Strata-supported models safely."""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import platform
import posixpath
import re
import shutil
import signal
import queue
import threading
import subprocess
import sys
import tarfile
import time
from pathlib import Path, PurePosixPath
from typing import Any, Callable

WORKING = Path("/kaggle/working")
INPUT_ROOT = Path("/kaggle/input/datasets")
STRATA_ROOT = Path("/root/.local/share/strata")
STRATA_BIN = Path("/root/.local/bin/strata")
CLOUDFLARED_BIN = Path("/root/.local/bin/cloudflared")

#: The context the worker must report exactly. The gateway refuses a worker that
#: reports anything else, so this is asserted rather than negotiated.
CONTEXT_TARGET = 131072

#: Public model id the gateway advertises; seeded into the Strata run config as an
#: alias before the first launch so the engine serves this name.
MODEL_ALIAS = "qwen3.8-27b"

#: Secrets registered here are scrubbed from every line this module prints.
_EXTRA_SECRETS: set[str] = set()


def log(message: str) -> None:
    print("[DevZoneX Strata] " + message, flush=True)


def register_secret(value: str | None) -> None:
    """Remember a secret so no printed line can ever contain it. Never prints it."""
    value = (value or "").strip()
    if len(value) >= 8:
        _EXTRA_SECRETS.add(value)


def redact(text: str) -> str:
    text = re.sub(r"sk-strata-[A-Za-z0-9._~-]+", "sk-strata-<redacted>", text)
    text = re.sub(r"(?i)(authorization\s*:\s*bearer\s+)\S+", r"\1<redacted>", text)
    text = re.sub(r"(?i)(KAGGLE_API_TOKEN\s*=\s*)\S+", r"\1<redacted>", text)
    text = re.sub(r"(?i)(api[_-]?key\s*[=:]\s*)\S+", r"\1<redacted>", text)
    for secret in sorted(_EXTRA_SECRETS, key=len, reverse=True):
        if secret in text:
            text = text.replace(secret, "<redacted>")
    return text


def load_secrets_env(path: Path) -> dict[str, str]:
    """Read a mounted ``KEY=VALUE`` secrets file without printing any value.

    Every value is registered for redaction first, so a later traceback or command
    echo cannot leak it. Returns only the parsed mapping (callers must not print it).
    """
    values: dict[str, str] = {}
    raw = Path(path).read_text(encoding="utf-8", errors="replace")
    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if not key:
            continue
        register_secret(value)
        values[key] = value
    log("Loaded " + str(len(values)) + " secret value(s) from " + str(Path(path).parent.name) +
        " (values hidden).")
    return values


def find_input_file(slug: str, name: str) -> Path | None:
    """Locate ``name`` inside an attached private dataset named ``slug``."""
    roots = [INPUT_ROOT / slug, Path("/kaggle/input") / slug]
    if INPUT_ROOT.exists():
        roots += [p for p in INPUT_ROOT.rglob(slug) if p.is_dir()]
    if Path("/kaggle/input").exists():
        roots += [p for p in Path("/kaggle/input").rglob(slug) if p.is_dir()]
    for root in roots:
        candidate = root / name
        if candidate.is_file():
            return candidate
    if Path("/kaggle/input").exists():
        for candidate in Path("/kaggle/input").rglob(name):
            if candidate.parent.name == slug:
                return candidate
    return None


def find_input_dir(slug: str) -> Path | None:
    """Locate an attached private dataset folder by its slug."""
    roots = [INPUT_ROOT / slug, Path("/kaggle/input") / slug]
    for root in roots:
        if root.is_dir():
            return root
    for base in (INPUT_ROOT, Path("/kaggle/input")):
        if not base.exists():
            continue
        for candidate in base.rglob(slug):
            if candidate.is_dir():
                return candidate
    return None


def run_command(command: list[str], *, check: bool = True, timeout: int | None = None,
                env: dict[str, str] | None = None, capture: bool = True) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        command, text=True, stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.STDOUT if capture else None, env=env,
        timeout=timeout, check=False,
    )
    output = (result.stdout or "") if capture else ""
    safe_output = redact(output)
    if safe_output.strip():
        print(safe_output, end="" if safe_output.endswith("\n") else "\n", flush=True)
    if check and result.returncode != 0:
        raise RuntimeError("Command failed (" + str(result.returncode) + "): " +
                           " ".join(command) + "\n" + safe_output[-5000:])
    return result


def kaggle_env(username: str, secret_name: str = "KAGGLE_API_TOKEN") -> dict[str, str]:
    if not username or username.lower().startswith("your-"):
        raise ValueError("Set KAGGLE_USERNAME in the notebook configuration cell.")
    try:
        from kaggle_secrets import UserSecretsClient
        token = UserSecretsClient().get_secret(secret_name).strip()
    except Exception as exc:
        raise RuntimeError(
            "Kaggle Secret " + secret_name + " was not available. Add it in Add-ons > Secrets, "
            "enable notebook access, and rerun. Do not paste the token into notebook code."
        ) from exc
    if not token:
        raise RuntimeError("Kaggle Secret " + secret_name + " is empty.")
    # Keep credentials outside the saved notebook workspace and never print the token.
    home = Path("/tmp/devzonex-kaggle-home")
    config = home / ".kaggle"
    config.mkdir(parents=True, exist_ok=True)
    token_path = config / "access_token"
    token_path.write_text(token + "\n", encoding="utf-8")
    token_path.chmod(0o600)
    env = os.environ.copy()
    env.update({
        "HOME": str(home),
        "TMPDIR": "/kaggle/working/tmp",
        "XDG_CACHE_HOME": str(home / ".cache"),
        "KAGGLE_CONFIG_DIR": str(config),
        "KAGGLE_USERNAME": username,
    })
    Path(env["TMPDIR"]).mkdir(parents=True, exist_ok=True)
    Path(env["XDG_CACHE_HOME"]).mkdir(parents=True, exist_ok=True)
    os.environ["KAGGLE_CONFIG_DIR"] = str(config)
    os.environ["KAGGLE_USERNAME"] = username
    os.environ["TMPDIR"] = env["TMPDIR"]
    os.environ["XDG_CACHE_HOME"] = env["XDG_CACHE_HOME"]
    log("Kaggle Secret loaded into a temporary credential directory (value hidden).")
    return env


def install_kaggle_cli(env: dict[str, str] | None = None) -> None:
    run_command([sys.executable, "-m", "pip", "install", "--quiet", "--upgrade", "kaggle"],
                timeout=900, env=env)
    run_command(["kaggle", "--version"], timeout=60, env=env)


def _directory_snapshot(path: Path) -> tuple[int, int]:
    """Return file count and total bytes without following symlinks."""
    count = 0
    size = 0
    if not path.exists():
        return count, size
    for root, dirs, files in os.walk(path, followlinks=False):
        dirs[:] = [d for d in dirs if not (Path(root) / d).is_symlink()]
        for name in files:
            file_path = Path(root) / name
            try:
                if file_path.is_symlink():
                    continue
                stat = file_path.stat()
                count += 1
                size += stat.st_size
            except OSError:
                continue
    return count, size


def run_streaming(command: list[str], *, check: bool = True, timeout: int | None = None,
                  env: dict[str, str] | None = None,
                  heartbeat_interval: float | None = None,
                  heartbeat_label: str = "Command",
                  progress_paths: list[Path] | None = None) -> subprocess.CompletedProcess[str]:
    """Run a command while streaming output and reporting real directory-size heartbeats."""
    child_env = os.environ.copy()
    if env:
        child_env.update(env)
    child_env.setdefault("PYTHONUNBUFFERED", "1")
    child_env.setdefault("PYTHONIOENCODING", "utf-8")
    process = subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=child_env,
        bufsize=8192, start_new_session=True,
    )
    if process.stdout is None:
        raise RuntimeError("Could not capture process output.")
    output_queue: queue.Queue[bytes | None] = queue.Queue()
    captured: list[str] = []

    def pump() -> None:
        pending = bytearray()
        try:
            while True:
                chunk = process.stdout.read1(4096)
                if not chunk:
                    break
                pending.extend(chunk)
                while True:
                    split_at = next((i for i, byte in enumerate(pending) if byte in (10, 13)), None)
                    if split_at is None:
                        break
                    separator = pending[split_at]
                    piece = bytes(pending[:split_at + 1])
                    del pending[:split_at + 1]
                    # Combine CRLF into one newline event.
                    if separator == 13 and pending[:1] == b"\n":
                        piece += b"\n"
                        del pending[:1]
                    output_queue.put(piece)
            if pending:
                output_queue.put(bytes(pending))
        finally:
            output_queue.put(None)

    reader = threading.Thread(target=pump, daemon=True)
    reader.start()
    deadline = time.monotonic() + timeout if timeout is not None else None
    last_heartbeat = time.monotonic()
    previous_snapshots: dict[str, tuple[int, int]] = {}
    reached_eof = False
    try:
        while not reached_eof:
            if deadline is not None and time.monotonic() >= deadline and process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                raise TimeoutError(
                    f"Command timed out after {timeout}s: {' '.join(command)}. "
                    f"Recent output: {redact(''.join(captured)[-3000:])}"
                )
            try:
                item = output_queue.get(timeout=0.5)
            except queue.Empty:
                now = time.monotonic()
                if heartbeat_interval and now - last_heartbeat >= heartbeat_interval and process.poll() is None:
                    details = []
                    for path in progress_paths or []:
                        count, size = _directory_snapshot(path)
                        label = str(path)
                        current = (count, size)
                        previous = previous_snapshots.get(label)
                        change = ""
                        if previous is not None:
                            delta = size - previous[1]
                            if delta > 0:
                                change = f", +{delta / (1024**2):.1f} MiB since last check"
                        details.append(f"{path}: {count} files, {size / (1024**3):.2f} GiB{change}")
                        previous_snapshots[label] = current
                    print(f"[DevZoneX Strata] {heartbeat_label} still running ({int(now - (deadline - timeout)) if deadline and timeout else int(now - last_heartbeat)}s elapsed)."
                          + (("\n  " + "\n  ".join(details)) if details else ""), flush=True)
                    last_heartbeat = now
                continue
            if item is None:
                reached_eof = True
                continue
            text_piece = item.decode("utf-8", errors="replace")
            safe_piece = redact(text_piece)
            captured.append(text_piece)
            if text_piece.endswith("\r") and not text_piece.endswith("\r\n"):
                print("\r" + safe_piece.rstrip("\r"), end="", flush=True)
            else:
                print(safe_piece, end="" if safe_piece.endswith("\n") else "\n", flush=True)
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        reader.join(timeout=2)
        process.stdout.close()

    output = redact("".join(captured))
    completed = subprocess.CompletedProcess(command, process.returncode, output, None)
    if check and completed.returncode != 0:
        raise RuntimeError(
            f"Command failed ({completed.returncode}): {' '.join(command)}\n"
            + output[-5000:]
        )
    return completed


def _gpu_names() -> list[str]:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            text=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            timeout=20, check=True,
        )
        return [line.strip() for line in result.stdout.splitlines() if line.strip()]
    except Exception:
        return []


def hardware_summary() -> dict[str, Any]:
    return {"platform": platform.platform(), "machine": platform.machine(), "gpu_names": _gpu_names()}


def default_gpu_list() -> str:
    names = _gpu_names()
    return ",".join(str(i) for i in range(len(names))) if names else "0"


def find_attached_dataset(owner: str, slug: str, marker: str | None = None) -> Path | None:
    """Locate a dataset attached to the kernel, across Kaggle mount layouts.

    Newer kernels mount datasets under ``/kaggle/input/<owner>/<slug>`` or
    ``/kaggle/input/datasets/<owner>/<slug>``; some mounts flatten to
    ``/kaggle/input/<slug>``. All are searched, preferring the explicit owner.
    """
    bases = [INPUT_ROOT, Path("/kaggle/input")]
    for base in bases:
        for candidate in (base / owner / slug, base / slug, base / "datasets" / owner / slug):
            if candidate.is_dir() and (marker is None or (candidate / marker).is_file()):
                return candidate
    marker_name = marker or "dataset-metadata.json"
    for base in bases:
        if not base.exists():
            continue
        try:
            candidates = list(base.rglob(marker_name))
        except OSError:
            continue
        for candidate in candidates:
            parent = candidate.parent
            if parent.name == slug and (parent.parent.name == owner or owner in parent.parts):
                return parent
    return None


def safe_extract_runtime(archive: Path, destination: Path) -> None:
    """Safely extract runtime paths, normalizing internal absolute symlinks.

    Runtime archives created from STRATA_ROOT can contain absolute symlinks
    such as terminal/current -> /root/.local/share/strata/terminal/<version>.
    Rewrite those to archive-relative links, but only when the target remains
    inside STRATA_ROOT and within the same allowed top-level runtime tree.
    """
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    runtime_root = Path(STRATA_ROOT).absolute()

    with tarfile.open(archive, "r:") as tf:
        members = tf.getmembers()
        for member in members:
            name = PurePosixPath(member.name)
            if name.is_absolute() or ".." in name.parts:
                raise RuntimeError("Unsafe path in runtime archive: " + member.name)
            if not name.parts or name.parts[0] not in {"terminal", "components", "tools"}:
                raise RuntimeError("Unexpected runtime archive path: " + member.name)

            if not (member.issym() or member.islnk()):
                continue

            link_text = member.linkname
            if os.path.isabs(link_text):
                # Absolute links are only accepted when their target is inside
                # the known Strata runtime root. Convert that target back to
                # a path relative to the archive's top-level tree.
                absolute_target = Path(os.path.normpath(link_text))
                try:
                    archive_target = absolute_target.relative_to(runtime_root)
                except ValueError as exc:
                    raise RuntimeError(
                        "Unsafe absolute link in runtime archive: " + member.name
                    ) from exc

                resolved = PurePosixPath(archive_target.as_posix())
                if (
                    not resolved.parts
                    or resolved.parts[0] != name.parts[0]
                    or ".." in resolved.parts
                ):
                    raise RuntimeError(
                        "Unsafe absolute/cross-tree link in runtime archive: "
                        + member.name
                    )

                if member.issym():
                    # Symlinks are relative to the link's containing directory.
                    member.linkname = posixpath.relpath(
                        resolved.as_posix(),
                        start=name.parent.as_posix(),
                    )
                else:
                    # Tar hard-link targets are relative to archive root.
                    member.linkname = resolved.as_posix()
                continue

            link = PurePosixPath(link_text)
            if member.issym():
                resolved = PurePosixPath(
                    posixpath.normpath(str(name.parent / link))
                )
            else:
                resolved = PurePosixPath(posixpath.normpath(str(link)))
            if (
                not resolved.parts
                or resolved.parts[0] != name.parts[0]
                or ".." in resolved.parts
            ):
                raise RuntimeError(
                    "Unsafe cross-tree link in runtime archive: " + member.name
                )

        tf.extractall(destination, members=members, filter="data")



def _remove_existing_path(path: Path) -> None:
    """Remove a directory/file/symlink safely before atomically installing staged runtime files."""
    if path.is_symlink() or path.is_file():
        path.unlink(missing_ok=True)
    elif path.exists():
        shutil.rmtree(path)

def restore_runtime_cache(owner: str, slug: str) -> bool:
    ds = find_attached_dataset(owner, slug, "strata-runtime-cache.bin")
    if not ds:
        log("Runtime cache not attached; Strata will be installed if needed.")
        return False
    archive = ds / "strata-runtime-cache.bin"
    if not archive.is_file():
        log("Runtime archive missing; skipping runtime restore.")
        return False
    checksum = ds / "strata-runtime-cache.bin.sha256"
    if checksum.is_file():
        expected = checksum.read_text(encoding="utf-8").strip().split()[0]
        if _sha256(archive) != expected:
            raise RuntimeError("Runtime cache checksum mismatch; refusing extraction.")

    manifest = ds / "runtime-manifest.json"
    meta: dict[str, Any] = {}
    if manifest.is_file():
        meta = json.loads(manifest.read_text(encoding="utf-8"))
        if meta.get("machine") and meta["machine"] != platform.machine():
            log("Runtime machine differs from cached build; skipping cache restore.")
            return False
        saved_gpus = meta.get("gpu_names") or []
        current_gpus = _gpu_names()
        if saved_gpus and current_gpus and saved_gpus != current_gpus:
            log("GPU differs from cache; restoring terminal but Strata may need a compatible engine.")

    # Avoid overwriting an executable currently being used by a Strata service/CLI.
    # If the installed runtime matches this cache, reuse it without extracting over it.
    os.environ["PATH"] = "/root/.local/bin:" + os.environ.get("PATH", "")
    existing_version = None
    if shutil.which("strata"):
        probe = subprocess.run(["strata", "--version"], text=True, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, timeout=60, check=False)
        existing_version = (probe.stdout or "").strip().splitlines()[0] if probe.stdout else None
    cached_version = str(meta.get("strata_version", "")).strip()
    engine_dirs = [str(x) for x in meta.get("engine_dirs", [])]
    engine_cache_ok = bool(engine_dirs) and all(
        (STRATA_ROOT / "components" / "engine" / name).is_dir() for name in engine_dirs
    )
    if (existing_version and cached_version and existing_version == cached_version
            and STRATA_BIN.exists() and engine_cache_ok):
        log("A matching Strata terminal and engine are already installed; reusing them without extraction to avoid overwriting a busy Python executable.")
        return True

    if shutil.which("strata"):
        log("Stopping any existing Strata server before replacing its runtime files…")
        stopped = subprocess.run(["strata", "launch", "--stop"], text=True,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 timeout=90, check=False)
        if stopped.stdout and stopped.stdout.strip():
            print(redact(stopped.stdout), flush=True)
        # The CLI can report that nothing was running; that is not a failure.
        time.sleep(1)

    log("Verifying and extracting Strata runtime cache into a staging directory…")
    staging_root = Path("/root/.local/share/strata-restore-staging")
    if staging_root.exists():
        shutil.rmtree(staging_root)
    staging_root.mkdir(parents=True, exist_ok=True)
    safe_extract_runtime(archive, staging_root)

    staged_terminal = staging_root / "terminal"
    staged_components = staging_root / "components"
    if not staged_terminal.is_dir() or not staged_components.is_dir():
        shutil.rmtree(staging_root, ignore_errors=True)
        raise RuntimeError("Runtime archive must contain terminal/ and components/ directories.")
    staged_bin = staged_terminal / "current" / "bin" / "strata"
    if not staged_bin.exists():
        matches = sorted(staged_terminal.glob("*/bin/strata"))
        if not matches:
            shutil.rmtree(staging_root, ignore_errors=True)
            raise RuntimeError("No strata executable found in runtime archive.")

    STRATA_ROOT.mkdir(parents=True, exist_ok=True)
    # Replace only after staging has extracted and validated successfully.
    for part in ("terminal", "components"):
        old_path = STRATA_ROOT / part
        _remove_existing_path(old_path)
        os.replace(staging_root / part, old_path)
    staged_tools = staging_root / "tools"
    if staged_tools.is_dir():
        tools_root = STRATA_ROOT / "tools"
        tools_root.mkdir(parents=True, exist_ok=True)
        for tool in staged_tools.iterdir():
            target = tools_root / tool.name
            if target.exists() or target.is_symlink():
                target.unlink()
            os.replace(tool, target)
    shutil.rmtree(staging_root, ignore_errors=True)

    STRATA_BIN.parent.mkdir(parents=True, exist_ok=True)
    target = STRATA_ROOT / "terminal" / "current" / "bin" / "strata"
    if not target.exists():
        matches = sorted((STRATA_ROOT / "terminal").glob("*/bin/strata"))
        if not matches:
            raise RuntimeError("No strata executable found in restored runtime cache.")
        target = matches[-1]
    STRATA_BIN.unlink(missing_ok=True)
    STRATA_BIN.symlink_to(target)
    os.environ["PATH"] = "/root/.local/bin:" + os.environ.get("PATH", "")
    run_command([str(STRATA_BIN), "--version"], timeout=60)
    saved_cloudflared = STRATA_ROOT / "tools" / "cloudflared"
    if saved_cloudflared.is_file() and not CLOUDFLARED_BIN.exists():
        CLOUDFLARED_BIN.parent.mkdir(parents=True, exist_ok=True)
        saved_cloudflared.chmod(0o755)
        CLOUDFLARED_BIN.symlink_to(saved_cloudflared)
    log("Runtime cache restore completed.")
    return True


def install_strata_if_missing(version: str | None = None) -> None:
    """Install Strata if absent. ``version`` pins the release tag (e.g. "v0.2.33").

    Pinning keeps the engine/control pair reproducible; the feed the pinned
    installer reads still supplies the engine component.
    """
    os.environ["PATH"] = "/root/.local/bin:" + os.environ.get("PATH", "")
    if shutil.which("strata"):
        run_command(["strata", "--version"], timeout=60)
        return
    installer = Path("/tmp/strata-install.sh")
    base = ("https://github.com/Niko1221/Strata/releases/download/" + version
            if version else "https://github.com/Niko1221/Strata/releases/latest/download")
    url = base + "/install.sh"
    run_command(["curl", "-fsSL", url, "-o", str(installer)], timeout=180)
    env = os.environ.copy()
    if version:
        # install.sh defaults its FEED to releases/latest; pin it so the requested
        # release (and its signed engine feed) is what actually gets installed.
        env["STRATA_FEED"] = base
        env["STRATA_UPDATE_FEED"] = base + "/strata-feed.json"
    run_command(["sh", str(installer)], timeout=1800, env=env)
    os.environ["PATH"] = "/root/.local/bin:" + os.environ.get("PATH", "")
    if version:
        os.environ["STRATA_UPDATE_FEED"] = base + "/strata-feed.json"
    if not shutil.which("strata"):
        raise RuntimeError("Strata installer completed but the command is not on PATH.")
    run_command(["strata", "--version"], timeout=60)


def _copy_verified(
    src: Path,
    dst: Path,
    progress_callback: Callable[[int, Path, str], None] | None = None,
) -> tuple[int, bool]:
    """Copy one verified file and optionally report byte-level progress events."""
    expected = src.stat().st_size
    dst.parent.mkdir(parents=True, exist_ok=True)
    if progress_callback:
        progress_callback(0, dst, "start")

    # Copy mode must materialize symlinked input files into local storage.
    if dst.is_symlink():
        dst.unlink()
    elif dst.is_file() and dst.stat().st_size == expected:
        if progress_callback:
            progress_callback(0, dst, "complete")
        return expected, False

    temp = dst.with_name(dst.name + ".part")
    temp.unlink(missing_ok=True)
    try:
        with src.open("rb") as inp, temp.open("wb") as out:
            while True:
                chunk = inp.read(8 * 1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                if progress_callback:
                    progress_callback(len(chunk), dst, "progress")
            out.flush()
            os.fsync(out.fileno())
        if temp.stat().st_size != expected:
            raise RuntimeError("Size verification failed: " + src.name)
        temp.replace(dst)
    except Exception:
        temp.unlink(missing_ok=True)
        raise

    if progress_callback:
        progress_callback(0, dst, "complete")
    return expected, True


def restore_model_cache(owner: str, slug: str, data_dir: Path, workers: int = 8,
                        family: str | None = None, variant: str | None = None,
                        restore_mode: str = "copy") -> bool:
    """Restore a private cache by copying files locally or symlinking to the Kaggle input mount.

    'copy' duplicates bytes into local storage and reports live byte-level progress.
    'symlink' avoids the extra local copy but may be slower because the engine reads the dataset mount.
    Kaggle still has to make attached input dataset files available to the runtime.
    """
    if restore_mode not in {"copy", "symlink"}:
        raise ValueError("restore_mode must be 'copy' or 'symlink'.")
    ds = find_attached_dataset(owner, slug, "manifest.json")
    if not ds:
        log("Model cache not attached; Strata will download the selected model on first launch.")
        return False
    try:
        manifest = json.loads((ds / "manifest.json").read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError("Cannot read model-cache manifest.") from exc
    if manifest.get("format") != "devzonex.strata-model-cache.v1":
        log("Unrecognized model cache manifest; not restoring it.")
        return False
    saved = manifest.get("model", {})
    if family and saved.get("family") != family:
        raise RuntimeError("Attached model cache family does not match the selected family.")
    if variant and saved.get("variant") != variant:
        raise RuntimeError("Attached model cache variant does not match the selected variant.")
    entries = manifest.get("files", [])
    if not entries:
        raise RuntimeError("Model cache manifest is empty.")
    total = sum(int(e["size"]) for e in entries)
    log("Restoring " + str(len(entries)) + " model files (" + f"{total / (1024**3):.2f} GiB" + ") using " + restore_mode + " mode.")
    data_dir.mkdir(parents=True, exist_ok=True)

    validated: list[tuple[Path, Path, int]] = []
    for item in entries:
        rel = PurePosixPath(item["relative_path"])
        if rel.is_absolute() or ".." in rel.parts:
            raise RuntimeError("Unsafe path in model manifest: " + str(rel))
        src = ds / item["dataset_name"]
        dst = data_dir.joinpath(*rel.parts)
        size = int(item["size"])
        if not src.is_file() or src.stat().st_size != size:
            raise RuntimeError("Model cache file missing or size mismatch: " + item["dataset_name"])
        validated.append((src, dst, size))

    if restore_mode == "symlink":
        created = 0
        already_linked = 0
        for src, dst, size in validated:
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.is_symlink():
                try:
                    if dst.resolve(strict=True) == src.resolve(strict=True) and dst.stat().st_size == size:
                        already_linked += 1
                        continue
                except OSError:
                    pass
                # Replace a stale/dangling symlink from a previous mount/session.
                dst.unlink()
            elif dst.exists():
                if dst.is_file() and dst.stat().st_size == size:
                    # Keep a valid existing local copy rather than replacing it with a link.
                    continue
                raise RuntimeError("Restore target already exists with unexpected content: " + str(dst))
            dst.symlink_to(src.resolve())
            created += 1
        log(f"Model cache linked without copying model bytes: {created} links created, {already_linked} already linked.")
        log("Note: Kaggle still stages the attached input dataset; symlink mode avoids only the extra copy to local storage.")
        return True

    # Files already present as regular local files count as restored without re-copying.
    existing = {
        str(dst): (dst, size)
        for _src, dst, size in validated
        if not dst.is_symlink() and dst.is_file() and dst.stat().st_size == size
    }
    state: dict[str, Any] = {
        "progress_bytes": sum(size for _dst, size in existing.values()),
        "copied_bytes": 0,
        "completed": set(existing),
        "active": set(),
        "last_report_time": 0.0,
        "last_report_bytes": 0,
        "printed": False,
    }
    state_lock = threading.Lock()
    started_at = time.monotonic()
    report_interval = 1.5
    report_byte_interval = 512 * 1024 * 1024
    total_files = len(validated)

    def progress_callback(delta: int, dst: Path, event: str) -> None:
        now = time.monotonic()
        with state_lock:
            key = str(dst)
            if event == "start":
                state["active"].add(key)
            elif event == "progress":
                state["progress_bytes"] += delta
                state["copied_bytes"] += delta
            elif event == "complete":
                state["active"].discard(key)
                state["completed"].add(key)

            is_finished = (
                state["progress_bytes"] >= total
                and len(state["completed"]) >= total_files
                and not state["active"]
            )
            should_report = (
                not state["printed"]
                or now - state["last_report_time"] >= report_interval
                or state["progress_bytes"] - state["last_report_bytes"] >= report_byte_interval
                or is_finished
            )
            if not should_report:
                return

            elapsed_seconds = max(now - started_at, 0.001)
            elapsed = int(elapsed_seconds)
            elapsed_text = f"{elapsed // 3600:02d}:{(elapsed % 3600) // 60:02d}:{elapsed % 60:02d}"
            percent = 100.0 if total == 0 else min(100.0, 100 * state["progress_bytes"] / total)
            speed_mib_s = state["copied_bytes"] / (1024 ** 2) / elapsed_seconds
            progress_text = (
                f"[DevZoneX Strata] Model restore: "
                f"{state['progress_bytes'] / (1024 ** 3):.2f}/{total / (1024 ** 3):.2f} GiB "
                f"({percent:.1f}%) | {len(state['completed'])}/{total_files} files complete "
                f"| {len(state['active'])} copying | {speed_mib_s:.1f} MiB/s "
                f"| {elapsed_text} elapsed"
            )
            print("\r" + progress_text, end="", flush=True)
            state["last_report_time"] = now
            state["last_report_bytes"] = state["progress_bytes"]
            state["printed"] = True

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(_copy_verified, src, dst, progress_callback)
                for src, dst, _size in validated
            ]
            for future in concurrent.futures.as_completed(futures):
                future.result()
    finally:
        if state["printed"]:
            print(flush=True)

    log("Model cache copied into local storage and size-verified.")
    return True



def _cached_model_path(data_dir: Path, family: str, variant: str) -> Path | None:
    """Find a compatible-looking local GGUF to prevent Strata redownloading restored models."""
    models_dir = data_dir / "models"
    if not models_dir.is_dir():
        return None
    files = [p for p in models_dir.rglob("*.gguf") if p.is_file() and not p.name.endswith(".part")]
    if not files:
        return None
    expected_folder = (family + "-" + variant).lower().replace("_", "-")
    matching = [p for p in files if expected_folder in p.parent.as_posix().lower().replace("_", "-")]
    if matching:
        return max(matching, key=lambda p: p.stat().st_size).parent
    parent_dirs = {p.parent for p in files}
    if len(parent_dirs) == 1:
        return next(iter(parent_dirs))
    raise RuntimeError(
        "Multiple cached GGUF model folders were found under " + str(models_dir) +
        ". Keep one selected model in this cache or choose a dedicated MODEL_DATA_DIR."
    )


def _model_source_args(data_dir: Path, family: str, variant: str) -> list[str]:
    cached = _cached_model_path(data_dir, family, variant)
    args = ["--data-dir", str(data_dir)]
    if cached:
        log("Using local model files at " + str(cached) + " (avoiding a new model download).")
        args += ["--model-path", str(cached)]
    return args


#: Official shard file names Strata's setup insists on for the gyro family, keyed
#: by the launch model name. A differently named build (abliterated, custom quant)
#: must be reachable under the official name of the size it replaces.
OFFICIAL_GYRO_FILENAMES = {
    "gyro-s": "Qwen3.8-Flash-Next-Gyro-S-TQ1_0.gguf",
    "gyro-m": "Qwen3.8-Flash-Next-Gyro-M-TQ2_0.gguf",
    "gyro-l": "Qwen3.8-Flash-Next-Gyro-L-TQ3_0.gguf",
}


def official_filename_for(family: str, variant: str) -> str:
    """The shard name Strata's setup looks for, from its own published table."""
    key = (variant or "").strip().lower()
    if family == "gyro" and key in OFFICIAL_GYRO_FILENAMES:
        return OFFICIAL_GYRO_FILENAMES[key]
    raise ValueError("No published shard name known for " + str(family) + "/" + str(variant) +
                     "; pass official_name explicitly.")


def ensure_official_filename_symlink(model_dir: Path,
                                     official_name: str = "Qwen3.8-Flash-Next-Gyro-S-TQ1_0.gguf") -> Path:
    """Make the official shard name resolve to the real (e.g. abliterated) file.

    Strata's ``check_shards`` requires the published file name in the folder, so a
    custom build named otherwise fails setup with exit 1. A relative symlink keeps
    the folder self-contained and adds no bytes; the real file is untouched.
    """
    model_dir = Path(model_dir)
    target = model_dir / official_name
    real = [p for p in sorted(model_dir.glob("*.gguf"))
            if p.is_file() and not p.is_symlink() and not p.name.endswith(".part")]
    if not real:
        raise RuntimeError("No GGUF file found in " + str(model_dir))
    if target.is_symlink():
        if target.exists() and target.resolve() in {p.resolve() for p in real}:
            log("Official shard name already linked to " + target.resolve().name + ".")
            return target
        target.unlink()
    elif target.is_file():
        log("Official shard name is a real file here; leaving it as it is.")
        return target
    source = max(real, key=lambda p: p.stat().st_size)
    target.symlink_to(source.name)
    log("Linked official shard name " + official_name + " -> " + source.name + " (no extra bytes).")
    return target


def install_dir() -> Path:
    """Where Strata keeps run configs: STRATA_INSTALL_DIR when set, else discovery's default."""
    explicit = os.environ.get("STRATA_INSTALL_DIR")
    if explicit:
        return Path(explicit).expanduser()
    return STRATA_ROOT / "install"


def run_config_path(family: str, variant: str, root: Path | None = None) -> Path:
    return (Path(root) if root else install_dir()) / f"strata-{family}-{variant}.json".lower()


def seed_run_config_aliases(family: str, variant: str, aliases: list[str] | None = None,
                            root: Path | None = None) -> Path:
    """Pre-seed the run config's public aliases before the first launch.

    ``aliases`` is not one of the keys setup writes, so ``carry_over`` keeps the
    value when setup creates or rewrites the config. The server applies aliases
    only at start, so this must happen before the first launch.
    """
    aliases = list(aliases or [MODEL_ALIAS])
    path = run_config_path(family, variant, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = {}
    if path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8-sig"))
            if isinstance(loaded, dict):
                data = loaded
        except Exception:
            data = {}
    existing = data.get("aliases") if isinstance(data.get("aliases"), list) else []
    merged = [a for a in dict.fromkeys([*existing, *aliases]) if isinstance(a, str) and a]
    if data.get("aliases") == merged:
        log("Run config already advertises alias(es): " + ", ".join(merged) + ".")
        return path
    data["aliases"] = merged
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    log("Seeded " + path.name + " with alias(es): " + ", ".join(merged) + ".")
    return path


def _source_identity(path: Path, chunk: int = 1 << 20) -> dict[str, Any]:
    """Cheap identity of a large file: size plus a digest of its first and last MiB."""
    path = Path(path)
    size = path.stat().st_size
    digest = hashlib.sha256(str(size).encode("ascii"))
    with path.open("rb") as handle:
        digest.update(handle.read(chunk))
        if size > 2 * chunk:
            handle.seek(size - chunk)
            digest.update(handle.read(chunk))
    return {"size": size, "digest": digest.hexdigest()}


def ensure_pack_matches_source(data_dir: Path, family: str, variant: str, model_dir: Path) -> bool:
    """Drop a prepared pack that was built from a different GGUF.

    Switching between the aligned and the abliterated build of the same size leaves
    a pack (``native_experts.txt``/``experts.bin``) that was made from the other
    file. Strata reuses a pack whenever it exists, so it must be removed explicitly.
    Returns True when a pack was removed.
    """
    pack = Path(data_dir) / "packs" / (family + "-" + variant).lower()
    marker = pack / ".strata-source.json"
    real = [p for p in Path(model_dir).glob("*.gguf") if p.is_file() and not p.is_symlink()]
    if not pack.exists() or not real:
        return False
    source = max(real, key=lambda p: p.stat().st_size)
    identity = _source_identity(source)
    previous: dict[str, Any] = {}
    if marker.is_file():
        try:
            previous = json.loads(marker.read_text(encoding="utf-8"))
        except Exception:
            previous = {}
    if previous == identity:
        log("Prepared pack matches the model file; keeping it.")
        return False
    if not previous:
        log("Prepared pack has no source marker; it may come from another build. "
            "Removing it so Strata prepares the current file.")
    else:
        log("Prepared pack was built from a different model file; removing it.")
    shutil.rmtree(pack, ignore_errors=True)
    return True


def record_pack_source(data_dir: Path, family: str, variant: str, model_dir: Path) -> None:
    """Stamp the pack with the identity of the GGUF it was prepared from."""
    pack = Path(data_dir) / "packs" / (family + "-" + variant).lower()
    real = [p for p in Path(model_dir).glob("*.gguf") if p.is_file() and not p.is_symlink()]
    if not pack.exists() or not real:
        return
    source = max(real, key=lambda p: p.stat().st_size)
    try:
        (pack / ".strata-source.json").write_text(
            json.dumps(_source_identity(source), indent=2) + "\n", encoding="utf-8")
    except OSError as exc:
        log("Could not write the pack source marker: " + str(exc))


def _launch_args(family: str, variant: str, context: str, vision: str, gpu_list: str,
                 data_dir: Path, *, access: str, port: int, kv: str | None,
                 api_key_env: str | None, extra: list[str] | None) -> list[str]:
    args = ["strata", "launch", "--family", family, "--model", variant,
            *_model_source_args(data_dir, family, variant),
            "--context", context, "--vision", vision,
            "--mtp", "off", "--tune", "skip",
            "--access", access, "--port", str(port)]
    if kv:
        args += ["--kv", kv]
    if api_key_env:
        args += ["--api-key-env", api_key_env]
    for item in extra or []:
        args += ["--set", item]
    args += ["--gpu", gpu_list]
    return args


def run_plan(family: str, variant: str, context: str, vision: str,
             gpu_list: str, data_dir: Path, *, access: str = "local",
             port: int = 8080, kv: str | None = None, api_key_env: str | None = None,
             extra: list[str] | None = None) -> str:
    cmd = [*_launch_args(family, variant, context, vision, gpu_list, data_dir,
                         access=access, port=port, kv=kv,
                         api_key_env=api_key_env, extra=extra), "--plan"]
    result = run_streaming(cmd, timeout=600, check=False,
                           heartbeat_interval=15, heartbeat_label="Strata launch plan",
                           progress_paths=[data_dir, STRATA_ROOT / "components"])
    output = result.stdout or ""
    if result.returncode:
        raise RuntimeError("Strata plan failed. Choose a supported family/model variant.\n"
                           + output[-4000:])
    if context.strip().lower() in ("128k", "131072"):
        if not re.search(r"(?<!\d)(131072|128K)(?!\d)", output):
            raise RuntimeError("The plan does not mention the required context 128K/131072; "
                               "refusing to continue.")
    return output


def launch_strata(family: str, variant: str, context: str, vision: str,
                  gpu_list: str, data_dir: Path, *, access: str = "local",
                  port: int = 8080, kv: str | None = None, api_key_env: str | None = None,
                  extra: list[str] | None = None, timeout: int = 21600) -> str:
    cmd = [*_launch_args(family, variant, context, vision, gpu_list, data_dir,
                         access=access, port=port, kv=kv,
                         api_key_env=api_key_env, extra=extra), "--yes", "--no-tui"]
    log("Launching Strata. First-time preparation (pack build, engine download) can take a long time.")
    result = run_streaming(cmd, timeout=timeout, check=False,
                           heartbeat_interval=30, heartbeat_label="Strata model/engine launch",
                           progress_paths=[data_dir, STRATA_ROOT / "components"])
    output = result.stdout or ""
    if result.returncode:
        raise RuntimeError("Strata launch failed. Inspect the redacted output above.\n"
                           + output[-4000:])
    return output


def install_cloudflared_if_missing() -> None:
    os.environ["PATH"] = "/root/.local/bin:" + os.environ.get("PATH", "")
    if shutil.which("cloudflared"):
        return
    cached = STRATA_ROOT / "tools" / "cloudflared"
    CLOUDFLARED_BIN.parent.mkdir(parents=True, exist_ok=True)
    if cached.is_file():
        cached.chmod(0o755)
        CLOUDFLARED_BIN.unlink(missing_ok=True)
        CLOUDFLARED_BIN.symlink_to(cached)
        return
    machine = platform.machine().lower()
    asset = {"x86_64": "cloudflared-linux-amd64", "amd64": "cloudflared-linux-amd64",
             "aarch64": "cloudflared-linux-arm64", "arm64": "cloudflared-linux-arm64"}.get(machine)
    if not asset:
        raise RuntimeError("Unsupported cloudflared architecture: " + machine)
    run_command(["curl", "-fL", "--retry", "3",
                 "https://github.com/cloudflare/cloudflared/releases/latest/download/" + asset,
                 "-o", str(CLOUDFLARED_BIN)], timeout=600)
    CLOUDFLARED_BIN.chmod(0o755)
    run_command([str(CLOUDFLARED_BIN), "--version"], timeout=60)


def _read_key(api_key_env: str | None = None) -> str:
    """Return the API key without printing it.

    With ``api_key_env`` the key comes from that environment variable (the worker's
    shared gateway key, loaded from mounted secrets). Otherwise ask the installed
    run config (``strata launch --show-key --model ...``) and fall back to the
    classic ``sk-strata-`` launch key.
    """
    if api_key_env:
        value = (os.environ.get(api_key_env) or "").strip()
        if not value:
            raise RuntimeError("Environment variable " + api_key_env + " is empty; cannot read the API key.")
        register_secret(value)
        return value
    result = subprocess.run(["strata", "launch", "--show-key"], text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            timeout=60, check=False)
    text = result.stdout or ""
    match = re.search(r"sk-strata-[A-Za-z0-9._~-]+", text)
    if match:
        return match.group(0)
    for line in text.splitlines():
        line = line.strip()
        if re.fullmatch(r"[A-Za-z0-9._~-]{24,}", line):
            register_secret(line)
            return line
    raise RuntimeError("Could not safely identify the Strata API key.")


def parse_props_context(props: Any) -> int:
    """Strictly parse the context from a /props answer (no guessing, no fallback).

    Accepts positive integers under the known keys only and refuses conflicts.
    """
    if not isinstance(props, dict):
        raise ValueError("props is not a JSON object")
    found: dict[str, int] = {}

    def add(name: str, value: Any) -> None:
        if value is None:
            return
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(name + " is not an integer: " + repr(value))
        if value <= 0:
            raise ValueError(name + " is not positive: " + repr(value))
        found[name] = value

    add("n_ctx", props.get("n_ctx"))
    add("context_length", props.get("context_length"))
    settings = props.get("default_generation_settings")
    if settings is not None:
        if not isinstance(settings, dict):
            raise ValueError("default_generation_settings is not an object")
        add("default_generation_settings.n_ctx", settings.get("n_ctx"))
        add("default_generation_settings.context_length", settings.get("context_length"))
    if not found:
        raise ValueError("no context field present in /props")
    values = set(found.values())
    if len(values) > 1:
        raise ValueError("conflicting context values: " + repr(found))
    return values.pop()


def wait_context_verified(timeout_seconds: int = 900, port: int = 8080,
                          api_key_env: str | None = None) -> int:
    """Wait for /props and assert it reports exactly the required context."""
    import requests
    key = _read_key(api_key_env)
    headers = {"Authorization": "Bearer " + key}
    deadline, last = time.time() + timeout_seconds, "no answer"
    while time.time() < deadline:
        try:
            response = requests.get("http://127.0.0.1:" + str(port) + "/props",
                                    headers=headers, timeout=10)
            if response.ok:
                observed = parse_props_context(response.json())
                if observed != CONTEXT_TARGET:
                    raise RuntimeError("Strata reports context " + repr(observed) +
                                       " but " + str(CONTEXT_TARGET) + " is required; refusing to continue.")
                log("Verified /props context: " + str(observed) + " tokens.")
                return observed
            last = "HTTP " + str(response.status_code)
        except RuntimeError:
            raise
        except Exception as exc:
            last = str(exc)
        time.sleep(5)
    raise TimeoutError("Could not verify /props context; last result: " + last)


def wait_health(timeout_seconds: int = 900, port: int = 8080,
                require_context: int | None = None) -> dict[str, Any]:
    import requests
    deadline, last = time.time() + timeout_seconds, "no response"
    while time.time() < deadline:
        try:
            response = requests.get("http://127.0.0.1:" + str(port) + "/health", timeout=5)
            if response.ok:
                body = response.json()
                if body.get("loaded") is True:
                    if not body.get("api_key"):
                        raise RuntimeError("Strata has no API-key protection; refusing a public tunnel.")
                    if require_context is not None:
                        reported = body.get("max_context")
                        if reported is not None and int(reported) != int(require_context):
                            raise RuntimeError("Strata /health reports max_context " + str(reported) +
                                               " but " + str(require_context) + " is required.")
                    log("Strata health is OK; model=" + str(body.get("model")) +
                        "; max_context=" + str(body.get("max_context")))
                    return body
                last = "model not loaded yet"
            else:
                last = "HTTP " + str(response.status_code)
        except RuntimeError:
            raise
        except Exception as exc:
            last = str(exc)
        time.sleep(5)
    raise TimeoutError("Strata did not become healthy; last result: " + last)


def _extract_tunnel_url(text: str) -> str | None:
    match = re.search(r"https://[A-Za-z0-9-]+\.trycloudflare\.com", text)
    return match.group(0) if match else None


def start_quick_tunnel(existing_url: str | None = None, log_path: Path | None = None) -> str:
    if existing_url:
        log("Using HTTPS URL printed by Strata.")
        return existing_url
    install_cloudflared_if_missing()
    log_path = log_path or (WORKING / "cloudflared.log")
    if log_path.exists():
        previous = _extract_tunnel_url(log_path.read_text(encoding="utf-8", errors="replace"))
        try:
            import requests
            if previous and requests.get(previous + "/health", timeout=8).status_code in (200, 401, 403):
                log("Reusing URL from the existing Cloudflare log.")
                return previous
        except Exception:
            pass
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as output:
        process = subprocess.Popen(
            [str(CLOUDFLARED_BIN), "tunnel", "--no-autoupdate",
             "--url", "http://127.0.0.1:8080"],
            stdout=output, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            start_new_session=True, text=True,
        )
    for _ in range(60):
        time.sleep(2)
        if process.poll() is not None:
            raise RuntimeError("cloudflared exited early; inspect " + str(log_path))
        url = _extract_tunnel_url(log_path.read_text(encoding="utf-8", errors="replace"))
        if url:
            log("Cloudflare Quick Tunnel started. URL: " + url)
            return url
    raise RuntimeError("No trycloudflare.com URL appeared. Inspect " + str(log_path))


def verify_public_endpoint(public_url: str, expected_model: str | None = None,
                           api_key_env: str | None = None, public: bool = True) -> dict[str, Any]:
    """Verify auth enforcement, model listing and a short generation.

    ``public`` may be False to test the local server directly (before opening a
    public tunnel). The API key is never printed.
    """
    import requests
    base, key = public_url.rstrip("/"), _read_key(api_key_env)
    unauth = requests.get(base + "/v1/models", timeout=20)
    if unauth.status_code not in (401, 403):
        raise RuntimeError("Unauthenticated /v1/models returned HTTP " + str(unauth.status_code) +
                           "; expected 401/403. Stop the tunnel and secure the server.")
    headers = {"Authorization": "Bearer " + key}
    response = requests.get(base + "/v1/models", headers=headers, timeout=30)
    if not response.ok:
        raise RuntimeError("Authenticated /v1/models failed: HTTP " + str(response.status_code) +
                           ": " + redact(response.text[:1000]))
    rows = response.json().get("data", [])
    available = [x.get("id") for x in rows if isinstance(x, dict) and x.get("id")]
    model_id = expected_model if expected_model in available else (available[0] if available else expected_model)
    if not model_id:
        raise RuntimeError("Strata did not advertise a model ID from /v1/models.")
    if expected_model and expected_model not in available:
        raise RuntimeError("Required model id " + expected_model + " is not advertised; present: " +
                           ", ".join(str(x) for x in available))
    log("Unauthenticated request rejected with HTTP " + str(unauth.status_code) + ".")
    log("Authenticated /v1/models advertises: " + ", ".join(str(x) for x in available) + ".")
    log("Sending short authenticated generation test…")
    chat = requests.post(
        base + "/v1/chat/completions", headers={**headers, "Content-Type": "application/json"},
        json={"model": model_id, "messages": [{"role": "user", "content": "Reply with exactly: Strata connection working."}],
              "max_tokens": 32, "temperature": 0.0, "reasoning_effort": "none", "stream": False},
        timeout=240,
    )
    if not chat.ok:
        raise RuntimeError("Authenticated chat test failed: HTTP " + str(chat.status_code) + ": " + redact(chat.text[:1500]))
    body = chat.json()
    choices = body.get("choices", [])
    answer = choices[0].get("message", {}).get("content", "") if choices else ""
    if isinstance(answer, list):
        answer = "".join(part.get("text", "") for part in answer if isinstance(part, dict))
    if not str(answer).strip():
        raise RuntimeError("Authenticated chat test returned no content.")
    print("Authenticated test response: " + str(answer))
    print("OpenCode base URL: " + base + "/v1")
    print("API key was not printed.")
    return {"model_id": model_id, "url": base, "unauthenticated_status": unauth.status_code,
            "authenticated_status": chat.status_code, "available_models": available}


def verify_streaming(base_url: str, model_id: str, api_key_env: str | None = None,
                     timeout: int = 300) -> dict[str, Any]:
    """Check Server-Sent Events streaming returns deltas and a DONE or finish marker."""
    import requests
    base, key = base_url.rstrip("/"), _read_key(api_key_env)
    headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
    payload = {"model": model_id, "messages": [{"role": "user", "content": "Count from 1 to 3."}],
               "max_tokens": 32, "temperature": 0.0, "reasoning_effort": "none", "stream": True}
    deltas: list[str] = []
    done = False
    with requests.post(base + "/v1/chat/completions", headers=headers, json=payload,
                       stream=True, timeout=timeout) as response:
        if not response.ok:
            raise RuntimeError("Streaming request failed: HTTP " + str(response.status_code) + ": " +
                               redact(response.text[:800]))
        for raw in response.iter_lines(decode_unicode=True):
            if not raw:
                continue
            line = raw.strip()
            if not line.startswith("data:"):
                continue
            chunk = line[5:].strip()
            if chunk == "[DONE]":
                done = True
                break
            try:
                event = json.loads(chunk)
            except ValueError:
                continue
            for choice in event.get("choices", []) or []:
                delta = choice.get("delta") or choice.get("message") or {}
                piece = delta.get("content")
                if isinstance(piece, str) and piece:
                    deltas.append(piece)
    text = "".join(deltas)
    if not deltas or not text.strip():
        raise RuntimeError("Streaming returned no content deltas.")
    log("Streaming test: " + str(len(deltas)) + " delta(s); DONE marker: " + str(done) +
        "; text: " + text[:80].replace("\n", " "))
    return {"deltas": len(deltas), "done": done, "text": text[:200]}


def verify_long_context(base_url: str, model_id: str, api_key_env: str | None = None,
                        required_prompt_tokens: int | None = None,
                        timeout: int = 1800) -> dict[str, Any]:
    """Send a prompt larger than 64K tokens and confirm prompt_tokens proves it.

    Builds the prompt from numbered filler lines, calibrates the actual token
    density with one tiny request (the reported ``prompt_tokens`` includes
    server-side chat template overhead), then expands and retries once if the
    first measured prompt still falls short. The check is on the reported
    ``prompt_tokens`` (>= required), not on estimated characters.
    """
    import requests
    base, key = base_url.rstrip("/"), _read_key(api_key_env)
    required = int(required_prompt_tokens or (CONTEXT_TARGET * 0.55))
    sentence = "The quick brown fox jumps over the lazy dog while the archive counts records. "
    prefix = "Here is a long log. Read it fully, then reply with the single word READY.\n\n"
    suffix = "\nEnd of log. Reply: READY"
    headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}

    def make_prompt(chars_target: int) -> str:
        lines: list[str] = []
        size = 0
        i = 0
        while size < chars_target:
            i += 1
            line = (str(i) + ". " + sentence * 3).strip() + "\n"
            lines.append(line)
            size += len(line)
        return prefix + "".join(lines) + suffix

    def usage_tokens(body: dict[str, Any]) -> int:
        usage = body.get("usage") or {}
        return int(usage.get("prompt_tokens") or 0)

    def post(prompt: str, max_tokens: int, request_timeout: int) -> dict[str, Any]:
        payload = {"model": model_id, "messages": [{"role": "user", "content": prompt}],
                   "max_tokens": max_tokens, "temperature": 0.0,
                   "reasoning_effort": "none", "stream": False}
        response = requests.post(base + "/v1/chat/completions", headers=headers, json=payload,
                                 timeout=request_timeout)
        if not response.ok:
            raise RuntimeError("Long-context request failed: HTTP " + str(response.status_code) + ": " +
                               redact(response.text[:1200]))
        return response.json()

    # Measure the real tokenizer density on a small sample of the same filler.
    tokens_per_char = 1.0 / 6.5
    try:
        sample = make_prompt(6000)
        sample_tokens = usage_tokens(post(sample, 1, 120))
        if sample_tokens > 0:
            tokens_per_char = sample_tokens / len(sample)
            log("Long-context calibration: " + str(sample_tokens) + " tokens for " +
                str(len(sample)) + " chars (" + f"{1.0 / tokens_per_char:.2f}" + " chars/token).")
    except Exception as exc:
        log("Long-context calibration skipped (" + str(exc)[:120] + "); using a conservative estimate.")

    chars_target = max(int(required * 1.06 / tokens_per_char), required * 2)
    started = time.time()
    prompt_tokens = 0
    body: dict[str, Any] = {}
    prompt = ""
    for attempt in range(2):
        prompt = make_prompt(chars_target)
        body = post(prompt, 16, timeout)
        prompt_tokens = usage_tokens(body)
        if prompt_tokens >= required:
            break
        log("Long-context prompt measured " + str(prompt_tokens) + " tokens (< " + str(required) +
            "); expanding prompt and retrying.")
        measured = max(prompt_tokens, 1) / max(len(prompt), 1)
        chars_target = max(int(chars_target * (required * 1.06 / max(prompt_tokens, 1))), chars_target + 1024)
        tokens_per_char = measured
    elapsed = time.time() - started
    choices = body.get("choices") or []
    content = ""
    if choices:
        message = choices[0].get("message") or {}
        value = message.get("content")
        content = value if isinstance(value, str) else ""
    if prompt_tokens < required:
        raise RuntimeError("Long-context prompt only reported " + str(prompt_tokens) +
                           " tokens; needed at least " + str(required) + ".")
    log("Long-context test: prompt_tokens=" + str(prompt_tokens) + " (required >= " +
        str(required) + "), %.1fs, content=%r" % (elapsed, content[:60]))
    return {"prompt_tokens": prompt_tokens, "required": required,
            "elapsed_s": round(elapsed, 1), "content": content[:200]}


def start_named_tunnel(secrets_dir: Path, log_path: Path | None = None,
                       expected_hostname: str = "qwen-worker.screenshare.bond",
                       health_timeout: int = 300) -> dict[str, Any]:
    """Start the existing named Cloudflare tunnel from mounted private secrets.

    Rewrites the ``credentials-file:`` line of ``cloudflared.yml`` to the mounted
    credentials file and writes the runtime config under /tmp with mode 0600.
    Never prints credential contents. No DNS changes.
    """
    import requests
    secrets_dir = Path(secrets_dir)
    config_src = secrets_dir / "cloudflared.yml"
    credentials = secrets_dir / "tunnel-credentials.json"
    if not config_src.is_file() or not credentials.is_file():
        raise RuntimeError("Tunnel config/credentials missing in " + str(secrets_dir))
    text = config_src.read_text(encoding="utf-8")
    rewritten, count = re.subn(r"(?m)^\s*credentials-file:.*$",
                               "credentials-file: " + str(credentials.resolve()), text)
    if count == 0:
        rewritten = text.rstrip("\n") + "\ncredentials-file: " + str(credentials.resolve()) + "\n"
    runtime_cfg = Path("/tmp/cloudflared-runtime.yml")
    runtime_cfg.write_text(rewritten, encoding="utf-8")
    runtime_cfg.chmod(0o600)
    raw = credentials.read_text(encoding="utf-8", errors="replace")
    register_secret(raw)
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            for value in parsed.values():
                register_secret(str(value))
    except ValueError:
        pass
    install_cloudflared_if_missing()
    log_path = log_path or (WORKING / "cloudflared-named.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def healthy() -> bool:
        try:
            r = requests.get("https://" + expected_hostname + "/health", timeout=10)
            return r.status_code == 200
        except Exception:
            return False

    if healthy():
        log("Named tunnel hostname is already healthy: " + expected_hostname)
        return {"hostname": expected_hostname, "started": False}

    output = log_path.open("w", encoding="utf-8")
    process = subprocess.Popen(
        [str(CLOUDFLARED_BIN), "tunnel", "--no-autoupdate", "--config", str(runtime_cfg), "run"],
        stdout=output, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
        start_new_session=True, text=True,
    )
    deadline = time.time() + health_timeout
    while time.time() < deadline:
        time.sleep(3)
        if process.poll() is not None:
            tail = redact(log_path.read_text(encoding="utf-8", errors="replace")[-2000:])
            raise RuntimeError("cloudflared exited early; log tail: " + tail)
        if healthy():
            log("Named tunnel is up: https://" + expected_hostname)
            return {"hostname": expected_hostname, "started": True, "pid": process.pid}
    raise RuntimeError("Named tunnel did not become healthy at https://" + expected_hostname)


def low_ram_pack_precheck(data_dir: Path, family: str, variant: str,
                          free_bytes_needed: int | None = None) -> dict[str, Any]:
    """Log disk/RAM state and whether the low-RAM experts pack already exists."""
    pack = Path(data_dir) / "packs" / (family + "-" + variant).lower()
    usage = shutil.disk_usage(Path(data_dir))
    mem_total = None
    try:
        mem_total = int(Path("/proc/meminfo").read_text().split()[1]) * 1024
    except Exception:
        pass
    state = {
        "pack_dir": str(pack),
        "pack_built": (pack / "experts.bin").exists() and (pack / "index.txt").exists(),
        "native_experts": (pack / "native_experts.txt").exists(),
        "tokenizer": (pack / "tokenizer" / "vocab.json").exists(),
        "free_gib": round(usage.free / 1024 ** 3, 1),
        "total_gib": round(usage.total / 1024 ** 3, 1),
        "ram_gib": round(mem_total / 1024 ** 3, 1) if mem_total else None,
    }
    log("Pack state: " + json.dumps(state))
    if free_bytes_needed and usage.free < free_bytes_needed:
        raise RuntimeError("Only %.1f GiB free at %s; need %.1f GiB." %
                           (usage.free / 1024 ** 3, data_dir, free_bytes_needed / 1024 ** 3))
    return state


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_dataset_metadata(stage: Path, username: str, slug: str, title: str, description: str) -> None:
    metadata = {"title": title, "id": username + "/" + slug,
                "licenses": [{"name": "other"}],
                "description": description + " Components/model files retain upstream terms. Private by default."}
    (stage / "dataset-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def _upload_create_or_version(stage: Path, username: str, slug: str,
                              env: dict[str, str], message: str) -> None:
    cmd = ["kaggle", "datasets", "create", "-p", str(stage), "--dir-mode", "skip"]
    log("Uploading dataset files to Kaggle. Progress output will stream below; large uploads may take several minutes.")
    result = run_streaming(
        cmd, timeout=7200, env=env, check=False,
        heartbeat_interval=30, heartbeat_label="Kaggle dataset upload",
    )
    output = redact(result.stdout or "")
    lower = output.lower()

    # Some Kaggle CLI versions can print a slug-conflict error but still exit zero.
    slug_conflict = (
        "already in use by a dataset" in lower
        or ("requested slug" in lower and "already" in lower)
        or "duplicate slug" in lower
        or "slug is already taken" in lower
        or "dataset already exists" in lower
    )
    if result.returncode == 0 and not slug_conflict:
        log("Upload submitted for " + username + "/" + slug + ". Check Kaggle's processing status.")
        return

    if not slug_conflict:
        raise RuntimeError(
            "Kaggle dataset creation failed (exit " + str(result.returncode) + "): "
            + output[-4000:]
        )

    log("Dataset slug already exists; uploading a new private dataset version instead.")
    version = run_streaming(
        ["kaggle", "datasets", "version", "-p", str(stage), "-m", message, "--dir-mode", "skip"],
        timeout=7200, env=env, check=False,
        heartbeat_interval=30, heartbeat_label="Kaggle dataset version upload",
    )
    version_output = redact(version.stdout or "")
    if version.returncode:
        raise RuntimeError("Kaggle dataset version failed: " + version_output[-4000:])
    version_lower = version_output.lower()
    if "error" in version_lower and not any(
        success in version_lower for success in ("upload successful", "version created", "version updated")
    ):
        raise RuntimeError("Kaggle reported an error while creating the dataset version: " + version_output[-4000:])
    log("New version upload submitted for " + username + "/" + slug + ". Wait for Kaggle processing to finish.")

def _clean_stage(stage: Path) -> None:
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True, exist_ok=True)


def upload_model_cache(data_dir: Path, username: str, slug: str, family: str, variant: str,
                       env: dict[str, str], license_confirmed: bool, force: bool = False) -> bool:
    if not license_confirmed:
        log("Skipped model upload. Confirm the model terms and enable the explicit license flag first.")
        return False
    attached = find_attached_dataset(username, slug, "manifest.json")
    if attached and not force:
        try:
            old = json.loads((attached / "manifest.json").read_text(encoding="utf-8"))
            if (old.get("format") == "devzonex.strata-model-cache.v1"
                    and old.get("model") == {"family": family, "variant": variant}):
                old_entries = old.get("files", [])
                cache_matches = bool(old_entries)
                for item in old_entries:
                    rel = PurePosixPath(item["relative_path"])
                    if rel.is_absolute() or ".." in rel.parts:
                        cache_matches = False
                        break
                    local_file = data_dir.joinpath(*rel.parts)
                    if not local_file.is_file() or local_file.stat().st_size != int(item["size"]):
                        cache_matches = False
                        break
                if cache_matches:
                    log("Attached private model cache already matches the selected model; skipping duplicate upload.")
                    return False
        except Exception:
            pass

    allowed_roots = {"models", "packs", "mtp"}
    files = sorted(
        p for p in data_dir.rglob("*")
        if p.is_file() and not p.is_symlink() and not p.name.endswith(".part")
        and p.relative_to(data_dir).parts and p.relative_to(data_dir).parts[0] in allowed_roots
    )
    if not files:
        raise RuntimeError("No model/packs/mtp files found under " + str(data_dir) + ".")
    sizes = {p.relative_to(data_dir).as_posix(): p.stat().st_size for p in files}
    stage = WORKING / "strata-model-dataset-stage"
    _clean_stage(stage)
    entries = []
    for number, path in enumerate(files, 1):
        relative = path.relative_to(data_dir).as_posix()
        name = f"{number:04d}__" + re.sub(r"[^A-Za-z0-9._-]+", "__", relative.replace("/", "__"))
        # Resolve input-mount symlinks so the Kaggle CLI sees the underlying file.
        (stage / name).symlink_to(path.resolve())
        entries.append({"dataset_name": name, "relative_path": relative, "size": sizes[relative]})
    manifest = {"format": "devzonex.strata-model-cache.v1",
                "model": {"family": family, "variant": variant}, "files": entries}
    (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    _write_dataset_metadata(stage, username, slug, "DevZoneX Strata Model Cache",
                            f"Personal private cache for Strata-supported {family}/{variant} model data.")
    total = sum(item["size"] for item in entries)
    log(f"Preparing {len(entries)} model files ({total / (1024**3):.2f} GiB) for private upload.")
    _upload_create_or_version(stage, username, slug, env, f"Update Strata model cache: {family}/{variant}")
    return True



def upload_runtime_cache(username: str, slug: str, env: dict[str, str], force: bool = False) -> bool:
    if not (STRATA_ROOT / "terminal").exists() or not (STRATA_ROOT / "components").exists():
        log("Runtime upload skipped: terminal/components directory missing.")
        return False
    attached = find_attached_dataset(username, slug, "strata-runtime-cache.bin")
    version = subprocess.run(["strata", "--version"], text=True, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, timeout=60, check=False).stdout.strip()
    hw = hardware_summary()
    engine_dirs = sorted(p.name for p in (STRATA_ROOT / "components" / "engine").glob("*") if p.is_dir())
    cloudflared_cmd = shutil.which("cloudflared")
    cloudflared_version = None
    if cloudflared_cmd:
        v = subprocess.run([cloudflared_cmd, "--version"], text=True, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, timeout=60, check=False)
        cloudflared_version = (v.stdout or "").strip()
    if attached and not force:
        try:
            old = json.loads((attached / "runtime-manifest.json").read_text(encoding="utf-8"))
            if (old.get("strata_version") == version and old.get("machine") == hw["machine"]
                    and old.get("gpu_names") == hw["gpu_names"] and old.get("engine_dirs", []) == engine_dirs
                    and old.get("cloudflared_version") == cloudflared_version):
                log("Runtime dataset matches installed terminal/engine; skipping upload.")
                return False
        except Exception:
            pass
    stage = WORKING / "strata-runtime-dataset-stage"
    _clean_stage(stage)
    archive = stage / "strata-runtime-cache.bin"
    log("Packaging Strata terminal and engine cache (model data remains separate)…")
    with tarfile.open(archive, "w:") as tf:
        tf.add(STRATA_ROOT / "terminal", arcname="terminal", recursive=True)
        tf.add(STRATA_ROOT / "components", arcname="components", recursive=True)
        if cloudflared_cmd:
            tf.add(Path(cloudflared_cmd).resolve(), arcname="tools/cloudflared", recursive=False)
    (stage / "strata-runtime-cache.bin.sha256").write_text(
        _sha256(archive) + "  strata-runtime-cache.bin\n", encoding="utf-8")
    meta = {"format": "devzonex.strata-runtime-cache.v1", "strata_version": version,
            **hw, "engine_dirs": engine_dirs, "cloudflared_version": cloudflared_version,
            "contents": ["terminal", "components", "tools/cloudflared (if present)"]}
    (stage / "runtime-manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    _write_dataset_metadata(stage, username, slug, "DevZoneX Strata Runtime Cache",
                            "Private runtime cache for Strata terminal and engine components.")
    log(f"Runtime archive size: {archive.stat().st_size / (1024**3):.2f} GiB.")
    _upload_create_or_version(stage, username, slug, env, "Update Strata terminal and engine cache")
    return True


def opencode_config_snippet(public_url: str, model_id: str,
                            provider_package: str = "@opencode/ai/providers/openai-compatible",
                            context_limit: int = 131072, output_limit: int = 32768) -> str:
    provider = {
        "name": "Strata Kaggle", "package": provider_package,
        "settings": {"baseURL": public_url.rstrip("/") + "/v1",
                     "apiKey": "{file:~/.config/opencode/strata-key.txt}",
                     "encoding": "none", "timeout": 600000, "headerTimeout": 120000,
                     "chunkTimeout": 300000},
        "models": {model_id: {"name": model_id, "modelID": model_id,
                              "reasoningEffort": "none",
                              "capabilities": {"tools": True, "input": ["text"], "output": ["text"]},
                              "limit": {"context": int(context_limit), "output": int(output_limit)}}},
    }
    return json.dumps({"strata": provider}, indent=2)
