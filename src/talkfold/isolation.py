"""Kernel-level isolation primitives: strict env allowlist, bubblewrap builders, and preflight."""

from __future__ import annotations

import atexit
import json
import os
import selectors
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

ALLOWLISTED_ENV_KEYS: tuple[str, ...] = (
    "PATH",
    "HOME",
    "TMPDIR",
    "XDG_CONFIG_HOME",
    "XDG_CACHE_HOME",
    "XDG_DATA_HOME",
    "XDG_RUNTIME_DIR",
    "LANG",
    "LC_ALL",
    "TERM",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE",
    "PYTHONDONTWRITEBYTECODE",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
)

ISO_HOME_MOUNT = "/run/talkfold_home"
_SYS_RO_DIRS: tuple[str, ...] = ("/usr", "/lib", "/lib64", "/bin", "/sbin")
_STANDARD_TOP_DIRS: frozenset[str] = frozenset({
    "bin",
    "dev",
    "etc",
    "home",
    "lib",
    "lib64",
    "opt",
    "proc",
    "sbin",
    "sys",
    "tmp",
    "usr",
    "run",
    "var",
    "workspace",
})


def build_clean_env(
    base_env: Mapping[str, str] | None = None,
    *,
    py_bin_dir: Path | None = None,
    extra_allowed: Sequence[str] = (),
    overrides: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Construct a subprocess environment strictly from an explicit allowlist.

    Never copies the full host environment. ``extra_allowed`` is reserved for
    trusted outer-process callers (e.g., direct API SDK auth variables).
    """
    source: Mapping[str, str] = os.environ if base_env is None else base_env
    allowed = set(ALLOWLISTED_ENV_KEYS) | set(extra_allowed)
    env: dict[str, str] = {}
    for key in allowed:
        val = source.get(key)
        if val is not None:
            env[key] = str(val)

    if py_bin_dir is not None:
        bin_str = str(py_bin_dir)
        parts = [p for p in env.get("PATH", "").split(":") if p and p != bin_str]
        env["PATH"] = ":".join([bin_str, *parts]) if parts else bin_str

    if overrides:
        for key, val in overrides.items():
            env[str(key)] = str(val)
    return env


def read_regular_file_nofollow(
    dir_path: Path,
    filename: str,
    *,
    max_bytes: int = 32 * 1024 * 1024,
) -> bytes:
    """Safely read a single regular non-hardlinked file without following symlinks or FIFOs.

    Opens ``dir_path`` with ``O_DIRECTORY | O_NOFOLLOW``, opens ``filename``
    relative to that descriptor with ``O_NOFOLLOW | O_NONBLOCK``, checks
    ``S_ISREG`` and ``st_nlink == 1`` via ``fstat``, and enforces ``max_bytes``.
    """
    if not filename or "/" in filename or "\\" in filename or filename in (".", ".."):
        raise ValueError(f"Invalid filename for nofollow read: {filename!r}")
    if max_bytes < 0:
        raise ValueError(f"max_bytes must be >= 0, got {max_bytes}")

    dir_fd = os.open(str(dir_path), os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    fd = -1
    try:
        fd = os.open(filename, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dir_fd)
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Refusing to read non-regular file: {filename!r}")
        if st.st_nlink != 1:
            raise ValueError(f"Refusing to read hardlinked file (nlink={st.st_nlink}): {filename!r}")
        if st.st_size > max_bytes:
            raise ValueError(f"File {filename!r} exceeds max_bytes={max_bytes} (size={st.st_size})")
        chunks: list[bytes] = []
        total = 0
        while True:
            to_read = min(65536, max_bytes - total + 1)
            if to_read <= 0:
                raise ValueError(f"File {filename!r} exceeded max_bytes={max_bytes} while reading")
            data = os.read(fd, to_read)
            if not data:
                break
            total += len(data)
            if total > max_bytes:
                raise ValueError(f"File {filename!r} exceeded max_bytes={max_bytes} while reading")
            chunks.append(data)
        return b"".join(chunks)
    finally:
        if fd >= 0:
            os.close(fd)
        os.close(dir_fd)


def _validate_executable(path: Path, label: str) -> tuple[Path, Path]:
    """Validate that ``path`` is an absolute path resolving to an existing regular executable file."""
    raw_str = str(path)
    if not raw_str.strip():
        raise ValueError(f"{label} path must be non-empty")
    p = Path(raw_str)
    if not p.is_absolute():
        raise ValueError(f"{label} path must be absolute, got {raw_str!r}")
    resolved = p.resolve(strict=False)
    if not resolved.exists():
        raise FileNotFoundError(f"{label} executable not found: {raw_str}")
    st = resolved.stat()
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"{label} executable must be a regular file: {resolved}")
    if not os.access(resolved, os.X_OK):
        raise ValueError(f"{label} path is not executable: {resolved}")
    return p, resolved


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.resolve(strict=False).relative_to(parent.resolve(strict=False))
        return True
    except ValueError:
        return False


def _prepare_supervisor_stage(ws_path: Path, staging_dir: Path | None) -> Path:
    if staging_dir is not None:
        st_path = Path(staging_dir)
        if st_path.is_symlink():
            raise RuntimeError(f"Staging directory must not be a symlink: {st_path}")
        if _is_within(st_path, ws_path):
            raise ValueError(f"Supervisor staging_dir must be outside workspace: {st_path}")
        st_path.mkdir(parents=True, exist_ok=True)
        return st_path
    stage = Path(tempfile.mkdtemp(prefix="tf_sup_stage_"))
    atexit.register(lambda d=stage: shutil.rmtree(d, ignore_errors=True))
    return stage


def _parse_pyvenv_cfg(prefix: Path) -> dict[str, str]:
    cfg = prefix / "pyvenv.cfg"
    if not cfg.is_file():
        return {}
    out: dict[str, str] = {}
    try:
        for line in cfg.read_text(encoding="utf-8", errors="replace").splitlines():
            if "=" not in line:
                continue
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    except OSError:
        return {}
    return out


def _python_runtime_mounts(py_exe: Path, ws_path: Path, staging_dir: Path | None) -> tuple[list[str], str]:
    """Return bwrap mount/symlink flags and inner Python executable path.

    Handles conda/system interpreters as well as symlinked venvs (e.g. ``uv``)
    whose base interpreter lives under ``/home``, without ever mounting host
    ``/home`` paths back inside the container. Supervisor-generated files are
    written into a host-owned staging directory outside ``ws_dir``.
    """
    py_path, resolved_exe = _validate_executable(Path(py_exe), "Python")
    raw_prefix = py_path.parent.parent
    resolved_prefix = resolved_exe.parent.parent
    pyvenv_kv = _parse_pyvenv_cfg(raw_prefix)
    is_external_base = (
        str(raw_prefix) not in ("/", "/usr")
        and (resolved_prefix != raw_prefix or bool(pyvenv_kv))
    )

    flags: list[str] = []
    if str(raw_prefix) in ("/", "/usr"):
        return flags, str(py_path)

    if not is_external_base:
        flags.extend(["--ro-bind", str(raw_prefix), "/opt/py"])
        candidate = raw_prefix / "bin" / py_path.name
        if candidate.exists() or candidate.is_symlink():
            return flags, f"/opt/py/bin/{py_path.name}"
        return flags, "/opt/py/bin/python"

    # A virtual environment may use an external base interpreter.
    if str(resolved_prefix) in ("/", "/usr"):
        inner_base_bin = str(resolved_exe.parent)
    else:
        flags.extend(["--ro-bind", str(resolved_prefix), "/opt/py_base"])
        inner_base_bin = f"/opt/py_base/{resolved_exe.parent.name}"

    flags.extend(["--ro-bind", str(raw_prefix), "/opt/py"])

    # Rewrite pyvenv.cfg inside a supervisor-only staging dir (never agent-writable ws_dir/_tmp).
    if pyvenv_kv or (raw_prefix / "pyvenv.cfg").is_file():
        cfg_lines = [
            f"home = {inner_base_bin}",
            f"include-system-site-packages = {pyvenv_kv.get('include-system-site-packages', 'false')}",
        ]
        for keep_key in ("version", "version_info"):
            if keep_key in pyvenv_kv:
                cfg_lines.append(f"{keep_key} = {pyvenv_kv[keep_key]}")
        stage = _prepare_supervisor_stage(ws_path, staging_dir)
        cfg_path = stage / "pyvenv.cfg"
        cfg_path.write_text("\n".join(cfg_lines) + "\n", encoding="utf-8")
        flags.extend(["--ro-bind", str(cfg_path), "/opt/py/pyvenv.cfg"])

    # Replace /opt/py/bin with a clean tmpfs containing in-container symlinks
    # so dangling links to host /home paths cannot break execvp or venv prefix discovery.
    inner_target = f"{inner_base_bin}/{resolved_exe.name}"
    flags.extend(["--tmpfs", "/opt/py/bin"])
    link_names = list(dict.fromkeys(["python", "python3", py_path.name, resolved_exe.name]))
    for lname in link_names:
        if lname and "/" not in lname:
            flags.extend(["--symlink", inner_target, f"/opt/py/bin/{lname}"])

    return flags, "/opt/py/bin/python"


def _append_ro_binds(cmd: list[str], binds: Sequence[tuple[Path, str]]) -> None:
    seen: set[tuple[str, str]] = set()
    for src, dst in binds:
        src_p = Path(src)
        if not src_p.exists():
            continue
        pair = (str(src_p), str(dst))
        if pair in seen:
            continue
        seen.add(pair)
        cmd.extend(["--ro-bind", pair[0], pair[1]])


def _resolve_external_etc_parents() -> list[tuple[Path, str]]:
    """Bind external symlink targets required by ``/etc/resolv.conf`` and CA bundles."""
    binds: list[tuple[Path, str]] = []
    covered_roots = (*_SYS_RO_DIRS, "/etc")
    for etc_file in ("/etc/resolv.conf", "/etc/ssl/certs/ca-certificates.crt"):
        p = Path(etc_file)
        if not p.is_symlink():
            continue
        try:
            target = p.resolve(strict=False)
        except OSError:
            continue
        parent = target.parent
        parent_str = str(parent)
        if not parent.exists() or parent_str == "/":
            continue
        if any(parent_str == root or parent_str.startswith(root + "/") for root in covered_roots):
            continue
        binds.append((parent, parent_str))
    return binds


def build_bwrap_python_cmd(
    py_exe: Path,
    ws_dir: Path,
    inner_args: Sequence[str],
    extra_ro_binds: Sequence[tuple[Path, str]] = (),
    *,
    staging_dir: Path | None = None,
) -> list[str]:
    """Build a network-isolated bubblewrap command for untrusted Python execution.

    Because bubblewrap starts from an empty root filesystem, only explicitly
    bound paths exist inside the container: host home directories, neighboring
    temp directories, and host data mounts are absent.
    """
    raw_ws = Path(ws_dir)
    if raw_ws.is_symlink():
        raise RuntimeError(f"Workspace root must not be a symlink: {raw_ws}")
    ws_path = raw_ws.resolve()
    tmp_dir = ws_path / "_tmp"
    if tmp_dir.is_symlink():
        raise RuntimeError(f"Workspace temp directory must not be a symlink: {tmp_dir}")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    py_flags, inner_py = _python_runtime_mounts(Path(py_exe), ws_path, staging_dir)
    cmd: list[str] = [
        "bwrap",
        "--unshare-net",
        "--unshare-pid",
        "--die-with-parent",
    ]
    for sys_dir in _SYS_RO_DIRS:
        if Path(sys_dir).exists():
            cmd.extend(["--ro-bind", sys_dir, sys_dir])
    if Path("/etc/ld.so.cache").exists():
        cmd.extend(["--ro-bind", "/etc/ld.so.cache", "/etc/ld.so.cache"])

    cmd.extend(py_flags)
    _append_ro_binds(cmd, extra_ro_binds)
    cmd.extend([
        "--proc", "/proc",
        "--dev", "/dev",
        "--tmpfs", "/home",
        "--bind", str(tmp_dir), "/tmp",
        "--bind", str(ws_path), "/workspace",
        "--chdir", "/workspace",
        inner_py,
        "-I",
        *[str(a) for a in inner_args],
    ])
    return cmd


def build_bwrap_cli_cmd(
    cli_bin: Path,
    py_exe: Path,
    iso_home: Path,
    ws_dir: Path,
    cli_args: Sequence[str],
    extra_ro_binds: Sequence[tuple[Path, str]] = (),
    *,
    cli_mount_name: str | None = None,
    cli_extra_ro_dirs: Sequence[Path] = (),
    staging_dir: Path | None = None,
) -> list[str]:
    """Build a mount-isolated bubblewrap command for an LLM CLI backend.

    Network stays enabled strictly so the CLI can reach its model endpoint.
    All host home directories, repositories, neighboring temp dirs, and host
    data roots remain hidden.
    """
    raw_ws = Path(ws_dir)
    if raw_ws.is_symlink():
        raise RuntimeError(f"Workspace root must not be a symlink: {raw_ws}")
    raw_iso = Path(iso_home)
    if raw_iso.is_symlink():
        raise RuntimeError(f"Isolated home must not be a symlink: {raw_iso}")
    cli_raw, cli_real = _validate_executable(Path(cli_bin), "CLI")
    mount_name = (cli_mount_name or cli_raw.name).strip()
    if not mount_name or "/" in mount_name:
        raise ValueError(f"Invalid cli_mount_name: {mount_name!r}")

    ws_path = raw_ws.resolve()
    tmp_dir = ws_path / "_tmp"
    if tmp_dir.is_symlink():
        raise RuntimeError(f"Workspace temp directory must not be a symlink: {tmp_dir}")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    iso_home_path = raw_iso.resolve()
    iso_home_path.mkdir(parents=True, exist_ok=True)

    py_flags, _ = _python_runtime_mounts(Path(py_exe), ws_path, staging_dir)
    etc_ext_binds = _resolve_external_etc_parents()
    cli_inner = f"/opt/cli/{mount_name}"

    cmd: list[str] = [
        "bwrap",
        "--unshare-pid",
        "--die-with-parent",
    ]
    for sys_dir in _SYS_RO_DIRS:
        if Path(sys_dir).exists():
            cmd.extend(["--ro-bind", sys_dir, sys_dir])
    if Path("/etc").exists():
        cmd.extend(["--ro-bind", "/etc", "/etc"])

    _append_ro_binds(cmd, etc_ext_binds)
    cmd.extend(["--ro-bind", str(cli_real), cli_inner])
    _append_ro_binds(cmd, [(Path(d), str(Path(d))) for d in cli_extra_ro_dirs])
    cmd.extend(py_flags)
    _append_ro_binds(cmd, extra_ro_binds)

    # Mount isolated home outside /tmp so tools that refuse /tmp-based state dirs work cleanly.
    cmd.extend([
        "--proc", "/proc",
        "--dev", "/dev",
        "--tmpfs", "/home",
        "--bind", str(tmp_dir), "/tmp",
        "--bind", str(iso_home_path), ISO_HOME_MOUNT,
        "--bind", str(ws_path), "/workspace",
        "--chdir", "/workspace",
        cli_inner,
        *[str(a) for a in cli_args],
    ])
    return cmd


def _kill_process_group(pgid: int, sig: int) -> None:
    try:
        os.killpg(pgid, sig)
    except (ProcessLookupError, PermissionError, OSError):
        return


def run_in_process_group(
    cmd: Sequence[str],
    *,
    cwd: Path | str | None = None,
    env: Mapping[str, str] | None = None,
    input_text: str | None = None,
    timeout_s: float | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a command in its own POSIX session and kill the full process group on exit/timeout.

    Once the session leader exits, any surviving descendant holding stdout/stderr
    open is killed immediately so background helpers cannot hang ``communicate()``.
    """
    cmd_list = [str(c) for c in cmd]
    proc = subprocess.Popen(
        cmd_list,
        cwd=str(cwd) if cwd is not None else None,
        env=dict(env) if env is not None else None,
        stdin=subprocess.PIPE if input_text is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=False,
        start_new_session=True,
    )
    pgid = proc.pid
    stdin_thread: threading.Thread | None = None
    if input_text is not None and proc.stdin is not None:
        payload = input_text.encode("utf-8")

        def _feed_stdin() -> None:
            assert proc.stdin is not None
            try:
                proc.stdin.write(payload)
            except (BrokenPipeError, OSError):
                pass
            finally:
                try:
                    proc.stdin.close()
                except OSError:
                    pass

        stdin_thread = threading.Thread(target=_feed_stdin, daemon=True)
        stdin_thread.start()

    out_chunks: list[bytes] = []
    err_chunks: list[bytes] = []
    sel = selectors.DefaultSelector()
    assert proc.stdout is not None and proc.stderr is not None
    os.set_blocking(proc.stdout.fileno(), False)
    os.set_blocking(proc.stderr.fileno(), False)
    sel.register(proc.stdout, selectors.EVENT_READ, out_chunks)
    sel.register(proc.stderr, selectors.EVENT_READ, err_chunks)

    deadline = (time.monotonic() + float(timeout_s)) if timeout_s is not None else None
    leader_exit_at: float | None = None
    timed_out = False

    try:
        while sel.get_map():
            now = time.monotonic()
            if deadline is not None and now >= deadline and proc.poll() is None:
                timed_out = True
                _kill_process_group(pgid, signal.SIGTERM)
                grace_end = time.monotonic() + 2.0
                while proc.poll() is None and time.monotonic() < grace_end:
                    time.sleep(0.02)
                _kill_process_group(pgid, signal.SIGKILL)
                proc.wait(timeout=5.0)
                break
            if proc.poll() is not None:
                if leader_exit_at is None:
                    leader_exit_at = now
                elif now - leader_exit_at >= 0.05:
                    # Kill stray descendants that may still hold stdout/stderr pipes open.
                    _kill_process_group(pgid, signal.SIGKILL)
                    break

            wait_t = 0.05
            if deadline is not None and leader_exit_at is None:
                wait_t = max(0.0, min(wait_t, deadline - now))
            for key, _ in sel.select(timeout=wait_t):
                fh = key.fileobj
                chunks: list[bytes] = key.data
                try:
                    data = os.read(fh.fileno(), 65536)
                except BlockingIOError:
                    continue
                except OSError:
                    data = b""
                if not data:
                    sel.unregister(fh)
                else:
                    chunks.append(data)
    finally:
        _kill_process_group(pgid, signal.SIGKILL)
        for key in list(sel.get_map().values()):
            fh = key.fileobj
            chunks = key.data
            while True:
                try:
                    data = os.read(fh.fileno(), 65536)
                except (BlockingIOError, OSError):
                    break
                if not data:
                    break
                chunks.append(data)
        sel.close()
        for pipe in (proc.stdout, proc.stderr):
            try:
                pipe.close()
            except OSError:
                pass
        if proc.poll() is None:
            proc.wait()
        if stdin_thread is not None:
            stdin_thread.join(timeout=1.0)

    stdout_str = b"".join(out_chunks).decode("utf-8", errors="replace")
    stderr_str = b"".join(err_chunks).decode("utf-8", errors="replace")
    if timed_out:
        raise subprocess.TimeoutExpired(
            cmd=cmd_list,
            timeout=float(timeout_s) if timeout_s is not None else 0.0,
            output=stdout_str,
            stderr=stderr_str,
        )
    return subprocess.CompletedProcess(
        args=cmd_list,
        returncode=int(proc.returncode or 0),
        stdout=stdout_str,
        stderr=stderr_str,
    )


def build_python_sandbox_env() -> dict[str, str]:
    """Minimal allowlisted environment for the network-isolated Python sandbox."""
    return build_clean_env(
        base_env={},
        overrides={
            "PATH": "/opt/py/bin:/usr/bin:/bin",
            "HOME": "/tmp",
            "TMPDIR": "/tmp",
            "XDG_CACHE_HOME": "/tmp",
            "PYTHONDONTWRITEBYTECODE": "1",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        },
    )


def build_cli_sandbox_env(
    *,
    extra_allowed: Sequence[str] = (),
    overrides: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Minimal allowlisted environment for CLI backends running inside bubblewrap."""
    base_overrides: dict[str, str] = {
        "PATH": "/opt/cli:/opt/py/bin:/usr/bin:/bin",
        "HOME": ISO_HOME_MOUNT,
        "TMPDIR": "/tmp",
        "XDG_CONFIG_HOME": f"{ISO_HOME_MOUNT}/.config",
        "XDG_CACHE_HOME": f"{ISO_HOME_MOUNT}/.cache",
        "XDG_DATA_HOME": f"{ISO_HOME_MOUNT}/.local/share",
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    if overrides:
        base_overrides.update({str(k): str(v) for k, v in overrides.items()})
    return build_clean_env(extra_allowed=extra_allowed, overrides=base_overrides)


def exec_in_bwrap(
    code: str,
    ws_dir: Path,
    py_exe: Path,
    timeout_s: float = 60.0,
    max_output_chars: int = 2500,
) -> tuple[bool, str, float]:
    """Execute untrusted Python code inside ``bwrap --unshare-net`` against ``ws_dir``."""
    if Path(ws_dir).is_symlink():
        raise RuntimeError(f"Workspace root must not be a symlink: {ws_dir}")
    ws_path = Path(ws_dir).resolve()
    script_p = ws_path / "_turn_script.py"
    script_p.write_text(code, encoding="utf-8")
    t0 = time.time()
    try:
        with tempfile.TemporaryDirectory(prefix="tf_sup_stage_") as stage_dir:
            try:
                proc = run_in_process_group(
                    build_bwrap_python_cmd(
                        py_exe,
                        ws_path,
                        ["/workspace/_turn_script.py"],
                        staging_dir=Path(stage_dir),
                    ),
                    env=build_python_sandbox_env(),
                    timeout_s=timeout_s,
                )
            except subprocess.TimeoutExpired:
                return False, f"TIMEOUT after {timeout_s}s", round(time.time() - t0, 2)
    finally:
        try:
            if script_p.exists():
                script_p.unlink()
        except OSError:
            pass

    elapsed = round(time.time() - t0, 2)
    out = proc.stdout.strip()
    err = proc.stderr.strip()
    combined = (f"[STDOUT]\n{out}\n" if out else "") + (f"[STDERR]\n{err}\n" if err else "")
    if not combined:
        combined = "(no output)"
    if len(combined) > max_output_chars:
        head = max_output_chars * 2 // 5
        tail = max_output_chars - head - 24
        combined = combined[:head] + "\n...[truncated]...\n" + combined[-tail:]
    return (proc.returncode == 0), combined, elapsed


def check_python_netns_isolated(py_exe: Path, ws_dir: Path) -> dict[str, Any]:
    """Verify ``/proc/net/dev`` inside Python bubblewrap lists only the loopback interface."""
    probe = (
        "import json\n"
        "ifaces = []\n"
        "with open('/proc/net/dev', 'r', encoding='utf-8') as fh:\n"
        "    for line in fh.read().splitlines()[2:]:\n"
        "        if ':' in line:\n"
        "            ifaces.append(line.split(':', 1)[0].strip())\n"
        "print(json.dumps({'interfaces': ifaces, 'netns_lo_only': ifaces == ['lo']}))\n"
    )
    with tempfile.TemporaryDirectory(prefix="tf_sup_stage_") as stage_dir:
        proc = run_in_process_group(
            build_bwrap_python_cmd(py_exe, ws_dir, ["-c", probe], staging_dir=Path(stage_dir)),
            env=build_python_sandbox_env(),
            timeout_s=15.0,
        )
    if proc.returncode != 0:
        raise RuntimeError(f"netns probe failed (rc={proc.returncode}): {proc.stderr[-400:]}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def discover_non_system_root_dirs() -> list[str]:
    """Dynamically list non-system top-level host paths to verify they stay hidden in bwrap."""
    hidden: list[str] = []
    try:
        entries = sorted(Path("/").iterdir(), key=lambda p: p.name)
    except OSError:
        return hidden
    for entry in entries:
        if entry.name in _STANDARD_TOP_DIRS:
            continue
        if entry.is_dir():
            hidden.append(str(entry))
    return hidden


def run_preflight(py_exe: Path, repo_root: Path) -> dict[str, Any]:
    """Fail-closed preflight inside bubblewrap checking isolation and scientific imports."""
    if not shutil.which("bwrap"):
        raise RuntimeError("bwrap binary not found on PATH")
    ws_dir = Path(tempfile.mkdtemp(prefix="tf_preflight_"))
    try:
        probe = (
            "import json, os, pathlib\n"
            "import numpy, scipy, biotite.structure.io.pdbx\n"
            "ifaces = []\n"
            "with open('/proc/net/dev', 'r', encoding='utf-8') as fh:\n"
            "    for line in fh.read().splitlines()[2:]:\n"
            "        if ':' in line:\n"
            "            ifaces.append(line.split(':', 1)[0].strip())\n"
            "netns_lo_only = (ifaces == ['lo'])\n"
            "home_empty = os.path.isdir('/home') and (os.listdir('/home') == [])\n"
            f"repo_hidden = not os.path.exists({str(Path(repo_root).resolve())!r})\n"
            "tmp_writable = False\n"
            "try:\n"
            "    p = pathlib.Path('/tmp/_pf_ok')\n"
            "    p.write_text('1', encoding='utf-8')\n"
            "    p.unlink()\n"
            "    tmp_writable = True\n"
            "except OSError:\n"
            "    pass\n"
            "print(json.dumps({\n"
            "    'interfaces': ifaces,\n"
            "    'netns_lo_only': netns_lo_only,\n"
            "    'home_empty': home_empty,\n"
            "    'repo_hidden': repo_hidden,\n"
            "    'tmp_writable': tmp_writable,\n"
            "    'numpy': numpy.__version__,\n"
            "    'scipy': scipy.__version__,\n"
            "}))\n"
        )
        with tempfile.TemporaryDirectory(prefix="tf_sup_stage_") as stage_dir:
            proc = run_in_process_group(
                build_bwrap_python_cmd(py_exe, ws_dir, ["-c", probe], staging_dir=Path(stage_dir)),
                env=build_python_sandbox_env(),
                timeout_s=20.0,
            )
        if proc.returncode != 0:
            raise RuntimeError(f"Preflight bwrap failed (rc={proc.returncode}): {proc.stderr[-400:]}")
        info = json.loads(proc.stdout.strip().splitlines()[-1])
        info["passed"] = bool(
            info.get("netns_lo_only")
            and info.get("home_empty")
            and info.get("repo_hidden")
            and info.get("tmp_writable")
        )
        info["py_exe"] = str(py_exe)
        if not info["passed"]:
            raise RuntimeError(f"Preflight security gate failed: {info}")
        return info
    finally:
        shutil.rmtree(ws_dir, ignore_errors=True)
