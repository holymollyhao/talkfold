"""Isolated bubblewrap backend for ``claude -p`` CLI."""

from __future__ import annotations

import atexit
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from talkfold.backends.base import TurnResult
from talkfold.isolation import build_bwrap_cli_cmd, build_cli_sandbox_env, run_in_process_group


def resolve_claude_binary(cli_bin: str | Path | None = None) -> Path:
    if cli_bin is not None:
        cand = Path(cli_bin)
        if cand.is_file():
            return cand
        found = shutil.which(str(cli_bin))
        if found:
            return Path(found)
        raise FileNotFoundError(f"claude binary not found: {cli_bin}")
    found = shutil.which("claude")
    if found:
        return Path(found)
    fallback = Path.home() / ".local" / "bin" / "claude"
    if fallback.is_file():
        return fallback
    raise FileNotFoundError("claude binary not found on PATH")


def _infer_py_exe(py_exe: Path | None, py_bin_dir: Path | None) -> Path:
    if py_exe is not None:
        return Path(py_exe)
    if py_bin_dir is not None:
        for name in ("python", "python3"):
            cand = Path(py_bin_dir) / name
            if cand.exists():
                return cand
    return Path(sys.executable)


class ClaudeBackend:
    """Bubblewrap-isolated ``claude -p`` backend supporting API key (``--bare``) or OAuth creds."""

    backend_id: str = "claude"
    cumulative_usage: bool = False
    native_tools: bool = True

    def __init__(
        self,
        model: str = "",
        *,
        effort: str = "",
        cli_bin: str | Path | None = None,
        py_exe: Path | None = None,
        real_home: Path | None = None,
        use_bare_with_api_key: bool = True,
    ) -> None:
        self.model = model
        self.effort = effort
        self._cli_bin_spec = cli_bin
        self._py_exe = Path(py_exe) if py_exe is not None else None
        self._real_home = Path(real_home) if real_home is not None else Path.home()
        self._use_bare_with_api_key = use_bare_with_api_key
        self._lock = threading.Lock()
        self._iso_homes: dict[str, Path] = {}
        atexit.register(self.close)

    def _get_cli_bin(self) -> Path:
        return resolve_claude_binary(self._cli_bin_spec)

    def _has_api_key(self) -> bool:
        return bool(os.environ.get("ANTHROPIC_API_KEY"))

    def _get_isolated_home(self, cwd: Path, *, copy_oauth: bool) -> Path:
        key = str(cwd.resolve())
        with self._lock:
            existing = self._iso_homes.get(key)
            if existing is not None and existing.is_dir():
                return existing
            iso_home = Path(tempfile.mkdtemp(prefix="tf_claude_home_"))
            ch = iso_home / ".claude"
            ch.mkdir(parents=True, exist_ok=True)
            (iso_home / ".config").mkdir(parents=True, exist_ok=True)
            (iso_home / ".cache").mkdir(parents=True, exist_ok=True)
            (iso_home / ".local" / "share").mkdir(parents=True, exist_ok=True)
            (ch / "settings.json").write_text("{}\n", encoding="utf-8")
            if copy_oauth:
                src_creds = self._real_home / ".claude" / ".credentials.json"
                if src_creds.is_file():
                    dst_creds = ch / ".credentials.json"
                    shutil.copy2(src_creds, dst_creds)
                    os.chmod(dst_creds, 0o600)
            self._iso_homes[key] = iso_home
            return iso_home

    def release_workspace(self, cwd: Path) -> None:
        key = str(Path(cwd).resolve())
        with self._lock:
            iso_home = self._iso_homes.pop(key, None)
        if iso_home is not None and iso_home.exists():
            shutil.rmtree(iso_home, ignore_errors=True)

    def build_cli_args(
        self,
        prompt: str,
        *,
        session_id: str | None = None,
        use_bare: bool = False,
    ) -> list[str]:
        args = [
            "-p",
            "--output-format",
            "json",
            "--mcp-config",
            '{"mcpServers":{}}',
            "--strict-mcp-config",
            "--setting-sources",
            "",
            "--disable-slash-commands",
            "--permission-mode",
            "dontAsk",
            "--allowedTools",
            "Read,Write,Edit,MultiEdit,Bash,Glob,Grep",
            "--disallowedTools",
            "WebFetch,WebSearch",
        ]
        if use_bare:
            args.append("--bare")
        if self.model:
            args.extend(["--model", self.model])
        if self.effort:
            args.extend(["--effort", self.effort])
        if session_id:
            args.extend(["--resume", str(session_id)])
        args.append(prompt)
        return args

    def build_bwrap_cmd(
        self,
        *,
        prompt: str,
        cwd: Path,
        iso_home: Path,
        session_id: str | None = None,
        use_bare: bool = False,
        py_bin_dir: Path | None = None,
        staging_dir: Path | None = None,
    ) -> list[str]:
        py_exe = _infer_py_exe(self._py_exe, py_bin_dir)
        return build_bwrap_cli_cmd(
            self._get_cli_bin(),
            py_exe,
            iso_home,
            cwd,
            self.build_cli_args(prompt, session_id=session_id, use_bare=use_bare),
            cli_mount_name="claude",
            staging_dir=staging_dir,
        )

    def step(
        self,
        prompt: str,
        *,
        cwd: Path,
        session_id: str | None = None,
        timeout_s: int = 300,
        py_bin_dir: Path | None = None,
    ) -> TurnResult:
        if Path(cwd).is_symlink():
            raise RuntimeError(f"Workspace root must not be a symlink: {cwd}")
        cwd_resolved = Path(cwd).resolve()
        (cwd_resolved / ".git").mkdir(exist_ok=True)
        (cwd_resolved / "_tmp").mkdir(parents=True, exist_ok=True)

        has_key = self._has_api_key()
        use_bare = bool(has_key and self._use_bare_with_api_key)
        iso_home = self._get_isolated_home(cwd_resolved, copy_oauth=not use_bare)
        extra_allowed = ("ANTHROPIC_API_KEY",) if has_key else ()
        env = build_cli_sandbox_env(extra_allowed=extra_allowed)
        t0 = time.time()
        with tempfile.TemporaryDirectory(prefix="tf_sup_stage_") as stage_dir:
            try:
                cmd = self.build_bwrap_cmd(
                    prompt=prompt,
                    cwd=cwd_resolved,
                    iso_home=iso_home,
                    session_id=session_id,
                    use_bare=use_bare,
                    py_bin_dir=py_bin_dir,
                    staging_dir=Path(stage_dir),
                )
            except (FileNotFoundError, ValueError, RuntimeError) as exc:
                return {
                    "ok": False,
                    "text": "",
                    "session_id": session_id,
                    "usage": {},
                    "duration_s": 0.0,
                    "zero_tool_ok": True,
                    "error": str(exc),
                }
            try:
                proc = run_in_process_group(
                    cmd,
                    cwd=cwd_resolved,
                    env=env,
                    timeout_s=timeout_s + 30,
                )
            except subprocess.TimeoutExpired:
                return {
                    "ok": False,
                    "text": "",
                    "session_id": session_id,
                    "usage": {},
                    "duration_s": round(time.time() - t0, 2),
                    "zero_tool_ok": True,
                    "error": f"claude timeout after {timeout_s}s",
                }
        elapsed = round(time.time() - t0, 2)
        if proc.returncode != 0:
            return {
                "ok": False,
                "text": "",
                "session_id": session_id,
                "usage": {},
                "duration_s": elapsed,
                "zero_tool_ok": True,
                "error": f"rc={proc.returncode}: {(proc.stderr or proc.stdout)[-400:]}",
            }

        raw = proc.stdout.strip()
        obj: dict[str, Any] = {}
        parse_err = ""
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                obj = parsed
        except json.JSONDecodeError as exc:
            lines = [ln for ln in raw.splitlines() if ln.strip().startswith("{")]
            if lines:
                try:
                    parsed = json.loads(lines[-1])
                    if isinstance(parsed, dict):
                        obj = parsed
                except json.JSONDecodeError as inner_exc:
                    parse_err = f"invalid json output: {inner_exc}"
            else:
                parse_err = f"invalid json output: {exc}"

        resp = str(obj.get("result") or obj.get("text") or "")
        is_error = bool(obj.get("is_error", False))
        new_sid = obj.get("session_id") or session_id
        usage_raw = obj.get("usage")
        usage: dict[str, Any] = dict(usage_raw) if isinstance(usage_raw, dict) else {}
        ok = (not parse_err) and (not is_error) and bool(resp)
        err_msg = parse_err or (resp if is_error else ("" if resp else "empty result text"))
        return {
            "ok": ok,
            "text": resp,
            "session_id": str(new_sid) if new_sid else None,
            "usage": usage,
            "duration_s": elapsed,
            "zero_tool_ok": True,
            "error": err_msg,
        }

    def close(self) -> None:
        with self._lock:
            homes = list(self._iso_homes.values())
            self._iso_homes.clear()
        for h in homes:
            if h.exists():
                shutil.rmtree(h, ignore_errors=True)
