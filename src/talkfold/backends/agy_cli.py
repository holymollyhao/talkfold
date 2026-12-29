"""Isolated bubblewrap backend for ``agy`` CLI."""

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

_EFFORT_SUFFIXES: tuple[str, ...] = ("-none", "-low", "-medium", "-high", "-xhigh", "-max")

CLEAN_AGY_SETTINGS: dict[str, Any] = {
    "allowNonWorkspaceAccess": False,
    "toolPermission": "always-proceed",
    "agentMode": "accept-edits",
}


def resolve_agy_binary(cli_bin: str | Path | None = None) -> Path:
    """Resolve the underlying ``agy`` ELF binary (never a shell wrapper touching real HOME)."""
    if cli_bin is not None:
        candidate = shutil.which(str(cli_bin))
        if candidate:
            return Path(candidate)
        raise FileNotFoundError(f"agy binary not found: {cli_bin}")
    found = shutil.which("agy")
    if found:
        return Path(found)
    fallback = Path.home() / ".local" / "bin" / "agy"
    if fallback.is_file():
        return fallback
    raise FileNotFoundError("agy binary not found on PATH")


def _infer_py_exe(py_exe: Path | None, py_bin_dir: Path | None) -> Path:
    if py_exe is not None:
        return Path(py_exe)
    if py_bin_dir is not None:
        for name in ("python", "python3"):
            cand = Path(py_bin_dir) / name
            if cand.exists():
                return cand
    return Path(sys.executable)


class AgyBackend:
    """Bubblewrap-isolated ``agy`` backend with private OAuth-only home."""

    cumulative_usage: bool = True
    native_tools: bool = True

    def __init__(
        self,
        model: str = "",
        *,
        cli_bin: str | Path | None = None,
        profile: str | None = None,
        effort: str = "",
        extra_settings: dict[str, Any] | None = None,
        py_exe: Path | None = None,
        real_home: Path | None = None,
    ) -> None:
        self.model = model
        self.effort = effort
        self.extra_settings = dict(extra_settings) if extra_settings else None
        self.backend_id = "agy"
        self.profile = profile or "antigravity-cli"
        self._cli_bin_spec = cli_bin
        self._py_exe = Path(py_exe) if py_exe is not None else None
        self._real_home = Path(real_home) if real_home is not None else Path.home()
        self._lock = threading.Lock()
        self._iso_homes: dict[str, Path] = {}
        atexit.register(self.close)

    def _get_cli_bin(self) -> Path:
        return resolve_agy_binary(self._cli_bin_spec)

    def _get_isolated_home(self, cwd: Path) -> Path:
        key = str(cwd.resolve())
        with self._lock:
            existing = self._iso_homes.get(key)
            if existing is not None and existing.is_dir():
                return existing
            iso_home = Path(tempfile.mkdtemp(prefix="tf_agy_home_"))
            prof_dst = iso_home / ".gemini" / self.profile
            prof_dst.mkdir(parents=True, exist_ok=True)
            cfg_dst = iso_home / ".gemini" / "config"
            (cfg_dst / "rules").mkdir(parents=True, exist_ok=True)
            (cfg_dst / "skills").mkdir(parents=True, exist_ok=True)
            (cfg_dst / "mcp_config.json").write_text('{"mcpServers": {}}\n', encoding="utf-8")
            (iso_home / ".agents" / "skills").mkdir(parents=True, exist_ok=True)
            (iso_home / ".config").mkdir(parents=True, exist_ok=True)
            (iso_home / ".cache").mkdir(parents=True, exist_ok=True)
            (iso_home / ".local" / "share").mkdir(parents=True, exist_ok=True)

            settings = dict(CLEAN_AGY_SETTINGS)
            if self.extra_settings:
                settings.update(self.extra_settings)
            (prof_dst / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")

            prof_src = self._real_home / ".gemini" / self.profile
            if prof_src.is_dir():
                for tok_file in sorted(prof_src.glob("antigravity-oauth-token*")):
                    if tok_file.is_file():
                        dst_tok = prof_dst / tok_file.name
                        shutil.copy2(tok_file, dst_tok)
                        os.chmod(dst_tok, 0o600)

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
        timeout_s: int = 300,
    ) -> list[str]:
        args = [
            "--no-server",
            f"--app_data_dir={self.profile}",
            "--sandbox",
            "--mode",
            "auto",
            "--disable-slash-commands",
            "--output-format",
            "json",
            "--print-timeout",
            f"{timeout_s}s",
        ]
        if self.model:
            args.extend(["--model", self.model])
        model_has_effort = bool(self.model) and any(
            self.model.lower().endswith(sfx) for sfx in _EFFORT_SUFFIXES
        )
        if self.effort and not model_has_effort:
            args.extend(["--effort", self.effort])
        if self.extra_settings:
            settings = dict(CLEAN_AGY_SETTINGS)
            settings.update(self.extra_settings)
            args.extend(["--settings", json.dumps(settings)])
        if session_id:
            args.extend(["-r", str(session_id)])
        else:
            args.append("--new-project")
        args.extend(["-p", prompt])
        return args

    def build_bwrap_cmd(
        self,
        *,
        prompt: str,
        cwd: Path,
        iso_home: Path,
        session_id: str | None = None,
        timeout_s: int = 300,
        py_bin_dir: Path | None = None,
        staging_dir: Path | None = None,
    ) -> list[str]:
        py_exe = _infer_py_exe(self._py_exe, py_bin_dir)
        return build_bwrap_cli_cmd(
            self._get_cli_bin(),
            py_exe,
            iso_home,
            cwd,
            self.build_cli_args(prompt, session_id=session_id, timeout_s=timeout_s),
            cli_mount_name="agy",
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

        iso_home = self._get_isolated_home(cwd_resolved)
        # DBUS_SESSION_BUS_ADDRESS is excluded by build_cli_sandbox_env allowlist.
        env = build_cli_sandbox_env()
        t0 = time.time()
        with tempfile.TemporaryDirectory(prefix="tf_sup_stage_") as stage_dir:
            try:
                cmd = self.build_bwrap_cmd(
                    prompt=prompt,
                    cwd=cwd_resolved,
                    iso_home=iso_home,
                    session_id=session_id,
                    timeout_s=timeout_s,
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
                    "error": f"{self.backend_id} timeout after {timeout_s}s",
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
        except json.JSONDecodeError:
            lines = [ln for ln in raw.splitlines() if ln.strip().startswith("{")]
            if lines:
                try:
                    parsed = json.loads(lines[-1])
                    if isinstance(parsed, dict):
                        obj = parsed
                except json.JSONDecodeError as exc:
                    parse_err = f"invalid json output: {exc}"
            elif raw:
                parse_err = f"non-json output: {raw[-200:]}"

        resp = str(obj.get("result") or obj.get("response") or obj.get("text") or "")
        status = str(obj.get("status", "SUCCESS"))
        new_sid = obj.get("conversation_id") or session_id
        ok = (not parse_err) and (status == "SUCCESS") and bool(resp)
        if parse_err:
            err_msg = parse_err
        elif status != "SUCCESS":
            err_msg = f"status={status}"
        elif not resp:
            err_msg = "empty response text"
        else:
            err_msg = ""

        return {
            "ok": ok,
            "text": resp,
            "session_id": new_sid,
            "usage": obj.get("usage") or {},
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
