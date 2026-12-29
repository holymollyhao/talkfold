"""Isolated bubblewrap backend for ``codex exec`` / ``codex exec resume``."""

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
from talkfold.isolation import (
    ISO_HOME_MOUNT,
    build_bwrap_cli_cmd,
    build_cli_sandbox_env,
    run_in_process_group,
)

CLEAN_CODEX_CONFIG_TOML = """check_for_update_on_startup = false
sandbox_mode = "workspace-write"
web_search = "disabled"

[features]
memories = false
multi_agent_v2 = false

[memories]
generate_memories = false
use_memories = false

[agents]
enabled = false
"""


def resolve_codex_binary(cli_bin: str | Path | None = None) -> Path:
    if cli_bin is not None:
        cand = Path(cli_bin)
        if cand.is_file():
            return cand
        found = shutil.which(str(cli_bin))
        if found:
            return Path(found)
        raise FileNotFoundError(f"codex binary not found: {cli_bin}")
    found = shutil.which("codex")
    if found:
        return Path(found)
    fallback = Path.home() / ".local" / "bin" / "codex"
    if fallback.is_file():
        return fallback
    raise FileNotFoundError("codex binary not found on PATH")


def _infer_py_exe(py_exe: Path | None, py_bin_dir: Path | None) -> Path:
    if py_exe is not None:
        return Path(py_exe)
    if py_bin_dir is not None:
        for name in ("python", "python3"):
            cand = Path(py_bin_dir) / name
            if cand.exists():
                return cand
    return Path(sys.executable)


class CodexBackend:
    """Bubblewrap-isolated ``codex exec`` backend with private ``CODEX_HOME`` and zero user state."""

    backend_id: str = "codex"
    cumulative_usage: bool = False
    native_tools: bool = True

    def __init__(
        self,
        model: str = "",
        *,
        reasoning_effort: str = "medium",
        cli_bin: str | Path | None = None,
        py_exe: Path | None = None,
        real_home: Path | None = None,
    ) -> None:
        self.model = model
        self.reasoning_effort = reasoning_effort or "medium"
        self.effort = self.reasoning_effort
        self._real_home = Path(real_home) if real_home is not None else Path.home()
        self._cli_bin_spec = cli_bin
        self._py_exe = Path(py_exe) if py_exe is not None else None
        self._lock = threading.Lock()
        self._iso_homes: dict[str, Path] = {}
        atexit.register(self.close)

    def _get_cli_bin(self) -> Path:
        return resolve_codex_binary(self._cli_bin_spec)

    def _get_isolated_home(self, cwd: Path) -> Path:
        key = str(cwd.resolve())
        with self._lock:
            existing = self._iso_homes.get(key)
            if existing is not None and existing.is_dir():
                return existing
            iso_home = Path(tempfile.mkdtemp(prefix="tf_codex_home_"))
            (iso_home / ".agents" / "skills").mkdir(parents=True, exist_ok=True)
            (iso_home / ".config").mkdir(parents=True, exist_ok=True)
            (iso_home / ".cache").mkdir(parents=True, exist_ok=True)
            (iso_home / ".local" / "share").mkdir(parents=True, exist_ok=True)
            ch = iso_home / ".codex"
            ch.mkdir(parents=True, exist_ok=True)
            src_auth = self._real_home / ".codex" / "auth.json"
            if src_auth.is_file():
                dst_auth = ch / "auth.json"
                shutil.copy2(src_auth, dst_auth)
                os.chmod(dst_auth, 0o600)
            (ch / "config.toml").write_text(CLEAN_CODEX_CONFIG_TOML, encoding="utf-8")
            self._iso_homes[key] = iso_home
            return iso_home

    def release_workspace(self, cwd: Path) -> None:
        key = str(Path(cwd).resolve())
        with self._lock:
            iso_home = self._iso_homes.pop(key, None)
        if iso_home is not None and iso_home.exists():
            shutil.rmtree(iso_home, ignore_errors=True)

    def build_cli_args(self, session_id: str | None = None) -> list[str]:
        """Build codex exec / resume arguments with strict isolation overrides."""
        common = [
            "--skip-git-repo-check",
            "--ignore-rules",
            "-c",
            'sandbox_mode="workspace-write"',
            "-c",
            'web_search="disabled"',
            "-c",
            'shell_environment_policy.inherit="core"',
            "-c",
            "features.memories=false",
            "-c",
            "features.multi_agent_v2=false",
            "-c",
            "memories.generate_memories=false",
            "-c",
            "memories.use_memories=false",
            "-c",
            "agents.enabled=false",
            "-c",
            "check_for_update_on_startup=false",
            "-c",
            f'model_reasoning_effort="{self.reasoning_effort}"',
            "--json",
        ]
        if self.model:
            common.extend(["-m", self.model])

        if session_id:
            return ["exec", "resume", *common, str(session_id), "-"]
        return ["exec", "-C", "/workspace", "-s", "workspace-write", *common, "-"]

    def build_bwrap_cmd(
        self,
        *,
        cwd: Path,
        iso_home: Path,
        session_id: str | None = None,
        py_bin_dir: Path | None = None,
        staging_dir: Path | None = None,
    ) -> list[str]:
        py_exe = _infer_py_exe(self._py_exe, py_bin_dir)
        cli_bin = self._get_cli_bin()
        cli_real = cli_bin.resolve()
        # Bind only sibling codex-* helper executables and bundled codex-resources/bwrap
        # (relative to /opt/cli/codex -> /opt/codex-resources/bwrap); never expose ~/.codex.
        sibling_binds: list[tuple[Path, str]] = []
        if cli_real.parent.is_dir():
            for sib in sorted(cli_real.parent.iterdir()):
                if (
                    sib != cli_real
                    and sib.is_file()
                    and sib.name.startswith("codex-")
                    and os.access(sib, os.X_OK)
                ):
                    sibling_binds.append((sib, f"/opt/cli/{sib.name}"))
            bundled_bwrap = cli_real.parent.parent / "codex-resources" / "bwrap"
            if bundled_bwrap.is_file() and os.access(bundled_bwrap, os.X_OK):
                sibling_binds.append((bundled_bwrap, "/opt/codex-resources/bwrap"))
        return build_bwrap_cli_cmd(
            cli_bin,
            py_exe,
            iso_home,
            cwd,
            self.build_cli_args(session_id=session_id),
            extra_ro_binds=sibling_binds,
            cli_mount_name="codex",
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
        env = build_cli_sandbox_env(overrides={"CODEX_HOME": f"{ISO_HOME_MOUNT}/.codex"})
        t0 = time.time()
        with tempfile.TemporaryDirectory(prefix="tf_sup_stage_") as stage_dir:
            try:
                cmd = self.build_bwrap_cmd(
                    cwd=cwd_resolved,
                    iso_home=iso_home,
                    session_id=session_id,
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
                    input_text=prompt,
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
                    "error": f"codex timeout after {timeout_s}s",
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

        new_sid = session_id
        msgs: list[str] = []
        tool_events: list[dict[str, Any]] = []
        usage: dict[str, Any] = {}
        for raw_ln in proc.stdout.splitlines():
            ln = raw_ln.strip()
            if not ln.startswith("{"):
                continue
            try:
                ev = json.loads(ln)
            except json.JSONDecodeError:
                continue
            etype = ev.get("type", "")
            if etype == "thread.started" and ev.get("thread_id"):
                new_sid = str(ev["thread_id"])
            elif etype == "item.completed":
                item = ev.get("item") or {}
                itype = item.get("type", "")
                if itype == "agent_message" and item.get("text"):
                    msgs.append(str(item["text"]))
                elif itype == "command_execution":
                    tool_events.append({
                        "id": item.get("id", ""),
                        "type": "command_execution",
                        "command": str(item.get("command", "")),
                        "exit_code": item.get("exit_code"),
                        "status": item.get("status", ""),
                        "output_preview": str(item.get("aggregated_output", ""))[:1200],
                    })
                elif itype == "file_change":
                    tool_events.append({
                        "id": item.get("id", ""),
                        "type": "file_change",
                        "command": json.dumps(item.get("changes", [])),
                        "exit_code": 1 if item.get("status") == "failed" else 0,
                        "status": item.get("status", ""),
                        "output_preview": "",
                    })
            elif etype == "turn.completed" and isinstance(ev.get("usage"), dict):
                usage = ev["usage"]

        resp = "\n".join(msgs).strip()
        return {
            "ok": bool(resp),
            "text": resp,
            "session_id": new_sid,
            "usage": usage,
            "duration_s": elapsed,
            "zero_tool_ok": True,
            "error": "" if resp else "empty agent_message",
            "tool_events": tool_events,
        }

    def close(self) -> None:
        with self._lock:
            homes = list(self._iso_homes.values())
            self._iso_homes.clear()
        for h in homes:
            if h.exists():
                shutil.rmtree(h, ignore_errors=True)
