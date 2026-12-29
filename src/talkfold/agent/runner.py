"""Multi-turn clause-steering agent loop with strict fail-closed turn handling."""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import threading
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from talkfold.agent.audit import TraceWriter, sha256_bytes, sha256_file
from talkfold.agent.prompts import build_initial_prompt
from talkfold.agent.verifier import verify_edit_json
from talkfold.backends.base import LLMBackend
from talkfold.isolation import exec_in_bwrap, read_regular_file_nofollow

_PY_FENCE_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_DONE_LINE_RE = re.compile(r"(?m)^\s*(?:[\*_`]+)?DONE(?:[\*_`]+)?[.!]?\s*$")
_DONE_END_RE = re.compile(r"(?:^|\s)(?:[\*_`]+)?DONE(?:[\*_`]+)?[.!]?\s*$")
_DONE_NEG_CTX_RE = re.compile(
    r"\b(?:not|before|until|without|reply|replying|say|saying|write|writing)\s+(?:[\*_`]+)?DONE(?:[\*_`]+)?[.!]?\s*$",
    re.IGNORECASE,
)


def _extract_code(text: str) -> str:
    matches = _PY_FENCE_RE.findall(text)
    return matches[-1].strip() if matches else ""


def _is_done_signal(text: str) -> bool:
    s = text.strip()
    if not s:
        return False
    if _DONE_LINE_RE.search(s):
        return True
    if _DONE_END_RE.search(s) and not _DONE_NEG_CTX_RE.search(s):
        return True
    return False


def _file_sig(path: Path) -> tuple[int, int, str | None] | None:
    if path.is_symlink() or not path.is_file():
        return None
    st = path.stat()
    if st.st_nlink != 1:
        return None
    return (st.st_mtime_ns, st.st_size, sha256_file(path))


def _atomic_save_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}.bin")
    tmp_p.write_bytes(data)
    os.replace(tmp_p, path)


def _atomic_save_json(path: Path, obj: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}.json")
    tmp_p.write_text(json.dumps(dict(obj), indent=2), encoding="utf-8")
    os.replace(tmp_p, path)


def _remove_if_exists(path: Path) -> None:
    try:
        if path.is_file() or path.is_symlink():
            path.unlink()
    except OSError:
        pass


def run_agent_loop(
    ws_dir: Path,
    host_meta: Mapping[str, Any],
    backend: LLMBackend,
    *,
    out_dir: Path | None = None,
    py_exe: Path | None = None,
    max_turns: int = 6,
    py_timeout_s: float = 60.0,
    step_timeout_s: int = 360,
    trace_path: Path | None = None,
    reference_note: str | None = None,
    on_turn: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run the multi-turn TalkFold agent loop against a pre-sanitized workspace.

    Fail-closed guarantee: if ANY backend turn returns ``ok=False`` (or if the
    final state is not ``VALID``), an earlier ``edit.json`` is NEVER promoted
    to ``VALID`` — ``status`` is ``"FAILED"`` and stale ``edit.json`` files are
    removed.
    """
    raw_ws = Path(ws_dir)
    if raw_ws.is_symlink():
        raise RuntimeError(f"Workspace root must not be a symlink: {raw_ws}")
    ws_path = raw_ws.resolve()
    eff_py = Path(py_exe) if py_exe is not None else Path(sys.executable)
    out_path = Path(out_dir).resolve() if out_dir is not None else None
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)
    eff_trace = Path(trace_path) if trace_path is not None else ((out_path / "trace.jsonl") if out_path else (ws_path / "trace.jsonl"))
    _remove_if_exists(eff_trace)
    tracer = TraceWriter(eff_trace)

    task_obj = json.loads(read_regular_file_nofollow(ws_path, "task.json").decode("utf-8"))
    case_id = str(host_meta["case_id"])
    sanitizer_version = str(host_meta.get("sanitizer_version") or "")
    length = int(host_meta["length"])
    chain_ids = host_meta["chain_ids"]
    is_protein_token = host_meta.get("is_protein_token")
    example_relpaths = list(host_meta.get("example_files") or task_obj.get("example_files") or [])

    prompt = build_initial_prompt(
        case_id=case_id,
        length=length,
        anon_chains=host_meta["chains"],
        instruction=str(task_obj.get("instruction", "")),
        max_turns=max_turns,
        example_relpaths=example_relpaths,
        reference_note=reference_note,
    )

    tgt_path = ws_path / "edit.json"
    native_tools = bool(getattr(backend, "native_tools", False))
    cumulative_usage = bool(getattr(backend, "cumulative_usage", False))

    session_id: str | None = None
    last_clean: dict[str, Any] | None = None
    last_rep: dict[str, Any] = {}
    last_status = "NOT_FOUND"
    last_error = ""
    any_turn_failed = False
    final_turn_exec_failed = False
    zero_tool_ok = True
    total_dur = 0.0
    usage_tot = {"input_tokens": 0, "output_tokens": 0}
    n_turns = 0

    try:
        for t in range(1, max_turns + 1):
            n_turns = t
            pre_sig = _file_sig(tgt_path)
            res = backend.step(
                prompt,
                cwd=ws_path,
                session_id=session_id,
                timeout_s=step_timeout_s,
                py_bin_dir=eff_py.parent,
            )
            post_sig = _file_sig(tgt_path)
            native_updated = post_sig is not None and post_sig != pre_sig
            total_dur += float(res.get("duration_s", 0.0))

            u = res.get("usage") or {}
            if cumulative_usage:
                usage_tot["input_tokens"] = max(usage_tot["input_tokens"], int(u.get("input_tokens", 0)))
                usage_tot["output_tokens"] = max(usage_tot["output_tokens"], int(u.get("output_tokens", 0)))
            else:
                usage_tot["input_tokens"] += int(u.get("input_tokens", 0))
                usage_tot["output_tokens"] += int(u.get("output_tokens", 0))
            if not res.get("zero_tool_ok", True):
                zero_tool_ok = False

            tool_events = list(res.get("tool_events") or [])
            if not res.get("ok", False):
                any_turn_failed = True
                last_error = str(res.get("error") or "backend step failed")
                v_status, v_rep, _ = verify_edit_json(ws_path, chain_ids, is_protein_token)
                last_status = v_status
                last_rep = v_rep
                ev_fail: dict[str, Any] = {
                    "turn": t,
                    "ok": False,
                    "prompt": prompt,
                    "prompt_sha256": sha256_bytes(prompt.encode("utf-8")),
                    "error": last_error,
                    "usage": u,
                    "tool_events": tool_events,
                    "verify_status": v_status,
                    "verify_report": v_rep,
                }
                tracer.append(ev_fail)
                if on_turn is not None:
                    on_turn(ev_fail)
                break

            session_id = res.get("session_id")
            resp = str(res.get("text") or "")
            code = _extract_code(resp)
            ev: dict[str, Any] = {
                "turn": t,
                "ok": True,
                "prompt": prompt,
                "prompt_sha256": sha256_bytes(prompt.encode("utf-8")),
                "prompt_chars": len(prompt),
                "duration_s": float(res.get("duration_s", 0.0)),
                "usage": u,
                "response": resp,
                "code": code,
                "tool_events": tool_events,
            }

            v_status, v_rep, v_clean = verify_edit_json(ws_path, chain_ids, is_protein_token)
            ran_bwrap = False
            py_ok: bool | None = None
            if code and ((not native_tools) or (v_clean is None and not native_updated)):
                py_ok, py_out, py_dur = exec_in_bwrap(code, ws_path, eff_py, timeout_s=py_timeout_s)
                v_status, v_rep, v_clean = verify_edit_json(ws_path, chain_ids, is_protein_token)
                ev.update({"py_ok": py_ok, "py_dur_s": py_dur, "py_out": py_out})
                ran_bwrap = True

            turn_exec_failed = False
            if ran_bwrap and py_ok is False:
                turn_exec_failed = True
            elif tool_events:
                last_te = tool_events[-1]
                last_rc = last_te.get("exit_code")
                if (last_rc is not None and int(last_rc) != 0) or str(last_te.get("status", "")) == "failed":
                    turn_exec_failed = True

            final_turn_exec_failed = turn_exec_failed
            last_status = v_status
            last_rep = v_rep
            last_clean = v_clean
            ev.update({"exec_failed": turn_exec_failed, "verify_status": v_status, "verify_report": v_rep})
            tracer.append(ev)
            if on_turn is not None:
                on_turn(ev)

            if v_status == "VALID" and (not ran_bwrap) and (not turn_exec_failed) and _is_done_signal(resp):
                break
            if t == max_turns:
                break

            v_line = json.dumps(v_rep, separators=(",", ":"))
            fb = [f"=== Schema Check ({v_status}) ===\n{v_line}"]
            if ev.get("py_out"):
                fb.insert(0, f"=== Turn {t} Python ===\n{ev['py_out']}")
            if turn_exec_failed:
                fb.append(
                    f"Remaining rounds: {max_turns - t}. The last command/script exited non-zero. "
                    "Fix the failure, re-verify `edit.json`, and reply `DONE` on its own line once clean."
                )
            elif v_status == "VALID":
                fb.append(
                    f"Remaining rounds: {max_turns - t}. Schema check passed (VALID). "
                    "Run your own Python verification/refinement if needed, or reply `DONE` on its own line to finish."
                )
            elif v_status == "NOT_FOUND":
                fb.append(
                    f"Remaining rounds: {max_turns - t}. No `edit.json` found in `.` yet. "
                    "Continue inspecting or write `edit.json` when ready."
                )
            else:
                fb.append(
                    f"Remaining rounds: {max_turns - t}. `edit.json` failed schema validation ({v_status}); "
                    "fix the error above and save a valid `edit.json` in `.`."
                )
            prompt = "\n\n".join(fb)
    finally:
        rel_fn = getattr(backend, "release_workspace", None)
        if callable(rel_fn):
            rel_fn(ws_path)

    succeeded = (
        (not any_turn_failed)
        and (not final_turn_exec_failed)
        and zero_tool_ok
        and (last_status == "VALID")
        and (last_clean is not None)
    )
    edit_out: str | None = None
    dec_out: str | None = None

    if succeeded:
        assert last_clean is not None
        is_noop = len(last_clean["clauses"]) == 0
        if out_path is not None:
            edit_dst = out_path / "edit.json"
            _atomic_save_json(edit_dst, last_clean)
            edit_out = str(edit_dst)
            dec_src = ws_path / "decision_summary.json"
            if dec_src.exists() or dec_src.is_symlink():
                try:
                    dec_bytes = read_regular_file_nofollow(ws_path, "decision_summary.json")
                    dec_dst = out_path / "decision_summary.json"
                    _atomic_save_bytes(dec_dst, dec_bytes)
                    dec_out = str(dec_dst)
                except ValueError:
                    dec_out = None
        else:
            _atomic_save_json(tgt_path, last_clean)
            edit_out = str(tgt_path)
            dec_src = ws_path / "decision_summary.json"
            if dec_src.is_file() and not dec_src.is_symlink():
                dec_out = str(dec_src)
        return {
            "status": "VALID",
            "ok": True,
            "is_noop": is_noop,
            "case_id": case_id,
            "sanitizer_version": sanitizer_version,
            "session_id": session_id,
            "model": getattr(backend, "model", ""),
            "turns": n_turns,
            "repl_turns": n_turns,
            "duration_s": round(total_dur, 2),
            "usage_total": usage_tot,
            "zero_tool_verified": zero_tool_ok,
            "edit_json_path": edit_out,
            "edit_json_sha256": sha256_file(Path(edit_out)) if edit_out else None,
            "decision_summary_path": dec_out,
            "trace_path": str(eff_trace),
            "trace_sha256": sha256_file(eff_trace),
            "verify_report": last_rep,
            "error": "",
        }

    # Fail-closed cleanup: remove stale edit.json so no downstream stage consumes a failed/partial edit.
    _remove_if_exists(tgt_path)
    if out_path is not None:
        _remove_if_exists(out_path / "edit.json")

    if not zero_tool_ok:
        err_msg = "Agent invoked disallowed built-in tool"
    elif last_error:
        err_msg = last_error
    elif final_turn_exec_failed:
        err_msg = "Final turn command/script exited non-zero without subsequent clean verification"
    else:
        err_msg = f"No valid edit.json produced (final status={last_status})"

    return {
        "status": "FAILED",
        "ok": False,
        "is_noop": False,
        "case_id": case_id,
        "sanitizer_version": sanitizer_version,
        "session_id": session_id,
        "model": getattr(backend, "model", ""),
        "turns": n_turns,
        "repl_turns": n_turns,
        "duration_s": round(total_dur, 2),
        "usage_total": usage_tot,
        "zero_tool_verified": zero_tool_ok,
        "edit_json_path": None,
        "edit_json_sha256": None,
        "decision_summary_path": None,
        "trace_path": str(eff_trace),
        "trace_sha256": sha256_file(eff_trace),
        "verify_report": last_rep,
        "error": err_msg,
    }
