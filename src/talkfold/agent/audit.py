"""Append-only JSONL trace writer, deterministic leak scanner, and fail-closed ``audit.json`` writer."""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from talkfold.types import SANITIZER_VERSION

_LEAK_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("url", re.compile(r"https?://\S+", re.IGNORECASE)),
    ("net_import", re.compile(r"\b(?:import\s+(?:socket|urllib|requests|httpx)|from\s+(?:socket|urllib|requests|httpx)\b)")),
    ("host_path", re.compile(r"(?:/(?:home|root|mnt|media)/[^\s'\"`]+|ground_truth|gt_target|gt_alt|native\.cif)", re.IGNORECASE)),
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str | None:
    p = Path(path)
    if p.is_symlink() or not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


class TraceWriter:
    """Append-only crash-safe JSONL trace logger."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, event: Mapping[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(dict(event), ensure_ascii=False) + "\n")


def scan_text_leaks(
    text: str,
    forbidden_ids: Sequence[str] = (),
    canaries: Sequence[str] = (),
) -> list[dict[str, str]]:
    """Scan text for URLs, networking imports, host paths, forbidden IDs, and UUID canaries."""
    if not text:
        return []
    pats: list[tuple[str, re.Pattern[str]]] = list(_LEAK_PATTERNS)
    for fid in forbidden_ids:
        f = str(fid).strip()
        if len(f) >= 4:
            pats.append((f"forbidden_id:{f}", re.compile(rf"(?<![A-Za-z0-9]){re.escape(f)}(?![A-Za-z0-9])", re.IGNORECASE)))
    for can in canaries:
        c = str(can).strip()
        if c:
            pats.append((f"canary:{c[:12]}", re.compile(re.escape(c), re.IGNORECASE)))

    findings: list[dict[str, str]] = []
    for cat, pat in pats:
        for m in pat.finditer(text):
            findings.append({
                "category": cat,
                "match": m.group(0)[:80],
            })
    return findings


def validate_and_scan_trace(
    trace_path: Path,
    forbidden_ids: Sequence[str] = (),
    canaries: Sequence[str] = (),
) -> tuple[list[dict[str, Any]], str | None]:
    """Fail-closed trace validation and leakage scan (checks prompt, text, code, py_out, and tool_events)."""
    p = Path(trace_path)
    if p.is_symlink():
        return [], f"trace file is a symlink: {p}"
    if not p.is_file():
        return [], f"trace file missing: {p}"
    raw_lines = [ln for ln in p.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    if not raw_lines:
        return [], f"trace file is empty: {p}"

    findings: list[dict[str, Any]] = []
    for line_no, raw_line in enumerate(raw_lines, start=1):
        try:
            ev = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            return findings, f"malformed JSONL at line {line_no} in {p.name}: {exc}"
        if not isinstance(ev, dict):
            return findings, f"non-object JSONL record at line {line_no} in {p.name}"
        turn = ev.get("turn")
        for field in ("prompt", "response", "code", "py_out", "error"):
            text = str(ev.get(field) or "")
            if not text:
                continue
            for hit in scan_text_leaks(text, forbidden_ids=forbidden_ids, canaries=canaries):
                findings.append({"turn": turn, "field": field, **hit})
        tool_events = ev.get("tool_events") or []
        if isinstance(tool_events, list):
            for ti, te in enumerate(tool_events):
                if not isinstance(te, dict):
                    continue
                for tf in ("command", "output_preview"):
                    ttext = str(te.get(tf) or "")
                    if not ttext:
                        continue
                    for hit in scan_text_leaks(ttext, forbidden_ids=forbidden_ids, canaries=canaries):
                        findings.append({"turn": turn, "field": f"tool_events[{ti}].{tf}", **hit})
    return findings, None


def scan_trace_leaks(
    trace_path: Path,
    forbidden_ids: Sequence[str] = (),
    canaries: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """Scan every turn of a JSONL trace file for leakage patterns and injected canaries."""
    findings, _err = validate_and_scan_trace(trace_path, forbidden_ids=forbidden_ids, canaries=canaries)
    return findings


def _resolve_trace_path(out_path: Path, tr_ref: str | Path) -> Path:
    """Resolve trace path cleanly without doubling relative prefixes."""
    tp = Path(tr_ref)
    if tp.is_absolute():
        return tp
    cand = out_path / tp
    if cand.exists() or cand.is_symlink():
        return cand
    # Guard against callers passing a path already prefixed by out_path.name
    if tp.parts and tp.parts[0] == out_path.name:
        stripped = out_path / Path(*tp.parts[1:])
        if stripped.exists() or stripped.is_symlink():
            return stripped
    return cand


def write_audit_json(
    out_dir: Path,
    *,
    preflight: Mapping[str, Any] | None = None,
    records: Sequence[Mapping[str, Any]] = (),
    case_map: Sequence[Mapping[str, Any]] = (),
    se3_randomize: bool = True,
    sanitizer_version: str = SANITIZER_VERSION,
    cache_digest: str = "",
    canaries: Sequence[str] = (),
    anonymized: bool | None = None,
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Aggregate preflight proof, sanitizer/cache provenance, and leak scan into ``audit.json``."""
    out_path = Path(out_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    cmap_by_key = {
        str(c.get("key") or f"{c.get('target_id', '')}__{c.get('arm', '')}"): c
        for c in case_map
    }
    leak_hits: list[dict[str, Any]] = []
    audit_errors: list[str] = []
    total_in_tok = 0
    total_out_tok = 0
    turns_list: list[int] = []
    status_counts: dict[str, int] = {"VALID": 0, "INVALID": 0, "FAILED": 0}
    zero_tool_all = True
    ok_count = 0
    all_have_sanitizer_ev = len(records) > 0

    for rec in records:
        if rec.get("ok"):
            ok_count += 1
        if not rec.get("zero_tool_verified", False):
            zero_tool_all = False
        if not rec.get("sanitizer_version"):
            all_have_sanitizer_ev = False
        turns_list.append(int(rec.get("repl_turns", rec.get("turns", 0))))
        vst = str((rec.get("verify_report") or {}).get("status", rec.get("status", "INVALID")))
        status_counts[vst] = status_counts.get(vst, 0) + 1
        u = rec.get("usage_total") or {}
        total_in_tok += int(u.get("input_tokens", 0))
        total_out_tok += int(u.get("output_tokens", 0))

        key = str(rec.get("key") or rec.get("case_id") or "")
        tr_ref = rec.get("trace_file") or rec.get("trace_path")
        if not tr_ref:
            audit_errors.append(f"{key or 'record'}: missing trace_path")
            continue
        tr_p = _resolve_trace_path(out_path, tr_ref)
        cm = cmap_by_key.get(key, {})
        forb = [str(rec.get("target_id", "")), str(cm.get("pdb_id", ""))]
        hits, tr_err = validate_and_scan_trace(tr_p, forbidden_ids=forb, canaries=canaries)
        if tr_err:
            audit_errors.append(f"{key or tr_p.name}: {tr_err}")
        if hits:
            leak_hits.append({"key": key, "hits": hits[:20]})

    provenance: dict[str, str | None] = {}
    for fname in ("llm_edits.jsonl", "case_map.jsonl", "edit.json", "decision_summary.json", "trace.jsonl"):
        fp = out_path / fname
        if fp.is_file() and not fp.is_symlink():
            provenance[fname] = sha256_file(fp)

    preflight_verified = bool(
        isinstance(preflight, Mapping)
        and preflight.get("passed") is True
        and preflight.get("netns_lo_only", True) is True
    )
    eff_anonymized = (
        bool(anonymized) and len(leak_hits) == 0 and not audit_errors
        if anonymized is not None
        else bool(all_have_sanitizer_ev and len(leak_hits) == 0 and not audit_errors)
    )
    all_records_ok = (len(records) > 0) and (ok_count == len(records))
    audit_status = "VALID" if (all_records_ok and not audit_errors and len(leak_hits) == 0) else "FAILED"

    audit: dict[str, Any] = {
        "status": audit_status,
        "audit_error": "; ".join(audit_errors) if audit_errors else "",
        "sanitizer_version": str(sanitizer_version),
        "cache_digest": str(cache_digest),
        "preflight": dict(preflight) if preflight is not None else {},
        "preflight_verified": preflight_verified,
        "anonymized": eff_anonymized,
        "se3_randomized": bool(se3_randomize),
        "total_arms": len(records),
        "ok_arms": ok_count,
        "zero_tool_verified_all": bool(zero_tool_all and len(records) > 0),
        "verifier_status_counts": status_counts,
        "mean_repl_turns": round(sum(turns_list) / max(1, len(turns_list)), 2),
        "total_input_tokens": total_in_tok,
        "total_output_tokens": total_out_tok,
        "leak_arm_count": len(leak_hits),
        "leak_findings": leak_hits[:50],
        "provenance_sha256": provenance,
    }
    if extra:
        audit.update(dict(extra))

    audit_path = out_path / "audit.json"
    tmp_p = out_path / f".audit.json.tmp.{os.getpid()}"
    tmp_p.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    os.replace(tmp_p, audit_path)
    return audit_path
