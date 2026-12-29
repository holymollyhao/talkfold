"""Schema-only validator and neutral telemetry for ``edit.json`` (zero heuristic warnings)."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import numpy as np

from talkfold.isolation import read_regular_file_nofollow

_VALID_CLAUSE_OPS = ("pair", "exists", "forall")


def _compute_hybrid_mask_fracs(
    clauses: list[dict[str, Any]],
    free_residues: list[int],
    chain_ids: np.ndarray,
) -> tuple[float, float]:
    """Compute neutral intra/inter fractions of the hybrid support mask ``M = M_auto | M_free``."""
    L = int(chain_ids.shape[0])
    m = np.zeros((L, L), dtype=bool)
    same_chain = chain_ids[:, None] == chain_ids[None, :]

    intra_guided: set[int] = set()
    active_inter_blocks: set[tuple[int, int]] = set()
    for cl in clauses:
        a = int(cl["anchor"])
        ca = int(chain_ids[a])
        for p in cl["partners"]:
            pi = int(p)
            cp = int(chain_ids[pi])
            if ca == cp:
                intra_guided.add(a)
                intra_guided.add(pi)
            else:
                active_inter_blocks.add((min(ca, cp), max(ca, cp)))

    for r in intra_guided:
        cr = int(chain_ids[r])
        same_r = chain_ids == cr
        m[r, same_r] = True
        m[same_r, r] = True

    for c1, c2 in active_inter_blocks:
        b1 = chain_ids == c1
        b2 = chain_ids == c2
        m[np.ix_(b1, b2)] = True
        m[np.ix_(b2, b1)] = True

    for r in free_residues:
        cr = int(chain_ids[r])
        same_r = chain_ids == cr
        m[r, same_r] = True
        m[same_r, r] = True

    np.fill_diagonal(m, False)
    idx = np.arange(L)
    upper = idx[:, None] < idx[None, :]
    intra_p = upper & same_chain
    inter_p = upper & (~same_chain)
    intra_frac = float(np.sum(m & intra_p) / max(1, int(np.sum(intra_p))))
    inter_frac = float(np.sum(m & inter_p) / max(1, int(np.sum(inter_p)))) if np.any(inter_p) else 0.0
    return intra_frac, inter_frac


def verify_edit_json(
    ws_dir: Path,
    chain_ids: np.ndarray,
    is_protein_token: np.ndarray | None = None,
) -> tuple[str, dict[str, Any], dict[str, Any] | None]:
    """Schema-only validator for ``edit.json``; never rejects NO-OPs (``clauses: []``)."""
    del is_protein_token
    ws_path = Path(ws_dir)
    if ws_path.is_symlink():
        return "INVALID", {"status": "INVALID", "error": "workspace root must not be a symlink"}, None
    edit_p = ws_path / "edit.json"
    if not edit_p.exists() and not edit_p.is_symlink():
        return "NOT_FOUND", {"status": "NOT_FOUND"}, None

    try:
        di0_bytes = read_regular_file_nofollow(ws_path, "di0.npz", max_bytes=256 * 1024 * 1024)
    except Exception as exc:
        return "INVALID", {"status": "INVALID", "error": f"Failed to read di0.npz safely: {exc}"}, None
    with np.load(io.BytesIO(di0_bytes)) as di0:
        L = int(di0["expected_dist"].shape[0])

    cid = np.asarray(chain_ids, dtype=np.int32)
    if cid.shape != (L,):
        return "INVALID", {"status": "INVALID", "error": f"chain_ids shape {cid.shape} != ({L},)"}, None

    try:
        raw_bytes = read_regular_file_nofollow(ws_path, "edit.json", max_bytes=32 * 1024 * 1024)
        raw = json.loads(raw_bytes.decode("utf-8"))
    except Exception as exc:
        return "INVALID", {"status": "INVALID", "error": f"Failed to parse edit.json: {exc}"}, None

    if not isinstance(raw, dict):
        return "INVALID", {"status": "INVALID", "error": "edit.json root must be a JSON object"}, None
    if "clauses" not in raw or not isinstance(raw["clauses"], list):
        return "INVALID", {"status": "INVALID", "error": "edit.json must contain a list field 'clauses'"}, None

    free_raw = raw.get("free_residues", [])
    if not isinstance(free_raw, list):
        return "INVALID", {"status": "INVALID", "error": "'free_residues' must be a list of ints"}, None
    free_set: set[int] = set()
    for idx_val in free_raw:
        if isinstance(idx_val, bool) or not isinstance(idx_val, (int, np.integer)):
            return "INVALID", {"status": "INVALID", "error": f"Invalid free_residues entry: {idx_val!r}"}, None
        iv = int(idx_val)
        if iv < 0 or iv >= L:
            return "INVALID", {"status": "INVALID", "error": f"free_residues index {iv} out of bounds [0, {L - 1}]"}, None
        free_set.add(iv)
    clean_free = sorted(free_set)

    clean_clauses: list[dict[str, Any]] = []
    counts = {"pair": 0, "exists": 0, "forall": 0}
    for ci, cl in enumerate(raw["clauses"]):
        if not isinstance(cl, dict):
            return "INVALID", {"status": "INVALID", "error": f"clauses[{ci}] must be an object"}, None
        op = cl.get("op")
        if op not in _VALID_CLAUSE_OPS:
            return "INVALID", {"status": "INVALID", "error": f"clauses[{ci}].op={op!r} not in {_VALID_CLAUSE_OPS}"}, None
        anchor = cl.get("anchor")
        if isinstance(anchor, bool) or not isinstance(anchor, (int, np.integer)):
            return "INVALID", {"status": "INVALID", "error": f"clauses[{ci}].anchor must be an int"}, None
        anchor_i = int(anchor)
        if anchor_i < 0 or anchor_i >= L:
            return "INVALID", {"status": "INVALID", "error": f"clauses[{ci}].anchor={anchor_i} out of bounds [0, {L - 1}]"}, None

        partners = cl.get("partners")
        if not isinstance(partners, list) or len(partners) == 0:
            return "INVALID", {"status": "INVALID", "error": f"clauses[{ci}].partners must be a non-empty list of ints"}, None
        clean_partners: list[int] = []
        seen_p: set[int] = set()
        for pv in partners:
            if isinstance(pv, bool) or not isinstance(pv, (int, np.integer)):
                return "INVALID", {"status": "INVALID", "error": f"clauses[{ci}].partners contains non-int {pv!r}"}, None
            pi = int(pv)
            if pi < 0 or pi >= L:
                return "INVALID", {"status": "INVALID", "error": f"clauses[{ci}].partners index {pi} out of bounds [0, {L - 1}]"}, None
            if pi == anchor_i:
                return "INVALID", {"status": "INVALID", "error": f"clauses[{ci}].partners contains self-index anchor={anchor_i}"}, None
            if pi not in seen_p:
                seen_p.add(pi)
                clean_partners.append(pi)
        if op == "pair" and len(clean_partners) != 1:
            return "INVALID", {"status": "INVALID", "error": f"clauses[{ci}] op='pair' requires exactly 1 partner, got {len(clean_partners)}"}, None

        lw_raw = cl.get("log_w")
        if not isinstance(lw_raw, list) or len(lw_raw) != 64:
            return "INVALID", {"status": "INVALID", "error": f"clauses[{ci}].log_w must be a list of 64 finite floats"}, None
        try:
            lw = np.asarray(lw_raw, dtype=np.float32)
        except Exception as exc:
            return "INVALID", {"status": "INVALID", "error": f"clauses[{ci}].log_w parse error: {exc}"}, None
        if lw.shape != (64,) or not np.all(np.isfinite(lw)):
            return "INVALID", {"status": "INVALID", "error": f"clauses[{ci}].log_w must have 64 finite values"}, None
        if float(np.max(lw)) > 1e-3:
            return "INVALID", {"status": "INVALID", "error": f"clauses[{ci}].log_w must satisfy log_w <= 0 (max={float(np.max(lw)):.4f})"}, None
        lw_clean = np.clip(lw - np.max(lw), -50.0, 0.0).astype(np.float32)
        clean_clauses.append({
            "op": op,
            "anchor": anchor_i,
            "partners": clean_partners,
            "log_w": [round(float(x), 6) for x in lw_clean.tolist()],
        })
        counts[op] += 1

    intra_frac, inter_frac = _compute_hybrid_mask_fracs(clean_clauses, clean_free, cid)
    report: dict[str, Any] = {
        "status": "VALID",
        "schema": "clause_v1",
        "n_clauses": len(clean_clauses),
        "n_pair": counts["pair"],
        "n_exists": counts["exists"],
        "n_forall": counts["forall"],
        "n_free_res": len(clean_free),
        "mask_intra_frac": round(intra_frac, 5),
        "mask_inter_frac": round(inter_frac, 5),
    }
    return "VALID", report, {"clauses": clean_clauses, "free_residues": clean_free}
