"""2-axis error decomposition separating (1) LLM reasoning vs GT and (2) TTO 3D realization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from talkfold.evaluation.geometry import (
    bioemu_geom_valid,
    compute_region_bb_rmsd,
    extract_backbone_residues,
    extract_seq_and_cb,
    load_atom_array,
    map_ref_cb_to_target_seq,
)
from talkfold.evaluation.gpcr import exact_hypergeom_success_at_k


def is_kinase_relaxed_sample(sample: dict[str, Any], cutoff: float, pair_rmsd: float | None) -> bool:
    """ConforNets kinase relaxed success criterion."""
    if not sample.get("geom_valid", False):
        return False
    rt = sample.get("rmsd_target_A")
    ra = sample.get("rmsd_alt_A")
    if rt is None or ra is None or pair_rmsd is None:
        return False
    thr = max(float(cutoff), 0.5 * float(pair_rmsd))
    return (float(rt) <= thr) and (float(rt) < float(ra))


def _resolve_gt_path(target_rec: dict[str, Any], which: str, gt_assets_dir: Path | None) -> Path:
    rel_key = f"gt_{which}_relpath"
    abs_key = f"gt_{which}_path"
    if rel_key in target_rec and gt_assets_dir is not None:
        cand = Path(gt_assets_dir) / target_rec[rel_key]
        if cand.is_file():
            return cand
    raw = target_rec.get(abs_key)
    if raw:
        p = Path(raw)
        if p.is_file():
            return p
        if gt_assets_dir is not None and "/assets/" in str(raw):
            rel = str(raw).split("/assets/", 1)[1]
            cand = Path(gt_assets_dir) / rel
            if cand.is_file():
                return cand
    raise FileNotFoundError(
        f"Cannot resolve GT {which} path for {target_rec.get('target_id')} (gt_assets_dir={gt_assets_dir})"
    )


def dist_to_bin(d: float, bin_edges: np.ndarray, n_bins: int) -> int:
    """Map scalar distance (Angstrom) to distogram bin index."""
    if len(bin_edges) == n_bins - 1:
        return int(np.clip(np.searchsorted(bin_edges, d, side="right"), 0, n_bins - 1))
    return int(np.clip(np.searchsorted(bin_edges[1:-1], d, side="right"), 0, n_bins - 1))


def _bin_intervals(bin_edges: np.ndarray, n_bins: int) -> list[tuple[float, float]]:
    """Return ``[(lo, hi), ...]`` intervals for ``n_bins`` (last bin open at ``+inf``)."""
    edges = np.asarray(bin_edges, dtype=np.float64)
    if len(edges) == n_bins + 1:
        ivs = [(float(edges[b]), float(edges[b + 1])) for b in range(n_bins - 1)]
        ivs.append((float(edges[n_bins - 1]), float("inf")))
        return ivs
    if len(edges) == n_bins - 1:
        ivs = [(0.0, float(edges[0]))]
        ivs.extend((float(edges[b - 1]), float(edges[b])) for b in range(1, n_bins - 1))
        ivs.append((float(edges[n_bins - 2]), float("inf")))
        return ivs
    raise ValueError(f"Expected {n_bins + 1} or {n_bins - 1} bin edges for {n_bins} bins, got {len(edges)}")


def _distance_to_interval_union(d: float, intervals: list[tuple[float, float]]) -> float:
    """Exact minimum distance from ``d`` to the union of disjoint accepted bin intervals."""
    best = float("inf")
    for lo, hi in intervals:
        if lo <= d <= hi:
            return 0.0
        dist = (lo - d) if d < lo else (d - hi)
        if dist < best:
            best = dist
    return best


def eval_logw_clause(
    clause: dict[str, Any],
    coords: np.ndarray,
    bin_edges: np.ndarray,
    bin_centers: np.ndarray,
) -> dict[str, Any] | None:
    """Evaluate a single ``pair`` / ``exists`` / ``forall`` ``log_w`` clause on 3D coords."""
    op = str(clause.get("op", "pair"))
    anc = int(clause["anchor"])
    parts = [
        int(p)
        for p in clause.get("partners", [])
        if 0 <= int(p) < len(coords) and not np.isnan(coords[int(p), 0])
    ]
    if anc < 0 or anc >= len(coords) or np.isnan(coords[anc, 0]) or not parts:
        return None

    lw = np.asarray(clause["log_w"], dtype=np.float64)
    lw_norm = lw - np.max(lw)
    n_bins = len(lw_norm)
    centers = bin_centers[:n_bins]
    acc_mask = lw_norm >= -1.5
    acc_indices = [int(i) for i in np.nonzero(acc_mask)[0]]
    if not acc_indices:
        acc_indices = [int(np.argmax(lw_norm))]
    all_ivs = _bin_intervals(bin_edges, n_bins)
    acc_ivs = [all_ivs[b] for b in acc_indices]

    acc_centers = centers[acc_indices]
    lo_acc = float(acc_centers[0])
    hi_acc = float(acc_centers[-1])
    open_high = bool(acc_mask[-1])
    peak_d = float(np.mean(acc_centers))
    if open_high:
        peak_d = max(peak_d, lo_acc + 3.0)

    dists = np.linalg.norm(coords[parts] - coords[anc][None, :], axis=-1)
    pens = np.array([-lw_norm[dist_to_bin(float(d), bin_edges, n_bins)] for d in dists], dtype=np.float64)
    errs = np.array([_distance_to_interval_union(float(d), acc_ivs) for d in dists], dtype=np.float64)

    if op == "exists":
        k = int(np.argmin(pens))
    elif op == "forall":
        k = int(np.argmax(pens))
    else:
        k = 0

    pen = float(pens[k])
    err = float(errs[k])
    d_eff = float(dists[k])
    sat = (pen <= 1.5) or (err <= 1.0)
    return {
        "op": op,
        "anchor": anc,
        "chosen_partner": parts[k],
        "sat": bool(sat),
        "pen": pen,
        "err_A": err,
        "d_eff_A": d_eff,
        "lo_acc_A": lo_acc,
        "hi_acc_A": hi_acc,
        "open_high": open_high,
        "peak_d_A": peak_d,
    }


def _safe_mean(vals: list[float]) -> float | None:
    return round(float(np.mean(vals)), 4) if vals else None


def _safe_median(vals: list[float]) -> float | None:
    return round(float(np.median(vals)), 4) if vals else None


def aggregate_3d_metrics(
    metrics_dir: Path,
    targets: list[dict[str, Any]],
    *,
    num_seeds: int = 5,
    num_samples: int = 5,
) -> dict[str, Any]:
    """Aggregate per-family 3D metrics and per-seed outcomes for Axis-1 -> 3D coupling."""
    by_fam: dict[str, list[dict[str, Any]]] = {"gpcr": [], "kinase": [], "transporter": []}
    per_target_out: dict[str, Any] = {}

    for t in targets:
        tid = t["target_id"]
        fam = str(t.get("family", "gpcr"))
        mp = Path(metrics_dir) / tid / "metrics.json"
        if not mp.is_file():
            continue
        m = json.loads(mp.read_text(encoding="utf-8"))
        samples = [
            s
            for s in m.get("samples", [])
            if int(s.get("seed_idx", 0)) < num_seeds and int(s.get("sample_idx", 0)) < num_samples
        ]
        if not samples:
            continue
        cutoff = float(m.get("rmsd_cutoff_A", t.get("rmsd_cutoff_A", 2.0)))
        pair_rmsd = m.get("pair_region_rmsd_A")

        valid_samples = [s for s in samples if s.get("geom_valid", False) and s.get("rmsd_target_A") is not None]
        n_tot = len(samples)
        n_valid = len(valid_samples)

        ranked = sorted(samples, key=lambda s: float(s.get("ranking_score", -1e9)), reverse=True)
        top1 = ranked[0]
        top1_rmsd = top1.get("rmsd_target_A")
        top1_strict = bool(top1.get("geom_valid", False) and top1_rmsd is not None and float(top1_rmsd) <= cutoff)

        strict_hits = sum(
            1
            for s in samples
            if s.get("geom_valid", False) and s.get("rmsd_target_A") is not None and float(s["rmsd_target_A"]) <= cutoff
        )
        s5_strict = exact_hypergeom_success_at_k(n_tot, strict_hits, 5)
        reach_strict = strict_hits > 0
        best_rmsd = min(
            (float(s["rmsd_target_A"]) for s in samples if s.get("rmsd_target_A") is not None),
            default=None,
        )

        rec: dict[str, Any] = {
            "target_id": tid,
            "family": fam,
            "n_samples": n_tot,
            "geom_valid_pct": 100.0 * n_valid / n_tot,
            "top1_strict": top1_strict,
            "top1_rmsd_A": float(top1_rmsd) if top1_rmsd is not None else None,
            "best_rmsd_A": best_rmsd,
            "s5_strict": s5_strict,
            "reach_strict": reach_strict,
            "per_seed": {},
        }

        if fam == "kinase":
            rel_hits = sum(1 for s in samples if is_kinase_relaxed_sample(s, cutoff, pair_rmsd))
            rec["top1_relaxed"] = is_kinase_relaxed_sample(top1, cutoff, pair_rmsd)
            rec["s5_relaxed"] = exact_hypergeom_success_at_k(n_tot, rel_hits, 5)
            rec["reach_relaxed"] = rel_hits > 0

        tto_by_seed = {int(x["seed_idx"]): x for x in m.get("per_seed_tto", [])}
        for s_idx in range(num_seeds):
            ss = [s for s in samples if int(s.get("seed_idx", -1)) == s_idx]
            if not ss:
                continue
            ss_ranked = sorted(ss, key=lambda x: float(x.get("ranking_score", -1e9)), reverse=True)
            st1 = ss_ranked[0]
            if fam == "kinase":
                seed_t1_ok = is_kinase_relaxed_sample(st1, cutoff, pair_rmsd)
                seed_any_ok = any(is_kinase_relaxed_sample(x, cutoff, pair_rmsd) for x in ss)
                seed_strict_any = any(
                    x.get("geom_valid", False) and x.get("rmsd_target_A") is not None and float(x["rmsd_target_A"]) <= cutoff
                    for x in ss
                )
            else:
                seed_t1_ok = bool(
                    st1.get("geom_valid", False) and st1.get("rmsd_target_A") is not None and float(st1["rmsd_target_A"]) <= cutoff
                )
                seed_any_ok = any(
                    x.get("geom_valid", False) and x.get("rmsd_target_A") is not None and float(x["rmsd_target_A"]) <= cutoff
                    for x in ss
                )
                seed_strict_any = seed_any_ok
            rec["per_seed"][s_idx] = {
                "top1_ok": seed_t1_ok,
                "any5_ok": seed_any_ok,
                "strict_any5_ok": seed_strict_any,
                "top1_rmsd_A": float(st1["rmsd_target_A"]) if st1.get("rmsd_target_A") is not None else None,
                "best5_rmsd_A": min((float(x["rmsd_target_A"]) for x in ss if x.get("rmsd_target_A") is not None), default=None),
                "top1_cif_path": str(st1.get("cif_path", "")),
                "geom_valid_pct": 100.0 * sum(1 for x in ss if x.get("geom_valid", False)) / len(ss),
                "tto_best_loss": tto_by_seed.get(s_idx, {}).get("best_loss"),
                "tto_is_noop": tto_by_seed.get(s_idx, {}).get("is_noop"),
            }

        by_fam.setdefault(fam, []).append(rec)
        per_target_out[tid] = rec

    summary: dict[str, Any] = {}
    for fam, rows in by_fam.items():
        if not rows:
            continue
        fsum: dict[str, Any] = {
            "n": len(rows),
            "top1_success_pct": round(100.0 * float(np.mean([r["top1_strict"] for r in rows])), 2),
            "success_at_5_pct": round(100.0 * float(np.mean([r["s5_strict"] for r in rows])), 2),
            "reachability_25_pct": round(100.0 * float(np.mean([r["reach_strict"] for r in rows])), 2),
            "top1_median_rmsd_A": _safe_median([r["top1_rmsd_A"] for r in rows if r["top1_rmsd_A"] is not None]),
            "top1_mean_rmsd_A": _safe_mean([r["top1_rmsd_A"] for r in rows if r["top1_rmsd_A"] is not None]),
            "best_mean_rmsd_A": _safe_mean([r["best_rmsd_A"] for r in rows if r["best_rmsd_A"] is not None]),
            "geom_valid_pct": round(float(np.mean([r["geom_valid_pct"] for r in rows])), 2),
        }
        if fam == "kinase":
            fsum["relaxed_top1_pct"] = round(100.0 * float(np.mean([r["top1_relaxed"] for r in rows])), 2)
            fsum["relaxed_success_at_5_pct"] = round(100.0 * float(np.mean([r["s5_relaxed"] for r in rows])), 2)
            fsum["relaxed_reachability_25_pct"] = round(100.0 * float(np.mean([r["reach_relaxed"] for r in rows])), 2)
        summary[fam] = fsum

    return {"summary": summary, "per_target": per_target_out}


def precompute_gt_and_b0(
    targets: list[dict[str, Any]],
    cache_dir: Path,
    gt_assets_dir: Path | None,
    *,
    num_seeds: int = 5,
) -> dict[str, Any]:
    """Load GT target/alt CB coordinates and per-seed ``b0`` geometry once for reuse."""
    cache: dict[str, Any] = {}
    for t in targets:
        tid = t["target_id"]
        seq = str(t["sequence"])
        gt_tgt_p = _resolve_gt_path(t, "target", gt_assets_dir)
        gt_alt_p = _resolve_gt_path(t, "alt", gt_assets_dir)

        tgt_seq_cb, tgt_cb_raw = extract_seq_and_cb(gt_tgt_p)
        alt_seq_cb, alt_cb_raw = extract_seq_and_cb(gt_alt_p)
        gt_tgt_cb = map_ref_cb_to_target_seq(seq, tgt_seq_cb, tgt_cb_raw)
        gt_alt_cb = map_ref_cb_to_target_seq(seq, alt_seq_cb, alt_cb_raw)

        tgt_seq_bb, tgt_bb = extract_backbone_residues(load_atom_array(gt_tgt_p))
        alt_seq_bb, alt_bb = extract_backbone_residues(load_atom_array(gt_alt_p))
        pair_rmsd = compute_region_bb_rmsd(
            tgt_seq_bb, tgt_bb, alt_seq_bb, alt_bb, t.get("alt_align_ranges"), t.get("alt_metric_ranges")
        )

        metric_set: set[int] = set()
        if t.get("tgt_metric_ranges"):
            for s0, e0 in t["tgt_metric_ranges"]:
                metric_set.update(range(max(0, int(s0)), min(len(seq), int(e0))))

        seeds_info: dict[int, Any] = {}
        cutoff = float(t.get("rmsd_cutoff_A", 2.0))
        fam = str(t.get("family", "gpcr"))
        for s_idx in range(num_seeds):
            sdir_base = Path(cache_dir) / tid / f"seed_{s_idx:02d}"
            cdir = (sdir_base / "cache") if (sdir_base / "cache" / "x0_extra.npz").is_file() else sdir_base
            x0 = np.load(cdir / "x0_extra.npz")
            di0 = np.load(cdir / "di0_lite.npz")
            b0_cif = cdir / "b0_sample_0.cif"
            b0_seq, b0_bb = extract_backbone_residues(load_atom_array(b0_cif))
            b0_rt = compute_region_bb_rmsd(
                b0_seq, b0_bb, tgt_seq_bb, tgt_bb, t.get("tgt_align_ranges"), t.get("tgt_metric_ranges")
            )
            b0_ra = compute_region_bb_rmsd(
                b0_seq, b0_bb, alt_seq_bb, alt_bb, t.get("alt_align_ranges"), t.get("alt_metric_ranges")
            )
            b0_valid = bioemu_geom_valid(b0_bb)
            if fam == "kinase":
                thr = max(cutoff, 0.5 * float(pair_rmsd)) if pair_rmsd is not None else cutoff
                b0_in_target = bool(
                    b0_valid and b0_rt is not None and b0_ra is not None and b0_rt <= thr and b0_rt < b0_ra
                )
            else:
                b0_in_target = bool(b0_valid and b0_rt is not None and b0_rt <= cutoff)
            seeds_info[s_idx] = {
                "b0_cb": np.asarray(x0["coords_cb"], dtype=np.float64),
                "bin_edges": np.asarray(di0["bin_edges"], dtype=np.float64),
                "bin_centers": np.asarray(di0["bin_centers"], dtype=np.float64),
                "b0_rmsd_tgt": float(b0_rt) if b0_rt is not None else None,
                "b0_rmsd_alt": float(b0_ra) if b0_ra is not None else None,
                "b0_in_target": b0_in_target,
            }

        cache[tid] = {
            "family": fam,
            "length": len(seq),
            "metric_set": metric_set,
            "pair_rmsd": float(pair_rmsd) if pair_rmsd is not None else None,
            "gt_tgt_cb": gt_tgt_cb,
            "gt_alt_cb": gt_alt_cb,
            "seeds": seeds_info,
        }
    return cache


def _load_trace_and_validity(wdir: Path) -> tuple[dict[str, Any], bool, dict[str, Any]]:
    """Load trace/audit metadata for either release or legacy workspace layout (fail-closed)."""
    audit_p = wdir / "audit.json"
    audit_doc: dict[str, Any] = {}
    if audit_p.is_file():
        try:
            audit_doc = json.loads(audit_p.read_text(encoding="utf-8"))
        except Exception:
            return {}, False, {}
        if audit_doc.get("status") != "VALID":
            return {}, False, audit_doc

    jsonl_p = wdir / "trace.jsonl"
    if jsonl_p.is_file():
        raw_lines = [ln for ln in jsonl_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not raw_lines:
            return {}, False, audit_doc
        turns: list[dict[str, Any]] = []
        for ln in raw_lines:
            try:
                turns.append(json.loads(ln))
            except json.JSONDecodeError:
                return {}, False, audit_doc
        tot_dur = sum(float(ev.get("duration_s", 0.0)) for ev in turns)
        out_tok = sum(int((ev.get("usage") or {}).get("output_tokens", 0)) for ev in turns)
        tr_ok = all(bool(ev.get("ok", True)) for ev in turns) and (
            turns[-1].get("verify_status") == "VALID"
        )
        return (
            {
                "status": "VALID" if tr_ok else "FAILED",
                "n_turns": len(turns),
                "total_duration_s": tot_dur,
                "usage_total": {"output_tokens": out_tok},
            },
            tr_ok,
            audit_doc,
        )

    for fname in ("trace.json", "codex_trace.json"):
        tp = wdir / fname
        if tp.is_file():
            try:
                tr = json.loads(tp.read_text(encoding="utf-8"))
            except Exception:
                return {}, False, audit_doc
            return tr, str(tr.get("status", "")).upper() == "VALID", audit_doc
    return {}, False, audit_doc


def _load_release_seed_3d(wdir: Path) -> dict[str, Any] | None:
    """Read release per-seed ``steer/confidence.json`` + ``steer/sample_*.cif`` if present."""
    conf_p = wdir / "steer" / "confidence.json"
    cifs = sorted((wdir / "steer").glob("sample_*.cif")) if (wdir / "steer").is_dir() else []
    if not conf_p.is_file() or not cifs:
        return None
    try:
        conf = json.loads(conf_p.read_text(encoding="utf-8"))
    except Exception:
        return None
    scores = {int(x["sample_idx"]): float(x["ranking_score"]) for x in conf.get("samples", [])}
    best_i = max(range(len(cifs)), key=lambda i: scores.get(i, -1e9))
    tto = dict(conf.get("tto_metrics") or {})
    return {
        "top1_ok": False,
        "any5_ok": False,
        "strict_any5_ok": False,
        "top1_rmsd_A": None,
        "best5_rmsd_A": None,
        "top1_cif_path": str(cifs[best_i]),
        "geom_valid_pct": 0.0,
        "tto_best_loss": tto.get("best_loss"),
        "tto_is_noop": conf.get("is_noop"),
    }


def analyze_model_2axis(
    model_name: str,
    edits_dir: Path,
    metrics_dir: Path | None,
    targets: list[dict[str, Any]],
    gt_cache: dict[str, Any],
    *,
    num_seeds: int = 5,
    eval_cifs: bool = False,
) -> dict[str, Any]:
    """Run 2-axis decomposition across ``targets x num_seeds`` workspaces."""
    res_3d = (
        aggregate_3d_metrics(metrics_dir, targets, num_seeds=num_seeds)
        if (metrics_dir is not None and Path(metrics_dir).is_dir())
        else None
    )
    per_target_3d = res_3d["per_target"] if res_3d else {}

    ws_rows: list[dict[str, Any]] = []
    clause_rows: list[dict[str, Any]] = []

    for t in targets:
        tid = t["target_id"]
        fam = str(t.get("family", "gpcr"))
        ginfo = gt_cache[tid]
        gt_tgt_cb = ginfo["gt_tgt_cb"]
        gt_alt_cb = ginfo["gt_alt_cb"]
        metric_set = ginfo["metric_set"]

        for s_idx in range(num_seeds):
            sinfo = ginfo["seeds"][s_idx]
            b0_cb = sinfo["b0_cb"]
            bin_edges = sinfo["bin_edges"]
            bin_centers = sinfo["bin_centers"]

            wdir = Path(edits_dir) / tid / f"seed_{s_idx:02d}"
            ep = wdir / "edit.json"
            if not ep.is_file() and (wdir / "workspace" / "edit.json").is_file():
                ep = wdir / "workspace" / "edit.json"

            tr, trace_valid, _audit_doc = _load_trace_and_validity(wdir)
            ed_raw: Any = {}
            edit_parse_ok = False
            if ep.is_file():
                try:
                    ed_raw = json.loads(ep.read_text(encoding="utf-8"))
                    edit_parse_ok = isinstance(ed_raw, dict) and isinstance(ed_raw.get("clauses"), list)
                except Exception:
                    edit_parse_ok = False
            is_fallback = isinstance(ed_raw, dict) and ("fallback_noop_reason" in ed_raw)
            is_valid = ep.is_file() and edit_parse_ok and (not is_fallback) and trace_valid
            ed = ed_raw if is_valid else {}
            clauses = ed.get("clauses", []) if is_valid else []
            free_res = [int(r) for r in ed.get("free_residues", [])] if is_valid else []
            is_noop = is_valid and (len(clauses) == 0)

            usage = tr.get("usage_total") or {}
            seed_3d = per_target_3d.get(tid, {}).get("per_seed", {}).get(s_idx)
            if seed_3d is None:
                seed_3d = _load_release_seed_3d(wdir)

            p3d_cb: np.ndarray | None = None
            if eval_cifs and seed_3d and seed_3d.get("top1_cif_path"):
                cp = Path(seed_3d["top1_cif_path"])
                if cp.is_file():
                    pseq, pcb = extract_seq_and_cb(cp)
                    if len(pcb) == ginfo["length"]:
                        p3d_cb = pcb
                    else:
                        p3d_cb = map_ref_cb_to_target_seq(str(t["sequence"]), pseq, pcb)

            ws_gt_tgt_sats: list[float] = []
            ws_gt_alt_sats: list[float] = []
            ws_disc: list[float] = []
            ws_sign: list[float] = []
            ws_gt_errs: list[float] = []
            ws_b0_sats: list[float] = []
            ws_p3d_sats: list[float] = []
            touched_res: set[int] = set(free_res)

            for cl in clauses:
                touched_res.add(int(cl["anchor"]))
                touched_res.update(int(p) for p in cl.get("partners", []))

                r_tgt = eval_logw_clause(cl, gt_tgt_cb, bin_edges, bin_centers)
                r_alt = eval_logw_clause(cl, gt_alt_cb, bin_edges, bin_centers)
                r_b0 = eval_logw_clause(cl, b0_cb, bin_edges, bin_centers)
                r_p3d = eval_logw_clause(cl, p3d_cb, bin_edges, bin_centers) if p3d_cb is not None else None

                if r_tgt is None or r_b0 is None:
                    continue

                ws_gt_tgt_sats.append(1.0 if r_tgt["sat"] else 0.0)
                ws_gt_errs.append(float(r_tgt["err_A"]))
                ws_b0_sats.append(1.0 if r_b0["sat"] else 0.0)

                disc = None
                if r_alt is not None:
                    ws_gt_alt_sats.append(1.0 if r_alt["sat"] else 0.0)
                    disc = float(r_tgt["pen"]) + 0.2 < float(r_alt["pen"])
                    ws_disc.append(1.0 if disc else 0.0)

                anc = int(cl["anchor"])
                part = int(r_tgt["chosen_partner"])
                d_b0_p = float(np.linalg.norm(b0_cb[part] - b0_cb[anc]))
                d_tgt_p = float(np.linalg.norm(gt_tgt_cb[part] - gt_tgt_cb[anc]))
                true_delta = d_tgt_p - d_b0_p
                edit_delta = float(r_tgt["peak_d_A"]) - d_b0_p
                sign_ok = None
                if abs(true_delta) >= 1.0 and abs(edit_delta) >= 0.5:
                    sign_ok = (true_delta * edit_delta) > 0.0
                    ws_sign.append(1.0 if sign_ok else 0.0)

                if r_p3d is not None:
                    ws_p3d_sats.append(1.0 if r_p3d["sat"] else 0.0)

                clause_rows.append(
                    {
                        "family": fam,
                        "target_id": tid,
                        "seed_idx": s_idx,
                        "gt_tgt_sat": r_tgt["sat"],
                        "gt_alt_sat": r_alt["sat"] if r_alt is not None else None,
                        "disc": disc,
                        "sign_ok": sign_ok,
                        "gt_tgt_err_A": r_tgt["err_A"],
                        "b0_sat": r_b0["sat"],
                        "p3d_sat": r_p3d["sat"] if r_p3d is not None else None,
                    }
                )

            region_hit = (len(touched_res & metric_set) > 0) if (metric_set and not is_noop and is_valid) else None
            ws_gt_sat_mean = float(np.mean(ws_gt_tgt_sats)) if ws_gt_tgt_sats else None
            ws_disc_mean = float(np.mean(ws_disc)) if ws_disc else None
            accurate_edit = None
            if is_valid and not is_noop and ws_gt_sat_mean is not None:
                accurate_edit = bool(
                    ws_gt_sat_mean >= 0.60 and (ws_disc_mean is None or ws_disc_mean >= 0.50)
                )

            ws_rows.append(
                {
                    "family": fam,
                    "target_id": tid,
                    "seed_idx": s_idx,
                    "valid": is_valid,
                    "is_noop": is_noop,
                    "n_clauses": len(clauses),
                    "n_free": len(free_res),
                    "n_turns": int(tr.get("n_turns", 0)),
                    "duration_s": float(tr.get("total_duration_s", 0.0)),
                    "output_tokens": int(usage.get("output_tokens", 0)),
                    "b0_in_target": sinfo["b0_in_target"],
                    "b0_rmsd_tgt": sinfo["b0_rmsd_tgt"],
                    "gt_tgt_sat": ws_gt_sat_mean,
                    "gt_alt_sat": float(np.mean(ws_gt_alt_sats)) if ws_gt_alt_sats else None,
                    "disc_rate": ws_disc_mean,
                    "sign_acc": float(np.mean(ws_sign)) if ws_sign else None,
                    "gt_tgt_err_A": float(np.mean(ws_gt_errs)) if ws_gt_errs else None,
                    "b0_clause_sat": float(np.mean(ws_b0_sats)) if ws_b0_sats else None,
                    "p3d_clause_sat": float(np.mean(ws_p3d_sats)) if ws_p3d_sats else None,
                    "region_hit": region_hit,
                    "accurate_edit": accurate_edit,
                    "seed_3d": seed_3d,
                }
            )

    def summarize_subset(rows: list[dict[str, Any]], crows: list[dict[str, Any]]) -> dict[str, Any]:
        n_tot = len(rows)
        val_rows = [r for r in rows if r["valid"]]
        act_rows = [r for r in val_rows if not r["is_noop"]]
        b0_pass = [r for r in val_rows if r["b0_in_target"]]
        b0_fail = [r for r in val_rows if not r["b0_in_target"]]

        out: dict[str, Any] = {
            "n_workspaces": n_tot,
            "valid_pct": round(100.0 * len(val_rows) / n_tot, 2) if n_tot else 0.0,
            "noop_pct": round(100.0 * sum(1 for r in val_rows if r["is_noop"]) / len(val_rows), 2) if val_rows else 0.0,
            "mean_clauses_active": _safe_mean([float(r["n_clauses"]) for r in act_rows]),
            "mean_free_active": _safe_mean([float(r["n_free"]) for r in act_rows]),
            "mean_turns": _safe_mean([float(r["n_turns"]) for r in val_rows if r["n_turns"] > 0]),
            "mean_duration_s": _safe_mean([float(r["duration_s"]) for r in val_rows if r["duration_s"] > 0]),
            "mean_output_tokens": _safe_mean([float(r["output_tokens"]) for r in val_rows if r["output_tokens"] > 0]),
            "noop_on_b0_pass_pct": (
                round(100.0 * sum(1 for r in b0_pass if r["is_noop"]) / len(b0_pass), 2) if b0_pass else None
            ),
            "n_b0_pass": len(b0_pass),
            "false_noop_on_b0_fail_pct": (
                round(100.0 * sum(1 for r in b0_fail if r["is_noop"]) / len(b0_fail), 2) if b0_fail else None
            ),
            "n_b0_fail": len(b0_fail),
            "axis1_workspace_level": {
                "n_active_scored": sum(1 for r in act_rows if r["gt_tgt_sat"] is not None),
                "gt_target_clause_sat_pct": (
                    round(100.0 * float(np.mean([r["gt_tgt_sat"] for r in act_rows if r["gt_tgt_sat"] is not None])), 2)
                    if any(r["gt_tgt_sat"] is not None for r in act_rows)
                    else None
                ),
                "gt_alt_clause_sat_pct": (
                    round(100.0 * float(np.mean([r["gt_alt_sat"] for r in act_rows if r["gt_alt_sat"] is not None])), 2)
                    if any(r["gt_alt_sat"] is not None for r in act_rows)
                    else None
                ),
                "state_discrimination_pct": (
                    round(100.0 * float(np.mean([r["disc_rate"] for r in act_rows if r["disc_rate"] is not None])), 2)
                    if any(r["disc_rate"] is not None for r in act_rows)
                    else None
                ),
                "displacement_sign_acc_pct": (
                    round(100.0 * float(np.mean([r["sign_acc"] for r in act_rows if r["sign_acc"] is not None])), 2)
                    if any(r["sign_acc"] is not None for r in act_rows)
                    else None
                ),
                "gt_target_band_err_mean_A": _safe_mean(
                    [float(r["gt_tgt_err_A"]) for r in act_rows if r["gt_tgt_err_A"] is not None]
                ),
                "metric_region_hit_pct": (
                    round(
                        100.0 * float(np.mean([1.0 if r["region_hit"] else 0.0 for r in act_rows if r["region_hit"] is not None])),
                        2,
                    )
                    if any(r["region_hit"] is not None for r in act_rows)
                    else None
                ),
                "accurate_edit_rate_pct": (
                    round(
                        100.0 * float(np.mean([1.0 if r["accurate_edit"] else 0.0 for r in act_rows if r["accurate_edit"] is not None])),
                        2,
                    )
                    if any(r["accurate_edit"] is not None for r in act_rows)
                    else None
                ),
            },
            "axis1_clause_level": {
                "n_clauses": len(crows),
                "gt_target_sat_pct": (
                    round(100.0 * float(np.mean([1.0 if c["gt_tgt_sat"] else 0.0 for c in crows])), 2)
                    if crows
                    else None
                ),
                "gt_alt_sat_pct": (
                    round(100.0 * float(np.mean([1.0 if c["gt_alt_sat"] else 0.0 for c in crows if c["gt_alt_sat"] is not None])), 2)
                    if any(c["gt_alt_sat"] is not None for c in crows)
                    else None
                ),
                "state_discrimination_pct": (
                    round(100.0 * float(np.mean([1.0 if c["disc"] else 0.0 for c in crows if c["disc"] is not None])), 2)
                    if any(c["disc"] is not None for c in crows)
                    else None
                ),
                "displacement_sign_acc_pct": (
                    round(100.0 * float(np.mean([1.0 if c["sign_ok"] else 0.0 for c in crows if c["sign_ok"] is not None])), 2)
                    if any(c["sign_ok"] is not None for c in crows)
                    else None
                ),
                "gt_target_band_err_mean_A": _safe_mean([float(c["gt_tgt_err_A"]) for c in crows]),
            },
        }

        s3d_act = [r for r in act_rows if r["seed_3d"] is not None]
        if s3d_act:
            losses = [
                float(r["seed_3d"]["tto_best_loss"])
                for r in s3d_act
                if r["seed_3d"].get("tto_best_loss") is not None
            ]
            b0_sats = [float(r["b0_clause_sat"]) for r in s3d_act if r["b0_clause_sat"] is not None]
            p3d_sats = [float(r["p3d_clause_sat"]) for r in s3d_act if r["p3d_clause_sat"] is not None]
            acc_yes = [r for r in s3d_act if r["accurate_edit"] is True]
            acc_no = [r for r in s3d_act if r["accurate_edit"] is False]
            out["axis2_tto_and_coupling"] = {
                "n_active_3d_seeds": len(s3d_act),
                "tto_best_loss_mean": _safe_mean(losses),
                "tto_best_loss_median": _safe_median(losses),
                "b0_clause_sat_pct": round(100.0 * float(np.mean(b0_sats)), 2) if b0_sats else None,
                "p3d_top1_clause_sat_pct": round(100.0 * float(np.mean(p3d_sats)), 2) if p3d_sats else None,
                "accurate_edit_seeds": {
                    "n": len(acc_yes),
                    "seed_top1_success_pct": (
                        round(100.0 * float(np.mean([r["seed_3d"]["top1_ok"] for r in acc_yes])), 2) if acc_yes else None
                    ),
                    "seed_any5_success_pct": (
                        round(100.0 * float(np.mean([r["seed_3d"]["any5_ok"] for r in acc_yes])), 2) if acc_yes else None
                    ),
                    "geom_valid_pct": (
                        round(float(np.mean([r["seed_3d"]["geom_valid_pct"] for r in acc_yes])), 2) if acc_yes else None
                    ),
                },
                "inaccurate_edit_seeds": {
                    "n": len(acc_no),
                    "seed_top1_success_pct": (
                        round(100.0 * float(np.mean([r["seed_3d"]["top1_ok"] for r in acc_no])), 2) if acc_no else None
                    ),
                    "seed_any5_success_pct": (
                        round(100.0 * float(np.mean([r["seed_3d"]["any5_ok"] for r in acc_no])), 2) if acc_no else None
                    ),
                    "geom_valid_pct": (
                        round(float(np.mean([r["seed_3d"]["geom_valid_pct"] for r in acc_no])), 2) if acc_no else None
                    ),
                },
            }
        return out

    decomp: dict[str, Any] = {"all": summarize_subset(ws_rows, clause_rows)}
    for fam in sorted({str(r["family"]) for r in ws_rows}):
        decomp[fam] = summarize_subset(
            [r for r in ws_rows if r["family"] == fam],
            [c for c in clause_rows if c["family"] == fam],
        )

    return {
        "model": model_name,
        "edits_dir": str(edits_dir),
        "metrics_dir": str(metrics_dir) if metrics_dir else None,
        "part_a_3d": res_3d["summary"] if res_3d else None,
        "part_b_2axis": decomp,
    }
