"""Exact hypergeometric GPCR benchmark evaluator and paired significance tests."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

OPRK_OVERLAP_NAMES: frozenset[str] = frozenset({"OPRM", "SSR2", "NTR1", "CXCR3", "HRH2"})
NON_CLASS_A_NAMES: frozenset[str] = frozenset({"AGRE5", "CALRL", "FZD7", "GLP1R", "SMO"})


def exact_hypergeom_success_at_k(n: int, m: int, k: int = 5) -> float:
    """Exact probability that at least 1 of ``k`` draws without replacement succeeds."""
    if n <= 0 or m <= 0:
        return 0.0
    if m >= n or (n - m) < k:
        return 1.0
    return 1.0 - (math.comb(n - m, k) / math.comb(n, k))


def load_arm_metrics(
    metrics_root: Path,
    target_ids: list[str],
    *,
    expected_samples: int | None = 25,
) -> dict[str, dict[str, Any]]:
    """Load per-target ``metrics.json`` entries with strict coverage & finite-score checks."""
    if not target_ids:
        raise ValueError("target_ids must be non-empty when loading GPCR arm metrics.")
    out: dict[str, dict[str, Any]] = {}
    root = Path(metrics_root)
    for tid in target_ids:
        candidates = (
            root / tid / "metrics.json",
            root / "llm_steer_perseed" / tid / "metrics.json",
            root / tid / "eval_metrics.json",
        )
        p = next((c for c in candidates if c.is_file()), None)
        if p is None:
            raise FileNotFoundError(f"Missing metrics.json for {tid} under {root}")
        data = json.loads(p.read_text(encoding="utf-8"))
        samples = list(data.get("samples", []))
        n_samp = len(samples)
        if n_samp == 0:
            raise ValueError(f"Empty samples list for {tid} in {p}")
        if expected_samples is not None and n_samp != expected_samples:
            raise ValueError(f"Expected {expected_samples} samples for {tid} in {p}, got {n_samp}")

        # Verify unique (seed_idx, sample_idx) pairs and finite scores/RMSDs when indexed.
        seen_pairs: set[tuple[int, int]] = set()
        seeds_seen: set[int] = set()
        samples_by_seed: dict[int, set[int]] = {}
        for idx_s, s in enumerate(samples):
            if "ranking_score" not in s or not math.isfinite(float(s["ranking_score"])):
                raise ValueError(f"Invalid ranking_score at sample {idx_s} for {tid} in {p}")
            if s.get("rmsd_target_A") is None or not math.isfinite(float(s["rmsd_target_A"])):
                raise ValueError(f"Missing/non-finite rmsd_target_A at sample {idx_s} for {tid} in {p}")
            if "seed_idx" in s and "sample_idx" in s:
                pair = (int(s["seed_idx"]), int(s["sample_idx"]))
                if pair in seen_pairs:
                    raise ValueError(f"Duplicate (seed_idx, sample_idx)={pair} for {tid} in {p}")
                seen_pairs.add(pair)
                seeds_seen.add(pair[0])
                samples_by_seed.setdefault(pair[0], set()).add(pair[1])
        if samples_by_seed:
            counts = {len(v) for v in samples_by_seed.values()}
            if len(counts) > 1:
                raise ValueError(
                    f"Incomplete per-seed sample coverage for {tid} in {p}: "
                    + str({k: len(v) for k, v in sorted(samples_by_seed.items())})
                )
        n_expected_seeds = data.get("num_seeds")
        if n_expected_seeds is not None and len(seeds_seen) != int(n_expected_seeds):
            raise ValueError(
                f"Expected {n_expected_seeds} seeds for {tid} in {p}, got {len(seeds_seen)}"
            )

        n_succ = sum(1 for s in samples if bool(s.get("success_strict", False)))
        n_valid = sum(1 for s in samples if bool(s.get("geom_valid", False)))
        top1 = max(samples, key=lambda s: float(s["ranking_score"]))
        best = min(samples, key=lambda s: float(s["rmsd_target_A"]))
        out[tid] = {
            "target_id": tid,
            "test_case": data.get("test_case", ""),
            "n_samples": n_samp,
            "n_success": n_succ,
            "geom_valid_pct": 100.0 * n_valid / n_samp,
            "top1_success": bool(top1.get("success_strict", False)),
            "top1_rmsd_A": float(top1["rmsd_target_A"]),
            "best_rmsd_A": float(best["rmsd_target_A"]),
            "reachability": n_succ > 0,
            "success_at_5": exact_hypergeom_success_at_k(n_samp, n_succ, k=5),
            "tto_losses": [
                float(x["best_loss"])
                for x in data.get("per_seed_tto", [])
                if not x.get("is_noop") and x.get("best_loss") is not None
            ],
            "n_noop_seeds": sum(1 for x in data.get("per_seed_tto", []) if x.get("is_noop")),
        }
    return out


def summarize_subset(arm_data: dict[str, dict[str, Any]], tids: list[str]) -> dict[str, Any]:
    """Compute exact ConforNets summary statistics over a subset of targets."""
    rows = [arm_data[t] for t in tids]
    n = len(rows)
    if n == 0:
        return {"n": 0}
    t1_rmsds = [r["top1_rmsd_A"] for r in rows]
    best_rmsds = [r["best_rmsd_A"] for r in rows]
    return {
        "n": n,
        "top1_success_count": sum(1 for r in rows if r["top1_success"]),
        "top1_success_pct": round(100.0 * sum(1 for r in rows if r["top1_success"]) / n, 2),
        "success_at_5_pct": round(100.0 * float(np.mean([r["success_at_5"] for r in rows])), 2),
        "reachability_count": sum(1 for r in rows if r["reachability"]),
        "reachability_25_pct": round(100.0 * sum(1 for r in rows if r["reachability"]) / n, 2),
        "top1_median_rmsd_A": round(float(np.median(t1_rmsds)), 3),
        "top1_mean_rmsd_A": round(float(np.mean(t1_rmsds)), 3),
        "best_median_rmsd_A": round(float(np.median(best_rmsds)), 3),
        "best_mean_rmsd_A": round(float(np.mean(best_rmsds)), 3),
        "geom_valid_pct": round(float(np.mean([r["geom_valid_pct"] for r in rows])), 2),
        "mean_sample_success_pct": round(
            100.0 * float(np.mean([r["n_success"] / r["n_samples"] for r in rows])), 2
        ),
    }


def paired_vs_zero(
    arm_data: dict[str, dict[str, Any]],
    zero_data: dict[str, dict[str, Any]],
    tids: list[str],
) -> dict[str, Any]:
    """Paired Wilcoxon signed-rank and exact McNemar binomial tests vs. reference arm."""
    if not tids:
        return {"n": 0}
    d_t1 = np.array([arm_data[t]["top1_rmsd_A"] - zero_data[t]["top1_rmsd_A"] for t in tids], dtype=np.float64)
    d_s5 = np.array([arm_data[t]["success_at_5"] - zero_data[t]["success_at_5"] for t in tids], dtype=np.float64)
    d_best = np.array([arm_data[t]["best_rmsd_A"] - zero_data[t]["best_rmsd_A"] for t in tids], dtype=np.float64)

    t1_w = sum(1 for t in tids if arm_data[t]["top1_success"] and not zero_data[t]["top1_success"])
    t1_l = sum(1 for t in tids if not arm_data[t]["top1_success"] and zero_data[t]["top1_success"])
    s5_w = int(np.sum(d_s5 > 1e-6))
    s5_l = int(np.sum(d_s5 < -1e-6))
    rmsd_w = int(np.sum(d_t1 < -0.05))
    rmsd_l = int(np.sum(d_t1 > 0.05))

    def _wilcoxon_p(arr: np.ndarray) -> float | None:
        nz = arr[np.abs(arr) > 1e-9]
        if len(nz) < 3:
            return None
        return round(float(stats.wilcoxon(nz).pvalue), 6)

    mcnemar_p = (
        round(float(stats.binomtest(t1_w, t1_w + t1_l, 0.5).pvalue), 6)
        if (t1_w + t1_l) > 0
        else 1.0
    )

    return {
        "n": len(tids),
        "top1_flips_win_loss": [t1_w, t1_l],
        "top1_mcnemar_p": mcnemar_p,
        "top1_rmsd_delta_mean_A": round(float(np.mean(d_t1)), 3),
        "top1_rmsd_delta_median_A": round(float(np.median(d_t1)), 3),
        "top1_rmsd_win_loss_0p05A": [rmsd_w, rmsd_l],
        "top1_rmsd_wilcoxon_p": _wilcoxon_p(d_t1),
        "success_at_5_delta_pp": round(100.0 * float(np.mean(d_s5)), 2),
        "success_at_5_win_loss": [s5_w, s5_l],
        "success_at_5_wilcoxon_p": _wilcoxon_p(d_s5),
        "best_rmsd_delta_mean_A": round(float(np.mean(d_best)), 3),
        "best_rmsd_wilcoxon_p": _wilcoxon_p(d_best),
    }


def evaluate_gpcr_arms(
    manifest: dict[str, Any],
    arms: dict[str, dict[str, dict[str, Any]]],
    *,
    target_ids: list[str] | None = None,
    zero_key: str | None = None,
) -> dict[str, Any]:
    """Generate stratified GPCR benchmark report across ``all_50``, ``excl_oprk_overlap_45``,
    ``class_a_45``, and ``non_class_a_5`` (or the matching subsets of ``target_ids``).
    """
    if not arms:
        raise ValueError("arms must be non-empty.")
    centroid_id = manifest["centroid_target_id"]
    gpcrs = [t for t in manifest["targets"] if t["target_id"] != centroid_id]
    if target_ids is not None:
        wanted = set(target_ids)
        gpcrs = [t for t in gpcrs if t["target_id"] in wanted]
    if not gpcrs:
        raise ValueError("No GPCR targets selected for evaluation.")

    all_tids = [t["target_id"] for t in gpcrs]
    for arm_name, ad in arms.items():
        if not ad:
            raise ValueError(f"Arm {arm_name!r} has empty metrics.")
        missing = [tid for tid in all_tids if tid not in ad]
        if missing:
            raise ValueError(f"Arm {arm_name!r} missing metrics for targets: {missing[:5]}")
    name_by_tid = {t["target_id"]: t["test_case"] for t in gpcrs}
    oprk_names = set(manifest.get("oprk_overlap_targets") or OPRK_OVERLAP_NAMES)
    non_ca_names = set(manifest.get("non_class_a_targets") or NON_CLASS_A_NAMES)

    subsets = {
        "all_50": all_tids,
        "excl_oprk_overlap_45": [t["target_id"] for t in gpcrs if t["test_case"] not in oprk_names],
        "class_a_45": [t["target_id"] for t in gpcrs if t["test_case"] not in non_ca_names],
        "non_class_a_5": [t["target_id"] for t in gpcrs if t["test_case"] in non_ca_names],
    }

    arm_order = list(arms.keys())
    ref_key = zero_key or ("0-shot" if "0-shot" in arms else arm_order[0])

    report: dict[str, Any] = {
        "benchmark": manifest.get("benchmark", "confornets_gpcr_v1"),
        "subset_counts": {k: len(v) for k, v in subsets.items()},
        "excluded_oprk_overlap_targets": sorted(oprk_names),
        "non_class_a_targets": sorted(non_ca_names),
        "arms": {},
        "per_target": {},
    }

    for name in arm_order:
        ad = arms[name]
        entry: dict[str, Any] = {"subsets": {}, "paired_vs_zero": {}}
        for sk, stids in subsets.items():
            entry["subsets"][sk] = summarize_subset(ad, stids)
            if name != ref_key and stids:
                entry["paired_vs_zero"][sk] = paired_vs_zero(ad, arms[ref_key], stids)
        report["arms"][name] = entry

    for tid in all_tids:
        report["per_target"][tid] = {
            "test_case": name_by_tid[tid],
            "is_oprk_overlap": name_by_tid[tid] in oprk_names,
            "is_non_class_a": name_by_tid[tid] in non_ca_names,
            "by_arm": {
                name: {
                    "top1_success": arms[name][tid]["top1_success"],
                    "top1_rmsd_A": round(arms[name][tid]["top1_rmsd_A"], 3),
                    "best_rmsd_A": round(arms[name][tid]["best_rmsd_A"], 3),
                    "success_at_5": round(arms[name][tid]["success_at_5"], 4),
                    "n_success": arms[name][tid]["n_success"],
                    "geom_valid_pct": round(arms[name][tid]["geom_valid_pct"], 2),
                }
                for name in arm_order
            },
        }
    return report
