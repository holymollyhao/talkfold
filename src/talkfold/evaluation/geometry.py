"""Pure NumPy/Biotite geometry validity, Kabsch alignment, and ConforNets region RMSD."""

from __future__ import annotations

import difflib
import math
from pathlib import Path
from typing import Any

import biotite.sequence as bseq
import biotite.sequence.align as balign
import biotite.structure as struc
import biotite.structure.io.pdb as pdb_io
import biotite.structure.io.pdbx as pdbx
import numpy as np

AA3_TO_1: dict[str, str] = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M", "SEP": "S", "TPO": "T", "PTR": "Y", "HID": "H",
    "HIE": "H", "HIP": "H",
}
BB_ATOMS = ("N", "CA", "C", "O")


def load_atom_array(path: Path) -> struc.AtomArray:
    """Load amino-acid atoms (model 1) from an mmCIF or PDB file."""
    p = Path(path)
    if p.suffix.lower() in (".cif", ".mmcif"):
        cf = pdbx.CIFFile.read(str(p))
        arr = pdbx.get_structure(cf, model=1)
    else:
        pf = pdb_io.PDBFile.read(str(p))
        arr = pdb_io.get_structure(pf, model=1)
    if isinstance(arr, struc.AtomArrayStack):
        arr = arr[0]
    return arr[struc.filter_amino_acids(arr)]


def extract_backbone_residues(arr: struc.AtomArray) -> tuple[str, np.ndarray]:
    """Return ``(1-letter sequence, coords [L, 4, 3])`` for backbone ``N, CA, C, O``."""
    starts = struc.get_residue_starts(arr, add_exclusive_stop=True)
    seq_chars: list[str] = []
    bb_list: list[np.ndarray] = []
    for s, e in zip(starts[:-1], starts[1:]):
        res = arr[s:e]
        rname = str(res.res_name[0]).upper()
        aa = AA3_TO_1.get(rname, "X")
        atom_map: dict[str, np.ndarray] = {}
        for a_name, coord in zip(res.atom_name, res.coord):
            an = str(a_name).strip()
            if an in BB_ATOMS and an not in atom_map:
                atom_map[an] = coord
        if len(atom_map) == 4:
            seq_chars.append(aa)
            bb_list.append(np.stack([atom_map[k] for k in BB_ATOMS], axis=0))
    if not bb_list:
        return "", np.zeros((0, 4, 3), dtype=np.float64)
    return "".join(seq_chars), np.stack(bb_list, axis=0).astype(np.float64)


def extract_seq_and_cb(path: Path) -> tuple[str, np.ndarray]:
    """Extract 1-letter sequence and representative CB (fallback CA) coordinates ``[L, 3]``."""
    arr = load_atom_array(path)
    starts = struc.get_residue_starts(arr, add_exclusive_stop=True)
    seq_chars: list[str] = []
    cb_list: list[np.ndarray] = []
    for s, e in zip(starts[:-1], starts[1:]):
        res = arr[s:e]
        rname = str(res.res_name[0]).upper()
        aa = AA3_TO_1.get(rname, "X")
        atom_map: dict[str, np.ndarray] = {}
        for a_name, coord in zip(res.atom_name, res.coord):
            an = str(a_name).strip()
            if an in ("CB", "CA") and an not in atom_map:
                atom_map[an] = coord
        pt = atom_map.get("CB")
        if pt is None:
            pt = atom_map.get("CA")
        if pt is not None:
            seq_chars.append(aa)
            cb_list.append(np.asarray(pt, dtype=np.float64))
    if not cb_list:
        return "", np.zeros((0, 3), dtype=np.float64)
    return "".join(seq_chars), np.stack(cb_list, axis=0)


def map_ref_cb_to_target_seq(target_seq: str, ref_seq: str, ref_cb: np.ndarray) -> np.ndarray:
    """Sequence-align ``ref_cb`` onto ``target_seq`` positions (NaN for unaligned slots)."""
    length = len(target_seq)
    out = np.full((length, 3), np.nan, dtype=np.float64)
    if not target_seq or not ref_seq or len(ref_cb) == 0:
        return out
    try:
        s1 = bseq.ProteinSequence(target_seq.replace("X", "A"))
        s2 = bseq.ProteinSequence(ref_seq.replace("X", "A"))
        mat = balign.SubstitutionMatrix.std_protein_matrix()
        aln = balign.align_optimal(s1, s2, mat, gap_penalty=(-10, -1), terminal_penalty=False)[0]
        for i, j in aln.trace:
            if 0 <= i < length and 0 <= j < len(ref_cb):
                out[int(i)] = ref_cb[int(j)]
        return out
    except Exception:
        sm = difflib.SequenceMatcher(None, target_seq, ref_seq, autojunk=False)
        for blk in sm.get_matching_blocks():
            for k in range(blk.size):
                out[blk.a + k] = ref_cb[blk.b + k]
        return out


def bioemu_geom_valid(bb_coords: np.ndarray) -> bool:
    """BioEmu/ConforNets App C.2 validity: CA-CA < 4.5 A, C-N < 2.0 A, non-adj clash > 1.0 A."""
    length = bb_coords.shape[0]
    if length < 2 or not np.all(np.isfinite(bb_coords)):
        return False
    ca = bb_coords[:, 1, :]
    c_prev = bb_coords[:-1, 2, :]
    n_next = bb_coords[1:, 0, :]
    ca_dist = np.linalg.norm(ca[1:] - ca[:-1], axis=-1)
    cn_dist = np.linalg.norm(n_next - c_prev, axis=-1)
    if np.any(ca_dist >= 4.5) or np.any(cn_dist >= 2.0):
        return False
    pts = bb_coords.reshape(-1, 3)
    res_idx = np.repeat(np.arange(length), 4)
    diff = pts[:, None, :] - pts[None, :, :]
    d2 = np.sum(diff * diff, axis=-1)
    non_adj = np.abs(res_idx[:, None] - res_idx[None, :]) > 1
    if np.any(non_adj & (d2 < 1.0)):
        return False
    return True


def kabsch_align(mobile: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute proper rotation ``R`` and translation ``t`` mapping ``mobile`` onto ``target``."""
    cm = mobile.mean(axis=0)
    ct = target.mean(axis=0)
    p = mobile - cm
    q = target - ct
    h = p.T @ q
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    diag = np.diag([1.0, 1.0, d if d != 0.0 else 1.0])
    rot = vt.T @ diag @ u.T
    trans = ct - rot @ cm
    return rot, trans


def _positions_in_ranges(length: int, ranges: list[list[int]] | None) -> set[int]:
    if not ranges:
        return set(range(length))
    out: set[int] = set()
    for start, end in ranges:
        out.update(range(max(0, int(start)), min(length, int(end))))
    return out


def compute_region_bb_rmsd(
    pred_seq: str,
    pred_bb: np.ndarray,
    ref_seq: str,
    ref_bb: np.ndarray,
    align_ranges: list[list[int]] | None,
    metric_ranges: list[list[int]] | None,
) -> float:
    """Align ``pred`` to ``ref`` on ``align_ranges`` and return backbone RMSD on ``metric_ranges``."""
    if not pred_seq or not ref_seq:
        return float("inf")
    s1 = bseq.ProteinSequence(pred_seq.replace("X", "A"))
    s2 = bseq.ProteinSequence(ref_seq.replace("X", "A"))
    mat = balign.SubstitutionMatrix.std_protein_matrix()
    aln = balign.align_optimal(s1, s2, mat, gap_penalty=(-10, -1), terminal_penalty=False)[0]
    matched = [(int(i), int(j)) for i, j in aln.trace if i >= 0 and j >= 0]
    if len(matched) < 3:
        return float("inf")

    align_set = _positions_in_ranges(len(ref_seq), align_ranges)
    metric_set = _positions_in_ranges(len(ref_seq), metric_ranges)
    align_pairs = [(i, j) for i, j in matched if j in align_set]
    metric_pairs = [(i, j) for i, j in matched if j in metric_set]
    if len(align_pairs) < 3 or len(metric_pairs) < 1:
        return float("inf")

    p_align = pred_bb[[i for i, _ in align_pairs]].reshape(-1, 3)
    r_align = ref_bb[[j for _, j in align_pairs]].reshape(-1, 3)
    rot, trans = kabsch_align(p_align, r_align)

    p_met = pred_bb[[i for i, _ in metric_pairs]].reshape(-1, 3)
    r_met = ref_bb[[j for _, j in metric_pairs]].reshape(-1, 3)
    p_met_aligned = p_met @ rot.T + trans
    return float(np.sqrt(np.mean(np.sum((p_met_aligned - r_met) ** 2, axis=-1))))


def bootstrap_success_at_k(
    flags: list[bool], k: int = 5, n_trials: int = 100, seed: int = 42
) -> float:
    """Monte Carlo estimate of ``success@k`` without replacement."""
    if not flags:
        return 0.0
    arr = np.asarray(flags, dtype=bool)
    n = len(arr)
    k_eff = min(k, n)
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n_trials):
        idx = rng.choice(n, size=k_eff, replace=False)
        if np.any(arr[idx]):
            hits += 1
    return float(hits) / float(n_trials)


def score_samples_confornet(
    samples_meta: list[dict[str, Any]],
    ref_tgt_seq: str,
    ref_tgt_bb: np.ndarray,
    ref_alt_seq: str,
    ref_alt_bb: np.ndarray,
    target_rec: dict[str, Any],
    base_seq: str | None = None,
    base_bb: np.ndarray | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Score predicted CIFs under the exact ConforNets Sec 5.2 protocol."""
    cutoff = float(target_rec.get("rmsd_cutoff_A", 2.0))
    family = str(target_rec.get("family", "gpcr"))
    tgt_align = target_rec.get("tgt_align_ranges")
    tgt_metric = target_rec.get("tgt_metric_ranges")
    alt_align = target_rec.get("alt_align_ranges")
    alt_metric = target_rec.get("alt_metric_ranges")

    pair_region_rmsd = compute_region_bb_rmsd(
        ref_alt_seq, ref_alt_bb, ref_tgt_seq, ref_tgt_bb, tgt_align, tgt_metric
    )

    scored: list[dict[str, Any]] = []
    for sm in samples_meta:
        cif_path = Path(sm["cif_path"])
        p_seq, p_bb = extract_backbone_residues(load_atom_array(cif_path))
        has_nan = bool(not np.all(np.isfinite(p_bb))) or (p_bb.shape[0] == 0)
        geom_valid = (not has_nan) and bioemu_geom_valid(p_bb)
        r_tgt = (
            compute_region_bb_rmsd(p_seq, p_bb, ref_tgt_seq, ref_tgt_bb, tgt_align, tgt_metric)
            if not has_nan
            else float("inf")
        )
        r_alt = (
            compute_region_bb_rmsd(p_seq, p_bb, ref_alt_seq, ref_alt_bb, alt_align, alt_metric)
            if not has_nan
            else float("inf")
        )
        r_base = None
        if base_seq is not None and base_bb is not None and not has_nan:
            r_base = compute_region_bb_rmsd(p_seq, p_bb, base_seq, base_bb, None, None)

        strict_ok = bool(geom_valid and (r_tgt <= cutoff))
        relaxed_thr = max(cutoff, 0.5 * pair_region_rmsd)
        relaxed_ok = bool(geom_valid and (r_tgt <= relaxed_thr) and (r_tgt < r_alt))

        rec = dict(sm)
        rec.update(
            {
                "has_nan": has_nan,
                "geom_valid": geom_valid,
                "rmsd_target_A": round(r_tgt, 4) if math.isfinite(r_tgt) else None,
                "rmsd_alt_A": round(r_alt, 4) if math.isfinite(r_alt) else None,
                "rmsd_to_base_A": (
                    round(r_base, 4) if (r_base is not None and math.isfinite(r_base)) else None
                ),
                "success_strict": strict_ok,
                "success_relaxed": relaxed_ok,
            }
        )
        scored.append(rec)

    top1 = max(scored, key=lambda r: float(r.get("ranking_score", -1.0)))
    valid_scored = [r for r in scored if r["geom_valid"] and r["rmsd_target_A"] is not None]
    best = (
        min(valid_scored, key=lambda r: float(r["rmsd_target_A"]))
        if valid_scored
        else min(
            scored,
            key=lambda r: float(r["rmsd_target_A"] if r["rmsd_target_A"] is not None else 999.0),
        )
    )

    strict_flags = [bool(r["success_strict"]) for r in scored]
    relaxed_flags = [bool(r["success_relaxed"]) for r in scored]
    rmsd_to_base_vals = [float(r["rmsd_to_base_A"]) for r in scored if r["rmsd_to_base_A"] is not None]

    agg = {
        "target_id": target_rec["target_id"],
        "family": family,
        "test_case": target_rec.get("test_case", ""),
        "target_state": target_rec.get("target_state", "active"),
        "metric_region": target_rec.get("metric_region", ""),
        "rmsd_cutoff_A": cutoff,
        "pair_region_rmsd_A": round(pair_region_rmsd, 4) if math.isfinite(pair_region_rmsd) else None,
        "n_samples": len(scored),
        "n_geom_valid": sum(1 for r in scored if r["geom_valid"]),
        "geom_valid_pct": round(100.0 * sum(1 for r in scored if r["geom_valid"]) / max(1, len(scored)), 2),
        "n_nan": sum(1 for r in scored if r["has_nan"]),
        "top1_success": bool(top1["success_strict"]),
        "top1_rmsd_target_A": top1["rmsd_target_A"],
        "top1_file": top1["cif_path"],
        "best_rmsd_target_A": best["rmsd_target_A"],
        "best_file": best["cif_path"],
        "success_at_5_bootstrap": round(bootstrap_success_at_k(strict_flags, k=5, n_trials=100, seed=42), 4),
        "success_at_100": bool(any(strict_flags)),
        "success_at_5_relaxed_bootstrap": (
            round(bootstrap_success_at_k(relaxed_flags, k=5, n_trials=100, seed=42), 4)
            if family == "kinase"
            else None
        ),
        "success_at_100_relaxed": bool(any(relaxed_flags)) if family == "kinase" else None,
        "mean_rmsd_to_base_A": round(float(np.mean(rmsd_to_base_vals)), 4) if rmsd_to_base_vals else None,
        "max_rmsd_to_base_A": round(float(np.max(rmsd_to_base_vals)), 4) if rmsd_to_base_vals else None,
        "samples": scored,
    }
    return scored, agg
