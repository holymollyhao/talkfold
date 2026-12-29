"""Single mandatory workspace sanitizer, mmCIF allowlist rebuilder, SE(3), and cache digest."""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from talkfold.isolation import read_regular_file_nofollow
from talkfold.types import SANITIZER_VERSION, TargetSpec, TokenInfo

ATOM_SITE_ALLOWLIST: tuple[str, ...] = (
    "group_PDB",
    "id",
    "type_symbol",
    "label_atom_id",
    "label_alt_id",
    "label_comp_id",
    "label_asym_id",
    "label_entity_id",
    "label_seq_id",
    "pdbx_PDB_ins_code",
    "Cartn_x",
    "Cartn_y",
    "Cartn_z",
    "occupancy",
    "B_iso_or_equiv",
    "auth_seq_id",
    "auth_comp_id",
    "auth_asym_id",
    "auth_atom_id",
    "pdbx_PDB_model_num",
)

X0_ALLOWLIST: tuple[str, ...] = ("coords_ca", "coords_cb", "plddt", "valid_mask")
DI0_ALLOWLIST: tuple[str, ...] = (
    "expected_dist",
    "entropy_norm",
    "p_contact_8a",
    "bin_edges",
    "bin_centers",
)

_SOLVENT_NAMES: frozenset[str] = frozenset({"HOH", "DOD", "WAT", "SOL", "H2O"})
_HYDROGEN_ELEMENTS: frozenset[str] = frozenset({"H", "D", "T"})
_MISSING_CIF_TOKENS: frozenset[str] = frozenset({"", ".", "?"})
_PDB_CODE_RE = re.compile(r"\b[0-9][A-Za-z0-9]{3}\b")
_FILE_REF_RE = re.compile(r"(?:/[^\s'\"`]+|\b[^\s'\"`]+\.(?:cif|pdb|npz|a3m|gz|fasta|fa)\b)", re.IGNORECASE)


def generate_case_id() -> str:
    """Return a fresh random opaque case identifier (never derived from target_id or seed)."""
    return f"case_{secrets.token_hex(6)}"


def _canonical_chain_label(idx: int) -> str:
    """Map 0-based chain index to canonical mmCIF chain IDs (A..Z, AA..AZ, ...)."""
    if idx < 0:
        raise ValueError(f"Chain index must be >= 0, got {idx}")
    letters: list[str] = []
    n = idx
    while True:
        letters.append(chr(ord("A") + (n % 26)))
        n = n // 26 - 1
        if n < 0:
            break
    return "".join(reversed(letters))


def sample_se3(rng_seed: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Sample a random proper rigid transformation ``(R, t)`` with ``det(R) == +1``."""
    rng = np.random.default_rng(rng_seed)
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    d = np.sign(np.diag(r))
    d[d == 0.0] = 1.0
    rot = q * d[None, :]
    if np.linalg.det(rot) < 0.0:
        rot[:, 0] *= -1.0
    trans = rng.uniform(-50.0, 50.0, size=(3,))
    return rot.astype(np.float64), trans.astype(np.float64)


def apply_se3(coords: np.ndarray, rot: np.ndarray, trans: np.ndarray) -> np.ndarray:
    """Apply proper rotation ``rot`` and translation ``trans`` to ``(..., 3)`` coordinates."""
    arr = np.asarray(coords, dtype=np.float64)
    if arr.ndim < 1 or arr.shape[-1] != 3:
        raise ValueError(f"Expected coords ending in dimension 3, got {arr.shape}")
    out = arr @ np.asarray(rot, dtype=np.float64).T + np.asarray(trans, dtype=np.float64)
    return out.astype(np.float32)


def assert_no_symlinks(ws_dir: Path) -> None:
    """Fail if any symlink exists anywhere inside ``ws_dir``."""
    ws_path = Path(ws_dir)
    if ws_path.is_symlink():
        raise ValueError(f"Workspace root must not be a symlink: {ws_path}")
    for root, dirnames, filenames in os.walk(ws_path, followlinks=False):
        root_p = Path(root)
        for name in (*dirnames, *filenames):
            p = root_p / name
            if p.is_symlink():
                raise ValueError(f"Symlink forbidden inside workspace: {p}")


def _col_as_list(cat: Any, key: str, n: int, default: str = ".") -> list[str]:
    if key in cat:
        return [str(x) for x in cat[key].as_array().tolist()]
    return [default] * n


def _is_int_token(val: str) -> bool:
    if val in _MISSING_CIF_TOKENS:
        return False
    try:
        int(val)
        return True
    except ValueError:
        return False


def _canonical_token_chain_order(token_map: Sequence[TokenInfo]) -> tuple[list[str], dict[str, list[TokenInfo]]]:
    groups: dict[str, list[TokenInfo]] = {}
    order: list[str] = []
    # Respect asym_id ordering first, then first appearance
    sorted_tokens = sorted(token_map, key=lambda t: (t.asym_id, t.global_index))
    for tok in sorted_tokens:
        if tok.chain_id not in groups:
            groups[tok.chain_id] = []
            order.append(tok.chain_id)
        groups[tok.chain_id].append(tok)
    for cid in order:
        groups[cid].sort(key=lambda t: t.global_index)
    return order, groups


def _is_polymer_row(group_pdb: str, label_seq_id: str, comp_id: str, has_polymer_tokens: bool | None) -> bool:
    comp_u = comp_id.upper()
    if comp_u in _SOLVENT_NAMES:
        return False
    if has_polymer_tokens is not None:
        return has_polymer_tokens
    if group_pdb.upper() == "ATOM":
        return True
    return _is_int_token(label_seq_id)


def sanitize_cif(
    src_cif: Path,
    dst_cif: Path,
    block_id: str,
    token_map: Sequence[TokenInfo] | None = None,
    rot: np.ndarray | None = None,
    trans: np.ndarray | None = None,
    *,
    strip_hydrogens: bool = False,
) -> dict[str, Any]:
    """Rebuild an mmCIF strictly from an allowlisted ``_atom_site`` table.

    Clears all non-``_atom_site`` metadata categories (titles, citations, DB refs,
    entity names, audits), canonicalizes chain labels to ``A, B, ...``, clears
    insertion codes, deduplicates alternate conformations (keeping ``first``),
    preserves missing-loop residue numbering jumps, and optionally applies SE(3).
    """
    import biotite.structure.io.pdbx as pdbx

    src_path = Path(src_cif)
    dst_path = Path(dst_cif)
    if dst_path.is_symlink():
        raise ValueError(f"Refusing to write sanitized CIF through symlink: {dst_path}")
    if (rot is None) != (trans is None):
        raise ValueError("rot and trans must be provided together or both omitted.")

    cf = pdbx.CIFFile.read(str(src_path))
    if len(cf) == 0:
        raise ValueError(f"Empty CIF file: {src_path}")
    block = cf.block
    if "atom_site" not in block:
        raise ValueError(f"CIF file missing _atom_site category: {src_path}")
    cat = block["atom_site"]
    n_rows = int(len(cat["Cartn_x"].as_array()))
    if n_rows == 0:
        raise ValueError(f"CIF _atom_site has zero atoms: {src_path}")

    group_pdb_col = _col_as_list(cat, "group_PDB", n_rows, "ATOM")
    type_sym_col = _col_as_list(cat, "type_symbol", n_rows, "C")
    label_atom_col = _col_as_list(cat, "label_atom_id", n_rows, "?")
    auth_atom_col = _col_as_list(cat, "auth_atom_id", n_rows, "?")
    label_alt_col = _col_as_list(cat, "label_alt_id", n_rows, ".")
    label_comp_col = _col_as_list(cat, "label_comp_id", n_rows, "UNK")
    auth_comp_col = _col_as_list(cat, "auth_comp_id", n_rows, "UNK")
    label_asym_col = _col_as_list(cat, "label_asym_id", n_rows, "")
    auth_asym_col = _col_as_list(cat, "auth_asym_id", n_rows, "A")
    label_seq_col = _col_as_list(cat, "label_seq_id", n_rows, ".")
    auth_seq_col = _col_as_list(cat, "auth_seq_id", n_rows, ".")
    ins_code_col = _col_as_list(cat, "pdbx_PDB_ins_code", n_rows, "?")
    occ_col = _col_as_list(cat, "occupancy", n_rows, "1.00")
    bfac_col = _col_as_list(cat, "B_iso_or_equiv", n_rows, "0.00")
    model_col = _col_as_list(cat, "pdbx_PDB_model_num", n_rows, "1")
    coords = np.column_stack([
        cat["Cartn_x"].as_array(np.float64),
        cat["Cartn_y"].as_array(np.float64),
        cat["Cartn_z"].as_array(np.float64),
    ])
    if not np.all(np.isfinite(coords)):
        raise ValueError(f"Non-finite coordinates in CIF: {src_path}")
    if rot is not None and trans is not None:
        coords = apply_se3(coords, rot, trans).astype(np.float64)

    # First model only (ignore missing model tokens or model == "1")
    first_model = next((m for m in model_col if m not in _MISSING_CIF_TOKENS), "1")

    # Determine source chain ordering and optional authoritative token_map mapping
    row_src_chains: list[str] = []
    for i in range(n_rows):
        la = label_asym_col[i]
        aa = auth_asym_col[i]
        row_src_chains.append(la if la not in _MISSING_CIF_TOKENS else aa)

    src_chain_order: list[str] = []
    for i in range(n_rows):
        if model_col[i] not in _MISSING_CIF_TOKENS and model_col[i] != first_model:
            continue
        ch = row_src_chains[i]
        if ch not in src_chain_order:
            src_chain_order.append(ch)

    tm_groups: dict[str, list[TokenInfo]] = {}
    tm_by_src_chain: dict[str, list[TokenInfo]] = {}
    chain_map: dict[str, str] = {}
    if token_map is not None:
        tm_order, tm_groups = _canonical_token_chain_order(token_map)
        if all(ch in tm_groups for ch in src_chain_order):
            for idx_c, ch in enumerate(src_chain_order):
                chain_map[ch] = _canonical_chain_label(idx_c)
                tm_by_src_chain[ch] = tm_groups[ch]
        elif len(src_chain_order) == len(tm_order):
            for idx_c, (src_ch, tm_ch) in enumerate(zip(src_chain_order, tm_order)):
                chain_map[src_ch] = _canonical_chain_label(idx_c)
                tm_by_src_chain[src_ch] = tm_groups[tm_ch]
        else:
            for idx_c, ch in enumerate(src_chain_order):
                chain_map[ch] = _canonical_chain_label(idx_c)
                if ch in tm_groups:
                    tm_by_src_chain[ch] = tm_groups[ch]
    else:
        for idx_c, ch in enumerate(src_chain_order):
            chain_map[ch] = _canonical_chain_label(idx_c)

    entity_id_by_canon: dict[str, str] = {
        canon: str(i + 1) for i, canon in enumerate(dict.fromkeys(chain_map.values()))
    }
    inverse_chain_map: dict[str, str] = {v: k for k, v in chain_map.items()}

    # First pass: filter model/hydrogens, select coherent altloc per residue (first non-blank alt_id
    # observed in each residue), and deduplicate exact atom records within a residue.
    filtered_rows: list[int] = []
    chosen_res_alt: dict[tuple[str, str, str, str], str] = {}
    for i in range(n_rows):
        if model_col[i] not in _MISSING_CIF_TOKENS and model_col[i] != first_model:
            continue
        elem = type_sym_col[i].strip().upper()
        if strip_hydrogens and elem in _HYDROGEN_ELEMENTS:
            continue
        src_ch = row_src_chains[i]
        raw_seq = label_seq_col[i] if label_seq_col[i] not in _MISSING_CIF_TOKENS else auth_seq_col[i]
        raw_ins = ins_code_col[i] if ins_code_col[i] not in _MISSING_CIF_TOKENS else ""
        comp = label_comp_col[i] if label_comp_col[i] not in _MISSING_CIF_TOKENS else auth_comp_col[i]
        res_key = (src_ch, raw_seq, raw_ins, comp)
        alt = label_alt_col[i].strip()
        if alt not in _MISSING_CIF_TOKENS and res_key not in chosen_res_alt:
            chosen_res_alt[res_key] = alt
        filtered_rows.append(i)

    kept_indices: list[int] = []
    emitted_atoms: set[tuple[str, str, str, str, str]] = set()
    for i in filtered_rows:
        src_ch = row_src_chains[i]
        raw_seq = label_seq_col[i] if label_seq_col[i] not in _MISSING_CIF_TOKENS else auth_seq_col[i]
        raw_ins = ins_code_col[i] if ins_code_col[i] not in _MISSING_CIF_TOKENS else ""
        comp = label_comp_col[i] if label_comp_col[i] not in _MISSING_CIF_TOKENS else auth_comp_col[i]
        aname = label_atom_col[i] if label_atom_col[i] not in _MISSING_CIF_TOKENS else auth_atom_col[i]
        res_key = (src_ch, raw_seq, raw_ins, comp)
        alt = label_alt_col[i].strip()
        chosen = chosen_res_alt.get(res_key)
        if alt not in _MISSING_CIF_TOKENS and chosen is not None and alt != chosen:
            continue
        atom_key = (src_ch, raw_seq, raw_ins, comp, aname)
        if atom_key in emitted_atoms:
            continue
        emitted_atoms.add(atom_key)
        kept_indices.append(i)

    if not kept_indices:
        raise ValueError(f"Zero atoms remain after sanitization of {src_path}")

    # Group unique residue keys per source chain in original order
    chain_poly_res_keys: dict[str, list[tuple[str, str, str, str]]] = {ch: [] for ch in src_chain_order}
    chain_nonpoly_res_keys: dict[str, list[tuple[str, str, str, str]]] = {ch: [] for ch in src_chain_order}
    seen_res_keys: set[tuple[str, str, str, str, str]] = set()
    chain_has_poly_tm: dict[str, bool | None] = {}
    for ch in src_chain_order:
        if ch in tm_by_src_chain:
            chain_has_poly_tm[ch] = any(t.seq_index is not None for t in tm_by_src_chain[ch])
        else:
            chain_has_poly_tm[ch] = None

    for i in kept_indices:
        src_ch = row_src_chains[i]
        raw_lseq = label_seq_col[i]
        raw_aseq = auth_seq_col[i]
        raw_seq = raw_lseq if raw_lseq not in _MISSING_CIF_TOKENS else raw_aseq
        raw_ins = ins_code_col[i] if ins_code_col[i] not in _MISSING_CIF_TOKENS else ""
        comp = label_comp_col[i] if label_comp_col[i] not in _MISSING_CIF_TOKENS else auth_comp_col[i]
        rkey = (src_ch, raw_seq, raw_aseq, raw_ins, comp)
        if rkey in seen_res_keys:
            continue
        seen_res_keys.add(rkey)
        is_poly = _is_polymer_row(group_pdb_col[i], raw_lseq, comp, chain_has_poly_tm[src_ch])
        if is_poly:
            chain_poly_res_keys[src_ch].append((raw_seq, raw_aseq, raw_ins, comp))
        else:
            chain_nonpoly_res_keys[src_ch].append((raw_seq, raw_aseq, raw_ins, comp))

    # Build residue numbering and modified-polymer lookup per chain
    res_map: dict[tuple[str, str, str, str, str], tuple[str, str, bool, bool]] = {}
    # value: (new_label_seq_id, new_auth_seq_id, is_polymer, is_modified)
    for src_ch in src_chain_order:
        poly_keys = chain_poly_res_keys[src_ch]
        nonpoly_keys = chain_nonpoly_res_keys[src_ch]
        toks = tm_by_src_chain.get(src_ch)

        if toks is not None and poly_keys:
            poly_toks = [t for t in toks if t.seq_index is not None]
            tok_by_seq: dict[int, TokenInfo] = {int(t.seq_index): t for t in poly_toks if t.seq_index is not None}
            raw_ints = [int(k[0]) if _is_int_token(k[0]) else (int(k[1]) if _is_int_token(k[1]) else None) for k in poly_keys]
            all_match_direct = all((rv is not None and rv in tok_by_seq) for rv in raw_ints)
            if all_match_direct:
                for k, rv in zip(poly_keys, raw_ints):
                    assert rv is not None
                    t = tok_by_seq[rv]
                    is_mod = bool(t.is_modified or t.entity_type == "modified_protein")
                    res_map[(src_ch, *k)] = (str(rv), str(rv), True, is_mod)
            elif len(poly_keys) == len(poly_toks):
                for k, t in zip(poly_keys, poly_toks):
                    assert t.seq_index is not None
                    sq = int(t.seq_index)
                    is_mod = bool(t.is_modified or t.entity_type == "modified_protein")
                    res_map[(src_ch, *k)] = (str(sq), str(sq), True, is_mod)
            else:
                # Preserve original monotonic polymer IDs shifted to 1 with gap preservation
                offset: int | None = None
                prev_rel: int | None = None
                for idx_r, k in enumerate(poly_keys):
                    rv = raw_ints[idx_r]
                    if rv is not None:
                        if offset is None:
                            offset = rv - 1
                        rel = rv - offset
                        if prev_rel is not None and rel <= prev_rel:
                            new_rel = prev_rel + 1
                            offset -= (new_rel - rel)
                            rel = new_rel
                    else:
                        rel = 1 if prev_rel is None else prev_rel + 1
                    prev_rel = rel
                    t_opt = tok_by_seq.get(rel)
                    is_mod = bool(t_opt is not None and (t_opt.is_modified or t_opt.entity_type == "modified_protein"))
                    res_map[(src_ch, *k)] = (str(rel), str(rel), True, is_mod)
        elif poly_keys:
            # Reference CIF / no token_map: preserve monotonic residue-index gaps shifted so first residue is 1.
            offset = None
            prev_rel = None
            for k in poly_keys:
                raw_seq, raw_aseq, _raw_ins, _comp = k
                orig_int: int | None = None
                if _is_int_token(raw_seq):
                    orig_int = int(raw_seq)
                elif _is_int_token(raw_aseq):
                    orig_int = int(raw_aseq)
                if orig_int is not None:
                    if offset is None:
                        offset = orig_int - 1
                    rel = orig_int - offset
                    if prev_rel is not None and rel <= prev_rel:
                        new_rel = prev_rel + 1
                        # Adjust offset so insertion codes stay strictly increasing without shrinking later gaps.
                        offset -= (new_rel - rel)
                        rel = new_rel
                else:
                    rel = 1 if prev_rel is None else prev_rel + 1
                prev_rel = rel
                res_map[(src_ch, *k)] = (str(rel), str(rel), True, False)

        for idx_np, k in enumerate(nonpoly_keys, start=1):
            res_map[(src_ch, *k)] = (".", str(idx_np), False, False)

    out_cols: dict[str, list[str]] = {col: [] for col in ATOM_SITE_ALLOWLIST}
    heavy_counts: dict[str, int] = {}
    chain_atom_counts: dict[str, int] = {}
    chain_res_sets: dict[str, set[tuple[str, str, str]]] = {}
    chain_has_hetatm: dict[str, bool] = {}
    chain_poly_seq_ids: dict[str, list[int]] = {}
    seen_poly_seq: dict[str, set[int]] = {}

    for out_id, i in enumerate(kept_indices, start=1):
        src_ch = row_src_chains[i]
        canon_ch = chain_map[src_ch]
        raw_lseq = label_seq_col[i]
        raw_aseq = auth_seq_col[i]
        raw_seq = raw_lseq if raw_lseq not in _MISSING_CIF_TOKENS else raw_aseq
        raw_ins = ins_code_col[i] if ins_code_col[i] not in _MISSING_CIF_TOKENS else ""
        comp = label_comp_col[i] if label_comp_col[i] not in _MISSING_CIF_TOKENS else auth_comp_col[i]
        aname = label_atom_col[i] if label_atom_col[i] not in _MISSING_CIF_TOKENS else auth_atom_col[i]
        elem = type_sym_col[i].strip() or "C"
        new_lseq, new_aseq, is_poly, is_mod = res_map[(src_ch, raw_seq, raw_aseq, raw_ins, comp)]
        orig_group = group_pdb_col[i].upper()
        if not is_poly or is_mod or orig_group == "HETATM":
            new_group = "HETATM"
        else:
            new_group = "ATOM"

        occ_val = occ_col[i] if occ_col[i] not in _MISSING_CIF_TOKENS else "1.00"
        bfac_val = bfac_col[i] if bfac_col[i] not in _MISSING_CIF_TOKENS else "0.00"

        out_cols["group_PDB"].append(new_group)
        out_cols["id"].append(str(out_id))
        out_cols["type_symbol"].append(elem)
        out_cols["label_atom_id"].append(aname)
        out_cols["label_alt_id"].append(".")
        out_cols["label_comp_id"].append(comp)
        out_cols["label_asym_id"].append(canon_ch)
        out_cols["label_entity_id"].append(entity_id_by_canon[canon_ch])
        out_cols["label_seq_id"].append(new_lseq)
        out_cols["pdbx_PDB_ins_code"].append("?")
        out_cols["Cartn_x"].append(f"{coords[i, 0]:.3f}")
        out_cols["Cartn_y"].append(f"{coords[i, 1]:.3f}")
        out_cols["Cartn_z"].append(f"{coords[i, 2]:.3f}")
        out_cols["occupancy"].append(occ_val)
        out_cols["B_iso_or_equiv"].append(bfac_val)
        out_cols["auth_seq_id"].append(new_aseq)
        out_cols["auth_comp_id"].append(comp)
        out_cols["auth_asym_id"].append(canon_ch)
        out_cols["auth_atom_id"].append(aname)
        out_cols["pdbx_PDB_model_num"].append("1")

        chain_atom_counts[canon_ch] = chain_atom_counts.get(canon_ch, 0) + 1
        if elem.upper() not in _HYDROGEN_ELEMENTS:
            heavy_counts[canon_ch] = heavy_counts.get(canon_ch, 0) + 1
        else:
            heavy_counts.setdefault(canon_ch, 0)
        chain_res_sets.setdefault(canon_ch, set()).add((new_lseq, new_aseq, comp))
        chain_has_hetatm[canon_ch] = chain_has_hetatm.get(canon_ch, False) or (new_group == "HETATM")
        if is_poly and _is_int_token(new_lseq):
            sq = int(new_lseq)
            sp = seen_poly_seq.setdefault(canon_ch, set())
            if sq not in sp:
                sp.add(sq)
                chain_poly_seq_ids.setdefault(canon_ch, []).append(sq)

    out_cf = pdbx.CIFFile()
    out_cf[block_id] = pdbx.CIFBlock()
    out_cf[block_id]["entry"] = pdbx.CIFCategory({"id": block_id})
    out_cf[block_id]["atom_site"] = pdbx.CIFCategory(
        {col: np.asarray(vals, dtype=str) for col, vals in out_cols.items()}
    )
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    out_cf.write(str(dst_path))

    chains_summary = [
        {
            "chain_label": canon_ch,
            "n_atoms": chain_atom_counts[canon_ch],
            "n_heavy": heavy_counts[canon_ch],
            "n_residues": len(chain_res_sets[canon_ch]),
            "has_hetatm": chain_has_hetatm[canon_ch],
            "polymer_seq_ids": chain_poly_seq_ids.get(canon_ch, []),
        }
        for canon_ch in dict.fromkeys(chain_map.values())
    ]
    return {
        "chain_map": chain_map,
        "inverse_chain_map": inverse_chain_map,
        "heavy_counts": heavy_counts,
        "n_atoms": len(kept_indices),
        "chains_summary": chains_summary,
    }


def _validate_x0_arrays(x0_arrays: Mapping[str, Any], L: int) -> dict[str, np.ndarray]:
    keys = set(x0_arrays.keys())
    allowed = set(X0_ALLOWLIST)
    extra = sorted(keys - allowed)
    if extra:
        raise ValueError(f"Unexpected keys in x0_arrays (allowlist={X0_ALLOWLIST}): {extra}")
    missing = sorted(allowed - keys)
    if missing:
        raise ValueError(f"Missing required keys in x0_arrays: {missing}")

    coords_ca = np.array(x0_arrays["coords_ca"], dtype=np.float32, copy=True)
    coords_cb = np.array(x0_arrays["coords_cb"], dtype=np.float32, copy=True)
    plddt = np.array(x0_arrays["plddt"], dtype=np.float32, copy=True)
    valid_mask = np.array(x0_arrays["valid_mask"], dtype=bool, copy=True)

    if coords_ca.shape != (L, 3):
        raise ValueError(f"x0 coords_ca shape {coords_ca.shape} != ({L}, 3)")
    if coords_cb.shape != (L, 3):
        raise ValueError(f"x0 coords_cb shape {coords_cb.shape} != ({L}, 3)")
    if plddt.shape != (L,):
        raise ValueError(f"x0 plddt shape {plddt.shape} != ({L},)")
    if valid_mask.shape != (L,):
        raise ValueError(f"x0 valid_mask shape {valid_mask.shape} != ({L},)")
    if np.any(valid_mask) and not np.all(np.isfinite(coords_ca[valid_mask])):
        raise ValueError("x0 coords_ca contains non-finite values on valid tokens.")
    if np.any(valid_mask) and not np.all(np.isfinite(coords_cb[valid_mask])):
        raise ValueError("x0 coords_cb contains non-finite values on valid tokens.")
    # Force invalid rows to NaN before (and after) SE(3) so raw unrotated coords never persist.
    if np.any(~valid_mask):
        coords_ca[~valid_mask] = np.nan
        coords_cb[~valid_mask] = np.nan
    if not np.all(np.isfinite(plddt)):
        raise ValueError("x0 plddt contains non-finite values.")
    pmin = float(np.min(plddt))
    pmax = float(np.max(plddt))
    if pmin < 0.0:
        raise ValueError(f"x0 plddt must be non-negative on 0-100 scale, got min={pmin}")
    if pmax <= 1.5:
        plddt = (plddt * 100.0).astype(np.float32)
    elif pmax > 100.5:
        raise ValueError(f"x0 plddt exceeds 0-100 scale, got max={pmax}")

    return {
        "coords_ca": coords_ca.astype(np.float32),
        "coords_cb": coords_cb.astype(np.float32),
        "plddt": plddt.astype(np.float32),
        "valid_mask": valid_mask.astype(bool),
    }


def _validate_di0_arrays(di0_arrays: Mapping[str, Any]) -> tuple[dict[str, np.ndarray], int]:
    keys = set(di0_arrays.keys())
    allowed = set(DI0_ALLOWLIST)
    extra = sorted(keys - allowed)
    if extra:
        raise ValueError(f"Unexpected keys in di0_arrays (allowlist={DI0_ALLOWLIST}): {extra}")
    missing = sorted(allowed - keys)
    if missing:
        raise ValueError(f"Missing required keys in di0_arrays (no default bins invented): {missing}")

    ed = np.asarray(di0_arrays["expected_dist"], dtype=np.float32)
    en = np.asarray(di0_arrays["entropy_norm"], dtype=np.float32)
    pc = np.asarray(di0_arrays["p_contact_8a"], dtype=np.float32)
    edges = np.asarray(di0_arrays["bin_edges"], dtype=np.float32)
    centers = np.asarray(di0_arrays["bin_centers"], dtype=np.float32)

    if ed.ndim != 2 or ed.shape[0] != ed.shape[1] or ed.shape[0] == 0:
        raise ValueError(f"di0 expected_dist must be non-empty square (L, L), got {ed.shape}")
    L = int(ed.shape[0])
    if en.shape != (L, L):
        raise ValueError(f"di0 entropy_norm shape {en.shape} != ({L}, {L})")
    if pc.shape != (L, L):
        raise ValueError(f"di0 p_contact_8a shape {pc.shape} != ({L}, {L})")
    if edges.shape != (65,):
        raise ValueError(f"di0 bin_edges shape {edges.shape} != (65,)")
    if centers.shape != (64,):
        raise ValueError(f"di0 bin_centers shape {centers.shape} != (64,)")
    for name, arr in (
        ("expected_dist", ed),
        ("entropy_norm", en),
        ("p_contact_8a", pc),
        ("bin_edges", edges),
        ("bin_centers", centers),
    ):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"di0 {name} contains non-finite values.")
    if not np.all(np.diff(edges) > 0.0):
        raise ValueError("di0 bin_edges must be strictly increasing.")
    if not np.all(np.diff(centers) > 0.0):
        raise ValueError("di0 bin_centers must be strictly increasing.")

    return {
        "expected_dist": ed,
        "entropy_norm": en,
        "p_contact_8a": pc,
        "bin_edges": edges,
        "bin_centers": centers,
    }, L


def _expand_chain_specs(target_spec: TargetSpec) -> list[Any]:
    expanded: list[Any] = []
    for ch in target_spec.chains:
        for _ in range(max(1, int(ch.count))):
            expanded.append(ch)
    return expanded


def _build_anon_chains_and_summary(
    token_map: Sequence[TokenInfo],
    chain_map: Mapping[str, str],
    target_spec: TargetSpec,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], np.ndarray, np.ndarray]:
    L = len(token_map)
    tm_order, tm_groups = _canonical_token_chain_order(token_map)
    expanded_specs = _expand_chain_specs(target_spec)
    spec_by_orig_id = {ch.chain_id: ch for ch in target_spec.chains}

    chain_ids = np.zeros((L,), dtype=np.int32)
    is_protein_token = np.zeros((L,), dtype=bool)
    anon_chains: list[dict[str, Any]] = []
    summary: list[dict[str, Any]] = []

    for ci, orig_ch in enumerate(tm_order):
        toks = tm_groups[orig_ch]
        canon_ch = chain_map.get(orig_ch, _canonical_chain_label(ci))
        g_indices = [int(t.global_index) for t in toks]
        s0, s1 = min(g_indices), max(g_indices) + 1
        if s1 - s0 != len(toks):
            raise ValueError(f"Non-contiguous global token indices in chain {orig_ch!r}")
        for t in toks:
            chain_ids[t.global_index] = ci
            is_protein_token[t.global_index] = bool(t.is_protein)

        spec = spec_by_orig_id.get(orig_ch)
        if spec is None and ci < len(expanded_specs):
            spec = expanded_specs[ci]
        entity_type = str(toks[0].entity_type)
        entry: dict[str, Any] = {
            "chain_label": canon_ch,
            "entity_type": entity_type,
            "n_tokens": len(toks),
            "slice": [s0, s1],
        }
        if entity_type in ("protein", "modified_protein") and spec is not None and spec.sequence:
            entry["sequence"] = str(spec.sequence)
        elif spec is not None:
            if spec.ccd:
                entry["ccd"] = str(spec.ccd)
            if spec.smiles:
                entry["smiles"] = str(spec.smiles)
        anon_chains.append(entry)

        seq_ids = [int(t.seq_index) for t in toks if t.seq_index is not None]
        uniq_seq_ids = list(dict.fromkeys(seq_ids))
        has_gaps = bool(
            len(uniq_seq_ids) > 1
            and any((b - a) != 1 for a, b in zip(uniq_seq_ids[:-1], uniq_seq_ids[1:]))
        )
        sum_rec: dict[str, Any] = {
            "chain_label": canon_ch,
            "entity_type": entity_type,
            "slice": [s0, s1],
            "n_tokens": len(toks),
            "n_modified": sum(1 for t in toks if t.is_modified),
            "has_gaps": has_gaps,
        }
        if uniq_seq_ids:
            sum_rec["seq_index_min"] = uniq_seq_ids[0]
            sum_rec["seq_index_max"] = uniq_seq_ids[-1]
            if has_gaps:
                sum_rec["seq_indices"] = uniq_seq_ids
        summary.append(sum_rec)

    return anon_chains, summary, chain_ids, is_protein_token


def scan_prompt_identity_warnings(
    instruction: str,
    target_id: str,
    forbidden_tokens: Sequence[str] = (),
) -> list[str]:
    """Warn if a user instruction explicitly names the target ID, forbidden tokens, or source files."""
    warnings: list[str] = []
    text = str(instruction or "")
    if not text:
        return warnings

    candidates: list[tuple[str, str]] = []
    if target_id and len(target_id) >= 4:
        candidates.append(("target_id", target_id))
    for tok in forbidden_tokens:
        t = str(tok).strip()
        if len(t) >= 4:
            candidates.append(("forbidden_token", t))

    seen: set[str] = set()
    for label, tok in candidates:
        pat = re.compile(rf"(?<![A-Za-z0-9]){re.escape(tok)}(?![A-Za-z0-9])", re.IGNORECASE)
        if pat.search(text):
            msg = f"Instruction contains {label}: {tok!r}"
            if msg not in seen:
                seen.add(msg)
                warnings.append(msg)

    for m in _FILE_REF_RE.finditer(text):
        hit = m.group(0)
        if hit.startswith("examples/example_"):
            continue
        msg = f"Instruction contains file/path reference: {hit!r}"
        if msg not in seen:
            seen.add(msg)
            warnings.append(msg)

    # Note possible 4-char PDB-like code only if matching a forbidden token or target_id substring
    if target_id:
        for m in _PDB_CODE_RE.finditer(text):
            code = m.group(0)
            if code.lower() in target_id.lower():
                msg = f"Instruction contains PDB-like identifier matching target_id: {code!r}"
                if msg not in seen:
                    seen.add(msg)
                    warnings.append(msg)
    return warnings


def _sha256_file_bytes(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _serialize_target_spec_for_digest(target_spec: TargetSpec | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(target_spec, TargetSpec):
        chains_payload = []
        for c in target_spec.chains:
            msa_hash = _sha256_file_bytes(c.msa_path) if c.msa_path is not None else None
            chains_payload.append({
                "chain_id": c.chain_id,
                "entity_type": c.entity_type,
                "sequence": c.sequence,
                "smiles": c.smiles,
                "ccd": c.ccd,
                "count": int(c.count),
                "msa_sha256": msa_hash,
            })
        return {
            "target_id": target_spec.target_id,
            "chains": chains_payload,
        }
    return dict(target_spec)


def _hash_canonical_json(payload: Mapping[str, Any]) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def compute_baseline_digest(
    target_spec: TargetSpec | Mapping[str, Any],
    *,
    seed: int,
    backbone: str,
    checkpoint_fingerprint: str = "",
    num_recycles: int = 0,
    num_samples: int = 1,
    num_sampling_steps: int = 200,
) -> str:
    """Compute a deterministic content-SHA256 digest for the baseline cache stage."""
    payload = {
        "stage": "baseline",
        "target_spec": _serialize_target_spec_for_digest(target_spec),
        "seed": int(seed),
        "backbone": str(backbone),
        "checkpoint_fingerprint": str(checkpoint_fingerprint),
        "num_recycles": int(num_recycles),
        "num_samples": int(num_samples),
        "num_sampling_steps": int(num_sampling_steps),
    }
    return _hash_canonical_json(payload)


def compute_agent_digest(
    *,
    baseline_digest: str,
    baseline_file_sha256s: Mapping[str, str | None],
    prompt_template_hash: str,
    instruction: str,
    reference_note: str | None = None,
    reference_cifs: Sequence[Path | str] = (),
    backend: str,
    api_provider: str = "",
    model: str = "",
    effort: str = "",
    max_agent_turns: int = 6,
    se3_randomize: bool = True,
    se3_seed: int | None = None,
    sanitizer_version: str = SANITIZER_VERSION,
) -> str:
    """Compute a stage-chained content-SHA256 digest for the LLM steering stage."""
    ref_hashes = [{"sha256": _sha256_file_bytes(Path(ref))} for ref in reference_cifs]
    payload = {
        "stage": "agent",
        "baseline_digest": str(baseline_digest),
        "baseline_file_sha256s": {str(k): v for k, v in sorted(baseline_file_sha256s.items())},
        "prompt_template_hash": str(prompt_template_hash),
        "instruction": str(instruction),
        "reference_note": reference_note if reference_note is None else str(reference_note),
        "reference_cif_sha256s": ref_hashes,
        "backend": str(backend),
        "api_provider": str(api_provider),
        "model": str(model),
        "effort": str(effort),
        "max_agent_turns": int(max_agent_turns),
        "se3_randomize": bool(se3_randomize),
        "se3_seed": se3_seed if se3_seed is None else int(se3_seed),
        "sanitizer_version": str(sanitizer_version),
    }
    return _hash_canonical_json(payload)


def compute_steer_digest(
    *,
    baseline_digest: str,
    agent_digest: str,
    edit_json_sha256: str,
    num_recycles: int,
    num_samples: int,
    num_sampling_steps: int,
    tto_cfg: Mapping[str, Any],
) -> str:
    """Compute a stage-chained content-SHA256 digest for TTO steering and rollout."""
    payload = {
        "stage": "steer",
        "baseline_digest": str(baseline_digest),
        "agent_digest": str(agent_digest),
        "edit_json_sha256": str(edit_json_sha256),
        "num_recycles": int(num_recycles),
        "num_samples": int(num_samples),
        "num_sampling_steps": int(num_sampling_steps),
        "tto_cfg": dict(tto_cfg),
    }
    return _hash_canonical_json(payload)


def compute_cache_digest(
    target_spec: TargetSpec | Mapping[str, Any],
    *,
    seed: int = 42,
    backbone: str = "",
    backbone_version: str = "",
    checkpoint_fingerprint: str = "",
    prompt_template_hash: str = "",
    instruction: str = "",
    reference_note: str | None = None,
    reference_cifs: Sequence[Path | str] = (),
    backend: str = "",
    api_provider: str = "",
    model: str = "",
    effort: str = "",
    max_agent_turns: int = 6,
    se3_randomize: bool = True,
    se3_seed: int | None = None,
    num_recycles: int = 0,
    num_samples: int = 1,
    num_sampling_steps: int = 200,
    sanitizer_version: str = SANITIZER_VERSION,
) -> str:
    """Compute a deterministic content-SHA256 cache key across all run inputs."""
    spec_payload = _serialize_target_spec_for_digest(target_spec)
    if isinstance(target_spec, TargetSpec):
        eff_instruction = instruction if instruction != "" else target_spec.instruction
        eff_refs = reference_cifs if len(reference_cifs) > 0 else target_spec.reference_cifs
    else:
        eff_instruction = instruction
        eff_refs = reference_cifs

    ref_hashes = [{"sha256": _sha256_file_bytes(Path(ref))} for ref in eff_refs]
    payload = {
        "target_spec": spec_payload,
        "seed": int(seed),
        "backbone": str(backbone),
        "backbone_version": str(backbone_version),
        "checkpoint_fingerprint": str(checkpoint_fingerprint),
        "prompt_template_hash": str(prompt_template_hash),
        "instruction": str(eff_instruction),
        "reference_note": reference_note if reference_note is None else str(reference_note),
        "reference_cif_sha256s": ref_hashes,
        "backend": str(backend),
        "api_provider": str(api_provider),
        "model": str(model),
        "effort": str(effort),
        "max_agent_turns": int(max_agent_turns),
        "se3_randomize": bool(se3_randomize),
        "se3_seed": se3_seed if se3_seed is None else int(se3_seed),
        "num_recycles": int(num_recycles),
        "num_samples": int(num_samples),
        "num_sampling_steps": int(num_sampling_steps),
        "sanitizer_version": str(sanitizer_version),
    }
    return _hash_canonical_json(payload)


def prepare_sanitized_workspace(
    ws_dir: Path,
    *,
    target_spec: TargetSpec,
    instruction: str,
    baseline_cif: Path,
    x0_arrays: Mapping[str, Any],
    di0_arrays: Mapping[str, Any],
    token_map: Sequence[TokenInfo],
    reference_cifs: Sequence[Path] = (),
    se3_randomize: bool = True,
    se3_seed: int | None = None,
    strip_hydrogens: bool = False,
    forbidden_tokens: Sequence[str] = (),
) -> dict[str, Any]:
    """Populate a sanitized, symlink-free agent workspace and return host-only metadata.

    Mandatory single entrypoint for all targets and backends. Requires ``ws_dir``
    to be either non-existent or a completely empty directory so workspaces can
    never be reused across runs.
    """
    ws_path = Path(ws_dir)
    if ws_path.is_symlink():
        raise RuntimeError(f"Workspace path must not be a symlink: {ws_path}")
    if ws_path.exists():
        if not ws_path.is_dir():
            raise ValueError(f"Workspace path exists and is not a directory: {ws_path}")
        existing_entries = list(ws_path.iterdir())
        if existing_entries:
            for entry in existing_entries:
                if entry.is_symlink():
                    raise ValueError(f"Symlink forbidden inside workspace: {entry}")
            raise ValueError(
                f"Workspace directory must be empty before sanitization (found {len(existing_entries)} entries): {ws_path}"
            )
    ws_path.mkdir(parents=True, exist_ok=True)
    assert_no_symlinks(ws_path)
    (ws_path / ".git").mkdir(exist_ok=True)

    di0_clean, L = _validate_di0_arrays(di0_arrays)
    if len(token_map) != L:
        raise ValueError(f"token_map length {len(token_map)} != di0 length {L}")
    x0_clean = _validate_x0_arrays(x0_arrays, L)

    case_id = generate_case_id()
    if se3_randomize:
        rot, trans = sample_se3(se3_seed)
        x0_ca = np.array(x0_clean["coords_ca"], copy=True)
        x0_cb = np.array(x0_clean["coords_cb"], copy=True)
        valid = x0_clean["valid_mask"]
        if np.any(valid):
            x0_ca[valid] = apply_se3(x0_ca[valid], rot, trans)
            x0_cb[valid] = apply_se3(x0_cb[valid], rot, trans)
        if np.any(~valid):
            x0_ca[~valid] = np.nan
            x0_cb[~valid] = np.nan
        x0_clean["coords_ca"] = x0_ca
        x0_clean["coords_cb"] = x0_cb
    else:
        rot, trans = None, None

    cif_meta = sanitize_cif(
        baseline_cif,
        ws_path / "b0.cif",
        case_id,
        token_map=token_map,
        rot=rot,
        trans=trans,
        strip_hydrogens=strip_hydrogens,
    )
    anon_chains, token_map_summary, chain_ids, is_protein_token = _build_anon_chains_and_summary(
        token_map, cif_meta["chain_map"], target_spec
    )

    np.savez_compressed(ws_path / "x0.npz", **x0_clean)
    np.savez_compressed(ws_path / "di0.npz", **di0_clean)

    example_relpaths: list[str] = []
    if reference_cifs:
        ex_dir = ws_path / "examples"
        ex_dir.mkdir(parents=True, exist_ok=True)
        for k, ref_src in enumerate(reference_cifs, start=1):
            ref_path = Path(ref_src)
            if not ref_path.is_file():
                raise FileNotFoundError(f"Reference CIF not found: {ref_path}")
            if se3_randomize:
                if se3_seed is None:
                    ref_rot, ref_trans = sample_se3(None)
                else:
                    child_seed = int(
                        np.random.SeedSequence([int(se3_seed), k]).generate_state(1, dtype=np.uint64)[0]
                    )
                    ref_rot, ref_trans = sample_se3(child_seed)
            else:
                ref_rot, ref_trans = None, None
            ex_name = f"example_{k:02d}.cif"
            sanitize_cif(
                ref_path,
                ex_dir / ex_name,
                f"example_{k:02d}",
                token_map=None,
                rot=ref_rot,
                trans=ref_trans,
                strip_hydrogens=strip_hydrogens,
            )
            example_relpaths.append(f"examples/{ex_name}")

    task_obj = {
        "case_id": case_id,
        "length": L,
        "chains": anon_chains,
        "token_map_summary": token_map_summary,
        "instruction": str(instruction),
        "example_files": example_relpaths,
    }
    (ws_path / "task.json").write_text(json.dumps(task_obj, indent=2), encoding="utf-8")

    # Final invariant: zero symlinks anywhere inside workspace
    assert_no_symlinks(ws_path)

    prompt_warnings = scan_prompt_identity_warnings(
        instruction,
        target_spec.target_id,
        forbidden_tokens=forbidden_tokens,
    )
    return {
        "case_id": case_id,
        "length": L,
        "chains": anon_chains,
        "token_map_summary": token_map_summary,
        "chain_ids": chain_ids,
        "is_protein_token": is_protein_token,
        "se3_R": rot.tolist() if rot is not None else None,
        "se3_t": trans.tolist() if trans is not None else None,
        "chain_map": cif_meta["chain_map"],
        "inverse_chain_map": cif_meta["inverse_chain_map"],
        "token_map": list(token_map),
        "example_files": example_relpaths,
        "sanitizer_version": SANITIZER_VERSION,
        "prompt_warnings": prompt_warnings,
    }
