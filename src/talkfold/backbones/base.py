"""Abstract backbone contract and shared featurization/cache/token-map helpers."""

from __future__ import annotations

import gzip
import json
import math
import os
import shutil
import sys
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from talkfold.types import ChainSpec, EntityType, SteeringConfig, TargetSpec, TokenInfo

if TYPE_CHECKING:
    import torch

STANDARD_AA3: frozenset[str] = frozenset(
    {
        "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
        "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    }
)
DNA_RES3: frozenset[str] = frozenset({"DA", "DC", "DG", "DT", "DU", "DI"})
RNA_RES3: frozenset[str] = frozenset({"A", "C", "G", "U", "I"})
ION_RES3: frozenset[str] = frozenset(
    {
        "MG", "ZN", "CA", "MN", "FE", "FE2", "CU", "CU1", "NA", "CL", "K",
        "NI", "CO", "BR", "IOD", "CD", "HG", "PT", "SR", "BA", "CS", "RB",
    }
)


@dataclass
class BaselineCache:
    """Unsteered baseline output and token-aligned representations for one target/seed."""

    cif_path: Path
    x0_arrays: dict[str, np.ndarray]  # coords_ca, coords_cb, plddt, valid_mask
    di0_arrays: dict[str, np.ndarray]  # expected_dist, entropy_norm, p_contact_8a, bin_edges, bin_centers
    token_map: list[TokenInfo]
    asym_id: np.ndarray
    ranking_score: float


@dataclass
class RolloutOutput:
    """Steered (or copied NO-OP) 3D diffusion rollout output for one target/seed."""

    cif_paths: list[Path]
    ranking_scores: list[float]
    is_noop: bool
    tto_metrics: dict[str, Any]
    elapsed_s: float


class BackboneRunner(ABC):
    """Uniform interface implemented by all 5 frozen co-folding backbones."""

    name: str

    @property
    @abstractmethod
    def bin_edges(self) -> np.ndarray:
        """Distogram bin edges array of length 65."""

    @property
    @abstractmethod
    def bin_centers(self) -> np.ndarray:
        """Distogram bin centers array of length 64."""

    def default_num_recycles(self, target_spec: TargetSpec) -> int:
        """Return default recycle count (0 => R=1 single-chain switching, 19 => complex)."""
        return 0 if target_spec.is_single_protein else 19

    @abstractmethod
    def dump_baseline(
        self,
        target_spec: TargetSpec,
        out_dir: Path,
        *,
        seed: int = 42,
        num_sampling_steps: int = 200,
        num_recycles: int | None = None,
        num_samples: int = 1,
    ) -> BaselineCache:
        """Run unsteered forward pass and write `b0_sample_0.cif`, `sample_*.cif`, `confidence.json`, `x0_extra.npz`, `di0_lite.npz`, `token_map.json`, `meta.json`."""

    @abstractmethod
    def steer_and_rollout(
        self,
        target_spec: TargetSpec,
        edit_json_path: Path,
        out_dir: Path,
        *,
        steering_cfg: SteeringConfig,
        seed: int = 42,
        num_recycles: int | None = None,
        baseline_cif_path: Path | None = None,
        baseline_ranking_score: float | None = None,
    ) -> RolloutOutput:
        """Apply final-recycle-only BlockLocalLowRank TTO and sample 3D structures.

        When `edit_json_path` is a NO-OP (`clauses: []`) and `baseline_cif_path` exists,
        copy `b0` directly without running diffusion to guarantee zero RNG drift.
        """


def default_device() -> torch.device:
    """Select `cuda:0` when CUDA is available, else `cpu`."""
    import torch

    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def seed_everything(seed: int) -> None:
    """Seed NumPy and (when installed) PyTorch CPU/CUDA RNGs deterministically."""
    np.random.seed(int(seed))
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def to_device(obj: Any, device: torch.device) -> Any:
    """Recursively move PyTorch tensors inside nested dicts/lists/tuples to `device`."""
    import torch

    if torch.is_tensor(obj):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_device(v, device) for v in obj]
    if isinstance(obj, tuple):
        return tuple(to_device(v, device) for v in obj)
    return obj


def add_env_sys_path(env_var: str) -> None:
    """Prepend an optional directory from environment variable `env_var` to `sys.path`."""
    raw = os.environ.get(env_var, "").strip()
    if raw and Path(raw).is_dir() and raw not in sys.path:
        sys.path.insert(0, raw)


def is_gzip_file(path: Path) -> bool:
    """Return True if `path` has a `.gz` suffix or starts with gzip magic bytes."""
    if path.suffix.lower() == ".gz":
        return True
    try:
        with path.open("rb") as fh:
            return fh.read(2) == b"\x1f\x8b"
    except OSError:
        return False


def read_text_maybe_gzip(path: Path) -> str:
    """Read UTF-8 text transparently from either plain or gzip-compressed files."""
    if is_gzip_file(path):
        with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as fh:
            return fh.read()
    return path.read_text(encoding="utf-8", errors="ignore")


def materialize_a3m(
    msa_path: Path,
    out_dir: Path,
    *,
    filename: str | None = None,
    use_symlink_if_plain: bool = True,
) -> Path:
    """Return a plain uncompressed `.a3m` file path, decompressing `.a3m.gz` transparently."""
    src = Path(msa_path)
    if not src.is_file():
        raise FileNotFoundError(f"MSA file does not exist: {src}")
    out_dir.mkdir(parents=True, exist_ok=True)
    if is_gzip_file(src):
        stem_name = src.name[:-3] if src.name.lower().endswith(".gz") else f"{src.stem}.a3m"
        dst = out_dir / (filename or stem_name)
        dst.write_text(read_text_maybe_gzip(src), encoding="utf-8")
        return dst
    if filename is None or src.name == filename:
        return src
    dst = out_dir / filename
    if dst.exists() or dst.is_symlink():
        if dst.resolve() == src.resolve():
            return dst
        dst.unlink()
    if use_symlink_if_plain:
        dst.symlink_to(src.resolve())
    else:
        shutil.copy2(src, dst)
    return dst


def _next_chain_id(used: set[str]) -> str:
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
    for ch in alphabet:
        if ch not in used:
            return ch
    idx = 1
    while f"C{idx}" in used:
        idx += 1
    return f"C{idx}"


def expand_chains(target_spec: TargetSpec) -> list[ChainSpec]:
    """Expand `ChainSpec.count > 1` entries into concrete per-instance `ChainSpec` objects."""
    expanded: list[ChainSpec] = []
    used: set[str] = set()
    for ch in target_spec.chains:
        cnt = max(1, int(ch.count))
        for copy_i in range(cnt):
            if copy_i == 0 and ch.chain_id and ch.chain_id not in used:
                cid = str(ch.chain_id)
            else:
                cid = _next_chain_id(used)
            used.add(cid)
            expanded.append(
                ChainSpec(
                    chain_id=cid,
                    entity_type=ch.entity_type,
                    sequence=ch.sequence,
                    smiles=ch.smiles,
                    ccd=ch.ccd,
                    msa_path=ch.msa_path,
                    count=1,
                    metadata=dict(ch.metadata),
                )
            )
    return expanded


def chain_entity_type_map(target_spec: TargetSpec) -> dict[str, EntityType]:
    """Return mapping from concrete chain_id -> EntityType across expanded chains."""
    return {ch.chain_id: ch.entity_type for ch in expand_chains(target_spec)}


def build_protenix_family_input_json(
    target_spec: TargetSpec,
    out_json_path: Path,
    msa_tmp_dir: Path,
    *,
    use_msa: bool = True,
) -> Path:
    """Write a Protenix / OpenDDE / Mol-1 compatible inference JSON with `.a3m.gz` handling."""
    sequences: list[dict[str, Any]] = []
    for c_idx, ch in enumerate(target_spec.chains):
        cnt = max(1, int(ch.count))
        etype = ch.entity_type
        if etype in ("protein", "modified_protein"):
            if not ch.sequence:
                raise ValueError(f"[{target_spec.target_id}] protein chain {ch.chain_id} missing sequence")
            entry: dict[str, Any] = {
                "sequence": str(ch.sequence).strip().upper(),
                "count": cnt,
            }
            if use_msa and ch.msa_path is not None:
                plain_msa = materialize_a3m(
                    Path(ch.msa_path),
                    msa_tmp_dir,
                    filename=f"{target_spec.target_id}_c{c_idx}.a3m",
                )
                entry["unpairedMsaPath"] = str(plain_msa)
                entry["pairedMsaPath"] = ""
            else:
                entry["unpairedMsaPath"] = ""
                entry["pairedMsaPath"] = ""
            mod_list = ch.metadata.get("modifications")
            if mod_list:
                entry["modifications"] = mod_list
            sequences.append({"proteinChain": entry})
        elif etype == "dna":
            if not ch.sequence:
                raise ValueError(f"[{target_spec.target_id}] DNA chain {ch.chain_id} missing sequence")
            sequences.append(
                {"dnaSequence": {"sequence": str(ch.sequence).strip().upper(), "count": cnt}}
            )
        elif etype == "rna":
            if not ch.sequence:
                raise ValueError(f"[{target_spec.target_id}] RNA chain {ch.chain_id} missing sequence")
            sequences.append(
                {"rnaSequence": {"sequence": str(ch.sequence).strip().upper(), "count": cnt}}
            )
        elif etype in ("ligand", "ion", "glycan"):
            if ch.smiles:
                lig_val = str(ch.smiles)
            elif ch.ccd:
                ccd_str = str(ch.ccd).strip()
                lig_val = ccd_str if ccd_str.startswith("CCD_") else f"CCD_{ccd_str}"
            else:
                raise ValueError(
                    f"[{target_spec.target_id}] {etype} chain {ch.chain_id} needs smiles or ccd"
                )
            sequences.append({"ligand": {"ligand": lig_val, "count": cnt}})
        else:
            raise ValueError(f"Unsupported entity_type={etype!r} for chain {ch.chain_id}")

    payload = [{"name": str(target_spec.target_id), "sequences": sequences}]
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    out_json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out_json_path


def _infer_entity_type(
    res_name: str,
    *,
    chain_hint: EntityType | None,
    is_prot_flag: bool | None,
    n_atoms_in_res: int,
    has_ca: bool,
) -> tuple[EntityType, bool, bool]:
    """Return `(entity_type, is_protein, is_modified)` for a residue or atom token."""
    rn = res_name.strip().upper()
    if chain_hint == "glycan":
        return "glycan", False, False
    if chain_hint == "ion" or (n_atoms_in_res == 1 and rn in ION_RES3 and not has_ca):
        return "ion", False, False
    if chain_hint == "dna" or (is_prot_flag is False and rn in DNA_RES3):
        return "dna", False, False
    if chain_hint == "rna" or (is_prot_flag is False and rn in RNA_RES3):
        return "rna", False, False
    if chain_hint == "ligand":
        return "ligand", False, False
    if chain_hint == "modified_protein" or (
        (is_prot_flag is True or has_ca) and rn not in STANDARD_AA3
    ):
        return "modified_protein", True, True
    if is_prot_flag is True or has_ca or chain_hint == "protein":
        return "protein", True, False
    return "ligand", False, False


def build_token_map_from_atom_array(
    atom_array: Any,
    *,
    asym_id_per_token: np.ndarray | None = None,
    is_protein_per_token: np.ndarray | None = None,
    atom_to_token_idx: np.ndarray | None = None,
    expected_L: int | None = None,
    chain_types: dict[str, EntityType] | None = None,
    mol_type_per_token: np.ndarray | None = None,
    mol_type_map: dict[int, EntityType] | None = None,
) -> list[TokenInfo]:
    """Construct authoritative `list[TokenInfo]` from a backbone featurizer's AtomArray and tensors.

    When `atom_to_token_idx` is supplied (Mol-1 / Protenix / ESMFold2), token boundaries follow
    the featurizer tensor exactly. Otherwise tokens are grouped per residue for polymers
    (protein/modified_protein/DNA/RNA) and per heavy atom for non-polymers (ligand/ion/glycan).
    """
    chain_types = chain_types or {}
    chain_ids_arr = np.asarray(atom_array.chain_id)
    res_names_arr = np.asarray(atom_array.res_name)
    atom_names_arr = np.asarray(atom_array.atom_name)
    res_ids_arr = np.asarray(atom_array.res_id) if hasattr(atom_array, "res_id") else None
    ins_codes_arr = np.asarray(atom_array.ins_code) if hasattr(atom_array, "ins_code") else None
    n_atoms = int(len(atom_array))

    def _res_key(atom_idx: int) -> tuple[str, int | None, str]:
        cid_k = str(chain_ids_arr[atom_idx]).strip()
        rid_k = int(res_ids_arr[atom_idx]) if res_ids_arr is not None else None
        ins_k = str(ins_codes_arr[atom_idx]).strip() if ins_codes_arr is not None else ""
        if ins_k in (".", "?"):
            ins_k = ""
        return (cid_k, rid_k, ins_k)

    if atom_to_token_idx is not None:
        a2t = np.asarray(atom_to_token_idx).reshape(-1)
        if int(a2t.shape[0]) != n_atoms:
            raise ValueError(
                f"atom_to_token_idx length {int(a2t.shape[0])} != atom_array length {n_atoms}"
            )
        if a2t.size > 0 and int(a2t.min()) < 0:
            raise ValueError(f"atom_to_token_idx contains negative index: {int(a2t.min())}")
        L = int(expected_L) if expected_L is not None else (int(a2t.max()) + 1 if a2t.size else 0)
        if a2t.size > 0 and int(a2t.max()) >= L:
            raise ValueError(
                f"atom_to_token_idx max index {int(a2t.max())} >= expected_L={L}"
            )
        token_atom_groups: list[np.ndarray] = [np.where(a2t == t)[0] for t in range(L)]
        for tok_i, g_idx in enumerate(token_atom_groups):
            if g_idx.size == 0:
                continue
            uniq_res = {_res_key(int(ai)) for ai in g_idx.tolist()}
            if len(uniq_res) > 1:
                raise ValueError(
                    f"Ambiguous atom_to_token_idx: token {tok_i} mixes distinct residues {sorted(uniq_res)}"
                )
    else:
        token_atom_groups = []
        seen_chains = list(dict.fromkeys(str(c) for c in chain_ids_arr.tolist()))
        for cid_s in seen_chains:
            ch_mask = np.where(chain_ids_arr == cid_s)[0]
            hint = chain_types.get(cid_s)
            # Group consecutively by (chain_id, res_id, ins_code, res_name) so missing-loop
            # jumps and insertion codes (e.g. 10, 10A, 10B) are never collapsed.
            runs: list[np.ndarray] = []
            run_start = 0
            prev_k = (*_res_key(int(ch_mask[0])), str(res_names_arr[ch_mask[0]]).strip().upper())
            for pos in range(1, len(ch_mask)):
                ai = int(ch_mask[pos])
                cur_k = (*_res_key(ai), str(res_names_arr[ai]).strip().upper())
                if cur_k != prev_k:
                    runs.append(ch_mask[run_start:pos])
                    run_start = pos
                    prev_k = cur_k
            runs.append(ch_mask[run_start:])

            for g_idx in runs:
                rname = str(res_names_arr[g_idx[0]]).strip().upper()
                names = [str(x).strip() for x in atom_names_arr[g_idx].tolist()]
                has_ca = "CA" in names
                is_poly = (
                    hint in ("protein", "modified_protein", "dna", "rna")
                    or (hint is None and (has_ca or rname in STANDARD_AA3 or rname in DNA_RES3 or rname in RNA_RES3))
                )
                if is_poly:
                    token_atom_groups.append(g_idx)
                else:
                    for ai in g_idx:
                        token_atom_groups.append(np.array([ai], dtype=np.int64))
        if expected_L is not None and len(token_atom_groups) != int(expected_L):
            raise ValueError(
                f"Token map count {len(token_atom_groups)} != expected L={expected_L}"
            )
        L = len(token_atom_groups)

    asym_vec = (
        np.asarray(asym_id_per_token).reshape(-1).astype(np.int32)
        if asym_id_per_token is not None and len(np.asarray(asym_id_per_token).reshape(-1)) >= L
        else None
    )
    is_prot_vec = (
        np.asarray(is_protein_per_token).reshape(-1).astype(bool)
        if is_protein_per_token is not None and len(np.asarray(is_protein_per_token).reshape(-1)) >= L
        else None
    )
    mt_vec = (
        np.asarray(mol_type_per_token).reshape(-1).astype(np.int32)
        if mol_type_per_token is not None and len(np.asarray(mol_type_per_token).reshape(-1)) >= L
        else None
    )

    chain_to_asym_fallback: dict[str, int] = {}
    seq_counters: dict[int, int] = {}
    tokens: list[TokenInfo] = []

    for tok_i in range(L):
        g_idx = token_atom_groups[tok_i]
        if g_idx.size == 0:
            aid = int(asym_vec[tok_i]) if asym_vec is not None else 0
            tokens.append(
                TokenInfo(
                    global_index=tok_i,
                    asym_id=aid,
                    chain_id="",
                    entity_type="ligand",
                    seq_index=None,
                    res_name="UNK",
                    atom_name=None,
                    is_protein=False,
                    is_modified=False,
                )
            )
            continue

        cid_s = str(chain_ids_arr[g_idx[0]]).strip()
        if asym_vec is not None:
            aid = int(asym_vec[tok_i])
        else:
            if cid_s not in chain_to_asym_fallback:
                chain_to_asym_fallback[cid_s] = len(chain_to_asym_fallback)
            aid = chain_to_asym_fallback[cid_s]

        rname = str(res_names_arr[g_idx[0]]).strip().upper()
        names = [str(x).strip() for x in atom_names_arr[g_idx].tolist()]
        has_ca = "CA" in names
        chain_hint = chain_types.get(cid_s)
        if chain_hint is None and mt_vec is not None and mol_type_map is not None:
            chain_hint = mol_type_map.get(int(mt_vec[tok_i]))
        is_prot_flag = bool(is_prot_vec[tok_i]) if is_prot_vec is not None else None

        etype, is_prot, is_mod = _infer_entity_type(
            rname,
            chain_hint=chain_hint,
            is_prot_flag=is_prot_flag,
            n_atoms_in_res=len(g_idx),
            has_ca=has_ca,
        )

        # Polymer residues preserve authoritative res_id (incl. missing-loop jumps);
        # fall back to 1-based per-chain counter when res_id is unavailable or non-positive.
        if etype in ("protein", "modified_protein", "dna", "rna"):
            if res_ids_arr is not None and int(res_ids_arr[g_idx[0]]) > 0:
                seq_idx: int | None = int(res_ids_arr[g_idx[0]])
                seq_counters[aid] = max(seq_counters.get(aid, 0), seq_idx)
            else:
                seq_counters[aid] = seq_counters.get(aid, 0) + 1
                seq_idx = seq_counters[aid]

            if etype in ("protein", "modified_protein"):
                rep_atom = "CA" if "CA" in names else ("C" if "C" in names else ("N" if "N" in names else names[0]))
            else:
                rep_atom = "C4'" if "C4'" in names else ("C1'" if "C1'" in names else names[0])
        else:
            seq_idx = None
            rep_atom = names[0]

        tokens.append(
            TokenInfo(
                global_index=tok_i,
                asym_id=aid,
                chain_id=cid_s,
                entity_type=etype,
                seq_index=seq_idx,
                res_name=rname,
                atom_name=rep_atom,
                is_protein=is_prot,
                is_modified=is_mod,
            )
        )
    return tokens


def extract_x0_from_token_map(
    atom_array: Any,
    coords_xyz: np.ndarray,
    atom_plddt: np.ndarray | None,
    token_map: list[TokenInfo],
    *,
    atom_to_token_idx: np.ndarray | None = None,
    token_to_center_atom: np.ndarray | None = None,
    token_to_rep_atom: np.ndarray | None = None,
    token_plddt: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Extract `(coords_ca, coords_cb, plddt, valid_mask)` aligned 1-to-1 with `token_map`."""
    L = len(token_map)
    coords = np.asarray(coords_xyz, dtype=np.float32)
    coords_ca = np.full((L, 3), np.nan, dtype=np.float32)
    coords_cb = np.full((L, 3), np.nan, dtype=np.float32)
    plddt = np.full((L,), 50.0, dtype=np.float32)
    valid_mask = np.zeros((L,), dtype=bool)

    if token_to_center_atom is not None and token_to_rep_atom is not None:
        t2c = np.asarray(token_to_center_atom, dtype=np.float32)[:L]
        t2r = np.asarray(token_to_rep_atom, dtype=np.float32)[:L]
        coords_ca = (t2c @ coords[: t2c.shape[1]]).astype(np.float32)
        coords_cb = (t2r @ coords[: t2r.shape[1]]).astype(np.float32)
        valid_mask = np.all(np.isfinite(coords_ca), axis=-1) & (t2c.sum(axis=-1) > 0.0)
        if token_plddt is not None and len(token_plddt) >= L:
            plddt = np.asarray(token_plddt, dtype=np.float32)[:L].copy()
        elif atom_plddt is not None:
            pa = np.asarray(atom_plddt, dtype=np.float32).reshape(-1)[: t2c.shape[1]]
            plddt = (t2c @ pa[:, None]).squeeze(-1).astype(np.float32)
    elif atom_to_token_idx is not None:
        a2t = np.asarray(atom_to_token_idx).reshape(-1)
        atom_names = np.asarray(atom_array.atom_name)
        pa = np.asarray(atom_plddt, dtype=np.float32).reshape(-1) if atom_plddt is not None else None
        for tok_i in range(L):
            idxs = np.where(a2t == tok_i)[0]
            if idxs.size == 0:
                continue
            names_i = [str(x).strip() for x in atom_names[idxs].tolist()]
            ca_pos = [idxs[k] for k, nm in enumerate(names_i) if nm == "CA"]
            cb_pos = [idxs[k] for k, nm in enumerate(names_i) if nm == "CB"]
            ca_idx = int(ca_pos[0]) if ca_pos else int(idxs[0])
            cb_idx = int(cb_pos[0]) if cb_pos else ca_idx
            coords_ca[tok_i] = coords[ca_idx]
            coords_cb[tok_i] = coords[cb_idx]
            valid_mask[tok_i] = bool(np.all(np.isfinite(coords_ca[tok_i])))
            if token_plddt is not None and len(token_plddt) >= L:
                plddt[tok_i] = float(token_plddt[tok_i])
            elif pa is not None and pa.shape[0] > max(idxs):
                plddt[tok_i] = float(np.mean(pa[idxs]))
    else:
        import biotite.structure as struc

        atom_names = np.asarray(atom_array.atom_name)
        chain_ids = np.asarray(atom_array.chain_id)
        pa = np.asarray(atom_plddt, dtype=np.float32).reshape(-1) if atom_plddt is not None else None
        tok_i = 0
        for ch_id in dict.fromkeys(chain_ids.tolist()):
            ch_mask = np.where(chain_ids == ch_id)[0]
            ch_arr = atom_array[ch_mask]
            starts = struc.get_residue_starts(ch_arr, add_exclusive_stop=True)
            for rs, re in zip(starts[:-1], starts[1:]):
                if tok_i >= L:
                    break
                g_idx = ch_mask[rs:re]
                tok = token_map[tok_i]
                if tok.entity_type in ("protein", "modified_protein", "dna", "rna"):
                    names_i = [str(x).strip() for x in atom_names[g_idx].tolist()]
                    rep_matches = [g_idx[k] for k, nm in enumerate(names_i) if tok.atom_name and nm == tok.atom_name]
                    cb_matches = [g_idx[k] for k, nm in enumerate(names_i) if nm == "CB"]
                    ca_i = int(rep_matches[0]) if rep_matches else int(g_idx[0])
                    cb_i = int(cb_matches[0]) if cb_matches else ca_i
                    coords_ca[tok_i] = coords[ca_i]
                    coords_cb[tok_i] = coords[cb_i]
                    valid_mask[tok_i] = bool(np.all(np.isfinite(coords_ca[tok_i])))
                    if token_plddt is not None and len(token_plddt) >= L:
                        plddt[tok_i] = float(token_plddt[tok_i])
                    elif pa is not None and pa.shape[0] > ca_i:
                        plddt[tok_i] = float(pa[ca_i])
                    tok_i += 1
                else:
                    for ai in g_idx:
                        if tok_i >= L:
                            break
                        coords_ca[tok_i] = coords[int(ai)]
                        coords_cb[tok_i] = coords[int(ai)]
                        valid_mask[tok_i] = bool(np.all(np.isfinite(coords_ca[tok_i])))
                        if token_plddt is not None and len(token_plddt) >= L:
                            plddt[tok_i] = float(token_plddt[tok_i])
                        elif pa is not None and pa.shape[0] > int(ai):
                            plddt[tok_i] = float(pa[int(ai)])
                        tok_i += 1

    if plddt.size > 0 and float(np.nanmax(plddt)) <= 1.05 and float(np.nanmax(plddt)) > 0.0:
        plddt = plddt * 100.0
    plddt = np.clip(np.nan_to_num(plddt, nan=50.0), 0.0, 100.0).astype(np.float32)

    return {
        "coords_ca": coords_ca.astype(np.float32),
        "coords_cb": coords_cb.astype(np.float32),
        "plddt": plddt,
        "valid_mask": valid_mask.astype(bool),
    }


def save_token_map_json(path: Path, token_map: list[TokenInfo]) -> None:
    """Serialize `list[TokenInfo]` to JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([asdict(t) for t in token_map], indent=2) + "\n", encoding="utf-8")


def load_token_map_json(path: Path) -> list[TokenInfo]:
    """Deserialize `list[TokenInfo]` from JSON."""
    rows = json.loads(path.read_text(encoding="utf-8"))
    return [TokenInfo(**r) for r in rows]


def save_baseline_cache(out_dir: Path, cache: BaselineCache, meta: dict[str, Any]) -> None:
    """Persist `x0_extra.npz`, `di0_lite.npz`, `token_map.json`, and `meta.json` under `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "x0_extra.npz",
        coords_ca=cache.x0_arrays["coords_ca"].astype(np.float32),
        coords_cb=cache.x0_arrays["coords_cb"].astype(np.float32),
        plddt=cache.x0_arrays["plddt"].astype(np.float32),
        valid_mask=cache.x0_arrays["valid_mask"].astype(bool),
        is_protein_token=np.asarray([t.is_protein for t in cache.token_map], dtype=bool),
        chain_ids=cache.asym_id.astype(np.int32),
    )
    np.savez_compressed(
        out_dir / "di0_lite.npz",
        expected_dist=cache.di0_arrays["expected_dist"].astype(np.float32),
        entropy_norm=cache.di0_arrays["entropy_norm"].astype(np.float32),
        p_contact_8a=cache.di0_arrays["p_contact_8a"].astype(np.float32),
        bin_edges=cache.di0_arrays["bin_edges"].astype(np.float32),
        bin_centers=cache.di0_arrays["bin_centers"].astype(np.float32),
    )
    save_token_map_json(out_dir / "token_map.json", cache.token_map)
    meta_out = dict(meta)
    meta_out.setdefault("num_tokens", len(cache.token_map))
    meta_out.setdefault("ranking_score", float(cache.ranking_score))
    meta_out.setdefault("cif_path", str(cache.cif_path))
    (out_dir / "meta.json").write_text(json.dumps(meta_out, indent=2) + "\n", encoding="utf-8")


def write_confidence_json(
    out_dir: Path,
    *,
    target_id: str,
    num_tokens: int,
    ranking_scores: list[float],
    is_noop: bool,
    tto_metrics: dict[str, Any],
    elapsed_s: float,
) -> Path:
    """Write standardized `confidence.json` summarizing a rollout directory."""
    best_idx = (
        max(range(len(ranking_scores)), key=lambda i: float(ranking_scores[i]))
        if ranking_scores
        else 0
    )
    payload = {
        "target_id": str(target_id),
        "num_tokens": int(num_tokens),
        "best_sample_idx": int(best_idx),
        "is_noop": bool(is_noop),
        "tto_metrics": tto_metrics,
        "samples": [
            {"sample_idx": i, "ranking_score": float(sc)}
            for i, sc in enumerate(ranking_scores)
        ],
        "elapsed_s": round(float(elapsed_s), 3),
    }
    p = out_dir / "confidence.json"
    p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return p


def copy_baseline_noop(
    out_dir: Path,
    target_id: str,
    baseline_cif_path: Path,
    baseline_ranking_score: float | None,
    *,
    num_tokens: int = 0,
    num_samples: int = 1,
    t0: float | None = None,
) -> RolloutOutput:
    """Copy baseline `b0` directly without running diffusion (zero RNG drift on NO-OP)."""
    start_t = time.time() if t0 is None else t0
    req_samples = int(num_samples)
    if req_samples < 1:
        raise ValueError(f"num_samples must be >= 1, got {num_samples}")
    src_cif = Path(baseline_cif_path)
    if not src_cif.is_file():
        raise FileNotFoundError(f"NO-OP baseline CIF does not exist: {src_cif}")
    out_dir.mkdir(parents=True, exist_ok=True)
    src_parent = src_cif.parent
    cif_paths: list[Path] = []
    ranking_scores: list[float] = []

    sibling_conf = src_parent / "confidence.json"
    indexed_samples: dict[int, Path] = {}
    for sp in src_parent.glob("sample_*.cif"):
        suffix = sp.stem.split("sample_", 1)[-1]
        if suffix.isdigit():
            indexed_samples[int(suffix)] = sp

    if sibling_conf.is_file() and indexed_samples:
        conf_doc = json.loads(sibling_conf.read_text(encoding="utf-8"))
        score_map = {
            int(item["sample_idx"]): float(item["ranking_score"])
            for item in conf_doc.get("samples", [])
            if "sample_idx" in item and "ranking_score" in item
        }
        missing_cifs = [i for i in range(req_samples) if i not in indexed_samples]
        if missing_cifs:
            raise RuntimeError(
                f"NO-OP baseline cache {src_parent} has {len(indexed_samples)} sample CIF(s), "
                f"missing indices {missing_cifs} required for num_samples={req_samples}."
            )
        missing_scores = [i for i in range(req_samples) if i not in score_map]
        if missing_scores:
            raise RuntimeError(
                f"NO-OP baseline confidence.json {sibling_conf} missing ranking scores for indices {missing_scores}."
            )
        for s_idx in range(req_samples):
            dst = out_dir / f"sample_{s_idx}.cif"
            shutil.copy2(indexed_samples[s_idx], dst)
            cif_paths.append(dst)
            ranking_scores.append(score_map[s_idx])
    elif req_samples == 1:
        dst = out_dir / "sample_0.cif"
        shutil.copy2(src_cif, dst)
        cif_paths.append(dst)
        ranking_scores.append(float(baseline_ranking_score or 0.0))
    else:
        raise RuntimeError(
            f"NO-OP baseline cache {src_parent} lacks {req_samples} matched sample_*.cif + confidence.json "
            f"(found {len(indexed_samples)} sample CIF(s), confidence_exists={sibling_conf.is_file()})."
        )

    elapsed = round(time.time() - start_t, 4)
    tto_metrics = {"is_noop": True, "copied_from": str(src_cif), "best_loss": 0.0}
    write_confidence_json(
        out_dir,
        target_id=target_id,
        num_tokens=num_tokens,
        ranking_scores=ranking_scores,
        is_noop=True,
        tto_metrics=tto_metrics,
        elapsed_s=elapsed,
    )
    return RolloutOutput(
        cif_paths=cif_paths,
        ranking_scores=ranking_scores,
        is_noop=True,
        tto_metrics=tto_metrics,
        elapsed_s=elapsed,
    )


def extract_cif_plddt_and_atoms(cif_path: Path) -> Any:
    """Load an mmCIF structure with b_factor field if present."""
    import biotite.structure.io.pdbx as pdbx

    cf = pdbx.CIFFile.read(str(cif_path))
    try:
        arr = pdbx.get_structure(cf, model=1, extra_fields=["b_factor"])
    except Exception:
        arr = pdbx.get_structure(cf, model=1)
    return arr[0] if hasattr(arr, "stack_depth") else arr


def safe_float_mean(values: np.ndarray, default: float = 0.0) -> float:
    finite = values[np.isfinite(values)]
    return float(np.mean(finite)) if finite.size > 0 else float(default)
