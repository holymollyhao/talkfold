"""Boltz-2 frozen co-folding backbone runner with final-recycle-only TalkFold TTO."""

from __future__ import annotations

import contextlib
import copy
import io
import shutil
import sys
import tempfile
import time
import warnings
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.utils.checkpoint as ckpt_utils
import yaml

from talkfold.backbones.base import (
    ION_RES3,
    BackboneRunner,
    BaselineCache,
    RolloutOutput,
    build_token_map_from_atom_array,
    chain_entity_type_map,
    copy_baseline_noop,
    default_device,
    expand_chains,
    extract_x0_from_token_map,
    materialize_a3m,
    save_baseline_cache,
    seed_everything,
    to_device,
    write_confidence_json,
)
from talkfold.steering.bins import boltz2_distogram_bins, compute_distogram_lite_from_logits
from talkfold.steering.losses import is_noop_edit_file, load_edit_json, run_block_lowrank_tto
from talkfold.types import EntityType, SteeringConfig, TargetSpec, TokenInfo

# Boltz-2 chain/token mol_type integer encoding:
_BOLTZ2_MOL_TYPE_MAP: dict[int, EntityType] = {
    0: "protein",
    1: "dna",
    2: "rna",
    3: "ligand",
}


def write_boltz2_yaml(
    target_spec: TargetSpec,
    out_yaml: Path,
    msa_tmp_dir: Path,
    *,
    use_msa: bool = True,
) -> Path:
    """Serialize `TargetSpec` to official Boltz-2 YAML (protein, ligand, DNA, RNA, ion, glycan).

    Transparently decompresses `.a3m.gz` MSAs into plain `.a3m` files under `msa_tmp_dir`.
    """
    sequences: list[dict[str, Any]] = []
    for c_idx, ch in enumerate(expand_chains(target_spec)):
        cid = str(ch.chain_id)
        etype = ch.entity_type
        if etype in ("protein", "modified_protein"):
            if not ch.sequence:
                raise ValueError(f"[{target_spec.target_id}] protein chain {cid} missing sequence")
            entry: dict[str, Any] = {
                "id": cid,
                "sequence": str(ch.sequence).strip().upper(),
            }
            if use_msa and ch.msa_path is not None:
                plain_msa = materialize_a3m(
                    Path(ch.msa_path),
                    msa_tmp_dir,
                    filename=f"{target_spec.target_id}_c{c_idx}.a3m",
                )
                entry["msa"] = str(plain_msa)
            else:
                entry["msa"] = "empty"
            mods = ch.metadata.get("modifications")
            if mods:
                entry["modifications"] = mods
            sequences.append({"protein": entry})
        elif etype == "dna":
            if not ch.sequence:
                raise ValueError(f"[{target_spec.target_id}] DNA chain {cid} missing sequence")
            sequences.append({"dna": {"id": cid, "sequence": str(ch.sequence).strip().upper()}})
        elif etype == "rna":
            if not ch.sequence:
                raise ValueError(f"[{target_spec.target_id}] RNA chain {cid} missing sequence")
            sequences.append({"rna": {"id": cid, "sequence": str(ch.sequence).strip().upper()}})
        elif etype in ("ligand", "ion", "glycan"):
            lig_entry: dict[str, Any] = {"id": cid}
            if ch.smiles:
                lig_entry["smiles"] = str(ch.smiles)
            elif ch.ccd:
                lig_entry["ccd"] = str(ch.ccd)
            else:
                raise ValueError(f"[{target_spec.target_id}] {etype} chain {cid} needs smiles or ccd")
            sequences.append({"ligand": lig_entry})
        else:
            raise ValueError(f"Unsupported entity_type={etype!r} for chain {cid}")

    doc: dict[str, Any] = {"version": 1, "sequences": sequences}
    out_yaml.parent.mkdir(parents=True, exist_ok=True)
    out_yaml.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return out_yaml


def compute_boltz2_pre_pairformer(
    model: nn.Module,
    batch_dev: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute Boltz-2 pre-Pairformer representations preserving all 5 pre-PF layers.

    Includes `token_bonds`, `token_bonds_type` (when enabled), `contact_conditioning`,
    `s_recycle(s_norm(0))`, `z_recycle(z_norm(0))`, `template_module`, and `msa_module`.
    """
    s_inputs = model.input_embedder(batch_dev)
    s_init = model.s_init(s_inputs)
    z_init = model.z_init_1(s_inputs)[:, :, None] + model.z_init_2(s_inputs)[:, None, :]
    rel_pos = model.rel_pos(batch_dev)
    z_init = z_init + rel_pos
    z_init = z_init + model.token_bonds(batch_dev["token_bonds"].float())
    if getattr(model, "bond_type_feature", False):
        z_init = z_init + model.token_bonds_type(batch_dev["type_bonds"].long())
    z_init = z_init + model.contact_conditioning(batch_dev)

    s = torch.zeros_like(s_init)
    z = torch.zeros_like(z_init)
    mask = batch_dev["token_pad_mask"].float()
    pair_mask = mask[:, :, None] * mask[:, None, :]

    s = s_init + model.s_recycle(model.s_norm(s))
    z = z_init + model.z_recycle(model.z_norm(z))

    if getattr(model, "use_templates", False) and hasattr(model, "template_module"):
        tpl_mod = (
            model.template_module._orig_mod
            if (getattr(model, "is_template_compiled", False) and not model.training)
            else model.template_module
        )
        z = z + tpl_mod(z, batch_dev, pair_mask, use_kernels=False)

    msa_mod = (
        model.msa_module._orig_mod
        if (getattr(model, "is_msa_compiled", False) and not model.training)
        else model.msa_module
    )
    z = z + msa_mod(z, s_inputs, batch_dev, use_kernels=False)
    return s_inputs, s, z, mask, pair_mask, rel_pos


def pairformer_ckpt_forward(
    pf: nn.Module,
    s: torch.Tensor,
    z: torch.Tensor,
    mask: torch.Tensor,
    pair_mask: torch.Tensor,
    *,
    use_kernels: bool = False,
    blocks_per_ckpt: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run frozen Boltz-2 PairformerModule with eval-mode activation checkpointing."""
    layers = list(pf.layers)
    chunk_size = 128 if int(z.shape[1]) > 512 else 512
    n_layers = len(layers)

    def _run_chunk(
        s_in: torch.Tensor, z_in: torch.Tensor, start: int, end: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sc, zc = s_in, z_in
        for idx in range(start, end):
            sc, zc = layers[idx](sc, zc, mask, pair_mask, chunk_size, use_kernels)
        return sc, zc

    step = max(1, int(blocks_per_ckpt))
    for start in range(0, n_layers, step):
        end = min(n_layers, start + step)
        s, z = ckpt_utils.checkpoint(_run_chunk, s, z, start, end, use_reentrant=False)
    return s, z


def _unwrap_boltz2_pairformer(model: nn.Module) -> nn.Module:
    return (
        model.pairformer_module._orig_mod
        if (getattr(model, "is_pairformer_compiled", False) and not model.training)
        else model.pairformer_module
    )


@contextlib.contextmanager
def boltz2_final_recycle_hook(
    model: nn.Module,
    feats: dict[str, Any],
    edit_json_path: Path,
    *,
    recycling_steps: int,
    steering_cfg: SteeringConfig,
):
    """Hook `pairformer_module.forward` strictly on final recycle `cur == recycling_steps`.

    Slices padded tensors to `[:L_act]` during TTO, reads real `feats["asym_id"][0, :L_act]`,
    and verifies both total Pairformer call count and exact firing recycle index.
    """
    steering_cfg.validate()
    pf_orig = _unwrap_boltz2_pairformer(model)
    orig_pf_call = pf_orig.forward
    state: dict[str, Any] = {
        "calls": 0,
        "fired": False,
        "fired_at": None,
        "was_noop": False,
        "L_act": None,
        "tto_metrics": {},
    }

    def _wrapped_pf(
        s: torch.Tensor,
        z: torch.Tensor,
        mask: torch.Tensor,
        pair_mask: torch.Tensor,
        use_kernels: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cur = state["calls"]
        state["calls"] += 1
        if cur == int(recycling_steps):
            L_act = int(mask[0].sum().item())
            state["L_act"] = L_act
            with torch.inference_mode(False):
                target_dict, is_noop = load_edit_json(edit_json_path, L_act, z.device)
            if is_noop:
                state["was_noop"] = True
            else:
                state["fired"] = True
                state["fired_at"] = cur
                pf_orig.forward = orig_pf_call
                try:
                    asym_t = (
                        feats["asym_id"][0, :L_act].to(z.device)
                        if "asym_id" in feats
                        else torch.zeros((L_act,), device=z.device, dtype=torch.long)
                    )
                    is_padded = L_act != int(z.shape[1])
                    s_work = s[:, :L_act, :].detach().clone() if is_padded else s.detach().clone()
                    z_work = z[:, :L_act, :L_act, :].detach().clone() if is_padded else z.detach().clone()
                    m_work = mask[:, :L_act].detach().clone() if is_padded else mask.detach().clone()
                    pm_work = pair_mask[:, :L_act, :L_act].detach().clone() if is_padded else pair_mask.detach().clone()
                    bpc = 1 if L_act >= 750 else (2 if L_act >= 550 else 4)

                    def _fwd_ctx():
                        if z_work.is_cuda:
                            return torch.amp.autocast("cuda", dtype=torch.bfloat16)
                        return contextlib.nullcontext()

                    def _fwd_logits(z_in: torch.Tensor) -> torch.Tensor:
                        _, z_tr = pairformer_ckpt_forward(
                            pf_orig,
                            s_work,
                            z_in,
                            mask=m_work,
                            pair_mask=pm_work,
                            use_kernels=False,
                            blocks_per_ckpt=bpc,
                        )
                        return model.distogram_module(z_tr)

                    adapter, tto_m = run_block_lowrank_tto(
                        z_pre=z_work,
                        target_dict=target_dict,
                        asym_id=asym_t,
                        forward_distogram_logits=_fwd_logits,
                        steering_cfg=steering_cfg,
                        forward_context=_fwd_ctx,
                    )
                    state["tto_metrics"] = tto_m
                    with torch.no_grad(), _fwd_ctx():
                        z_fin = adapter(z_work)
                        sf, zf = orig_pf_call(
                            s_work,
                            z_fin,
                            mask=m_work,
                            pair_mask=pm_work,
                            use_kernels=use_kernels,
                        )
                    del adapter
                    if is_padded:
                        s_out, z_out = s.clone(), z.clone()
                        s_out[:, :L_act, :] = sf.to(dtype=s_out.dtype)
                        z_out[:, :L_act, :L_act, :] = zf.to(dtype=z_out.dtype)
                        return s_out, z_out
                    return sf.to(dtype=s.dtype), zf.to(dtype=z.dtype)
                finally:
                    pf_orig.forward = _wrapped_pf
        return orig_pf_call(s, z, mask=mask, pair_mask=pair_mask, use_kernels=use_kernels)

    pf_orig.forward = _wrapped_pf
    try:
        yield state
        if getattr(model, "run_trunk_and_structure", True):
            expected_calls = int(recycling_steps) + 1
            if state["calls"] != expected_calls:
                raise RuntimeError(
                    f"[boltz2] pairformer calls={state['calls']} != expected {expected_calls}"
                )
            if (not state["was_noop"]) and (
                not state["fired"] or state["fired_at"] != int(recycling_steps)
            ):
                raise RuntimeError(
                    f"[boltz2] TTO did not fire on final recycle {recycling_steps} "
                    f"(fired={state['fired']}, fired_at={state['fired_at']})"
                )
    finally:
        pf_orig.forward = orig_pf_call


def build_boltz2_token_map(
    struct_v2: Any,
    batch_cpu: dict[str, Any],
    target_spec: TargetSpec,
) -> list[TokenInfo]:
    """Build authoritative `list[TokenInfo]` from Boltz-2 `StructureV2` and batch tensors."""
    t_mask = batch_cpu["token_pad_mask"][0].bool().cpu().numpy()
    L = int(t_mask.sum())
    asym_vec = batch_cpu["asym_id"][0][t_mask].cpu().numpy().astype(np.int32)
    mol_vec = batch_cpu["mol_type"][0][t_mask].cpu().numpy().astype(np.int32)
    chain_types = chain_entity_type_map(target_spec)

    if (
        hasattr(struct_v2, "chains")
        and hasattr(struct_v2, "residues")
        and hasattr(struct_v2, "atoms")
        and "token_to_center_atom" in batch_cpu
    ):
        chains_tbl = struct_v2.chains
        residues_tbl = struct_v2.residues
        atoms_tbl = struct_v2.atoms
        n_atoms = len(atoms_tbl)
        atom_to_chain = np.full((n_atoms,), -1, dtype=np.int32)
        for c_row_idx, ch in enumerate(chains_tbl):
            a0 = int(ch["atom_idx"])
            a1 = min(n_atoms, a0 + int(ch["atom_num"]))
            atom_to_chain[a0:a1] = c_row_idx
        atom_to_res = np.full((n_atoms,), -1, dtype=np.int32)
        for r_row_idx, res in enumerate(residues_tbl):
            a0 = int(res["atom_idx"])
            a1 = min(n_atoms, a0 + int(res["atom_num"]))
            atom_to_res[a0:a1] = r_row_idx

        t2c = batch_cpu["token_to_center_atom"][0][t_mask].float().cpu().numpy()
        seq_counters: dict[int, int] = {}
        out: list[TokenInfo] = []
        for tok_i in range(L):
            aid = int(asym_vec[tok_i])
            mt = int(mol_vec[tok_i])
            center_idx = int(np.argmax(t2c[tok_i])) if t2c.shape[1] > 0 else -1
            if 0 <= center_idx < n_atoms and atom_to_chain[center_idx] >= 0:
                ch_row = chains_tbl[int(atom_to_chain[center_idx])]
                cid_s = str(ch_row["name"]).strip()
                res_row = residues_tbl[int(atom_to_res[center_idx])]
                rname = str(res_row["name"]).strip().upper()
                is_std = bool(res_row["is_standard"])
                aname = str(atoms_tbl[center_idx]["name"]).strip()
                n_res_atoms = int(res_row["atom_num"])
            else:
                cid_s = str(aid)
                rname = "UNK"
                is_std = True
                aname = None
                n_res_atoms = 1

            etype: EntityType = chain_types.get(cid_s, _BOLTZ2_MOL_TYPE_MAP.get(mt, "ligand"))
            is_prot = etype in ("protein", "modified_protein")
            is_mod = etype == "modified_protein"
            if is_prot and (not is_std):
                etype = "modified_protein"
                is_mod = True
            elif etype == "ligand" and n_res_atoms == 1 and rname in ION_RES3:
                etype = "ion"
            if etype in ("protein", "modified_protein", "dna", "rna"):
                seq_counters[aid] = seq_counters.get(aid, 0) + 1
                seq_idx: int | None = seq_counters[aid]
            else:
                seq_idx = None
            out.append(
                TokenInfo(
                    global_index=tok_i,
                    asym_id=aid,
                    chain_id=cid_s,
                    entity_type=etype,
                    seq_index=seq_idx,
                    res_name=rname,
                    atom_name=aname,
                    is_protein=is_prot,
                    is_modified=is_mod,
                )
            )
        return out

    # Fallback when called with minimal structure objects
    import biotite.structure.io.pdbx as pdbx
    from boltz.data.write.mmcif import to_mmcif

    cif_str = to_mmcif(struct_v2, plddts=None, boltz2=True)
    with tempfile.NamedTemporaryFile("w", suffix=".cif", delete=False) as tf:
        tf.write(cif_str)
        tmp_p = Path(tf.name)
    try:
        arr = pdbx.get_structure(pdbx.CIFFile.read(str(tmp_p)), model=1)
        if hasattr(arr, "stack_depth"):
            arr = arr[0]
    finally:
        tmp_p.unlink(missing_ok=True)
    return build_token_map_from_atom_array(
        arr,
        asym_id_per_token=asym_vec,
        mol_type_per_token=mol_vec,
        mol_type_map=_BOLTZ2_MOL_TYPE_MAP,
        expected_L=L,
        chain_types=chain_types,
    )


class Boltz2Runner(BackboneRunner):
    """Frozen Boltz-2 backbone runner (`boltz2_conf.ckpt`, `Boltz2InferenceDataModule`)."""

    name = "boltz2"

    def __init__(
        self,
        cache_dir: str | Path,
        *,
        checkpoint: str | Path | None = None,
        device: torch.device | str | None = None,
        use_msa: bool = True,
    ) -> None:
        self.cache_dir = Path(cache_dir).expanduser()
        self.checkpoint = (
            Path(checkpoint).expanduser()
            if checkpoint is not None
            else (self.cache_dir / "boltz2_conf.ckpt")
        )
        self.device = torch.device(device) if device is not None else default_device()
        self.use_msa = bool(use_msa)
        self._bin_edges, self._bin_centers = boltz2_distogram_bins()
        self._model = self._load_model()

    @property
    def bin_edges(self) -> np.ndarray:
        return self._bin_edges.copy()

    @property
    def bin_centers(self) -> np.ndarray:
        return self._bin_centers.copy()

    def default_num_recycles(self, target_spec: TargetSpec) -> int:
        return 0 if target_spec.is_single_protein else 19

    def _load_model(self) -> nn.Module:
        from boltz.main import (
            Boltz2DiffusionParams,
            BoltzSteeringParams,
            MSAModuleArgs,
            PairformerArgsV2,
        )
        from boltz.model.models.boltz2 import Boltz2

        ckpt = (
            Path(self.checkpoint)
            if self.checkpoint is not None
            else (self.cache_dir / "boltz2_conf.ckpt")
        )
        if not ckpt.is_file():
            raise FileNotFoundError(f"Boltz-2 checkpoint not found: {ckpt}")
        predict_args = {
            "recycling_steps": 0,
            "sampling_steps": 200,
            "diffusion_samples": 1,
            "max_parallel_samples": 1,
            "write_confidence_summary": True,
            "write_full_pae": False,
            "write_full_pde": False,
        }
        steering_args = BoltzSteeringParams()
        steering_args.fk_steering = False
        steering_args.physical_guidance_update = False
        steering_args.contact_guidance_update = False
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r"The loaded checkpoint was produced with Lightning.*",
                category=UserWarning,
            )
            model = Boltz2.load_from_checkpoint(
                str(ckpt),
                strict=True,
                weights_only=False,
                predict_args=predict_args,
                map_location="cpu",
                diffusion_process_args=asdict(Boltz2DiffusionParams()),
                ema=False,
                use_kernels=False,
                pairformer_args=asdict(PairformerArgsV2()),
                msa_args=asdict(MSAModuleArgs()),
                steering_args=asdict(steering_args),
            )
        model = model.to(self.device).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        return model

    def _featurize(
        self, target_spec: TargetSpec, work_dir: Path
    ) -> tuple[dict[str, Any], Path]:
        from boltz.data.module.inferencev2 import Boltz2InferenceDataModule
        from boltz.data.types import Manifest
        from boltz.main import check_inputs, process_inputs

        msa_tmp = work_dir / "msas"
        yaml_path = write_boltz2_yaml(
            target_spec,
            work_dir / f"{target_spec.target_id}.yaml",
            msa_tmp,
            use_msa=self.use_msa,
        )
        proc_dir = work_dir / "boltz_proc"
        proc_dir.mkdir(parents=True, exist_ok=True)
        try:
            from rdkit import RDLogger

            RDLogger.DisableLog("rdApp.info")
        except Exception:
            pass
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                data = check_inputs(yaml_path)
                process_inputs(
                    data=data,
                    out_dir=proc_dir,
                    ccd_path=self.cache_dir / "ccd.pkl",
                    mol_dir=self.cache_dir / "mols",
                    use_msa_server=False,
                    msa_server_url="",
                    msa_pairing_strategy="greedy",
                    boltz2=True,
                    preprocessing_threads=1,
                    max_msa_seqs=8192,
                )
        except Exception:
            captured = buf.getvalue()
            if captured:
                sys.stderr.write(captured)
            raise
        manifest = Manifest.load(proc_dir / "processed" / "manifest.json")
        dm = Boltz2InferenceDataModule(
            manifest=manifest,
            target_dir=proc_dir / "processed" / "structures",
            msa_dir=proc_dir / "processed" / "msa",
            mol_dir=self.cache_dir / "mols",
            num_workers=0,
            constraints_dir=proc_dir / "processed" / "constraints",
            template_dir=proc_dir / "processed" / "templates",
            extra_mols_dir=proc_dir / "processed" / "mols",
            override_method=None,
        )
        dm.setup("predict")
        batch = next(iter(dm.predict_dataloader()))
        return batch, proc_dir / "processed" / "structures"

    @staticmethod
    def _write_cifs(
        batch_cpu: dict[str, Any],
        structures_dir: Path,
        coords: torch.Tensor,
        plddt_all: torch.Tensor | None,
        out_dir: Path,
        names: list[str],
    ) -> tuple[list[Path], Any]:
        from boltz.data.types import StructureV2
        from boltz.data.write.mmcif import to_mmcif

        record = batch_cpu["record"][0]
        struct_orig = StructureV2.load(structures_dir / f"{record.id}.npz")
        atom_pad_mask = batch_cpu["atom_pad_mask"][0].bool().cpu().numpy()
        coords_np = coords.detach().float().cpu().numpy()
        if coords_np.ndim == 4:
            coords_np = coords_np[0]
        out_dir.mkdir(parents=True, exist_ok=True)
        paths: list[Path] = []
        for s_idx, fname in enumerate(names):
            st = copy.deepcopy(struct_orig)
            valid_coords = coords_np[s_idx][atom_pad_mask]
            st.atoms["coords"] = valid_coords[: len(st.atoms)]
            st.atoms["is_present"] = True
            st.residues["is_present"] = True
            plddt_s = None
            if plddt_all is not None and plddt_all.shape[0] > s_idx:
                pl_np = plddt_all[s_idx].detach().float().cpu().numpy().reshape(-1)
                if pl_np.shape[0] == atom_pad_mask.shape[0]:
                    plddt_s = torch.from_numpy(pl_np[atom_pad_mask][: len(st.atoms)])
            cif_path = out_dir / fname
            cif_path.write_text(to_mmcif(st, plddts=plddt_s, boltz2=True), encoding="utf-8")
            paths.append(cif_path)
        return paths, struct_orig

    @staticmethod
    def _ranking_scores(out: dict[str, Any], n_samples: int) -> list[float]:
        for key in ("confidence_score", "ptm", "complex_plddt"):
            val = out.get(key)
            if val is not None:
                arr = val.detach().float().cpu().reshape(-1).tolist()
                if len(arr) >= n_samples:
                    return [float(x) for x in arr[:n_samples]]
        return [0.0] * n_samples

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
        n_samples = int(num_samples)
        if n_samples < 1:
            raise ValueError(f"num_samples must be >= 1, got {num_samples}")
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        eff_recycles = (
            int(num_recycles)
            if num_recycles is not None
            else self.default_num_recycles(target_spec)
        )
        t0 = time.time()
        work_tmp = Path(tempfile.mkdtemp(prefix=f"tf_b2_base_{target_spec.target_id}_"))
        try:
            batch_cpu, structures_dir = self._featurize(target_spec, work_tmp)
            seed_everything(seed)
            batch_dev = to_device(copy.deepcopy(batch_cpu), self.device)
            amp_ctx = (
                torch.amp.autocast("cuda", dtype=torch.bfloat16)
                if self.device.type == "cuda"
                else contextlib.nullcontext()
            )
            with torch.no_grad(), amp_ctx:
                out = self._model(
                    batch_dev,
                    recycling_steps=eff_recycles,
                    num_sampling_steps=int(num_sampling_steps),
                    diffusion_samples=n_samples,
                    max_parallel_samples=min(5, n_samples),
                )

            coords = out["sample_atom_coords"]
            scores = self._ranking_scores(out, n_samples)
            best_idx = max(range(n_samples), key=lambda i: float(scores[i]))
            sample_names = [f"sample_{i}.cif" for i in range(n_samples)]
            cif_paths, struct_orig = self._write_cifs(
                batch_cpu,
                structures_dir,
                coords,
                out.get("plddt"),
                out_dir,
                sample_names,
            )
            cif_path = out_dir / "b0_sample_0.cif"
            shutil.copy2(cif_paths[best_idx], cif_path)

            t_mask_t = batch_cpu["token_pad_mask"][0].bool().cpu()
            tm_np = t_mask_t.numpy()
            raw_d = out["pdistogram"]
            logits_full = (
                (raw_d[0, :, :, 0, :] if raw_d.ndim == 5 else raw_d[0])
                .detach()
                .float()
                .cpu()
                .numpy()
            )
            logits_act = logits_full[np.ix_(tm_np, tm_np)]
            di0_arrays = compute_distogram_lite_from_logits(
                logits_act, self._bin_edges, self._bin_centers
            )

            token_map = build_boltz2_token_map(struct_orig, batch_cpu, target_spec)
            asym_id = np.asarray([t.asym_id for t in token_map], dtype=np.int32)
            coords_b = (
                coords[best_idx].detach().float().cpu().numpy()
                if coords.ndim == 3
                else coords[0, best_idx].detach().float().cpu().numpy()
            )
            t2c = batch_cpu["token_to_center_atom"][0][t_mask_t].float().cpu().numpy()
            t2r = batch_cpu["token_to_rep_atom"][0][t_mask_t].float().cpu().numpy()
            tok_plddt = None
            atom_plddt = None
            if out.get("plddt") is not None:
                pr = out["plddt"][best_idx].detach().float().cpu().numpy().reshape(-1)
                if pr.shape[0] == batch_cpu["token_pad_mask"].shape[1]:
                    tok_plddt = pr[tm_np]
                else:
                    atom_plddt = pr

            x0_arrays = extract_x0_from_token_map(
                None,
                coords_b,
                atom_plddt,
                token_map,
                token_to_center_atom=t2c,
                token_to_rep_atom=t2r,
                token_plddt=tok_plddt,
            )
            elapsed = round(time.time() - t0, 3)
            write_confidence_json(
                out_dir,
                target_id=target_spec.target_id,
                num_tokens=len(token_map),
                ranking_scores=scores,
                is_noop=False,
                tto_metrics={"is_baseline": True},
                elapsed_s=elapsed,
            )
            cache = BaselineCache(
                cif_path=cif_path,
                x0_arrays=x0_arrays,
                di0_arrays=di0_arrays,
                token_map=token_map,
                asym_id=asym_id,
                ranking_score=float(scores[best_idx]),
            )
            save_baseline_cache(
                out_dir,
                cache,
                {
                    "backbone": self.name,
                    "target_id": target_spec.target_id,
                    "seed": int(seed),
                    "num_recycles": eff_recycles,
                    "num_samples": n_samples,
                    "best_sample_idx": int(best_idx),
                    "ranking_scores": [float(x) for x in scores],
                    "num_sampling_steps": int(num_sampling_steps),
                    "use_msa": self.use_msa,
                    "elapsed_s": elapsed,
                },
            )
            return cache
        finally:
            shutil.rmtree(work_tmp, ignore_errors=True)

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
        steering_cfg.validate()
        t0 = time.time()
        out_dir = Path(out_dir)
        edit_path = Path(edit_json_path)
        n_samples = int(steering_cfg.num_samples)

        if is_noop_edit_file(edit_path) and baseline_cif_path is not None and Path(baseline_cif_path).is_file():
            return copy_baseline_noop(
                out_dir,
                target_spec.target_id,
                Path(baseline_cif_path),
                baseline_ranking_score,
                num_samples=n_samples,
                t0=t0,
            )

        eff_recycles = (
            int(num_recycles)
            if num_recycles is not None
            else (
                int(steering_cfg.num_recycles)
                if steering_cfg.num_recycles is not None
                else self.default_num_recycles(target_spec)
            )
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        work_tmp = Path(tempfile.mkdtemp(prefix=f"tf_b2_steer_{target_spec.target_id}_"))
        try:
            batch_cpu, structures_dir = self._featurize(target_spec, work_tmp)
            seed_everything(seed)
            batch_dev = to_device(copy.deepcopy(batch_cpu), self.device)
            amp_ctx = (
                torch.amp.autocast("cuda", dtype=torch.bfloat16)
                if self.device.type == "cuda"
                else contextlib.nullcontext()
            )
            with boltz2_final_recycle_hook(
                self._model,
                batch_dev,
                edit_path,
                recycling_steps=eff_recycles,
                steering_cfg=steering_cfg,
            ) as steer_state:
                with torch.no_grad(), amp_ctx:
                    out = self._model(
                        batch_dev,
                        recycling_steps=eff_recycles,
                        num_sampling_steps=int(steering_cfg.num_sampling_steps),
                        diffusion_samples=n_samples,
                        max_parallel_samples=min(5, n_samples),
                    )
            coords = out["sample_atom_coords"]
            scores = self._ranking_scores(out, n_samples)
            cif_names = [f"sample_{i}.cif" for i in range(n_samples)]
            cif_paths, _ = self._write_cifs(
                batch_cpu, structures_dir, coords, out.get("plddt"), out_dir, cif_names
            )
            L_act = int(batch_cpu["token_pad_mask"][0].sum().item())
            elapsed = round(time.time() - t0, 3)
            is_noop = bool(steer_state["was_noop"])
            tto_metrics = dict(steer_state["tto_metrics"])
            tto_metrics.setdefault("is_noop", is_noop)
            write_confidence_json(
                out_dir,
                target_id=target_spec.target_id,
                num_tokens=L_act,
                ranking_scores=scores,
                is_noop=is_noop,
                tto_metrics=tto_metrics,
                elapsed_s=elapsed,
            )
            return RolloutOutput(
                cif_paths=cif_paths,
                ranking_scores=scores,
                is_noop=is_noop,
                tto_metrics=tto_metrics,
                elapsed_s=elapsed,
            )
        finally:
            shutil.rmtree(work_tmp, ignore_errors=True)
