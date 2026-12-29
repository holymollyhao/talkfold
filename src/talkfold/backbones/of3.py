"""OpenFold3-preview2 frozen co-folding backbone runner for TalkFold."""

from __future__ import annotations

import contextlib
import json
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from talkfold.backbones.base import (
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
from talkfold.steering.bins import compute_distogram_lite_from_logits, of3_distogram_bins
from talkfold.steering.losses import is_noop_edit_file, load_edit_json, run_block_lowrank_tto
from talkfold.types import SteeringConfig, TargetSpec

_TEMPLATE_KEYS: tuple[str, ...] = (
    "template_pseudo_beta_mask",
    "template_backbone_frame_mask",
    "template_restype",
    "template_distogram",
    "template_unit_vector",
)


def sanitize_query_for_of3(
    target_id: str,
    query_entry: dict[str, Any],
    tmp_dir: Path,
    *,
    use_msa: bool = True,
) -> dict[str, Any]:
    """Normalize an OpenFold3 query entry for InferenceQuerySet & MSA filename parser.

    - Converts ligand `ccd` -> `ccd_codes: [ccd]` (unless `smiles` is present).
    - Normalizes protein MSA filenames to `colabfold_main.a3m` via temp symlink,
      transparently decompressing `.a3m.gz` files.
    - Strips template fields to guarantee templates OFF.
    """
    out = json.loads(json.dumps(query_entry))
    out["use_templates"] = False
    for c_idx, ch in enumerate(out.get("chains", [])):
        ch.pop("template_alignment_file_path", None)
        ch.pop("template_entry_chain_ids", None)
        mtype = str(ch.get("molecule_type", "protein")).lower()
        if mtype == "ligand" and "ccd" in ch:
            ccd = ch.pop("ccd")
            if not ch.get("smiles") and ccd and not ch.get("ccd_codes"):
                ch["ccd_codes"] = [str(ccd)]
        if mtype == "protein":
            if not use_msa:
                ch.pop("main_msa_file_paths", None)
                continue
            msas = ch.get("main_msa_file_paths") or []
            if not msas:
                raise ValueError(
                    f"[{target_id}] protein chain {ch.get('chain_ids')} missing "
                    "'main_msa_file_paths' while use_msa=True"
                )
            new_msas: list[str] = []
            for m_idx, mpath in enumerate(msas):
                link_dir = tmp_dir / f"msa_{target_id}_{c_idx}_{m_idx}"
                mat_p = materialize_a3m(
                    Path(str(mpath)),
                    link_dir,
                    filename="colabfold_main.a3m",
                    use_symlink_if_plain=True,
                )
                new_msas.append(str(mat_p))
            ch["main_msa_file_paths"] = new_msas
    return out


def build_of3_query_from_target(
    target_spec: TargetSpec,
    *,
    use_msa: bool = True,
) -> dict[str, Any]:
    """Convert `TargetSpec` into a raw OpenFold3 query dictionary."""
    chains: list[dict[str, Any]] = []
    for ch in expand_chains(target_spec):
        etype = ch.entity_type
        if etype in ("protein", "modified_protein"):
            entry: dict[str, Any] = {
                "molecule_type": "PROTEIN",
                "chain_ids": [str(ch.chain_id)],
                "sequence": str(ch.sequence or "").strip().upper(),
            }
            if use_msa and ch.msa_path is not None:
                entry["main_msa_file_paths"] = [str(ch.msa_path)]
            chains.append(entry)
        elif etype == "dna":
            chains.append(
                {
                    "molecule_type": "DNA",
                    "chain_ids": [str(ch.chain_id)],
                    "sequence": str(ch.sequence or "").strip().upper(),
                }
            )
        elif etype == "rna":
            chains.append(
                {
                    "molecule_type": "RNA",
                    "chain_ids": [str(ch.chain_id)],
                    "sequence": str(ch.sequence or "").strip().upper(),
                }
            )
        elif etype in ("ligand", "ion", "glycan"):
            lig_entry: dict[str, Any] = {
                "molecule_type": "ligand",
                "chain_ids": [str(ch.chain_id)],
            }
            if ch.smiles:
                lig_entry["smiles"] = str(ch.smiles)
            elif ch.ccd:
                lig_entry["ccd"] = str(ch.ccd)
            else:
                raise ValueError(
                    f"[{target_spec.target_id}] {etype} chain {ch.chain_id} needs smiles or ccd"
                )
            chains.append(lig_entry)
        else:
            raise ValueError(f"Unsupported entity_type={etype!r} for chain {ch.chain_id}")
    return {
        "chains": chains,
        "use_msas": bool(use_msa),
        "use_main_msas": bool(use_msa),
        "use_paired_msas": False,
        "use_templates": False,
    }


def zero_templates_in_batch(batch: dict[str, Any]) -> bool:
    """Zero out all template tensors in-place to enforce templates OFF."""
    zeroed = False
    for key in _TEMPLATE_KEYS:
        val = batch.get(key)
        if torch.is_tensor(val):
            batch[key] = torch.zeros_like(val)
            zeroed = True
    return zeroed


def _unsqueeze_batch_for_diffusion(batch: dict[str, Any]) -> dict[str, Any]:
    from openfold3.core.utils.tensor_utils import tensor_tree_map

    b = dict(batch)
    ref_space_uid_to_perm = b.pop("ref_space_uid_to_perm", None)
    loss_weights = b.pop("loss_weights", None)
    atom_array = b.pop("atom_array", None)
    b = tensor_tree_map(
        lambda t: t.unsqueeze(1) if isinstance(t, torch.Tensor) and t.dim() > 0 else t,
        b,
    )
    if ref_space_uid_to_perm is not None:
        b["ref_space_uid_to_perm"] = ref_space_uid_to_perm
    if loss_weights is not None:
        b["loss_weights"] = loss_weights
    if atom_array is not None:
        b["atom_array"] = atom_array
    return b


def _extract_of3_sample_scores(conf: Any, n_samples: int) -> list[float]:
    scores: list[float] = []
    for s in range(n_samples):
        rec: dict[str, float] = {}
        if isinstance(conf, dict):
            for key in ("ranking_score", "ptm", "iptm", "complex_plddt", "plddt"):
                v = conf.get(key)
                if v is None or not torch.is_tensor(v):
                    continue
                t = v.detach().cpu().float()
                if t.ndim >= 2 and t.shape[1] > s:
                    rec[key] = float(t[0, s].mean().item())
                elif t.ndim == 1 and t.shape[0] > s:
                    rec[key] = float(t[s].item())
                else:
                    rec[key] = float(t.mean().item())
        if "ranking_score" in rec:
            scores.append(rec["ranking_score"])
        else:
            ptm = rec.get("ptm", 0.0)
            iptm = rec.get("iptm", ptm)
            scores.append(0.8 * iptm + 0.2 * ptm)
    return scores


class OpenFold3Runner(BackboneRunner):
    """Frozen OpenFold3-preview2 backbone runner with final-recycle-only TalkFold TTO."""

    name = "of3"

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        device: torch.device | str | None = None,
        use_msa: bool = True,
    ) -> None:
        self.checkpoint = Path(checkpoint).expanduser()
        if not self.checkpoint.is_file():
            raise FileNotFoundError(f"OpenFold3 checkpoint not found: {self.checkpoint}")
        self.device = torch.device(device) if device is not None else default_device()
        self.use_msa = bool(use_msa)
        self._bin_edges, self._bin_centers = of3_distogram_bins()
        self._model = self._load_model()

    @property
    def bin_edges(self) -> np.ndarray:
        return self._bin_edges.copy()

    @property
    def bin_centers(self) -> np.ndarray:
        return self._bin_centers.copy()

    def default_num_recycles(self, target_spec: TargetSpec) -> int:
        # 0 recycles => R=1 for single-chain switching; 10 for multi-chain/ligand complex
        return 0 if target_spec.is_single_protein else 10

    def _load_model(self) -> nn.Module:
        from confornet.core.of3 import load_model

        model = load_model(str(self.checkpoint), device=str(self.device))
        model.eval()
        if hasattr(model, "config") and hasattr(model.config, "settings"):
            model.config.settings.memory.eval.chunk_size = None
        if hasattr(model, "pairformer_stack"):
            model.pairformer_stack.blocks_per_ckpt = 1
        for p in model.parameters():
            p.requires_grad_(False)
        return model

    def _build_batch(
        self, target_spec: TargetSpec, tmp_dir: Path
    ) -> tuple[dict[str, Any], Any]:
        from openfold3.core.data.framework.data_module import DataModule, DataModuleConfig
        from openfold3.core.data.pipelines.preprocessing.template import TemplatePreprocessorSettings
        from openfold3.projects.of3_all_atom.config.dataset_config_components import (
            MSASettings,
            TemplateSettings,
        )
        from openfold3.projects.of3_all_atom.config.dataset_configs import (
            InferenceDatasetSpec,
            InferenceJobConfig,
        )
        from openfold3.projects.of3_all_atom.config.inference_query_format import InferenceQuerySet

        raw_q = build_of3_query_from_target(target_spec, use_msa=self.use_msa)
        clean_q = sanitize_query_for_of3(
            target_spec.target_id, raw_q, tmp_dir, use_msa=self.use_msa
        )
        tmp_dir.mkdir(parents=True, exist_ok=True)
        qjson = tmp_dir / f"q_{target_spec.target_id}.json"
        qjson.write_text(
            json.dumps({"seeds": [42], "queries": {target_spec.target_id: clean_q}}),
            encoding="utf-8",
        )
        query_set = InferenceQuerySet.from_json(qjson)
        cfg = InferenceJobConfig(
            query_set=query_set,
            seeds=[42],
            msa=MSASettings(),
            template=TemplateSettings(take_top_k=False),
            template_preprocessor_settings=TemplatePreprocessorSettings(mode="predict"),
        )
        dm = DataModule(
            DataModuleConfig(
                datasets=[InferenceDatasetSpec(config=cfg)],
                batch_size=1,
                num_workers=0,
            )
        )
        dm.setup()
        for batch in dm.predict_dataloader():
            qjson.unlink(missing_ok=True)
            zero_templates_in_batch(batch)
            atom_array = batch["atom_array"][0] if isinstance(batch["atom_array"], list) else batch["atom_array"]
            return batch, atom_array
        raise RuntimeError(f"OpenFold3 DataModule yielded 0 batches for {target_spec.target_id}")

    def _compute_pre_pairformer(
        self, batch_dev: dict[str, Any], num_recycles: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        from confornet.core.trunk import _run_cycle, _run_pre_pairformer

        num_cycles = int(num_recycles) + 1
        mem = self._model._get_mode_mem_settings()
        amp_ctx = (
            torch.amp.autocast("cuda", dtype=torch.bfloat16)
            if self.device.type == "cuda"
            else contextlib.nullcontext()
        )
        with torch.no_grad(), amp_ctx:
            s_input, s_init, z_init = self._model.input_embedder(
                batch=batch_dev, inplace_safe=False, use_high_precision_attention=True
            )
            token_mask = batch_dev["token_mask"]
            pair_mask = token_mask[..., None] * token_mask[..., None, :]
            s = torch.zeros_like(s_init)
            z = torch.zeros_like(z_init)
            for _ in range(max(0, num_cycles - 1)):
                s, z = _run_cycle(
                    self._model, batch_dev, s_input, s_init, z_init, s, z, token_mask, pair_mask, mem
                )
            s_pre, z_pre = _run_pre_pairformer(
                self._model, batch_dev, s_input, s_init, z_init, s, z, pair_mask, mem
            )
        return s_input.detach(), s_pre.detach(), z_pre.detach(), token_mask.detach(), pair_mask.detach()

    def _run_pairformer(
        self,
        s_pre: torch.Tensor,
        z_pre: torch.Tensor,
        token_mask: torch.Tensor,
        pair_mask: torch.Tensor,
        *,
        use_bf16: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mem = self._model._get_mode_mem_settings()
        amp_ctx = (
            torch.amp.autocast("cuda", dtype=torch.bfloat16)
            if (use_bf16 and s_pre.is_cuda)
            else contextlib.nullcontext()
        )
        with amp_ctx:
            return self._model.pairformer_stack(
                s=s_pre,
                z=z_pre,
                single_mask=token_mask.to(dtype=z_pre.dtype),
                pair_mask=pair_mask.to(dtype=s_pre.dtype),
                chunk_size=mem.chunk_size,
                use_deepspeed_evo_attention=False,
                use_cueq_triangle_kernels=mem.use_cueq_triangle_kernels,
                use_lma=mem.use_lma,
                inplace_safe=False,
                _mask_trans=True,
            )

    def _rollout_and_conf(
        self,
        batch_dev: dict[str, Any],
        atom_array: Any,
        s_input: torch.Tensor,
        s_tr: torch.Tensor,
        z_tr: torch.Tensor,
        *,
        num_samples: int,
        num_steps: int,
    ) -> tuple[torch.Tensor, Any, list[float]]:
        from confornet.core.diffusion import create_noise_schedule
        from confornet.core.trunk import _compute_confidence_scores

        noise_cfg = self._model.config.architecture.noise_schedule
        noise_schedule = create_noise_schedule(
            no_rollout_steps=int(num_steps),
            sigma_data=noise_cfg.sigma_data,
            s_max=noise_cfg.s_max,
            s_min=noise_cfg.s_min,
            p=noise_cfg.p,
            dtype=torch.float32,
            device=self.device,
        )
        batch_u = _unsqueeze_batch_for_diffusion(batch_dev)
        batch_u["atom_array"] = [atom_array]
        with torch.no_grad():
            xl = self._model.sample_diffusion(
                batch=batch_u,
                si_input=s_input.unsqueeze(1),
                si_trunk=s_tr.unsqueeze(1),
                zij_trunk=z_tr.unsqueeze(1),
                noise_schedule=noise_schedule,
                no_rollout_samples=int(num_samples),
            )
            conf = _compute_confidence_scores(
                model=self._model,
                batch=batch_u,
                atom_xyz=xl,
                si_trunk=s_tr.unsqueeze(1),
                zij_trunk=z_tr.unsqueeze(1),
                si_input=s_input.unsqueeze(1),
            )
        return xl, conf, _extract_of3_sample_scores(conf, int(num_samples))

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
        from confornet.utils.io import write_cif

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
        tmp_dir = Path(tempfile.mkdtemp(prefix=f"tf_of3_base_{target_spec.target_id}_"))
        try:
            seed_everything(seed)
            raw_batch, atom_array = self._build_batch(target_spec, tmp_dir)
            batch_dev = to_device(raw_batch, self.device)
            s_input, s_pre, z_pre, token_mask, pair_mask = self._compute_pre_pairformer(
                batch_dev, eff_recycles
            )
            with torch.no_grad():
                s_tr, z_tr = self._run_pairformer(
                    s_pre, z_pre, token_mask, pair_mask, use_bf16=True
                )
                logits = (
                    self._model.aux_heads.distogram(z=z_tr.float())[0]
                    .detach()
                    .float()
                    .cpu()
                    .numpy()
                )
            L = int(logits.shape[0])
            di0_arrays = compute_distogram_lite_from_logits(
                logits, self._bin_edges, self._bin_centers
            )
            xl, conf, scores = self._rollout_and_conf(
                batch_dev,
                atom_array,
                s_input,
                s_tr,
                z_tr,
                num_samples=n_samples,
                num_steps=int(num_sampling_steps),
            )
            best_idx = max(range(n_samples), key=lambda i: float(scores[i]))
            best_coords = None
            best_plddt = None
            sample_paths: list[Path] = []
            for s_idx in range(n_samples):
                coords_s = xl[0, s_idx].detach().cpu().float().numpy()
                plddt_s = None
                if isinstance(conf, dict) and "plddt" in conf:
                    pa = conf["plddt"][0, s_idx].detach().cpu().float().numpy().reshape(-1)
                    if len(pa) == len(atom_array):
                        plddt_s = pa
                sp = out_dir / f"sample_{s_idx}.cif"
                write_cif(atom_array, coords_s, sp, plddt=plddt_s)
                sample_paths.append(sp)
                if s_idx == best_idx:
                    best_coords = coords_s
                    best_plddt = plddt_s
            cif_path = out_dir / "b0_sample_0.cif"
            shutil.copy2(sample_paths[best_idx], cif_path)
            assert best_coords is not None

            if "asym_id" not in batch_dev:
                raise KeyError(f"[{target_spec.target_id}] OF3 batch missing authoritative 'asym_id'")
            asym_np = batch_dev["asym_id"][0, :L].detach().cpu().numpy().astype(np.int32)
            token_map = build_token_map_from_atom_array(
                atom_array,
                asym_id_per_token=asym_np,
                expected_L=L,
                chain_types=chain_entity_type_map(target_spec),
            )
            x0_arrays = extract_x0_from_token_map(atom_array, best_coords, best_plddt, token_map)
            elapsed = round(time.time() - t0, 3)
            write_confidence_json(
                out_dir,
                target_id=target_spec.target_id,
                num_tokens=L,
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
                asym_id=asym_np,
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
            shutil.rmtree(tmp_dir, ignore_errors=True)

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
        from confornet.utils.io import write_cif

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
        tmp_dir = Path(tempfile.mkdtemp(prefix=f"tf_of3_steer_{target_spec.target_id}_"))
        try:
            seed_everything(seed)
            raw_batch, atom_array = self._build_batch(target_spec, tmp_dir)
            batch_dev = to_device(raw_batch, self.device)
            s_input, s_pre, z_pre, token_mask, pair_mask = self._compute_pre_pairformer(
                batch_dev, eff_recycles
            )
            L = int(z_pre.shape[1])
            if "asym_id" not in batch_dev:
                raise KeyError(f"[{target_spec.target_id}] OF3 batch missing authoritative 'asym_id'")
            asym_t = batch_dev["asym_id"][0, :L].long().to(self.device)
            target_dict, is_noop = load_edit_json(edit_path, L, self.device)

            tto_metrics: dict[str, Any] = {"is_noop": is_noop, "best_loss": 0.0}
            if not is_noop and steering_cfg.steps > 0:
                if hasattr(self._model, "config") and hasattr(self._model.config, "settings"):
                    self._model.config.settings.memory.eval.chunk_size = 128 if L >= 600 else None

                def _fwd_logits(z_in: torch.Tensor) -> torch.Tensor:
                    _, z_tr_step = self._run_pairformer(
                        s_pre, z_in, token_mask, pair_mask, use_bf16=True
                    )
                    return self._model.aux_heads.distogram(z=z_tr_step.float())[0]

                adapter, tto_metrics = run_block_lowrank_tto(
                    z_pre=z_pre,
                    target_dict=target_dict,
                    asym_id=asym_t,
                    forward_distogram_logits=_fwd_logits,
                    steering_cfg=steering_cfg,
                )
                with torch.no_grad():
                    z_pre = adapter(z_pre)
                del adapter
                if hasattr(self._model, "config") and hasattr(self._model.config, "settings"):
                    self._model.config.settings.memory.eval.chunk_size = 128 if L >= 700 else None

            with torch.no_grad():
                s_tr, z_tr = self._run_pairformer(
                    s_pre, z_pre, token_mask, pair_mask, use_bf16=True
                )
            xl, conf, scores = self._rollout_and_conf(
                batch_dev,
                atom_array,
                s_input,
                s_tr,
                z_tr,
                num_samples=n_samples,
                num_steps=int(steering_cfg.num_sampling_steps),
            )
            cif_paths: list[Path] = []
            for s_idx in range(n_samples):
                coords = xl[0, s_idx].detach().cpu().float().numpy()
                atom_plddt = None
                if isinstance(conf, dict) and "plddt" in conf:
                    pa = conf["plddt"][0, s_idx].detach().cpu().float().numpy().reshape(-1)
                    if len(pa) == len(atom_array):
                        atom_plddt = pa
                cif_p = out_dir / f"sample_{s_idx}.cif"
                write_cif(atom_array, coords, cif_p, plddt=atom_plddt)
                cif_paths.append(cif_p)

            elapsed = round(time.time() - t0, 3)
            write_confidence_json(
                out_dir,
                target_id=target_spec.target_id,
                num_tokens=L,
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
            shutil.rmtree(tmp_dir, ignore_errors=True)
