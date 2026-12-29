"""Protenix-v2 and OpenDDE v2 frozen co-folding backbone runner for TalkFold."""

from __future__ import annotations

import contextlib
import copy
import json
import os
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
    build_protenix_family_input_json,
    build_token_map_from_atom_array,
    chain_entity_type_map,
    copy_baseline_noop,
    default_device,
    extract_x0_from_token_map,
    save_baseline_cache,
    seed_everything,
    to_device,
    write_confidence_json,
)
from talkfold.steering.bins import compute_distogram_lite_from_logits, of3_distogram_bins
from talkfold.steering.losses import is_noop_edit_file, load_edit_json, run_block_lowrank_tto
from talkfold.types import SteeringConfig, TargetSpec


def _deep_update(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = copy.deepcopy(value)
    return base


def extract_protenix_summary_scores(
    summary_confidence: Any,
    n_samples: int,
) -> list[float]:
    """Extract strictly validated per-sample ranking scores from Protenix/OpenDDE summaries."""
    if not isinstance(summary_confidence, list) or len(summary_confidence) < n_samples:
        got = len(summary_confidence) if isinstance(summary_confidence, list) else type(summary_confidence).__name__
        raise RuntimeError(
            f"Expected summary_confidence list of length >= {n_samples}, got {got}"
        )
    out: list[float] = []
    for s_idx, item in enumerate(summary_confidence[:n_samples]):
        if not isinstance(item, dict):
            raise RuntimeError(
                f"summary_confidence[{s_idx}] must be a dict, got {type(item).__name__}"
            )
        val = item.get("ranking_score", item.get("ptm"))
        if val is None:
            raise RuntimeError(
                f"summary_confidence[{s_idx}] missing both 'ranking_score' and 'ptm'"
            )
        if torch.is_tensor(val):
            val = float(val.detach().cpu().item())
        fval = float(val)
        if not np.isfinite(fval):
            raise RuntimeError(f"Non-finite ranking score at sample {s_idx}: {fval}")
        out.append(fval)
    return out


def compute_protenix_summary_confidence(
    model: nn.Module,
    sample_confidence_mod: Any,
    feat_dev: dict[str, Any],
    z_trunk: torch.Tensor,
    coords: torch.Tensor,
    pae: torch.Tensor,
    plddt_logits: torch.Tensor,
    pde: torch.Tensor,
    *,
    n_cycles: int,
    n_samples: int,
) -> list[float]:
    """Invoke native `compute_full_data_and_summary` with exact Protenix-v2 signature."""
    if "is_ligand" not in feat_dev:
        raise RuntimeError("Protenix feature dict missing required 'is_ligand' for atom_is_polymer")
    contact_probs = sample_confidence_mod.compute_contact_prob(
        distogram_logits=model.distogram_head(z_trunk),
        **sample_confidence_mod.get_bin_params(model.configs.loss.distogram),
    )
    summary_list, _full_data = sample_confidence_mod.compute_full_data_and_summary(
        configs=model.configs,
        pae_logits=pae,
        plddt_logits=plddt_logits,
        pde_logits=pde,
        contact_probs=contact_probs,
        token_asym_id=feat_dev["asym_id"],
        token_has_frame=feat_dev["has_frame"],
        atom_coordinate=coords,
        atom_to_token_idx=feat_dev["atom_to_token_idx"],
        atom_is_polymer=1 - feat_dev["is_ligand"],
        N_recycle=int(n_cycles),
        interested_atom_mask=None,
        return_full_data=False,
        mol_id=None,
        elements_one_hot=None,
    )
    return extract_protenix_summary_scores(summary_list, int(n_samples))


def save_biotite_cifs(
    atom_array: Any,
    coords: torch.Tensor,
    target_id: str,
    out_dir: Path,
    names: list[str],
    plddt_atom: torch.Tensor | None = None,
) -> list[Path]:
    """Write `[N_sample, N_atom, 3]` coordinates to mmCIF files using Biotite."""
    import biotite.structure.io.pdbx as pdbx

    out_dir.mkdir(parents=True, exist_ok=True)
    coords_np = coords.detach().float().cpu().numpy()
    if coords_np.ndim == 4:
        coords_np = coords_np[0]
    paths: list[Path] = []
    for s_idx, fname in enumerate(names):
        arr = atom_array.copy()
        arr.coord = coords_np[s_idx]
        if plddt_atom is not None and plddt_atom.shape[0] > s_idx:
            pl_np = plddt_atom[s_idx].detach().float().cpu().numpy().reshape(-1)
            if pl_np.shape[0] == len(arr):
                if float(np.nanmax(pl_np)) <= 1.05 and float(np.nanmax(pl_np)) > 0.0:
                    pl_np = pl_np * 100.0
                arr.set_annotation("b_factor", pl_np.astype(np.float32))
        cif_path = out_dir / fname
        cf = pdbx.CIFFile()
        pdbx.set_structure(cf, arr, data_block=str(target_id))
        cf.write(str(cif_path))
        paths.append(cif_path)
    return paths


def audit_zero_templates(feat: dict[str, Any], target_id: str) -> None:
    """Assert that template tensors are strictly zeroed (templates OFF)."""
    for key in ("template_atom_mask", "template_pseudo_beta_mask", "template_distogram"):
        val = feat.get(key)
        if torch.is_tensor(val) and float(val.abs().max().item()) > 0.0:
            raise RuntimeError(f"[{target_id}] non-zero template feature detected: {key}")


class ProtenixRunner(BackboneRunner):
    """Unified runner for frozen `protenix` (`protenix-v2`) and `opendde_v2`."""

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        variant: str = "protenix",
        device: torch.device | str | None = None,
        use_msa: bool = True,
    ) -> None:
        if variant not in ("protenix", "opendde_v2"):
            raise ValueError(f"Unsupported variant={variant!r}; expected 'protenix' or 'opendde_v2'")
        self.variant = variant
        self.name = variant
        self.checkpoint = Path(checkpoint).expanduser()
        if not self.checkpoint.is_file():
            raise FileNotFoundError(f"{variant} checkpoint not found: {self.checkpoint}")
        self.device = torch.device(device) if device is not None else default_device()
        self.use_msa = bool(use_msa)
        self._bin_edges, self._bin_centers = of3_distogram_bins()

        if getattr(torch.version, "hip", None) is not None and os.environ.get("LAYERNORM_TYPE") != "torch":
            raise RuntimeError("Protenix-family models on ROCm require LAYERNORM_TYPE=torch before import")

        self._model, self._configs = self._load_model()

    @property
    def bin_edges(self) -> np.ndarray:
        return self._bin_edges.copy()

    @property
    def bin_centers(self) -> np.ndarray:
        return self._bin_centers.copy()

    def default_num_recycles(self, target_spec: TargetSpec) -> int:
        # 0 recycles => N_cycle=1 for single-chain switching; 19 => N_cycle=20 for complexes
        return 0 if target_spec.is_single_protein else 19

    def _load_model(self) -> tuple[nn.Module, Any]:
        if self.variant == "opendde_v2":
            from opendde.config.inference import apply_runtime_compatibility, build_inference_config
            from opendde.model.opendde import OpenDDE
            from runner.inference import inference_model_state

            cfg = build_inference_config(model_name="opendde_v2")
            cfg = apply_runtime_compatibility(cfg, self.device)
            cfg.load_checkpoint_path = str(self.checkpoint)
            cfg.use_msa = self.use_msa
            cfg.use_template = False
            cfg.use_rna_msa = False
            cfg.need_atom_confidence = False
            cfg.dtype = "bf16"
            cfg.triangle_multiplicative = "torch"
            cfg.triangle_attention = "torch"
            cfg.msa_pair_as_unpair = True
            model = OpenDDE(cfg).to(self.device)
            ckpt = torch.load(str(self.checkpoint), map_location="cpu", weights_only=False)
            keep = tuple(k for k in ("constraint_embedder",) if getattr(model, k, None) is not None)
            state = inference_model_state(ckpt, keep=keep)
            model.load_state_dict(state, strict=False)
        else:
            from configs.configs_base import configs as configs_base
            from configs.configs_data import data_configs
            from configs.configs_inference import inference_configs
            from configs.configs_model_type import model_configs
            from protenix.config.config import parse_configs
            from protenix.model.protenix import Protenix

            merged = {
                **copy.deepcopy(configs_base),
                "data": copy.deepcopy(data_configs),
                **copy.deepcopy(inference_configs),
            }
            _deep_update(merged, model_configs["protenix-v2"])
            arg_pairs = [
                ("--model_name", "protenix-v2"),
                ("--load_checkpoint_dir", str(self.checkpoint.parent)),
                ("--model.N_model_seed", "1"),
                ("--mc_dropout_apply_rate", "0.0"),
                ("--mc_dropout_rate", "0.0"),
                ("--dtype", "bf16"),
                ("--num_workers", "0"),
                ("--enable_tf32", "true"),
                ("--enable_efficient_fusion", "true"),
                ("--enable_diffusion_shared_vars_cache", "true"),
                ("--triangle_attention", "torch"),
                ("--triangle_multiplicative", "torch"),
                ("--use_msa", "true" if self.use_msa else "false"),
                ("--msa_pair_as_unpair", "true"),
                ("--use_template", "false"),
                ("--use_rna_msa", "false"),
                ("--infer_setting.chunk_size", "null"),
                ("--infer_setting.dynamic_chunk_size", "false"),
            ]
            cfg = parse_configs(
                configs=merged,
                arg_str=" ".join(f"{k} {v}" for k, v in arg_pairs),
                fill_required_with_null=True,
            )
            model = Protenix(cfg).to(self.device)
            ckpt = torch.load(str(self.checkpoint), map_location=self.device, weights_only=False)
            state = ckpt.get("model", ckpt)
            state = {k.removeprefix("module."): v for k, v in state.items()}
            model.load_state_dict(state, strict=True)

        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        return model, cfg

    def _tri_backends(self) -> tuple[str, str]:
        return (
            str(self._model.configs.triangle_multiplicative),
            str(self._model.configs.triangle_attention),
        )

    def _featurize(
        self, target_spec: TargetSpec, work_dir: Path
    ) -> tuple[dict[str, Any], Any]:
        msa_dir = work_dir / "msas"
        in_json = build_protenix_family_input_json(
            target_spec,
            work_dir / "input.json",
            msa_dir,
            use_msa=self.use_msa,
        )
        if self.variant == "opendde_v2":
            from opendde.data.inference.featurizer import InferenceFeaturizer

            cfg = copy.deepcopy(self._configs)
            cfg.input_json_path = str(in_json)
            cfg.use_template = False
            jobs = json.loads(in_json.read_text(encoding="utf-8"))
            data, atom_array, err = InferenceFeaturizer(cfg).process_single(jobs[0])
            if err:
                raise RuntimeError(f"OpenDDE v2 featurize error for {target_spec.target_id}: {err}")
            feat = data["input_feature_dict"]
        else:
            from protenix.data.inference.json_to_feature import SampleDictToFeatures
            from protenix.data.msa.msa_featurizer import InferenceMSAFeaturizer
            from protenix.data.template.template_featurizer import InferenceTemplateFeaturizer
            from protenix.data.utils import data_type_transform, make_dummy_feature
            from protenix.utils.torch_utils import dict_to_tensor

            jobs = json.loads(in_json.read_text(encoding="utf-8"))
            sample_dict = jobs[0]
            bioassembly = sample_dict["sequences"]
            sample2feat = SampleDictToFeatures(sample_dict, extract_features_for_tfg=False)
            features_dict, atom_array, _ = sample2feat.get_feature_dict()
            features_dict["distogram_rep_atom_mask"] = torch.Tensor(
                atom_array.distogram_rep_atom_mask
            ).long()
            msa_features = (
                InferenceMSAFeaturizer.make_msa_feature(
                    bioassembly=bioassembly,
                    atom_array=atom_array,
                    msa_pair_as_unpair=True,
                    use_rna_msa=False,
                )
                if self.use_msa
                else {}
            )
            tpl_features = InferenceTemplateFeaturizer.make_template_feature(
                bioassembly=bioassembly,
                atom_array=atom_array,
                use_template=False,
                online_template_featurizer=None,
            )
            dummy_feats: list[str] = []
            if len(tpl_features) == 0:
                dummy_feats.append("template")
            else:
                features_dict.update(dict_to_tensor(tpl_features))
            if len(msa_features) == 0:
                dummy_feats.append("msa")
            else:
                features_dict.update(dict_to_tensor(msa_features))
            features_dict = make_dummy_feature(features_dict=features_dict, dummy_feats=dummy_feats)
            feat = data_type_transform(feat_or_label_dict=features_dict)
        audit_zero_templates(feat, target_spec.target_id)
        return feat, atom_array

    def _compute_pre_pairformer(
        self, feat_dev: dict[str, Any], n_cycles: int
    ) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.variant == "opendde_v2":
            from opendde.model.opendde import update_input_feature_dict
        else:
            from protenix.model.protenix import update_input_feature_dict

        if hasattr(self._model.relative_position_encoding, "generate_relp"):
            feat_dev = self._model.relative_position_encoding.generate_relp(feat_dev)
        feat_dev = update_input_feature_dict(feat_dev)
        tm, ta = self._tri_backends()
        amp_ctx = (
            torch.amp.autocast("cuda", dtype=torch.bfloat16)
            if self.device.type == "cuda"
            else contextlib.nullcontext()
        )
        with torch.no_grad(), amp_ctx:
            s_inputs = self._model.input_embedder(feat_dev, inplace_safe=False, chunk_size=None)
            s_init = self._model.linear_no_bias_sinit(s_inputs)
            z_init = (
                self._model.linear_no_bias_zinit1(s_init)[..., None, :]
                + self._model.linear_no_bias_zinit2(s_init)[..., None, :, :]
            )
            z_init = z_init + self._model.relative_position_encoding(feat_dev["relp"])
            z_init = z_init + self._model.linear_no_bias_token_bond(
                feat_dev["token_bonds"].unsqueeze(dim=-1)
            )
            if "constraint_feature" in feat_dev and getattr(self._model, "constraint_embedder", None) is not None:
                z_init = z_init + self._model.constraint_embedder(feat_dev["constraint_feature"])

            s = torch.zeros_like(s_init)
            z = torch.zeros_like(z_init)
            for _ in range(max(0, int(n_cycles) - 1)):
                z_in = z_init + self._model.linear_no_bias_z_cycle(self._model.layernorm_z_cycle(z))
                z_in = self._model.msa_module(
                    feat_dev,
                    z_in,
                    s_inputs,
                    pair_mask=None,
                    triangle_multiplicative=tm,
                    triangle_attention=ta,
                    inplace_safe=False,
                    chunk_size=None,
                )
                s_in = s_init + self._model.linear_no_bias_s(self._model.layernorm_s(s))
                s, z = self._model.pairformer_stack(
                    s_in,
                    z_in,
                    pair_mask=None,
                    triangle_multiplicative=tm,
                    triangle_attention=ta,
                    inplace_safe=False,
                    chunk_size=None,
                )

            z_pre = z_init + self._model.linear_no_bias_z_cycle(self._model.layernorm_z_cycle(z))
            z_pre = self._model.msa_module(
                feat_dev,
                z_pre,
                s_inputs,
                pair_mask=None,
                triangle_multiplicative=tm,
                triangle_attention=ta,
                inplace_safe=False,
                chunk_size=None,
            )
            s_pre = s_init + self._model.linear_no_bias_s(self._model.layernorm_s(s))
        return feat_dev, s_inputs.detach(), s_pre.detach(), z_pre.detach()

    def _run_pairformer(
        self,
        s_pre: torch.Tensor,
        z_pre: torch.Tensor,
        *,
        blocks_per_ckpt: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tm, ta = self._tri_backends()
        prev_bpc = getattr(self._model.pairformer_stack, "blocks_per_ckpt", None)
        if blocks_per_ckpt is not None:
            self._model.pairformer_stack.blocks_per_ckpt = int(blocks_per_ckpt)
        amp_ctx = (
            torch.amp.autocast("cuda", dtype=torch.bfloat16)
            if self.device.type == "cuda"
            else contextlib.nullcontext()
        )
        try:
            with amp_ctx:
                return self._model.pairformer_stack(
                    s_pre,
                    z_pre,
                    pair_mask=None,
                    triangle_multiplicative=tm,
                    triangle_attention=ta,
                    inplace_safe=False,
                    chunk_size=None,
                )
        finally:
            if blocks_per_ckpt is not None:
                self._model.pairformer_stack.blocks_per_ckpt = prev_bpc

    def _sample_and_score(
        self,
        feat_dev: dict[str, Any],
        s_inputs: torch.Tensor,
        s_trunk: torch.Tensor,
        z_trunk: torch.Tensor,
        *,
        n_sample: int,
        n_step: int,
        n_cycles: int,
        seed: int,
    ) -> tuple[torch.Tensor, list[float], torch.Tensor | None]:
        seed_everything(seed)
        with torch.no_grad():
            pair_z = self._model.diffusion_module.diffusion_conditioning.prepare_cache(
                feat_dev["relp"], z_trunk.float(), False
            )
            p_lm, c_l = self._model.diffusion_module.atom_attention_encoder.prepare_cache(
                ref_pos=feat_dev["ref_pos"],
                ref_charge=feat_dev["ref_charge"],
                ref_mask=feat_dev["ref_mask"],
                ref_element=feat_dev["ref_element"],
                ref_atom_name_chars=feat_dev["ref_atom_name_chars"],
                atom_to_token_idx=feat_dev["atom_to_token_idx"],
                d_lm=feat_dev["d_lm"],
                v_lm=feat_dev["v_lm"],
                pad_info=feat_dev["pad_info"],
                r_l=True,
                z=pair_z,
                inplace_safe=False,
            )
            noise_schedule = self._model.inference_noise_scheduler(
                N_step=int(n_step), device=self.device, dtype=torch.float32
            )
            kw: dict[str, Any] = {
                "denoise_net": self._model.diffusion_module,
                "input_feature_dict": feat_dev,
                "s_inputs": s_inputs.float(),
                "s_trunk": s_trunk.float(),
                "z_trunk": None,
                "pair_z": pair_z,
                "p_lm": p_lm,
                "c_l": c_l,
                "N_sample": int(n_sample),
                "noise_schedule": noise_schedule,
                "inplace_safe": False,
                "enable_efficient_fusion": False,
            }
            if self.variant == "opendde_v2":
                kw["rollout_seed"] = int(seed)
            coords = self._model.sample_diffusion(**kw)

            tm, ta = self._tri_backends()
            plddt_logits, pae, pde, _ = self._model.run_confidence_head(
                input_feature_dict=feat_dev,
                s_inputs=s_inputs,
                s_trunk=s_trunk,
                z_trunk=z_trunk,
                pair_mask=None,
                x_pred_coords=coords,
                triangle_multiplicative=tm,
                triangle_attention=ta,
                inplace_safe=False,
                chunk_size=None,
            )
            probs = torch.softmax(plddt_logits.float(), dim=-1)
            bins = torch.linspace(1.0, 99.0, probs.shape[-1], device=probs.device)
            plddt_out = (probs * bins).sum(dim=-1)
            if self.variant == "opendde_v2":
                from opendde.model import sample_confidence as sample_conf_mod
            else:
                from protenix.model import sample_confidence as sample_conf_mod
            scores = compute_protenix_summary_confidence(
                self._model,
                sample_conf_mod,
                feat_dev,
                z_trunk,
                coords,
                pae,
                plddt_logits,
                pde,
                n_cycles=int(n_cycles),
                n_samples=int(n_sample),
            )
        return coords, scores, plddt_out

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
        n_cycles = eff_recycles + 1
        t0 = time.time()
        work_tmp = Path(tempfile.mkdtemp(prefix=f"tf_{self.variant}_base_{target_spec.target_id}_"))
        try:
            feat_cpu, atom_array = self._featurize(target_spec, work_tmp)
            seed_everything(seed)
            feat_dev = to_device(copy.deepcopy(feat_cpu), self.device)
            feat_dev, s_in, s_pre, z_pre = self._compute_pre_pairformer(feat_dev, n_cycles)
            with torch.no_grad():
                s_tr, z_tr = self._run_pairformer(s_pre, z_pre)
                logits = self._model.distogram_head(z_tr.float()).detach().float().cpu().numpy()
            di0_arrays = compute_distogram_lite_from_logits(
                logits, self._bin_edges, self._bin_centers
            )
            coords, scores, plddt_atom = self._sample_and_score(
                feat_dev,
                s_in,
                s_tr,
                z_tr,
                n_sample=n_samples,
                n_step=int(num_sampling_steps),
                n_cycles=n_cycles,
                seed=seed,
            )
            best_idx = max(range(n_samples), key=lambda i: float(scores[i]))
            sample_names = [f"sample_{i}.cif" for i in range(n_samples)]
            sample_paths = save_biotite_cifs(
                atom_array,
                coords,
                target_spec.target_id,
                out_dir,
                sample_names,
                plddt_atom=plddt_atom,
            )
            cif_path = out_dir / "b0_sample_0.cif"
            shutil.copy2(sample_paths[best_idx], cif_path)

            L = int(z_tr.shape[0])
            asym_np = feat_dev["asym_id"].detach().cpu().numpy().reshape(-1)[:L].astype(np.int32)
            a2t_np = feat_dev["atom_to_token_idx"].detach().cpu().numpy().reshape(-1)
            is_prot_np = (
                feat_dev["is_protein"].detach().cpu().numpy().reshape(-1)[:L].astype(bool)
                if "is_protein" in feat_dev
                else None
            )
            token_map = build_token_map_from_atom_array(
                atom_array,
                asym_id_per_token=asym_np,
                is_protein_per_token=is_prot_np,
                atom_to_token_idx=a2t_np,
                expected_L=L,
                chain_types=chain_entity_type_map(target_spec),
            )
            pl_np = plddt_atom[best_idx].detach().cpu().numpy() if plddt_atom is not None else None
            x0_arrays = extract_x0_from_token_map(
                atom_array,
                coords[best_idx].detach().float().cpu().numpy(),
                pl_np,
                token_map,
                atom_to_token_idx=a2t_np,
            )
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
                    "n_cycles": n_cycles,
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
        n_cycles = eff_recycles + 1
        out_dir.mkdir(parents=True, exist_ok=True)
        work_tmp = Path(tempfile.mkdtemp(prefix=f"tf_{self.variant}_steer_{target_spec.target_id}_"))
        try:
            feat_cpu, atom_array = self._featurize(target_spec, work_tmp)
            seed_everything(seed)
            feat_dev = to_device(copy.deepcopy(feat_cpu), self.device)
            feat_dev, s_in, s_pre, z_pre = self._compute_pre_pairformer(feat_dev, n_cycles)
            L = int(z_pre.shape[0])
            asym_t = feat_dev["asym_id"].reshape(-1)[:L].to(self.device)
            target_dict, is_noop = load_edit_json(edit_path, L, self.device)

            tto_metrics: dict[str, Any] = {"is_noop": is_noop, "best_loss": 0.0}
            if not is_noop and steering_cfg.steps > 0:
                bpc = 1 if L >= 750 else (2 if L >= 550 else 4)

                def _fwd_ctx():
                    if self.device.type == "cuda":
                        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
                    return contextlib.nullcontext()

                def _fwd_logits(z_in: torch.Tensor) -> torch.Tensor:
                    _, z_tr_s = self._run_pairformer(s_pre, z_in, blocks_per_ckpt=bpc)
                    return self._model.distogram_head(z_tr_s.float())

                adapter, tto_metrics = run_block_lowrank_tto(
                    z_pre=z_pre,
                    target_dict=target_dict,
                    asym_id=asym_t,
                    forward_distogram_logits=_fwd_logits,
                    steering_cfg=steering_cfg,
                    forward_context=_fwd_ctx,
                )
                with torch.no_grad():
                    z_pre = adapter(z_pre)
                del adapter

            with torch.no_grad():
                s_tr, z_tr = self._run_pairformer(s_pre, z_pre)
            coords, scores, plddt_atom = self._sample_and_score(
                feat_dev,
                s_in,
                s_tr,
                z_tr,
                n_sample=n_samples,
                n_step=int(steering_cfg.num_sampling_steps),
                n_cycles=n_cycles,
                seed=seed,
            )
            cif_names = [f"sample_{i}.cif" for i in range(n_samples)]
            cif_paths = save_biotite_cifs(
                atom_array,
                coords,
                target_spec.target_id,
                out_dir,
                cif_names,
                plddt_atom=plddt_atom,
            )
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
            shutil.rmtree(work_tmp, ignore_errors=True)
