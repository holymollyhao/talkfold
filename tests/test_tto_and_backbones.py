"""Unit tests for TalkFold TTO primitives, shared optimizer loop, registry, and backbone hooks."""

from __future__ import annotations

import gzip
import json
import math
import re
from pathlib import Path
from typing import Any

import biotite.structure as struc
import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn
import torch.nn.functional as F

from talkfold.backbones.base import (
    ION_RES3,
    build_protenix_family_input_json,
    build_token_map_from_atom_array,
    copy_baseline_noop,
    materialize_a3m,
)
from talkfold.backbones.boltz2 import (
    Boltz2Runner,
    boltz2_final_recycle_hook,
    build_boltz2_token_map,
    compute_boltz2_pre_pairformer,
    write_boltz2_yaml,
)
from talkfold.backbones.esmfold2 import (
    convert_a3m_to_keyed_file,
    esmfold2_final_loop_hook,
)
from talkfold.backbones.mol1 import (
    Mol1Runner,
    bind_cpu_only_numa_policy,
    decode_mol1_plddt,
    extract_mol1_sample_scores,
    match_mol1_raw_sample_index,
)
from talkfold.backbones.of3 import sanitize_query_for_of3
from talkfold.backbones.protenix import (
    compute_protenix_summary_confidence,
    extract_protenix_summary_scores,
)
from talkfold.backbones.registry import (
    AVAILABLE_BACKBONES,
    canonical_backbone_name,
    load_backbone,
    resolve_backbone_paths,
)
from talkfold.steering import (
    BlockLocalLowRankAdapter,
    boltz2_distogram_bins,
    build_block_local_support_mask,
    compute_clause_tto_loss,
    compute_distogram_lite,
    compute_distogram_lite_from_logits,
    is_noop_edit_file,
    load_edit_json,
    of3_distogram_bins,
    run_block_lowrank_tto,
)
from talkfold.types import ChainSpec, SteeringConfig, TargetSpec


def _make_log_w(target_bin: int, sigma_bins: float = 2.0) -> list[float]:
    bins = np.arange(64, dtype=np.float32)
    lw = -0.5 * ((bins - float(target_bin)) / float(sigma_bins)) ** 2
    lw = np.clip(lw - float(np.max(lw)), -50.0, 0.0)
    return [float(x) for x in lw]


def _write_edit_json(path: Path, clauses: list[dict[str, Any]], free_residues: list[int] | None = None) -> Path:
    path.write_text(
        json.dumps({"clauses": clauses, "free_residues": free_residues or []}),
        encoding="utf-8",
    )
    return path


# ---------------------------------------------------------------------------
# 1. Distogram bins & lightweight physics moments
# ---------------------------------------------------------------------------


def test_of3_and_boltz2_distogram_bins_exact():
    of3_edges, of3_centers = of3_distogram_bins()
    assert of3_edges.shape == (65,) and of3_centers.shape == (64,)
    assert np.isclose(of3_edges[0], 2.0)
    assert np.isclose(of3_edges[-1], 22.0)
    assert np.allclose(np.diff(of3_edges), 0.3125, atol=1e-6)
    assert np.allclose(of3_centers, 0.5 * (of3_edges[:-1] + of3_edges[1:]), atol=1e-6)

    b2_edges, b2_centers = boltz2_distogram_bins()
    assert b2_edges.shape == (65,) and b2_centers.shape == (64,)
    expected_cuts = np.linspace(2.0, 22.0, 63, dtype=np.float32)
    assert np.allclose(b2_edges[1:-1], expected_cuts, atol=1e-6)
    expected_step = np.float32(20.0 / 62.0)
    assert np.isclose(b2_edges[0], 2.0 - expected_step, atol=1e-6)
    assert np.isclose(b2_edges[-1], 22.0 + expected_step, atol=1e-6)
    assert np.isclose(b2_centers[0], 2.0, atol=1e-6)
    assert np.isclose(b2_centers[-1], 22.0, atol=1e-6)
    assert np.allclose(b2_centers[1:-1], 0.5 * (expected_cuts[:-1] + expected_cuts[1:]), atol=1e-6)
    # Interior widths differ strictly between OF3 (20/64) and Boltz-2 (20/62)
    assert not np.allclose(of3_edges[1:-1], b2_edges[1:-1])


def test_compute_distogram_lite_moments_and_symmetry():
    edges, centers = boltz2_distogram_bins()
    L = 6
    rng = np.random.default_rng(7)
    logits = rng.normal(size=(L, L, 64)).astype(np.float32)
    di = compute_distogram_lite_from_logits(logits, edges, centers, contact_threshold_a=8.0)

    assert set(di.keys()) == {"expected_dist", "entropy_norm", "p_contact_8a", "bin_edges", "bin_centers"}
    for k in ("expected_dist", "entropy_norm", "p_contact_8a"):
        arr = di[k]
        assert arr.shape == (L, L) and arr.dtype == np.float32
        assert np.all(np.isfinite(arr))
        assert np.max(np.abs(arr - arr.T)) < 1e-6

    # Delta peak in bin 0 => E[d] ~= 2.0, H ~= 0, P(<8A) == 1.0
    p_near = np.zeros((3, 3, 64), dtype=np.float32)
    p_near[..., 0] = 1.0
    di_near = compute_distogram_lite(p_near, edges, centers)
    assert np.allclose(di_near["expected_dist"], 2.0, atol=1e-5)
    assert np.allclose(di_near["entropy_norm"], 0.0, atol=1e-5)
    assert np.allclose(di_near["p_contact_8a"], 1.0, atol=1e-5)

    # Uniform distribution => H_norm == 1.0
    p_unif = np.full((3, 3, 64), 1.0 / 64.0, dtype=np.float32)
    di_unif = compute_distogram_lite(p_unif, edges, centers)
    assert np.allclose(di_unif["entropy_norm"], 1.0, atol=1e-5)


# ---------------------------------------------------------------------------
# 2. BlockLocalLowRankAdapter chunked vs dense numerical gradient check
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shape", [(11, 11, 16), (1, 11, 11, 16), (2, 11, 11, 16)])
def test_block_lowrank_adapter_chunked_matches_dense_fwd_and_bwd(shape: tuple[int, ...]):
    torch.manual_seed(123)
    L = shape[-2]
    c_z = shape[-1]
    rank = 5
    raw_mask = (torch.rand(L, L) > 0.45).float()
    sym_mask = torch.clamp(0.5 * (raw_mask + raw_mask.T), 0.0, 1.0)

    z_pre = torch.randn(*shape, dtype=torch.float32, requires_grad=True)
    z_ref = z_pre.detach().clone().requires_grad_(True)
    grad_out = torch.randn(*shape, dtype=torch.float32)

    adapter = BlockLocalLowRankAdapter(c_z=c_z, L=L, support_mask=sym_mask, rank=rank, row_chunk=3)
    with torch.no_grad():
        adapter.U.copy_(torch.randn(L, rank, c_z) * 0.2)
        adapter.V.copy_(torch.randn(L, rank, c_z) * 0.2)

    U_ref = adapter.U.detach().clone().requires_grad_(True)
    V_ref = adapter.V.detach().clone().requires_grad_(True)

    out_chunked = adapter(z_pre)
    uv = torch.einsum("irk,jrk->ijk", U_ref, V_ref) + torch.einsum("irk,jrk->ijk", V_ref, U_ref)
    delta = 0.5 * sym_mask[:, :, None] * uv
    out_dense = z_ref + (delta.unsqueeze(0) if len(shape) == 4 else delta)

    assert torch.allclose(out_chunked, out_dense, atol=1e-5, rtol=1e-5)

    (out_chunked * grad_out).sum().backward()
    (out_dense * grad_out).sum().backward()

    assert torch.allclose(z_pre.grad, z_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(adapter.U.grad, U_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(adapter.V.grad, V_ref.grad, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# 3. Support mask isolation
# ---------------------------------------------------------------------------


def test_build_block_local_support_mask_isolation():
    # 3 chains: A=[0,1,2], B=[3,4,5], C=[6,7,8]
    asym_id = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2], dtype=torch.long)

    # Single-chain intra clause on residue 1 -> row/col 1 in chain A only
    m_single = build_block_local_support_mask(
        L=9,
        asym_id=torch.zeros(9, dtype=torch.long),
        clauses=[{"anchor": 1, "partners": [4]}],
        free_residues=[7],
    )
    assert torch.allclose(m_single, m_single.T)
    assert m_single[1, 8] == 1.0 and m_single[4, 0] == 1.0 and m_single[7, 2] == 1.0
    assert m_single[0, 2] == 0.0 and m_single[3, 5] == 0.0

    # Multi-chain inter-chain A<->B clause + free_residues in chain C (intra-only!)
    m_multi = build_block_local_support_mask(
        L=9,
        asym_id=asym_id,
        clauses=[{"anchor": 0, "partners": [3, 4]}],
        free_residues=[6],
    )
    assert torch.allclose(m_multi, m_multi.T)
    # Entire A<->B inter-chain block enabled
    assert torch.all(m_multi[0:3, 3:6] == 1.0)
    assert torch.all(m_multi[3:6, 0:3] == 1.0)
    # Intra-A and Intra-B remain strictly 0 (no intra clause, no free residue)
    assert torch.all(m_multi[0:3, 0:3] == 0.0)
    assert torch.all(m_multi[3:6, 3:6] == 0.0)
    # C<->A and C<->B untouched inter-chain blocks remain strictly 0
    assert torch.all(m_multi[6:9, 0:6] == 0.0)
    assert torch.all(m_multi[0:6, 6:9] == 0.0)
    # free_residues=[6] enables row/col 6 inside chain C ONLY
    assert m_multi[6, 7] == 1.0 and m_multi[6, 8] == 1.0
    assert m_multi[7, 8] == 0.0


# ---------------------------------------------------------------------------
# 4. edit.json loading & Fréchet clause loss
# ---------------------------------------------------------------------------


def test_load_edit_json_and_clause_loss(tmp_path: Path):
    lw_near = _make_log_w(target_bin=8, sigma_bins=1.5)
    noop_path = _write_edit_json(tmp_path / "noop.json", clauses=[])
    assert is_noop_edit_file(noop_path) is True
    target_noop, flag_noop = load_edit_json(noop_path, L=10, device="cpu")
    assert flag_noop is True and target_noop["clauses"] == []

    logits = torch.zeros(10, 10, 64)
    log_p = F.log_softmax(logits, dim=-1)
    loss_zero, m_zero = compute_clause_tto_loss(log_p, [])
    assert float(loss_zero.item()) == 0.0 and m_zero["n_clauses"] == 0

    edit_path = _write_edit_json(
        tmp_path / "edit.json",
        clauses=[
            {"op": "pair", "anchor": 0, "partners": [2], "log_w": lw_near},
            {"op": "exists", "anchor": 1, "partners": [3, 4], "log_w": lw_near},
            {"op": "forall", "anchor": 5, "partners": [6, 7], "log_w": lw_near},
        ],
        free_residues=[8, 9],
    )
    assert is_noop_edit_file(edit_path) is False
    td, is_noop = load_edit_json(edit_path, L=10, device="cpu")
    assert is_noop is False and td["free_residues"] == [8, 9]

    # Set distinct probabilities on partners so min, smooth_min, and max separate cleanly
    custom_logits = torch.full((10, 10, 64), -10.0)
    custom_logits[0, 2, 8] = 10.0  # pair satisfied (n ~= 0)
    custom_logits[1, 3, 8] = 10.0  # exists partner 3 satisfied (n ~= 0)
    custom_logits[1, 4, 55] = 10.0  # exists partner 4 unsatisfied (large n)
    custom_logits[5, 6, 8] = 10.0  # forall partner 6 satisfied (n ~= 0)
    custom_logits[5, 7, 55] = 10.0  # forall partner 7 unsatisfied (large n)
    lp = F.log_softmax(custom_logits, dim=-1)

    l_min, m_min = compute_clause_tto_loss(lp, [td["clauses"][1]], exists_mode="min")
    l_smin, _ = compute_clause_tto_loss(lp, [td["clauses"][1]], exists_mode="smooth_min", beta=4.0)
    l_fall, m_fall = compute_clause_tto_loss(lp, [td["clauses"][2]], exists_mode="smooth_min", beta=4.0)
    assert m_min["n_exists"] == 1 and m_fall["n_forall"] == 1
    assert float(l_min.item()) < 0.05
    # smooth_min <= min (clamped at >= 0) and close to min for large gap
    assert 0.0 <= float(l_smin.item()) <= float(l_min.item()) + 1e-4
    # forall picks worst partner
    assert float(l_fall.item()) > 5.0


# ---------------------------------------------------------------------------
# 5. Shared TTO optimizer loop on toy frozen trunk
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("is_4d", [False, True])
def test_run_block_lowrank_tto_decreases_loss_and_preserves_untouched_blocks(is_4d: bool):
    torch.manual_seed(0)
    L, c_z = 8, 12
    asym_id = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.long)
    frozen_proj = nn.Linear(c_z, 64)
    for p in frozen_proj.parameters():
        p.requires_grad_(False)

    z_pre = torch.randn(1, L, L, c_z) if is_4d else torch.randn(L, L, c_z)
    target_bin = 10
    clauses = [
        {
            "op": "pair",
            "anchor": 0,
            "partners": torch.tensor([1], dtype=torch.long),
            "log_w": torch.tensor(_make_log_w(target_bin, sigma_bins=1.0), dtype=torch.float32),
        }
    ]
    cfg = SteeringConfig(rank=4, lr=0.05, steps=25, num_samples=1)
    adapter, metrics = run_block_lowrank_tto(
        z_pre=z_pre,
        target_dict={"clauses": clauses, "free_residues": []},
        asym_id=asym_id,
        forward_distogram_logits=lambda z_in: frozen_proj(z_in),
        steering_cfg=cfg,
    )
    assert metrics["is_noop"] is False
    assert metrics["best_loss"] < metrics["first_loss"]
    assert metrics["best_loss"] <= metrics["last_loss"] + 1e-6

    # Verify untouched chain B and inter-chain A<->B remain bit-for-bit identical
    with torch.no_grad():
        z_out = adapter(z_pre)
    if is_4d:
        assert torch.equal(z_out[:, 4:8, 4:8, :], z_pre[:, 4:8, 4:8, :])
        assert torch.equal(z_out[:, 0:4, 4:8, :], z_pre[:, 0:4, 4:8, :])
        assert not torch.equal(z_out[:, 0, 1, :], z_pre[:, 0, 1, :])
    else:
        assert torch.equal(z_out[4:8, 4:8, :], z_pre[4:8, 4:8, :])
        assert torch.equal(z_out[0:4, 4:8, :], z_pre[0:4, 4:8, :])
        assert not torch.equal(z_out[0, 1, :], z_pre[0, 1, :])


# ---------------------------------------------------------------------------
# 6. Registry & environment variable resolution
# ---------------------------------------------------------------------------


def test_registry_env_resolution_and_errors(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    for var in (
        "TALKFOLD_MOL1_CKPT",
        "TALKFOLD_BOLTZ2_CACHE",
        "TALKFOLD_OF3_CKPT",
        "TALKFOLD_ESMFOLD2_CKPT",
        "TALKFOLD_ESMC_CKPT",
        "TALKFOLD_PROTENIX_CKPT",
        "TALKFOLD_OPENDDE_CKPT",
        "TALKFOLD_DATA_ROOT",
        "PROTENIX_ROOT_DIR",
        "MOL_ROOT_DIR",
    ):
        monkeypatch.delenv(var, raising=False)

    assert "mol1" in AVAILABLE_BACKBONES and "opendde_v2" in AVAILABLE_BACKBONES
    assert canonical_backbone_name("openfold3") == "of3"
    assert canonical_backbone_name("protenix-v2") == "protenix"
    with pytest.raises(ValueError, match="Unknown backbone"):
        canonical_backbone_name("mystery_fold")

    monkeypatch.setenv("TALKFOLD_MOL1_CKPT", str(tmp_path / "mol1.pt"))
    monkeypatch.setenv("MOL_ROOT_DIR", str(tmp_path / "mol_root"))
    monkeypatch.setenv("TALKFOLD_BOLTZ2_CACHE", str(tmp_path / "b2_cache"))
    monkeypatch.setenv("TALKFOLD_OF3_CKPT", str(tmp_path / "of3.pt"))
    monkeypatch.setenv("TALKFOLD_ESMFOLD2_CKPT", str(tmp_path / "esm2"))
    monkeypatch.setenv("TALKFOLD_ESMC_CKPT", str(tmp_path / "esmc"))
    monkeypatch.setenv("TALKFOLD_PROTENIX_CKPT", str(tmp_path / "ptx.pt"))
    monkeypatch.setenv("TALKFOLD_OPENDDE_CKPT", str(tmp_path / "odde.pt"))
    monkeypatch.setenv("TALKFOLD_DATA_ROOT", str(tmp_path / "data_root"))
    monkeypatch.setenv("PROTENIX_ROOT_DIR", str(tmp_path / "ptx_root"))

    assert resolve_backbone_paths("mol1")["checkpoint"] == str(tmp_path / "mol1.pt")
    assert resolve_backbone_paths("mol1")["root_dir"] == str(tmp_path / "mol_root")
    assert resolve_backbone_paths("boltz2")["cache_dir"] == str(tmp_path / "b2_cache")
    assert resolve_backbone_paths("of3")["checkpoint"] == str(tmp_path / "of3.pt")
    assert resolve_backbone_paths("esmfold2")["esmc_checkpoint"] == str(tmp_path / "esmc")
    assert resolve_backbone_paths("protenix")["root_dir"] == str(tmp_path / "ptx_root")
    assert resolve_backbone_paths("opendde_v2")["checkpoint"] == str(tmp_path / "odde.pt")
    assert resolve_backbone_paths("protenix")["data_root"] == str(tmp_path / "data_root")

    # Missing env var raises ValueError loudly
    monkeypatch.delenv("TALKFOLD_OF3_CKPT")
    with pytest.raises(ValueError, match="TALKFOLD_OF3_CKPT"):
        load_backbone("of3")


# ---------------------------------------------------------------------------
# 7. Mock Boltz-2 final-recycle hook, pre-PF preservation, padding slice, NO-OP copy
# ---------------------------------------------------------------------------


class _MockBoltz2PF(nn.Module):
    def __init__(self, c_z: int = 8) -> None:
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(c_z, c_z)])

    def _layer_call(self, layer: nn.Module, s: torch.Tensor, z: torch.Tensor):
        return s, z + layer(z)

    def forward(self, s, z, mask, pair_mask, use_kernels=False):
        return s, z + self.layers[0](z)


def test_boltz2_pre_pairformer_preserves_all_five_layers():
    called: list[str] = []

    class _MockBoltz2Full(nn.Module):
        bond_type_feature = True
        use_templates = True
        is_template_compiled = False
        is_msa_compiled = False

        def input_embedder(self, b):
            called.append("input_embedder")
            return torch.ones(1, 4, 8)

        def s_init(self, x):
            return x

        def z_init_1(self, x):
            return torch.zeros(1, 4, 8)

        def z_init_2(self, x):
            return torch.zeros(1, 4, 8)

        def rel_pos(self, b):
            return torch.zeros(1, 4, 4, 8)

        def token_bonds(self, x):
            called.append("token_bonds")
            return torch.zeros(1, 4, 4, 8)

        def token_bonds_type(self, x):
            called.append("token_bonds_type")
            return torch.zeros(1, 4, 4, 8)

        def contact_conditioning(self, b):
            called.append("contact_conditioning")
            return torch.zeros(1, 4, 4, 8)

        def s_norm(self, x):
            return x

        def z_norm(self, x):
            return x

        def s_recycle(self, x):
            called.append("s_recycle")
            return x + 1.0

        def z_recycle(self, x):
            called.append("z_recycle")
            return x + 2.0

        def template_module(self, z, b, pm, use_kernels=False):
            called.append("template_module")
            return torch.full_like(z, 3.0)

        def msa_module(self, z, s_in, b, use_kernels=False):
            called.append("msa_module")
            return torch.full_like(z, 4.0)

    m = _MockBoltz2Full()
    batch = {
        "token_bonds": torch.zeros(1, 4, 4),
        "type_bonds": torch.zeros(1, 4, 4, dtype=torch.long),
        "token_pad_mask": torch.ones(1, 4),
    }
    _, s_pre, z_pre, _, _, _ = compute_boltz2_pre_pairformer(m, batch)
    for layer_name in (
        "s_recycle",
        "z_recycle",
        "template_module",
        "msa_module",
        "contact_conditioning",
        "token_bonds_type",
    ):
        assert layer_name in called
    assert torch.allclose(s_pre, torch.full_like(s_pre, 2.0))
    assert torch.allclose(z_pre, torch.full_like(z_pre, 9.0))


def test_boltz2_final_recycle_hook_slices_padding_and_fires_last_only(tmp_path: Path):
    torch.manual_seed(0)
    L_act, L_pad, c_z = 5, 8, 8
    pf = _MockBoltz2PF(c_z=c_z)

    # Adapt layer signature to match Boltz-2's 6-arg layer call inside pairformer_ckpt_forward
    class _Layer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(c_z, c_z)

        def forward(self, s, z, mask, pair_mask, chunk_size, use_kernels):
            return s, z + 0.1 * self.lin(z)

    pf.layers = nn.ModuleList([_Layer()])
    pf.forward = lambda s, z, mask, pair_mask, use_kernels=False: pf.layers[0](
        s, z, mask, pair_mask, 512, use_kernels
    )

    class _MockBoltz2Model(nn.Module):
        run_trunk_and_structure = True
        is_pairformer_compiled = False

        def __init__(self) -> None:
            super().__init__()
            self.pairformer_module = pf
            self.distogram_module = nn.Linear(c_z, 64)

    model = _MockBoltz2Model().eval()
    for p in model.parameters():
        p.requires_grad_(False)

    edit_p = _write_edit_json(
        tmp_path / "b2_edit.json",
        clauses=[{"op": "pair", "anchor": 0, "partners": [1], "log_w": _make_log_w(6)}],
    )
    feats = {"asym_id": torch.tensor([[0, 0, 0, 1, 1, 0, 0, 0]], dtype=torch.long)}
    mask = torch.tensor([[1, 1, 1, 1, 1, 0, 0, 0]], dtype=torch.float32)
    pair_mask = mask[:, :, None] * mask[:, None, :]
    s0 = torch.randn(1, L_pad, 4)
    z0 = torch.randn(1, L_pad, L_pad, c_z)

    cfg = SteeringConfig(rank=4, lr=0.05, steps=6, num_samples=1)
    recycling_steps = 2
    with boltz2_final_recycle_hook(
        model, feats, edit_p, recycling_steps=recycling_steps, steering_cfg=cfg
    ) as st:
        outs = []
        for _ in range(recycling_steps + 1):
            outs.append(model.pairformer_module(s0, z0, mask, pair_mask))
    assert st["calls"] == recycling_steps + 1
    assert st["fired"] is True and st["fired_at"] == recycling_steps
    assert st["L_act"] == L_act
    assert st["tto_metrics"]["best_loss"] < st["tto_metrics"]["first_loss"]
    # Recycles 0..1 were unsteered and identical
    assert torch.equal(outs[0][1], outs[1][1])
    # Final output active region A changed vs unsteered recycle 0,
    # untouched active chain B and inter-chain A<->B stayed identical to unsteered,
    # and padded tail matches input z0 (matching Boltz-2 [:L_act] slicing parity).
    _, z_unsteered = outs[0]
    _, z_steered = outs[-1]
    assert not torch.allclose(z_steered[:, 0:3, 0:3, :], z_unsteered[:, 0:3, 0:3, :])
    assert torch.allclose(z_steered[:, 3:5, 3:5, :], z_unsteered[:, 3:5, 3:5, :])
    assert torch.allclose(z_steered[:, 0:3, 3:5, :], z_unsteered[:, 0:3, 3:5, :])
    assert torch.equal(z_steered[:, L_act:, :, :], z0[:, L_act:, :, :])
    assert torch.equal(z_steered[:, :, L_act:, :], z0[:, :, L_act:, :])


def test_boltz2_noop_copies_baseline_without_running_model(tmp_path: Path):
    base_dir = tmp_path / "base"
    base_dir.mkdir()
    b0_cif = base_dir / "b0_sample_0.cif"
    b0_cif.write_text("data_test\n# mock baseline cif\n", encoding="utf-8")
    noop_edit = _write_edit_json(tmp_path / "noop.json", clauses=[])

    # Build minimal Boltz2Runner bypassing __init__ weight loading to verify NO-OP fast path
    runner = object.__new__(Boltz2Runner)
    spec = TargetSpec(
        target_id="mock_t",
        chains=(ChainSpec(chain_id="A", entity_type="protein", sequence="ACDE"),),
    )
    # Requesting 2 samples when only b0_sample_0.cif exists must fail closed.
    with pytest.raises(RuntimeError, match="lacks 2 matched"):
        runner.steer_and_rollout(
            spec,
            noop_edit,
            tmp_path / "steered_fail",
            steering_cfg=SteeringConfig(num_samples=2),
            baseline_cif_path=b0_cif,
            baseline_ranking_score=0.87,
        )

    # num_samples=1 with only b0_sample_0.cif succeeds cleanly.
    out1 = runner.steer_and_rollout(
        spec,
        noop_edit,
        tmp_path / "steered_1",
        steering_cfg=SteeringConfig(num_samples=1),
        baseline_cif_path=b0_cif,
        baseline_ranking_score=0.87,
    )
    assert out1.is_noop is True
    assert out1.ranking_scores == [0.87]
    assert out1.cif_paths[0].read_text(encoding="utf-8") == b0_cif.read_text(encoding="utf-8")

    # Complete 2-sample baseline cache copies exact matched CIFs & scores.
    (base_dir / "sample_0.cif").write_text("data_s0\n", encoding="utf-8")
    (base_dir / "sample_1.cif").write_text("data_s1\n", encoding="utf-8")
    (base_dir / "confidence.json").write_text(
        json.dumps({"samples": [{"sample_idx": 0, "ranking_score": 0.91}, {"sample_idx": 1, "ranking_score": 0.72}]}),
        encoding="utf-8",
    )
    out2 = runner.steer_and_rollout(
        spec,
        noop_edit,
        tmp_path / "steered_2",
        steering_cfg=SteeringConfig(num_samples=2),
        baseline_cif_path=b0_cif,
        baseline_ranking_score=0.91,
    )
    assert out2.is_noop is True
    assert out2.ranking_scores == [0.91, 0.72]
    assert [p.read_text(encoding="utf-8") for p in out2.cif_paths] == ["data_s0\n", "data_s1\n"]


# ---------------------------------------------------------------------------
# 8. Mock ESMFold2 keyed A3M .a3m.gz conversion & Bug-1 final-loop-only hook
# ---------------------------------------------------------------------------


def test_esmfold2_keyed_a3m_gz_conversion(tmp_path: Path):
    gz_path = tmp_path / "sample.a3m.gz"
    raw_a3m = "#100\t1\n>q1\nACDEFG\n>hit1\nACDE-G\n>hit2\nACdEFG\n>hit3\nACDEFG\n"
    with gzip.open(gz_path, "wt", encoding="utf-8") as fh:
        fh.write(raw_a3m)
    out_a3m = tmp_path / "keyed.a3m"
    n_written = convert_a3m_to_keyed_file(gz_path, out_a3m, max_seqs=2)
    assert n_written == 3  # query + 2 hits
    txt = out_a3m.read_text(encoding="utf-8")
    assert ">query key=-1\nACDEFG\n" in txt
    assert ">u1 key=-1\nACDE-G\n" in txt
    assert ">u2 key=-1\nACdEFG\n" in txt
    assert ">u3" not in txt


def test_esmfold2_final_loop_hook_bug1_parity(tmp_path: Path):
    torch.manual_seed(0)
    L, c_z = 6, 8

    class _TrunkBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(c_z, c_z)

        def forward(self, x, pair_attention_mask=None):
            return x + 0.1 * self.lin(x)

    class _Trunk(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([_TrunkBlock()])

        def forward(self, x, pair_attention_mask=None):
            return self.blocks[0](x, pair_attention_mask=pair_attention_mask)

    class _MockESM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.folding_trunk = _Trunk()
            self.parcae_readout = nn.Identity()
            self.parcae_coda = lambda x, pair_attention_mask=None: x
            self.distogram_head = nn.Linear(c_z, 64)

    model = _MockESM().eval()
    for p in model.parameters():
        p.requires_grad_(False)

    edit_p = _write_edit_json(
        tmp_path / "esm_edit.json",
        clauses=[{"op": "pair", "anchor": 0, "partners": [4], "log_w": _make_log_w(12)}],
    )
    feats = {"asym_id": torch.tensor([[0, 0, 0, 1, 1, 1]], dtype=torch.long)}
    z0 = torch.randn(1, L, L, c_z)
    pm = torch.ones(1, L, L)
    num_loops = 3
    cfg = SteeringConfig(rank=4, lr=0.05, steps=6, num_samples=1)

    with esmfold2_final_loop_hook(
        model, feats, edit_p, num_loops=num_loops, steering_cfg=cfg
    ) as st:
        outs = [model.folding_trunk(z0, pair_attention_mask=pm) for _ in range(num_loops + 1)]

    assert st["calls"] == num_loops + 1
    assert st["fired"] is True and st["fired_at"] == num_loops
    assert st["tto_metrics"]["best_loss"] < st["tto_metrics"]["first_loss"]
    assert not torch.allclose(outs[-1], outs[0])
    # Intra-chain blocks remain strictly unchanged (inter-chain A<->B clause)
    assert torch.allclose(outs[-1][:, 0:3, 0:3, :], outs[0][:, 0:3, 0:3, :])
    assert torch.allclose(outs[-1][:, 3:6, 3:6, :], outs[0][:, 3:6, 3:6, :])


# ---------------------------------------------------------------------------
# 9. OF3 query sanitization & YAML/JSON builders & token_map
# ---------------------------------------------------------------------------


def test_of3_sanitize_and_boltz2_yaml_and_token_map(tmp_path: Path):
    msa_gz = tmp_path / "chainA.a3m.gz"
    with gzip.open(msa_gz, "wt", encoding="utf-8") as fh:
        fh.write(">q\nACDE\n")
    raw_q = {
        "chains": [
            {"molecule_type": "protein", "chain_ids": ["A"], "sequence": "ACDE", "main_msa_file_paths": [str(msa_gz)]},
            {"molecule_type": "ligand", "chain_ids": ["B"], "ccd": "ATP"},
        ],
        "use_templates": True,
    }
    clean_q = sanitize_query_for_of3("t1", raw_q, tmp_path / "of3_tmp", use_msa=True)
    assert clean_q["use_templates"] is False
    msa_out = Path(clean_q["chains"][0]["main_msa_file_paths"][0])
    assert msa_out.name == "colabfold_main.a3m" and msa_out.read_text(encoding="utf-8") == ">q\nACDE\n"
    assert clean_q["chains"][1]["ccd_codes"] == ["ATP"] and "ccd" not in clean_q["chains"][1]

    spec = TargetSpec(
        target_id="cplx",
        chains=(
            ChainSpec(chain_id="A", entity_type="protein", sequence="AC", msa_path=msa_gz),
            ChainSpec(chain_id="B", entity_type="ligand", ccd="ATP"),
            ChainSpec(chain_id="C", entity_type="ion", ccd="MG"),
        ),
    )
    yaml_p = write_boltz2_yaml(spec, tmp_path / "b2.yaml", tmp_path / "b2_msa")
    assert "empty" not in yaml_p.read_text(encoding="utf-8")
    assert ".a3m\n" in yaml_p.read_text(encoding="utf-8")
    assert ".a3m.gz" not in yaml_p.read_text(encoding="utf-8")

    pjson = build_protenix_family_input_json(spec, tmp_path / "ptx.json", tmp_path / "ptx_msa")
    doc = json.loads(pjson.read_text(encoding="utf-8"))
    assert doc[0]["sequences"][1]["ligand"]["ligand"] == "CCD_ATP"
    assert doc[0]["sequences"][2]["ligand"]["ligand"] == "CCD_MG"
    assert ".a3m.gz" not in doc[0]["sequences"][0]["proteinChain"]["unpairedMsaPath"]

    # Authoritative token_map with standard AA, modified AA, ligand heavy atoms, and ion
    arr = struc.AtomArray(6)
    arr.chain_id = np.array(["A", "A", "A", "B", "B", "C"])
    arr.res_id = np.array([1, 1, 2, 1, 1, 1])
    arr.res_name = np.array(["ALA", "ALA", "SEP", "LIG", "LIG", "MG"])
    arr.atom_name = np.array(["N", "CA", "CA", "C1", "O1", "MG"])
    tokens = build_token_map_from_atom_array(arr, asym_id_per_token=np.array([0, 0, 1, 1, 2]))
    assert len(tokens) == 5
    assert [t.global_index for t in tokens] == [0, 1, 2, 3, 4]
    assert tokens[0].entity_type == "protein" and tokens[0].seq_index == 1 and tokens[0].atom_name == "CA"
    assert tokens[1].entity_type == "modified_protein" and tokens[1].is_modified is True and tokens[1].seq_index == 2
    assert tokens[2].entity_type == "ligand" and tokens[2].seq_index is None and tokens[2].atom_name == "C1"
    assert tokens[3].entity_type == "ligand" and tokens[3].seq_index is None and tokens[3].atom_name == "O1"
    assert tokens[4].entity_type == "ion" and tokens[4].res_name in ION_RES3 and tokens[4].seq_index is None

    # Safe no-op on non-GH200 hosts (and valid bool on GH200)
    assert isinstance(bind_cpu_only_numa_policy(), bool)

    # materialize_a3m plain symlink check
    plain_a3m = tmp_path / "plain.a3m"
    plain_a3m.write_text(">q\nACDE\n", encoding="utf-8")
    link_p = materialize_a3m(plain_a3m, tmp_path / "link_dir", filename="colabfold_main.a3m")
    assert link_p.is_symlink() and link_p.name == "colabfold_main.a3m"


def test_boltz2_structure_v2_token_map_authoritative():
    chains = np.array(
        [("A", 0, 0, 0, 0, 0, 2, 0, 2, 0), ("B", 3, 1, 0, 1, 2, 2, 2, 1, 0)],
        dtype=[
            ("name", "<U5"), ("mol_type", "i1"), ("entity_id", "i4"), ("sym_id", "i4"),
            ("asym_id", "i4"), ("atom_idx", "i4"), ("atom_num", "i4"), ("res_idx", "i4"),
            ("res_num", "i4"), ("cyclic_period", "i4"),
        ],
    )
    residues = np.array(
        [("ALA", 0, 0, 0, 1, 0, 0, True, True), ("SEP", 0, 1, 1, 1, 1, 1, False, True), ("ATP", 3, 2, 2, 2, 2, 2, False, True)],
        dtype=[
            ("name", "<U5"), ("res_type", "i1"), ("res_idx", "i4"), ("atom_idx", "i4"),
            ("atom_num", "i4"), ("atom_center", "i4"), ("atom_disto", "i4"),
            ("is_standard", "?"), ("is_present", "?"),
        ],
    )
    atoms = np.array(
        [("CA", (0, 0, 0), True, 90, 90), ("CA", (1, 0, 0), True, 85, 85), ("PG", (2, 0, 0), True, 80, 80), ("O1G", (3, 0, 0), True, 80, 80)],
        dtype=[("name", "<U4"), ("coords", "<f4", (3,)), ("is_present", "?"), ("bfactor", "f4"), ("plddt", "f4")],
    )

    class _Struct:
        pass

    st = _Struct()
    st.chains, st.residues, st.atoms = chains, residues, atoms
    batch = {
        "token_pad_mask": torch.tensor([[1, 1, 1, 1, 0]], dtype=torch.float32),
        "asym_id": torch.tensor([[0, 0, 1, 1, 0]], dtype=torch.long),
        "mol_type": torch.tensor([[0, 0, 3, 3, 0]], dtype=torch.long),
        "token_to_center_atom": torch.eye(4, dtype=torch.float32).unsqueeze(0).repeat(1, 1, 1),
    }
    # Pad token_to_center_atom to L_pad=5
    t2c_pad = torch.zeros(1, 5, 4)
    t2c_pad[0, :4, :4] = torch.eye(4)
    batch["token_to_center_atom"] = t2c_pad
    spec = TargetSpec(
        target_id="b2_tm",
        chains=(
            ChainSpec(chain_id="A", entity_type="protein", sequence="AX"),
            ChainSpec(chain_id="B", entity_type="ligand", ccd="ATP"),
        ),
    )
    toks = build_boltz2_token_map(st, batch, spec)
    assert len(toks) == 4
    assert toks[0].entity_type == "protein" and toks[0].seq_index == 1 and toks[0].asym_id == 0
    assert toks[1].entity_type == "modified_protein" and toks[1].is_modified is True and toks[1].seq_index == 2
    assert toks[2].entity_type == "ligand" and toks[2].atom_name == "PG" and toks[2].seq_index is None and toks[2].asym_id == 1
    assert toks[3].entity_type == "ligand" and toks[3].atom_name == "O1G" and toks[3].seq_index is None


def test_release_has_no_local_paths():
    root = Path(__file__).resolve().parents[1]
    local_path = re.compile(r"/(?:home[0-9]*|Users|scratch|mnt)/[a-zA-Z0-9_-]+/")
    for folder in ("src", "examples", "scripts", "envs"):
        for path in (root / folder).rglob("*"):
            if path.suffix in {".py", ".ipynb", ".sh", ".yml"}:
                text = path.read_text(encoding="utf-8")
                assert str(root) not in text and not local_path.search(text), path


def test_is_noop_edit_file_strict_validation(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        is_noop_edit_file(tmp_path / "does_not_exist.json")

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed JSON"):
        is_noop_edit_file(bad_json)

    non_dict = tmp_path / "list.json"
    non_dict.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        is_noop_edit_file(non_dict)

    missing_clauses = tmp_path / "missing.json"
    missing_clauses.write_text(json.dumps({"free_residues": [1]}), encoding="utf-8")
    with pytest.raises(ValueError, match="clauses"):
        is_noop_edit_file(missing_clauses)

    bad_op = _write_edit_json(
        tmp_path / "bad_op.json",
        clauses=[{"op": "xor", "anchor": 0, "partners": [1], "log_w": _make_log_w(5)}],
    )
    with pytest.raises(ValueError, match="invalid op"):
        is_noop_edit_file(bad_op)

    bad_lw = _write_edit_json(
        tmp_path / "bad_lw.json",
        clauses=[{"op": "pair", "anchor": 0, "partners": [1], "log_w": [0.0] * 10}],
    )
    with pytest.raises(ValueError, match="invalid log_w"):
        is_noop_edit_file(bad_lw)


def test_run_block_lowrank_tto_steps_one_keeps_final_iterate():
    torch.manual_seed(4)
    L, c_z = 6, 8
    asym_id = torch.zeros(L, dtype=torch.long)
    frozen_proj = nn.Linear(c_z, 64)
    for p in frozen_proj.parameters():
        p.requires_grad_(False)
    z_pre = torch.randn(L, L, c_z)
    clauses = [
        {
            "op": "pair",
            "anchor": 0,
            "partners": torch.tensor([2], dtype=torch.long),
            "log_w": torch.tensor(_make_log_w(15, sigma_bins=1.0), dtype=torch.float32),
        }
    ]
    cfg = SteeringConfig(rank=4, lr=0.05, steps=1, num_samples=1)
    adapter, metrics = run_block_lowrank_tto(
        z_pre=z_pre,
        target_dict={"clauses": clauses, "free_residues": []},
        asym_id=asym_id,
        forward_distogram_logits=lambda z_in: frozen_proj(z_in),
        steering_cfg=cfg,
    )
    assert metrics["best_step"] == 1
    assert metrics["best_loss"] == metrics["last_loss"]
    assert metrics["best_loss"] < metrics["first_loss"]
    with torch.no_grad():
        z_out = adapter(z_pre)
    assert not torch.allclose(z_out[0, 2], z_pre[0, 2])


def test_esmfold2_final_loop_hook_works_under_inference_mode(tmp_path: Path):
    torch.manual_seed(1)
    L, c_z = 5, 8

    class _TrunkBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(c_z, c_z)

        def forward(self, x, pair_attention_mask=None):
            return x + 0.1 * self.lin(x)

    class _Trunk(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([_TrunkBlock()])

        def forward(self, x, pair_attention_mask=None):
            return self.blocks[0](x, pair_attention_mask=pair_attention_mask)

    class _MockESM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.folding_trunk = _Trunk()
            self.parcae_readout = nn.Identity()
            self.parcae_coda = lambda x, pair_attention_mask=None: x
            self.distogram_head = nn.Linear(c_z, 64)

    model = _MockESM().eval()
    for p in model.parameters():
        p.requires_grad_(False)
    edit_p = _write_edit_json(
        tmp_path / "esm_inf.json",
        clauses=[{"op": "pair", "anchor": 0, "partners": [3], "log_w": _make_log_w(9)}],
    )
    cfg = SteeringConfig(rank=4, lr=0.05, steps=3, num_samples=1)
    with torch.inference_mode():
        z0 = torch.randn(1, L, L, c_z)
        pm = torch.ones(1, L, L)
        feats = {"asym_id": torch.tensor([[0, 0, 1, 1, 1]], dtype=torch.long)}
        assert z0.is_inference()
        with esmfold2_final_loop_hook(model, feats, edit_p, num_loops=1, steering_cfg=cfg) as st:
            out0 = model.folding_trunk(z0, pair_attention_mask=pm)
            out1 = model.folding_trunk(z0, pair_attention_mask=pm)
    assert st["calls"] == 2 and st["fired"] is True and st["fired_at"] == 1
    assert st["tto_metrics"]["best_loss"] < st["tto_metrics"]["first_loss"]
    assert not torch.allclose(out1, out0)


def test_mol1_summary_json_matching_and_50bin_plddt(tmp_path: Path):
    # 50-bin logits peaked at bin 49 => expected pLDDT near 99.0
    logits_50 = torch.full((2, 4, 50), -20.0)
    logits_50[0, :, 49] = 20.0
    logits_50[1, :, 0] = 20.0
    pl0 = decode_mol1_plddt(logits_50, sample_idx=0)
    pl1 = decode_mol1_plddt(logits_50, sample_idx=1)
    assert pl0 is not None and pl0.shape == (4,) and np.allclose(pl0, 99.0, atol=1e-2)
    assert pl1 is not None and pl1.shape == (4,) and np.allclose(pl1, 1.0, atol=1e-2)

    # 1:1 per-sample summary JSON matching
    pred_dir = tmp_path / "preds"
    pred_dir.mkdir()
    (pred_dir / "t1_summary_confidence_sample_0.json").write_text(json.dumps({"ranking_score": 0.88}))
    (pred_dir / "t1_summary_confidence_sample_1.json").write_text(json.dumps({"ranking_score": 0.62}))
    scores = extract_mol1_sample_scores(
        pred_dir,
        "t1",
        {"summary_confidence": [{"ranking_score": 0.1}, {"ranking_score": 0.9}]},
        n_samples=2,
    )
    assert scores == [0.88, 0.62]

    # Unsorted pred_dict fallback without per-sample JSONs must raise RuntimeError
    with pytest.raises(RuntimeError, match="Unsorted"):
        extract_mol1_sample_scores(
            tmp_path / "empty",
            "t1",
            {"summary_confidence": [{"ranking_score": 0.1}, {"ranking_score": 0.9}]},
            n_samples=2,
        )


def test_protenix_confidence_signature_and_no_silent_fallback():
    captured_kwargs: dict[str, Any] = {}

    class _Cfg:
        class loss:
            distogram = {"min_bin": 2.3125, "max_bin": 21.6875, "no_bins": 64}

    class _Model(nn.Module):
        configs = _Cfg()
        distogram_head = nn.Linear(4, 64)

    class _SampleConf:
        @staticmethod
        def get_bin_params(d):
            return {"min_bin": d["min_bin"], "max_bin": d["max_bin"], "no_bins": d["no_bins"]}

        @staticmethod
        def compute_contact_prob(distogram_logits, **kw):
            return torch.full((3, 3), 0.42)

        @staticmethod
        def compute_full_data_and_summary(**kw):
            captured_kwargs.update(kw)
            # Exact native return order: (summary_confidence, full_data)
            return [{"ranking_score": 0.77}, {"ptm": 0.65}], {"full": True}

    feat = {
        "asym_id": torch.zeros(3, dtype=torch.long),
        "has_frame": torch.ones(3, dtype=torch.bool),
        "atom_to_token_idx": torch.tensor([0, 1, 2], dtype=torch.long),
        "is_ligand": torch.tensor([0, 0, 1], dtype=torch.long),
    }
    scores = compute_protenix_summary_confidence(
        _Model(),
        _SampleConf(),
        feat,
        torch.zeros(3, 3, 4),
        torch.zeros(2, 3, 3),
        torch.zeros(2, 3, 3, 64),
        torch.zeros(2, 3, 50),
        torch.zeros(2, 3, 3, 64),
        n_cycles=1,
        n_samples=2,
    )
    assert scores == [0.77, 0.65]
    assert "atom_is_polymer" in captured_kwargs and "atom_to_tokatom_idx" not in captured_kwargs
    assert torch.equal(captured_kwargs["atom_is_polymer"], torch.tensor([1, 1, 0], dtype=torch.long))
    assert float(captured_kwargs["contact_probs"][0, 0].item()) == pytest.approx(0.42)

    with pytest.raises(RuntimeError):
        extract_protenix_summary_scores([{"plddt": 0.9}], n_samples=1)


def test_boltz2_checkpoint_override_path_resolution(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("TALKFOLD_BOLTZ2_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("TALKFOLD_BOLTZ2_CKPT", str(tmp_path / "custom.ckpt"))
    paths = resolve_backbone_paths("boltz2")
    assert paths["checkpoint"] == str(tmp_path / "custom.ckpt")

    # Boltz2Runner.__init__ honors explicit checkpoint override over cache_dir/boltz2_conf.ckpt
    (tmp_path / "cache").mkdir(exist_ok=True)
    with pytest.raises(FileNotFoundError, match="custom.ckpt"):
        Boltz2Runner(cache_dir=tmp_path / "cache", checkpoint=tmp_path / "custom.ckpt", device="cpu")


def test_token_map_preserves_missing_loops_insertion_codes_and_rejects_ambiguity():
    arr = struc.AtomArray(5)
    arr.chain_id = np.array(["A", "A", "A", "A", "A"])
    arr.res_id = np.array([1, 10, 10, 10, 25])
    arr.res_name = np.array(["ALA", "GLY", "SER", "THR", "VAL"])
    arr.atom_name = np.array(["CA", "CA", "CA", "CA", "CA"])
    arr.set_annotation("ins_code", np.array(["", "", "A", "B", ""]))
    toks = build_token_map_from_atom_array(arr)
    assert len(toks) == 5
    # Missing-loop jump (1 -> 10 -> 25) and insertion codes (10, 10A, 10B) preserved distinctly.
    assert [t.seq_index for t in toks] == [1, 10, 10, 10, 25]
    assert [t.res_name for t in toks] == ["ALA", "GLY", "SER", "THR", "VAL"]

    # Ambiguous atom_to_token_idx mixing residue 1 and residue 10 must raise ValueError.
    with pytest.raises(ValueError, match="Ambiguous atom_to_token_idx"):
        build_token_map_from_atom_array(arr, atom_to_token_idx=np.array([0, 0, 1, 2, 3]), expected_L=4)

    # Length mismatch must raise ValueError.
    with pytest.raises(ValueError, match="length"):
        build_token_map_from_atom_array(arr, atom_to_token_idx=np.array([0, 1, 2]), expected_L=3)


def test_mol1_dump_baseline_matches_ranked_cif_to_unsorted_raw_tensors(tmp_path: Path):
    import biotite.structure.io.pdbx as pdbx

    tid = "mol1_rank_test"
    seed = 42
    out_dir = tmp_path / "base_out"
    pred_dir = out_dir / tid / f"seed_{seed}" / "predictions"
    pred_dir.mkdir(parents=True)

    # 3 residues (3 CA atoms) with 3 generated poses in unsorted order [0.4, 0.6, 0.9]
    base_arr = struc.AtomArray(3)
    base_arr.chain_id = np.array(["A", "A", "A"])
    base_arr.res_id = np.array([1, 2, 3])
    base_arr.res_name = np.array(["ALA", "GLY", "VAL"])
    base_arr.atom_name = np.array(["CA", "CA", "CA"])
    base_arr.element = np.array(["C", "C", "C"])

    raw_coords = np.array(
        [
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],     # gen 0 (score 0.4)
            [[10.0, 0.0, 0.0], [11.0, 0.0, 0.0], [12.0, 0.0, 0.0]],  # gen 1 (score 0.6)
            [[20.0, 5.0, 1.0], [21.0, 5.0, 1.0], [22.0, 5.0, 1.0]],  # gen 2 (score 0.9 -> ranked sample_0.cif!)
        ],
        dtype=np.float32,
    )
    # 50-bin pLDDT logits peaked at distinct bins per generated sample
    raw_plddt = torch.full((3, 3, 50), -20.0)
    raw_plddt[0, :, 10] = 20.0  # ~21%
    raw_plddt[1, :, 25] = 20.0  # ~51%
    raw_plddt[2, :, 45] = 20.0  # ~91%

    # Dumper writes ranked order: sample_0 <- gen 2 (0.9), sample_1 <- gen 1 (0.6), sample_2 <- gen 0 (0.4)
    ranked_order = [(2, 0.9), (1, 0.6), (0, 0.4)]
    for s_idx, (gen_i, score_v) in enumerate(ranked_order):
        arr_i = base_arr.copy()
        arr_i.coord = raw_coords[gen_i]
        cf = pdbx.CIFFile()
        pdbx.set_structure(cf, arr_i, data_block=tid)
        cf.write(str(pred_dir / f"{tid}_sample_{s_idx}.cif"))
        (pred_dir / f"{tid}_summary_confidence_sample_{s_idx}.json").write_text(
            json.dumps({"ranking_score": score_v}), encoding="utf-8"
        )

    class _DummyHead:
        linear = nn.Linear(4, 64)

    class _DummyModel:
        distogram_head = _DummyHead()

    mock_cap = {
        "model": _DummyModel(),
        "z_trunk": torch.zeros(3, 3, 4),
        "data": {
            "input_feature_dict": {
                "asym_id": torch.zeros(3, dtype=torch.long),
                "atom_to_token_idx": torch.tensor([0, 1, 2], dtype=torch.long),
                "is_protein": torch.ones(3, dtype=torch.bool),
            }
        },
        "atom_array": base_arr,
        "pred_dict": {
            "coordinate": torch.from_numpy(raw_coords),
            "plddt": raw_plddt,
            "summary_confidence": [
                {"ranking_score": 0.4},
                {"ranking_score": 0.6},
                {"ranking_score": 0.9},
            ],
        },
    }

    runner = object.__new__(Mol1Runner)
    runner.device = torch.device("cpu")
    runner.use_msa = False
    runner._bin_edges, runner._bin_centers = of3_distogram_bins()
    runner._run_mol1_job = lambda *a, **kw: mock_cap  # type: ignore[method-assign]

    spec = TargetSpec(
        target_id=tid,
        chains=(ChainSpec(chain_id="A", entity_type="protein", sequence="AGV"),),
    )
    cache = runner.dump_baseline(spec, out_dir, seed=seed, num_samples=3)
    assert cache.ranking_score == pytest.approx(0.9)
    assert np.max(np.abs(cache.x0_arrays["coords_ca"] - raw_coords[2])) < 1e-3
    assert np.allclose(cache.x0_arrays["plddt"], 91.0, atol=0.1)
    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["best_sample_idx"] == 0 and meta["raw_best_sample_idx"] == 2
    assert meta["ranking_scores"] == [0.9, 0.6, 0.4]

    # Direct mismatch raises RuntimeError
    with pytest.raises(RuntimeError, match="do not match"):
        match_mol1_raw_sample_index(raw_coords[2] + 10.0, raw_coords, tol_a=5e-2)


def test_mol1_fallback_config_deep_update_and_cli_priority(monkeypatch: pytest.MonkeyPatch):
    import shlex
    import sys
    import types

    from talkfold.backbones.mol1 import _load_mol1_inference_config

    fake_mol = types.ModuleType("mol")
    fake_cfg = types.ModuleType("mol.config")
    fake_base = types.ModuleType("mol.config.base")
    fake_base.configs = {
        "model_name": "mol-1-base",
        "model": {
            "N_cycle": 10,
            "pairmixer_stack": {"n_blocks": 8, "c_z": 128},
            "pairformer": {"n_blocks": 40, "c_z": 128},
            "keep_sibling": True,
        },
        "sample_diffusion": {"N_sample": 1, "N_step": 200},
    }
    fake_data = types.ModuleType("mol.config.data")
    fake_data.data_configs = {"use_msa": True}
    fake_inf = types.ModuleType("mol.config.inference")
    fake_inf.inference_configs = {"dtype": "bf16"}
    fake_mt = types.ModuleType("mol.config.model_type")
    fake_mt.model_configs = {
        "mol-1-base": {
            "model": {
                "N_cycle": 20,
                "pairmixer_stack": {"c_z": 448},
                "pairformer": {"c_z": 320},
            },
            "sample_diffusion": {"N_sample": 3},
        }
    }
    fake_parser = types.ModuleType("mol.config.parser")

    class _NS(dict):
        def __getattr__(self, k: str) -> Any:
            val = self[k]
            return _NS(val) if isinstance(val, dict) and not isinstance(val, _NS) else val

    def _fake_parse_configs(configs: dict[str, Any], arg_str: str = "", fill_required_with_null: bool = True):
        import copy as _copy

        out = _copy.deepcopy(configs)
        toks = shlex.split(arg_str)
        i = 0
        while i < len(toks):
            if toks[i].startswith("--") and i + 1 < len(toks):
                key_path = toks[i][2:].split(".")
                raw_v = toks[i + 1]
                val: Any = int(raw_v) if raw_v.isdigit() else raw_v
                cur = out
                for part in key_path[:-1]:
                    cur = cur.setdefault(part, {})
                cur[key_path[-1]] = val
                i += 2
            else:
                i += 1
        return _NS(out)

    fake_parser.parse_configs = _fake_parse_configs

    # Block mol.constraint.config and mol.runner.inference so fallback path runs.
    monkeypatch.setitem(sys.modules, "mol", fake_mol)
    monkeypatch.setitem(sys.modules, "mol.constraint", None)
    monkeypatch.setitem(sys.modules, "mol.constraint.config", None)
    monkeypatch.setitem(sys.modules, "mol.runner", None)
    monkeypatch.setitem(sys.modules, "mol.runner.inference", None)
    monkeypatch.setitem(sys.modules, "mol.config", fake_cfg)
    monkeypatch.setitem(sys.modules, "mol.config.base", fake_base)
    monkeypatch.setitem(sys.modules, "mol.config.data", fake_data)
    monkeypatch.setitem(sys.modules, "mol.config.inference", fake_inf)
    monkeypatch.setitem(sys.modules, "mol.config.model_type", fake_mt)
    monkeypatch.setitem(sys.modules, "mol.config.parser", fake_parser)

    parsed = _load_mol1_inference_config(
        ["--model.N_cycle", "1", "--sample_diffusion.N_sample", "5"]
    )
    assert parsed["model"]["pairmixer_stack"] == {"n_blocks": 8, "c_z": 448}
    assert parsed["model"]["pairformer"] == {"n_blocks": 40, "c_z": 320}
    assert parsed["model"]["keep_sibling"] is True
    assert parsed["model"]["N_cycle"] == 1
    assert parsed["sample_diffusion"]["N_sample"] == 5
    assert parsed["sample_diffusion"]["N_step"] == 200
    assert parsed["dtype"] == "bf16"
