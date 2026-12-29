"""Memory-lean block-local symmetric low-rank residual adapter for pair representations."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


class _BlockLocalLowRankFn(torch.autograd.Function):
    """Row-chunked exact forward & backward for BlockLocalLowRankAdapter.

    Computes `z_out = z_pre + M * 0.5 * (U V^T + V U^T)` without materializing full
    `(L, L, c_z)` float32 intermediates. Supports both 3D `(L, L, c_z)` and 4D
    `(B, L, L, c_z)` tensors with a symmetric `(L, L, 1)` support mask `M`.
    """

    @staticmethod
    def forward(
        ctx: Any,
        z_pre: torch.Tensor,
        U: torch.Tensor,
        V: torch.Tensor,
        mask: torch.Tensor,
        row_chunk: int = 256,
    ) -> torch.Tensor:
        if z_pre.ndim not in (3, 4):
            raise ValueError(f"Expected 3D or 4D z_pre, got shape={tuple(z_pre.shape)}")
        ctx.save_for_backward(U, V, mask)
        ctx.row_chunk = max(1, int(row_chunk))
        orig_dtype = z_pre.dtype
        L = int(U.shape[0])
        out = torch.empty_like(z_pre)
        U_f = U.float()
        V_f = V.float()
        M_f = mask.float()
        is_4d = z_pre.ndim == 4
        for i0 in range(0, L, ctx.row_chunk):
            i1 = min(L, i0 + ctx.row_chunk)
            uv = torch.einsum("irk,jrk->ijk", U_f[i0:i1], V_f) + torch.einsum(
                "irk,jrk->ijk", V_f[i0:i1], U_f
            )
            delta = (0.5 * M_f[i0:i1]) * uv
            if is_4d:
                out[:, i0:i1, :, :] = (
                    z_pre[:, i0:i1, :, :].float() + delta.unsqueeze(0)
                ).to(dtype=orig_dtype)
            else:
                out[i0:i1, :, :] = (z_pre[i0:i1, :, :].float() + delta).to(dtype=orig_dtype)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):
        U, V, mask = ctx.saved_tensors
        row_chunk = ctx.row_chunk
        grad_z_pre = grad_out if ctx.needs_input_grad[0] else None
        need_u = bool(ctx.needs_input_grad[1])
        need_v = bool(ctx.needs_input_grad[2])
        if not (need_u or need_v):
            return grad_z_pre, None, None, None, None

        L = int(U.shape[0])
        U_f = U.float()
        V_f = V.float()
        M_f = mask.float()
        grad_U = torch.empty_like(U_f) if need_u else None
        grad_V = torch.empty_like(V_f) if need_v else None
        is_4d = grad_out.ndim == 4
        for i0 in range(0, L, row_chunk):
            i1 = min(L, i0 + row_chunk)
            if is_4d:
                g_row = grad_out[:, i0:i1, :, :].float().sum(dim=0)
                g_col = grad_out[:, :, i0:i1, :].float().sum(dim=0).transpose(0, 1)
            else:
                g_row = grad_out[i0:i1, :, :].float()
                g_col = grad_out[:, i0:i1, :].float().transpose(0, 1)
            # Because M is symmetric, UV^T and VU^T contribute 0.5 * M[i,j] * (g[i,j] + g[j,i]).
            gs = (0.5 * M_f[i0:i1]) * (g_row + g_col)
            if grad_U is not None:
                grad_U[i0:i1] = torch.einsum("ijk,jrk->irk", gs, V_f)
            if grad_V is not None:
                grad_V[i0:i1] = torch.einsum("ijk,jrk->irk", gs, U_f)
        if grad_U is not None:
            grad_U = grad_U.to(dtype=U.dtype)
        if grad_V is not None:
            grad_V = grad_V.to(dtype=V.dtype)
        return grad_z_pre, grad_U, grad_V, None, None


class BlockLocalLowRankAdapter(nn.Module):
    """Block-local symmetric rank-r residual adapter on `z_pre` only.

        z_out = z_pre + M * 0.5 * (U V^T + V U^T),   U ~ N(0, 1e-3), V = 0

    Supports both unbatched `(L, L, c_z)` (Mol-1 / Protenix) and batched `(B, L, L, c_z)`
    (OpenFold3 / Boltz-2 / ESMFold2) pair tensors.
    """

    def __init__(
        self,
        c_z: int,
        L: int,
        support_mask: torch.Tensor,
        rank: int = 8,
        row_chunk: int = 256,
    ) -> None:
        super().__init__()
        self.c_z = int(c_z)
        self.L = int(L)
        self.rank = int(rank)
        self.row_chunk = max(1, int(row_chunk))
        self.U = nn.Parameter(torch.randn(self.L, self.rank, self.c_z, dtype=torch.float32) * 1e-3)
        self.V = nn.Parameter(torch.zeros(self.L, self.rank, self.c_z, dtype=torch.float32))
        m = support_mask.float().reshape(self.L, self.L)
        m = torch.clamp(0.5 * (m + m.transpose(0, 1)), 0.0, 1.0)
        self.register_buffer("mask", m[:, :, None])  # (L, L, 1)

    def forward(self, z_pre: torch.Tensor) -> torch.Tensor:
        return _BlockLocalLowRankFn.apply(z_pre, self.U, self.V, self.mask, self.row_chunk)


def build_block_local_support_mask(
    L: int,
    asym_id: torch.Tensor | None = None,
    *,
    clauses: list[dict[str, Any]] | None = None,
    active_intra_pairs: torch.Tensor | None = None,
    active_inter_pairs: torch.Tensor | None = None,
    free_residues: list[int] | torch.Tensor | None = None,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Build hybrid symmetric support mask `M = M_auto | M_free` of shape `(L, L)` (float32).

    - Intra-chain `M_auto` (`asym[i] == asym[j]`): 1 iff `i` or `j` participates in an
      intra-chain constraint.
    - Inter-chain `M_auto` (`asym[i] != asym[j]`): 1 iff chain-pair block `(asym[i], asym[j])`
      has at least one active inter-chain constraint.
    - Intra-chain `M_free`: 1 iff `asym[i] == asym[j]` and (`i` or `j` in `free_residues`).
    - Untouched chains / chain pairs remain strictly `0.0`.
    """
    if device is None:
        if asym_id is not None:
            device = asym_id.device
        elif active_intra_pairs is not None:
            device = active_intra_pairs.device
        elif active_inter_pairs is not None:
            device = active_inter_pairs.device
        else:
            device = torch.device("cpu")

    if asym_id is None:
        cid = torch.zeros((L,), device=device, dtype=torch.long)
    else:
        cid = asym_id.to(device=device, dtype=torch.long).reshape(-1)
        if int(cid.shape[0]) != L:
            raise ValueError(f"asym_id length {int(cid.shape[0])} != L={L}")

    same_chain = cid[:, None] == cid[None, :]
    guided_intra = torch.zeros((L,), device=device, dtype=torch.bool)
    active_inter_mat = torch.zeros((L, L), device=device, dtype=torch.bool)

    if clauses:
        for c in clauses:
            i = int(c["anchor"])
            partners = c["partners"]
            if isinstance(partners, torch.Tensor):
                p_list = partners.detach().cpu().tolist()
            else:
                p_list = [int(x) for x in partners]
            if not p_list:
                continue
            p_t = torch.tensor(p_list, device=device, dtype=torch.long)
            same_i = cid[p_t] == cid[i]
            if bool(same_i.any().item()):
                guided_intra[i] = True
                guided_intra[p_t[same_i]] = True
            diff_i = ~same_i
            if bool(diff_i.any().item()):
                active_inter_mat[i, p_t[diff_i]] = True
                active_inter_mat[p_t[diff_i], i] = True

    if active_intra_pairs is not None:
        ai = active_intra_pairs.to(device=device, dtype=torch.bool)
        ai = (ai | ai.transpose(0, 1)) & same_chain
        guided_intra |= ai.any(dim=-1)

    if active_inter_pairs is not None:
        ae = active_inter_pairs.to(device=device, dtype=torch.bool)
        ae = (ae | ae.transpose(0, 1)) & (~same_chain)
        active_inter_mat |= ae

    m_intra = same_chain & (guided_intra[:, None] | guided_intra[None, :])

    m_inter = torch.zeros((L, L), device=device, dtype=torch.bool)
    if bool(active_inter_mat.any().item()):
        uniq_c = torch.unique(cid)
        chain_masks = [cid == c for c in uniq_c]
        for idx1 in range(len(chain_masks)):
            m1 = chain_masks[idx1]
            for idx2 in range(idx1 + 1, len(chain_masks)):
                m2 = chain_masks[idx2]
                if bool(active_inter_mat[m1][:, m2].any().item()):
                    m_inter |= (m1[:, None] & m2[None, :]) | (m2[:, None] & m1[None, :])

    m_free = torch.zeros((L, L), device=device, dtype=torch.bool)
    if free_residues is not None:
        if isinstance(free_residues, torch.Tensor):
            f_list = free_residues.detach().cpu().tolist()
        else:
            f_list = [int(x) for x in free_residues]
        valid_f = [r for r in f_list if 0 <= r < L]
        if valid_f:
            f_mask = torch.zeros((L,), device=device, dtype=torch.bool)
            f_mask[torch.tensor(valid_f, device=device, dtype=torch.long)] = True
            m_free = same_chain & (f_mask[:, None] | f_mask[None, :])

    return (m_intra | m_inter | m_free).float()
