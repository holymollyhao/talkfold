"""Mol-1 frozen co-folding backbone runner with GH200 NUMA offload and large-L streaming."""

from __future__ import annotations

import contextlib
import copy
import ctypes
import ctypes.util
import json
import math
import shlex
import shutil
import tempfile
import threading
import time
from collections.abc import Mapping, MutableMapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as ckpt_utils

from talkfold.backbones.base import (
    BackboneRunner,
    BaselineCache,
    RolloutOutput,
    build_protenix_family_input_json,
    build_token_map_from_atom_array,
    chain_entity_type_map,
    copy_baseline_noop,
    default_device,
    extract_cif_plddt_and_atoms,
    extract_x0_from_token_map,
    save_baseline_cache,
    seed_everything,
    write_confidence_json,
)
from talkfold.steering.bins import of3_distogram_bins
from talkfold.steering.losses import is_noop_edit_file, load_edit_json, run_block_lowrank_tto
from talkfold.types import SteeringConfig, TargetSpec

_NUMA_INIT_DONE = False
_NUMA_CPU_NODE_STR: str | None = None
_NUMA_LIB: Any = None
_NUMA_BOUND_THREADS: set[int] = set()
_NUMA_LOCK = threading.Lock()


def bind_cpu_only_numa_policy() -> bool:
    """Bind calling thread host allocations to CPU-bearing NUMA nodes on GH200-style hosts.

    Safely no-ops (returning False) on hosts without memory-only GPU NUMA nodes or libnuma.
    """
    global _NUMA_INIT_DONE, _NUMA_CPU_NODE_STR, _NUMA_LIB
    tid = threading.get_ident()
    if tid in _NUMA_BOUND_THREADS:
        return _NUMA_LIB is not None and _NUMA_CPU_NODE_STR is not None
    with _NUMA_LOCK:
        if not _NUMA_INIT_DONE:
            _NUMA_INIT_DONE = True
            node_root = Path("/sys/devices/system/node")
            if node_root.exists():
                cpu_nodes: list[int] = []
                mem_only_nodes: list[int] = []
                for p in sorted(node_root.glob("node[0-9]*")):
                    try:
                        nid = int(p.name[4:])
                    except ValueError:
                        continue
                    cpulist_p = p / "cpulist"
                    cpulist = cpulist_p.read_text(encoding="utf-8").strip() if cpulist_p.exists() else ""
                    if cpulist:
                        cpu_nodes.append(nid)
                    else:
                        mem_only_nodes.append(nid)
                if cpu_nodes and mem_only_nodes:
                    try:
                        lib_name = ctypes.util.find_library("numa") or "libnuma.so.1"
                        libnuma = ctypes.CDLL(lib_name)
                        if libnuma.numa_available() >= 0:
                            libnuma.numa_parse_nodestring.argtypes = [ctypes.c_char_p]
                            libnuma.numa_parse_nodestring.restype = ctypes.c_void_p
                            libnuma.numa_set_membind.argtypes = [ctypes.c_void_p]
                            libnuma.numa_set_membind.restype = None
                            libnuma.numa_bitmask_free.argtypes = [ctypes.c_void_p]
                            libnuma.numa_bitmask_free.restype = None
                            _NUMA_LIB = libnuma
                            _NUMA_CPU_NODE_STR = ",".join(str(n) for n in cpu_nodes)
                    except Exception:
                        _NUMA_LIB = None
                        _NUMA_CPU_NODE_STR = None
        if _NUMA_LIB is not None and _NUMA_CPU_NODE_STR is not None:
            try:
                mask = _NUMA_LIB.numa_parse_nodestring(_NUMA_CPU_NODE_STR.encode("ascii"))
                if mask:
                    _NUMA_LIB.numa_set_membind(mask)
                    _NUMA_LIB.numa_bitmask_free(mask)
            except Exception:
                pass
        _NUMA_BOUND_THREADS.add(tid)
        return _NUMA_LIB is not None and _NUMA_CPU_NODE_STR is not None


def save_on_cpu_bound():
    """Autograd saved-tensor offload hook enforcing per-thread CPU-only NUMA binding."""

    def _pack(x: torch.Tensor):
        if x.is_cuda:
            bind_cpu_only_numa_policy()
            return (x.device, x.detach().to("cpu", non_blocking=False))
        return (None, x)

    def _unpack(packed):
        dev, t = packed
        return t.to(dev) if dev is not None else t

    return torch.autograd.graph.saved_tensors_hooks(_pack, _unpack)


class _ChunkedTriMulResidualFn(torch.autograd.Function):
    """Exact channel- and row-chunked `z + tri_mul(z)` saving only `z_in`."""

    @staticmethod
    def _compute_ab_chunk(
        z_in: torch.Tensor,
        mod: nn.Module,
        mask: torch.Tensor | None,
        c0: int,
        c1: int,
        row_chunk: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        L = int(z_in.shape[0])
        dc = c1 - c0
        w_ap, b_ap = mod.linear_a_p.weight[c0:c1], (None if mod.linear_a_p.bias is None else mod.linear_a_p.bias[c0:c1])
        w_ag, b_ag = mod.linear_a_g.weight[c0:c1], (None if mod.linear_a_g.bias is None else mod.linear_a_g.bias[c0:c1])
        w_bp, b_bp = mod.linear_b_p.weight[c0:c1], (None if mod.linear_b_p.bias is None else mod.linear_b_p.bias[c0:c1])
        w_bg, b_bg = mod.linear_b_g.weight[c0:c1], (None if mod.linear_b_g.bias is None else mod.linear_b_g.bias[c0:c1])
        a_c = torch.empty((L, L, dc), device=z_in.device, dtype=z_in.dtype)
        b_c = torch.empty((L, L, dc), device=z_in.device, dtype=z_in.dtype)
        for i0 in range(0, L, row_chunk):
            i1 = min(L, i0 + row_chunk)
            zn = mod.layer_norm_in(z_in[i0:i1])
            m = None if mask is None else mask[i0:i1].unsqueeze(-1)
            av = torch.sigmoid(F.linear(zn, w_ag, b_ag)) * F.linear(zn, w_ap, b_ap)
            bv = torch.sigmoid(F.linear(zn, w_bg, b_bg)) * F.linear(zn, w_bp, b_bp)
            if m is not None:
                av = av * m
                bv = bv * m
            a_c[i0:i1] = av.to(dtype=z_in.dtype)
            b_c[i0:i1] = bv.to(dtype=z_in.dtype)
        return a_c, b_c

    @staticmethod
    def _compute_x(
        z_in: torch.Tensor,
        mod: nn.Module,
        mask: torch.Tensor | None,
        c_chunk: int,
        row_chunk: int,
        offload_x: bool = False,
    ) -> torch.Tensor:
        L = int(z_in.shape[0])
        c_h = int(mod.c_hidden)
        if offload_x:
            bind_cpu_only_numa_policy()
        x_dev = torch.device("cpu") if offload_x else z_in.device
        x = torch.empty((L, L, c_h), device=x_dev, dtype=z_in.dtype)
        for c0 in range(0, c_h, c_chunk):
            c1 = min(c_h, c0 + c_chunk)
            a_c, b_c = _ChunkedTriMulResidualFn._compute_ab_chunk(z_in, mod, mask, c0, c1, row_chunk)
            ac, bc = a_c.permute(2, 0, 1), b_c.permute(2, 0, 1)
            p_c = torch.matmul(ac, bc.transpose(-1, -2)) if mod._outgoing else torch.matmul(ac.transpose(-1, -2), bc)
            p_out = p_c.permute(1, 2, 0).to(dtype=z_in.dtype)
            if offload_x:
                p_out = p_out.contiguous().cpu()
            x[..., c0:c1] = p_out
            del a_c, b_c, ac, bc, p_c, p_out
        return x

    @staticmethod
    def forward(
        ctx: Any,
        z_in: torch.Tensor,
        mod: nn.Module,
        mask: torch.Tensor | None,
        c_chunk: int = 64,
        row_chunk: int = 256,
    ) -> torch.Tensor:
        ctx.save_for_backward(z_in)
        ctx.mod, ctx.mask = mod, mask
        ctx.c_chunk, ctx.row_chunk = int(c_chunk), int(row_chunk)
        L, c_h = int(z_in.shape[0]), int(mod.c_hidden)
        use_amp = z_in.is_cuda and z_in.dtype == torch.bfloat16
        offload_x = bool(z_in.is_cuda and (L * L * c_h * z_in.element_size() >= 4 * 1024**3))
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            x = _ChunkedTriMulResidualFn._compute_x(z_in, mod, mask, ctx.c_chunk, ctx.row_chunk, offload_x=offload_x)
            out = torch.empty_like(z_in)
            for i0 in range(0, L, ctx.row_chunk):
                i1 = min(L, i0 + ctx.row_chunk)
                zn = mod.layer_norm_in(z_in[i0:i1])
                xr = x[i0:i1].to(device=z_in.device) if offload_x else x[i0:i1]
                upd = mod.linear_z(mod.layer_norm_out(xr)) * torch.sigmoid(mod.linear_g(zn))
                out[i0:i1] = (z_in[i0:i1] + upd).to(dtype=z_in.dtype)
                del zn, xr, upd
            del x
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):
        (z_in,) = ctx.saved_tensors
        mod, mask, c_chunk, row_chunk = ctx.mod, ctx.mask, ctx.c_chunk, ctx.row_chunk
        L, c_h = int(z_in.shape[0]), int(mod.c_hidden)
        use_amp = z_in.is_cuda and z_in.dtype == torch.bfloat16
        offload_x = bool(z_in.is_cuda and (L * L * c_h * z_in.element_size() >= 4 * 1024**3))
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            x = _ChunkedTriMulResidualFn._compute_x(z_in, mod, mask, c_chunk, row_chunk, offload_x=offload_x)
        grad_z = grad_out.clone()
        for i0 in range(0, L, row_chunk):
            i1 = min(L, i0 + row_chunk)
            with torch.enable_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                zr = z_in[i0:i1].detach().requires_grad_(True)
                xr_src = x[i0:i1].to(device=z_in.device) if offload_x else x[i0:i1]
                xr = xr_src.detach().requires_grad_(True)
                zn = mod.layer_norm_in(zr)
                upd = mod.linear_z(mod.layer_norm_out(xr)) * torch.sigmoid(mod.linear_g(zn))
                gz_r, gx_r = torch.autograd.grad(upd, (zr, xr), grad_out[i0:i1])
            grad_z[i0:i1].add_(gz_r.to(dtype=grad_z.dtype))
            x[i0:i1] = gx_r.to(device=x.device, dtype=x.dtype)
            del zr, xr_src, xr, zn, upd, gz_r, gx_r
        for c0 in range(0, c_h, c_chunk):
            c1 = min(c_h, c0 + c_chunk)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                a_c, b_c = _ChunkedTriMulResidualFn._compute_ab_chunk(z_in, mod, mask, c0, c1, row_chunk)
                ac, bc = a_c.permute(2, 0, 1), b_c.permute(2, 0, 1)
                gp_src = x[..., c0:c1]
                if offload_x:
                    gp_src = gp_src.contiguous().to(device=z_in.device)
                gp = gp_src.permute(2, 0, 1)
                if mod._outgoing:
                    g_ac, g_bc = torch.matmul(gp, bc), torch.matmul(gp.transpose(-1, -2), ac)
                else:
                    g_ac, g_bc = torch.matmul(bc, gp.transpose(-1, -2)), torch.matmul(ac, gp)
                ga_c, gb_c = g_ac.permute(1, 2, 0).contiguous(), g_bc.permute(1, 2, 0).contiguous()
                del a_c, b_c, ac, bc, gp_src, gp, g_ac, g_bc
            w_ap, b_ap = mod.linear_a_p.weight[c0:c1], (None if mod.linear_a_p.bias is None else mod.linear_a_p.bias[c0:c1])
            w_ag, b_ag = mod.linear_a_g.weight[c0:c1], (None if mod.linear_a_g.bias is None else mod.linear_a_g.bias[c0:c1])
            w_bp, b_bp = mod.linear_b_p.weight[c0:c1], (None if mod.linear_b_p.bias is None else mod.linear_b_p.bias[c0:c1])
            w_bg, b_bg = mod.linear_b_g.weight[c0:c1], (None if mod.linear_b_g.bias is None else mod.linear_b_g.bias[c0:c1])
            for i0 in range(0, L, row_chunk):
                i1 = min(L, i0 + row_chunk)
                with torch.enable_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    zr = z_in[i0:i1].detach().requires_grad_(True)
                    zn = mod.layer_norm_in(zr)
                    m = None if mask is None else mask[i0:i1].unsqueeze(-1)
                    av = torch.sigmoid(F.linear(zn, w_ag, b_ag)) * F.linear(zn, w_ap, b_ap)
                    bv = torch.sigmoid(F.linear(zn, w_bg, b_bg)) * F.linear(zn, w_bp, b_bp)
                    if m is not None:
                        av = av * m
                        bv = bv * m
                    (gz_r,) = torch.autograd.grad((av, bv), (zr,), (ga_c[i0:i1], gb_c[i0:i1]))
                grad_z[i0:i1].add_(gz_r.to(dtype=grad_z.dtype))
                del zr, zn, av, bv, gz_r
            del ga_c, gb_c
        del x
        return grad_z, None, None, None, None


class _ChunkedTriAttResidualFn(torch.autograd.Function):
    """Exact row-streamed `z + tri_att(z)` saving only `z_in`."""

    @staticmethod
    def _compute_tb(z_view: torch.Tensor, ta_mod: nn.Module, ln_chunk: int = 256) -> torch.Tensor:
        L = int(z_view.shape[-3])
        n_heads = int(ta_mod.linear.weight.shape[0])
        tb = torch.empty((1, n_heads, L, L), device=z_view.device, dtype=z_view.dtype)
        for r0 in range(0, L, ln_chunk):
            r1 = min(L, r0 + ln_chunk)
            xr = ta_mod.layer_norm(z_view[r0:r1].contiguous())
            tb[0, :, r0:r1, :] = ta_mod.linear(xr).movedim(-1, -3).to(dtype=z_view.dtype)
        return tb

    @staticmethod
    def forward(
        ctx: Any,
        z_in: torch.Tensor,
        ta_mod: nn.Module,
        mask: torch.Tensor | None,
        row_chunk: int = 16,
        transpose_wrap: bool = False,
        ta_impl: str = "torch",
        all_ones_mask: bool = False,
    ) -> torch.Tensor:
        ctx.save_for_backward(z_in)
        ctx.ta_mod, ctx.mask = ta_mod, mask
        ctx.row_chunk = int(row_chunk)
        ctx.transpose_wrap = bool(transpose_wrap)
        ctx.ta_impl = str(ta_impl)
        ctx.all_ones_mask = bool(all_ones_mask)
        use_amp = z_in.is_cuda and z_in.dtype == torch.bfloat16
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            need_t = ctx.transpose_wrap ^ (not ta_mod.starting)
            z_view = z_in.transpose(-2, -3) if need_t else z_in
            m_in = None if (all_ones_mask or mask is None) else (mask.transpose(-1, -2) if need_t else mask)
            tb = _ChunkedTriAttResidualFn._compute_tb(z_view, ta_mod)
            n_rows = int(z_view.shape[-3])
            out = torch.empty_like(z_in)
            out_view = out.transpose(-2, -3) if need_t else out
            for r0 in range(0, n_rows, ctx.row_chunk):
                r1 = min(n_rows, r0 + ctx.row_chunk)
                zr = z_view[r0:r1].contiguous()
                xr = ta_mod.layer_norm(zr)
                mb = (
                    zr.new_zeros((r1 - r0, 1, 1, n_rows))
                    if m_in is None
                    else (ta_mod.inf * (m_in[r0:r1] - 1))[:, None, None, :]
                )
                upd = ta_mod.mha(q_x=xr, kv_x=xr, biases=[mb, tb], triangle_attention=ctx.ta_impl)
                out_view[r0:r1] = (zr + upd).to(dtype=z_in.dtype)
            del tb
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):
        (z_in,) = ctx.saved_tensors
        ta_mod, mask, row_chunk, ta_impl, all_ones_mask = (
            ctx.ta_mod, ctx.mask, ctx.row_chunk, ctx.ta_impl, ctx.all_ones_mask
        )
        need_t = ctx.transpose_wrap ^ (not ta_mod.starting)
        use_amp = z_in.is_cuda and z_in.dtype == torch.bfloat16
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            z_view = z_in.transpose(-2, -3) if need_t else z_in
            go = grad_out.transpose(-2, -3).contiguous() if need_t else grad_out.clone()
            m_in = None if (all_ones_mask or mask is None) else (mask.transpose(-1, -2) if need_t else mask)
            tb = _ChunkedTriAttResidualFn._compute_tb(z_view, ta_mod)
        n_rows = int(z_view.shape[-3])
        grad_tb = torch.zeros_like(tb, dtype=torch.float32)
        for r0 in range(0, n_rows, row_chunk):
            r1 = min(n_rows, r0 + row_chunk)
            mb = (
                z_in.new_zeros((r1 - r0, 1, 1, n_rows))
                if m_in is None
                else (ta_mod.inf * (m_in[r0:r1] - 1))[:, None, None, :]
            )
            with torch.enable_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                zr = z_view[r0:r1].contiguous().detach().requires_grad_(True)
                xr = ta_mod.layer_norm(zr)
                tb_v = tb.detach().requires_grad_(True)
                upd = ta_mod.mha(q_x=xr, kv_x=xr, biases=[mb, tb_v], triangle_attention=ta_impl)
                g_zr, g_tb = torch.autograd.grad(upd, (zr, tb_v), go[r0:r1])
            go[r0:r1].add_(g_zr.to(dtype=go.dtype))
            grad_tb.add_(g_tb.float())
            del zr, xr, tb_v, upd, g_zr, g_tb
        del tb
        g_lin = grad_tb[0].movedim(0, -1).to(dtype=ta_mod.linear.weight.dtype)
        for r0 in range(0, n_rows, 256):
            r1 = min(n_rows, r0 + 256)
            with torch.enable_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                zr = z_view[r0:r1].contiguous().detach().requires_grad_(True)
                xr = ta_mod.layer_norm(zr)
                g_xr = torch.matmul(g_lin[r0:r1], ta_mod.linear.weight).to(dtype=xr.dtype)
                (g_zr,) = torch.autograd.grad(xr, (zr,), g_xr)
            go[r0:r1].add_(g_zr.to(dtype=go.dtype))
            del zr, xr, g_xr, g_zr
        del grad_tb, g_lin
        if need_t:
            go = go.transpose(-2, -3).contiguous()
        return go, None, None, None, None, None, None


class _ChunkedPairTransitionResidualFn(torch.autograd.Function):
    """Exact row-chunked `z + pair_transition(z)` saving only `z_in`."""

    @staticmethod
    def forward(ctx: Any, z_in: torch.Tensor, pt_mod: nn.Module, row_chunk: int = 128) -> torch.Tensor:
        ctx.save_for_backward(z_in)
        ctx.pt_mod, ctx.row_chunk = pt_mod, int(row_chunk)
        L = int(z_in.shape[0])
        use_amp = z_in.is_cuda and z_in.dtype == torch.bfloat16
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            out = torch.empty_like(z_in)
            for r0 in range(0, L, ctx.row_chunk):
                r1 = min(L, r0 + ctx.row_chunk)
                out[r0:r1] = (z_in[r0:r1] + pt_mod(z_in[r0:r1])).to(dtype=z_in.dtype)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):
        (z_in,) = ctx.saved_tensors
        pt_mod, row_chunk = ctx.pt_mod, ctx.row_chunk
        L = int(z_in.shape[0])
        use_amp = z_in.is_cuda and z_in.dtype == torch.bfloat16
        grad_z = grad_out.clone()
        for r0 in range(0, L, row_chunk):
            r1 = min(L, r0 + row_chunk)
            with torch.enable_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                zr = z_in[r0:r1].detach().requires_grad_(True)
                upd = pt_mod(zr)
                (gz_r,) = torch.autograd.grad(upd, (zr,), grad_out[r0:r1])
            grad_z[r0:r1].add_(gz_r.to(dtype=grad_z.dtype))
            del zr, upd, gz_r
        return grad_z, None, None


class _ChunkedProjectPairBiasFn(torch.autograd.Function):
    """Exact row-chunked pair bias projection saving only `z`."""

    @staticmethod
    def forward(ctx: Any, z: torch.Tensor, ln_mod: nn.Module, lin_mod: nn.Module, row_chunk: int = 256) -> torch.Tensor:
        ctx.save_for_backward(z)
        ctx.ln_mod, ctx.lin_mod, ctx.row_chunk = ln_mod, lin_mod, int(row_chunk)
        L_q, L_k = int(z.shape[-3]), int(z.shape[-2])
        n_heads = int(lin_mod.weight.shape[0])
        use_amp = z.is_cuda and z.dtype == torch.bfloat16
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            out = None
            for r0 in range(0, L_q, ctx.row_chunk):
                r1 = min(L_q, r0 + ctx.row_chunk)
                br = lin_mod(ln_mod(z[..., r0:r1, :, :].contiguous()))
                if out is None:
                    out = torch.empty((*z.shape[:-3], n_heads, L_q, L_k), device=z.device, dtype=br.dtype)
                out[..., :, r0:r1, :] = br.movedim(-1, -3)
                del br
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):
        (z,) = ctx.saved_tensors
        ln_mod, lin_mod, row_chunk = ctx.ln_mod, ctx.lin_mod, ctx.row_chunk
        L_q = int(z.shape[-3])
        use_amp = z.is_cuda and z.dtype == torch.bfloat16
        grad_z = torch.empty_like(z)
        for r0 in range(0, L_q, row_chunk):
            r1 = min(L_q, r0 + row_chunk)
            go_r = grad_out[..., :, r0:r1, :].movedim(-3, -1).contiguous()
            with torch.enable_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                zr = z[..., r0:r1, :, :].contiguous().detach().requires_grad_(True)
                br = lin_mod(ln_mod(zr))
                (gz_r,) = torch.autograd.grad(br, (zr,), go_r.to(dtype=br.dtype))
            grad_z[..., r0:r1, :, :] = gz_r.to(dtype=z.dtype)
            del go_r, zr, br, gz_r
        return grad_z, None, None, None


def patch_mol1_large_l_inference() -> None:
    """Install row-streaming / no-clone / inplace inference patches for Mol-1 when `L >= 2000`."""
    from mol.model.modules.confidence import ConfidenceHead as _MolConfHead
    from mol.model.modules.diffusion import DiffusionConditioning as _MolDiffCond
    from mol.model.modules.diffusion import DiffusionModule as _MolDiffMod
    from mol.model.modules.pairformer import MSABlock as _MolMSABlock
    from mol.model.modules.transformer import AttentionPairBias as _MolAPB
    from mol.model.triangular.layers import LayerNorm as _MolLN
    from mol.model.triangular.triangular import TriangleAttention as _MolTA
    from mol.model.utils import broadcast_token_to_atom as _bcast_t2a
    from mol.model.utils import one_hot as _mol_one_hot

    if getattr(_MolLN, "_MAX_NUMEL", 0) > 128 * 1024 * 1024:
        _MolLN._MAX_NUMEL = 128 * 1024 * 1024

    if not getattr(_MolAPB, "_talkfold_chunk_ppb", False):
        orig_ppb = _MolAPB.project_pair_bias

        def _chunked_ppb(self, z: torch.Tensor) -> torch.Tensor:
            if z.ndim >= 3 and int(z.shape[-3]) >= 2000:
                if torch.is_grad_enabled() and z.requires_grad:
                    return _ChunkedProjectPairBiasFn.apply(z, self.layernorm_z, self.linear_nobias_z, 256)
                L_q, L_k = int(z.shape[-3]), int(z.shape[-2])
                n_heads = int(self.linear_nobias_z.weight.shape[0])
                out = torch.empty((*z.shape[:-3], n_heads, L_q, L_k), device=z.device, dtype=z.dtype)
                for r0 in range(0, L_q, 256):
                    r1 = min(L_q, r0 + 256)
                    br = self.linear_nobias_z(self.layernorm_z(z[..., r0:r1, :, :].contiguous()))
                    out[..., :, r0:r1, :] = br.movedim(-1, -3).to(dtype=out.dtype)
                    del br
                return out
            return orig_ppb(self, z)

        _MolAPB.project_pair_bias = _chunked_ppb
        _MolAPB._talkfold_chunk_ppb = True

    if not getattr(_MolConfHead, "_talkfold_chunk_pde", False):
        orig_conf_mef = _MolConfHead.memory_efficient_forward

        def _chunked_conf_mef(
            self,
            input_feature_dict,
            s_trunk,
            z_pair,
            pair_mask,
            x_pred_rep_coords,
            triangle_multiplicative="torch",
            triangle_attention="torch",
            inplace_safe=False,
            chunk_size=None,
            pair_transition_chunk_size=None,
        ):
            if self.training or torch.is_grad_enabled() or int(z_pair.shape[-2]) < 2000:
                return orig_conf_mef(
                    self,
                    input_feature_dict,
                    s_trunk,
                    z_pair,
                    pair_mask,
                    x_pred_rep_coords,
                    triangle_multiplicative=triangle_multiplicative,
                    triangle_attention=triangle_attention,
                    inplace_safe=inplace_safe,
                    chunk_size=chunk_size,
                    pair_transition_chunk_size=pair_transition_chunk_size,
                )
            with torch.amp.autocast("cuda", enabled=False):
                distance_pred = torch.cdist(x_pred_rep_coords.to(torch.float32), x_pred_rep_coords.to(torch.float32))
            d_oh = self.linear_no_bias_d(_mol_one_hot(x=distance_pred, lower_bins=self.lower_bins, upper_bins=self.upper_bins))
            d_raw = self.linear_no_bias_d_wo_onehot(distance_pred.unsqueeze(dim=-1))
            if inplace_safe:
                z_pair += d_oh
                z_pair += d_raw
            else:
                z_pair = z_pair + d_oh + d_raw
            del distance_pred, d_oh, d_raw
            s_single, z_pair = self.pairformer_stack(
                s_trunk, z_pair, pair_mask,
                triangle_multiplicative=triangle_multiplicative,
                triangle_attention=triangle_attention,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
                pairformer_transition_chunk_size=pair_transition_chunk_size,
            )
            s_single = s_single.to(torch.float32)
            n_tok = int(z_pair.shape[-2])
            pae_bins = int(self.linear_no_bias_pae.weight.shape[0])
            pde_bins = int(self.linear_no_bias_pde.weight.shape[0])
            with torch.amp.autocast("cuda", enabled=False):
                pae_pred = torch.empty((*z_pair.shape[:-1], pae_bins), dtype=torch.float32, device=z_pair.device)
                pde_pred = torch.empty((*z_pair.shape[:-1], pde_bins), dtype=torch.float32, device=z_pair.device)
                for r0 in range(0, n_tok, 256):
                    r1 = min(n_tok, r0 + 256)
                    z_ij = z_pair[..., r0:r1, :, :].to(torch.float32)
                    pae_pred[..., r0:r1, :, :] = self.linear_no_bias_pae(self.pae_ln(z_ij))
                    z_ji = z_pair[..., :, r0:r1, :].transpose(-2, -3).to(torch.float32)
                    pde_pred[..., r0:r1, :, :] = self.linear_no_bias_pde(self.pde_ln(z_ij + z_ji))
                    del z_ij, z_ji
                a = _bcast_t2a(x_token=s_single, atom_to_token_idx=input_feature_dict["atom_to_token_idx"])
                plddt_pred = torch.einsum("...nc,ncb->...nb", self.plddt_ln(a), self.plddt_weight[input_feature_dict["atom_to_tokatom_idx"]])
                resolved_pred = torch.einsum("...nc,ncb->...nb", self.resolved_ln(a), self.resolved_weight[input_feature_dict["atom_to_tokatom_idx"]])
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return plddt_pred, pae_pred, pde_pred, resolved_pred

        _MolConfHead.memory_efficient_forward = _chunked_conf_mef
        _MolConfHead._talkfold_chunk_pde = True

    if not getattr(_MolDiffCond, "_talkfold_noclone", False):
        orig_dc_fwd = _MolDiffCond.forward

        def _noclone_dc_fwd(self, t_hat_noise_level, relp_feature, s_inputs, s_trunk, z_trunk, pair_z, inplace_safe=False, use_conditioning=True):
            eff_inplace = False if (pair_z is not None and not torch.is_grad_enabled() and int(pair_z.shape[-3]) >= 2000) else inplace_safe
            return orig_dc_fwd(
                self, t_hat_noise_level, relp_feature, s_inputs, s_trunk, z_trunk, pair_z,
                inplace_safe=eff_inplace, use_conditioning=use_conditioning,
            )

        _MolDiffCond.forward = _noclone_dc_fwd
        _MolDiffCond._talkfold_noclone = True

    if not getattr(_MolDiffMod, "_talkfold_pairprep", False):
        orig_prep_pair = _MolDiffMod._prepare_diffusion_pair

        def _stream_prep_pair(self, z_pair: torch.Tensor, enable_efficient_fusion: bool) -> torch.Tensor:
            if torch.is_grad_enabled() or (not enable_efficient_fusion) or int(z_pair.shape[-3]) < 2000:
                return orig_prep_pair(self, z_pair, enable_efficient_fusion)
            n_tok, c_z = int(z_pair.shape[-3]), int(z_pair.shape[-1])
            out = torch.empty((*z_pair.shape[:-3], c_z, n_tok, n_tok), dtype=torch.float32, device=z_pair.device)
            for r0 in range(0, n_tok, 256):
                r1 = min(n_tok, r0 + 256)
                chunk = self.normalize(z_pair[..., r0:r1, :, :].to(dtype=torch.float32))
                out[..., :, r0:r1, :] = chunk.movedim(-1, -3)
                del chunk
            return out

        _MolDiffMod._prepare_diffusion_pair = _stream_prep_pair
        _MolDiffMod._talkfold_pairprep = True

    if not getattr(_MolMSABlock, "_talkfold_inplace", False):
        orig_msa_fwd = _MolMSABlock.forward

        def _inplace_msa_fwd(
            self, m, z, pair_mask, triangle_multiplicative="torch", triangle_attention="torch",
            inplace_safe=False, chunk_size=None, msa_chunk_size=None, pair_transition_chunk_size=None,
        ):
            if torch.is_grad_enabled() or (not inplace_safe) or z.ndim != 3 or int(z.shape[0]) < 2000:
                return orig_msa_fwd(
                    self, m, z, pair_mask,
                    triangle_multiplicative=triangle_multiplicative,
                    triangle_attention=triangle_attention,
                    inplace_safe=inplace_safe,
                    chunk_size=chunk_size,
                    msa_chunk_size=msa_chunk_size,
                    pair_transition_chunk_size=pair_transition_chunk_size,
                )
            opm = self.outer_product_mean_msa(m, inplace_safe=inplace_safe, chunk_size=chunk_size)
            z += opm
            del opm
            if not self.is_last_block:
                m = self.msa_stack(m, z, msa_chunk_size=msa_chunk_size)
            _, z = self.pair_stack(
                s=None, z=z, pair_mask=pair_mask,
                triangle_multiplicative=triangle_multiplicative,
                triangle_attention=triangle_attention,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
                pair_transition_chunk_size=pair_transition_chunk_size,
            )
            return (m, z) if not self.is_last_block else (None, z)

        _MolMSABlock.forward = _inplace_msa_fwd
        _MolMSABlock._talkfold_inplace = True

    if not getattr(_MolTA, "_talkfold_stream_ta", False):
        orig_ta = _MolTA.forward

        def _stream_ta(
            self,
            x: torch.Tensor,
            mask: torch.Tensor | None = None,
            chunk_size: int | None = None,
            triangle_attention: str = "torch",
            inplace_safe: bool = False,
        ) -> torch.Tensor:
            if torch.is_grad_enabled() or x.ndim != 3 or int(x.shape[-3]) < 2000:
                return orig_ta(
                    self, x, mask=mask, chunk_size=chunk_size,
                    triangle_attention=triangle_attention, inplace_safe=inplace_safe,
                )
            L_rows = int(x.shape[-3])
            need_t = not bool(self.starting)
            z_view = x.transpose(-2, -3) if need_t else x
            m_in = None if mask is None else (mask.transpose(-1, -2) if need_t else mask)
            tb = _ChunkedTriAttResidualFn._compute_tb(z_view, self, ln_chunk=128)
            rc = max(1, int(chunk_size)) if chunk_size is not None else 16
            if x.dtype == torch.float32:
                rc = min(rc, 16)
            out = torch.empty_like(x)
            out_view = out.transpose(-2, -3) if need_t else out
            for r0 in range(0, L_rows, rc):
                r1 = min(L_rows, r0 + rc)
                xr = self.layer_norm(z_view[r0:r1].contiguous())
                mb = (
                    xr.new_zeros((r1 - r0, 1, 1, L_rows))
                    if m_in is None
                    else (self.inf * (m_in[r0:r1] - 1))[:, None, None, :]
                )
                upd = self.mha(q_x=xr, kv_x=xr, biases=[mb, tb], triangle_attention=triangle_attention)
                out_view[r0:r1] = upd.to(dtype=x.dtype)
                del xr, mb, upd
            del tb
            return out

        _MolTA.forward = _stream_ta
        _MolTA._talkfold_stream_ta = True


def match_mol1_raw_sample_index(
    saved_coords: np.ndarray,
    coords_all: torch.Tensor | np.ndarray,
    *,
    tol_a: float = 5e-2,
) -> int:
    """Match a ranked mmCIF's coordinates back to its raw index in `pred_dict['coordinate']`.

    Handles 2D `(N_atom, 3)`, 3D `(S, N_atom, 3)`, and 4D `(1, S, N_atom, 3)` tensors.
    Raises `RuntimeError` if atom counts differ or no raw sample matches within `tol_a` A.
    """
    ref = np.asarray(saved_coords, dtype=np.float32)
    if torch.is_tensor(coords_all):
        arr = coords_all.detach().float().cpu().numpy()
    else:
        arr = np.asarray(coords_all, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[None, ...]
    elif arr.ndim == 4 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 3:
        raise RuntimeError(f"[mol1] unexpected coordinate tensor shape: {arr.shape}")
    if ref.shape != arr.shape[1:]:
        raise RuntimeError(
            f"[mol1] saved CIF coord shape {ref.shape} != raw pred_dict coord shape {arr.shape[1:]}"
        )
    best_i = -1
    best_diff = float("inf")
    for idx in range(int(arr.shape[0])):
        diff_arr = np.abs(arr[idx] - ref)
        if not np.all(np.isfinite(diff_arr)):
            continue
        md = float(np.max(diff_arr))
        if md < best_diff:
            best_diff = md
            best_i = idx
    if best_i < 0 or best_diff >= float(tol_a):
        raise RuntimeError(
            f"[mol1] ranked CIF coordinates do not match any raw pred_dict sample within {tol_a} A "
            f"(min_max_diff={best_diff:.5f} A)"
        )
    return best_i


def decode_mol1_plddt(plddt_raw: torch.Tensor | np.ndarray | None, sample_idx: int = 0) -> np.ndarray | None:
    """Decode Mol-1 scalar or 50-bin logit pLDDT tensor for one sample into `[0, 100]` 1D float32."""
    if plddt_raw is None:
        return None
    if torch.is_tensor(plddt_raw):
        t = plddt_raw.detach().float().cpu()
    else:
        t = torch.from_numpy(np.asarray(plddt_raw, dtype=np.float32))
    already_pct = False
    if t.ndim == 3:
        t = t[min(int(sample_idx), int(t.shape[0]) - 1)]
        # (N, 50) logits -> expected value already on [1, 99] percent scale.
        probs = F.softmax(t, dim=-1)
        bins = torch.linspace(1.0, 99.0, probs.shape[-1], dtype=torch.float32)
        vals = (probs * bins).sum(dim=-1).numpy()
        already_pct = True
    elif t.ndim == 2 and int(t.shape[-1]) == 50:
        probs = F.softmax(t, dim=-1)
        bins = torch.linspace(1.0, 99.0, 50, dtype=torch.float32)
        vals = (probs * bins).sum(dim=-1).numpy()
        already_pct = True
    elif t.ndim == 2:
        vals = t[min(int(sample_idx), int(t.shape[0]) - 1)].numpy()
    else:
        vals = t.reshape(-1).numpy()
    if (not already_pct) and vals.size > 0 and 0.0 < float(np.nanmax(vals)) <= 1.05:
        vals = vals * 100.0
    return np.clip(np.nan_to_num(vals, nan=50.0), 0.0, 100.0).astype(np.float32)


def extract_mol1_sample_scores(
    pred_dir: Path,
    target_id: str,
    pred_dict: dict[str, Any] | None,
    n_samples: int,
) -> list[float]:
    """Match Mol-1 ranking scores 1:1 to saved `<tid>_sample_{i}.cif` files.

    Prefers per-sample `<tid>_summary_confidence_sample_{i}.json` emitted by Mol-1's dumper.
    Falls back to `pred_dict["summary_confidence"]` only when sorted descending (matching
    `sorted_by_ranking_score=True`); raises `RuntimeError` if scores cannot be matched safely.
    """
    scores_from_disk: list[float] = []
    all_on_disk = True
    for s_idx in range(n_samples):
        sj = pred_dir / f"{target_id}_summary_confidence_sample_{s_idx}.json"
        if not sj.is_file():
            all_on_disk = False
            break
        doc = json.loads(sj.read_text(encoding="utf-8"))
        val = doc.get("ranking_score", doc.get("ptm"))
        if val is None or not np.isfinite(float(val)):
            raise RuntimeError(f"[mol1] summary confidence JSON {sj} missing finite ranking_score/ptm")
        scores_from_disk.append(float(val))
    if all_on_disk and len(scores_from_disk) == n_samples:
        return scores_from_disk

    if pred_dict is None or not isinstance(pred_dict.get("summary_confidence"), list):
        raise RuntimeError(
            f"[mol1] Cannot match ranking scores 1:1 for {target_id}: missing "
            f"{target_id}_summary_confidence_sample_*.json under {pred_dir}"
        )
    sc = pred_dict["summary_confidence"]
    if len(sc) < n_samples:
        raise RuntimeError(
            f"[mol1] summary_confidence length {len(sc)} < n_samples={n_samples} for {target_id}"
        )
    vals: list[float] = []
    for s_idx, item in enumerate(sc[:n_samples]):
        if not isinstance(item, dict) or ("ranking_score" not in item and "ptm" not in item):
            raise RuntimeError(f"[mol1] invalid summary_confidence[{s_idx}] for {target_id}")
        raw_v = item.get("ranking_score", item.get("ptm"))
        fval = float(raw_v.detach().cpu().item() if torch.is_tensor(raw_v) else raw_v)
        if not np.isfinite(fval):
            raise RuntimeError(f"[mol1] non-finite ranking score at index {s_idx} for {target_id}")
        vals.append(fval)
    if any(vals[i] < vals[i + 1] - 1e-6 for i in range(len(vals) - 1)):
        raise RuntimeError(
            f"[mol1] Unsorted pred_dict['summary_confidence'] for {target_id} with missing "
            "per-sample JSONs; refusing to misalign scores with sorted sample CIFs."
        )
    return vals


def _deep_update_mapping(
    dst: MutableMapping[str, Any], src: Mapping[str, Any]
) -> MutableMapping[str, Any]:
    """Recursively merge ``src`` into ``dst`` without clobbering sibling nested keys."""
    for key, val in src.items():
        cur = dst.get(key)
        if isinstance(val, Mapping) and isinstance(cur, MutableMapping):
            _deep_update_mapping(cur, val)
        else:
            dst[key] = copy.deepcopy(val)
    return dst


def _load_mol1_inference_config(argv: list[str]) -> Any:
    """Load Mol-1 inference config with graceful fallback across package layouts."""
    try:
        from mol.constraint.config import load_inference_config

        return load_inference_config(None, argv)
    except ImportError as exc_primary:
        try:
            from mol.runner.inference import load_inference_config as runner_load_cfg

            return runner_load_cfg(None, argv)
        except ImportError:
            pass
        try:
            from mol.config.base import configs as base_configs
            from mol.config.data import data_configs
            from mol.config.inference import inference_configs
            from mol.config.model_type import model_configs
            from mol.config.parser import parse_configs

            arg_str = shlex.join(argv)
            base_cfg: dict[str, Any] = {
                **copy.deepcopy(base_configs),
                "data": copy.deepcopy(data_configs),
                **copy.deepcopy(inference_configs),
            }
            # Pass 1: resolve requested model_name from CLI / defaults.
            pass1 = parse_configs(
                configs=copy.deepcopy(base_cfg),
                arg_str=arg_str,
                fill_required_with_null=True,
            )
            req_model = getattr(pass1, "model_name", None)
            if req_model in model_configs:
                model_key = req_model
            elif "mol-1-base" in model_configs:
                model_key = "mol-1-base"
            elif "mol1_base_default_v1.0.0" in model_configs:
                model_key = "mol1_base_default_v1.0.0"
            else:
                model_key = next(iter(model_configs.keys()))

            # Pass 2: recursively deep-merge model_configs[model_key] into base defaults.
            _deep_update_mapping(base_cfg, copy.deepcopy(model_configs[model_key]))

            # Pass 3: re-apply CLI argv overrides with highest priority.
            return parse_configs(
                configs=base_cfg,
                arg_str=arg_str,
                fill_required_with_null=True,
            )
        except ImportError as exc_fb:
            raise ImportError(
                "Could not load Mol-1 inference config from `mol.constraint.config`, "
                "`mol.runner.inference`, or `mol.config.parser`. Install the Mol-1 distribution "
                "and set MOL_ROOT_DIR if needed."
            ) from (exc_fb or exc_primary)


def _compute_distogram_lite_chunked(
    model: nn.Module,
    z_trunk: torch.Tensor,
    bin_edges: np.ndarray,
    bin_centers: np.ndarray,
    *,
    contact_threshold_a: float = 8.0,
    row_chunk: int = 256,
) -> dict[str, np.ndarray]:
    """Compute symmetrized `di0_lite` moments without materializing full `(L, L, 64)` logits."""
    L = int(z_trunk.shape[0])
    head_lin = model.distogram_head.linear
    head_dev = head_lin.weight.device
    head_dtype = head_lin.weight.dtype
    edges = np.asarray(bin_edges, dtype=np.float32)
    centers = np.asarray(bin_centers, dtype=np.float32)
    widths = np.maximum(edges[1:] - edges[:-1], np.float32(1e-6))
    c8_w = np.clip((contact_threshold_a - edges[:-1]) / widths, 0.0, 1.0).astype(np.float32)
    centers_t = torch.from_numpy(centers).to(device=head_dev, dtype=torch.float32)
    c8_w_t = torch.from_numpy(c8_w).to(device=head_dev, dtype=torch.float32)
    inv_log64 = 1.0 / math.log(64.0)

    expected_dist = np.empty((L, L), dtype=np.float32)
    entropy_norm = np.empty((L, L), dtype=np.float32)
    p_contact_8a = np.empty((L, L), dtype=np.float32)
    with torch.no_grad():
        for r0 in range(0, L, row_chunk):
            r1 = min(L, r0 + row_chunk)
            z_ij = z_trunk[r0:r1].to(device=head_dev, dtype=head_dtype)
            z_ji = z_trunk[:, r0:r1].transpose(0, 1).contiguous().to(device=head_dev, dtype=head_dtype)
            logits = head_lin(z_ij).float() + head_lin(z_ji).float()
            probs = F.softmax(logits, dim=-1)
            expected_dist[r0:r1] = (probs * centers_t).sum(dim=-1).cpu().numpy()
            entropy_norm[r0:r1] = (
                -(probs * torch.log(probs.clamp(min=1e-12))).sum(dim=-1) * inv_log64
            ).cpu().numpy()
            p_contact_8a[r0:r1] = (probs * c8_w_t).sum(dim=-1).cpu().numpy()
            del z_ij, z_ji, logits, probs

    expected_dist = np.clip(0.5 * (expected_dist + expected_dist.T), 2.0, 22.0).astype(np.float32)
    entropy_norm = np.clip(0.5 * (entropy_norm + entropy_norm.T), 0.0, 1.0).astype(np.float32)
    p_contact_8a = np.clip(0.5 * (p_contact_8a + p_contact_8a.T), 0.0, 1.0).astype(np.float32)
    return {
        "expected_dist": expected_dist,
        "entropy_norm": entropy_norm,
        "p_contact_8a": p_contact_8a,
        "bin_edges": edges.copy(),
        "bin_centers": centers.copy(),
    }


def _sparse_clause_loss_mol1(
    model: nn.Module,
    z_out_t: torch.Tensor,
    clauses: list[dict[str, Any]],
    exists_mode: str,
    exists_beta: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Evaluate clause loss solely on active `(anchor, partner)` pairs (avoids full LxLx64 logits)."""
    if not clauses:
        zero = z_out_t.sum() * 0.0
        return zero, {"loss": 0.0, "l_edit": 0.0, "n_clauses": 0, "n_pair": 0, "n_exists": 0, "n_forall": 0}
    lin = model.distogram_head.linear
    clause_losses: list[torch.Tensor] = []
    n_pair = n_exists = n_forall = 0
    beta_f = float(exists_beta)
    for c in clauses:
        op = str(c["op"])
        a = int(c["anchor"])
        ps = c["partners"].to(device=z_out_t.device, dtype=torch.long)
        lw = c["log_w"].to(device=z_out_t.device, dtype=torch.float32)
        lw = (lw - lw.amax()).clamp(min=-50.0, max=0.0)
        z_ap = z_out_t[a, ps].float()
        z_pa = z_out_t[ps, a].float()
        logits_ap = lin(z_ap) + lin(z_pa)
        log_p_ap = F.log_softmax(logits_ap, dim=-1)
        n_ij = (-torch.logsumexp(log_p_ap + lw[None, :], dim=-1)).clamp(min=0.0)
        if op == "pair":
            n_pair += 1
            clause_losses.append(n_ij.min())
        elif op == "exists":
            n_exists += 1
            if int(n_ij.numel()) == 1 or exists_mode == "min":
                clause_losses.append(n_ij.min())
            else:
                clause_losses.append((-torch.logsumexp(-beta_f * n_ij, dim=-1) / beta_f).clamp(min=0.0))
        elif op == "forall":
            n_forall += 1
            clause_losses.append(n_ij.max())
        else:
            raise ValueError(f"Unknown clause op={op!r}")
    loss_t = torch.stack(clause_losses).mean()
    lv = float(loss_t.detach().item())
    return loss_t, {
        "loss": lv,
        "l_edit": lv,
        "n_clauses": len(clauses),
        "n_pair": n_pair,
        "n_exists": n_exists,
        "n_forall": n_forall,
    }


def _estimate_token_count(target_spec: TargetSpec) -> int:
    total = 0
    for ch in target_spec.chains:
        cnt = max(1, int(ch.count))
        if ch.sequence:
            total += len(ch.sequence) * cnt
        else:
            total += 32 * cnt
    return total


def _mol1_large_l_flags(est_tokens: int) -> list[str]:
    if est_tokens <= 1000:
        return []
    flags = [
        "--infer_setting.chunk_size", "8" if est_tokens > 2500 else ("16" if est_tokens > 2000 else "128"),
        "--model.msa_module.msa_chunk_size", "512",
        "--infer_setting.msa_pair_transition_chunk_size", "256",
        "--infer_setting.trunk_pairmixer_transition_chunk_size", "32",
        "--infer_setting.trunk_pairformer_transition_chunk_size", "32",
        "--infer_setting.confidence_pair_transition_chunk_size", "32",
        "--infer_setting.diffusion_conditioning_row_chunk_size", "256" if est_tokens > 2500 else "384",
    ]
    if est_tokens > 2000:
        flags.extend(["--diffusion_cache_mode", "shared"])
    return flags


def _optimize_mol1_last_recycle(
    model: nn.Module,
    pf_orig_call: Any,
    s_pre: torch.Tensor,
    z_pre: torch.Tensor,
    pf_kwargs: dict[str, Any],
    target_dict: dict[str, Any],
    asym_id: torch.Tensor,
    steering_cfg: SteeringConfig,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Run shared BlockLocalLowRank TTO on Mol-1's final recycle with automatic large-L chunking."""
    L = int(z_pre.shape[0])
    use_large = L > 1000
    use_cpu_offload = L >= 1800
    if use_cpu_offload:
        bind_cpu_only_numa_policy()

    pf = model.pairformer_stack
    model.requires_grad_(False)
    for p_m in model.parameters():
        p_m.requires_grad_(False)
        p_m.grad = None
    prev_ckpt = getattr(pf, "blocks_per_ckpt", None)
    pf.blocks_per_ckpt = None

    grad_kwargs = dict(pf_kwargs)
    grad_kwargs["inplace_safe"] = False
    cs = 16 if L > 800 else (128 if L > 650 else None)
    grad_kwargs["chunk_size"] = cs
    grad_kwargs["pairmixer_transition_chunk_size"] = cs
    grad_kwargs["pairformer_transition_chunk_size"] = cs
    prep_blocks = pf._prep_blocks(**grad_kwargs)
    pm_root = grad_kwargs.get("pair_mask")
    all_ones_pm = (pm_root is None) or bool((pm_root == 1).all().item())
    eff_ta_chunk = 8 if L >= 3000 else (16 if L >= 2000 else 128)
    tm_c_chunk, tm_r_chunk = (16, 128) if L >= 3000 else (64, 256)
    pt_cs = 32 if L >= 3000 else (128 if L >= 2000 else 256)
    bpc = 1 if use_cpu_offload else (4 if L <= 450 else (2 if L <= 650 else 1))
    s_pre_g = s_pre.detach()

    def _run_block_subckpt(fn_blk: Any, s_b: torch.Tensor, z_b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mod = getattr(fn_blk, "func", None)
        kw = getattr(fn_blk, "keywords", None) or {}
        if mod is None or not hasattr(mod, "tri_mul_out") or mod.training:
            return fn_blk(s_b, z_b)
        pm = kw.get("pair_mask")
        tm = kw.get("triangle_multiplicative", "torch")
        ta = kw.get("triangle_attention", "torch")
        pm_eff = None if all_ones_pm else pm
        inner_ctx = save_on_cpu_bound() if (use_cpu_offload and torch.is_grad_enabled()) else contextlib.nullcontext()
        with inner_ctx:
            if tm == "torch" and hasattr(mod.tri_mul_out, "linear_a_p"):
                z = _ChunkedTriMulResidualFn.apply(z_b, mod.tri_mul_out, pm_eff, tm_c_chunk, tm_r_chunk)
                z = _ChunkedTriMulResidualFn.apply(z, mod.tri_mul_in, pm_eff, tm_c_chunk, tm_r_chunk)
            else:
                z = ckpt_utils.checkpoint(
                    lambda zx, _m=mod, _pm=pm, _tm=tm: zx + _m.tri_mul_out(zx, mask=_pm, inplace_safe=False, _add_with_inplace=False, triangle_multiplicative=_tm),
                    z_b, use_reentrant=False,
                )
                z = ckpt_utils.checkpoint(
                    lambda zx, _m=mod, _pm=pm, _tm=tm: zx + _m.tri_mul_in(zx, mask=_pm, inplace_safe=False, _add_with_inplace=False, triangle_multiplicative=_tm),
                    z, use_reentrant=False,
                )
            if hasattr(mod, "tri_att_start") and hasattr(mod, "tri_att_end"):
                z = _ChunkedTriAttResidualFn.apply(z, mod.tri_att_start, pm_eff, eff_ta_chunk, False, ta, all_ones_pm)
                z = _ChunkedTriAttResidualFn.apply(z, mod.tri_att_end, pm_eff, eff_ta_chunk, True, ta, all_ones_pm)
            z = _ChunkedPairTransitionResidualFn.apply(z, mod.pair_transition, pt_cs)
            s = s_b
            if getattr(mod, "c_s", 0) > 0:
                s = ckpt_utils.checkpoint(lambda _s, _z, _m=mod: _s + _m.attention_pair_bias(a=_s, s=None, z=_z), s, z, use_reentrant=False)
                s = ckpt_utils.checkpoint(lambda _s, _m=mod: _s + _m.single_transition(_s), s, use_reentrant=False)
        return s, z

    def _run_pf_ckpt(s_x: torch.Tensor, z_x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        sc, zc = s_x, z_x
        for st in range(0, len(prep_blocks), bpc):
            chunk = prep_blocks[st : st + bpc]
            if use_large:
                def _fn(_s, _z, _ch=chunk):
                    s_t, z_t = _s, _z
                    for f in _ch:
                        s_t, z_t = _run_block_subckpt(f, s_t, z_t)
                    return s_t, z_t
            else:
                def _fn(_s, _z, _ch=chunk):
                    s_t, z_t = _s, _z
                    for blk in _ch:
                        s_t, z_t = blk(s_t, z_t)
                    return s_t, z_t
            sc, zc = ckpt_utils.checkpoint(_fn, sc, zc, use_reentrant=True)
        return sc, zc

    try:
        def _fwd_ctx():
            cm = contextlib.ExitStack()
            if use_cpu_offload:
                cm.enter_context(save_on_cpu_bound())
            if z_pre.is_cuda:
                cm.enter_context(torch.amp.autocast("cuda", dtype=torch.bfloat16))
            return cm

        if use_large:
            def _fwd_loss(z_in: torch.Tensor, clauses: list[dict[str, Any]], em: str, eb: float):
                _, z_tr = _run_pf_ckpt(s_pre_g, z_in)
                return _sparse_clause_loss_mol1(model, z_tr, clauses, em, eb)

            adapter, tto_metrics = run_block_lowrank_tto(
                z_pre=z_pre,
                target_dict=target_dict,
                asym_id=asym_id,
                forward_loss=_fwd_loss,
                steering_cfg=steering_cfg,
                forward_context=_fwd_ctx,
                offload_z_pre_cpu=use_cpu_offload,
            )
        else:
            def _fwd_logits(z_in: torch.Tensor) -> torch.Tensor:
                _, z_tr = _run_pf_ckpt(s_pre_g, z_in)
                return model.distogram_head(z_tr.float())

            adapter, tto_metrics = run_block_lowrank_tto(
                z_pre=z_pre,
                target_dict=target_dict,
                asym_id=asym_id,
                forward_distogram_logits=_fwd_logits,
                steering_cfg=steering_cfg,
                forward_context=_fwd_ctx,
                offload_z_pre_cpu=False,
            )

        fin_kwargs = dict(pf_kwargs)
        fin_kwargs["inplace_safe"] = True
        if L >= 2000:
            fin_kwargs["chunk_size"] = min(32, int(fin_kwargs.get("chunk_size") or 32))
            fin_kwargs["pairmixer_transition_chunk_size"] = 32
            fin_kwargs["pairformer_transition_chunk_size"] = 32
        amp_ctx = (
            torch.amp.autocast("cuda", dtype=torch.bfloat16)
            if z_pre.is_cuda
            else contextlib.nullcontext()
        )
        with torch.no_grad(), amp_ctx:
            z_fin_in = adapter(z_pre.detach())
            s_fin, z_fin = pf_orig_call(s_pre_g, z_fin_in, **fin_kwargs)
        del adapter
        return s_fin.detach().to(dtype=s_pre.dtype), z_fin.detach().to(dtype=z_pre.dtype), tto_metrics
    finally:
        pf.blocks_per_ckpt = prev_ckpt


class Mol1Runner(BackboneRunner):
    """Frozen Mol-1 backbone runner (`mol-1-base.pt`) via native `InferenceRunner`."""

    name = "mol1"

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        device: torch.device | str | None = None,
        use_msa: bool = True,
    ) -> None:
        self.checkpoint = Path(checkpoint).expanduser()
        if not self.checkpoint.is_file():
            raise FileNotFoundError(f"Mol-1 checkpoint not found: {self.checkpoint}")
        self.device = torch.device(device) if device is not None else default_device()
        self.use_msa = bool(use_msa)
        self._bin_edges, self._bin_centers = of3_distogram_bins()
        self._cached_runner: Any | None = None
        self._cached_runner_key: tuple[str, str, bool, bool] | None = None
        bind_cpu_only_numa_policy()

    @property
    def bin_edges(self) -> np.ndarray:
        return self._bin_edges.copy()

    @property
    def bin_centers(self) -> np.ndarray:
        return self._bin_centers.copy()

    def default_num_recycles(self, target_spec: TargetSpec) -> int:
        # 0 recycles => N_cycle=1 (single-chain switching); 19 => N_cycle=20 (multi-chain/ligand)
        return 0 if target_spec.is_single_protein else 19

    def _run_mol1_job(
        self,
        target_spec: TargetSpec,
        out_dir: Path,
        *,
        seed: int,
        n_cycles: int,
        n_samples: int,
        n_steps: int,
        edit_json_path: Path | None = None,
        steering_cfg: SteeringConfig | None = None,
        dump_cache: bool = False,
    ) -> dict[str, Any]:
        from mol.runner.inference import InferenceRunner, infer_predict, update_gpu_compatible_configs
        from mol.utils.seed import seed_everything as mol_seed_everything

        work_tmp = Path(tempfile.mkdtemp(prefix=f"tf_mol1_{target_spec.target_id}_"))
        try:
            in_json = build_protenix_family_input_json(
                target_spec,
                work_tmp / "input.json",
                work_tmp / "msas",
                use_msa=self.use_msa,
            )
            est_tokens = _estimate_token_count(target_spec)
            argv = [
                "--input_json_path", str(in_json),
                "--dump_dir", str(out_dir),
                "--load_checkpoint_path", str(self.checkpoint),
                "--seeds", str(int(seed)),
                "--model.N_cycle", str(int(n_cycles)),
                "--sample_diffusion.N_step", str(int(n_steps)),
                "--sample_diffusion.N_sample", str(int(n_samples)),
                "--use_msa", "true" if self.use_msa else "false",
                "--use_template", "false",
                "--triangle_multiplicative", "torch",
                "--triangle_attention", "torch",
            ] + _mol1_large_l_flags(est_tokens)

            configs = update_gpu_compatible_configs(_load_mol1_inference_config(argv))
            is_large_l = bool(est_tokens > 1000)
            runner_key = (
                str(self.checkpoint),
                str(self.device),
                bool(self.use_msa),
                is_large_l,
            )
            cached = getattr(self, "_cached_runner", None)
            cached_key = getattr(self, "_cached_runner_key", None)
            if cached is not None and cached_key == runner_key:
                runner = cached
                runner.configs = configs
                runner.update_model_configs(configs)
                runner.init_basics()
                runner.init_dumper(
                    need_atom_confidence=configs.need_atom_confidence,
                    sorted_by_ranking_score=configs.sorted_by_ranking_score,
                )
            else:
                runner = InferenceRunner(configs)
                runner.model.eval()
                for p_m in runner.model.parameters():
                    p_m.requires_grad_(False)
                if is_large_l:
                    patch_mol1_large_l_inference()
                self._cached_runner = runner
                self._cached_runner_key = runner_key

            captured: dict[str, Any] = {
                "data": None,
                "z_trunk": None,
                "atom_array": None,
                "pred_dict": None,
                "tto_metrics": {"is_noop": True, "best_loss": 0.0},
                "was_noop": True,
            }
            orig_predict = runner.predict
            orig_get_pf = runner.model.get_pairformer_output
            orig_dump = runner.dumper.dump

            def _wrapped_predict(data: dict[str, Any]):
                captured["data"] = data
                mol_seed_everything(seed=int(seed), deterministic=bool(getattr(configs, "deterministic", False)))
                return orig_predict(data)

            def _wrapped_get_pf(input_feature_dict: dict[str, Any], N_cycle: int, *p_args: Any, **p_kwargs: Any):
                if getattr(runner.model.template_embedder, "n_blocks", 0) == 0:
                    for tk in [k for k in list(input_feature_dict.keys()) if "template_" in k]:
                        del input_feature_dict[tk]
                if edit_json_path is None or steering_cfg is None:
                    s_in, s_tr, z_tr = orig_get_pf(input_feature_dict, N_cycle, *p_args, **p_kwargs)
                    if dump_cache:
                        captured["z_trunk"] = z_tr.detach().cpu()
                    return s_in, s_tr, z_tr

                pf = runner.model.pairformer_stack
                orig_pf_fwd = pf.forward
                asym_t = input_feature_dict["asym_id"].reshape(-1)
                steer_state: dict[str, Any] = {
                    "calls": 0, "fired": False, "fired_at": None, "was_noop": False
                }

                def _wrapped_pf_fwd(s: torch.Tensor, z: torch.Tensor, *f_args: Any, **f_kwargs: Any):
                    cur = steer_state["calls"]
                    steer_state["calls"] += 1
                    if cur == int(N_cycle) - 1:
                        L_act = int(z.shape[0])
                        with torch.inference_mode(False):
                            target_dict, is_noop = load_edit_json(edit_json_path, L_act, z.device)
                        if is_noop:
                            steer_state["was_noop"] = True
                            captured["was_noop"] = True
                        else:
                            steer_state["fired"] = True
                            steer_state["fired_at"] = cur
                            captured["was_noop"] = False
                            pf.forward = orig_pf_fwd
                            try:
                                sf, zf, tto_m = _optimize_mol1_last_recycle(
                                    runner.model,
                                    orig_pf_fwd,
                                    s,
                                    z,
                                    f_kwargs,
                                    target_dict,
                                    asym_t[:L_act].to(z.device),
                                    steering_cfg,
                                )
                                captured["tto_metrics"] = tto_m
                                return sf, zf
                            finally:
                                pf.forward = _wrapped_pf_fwd
                    return orig_pf_fwd(s, z, *f_args, **f_kwargs)

                pf.forward = _wrapped_pf_fwd
                try:
                    s_in, s_tr, z_tr = orig_get_pf(input_feature_dict, N_cycle, *p_args, **p_kwargs)
                    if steer_state["calls"] != int(N_cycle):
                        raise RuntimeError(
                            f"[mol1] pairformer calls={steer_state['calls']} != expected N_cycle={N_cycle}"
                        )
                    if (not steer_state["was_noop"]) and (
                        not steer_state["fired"] or steer_state["fired_at"] != int(N_cycle) - 1
                    ):
                        raise RuntimeError(
                            f"[mol1] TTO did not fire on final recycle {int(N_cycle) - 1} "
                            f"(fired={steer_state['fired']}, fired_at={steer_state['fired_at']})"
                        )
                    if dump_cache:
                        captured["z_trunk"] = z_tr.detach().cpu()
                    return s_in, s_tr, z_tr
                finally:
                    pf.forward = orig_pf_fwd

            def _wrapped_dump(*d_args: Any, **d_kwargs: Any):
                res = orig_dump(*d_args, **d_kwargs)
                captured["atom_array"] = d_kwargs.get("atom_array")
                captured["pred_dict"] = d_kwargs.get("pred_dict")
                return res

            try:
                runner.predict = _wrapped_predict
                runner.model.get_pairformer_output = _wrapped_get_pf
                runner.dumper.dump = _wrapped_dump
                captured["model"] = runner.model
                infer_predict(runner, configs)
                return captured
            finally:
                runner.predict = orig_predict
                runner.model.get_pairformer_output = orig_get_pf
                runner.dumper.dump = orig_dump
        finally:
            shutil.rmtree(work_tmp, ignore_errors=True)

    @staticmethod
    def _extract_scores(pred_dict: dict[str, Any] | None, n_samples: int) -> list[float]:
        if pred_dict is None:
            return [0.0] * n_samples
        sc = pred_dict.get("summary_confidence")
        if isinstance(sc, list) and len(sc) >= n_samples:
            out: list[float] = []
            for item in sc[:n_samples]:
                if isinstance(item, dict):
                    val = item.get("ranking_score", item.get("ptm", 0.0))
                    if torch.is_tensor(val):
                        val = float(val.detach().cpu().item())
                    out.append(float(val))
                else:
                    out.append(0.0)
            return out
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
        n_cycles = eff_recycles + 1
        t0 = time.time()
        seed_everything(seed)
        cap = self._run_mol1_job(
            target_spec,
            out_dir,
            seed=seed,
            n_cycles=n_cycles,
            n_samples=n_samples,
            n_steps=int(num_sampling_steps),
            dump_cache=True,
        )
        z_trunk = cap["z_trunk"]
        data = cap["data"]
        atom_array = cap["atom_array"]
        pred_dict = cap["pred_dict"]
        if z_trunk is None or data is None or atom_array is None or pred_dict is None:
            raise RuntimeError(f"[mol1] incomplete baseline capture for {target_spec.target_id}")

        tid = target_spec.target_id
        pred_dir = out_dir / tid / f"seed_{int(seed)}" / "predictions"
        sample_paths: list[Path] = []
        for s_idx in range(n_samples):
            src = pred_dir / f"{tid}_sample_{s_idx}.cif"
            if not src.is_file():
                raise FileNotFoundError(f"[mol1] missing baseline sample CIF: {src}")
            dst = out_dir / f"sample_{s_idx}.cif"
            shutil.copy2(src, dst)
            sample_paths.append(dst)
        scores = extract_mol1_sample_scores(pred_dir, tid, pred_dict, n_samples)
        best_idx = max(range(n_samples), key=lambda i: float(scores[i]))
        cif_path = out_dir / "b0_sample_0.cif"
        shutil.copy2(sample_paths[best_idx], cif_path)

        di0_arrays = _compute_distogram_lite_chunked(
            cap["model"], z_trunk, self._bin_edges, self._bin_centers
        )
        feat = data["input_feature_dict"]
        L = int(z_trunk.shape[0])
        asym_np = feat["asym_id"].detach().cpu().numpy().reshape(-1)[:L].astype(np.int32)
        a2t_np = feat["atom_to_token_idx"].detach().cpu().numpy().reshape(-1)
        is_prot_np = (
            feat["is_protein"].detach().cpu().numpy().reshape(-1)[:L].astype(bool)
            if "is_protein" in feat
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
        coords_all = pred_dict["coordinate"]
        coords_all_np = (
            coords_all.detach().float().cpu().numpy()
            if torch.is_tensor(coords_all)
            else np.asarray(coords_all, dtype=np.float32)
        )
        if coords_all_np.ndim == 2:
            coords_all_np = coords_all_np[None, ...]
        elif coords_all_np.ndim == 4 and coords_all_np.shape[0] == 1:
            coords_all_np = coords_all_np[0]
        saved_arr = extract_cif_plddt_and_atoms(cif_path)
        raw_best_idx = match_mol1_raw_sample_index(
            np.asarray(saved_arr.coord, dtype=np.float32), coords_all_np, tol_a=5e-2
        )
        coords_b = coords_all_np[raw_best_idx]
        decoded_plddt = decode_mol1_plddt(pred_dict.get("plddt"), sample_idx=raw_best_idx)
        tok_plddt = None
        atom_plddt = None
        if decoded_plddt is not None:
            if decoded_plddt.shape[0] == L:
                tok_plddt = decoded_plddt
            else:
                atom_plddt = decoded_plddt
        elif hasattr(saved_arr, "b_factor"):
            atom_plddt = np.asarray(saved_arr.b_factor, dtype=np.float32)

        x0_arrays = extract_x0_from_token_map(
            atom_array,
            coords_b,
            atom_plddt,
            token_map,
            atom_to_token_idx=a2t_np,
            token_plddt=tok_plddt,
        )
        elapsed = round(time.time() - t0, 3)
        write_confidence_json(
            out_dir,
            target_id=tid,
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
                "target_id": tid,
                "seed": int(seed),
                "num_recycles": eff_recycles,
                "n_cycles": n_cycles,
                "num_samples": n_samples,
                "best_sample_idx": int(best_idx),
                "raw_best_sample_idx": int(raw_best_idx),
                "ranking_scores": [float(x) for x in scores],
                "num_sampling_steps": int(num_sampling_steps),
                "use_msa": self.use_msa,
                "elapsed_s": elapsed,
            },
        )
        return cache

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
        seed_everything(seed)
        cap = self._run_mol1_job(
            target_spec,
            out_dir,
            seed=seed,
            n_cycles=n_cycles,
            n_samples=n_samples,
            n_steps=int(steering_cfg.num_sampling_steps),
            edit_json_path=edit_path,
            steering_cfg=steering_cfg,
            dump_cache=False,
        )
        tid = target_spec.target_id
        pred_dir = out_dir / tid / f"seed_{int(seed)}" / "predictions"
        cif_paths: list[Path] = []
        for s_idx in range(n_samples):
            src = pred_dir / f"{tid}_sample_{s_idx}.cif"
            if not src.is_file():
                raise FileNotFoundError(f"[mol1] missing steered sample CIF: {src}")
            dst = out_dir / f"sample_{s_idx}.cif"
            shutil.copy2(src, dst)
            cif_paths.append(dst)
        scores = extract_mol1_sample_scores(pred_dir, tid, cap.get("pred_dict"), len(cif_paths))
        is_noop = bool(cap["was_noop"])
        tto_metrics = dict(cap["tto_metrics"])
        tto_metrics.setdefault("is_noop", is_noop)
        elapsed = round(time.time() - t0, 3)
        L_tok = int(cap["data"]["input_feature_dict"]["asym_id"].numel()) if cap.get("data") else 0
        write_confidence_json(
            out_dir,
            target_id=tid,
            num_tokens=L_tok,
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
