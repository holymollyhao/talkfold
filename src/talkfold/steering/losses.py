"""Clause-based edit.json loader, Fréchet TTO loss, and shared optimizer loop."""

from __future__ import annotations

import contextlib
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

import numpy as np

from talkfold.types import (
    DEFAULT_ADAPTER_RANK,
    DEFAULT_EXISTS_BETA,
    DEFAULT_EXISTS_MODE,
    DEFAULT_TTO_LR,
    DEFAULT_TTO_STEPS,
    SteeringConfig,
)

if TYPE_CHECKING:
    import torch

    from talkfold.steering.adapter import BlockLocalLowRankAdapter


def is_noop_edit_file(edit_path: Path | str) -> bool:
    """Return True iff a schema-valid `edit.json` (or legacy `.npz`) has zero active clauses.

    Raises `FileNotFoundError` when `edit_path` is missing and `ValueError` on malformed
    JSON or invalid edit schema (never silently treats corrupt inputs as NO-OP).
    """
    p = Path(edit_path)
    if not p.is_file():
        raise FileNotFoundError(f"Edit file does not exist: {p}")
    if p.suffix.lower() == ".json":
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSON in edit file {p}: {exc}") from exc
        if not isinstance(raw, dict):
            raise ValueError(f"Expected JSON object in {p}, got {type(raw).__name__}")
        if "clauses" not in raw or not isinstance(raw["clauses"], list):
            raise ValueError(f"Missing or non-list 'clauses' in {p}")
        clauses = raw["clauses"]
        if not clauses:
            return True
        has_active = False
        for idx, c in enumerate(clauses):
            if not isinstance(c, dict):
                raise ValueError(f"Clause {idx} must be a dict in {p}")
            for req in ("op", "anchor", "partners", "log_w"):
                if req not in c:
                    raise ValueError(f"Clause {idx} missing required key {req!r} in {p}")
            op = str(c["op"]).strip().lower()
            if op not in ("pair", "exists", "forall"):
                raise ValueError(f"Clause {idx} invalid op={op!r} in {p}")
            if isinstance(c["anchor"], bool) or not isinstance(c["anchor"], int) or c["anchor"] < 0:
                raise ValueError(f"Clause {idx} invalid anchor={c['anchor']!r} in {p}")
            anchor = int(c["anchor"])
            if not isinstance(c["partners"], list):
                raise ValueError(f"Clause {idx} 'partners' must be a list in {p}")
            partners: list[int] = []
            for q in c["partners"]:
                if isinstance(q, bool) or not isinstance(q, int) or q < 0:
                    raise ValueError(f"Clause {idx} invalid partner={q!r} in {p}")
                if q != anchor:
                    partners.append(int(q))
            if op == "pair" and len(partners) != 1:
                raise ValueError(
                    f"Clause {idx} op='pair' requires 1 non-self partner, got {len(partners)} in {p}"
                )
            lw = np.asarray(c["log_w"], dtype=np.float32)
            if lw.shape != (64,) or not np.all(np.isfinite(lw)):
                raise ValueError(f"Clause {idx} invalid log_w shape={lw.shape} in {p}")
            if not partners:
                continue
            lw = lw - float(np.max(lw))
            if float(np.min(lw)) < -1e-3:
                has_active = True
        return not has_active
    with np.load(p) as z:
        if "log_w" in z.files:
            lw = z["log_w"].astype(np.float32)
            if lw.ndim != 3 or lw.shape[-1] != 64 or not np.all(np.isfinite(lw)):
                raise ValueError(f"Invalid log_w array in {p}: shape={lw.shape}")
            lw = lw - np.max(lw, axis=-1, keepdims=True)
            return float(np.min(lw)) >= -1e-3
        matched_any = False
        for key in ("edit_mask", "unpin_mask", "bound_mask"):
            if key in z.files:
                matched_any = True
                arr = np.asarray(z[key], dtype=np.float32)
                if not np.all(np.isfinite(arr)):
                    raise ValueError(f"Non-finite values in {key} of {p}")
                if float(np.max(arr)) > 0.05:
                    return False
        if not matched_any:
            raise ValueError(f"Unrecognized edit NPZ schema in {p}: keys={z.files}")
        return True


def load_edit_json(
    json_path: Path | str,
    L: int,
    device: torch.device | str,
) -> tuple[dict[str, Any], bool]:
    """Load unified `edit.json` (`clauses` + `free_residues`); return `(target_dict, is_noop)`."""
    import torch

    path = Path(json_path)
    dev = torch.device(device)
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw_clauses = raw.get("clauses") or []
    raw_free = raw.get("free_residues") or []

    clauses: list[dict[str, Any]] = []
    for idx, c in enumerate(raw_clauses):
        op = str(c["op"]).strip().lower()
        if op not in ("pair", "exists", "forall"):
            raise ValueError(f"Clause {idx} invalid op={op!r} in {path}")
        anchor = int(c["anchor"])
        if not (0 <= anchor < L):
            raise ValueError(f"Clause {idx} anchor={anchor} out of range [0, {L}) in {path}")
        partners = [int(p) for p in c["partners"] if int(p) != anchor]
        if not partners:
            continue
        if op == "pair" and len(partners) != 1:
            raise ValueError(
                f"Clause {idx} op='pair' requires 1 partner, got {len(partners)} in {path}"
            )
        for p in partners:
            if not (0 <= p < L):
                raise ValueError(f"Clause {idx} partner={p} out of range [0, {L}) in {path}")
        lw = np.asarray(c["log_w"], dtype=np.float32)
        if lw.shape != (64,) or not np.all(np.isfinite(lw)):
            raise ValueError(f"Clause {idx} invalid log_w shape={lw.shape} in {path}")
        lw = np.clip(lw - float(np.max(lw)), -50.0, 0.0).astype(np.float32)
        if float(np.min(lw)) >= -1e-3:
            continue
        clauses.append(
            {
                "op": op,
                "anchor": anchor,
                "partners": torch.tensor(partners, device=dev, dtype=torch.long),
                "log_w": torch.from_numpy(lw).to(device=dev, dtype=torch.float32),
            }
        )

    free_res = sorted({int(r) for r in raw_free if 0 <= int(r) < L})
    is_noop = len(clauses) == 0
    return {"clauses": clauses, "free_residues": free_res}, is_noop


def compute_clause_tto_loss(
    log_p: torch.Tensor,
    clauses: list[dict[str, Any]],
    *,
    exists_mode: str = DEFAULT_EXISTS_MODE,
    beta: float = DEFAULT_EXISTS_BETA,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Unified Fréchet min/max clause NLL over 64-bin distogram (ZERO L_keep, ZERO L_zreg).

        n_ij(w) = -logsumexp_b(log p_ij(b) + log_w(b)) >= 0
        op == 'pair':                    n_ij(w)
        op == 'exists':
            exists_mode == 'min':        min_{j in B} n_ij(w)
            exists_mode == 'smooth_min': clamp(-1/beta * logsumexp_{j in B}(-beta * n_ij(w)), min=0.0)
        op == 'forall':                  max_{j in B} n_ij(w)
        L = mean_{c in C} L_c
    """
    if exists_mode not in ("min", "smooth_min"):
        raise ValueError(f"Unknown exists_mode={exists_mode!r}")
    import torch

    if float(beta) <= 0.0:
        raise ValueError(f"beta must be > 0, got {beta}")
    if not clauses:
        zero = log_p.sum() * 0.0
        return zero, {
            "loss": 0.0,
            "l_edit": 0.0,
            "n_clauses": 0,
            "n_pair": 0,
            "n_exists": 0,
            "n_forall": 0,
        }

    log_p_f = log_p.float()
    clause_losses: list[torch.Tensor] = []
    n_pair = 0
    n_exists = 0
    n_forall = 0
    beta_f = float(beta)

    for c in clauses:
        op = str(c["op"])
        i = int(c["anchor"])
        partners = c["partners"]
        if not isinstance(partners, torch.Tensor):
            partners = torch.tensor(partners, device=log_p.device, dtype=torch.long)
        else:
            partners = partners.to(device=log_p.device, dtype=torch.long)
        lw = c["log_w"]
        if not isinstance(lw, torch.Tensor):
            lw = torch.tensor(lw, device=log_p.device, dtype=torch.float32)
        else:
            lw = lw.to(device=log_p.device, dtype=torch.float32)
        lw = (lw - lw.amax()).clamp(min=-50.0, max=0.0)

        n_ij = (-torch.logsumexp(log_p_f[i, partners, :] + lw[None, :], dim=-1)).clamp(min=0.0)

        if op == "pair":
            n_pair += 1
            clause_losses.append(n_ij.min())
        elif op == "exists":
            n_exists += 1
            if int(n_ij.numel()) == 1 or exists_mode == "min":
                clause_losses.append(n_ij.min())
            else:
                sm = -torch.logsumexp(-beta_f * n_ij, dim=-1) / beta_f
                clause_losses.append(sm.clamp(min=0.0))
        elif op == "forall":
            n_forall += 1
            clause_losses.append(n_ij.max())
        else:
            raise ValueError(f"Unknown clause op={op!r}")

    loss = torch.stack(clause_losses).mean()
    lv = float(loss.detach().item())
    return loss, {
        "loss": lv,
        "l_edit": lv,
        "n_clauses": len(clauses),
        "n_pair": n_pair,
        "n_exists": n_exists,
        "n_forall": n_forall,
    }


def _normalize_logits_ll64(logits: torch.Tensor) -> torch.Tensor:
    """Normalize raw distogram logits to symmetric `(L, L, 64)` float32 tensor."""
    if logits.ndim == 5:
        logits = logits[0, :, :, 0, :]
    elif logits.ndim == 4:
        logits = logits[0]
    if logits.ndim != 3 or logits.shape[0] != logits.shape[1]:
        raise ValueError(f"Expected distogram logits (L, L, 64), got shape={tuple(logits.shape)}")
    lf = logits.float()
    return 0.5 * (lf + lf.transpose(0, 1))


def run_block_lowrank_tto(
    z_pre: torch.Tensor,
    target_dict: dict[str, Any],
    asym_id: torch.Tensor | None,
    *,
    forward_distogram_logits: Callable[[torch.Tensor], torch.Tensor] | None = None,
    forward_loss: Callable[[torch.Tensor, list[dict[str, Any]], str, float], tuple[torch.Tensor, dict[str, float]]] | None = None,
    steering_cfg: SteeringConfig | None = None,
    rank: int = DEFAULT_ADAPTER_RANK,
    lr: float = DEFAULT_TTO_LR,
    steps: int = DEFAULT_TTO_STEPS,
    exists_mode: str = DEFAULT_EXISTS_MODE,
    exists_beta: float = DEFAULT_EXISTS_BETA,
    grad_clip_norm: float = 1.0,
    eta_min_ratio: float = 0.1,
    row_chunk: int = 256,
    forward_context: Callable[[], contextlib.AbstractContextManager[Any]] | None = None,
    offload_z_pre_cpu: bool = False,
) -> tuple[BlockLocalLowRankAdapter, dict[str, Any]]:
    """Shared BlockLocalLowRank optimizer for all backbones.

    Runs `Adam` + `CosineAnnealingLR(eta_min=lr * eta_min_ratio)` + `clip_grad_norm_(1.0)`
    with ZERO `L_keep` and ZERO `L_zreg`, restoring the lowest-loss adapter checkpoint.
    Provide exactly one of `forward_distogram_logits(z_in)` or `forward_loss(z_in, clauses, exists_mode, beta)`.
    """
    if (forward_distogram_logits is None) == (forward_loss is None):
        raise ValueError("Provide exactly one of forward_distogram_logits or forward_loss")

    import torch
    import torch.nn.functional as F

    from talkfold.steering.adapter import BlockLocalLowRankAdapter, build_block_local_support_mask

    if steering_cfg is not None:
        steering_cfg.validate()
        rank = int(steering_cfg.rank)
        lr = float(steering_cfg.lr)
        steps = int(steering_cfg.steps)
        exists_mode = str(steering_cfg.exists_mode)
        exists_beta = float(steering_cfg.exists_beta)
        grad_clip_norm = float(steering_cfg.grad_clip_norm)
        eta_min_ratio = float(steering_cfg.eta_min_ratio)
        row_chunk = int(steering_cfg.row_chunk)

    if z_pre.ndim == 4:
        L = int(z_pre.shape[1])
        c_z = int(z_pre.shape[-1])
    elif z_pre.ndim == 3:
        L = int(z_pre.shape[0])
        c_z = int(z_pre.shape[-1])
    else:
        raise ValueError(f"Expected 3D or 4D z_pre, got shape={tuple(z_pre.shape)}")

    device = z_pre.device
    clauses = list(target_dict.get("clauses") or [])
    free_residues = list(target_dict.get("free_residues") or [])

    if asym_id is None:
        asym_vec = torch.zeros((L,), device=device, dtype=torch.long)
    else:
        asym_vec = asym_id.to(device=device, dtype=torch.long).reshape(-1)[:L]

    support_mask = build_block_local_support_mask(
        L=L,
        asym_id=asym_vec,
        clauses=clauses,
        free_residues=free_residues,
        device=device,
    )
    support_frac = float(support_mask.mean().item()) if L > 0 else 0.0

    adapter = BlockLocalLowRankAdapter(
        c_z=c_z,
        L=L,
        support_mask=support_mask,
        rank=rank,
        row_chunk=row_chunk,
    ).to(device=device)

    if not clauses or steps <= 0:
        adapter.eval()
        return adapter, {
            "is_noop": len(clauses) == 0,
            "best_loss": 0.0,
            "first_loss": 0.0,
            "last_loss": 0.0,
            "best_step": -1,
            "steps": 0,
            "rank": int(rank),
            "lr": float(lr),
            "exists_mode": str(exists_mode),
            "exists_beta": float(exists_beta),
            "n_clauses": len(clauses),
            "n_pair": sum(1 for c in clauses if str(c.get("op")) == "pair"),
            "n_exists": sum(1 for c in clauses if str(c.get("op")) == "exists"),
            "n_forall": sum(1 for c in clauses if str(c.get("op")) == "forall"),
            "support_frac": round(support_frac, 6),
        }

    z_pre_cpu = z_pre.detach().cpu() if offload_z_pre_cpu else None
    z_pre_g = None if offload_z_pre_cpu else z_pre.detach().clone()
    ctx_factory = forward_context if forward_context is not None else contextlib.nullcontext

    best_loss = float("inf")
    first_loss = float("nan")
    last_loss = float("nan")
    best_step = -1
    best_metrics: dict[str, float] = {}
    best_state = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}

    with torch.inference_mode(False), torch.enable_grad():
        opt = torch.optim.Adam(adapter.parameters(), lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt,
            T_max=max(1, steps),
            eta_min=lr * eta_min_ratio,
        )
        for step in range(steps):
            opt.zero_grad(set_to_none=True)
            if z_pre_cpu is not None:
                z_tmp = z_pre_cpu.to(device=device)
                z_in = adapter(z_tmp)
                del z_tmp
            else:
                assert z_pre_g is not None
                z_in = adapter(z_pre_g)

            with ctx_factory():
                if forward_loss is not None:
                    loss, m_dict = forward_loss(z_in, clauses, exists_mode, exists_beta)
                else:
                    assert forward_distogram_logits is not None
                    raw_logits = forward_distogram_logits(z_in)
                    logits_f = _normalize_logits_ll64(raw_logits)
                    log_p = F.log_softmax(logits_f, dim=-1)
                    loss, m_dict = compute_clause_tto_loss(
                        log_p=log_p,
                        clauses=clauses,
                        exists_mode=exists_mode,
                        beta=exists_beta,
                    )

            lv = float(loss.detach().item())
            if not math.isfinite(lv):
                raise RuntimeError(f"Non-finite TTO loss at step {step}/{steps}: {lv}")
            if step == 0:
                first_loss = lv
            last_loss = lv
            if lv < best_loss:
                best_loss = lv
                best_step = step
                best_metrics = dict(m_dict)
                best_state = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}

            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), max_norm=grad_clip_norm)
            opt.step()
            sched.step()
            del loss, z_in

        # Evaluate the final updated iterate (crucial for steps=1 and late improvements).
        with torch.no_grad():
            if z_pre_cpu is not None:
                z_tmp = z_pre_cpu.to(device=device)
                z_in = adapter(z_tmp)
                del z_tmp
            else:
                assert z_pre_g is not None
                z_in = adapter(z_pre_g)
            with ctx_factory():
                if forward_loss is not None:
                    post_loss_t, post_m = forward_loss(z_in, clauses, exists_mode, exists_beta)
                else:
                    assert forward_distogram_logits is not None
                    raw_logits = forward_distogram_logits(z_in)
                    logits_f = _normalize_logits_ll64(raw_logits)
                    log_p = F.log_softmax(logits_f, dim=-1)
                    post_loss_t, post_m = compute_clause_tto_loss(
                        log_p=log_p,
                        clauses=clauses,
                        exists_mode=exists_mode,
                        beta=exists_beta,
                    )
            post_lv = float(post_loss_t.detach().item())
            if not math.isfinite(post_lv):
                raise RuntimeError(f"Non-finite post-step TTO loss at step {steps}: {post_lv}")
            last_loss = post_lv
            if post_lv < best_loss:
                best_loss = post_lv
                best_step = int(steps)
                best_metrics = dict(post_m)
                best_state = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}
            del post_loss_t, z_in

    adapter.load_state_dict({k: v.to(device=device) for k, v in best_state.items()})
    adapter.eval()
    del z_pre_cpu, z_pre_g

    metrics: dict[str, Any] = {
        "is_noop": False,
        "best_loss": round(best_loss, 6),
        "first_loss": round(first_loss, 6),
        "last_loss": round(last_loss, 6),
        "best_step": int(best_step),
        "steps": int(steps),
        "rank": int(rank),
        "lr": float(lr),
        "exists_mode": str(exists_mode),
        "exists_beta": float(exists_beta),
        "n_clauses": int(best_metrics.get("n_clauses", len(clauses))),
        "n_pair": int(best_metrics.get("n_pair", 0)),
        "n_exists": int(best_metrics.get("n_exists", 0)),
        "n_forall": int(best_metrics.get("n_forall", 0)),
        "support_frac": round(support_frac, 6),
    }
    return adapter, metrics
