"""Distogram bin geometries and symmetrized physics moment extraction."""

from __future__ import annotations

import math

import numpy as np

OF3_DISTOGRAM_BIN_MIN: float = 2.0
OF3_DISTOGRAM_BIN_MAX: float = 22.0
OF3_DISTOGRAM_NO_BINS: int = 64
OF3_DISTOGRAM_BIN_SIZE: float = (
    OF3_DISTOGRAM_BIN_MAX - OF3_DISTOGRAM_BIN_MIN
) / OF3_DISTOGRAM_NO_BINS
BOLTZ2_INTERIOR_BIN_WIDTH: float = (22.0 - 2.0) / 62.0
CONTACT_THRESHOLD_A: float = 8.0


def of3_distogram_bins() -> tuple[np.ndarray, np.ndarray]:
    """Return exact (bin_edges[65], bin_centers[64]) for OpenFold3 / Mol-1 / Protenix / ESMFold2.

    Uniform 64 bins spanning [2.0, 22.0] A with width 0.3125 A.
    """
    edges = np.linspace(
        OF3_DISTOGRAM_BIN_MIN,
        OF3_DISTOGRAM_BIN_MAX,
        OF3_DISTOGRAM_NO_BINS + 1,
        dtype=np.float32,
    )
    centers = (
        OF3_DISTOGRAM_BIN_MIN
        + 0.5 * OF3_DISTOGRAM_BIN_SIZE
        + np.arange(OF3_DISTOGRAM_NO_BINS, dtype=np.float32) * OF3_DISTOGRAM_BIN_SIZE
    )
    return edges, centers


def boltz2_distogram_bins() -> tuple[np.ndarray, np.ndarray]:
    """Return exact (bin_edges[65], bin_centers[64]) matching Boltz-2 `featurizerv2.py`.

    Boltz-2 bins distances with 63 interior cutpoints `linspace(2.0, 22.0, 63)`
    (interior bin width `20.0 / 62.0 = 0.32258065 A`):
      - Bin 0: `(-inf, 2.0]`
      - Bins 1..62: `(boundaries[k-1], boundaries[k]]`
      - Bin 63: `(22.0, +inf)`
    """
    boundaries = np.linspace(2.0, 22.0, 63, dtype=np.float32)
    step = np.float32(BOLTZ2_INTERIOR_BIN_WIDTH)
    edges = np.concatenate(
        [
            np.array([2.0 - step], dtype=np.float32),
            boundaries,
            np.array([22.0 + step], dtype=np.float32),
        ]
    )
    centers = np.concatenate(
        [
            np.array([2.0], dtype=np.float32),
            0.5 * (boundaries[:-1] + boundaries[1:]),
            np.array([22.0], dtype=np.float32),
        ]
    )
    return edges, centers


def _softmax_f32(logits: np.ndarray) -> np.ndarray:
    x = logits.astype(np.float32, copy=False)
    x = x - np.max(x, axis=-1, keepdims=True)
    ex = np.exp(x)
    return ex / np.sum(ex, axis=-1, keepdims=True)


def compute_distogram_lite(
    probs_ll64: np.ndarray,
    bin_edges: np.ndarray,
    bin_centers: np.ndarray,
    contact_threshold_a: float = CONTACT_THRESHOLD_A,
) -> dict[str, np.ndarray]:
    """Compute symmetrized lightweight physics moments from (L, L, B) distogram probabilities.

    Returns dict with keys:
      - `expected_dist`: float32 `(L, L)` clipped to `[2.0, 22.0]`
      - `entropy_norm`: float32 `(L, L)` Shannon entropy normalized by `log(B)` in `[0, 1]`
      - `p_contact_8a`: float32 `(L, L)` piecewise-uniform integral of `P(d < contact_threshold_a)`
      - `bin_edges`: float32 `(B + 1,)`
      - `bin_centers`: float32 `(B,)`
    """
    probs = np.asarray(probs_ll64, dtype=np.float32)
    edges = np.asarray(bin_edges, dtype=np.float32)
    centers = np.asarray(bin_centers, dtype=np.float32)
    if probs.ndim != 3 or probs.shape[0] != probs.shape[1]:
        raise ValueError(f"Expected square 3D probs (L, L, B), got {probs.shape}")
    n_bins = int(probs.shape[2])
    if centers.shape != (n_bins,) or edges.shape != (n_bins + 1,):
        raise ValueError(
            f"Bin shape mismatch for B={n_bins}: edges={edges.shape}, centers={centers.shape}"
        )
    if not (np.all(np.isfinite(probs)) and np.all(np.isfinite(edges)) and np.all(np.isfinite(centers))):
        raise ValueError("Distogram probabilities or bin arrays contain NaN or Inf")
    if float(probs.min()) < -1e-6:
        raise ValueError(f"Distogram probabilities must be non-negative, got min={float(probs.min())}")

    # Symmetrize and normalize cleanly for numerical stability
    probs = np.clip(0.5 * (probs + np.swapaxes(probs, 0, 1)), 0.0, None)
    denom = np.sum(probs, axis=-1, keepdims=True)
    if float(denom.min()) <= 0.0:
        raise ValueError("Distogram probability slice sums to zero")
    probs = probs / denom

    d_lo = float(min(OF3_DISTOGRAM_BIN_MIN, float(centers[0])))
    d_hi = float(max(OF3_DISTOGRAM_BIN_MAX, float(centers[-1])))
    expected_dist = np.sum(probs * centers[None, None, :], axis=-1, dtype=np.float32)
    expected_dist = np.clip(expected_dist, d_lo, d_hi).astype(np.float32)

    p_safe = np.clip(probs, 1e-12, 1.0)
    entropy = -np.sum(probs * np.log(p_safe), axis=-1, dtype=np.float32)
    log_b = math.log(float(n_bins)) if n_bins > 1 else 1.0
    entropy_norm = np.clip(entropy / log_b, 0.0, 1.0).astype(np.float32)

    widths = np.maximum(edges[1:] - edges[:-1], np.float32(1e-6))
    bin_weights = np.clip((float(contact_threshold_a) - edges[:-1]) / widths, 0.0, 1.0).astype(np.float32)
    p_contact = np.clip(
        np.sum(probs * bin_weights[None, None, :], axis=-1, dtype=np.float32),
        0.0,
        1.0,
    ).astype(np.float32)

    expected_dist = (0.5 * (expected_dist + expected_dist.T)).astype(np.float32)
    entropy_norm = (0.5 * (entropy_norm + entropy_norm.T)).astype(np.float32)
    p_contact = (0.5 * (p_contact + p_contact.T)).astype(np.float32)

    return {
        "expected_dist": expected_dist,
        "entropy_norm": entropy_norm,
        "p_contact_8a": p_contact,
        "bin_edges": edges.copy(),
        "bin_centers": centers.copy(),
    }


def compute_distogram_lite_from_logits(
    logits_ll64: np.ndarray,
    bin_edges: np.ndarray,
    bin_centers: np.ndarray,
    contact_threshold_a: float = CONTACT_THRESHOLD_A,
) -> dict[str, np.ndarray]:
    """Symmetrize raw (L, L, B) distogram logits, softmax in float32, and compute moments."""
    arr = np.asarray(logits_ll64, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"Expected square 3D logits (L, L, B), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Distogram logits contain NaN or Inf")
    arr = 0.5 * (arr + np.swapaxes(arr, 0, 1))
    probs = _softmax_f32(arr)
    return compute_distogram_lite(
        probs,
        bin_edges=bin_edges,
        bin_centers=bin_centers,
        contact_threshold_a=contact_threshold_a,
    )
