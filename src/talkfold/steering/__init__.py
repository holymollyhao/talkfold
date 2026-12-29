"""TalkFold test-time optimization (TTO) steering primitives."""

from __future__ import annotations

from typing import Any

from talkfold.steering.bins import (
    BOLTZ2_INTERIOR_BIN_WIDTH,
    CONTACT_THRESHOLD_A,
    OF3_DISTOGRAM_BIN_MAX,
    OF3_DISTOGRAM_BIN_MIN,
    OF3_DISTOGRAM_BIN_SIZE,
    OF3_DISTOGRAM_NO_BINS,
    boltz2_distogram_bins,
    compute_distogram_lite,
    compute_distogram_lite_from_logits,
    of3_distogram_bins,
)
from talkfold.steering.losses import is_noop_edit_file

__all__ = [
    "BOLTZ2_INTERIOR_BIN_WIDTH",
    "CONTACT_THRESHOLD_A",
    "OF3_DISTOGRAM_BIN_MAX",
    "OF3_DISTOGRAM_BIN_MIN",
    "OF3_DISTOGRAM_BIN_SIZE",
    "OF3_DISTOGRAM_NO_BINS",
    "BlockLocalLowRankAdapter",
    "boltz2_distogram_bins",
    "build_block_local_support_mask",
    "compute_clause_tto_loss",
    "compute_distogram_lite",
    "compute_distogram_lite_from_logits",
    "is_noop_edit_file",
    "load_edit_json",
    "of3_distogram_bins",
    "run_block_lowrank_tto",
]


def __getattr__(name: str) -> Any:
    if name in ("BlockLocalLowRankAdapter", "build_block_local_support_mask"):
        from talkfold.steering import adapter

        return getattr(adapter, name)
    if name in ("compute_clause_tto_loss", "load_edit_json", "run_block_lowrank_tto"):
        from talkfold.steering import losses

        return getattr(losses, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
