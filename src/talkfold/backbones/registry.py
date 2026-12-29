"""Lazy backbone registry resolving external checkpoints solely via kwargs or env vars."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

from talkfold.backbones.base import BackboneRunner, add_env_sys_path, default_device

if TYPE_CHECKING:
    import torch

AVAILABLE_BACKBONES: tuple[str, ...] = (
    "mol1",
    "boltz2",
    "of3",
    "esmfold2",
    "protenix",
    "opendde_v2",
)

_ALIASES: dict[str, str] = {
    "mol1": "mol1",
    "mol-1": "mol1",
    "boltz2": "boltz2",
    "boltz-2": "boltz2",
    "of3": "of3",
    "openfold3": "of3",
    "of3-p2": "of3",
    "esmfold2": "esmfold2",
    "esm2": "esmfold2",
    "protenix": "protenix",
    "protenix-v2": "protenix",
    "opendde_v2": "opendde_v2",
    "opendde": "opendde_v2",
}


def canonical_backbone_name(name: str) -> str:
    """Normalize a backbone name or raise `ValueError` for unknown names."""
    key = str(name).strip().lower()
    if key not in _ALIASES:
        raise ValueError(
            f"Unknown backbone {name!r}; expected one of {AVAILABLE_BACKBONES}"
        )
    return _ALIASES[key]


def _env_or_arg(explicit: str | Path | None, env_var: str) -> str | None:
    if explicit is not None and str(explicit).strip():
        return str(explicit).strip()
    val = os.environ.get(env_var, "").strip()
    return val or None


def resolve_backbone_paths(
    name: str,
    *,
    checkpoint: str | Path | None = None,
    cache_dir: str | Path | None = None,
    esmc_checkpoint: str | Path | None = None,
    data_root: str | Path | None = None,
) -> dict[str, str | None]:
    """Resolve external checkpoint/cache/root paths from explicit kwargs or env vars.

    Environment variables:
      - `mol1`: `TALKFOLD_MOL1_CKPT`, `MOL_ROOT_DIR`
      - `boltz2`: `TALKFOLD_BOLTZ2_CACHE` (falls back to `~/.boltz` if that directory exists)
      - `of3`: `TALKFOLD_OF3_CKPT`
      - `esmfold2`: `TALKFOLD_ESMFOLD2_CKPT`, `TALKFOLD_ESMC_CKPT`
      - `protenix`: `TALKFOLD_PROTENIX_CKPT`, `TALKFOLD_DATA_ROOT`, `PROTENIX_ROOT_DIR`
      - `opendde_v2`: `TALKFOLD_OPENDDE_CKPT`, `TALKFOLD_DATA_ROOT`, `PROTENIX_ROOT_DIR`
    """
    canon = canonical_backbone_name(name)
    resolved_data_root = _env_or_arg(data_root, "TALKFOLD_DATA_ROOT")

    if canon == "mol1":
        return {
            "backbone": canon,
            "checkpoint": _env_or_arg(checkpoint, "TALKFOLD_MOL1_CKPT"),
            "root_dir": _env_or_arg(None, "MOL_ROOT_DIR"),
            "data_root": resolved_data_root,
        }
    if canon == "boltz2":
        b_cache = _env_or_arg(cache_dir, "TALKFOLD_BOLTZ2_CACHE")
        if b_cache is None:
            home_boltz = Path.home() / ".boltz"
            if home_boltz.is_dir():
                b_cache = str(home_boltz)
        return {
            "backbone": canon,
            "cache_dir": b_cache,
            "checkpoint": _env_or_arg(checkpoint, "TALKFOLD_BOLTZ2_CKPT"),
            "data_root": resolved_data_root,
        }
    if canon == "of3":
        return {
            "backbone": canon,
            "checkpoint": _env_or_arg(checkpoint, "TALKFOLD_OF3_CKPT"),
            "data_root": resolved_data_root,
        }
    if canon == "esmfold2":
        return {
            "backbone": canon,
            "checkpoint": _env_or_arg(checkpoint, "TALKFOLD_ESMFOLD2_CKPT"),
            "esmc_checkpoint": _env_or_arg(esmc_checkpoint, "TALKFOLD_ESMC_CKPT"),
            "data_root": resolved_data_root,
        }
    if canon == "protenix":
        return {
            "backbone": canon,
            "checkpoint": _env_or_arg(checkpoint, "TALKFOLD_PROTENIX_CKPT"),
            "root_dir": _env_or_arg(None, "PROTENIX_ROOT_DIR"),
            "data_root": resolved_data_root,
        }
    if canon == "opendde_v2":
        return {
            "backbone": canon,
            "checkpoint": _env_or_arg(checkpoint, "TALKFOLD_OPENDDE_CKPT"),
            "root_dir": _env_or_arg(None, "PROTENIX_ROOT_DIR"),
            "data_root": resolved_data_root,
        }
    raise ValueError(f"Unhandled backbone: {canon!r}")


def _require_path(value: str | None, label: str, env_var: str) -> Path:
    if not value:
        raise ValueError(
            f"Missing {label}. Pass it explicitly or set environment variable {env_var}."
        )
    return Path(value).expanduser()


def load_backbone(
    name: str,
    checkpoint: str | Path | None = None,
    cache_dir: str | Path | None = None,
    device: str | torch.device | None = None,
    **kwargs: Any,
) -> BackboneRunner:
    """Lazily instantiate a frozen co-folding `BackboneRunner`.

    No model library is imported until its backbone is requested, keeping lightweight
    CPU-only tooling and unit tests fast and dependency-minimal.
    """
    canon = canonical_backbone_name(name)
    paths = resolve_backbone_paths(
        canon,
        checkpoint=checkpoint,
        cache_dir=cache_dir,
        esmc_checkpoint=kwargs.pop("esmc_checkpoint", None),
        data_root=kwargs.pop("data_root", None),
    )

    if canon == "mol1":
        ckpt_p = _require_path(paths["checkpoint"], "Mol-1 checkpoint", "TALKFOLD_MOL1_CKPT")
        add_env_sys_path("MOL_ROOT_DIR")
        from talkfold.backbones.mol1 import Mol1Runner

        return Mol1Runner(checkpoint=ckpt_p, device=device or default_device(), **kwargs)

    if canon == "boltz2":
        cache_p = _require_path(
            paths["cache_dir"], "Boltz-2 cache directory", "TALKFOLD_BOLTZ2_CACHE"
        )
        from talkfold.backbones.boltz2 import Boltz2Runner

        return Boltz2Runner(
            cache_dir=cache_p,
            checkpoint=paths["checkpoint"],
            device=device or default_device(),
            **kwargs,
        )

    if canon == "of3":
        ckpt_p = _require_path(paths["checkpoint"], "OpenFold3 checkpoint", "TALKFOLD_OF3_CKPT")
        from talkfold.backbones.of3 import OpenFold3Runner

        return OpenFold3Runner(checkpoint=ckpt_p, device=device or default_device(), **kwargs)

    if canon == "esmfold2":
        ckpt_p = _require_path(
            paths["checkpoint"], "ESMFold2 checkpoint", "TALKFOLD_ESMFOLD2_CKPT"
        )
        esmc_p = _require_path(
            paths["esmc_checkpoint"], "ESMC-6B checkpoint", "TALKFOLD_ESMC_CKPT"
        )
        from talkfold.backbones.esmfold2 import ESMFold2Runner

        return ESMFold2Runner(
            checkpoint=ckpt_p, esmc_checkpoint=esmc_p, device=device or default_device(), **kwargs
        )

    if canon == "protenix":
        ckpt_p = _require_path(
            paths["checkpoint"], "Protenix-v2 checkpoint", "TALKFOLD_PROTENIX_CKPT"
        )
        add_env_sys_path("PROTENIX_ROOT_DIR")
        from talkfold.backbones.protenix import ProtenixRunner

        return ProtenixRunner(
            checkpoint=ckpt_p, variant="protenix", device=device or default_device(), **kwargs
        )

    if canon == "opendde_v2":
        ckpt_p = _require_path(
            paths["checkpoint"], "OpenDDE v2 checkpoint", "TALKFOLD_OPENDDE_CKPT"
        )
        add_env_sys_path("PROTENIX_ROOT_DIR")
        from talkfold.backbones.protenix import ProtenixRunner

        return ProtenixRunner(
            checkpoint=ckpt_p, variant="opendde_v2", device=device or default_device(), **kwargs
        )

    raise ValueError(f"Unhandled backbone: {canon!r}")
