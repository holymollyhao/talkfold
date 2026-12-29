"""Shared data contracts and locked TalkFold configuration defaults."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Literal

EntityType = Literal["protein", "ligand", "dna", "rna", "ion", "glycan", "modified_protein"]
BackboneName = Literal["mol1", "boltz2", "of3", "esmfold2", "protenix"]
BackendName = Literal["codex", "agy", "claude", "api"]
APIProvider = Literal["openai", "gemini", "google-genai", "anthropic"]
ExistsMode = Literal["smooth_min", "min"]

SANITIZER_VERSION = "1.0.0"

# Steering defaults
DEFAULT_ADAPTER_RANK = 8
DEFAULT_TTO_LR = 0.03
DEFAULT_TTO_STEPS = 40
DEFAULT_EXISTS_MODE: ExistsMode = "smooth_min"
DEFAULT_EXISTS_BETA = 4.0
DEFAULT_KEEP_WEIGHT = 0.0
DEFAULT_ZREG_WEIGHT = 0.0
DEFAULT_FINAL_RECYCLE_ONLY = True


class RunStage(str, Enum):
    CACHE = "cache"
    AGENT = "agent"
    STEER = "steer"
    EVALUATE = "evaluate"
    ALL = "all"


@dataclass(frozen=True)
class ChainSpec:
    """Normalized description of a single chain/entity instance in a user target."""

    chain_id: str
    entity_type: EntityType = "protein"
    sequence: str | None = None
    smiles: str | None = None
    ccd: str | None = None
    msa_path: Path | None = None
    count: int = 1
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["msa_path"] = str(self.msa_path) if self.msa_path is not None else None
        return d


@dataclass(frozen=True)
class TokenInfo:
    """Authoritative per-token entry produced by a co-folding backbone featurizer."""

    global_index: int
    asym_id: int
    chain_id: str
    entity_type: EntityType
    seq_index: int | None  # 1-based polymer residue index (None for non-polymer atom tokens)
    res_name: str
    atom_name: str | None = None  # representative atom (CA/C/N for polymer, heavy atom name for ligand)
    is_protein: bool = True
    is_modified: bool = False


@dataclass(frozen=True)
class TargetSpec:
    """Canonical representation of any prediction target (single-chain, complex, protein-ligand)."""

    target_id: str
    chains: tuple[ChainSpec, ...]
    instruction: str = ""
    reference_cifs: tuple[Path, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def num_chains(self) -> int:
        return sum(max(1, int(c.count)) for c in self.chains)

    @property
    def is_single_protein(self) -> bool:
        return len(self.chains) == 1 and self.chains[0].count == 1 and self.chains[0].entity_type == "protein"

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_id": self.target_id,
            "chains": [c.to_dict() for c in self.chains],
            "instruction": self.instruction,
            "reference_cifs": [str(p) for p in self.reference_cifs],
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class SteeringConfig:
    """Locked TalkFold TTO & rollout settings (final-recycle-only BlockLocalLowRank)."""

    rank: int = DEFAULT_ADAPTER_RANK
    lr: float = DEFAULT_TTO_LR
    steps: int = DEFAULT_TTO_STEPS
    exists_mode: ExistsMode = DEFAULT_EXISTS_MODE
    exists_beta: float = DEFAULT_EXISTS_BETA
    keep_weight: float = DEFAULT_KEEP_WEIGHT
    zreg_weight: float = DEFAULT_ZREG_WEIGHT
    final_recycle_only: bool = DEFAULT_FINAL_RECYCLE_ONLY
    num_recycles: int | None = None  # None -> backbone default (e.g., 0 / R=1 switching, 19 / N_cycle=20 complex)
    num_sampling_steps: int = 200
    num_samples: int = 5
    num_seeds: int = 1
    base_seed: int = 42
    seed_stride: int = 1009
    se3_randomize: bool = True
    se3_seed: int = 42
    max_agent_turns: int = 6
    agent_timeout_s: int = 360
    python_timeout_s: float = 60.0
    grad_clip_norm: float = 1.0
    eta_min_ratio: float = 0.1
    row_chunk: int = 256

    def validate(self) -> None:
        if self.rank < 1:
            raise ValueError(f"rank must be >= 1, got {self.rank}")
        if self.lr <= 0.0:
            raise ValueError(f"lr must be > 0, got {self.lr}")
        if self.steps < 0:
            raise ValueError(f"steps must be >= 0, got {self.steps}")
        if self.exists_beta <= 0.0:
            raise ValueError(f"exists_beta must be > 0, got {self.exists_beta}")
        if not self.final_recycle_only:
            raise ValueError("TalkFold requires final_recycle_only=True (last-only TTO).")
        if self.keep_weight != 0.0 or self.zreg_weight != 0.0:
            raise ValueError("Locked TalkFold standard requires keep_weight=0.0 and zreg_weight=0.0.")
        if self.num_samples < 1 or self.num_seeds < 1:
            raise ValueError("num_samples and num_seeds must be >= 1.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CaseResult:
    """Unified output record returned by `talkfold.pipeline.run_case()`."""

    target_id: str
    backbone: str
    backend: str
    model: str
    cache_digest: str
    out_dir: str
    status: Literal["OK", "FAILED", "SKIPPED"]
    seed_idx: int = 0
    is_noop: bool = False
    edit_json_path: str | None = None
    decision_summary_path: str | None = None
    audit_json_path: str | None = None
    baseline_cif_path: str | None = None
    steered_cif_paths: list[str] = field(default_factory=list)
    ranking_scores: list[float] = field(default_factory=list)
    tto_metrics: dict[str, Any] = field(default_factory=dict)
    eval_metrics: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    error: str = ""
    elapsed_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
