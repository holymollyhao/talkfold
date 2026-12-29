"""Unified TalkFold execution pipeline: cache -> agent -> steer -> evaluate."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import stat
import sys
import tempfile
import threading
import time
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from talkfold.agent.prompts import prompt_template_sha256
from talkfold.isolation import read_regular_file_nofollow
from talkfold.types import (
    SANITIZER_VERSION,
    CaseResult,
    RunStage,
    SteeringConfig,
    TargetSpec,
    TokenInfo,
)
from talkfold.workspace import (
    DI0_ALLOWLIST,
    X0_ALLOWLIST,
    compute_agent_digest,
    compute_baseline_digest,
    compute_steer_digest,
    prepare_sanitized_workspace,
)

if TYPE_CHECKING:
    from talkfold.backbones.base import BackboneRunner, BaselineCache

STAGE_CHOICES: tuple[str, ...] = ("all", "cache", "agent", "steer", "evaluate")


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _atomic_write_json(path: Path, payload: Any) -> None:
    blob = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    _atomic_write_bytes(path, blob)


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file() or path.is_symlink():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str | None:
    if not path.is_file() or path.is_symlink():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _unlink_if_present(path: Path) -> None:
    """Remove a file or symlink if present; raise on any error other than ``FileNotFoundError``."""
    try:
        path.unlink()
    except FileNotFoundError:
        return
    if path.exists() or path.is_symlink():
        raise RuntimeError(f"Failed to unlink {path}")


@contextmanager
def _case_lock(out_dir: Path) -> Iterator[None]:
    """Acquire an exclusive advisory lock guarding concurrent writers to ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_path = out_dir / ".case.lock"
    flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(lock_path), flags, 0o600)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise RuntimeError(f"Lock path is not a regular file: {lock_path}")
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _fingerprint_single_path(raw: str | Path | None) -> str | None:
    text = str(raw or "").strip()
    if not text:
        return None
    p = Path(text).expanduser()
    try:
        if p.is_file():
            st = p.stat()
            return f"file:{p.resolve()}:{st.st_size}:{st.st_mtime_ns}"
        if p.is_dir():
            b2_ckpt = p / "boltz2_conf.ckpt"
            if b2_ckpt.is_file():
                st = b2_ckpt.stat()
                return f"dir:{p.resolve()}:boltz2_conf:{st.st_size}:{st.st_mtime_ns}"
            return f"dir:{p.resolve()}"
    except OSError:
        pass
    return f"spec:{text}"


def _canonical_compare_path(raw: str | Path | None) -> str | None:
    text = str(raw or "").strip()
    if not text:
        return None
    return str(Path(text).expanduser().resolve())


def _checkpoint_fingerprint(
    backbone_name: str,
    checkpoint: str | Path | None,
    cache_dir: str | Path | None,
    backbone_runner: Any | None = None,
) -> str:
    env_ckpt: str | Path | None = checkpoint
    env_cache: str | Path | None = cache_dir
    env_esmc: str | Path | None = None
    req_canon: str | None = None
    try:
        from talkfold.backbones.registry import (
            AVAILABLE_BACKBONES,
            canonical_backbone_name,
            resolve_backbone_paths,
        )

        req_canon = canonical_backbone_name(backbone_name)
        resolved = resolve_backbone_paths(
            backbone_name,
            checkpoint=checkpoint,
            cache_dir=cache_dir,
        )
        env_ckpt = resolved.get("checkpoint") or env_ckpt
        env_cache = resolved.get("cache_dir") or env_cache
        env_esmc = resolved.get("esmc_checkpoint")
    except ValueError:
        AVAILABLE_BACKBONES = ()

    if req_canon == "boltz2" and env_ckpt is None and env_cache is not None:
        env_ckpt = Path(str(env_cache).strip()).expanduser() / "boltz2_conf.ckpt"

    if backbone_runner is not None:
        r_name = getattr(backbone_runner, "name", None)
        if req_canon is not None and r_name in AVAILABLE_BACKBONES and r_name != req_canon:
            raise ValueError(
                f"Injected backbone_runner {r_name!r} conflicts with requested backbone {backbone_name!r}"
            )
        r_ckpt = getattr(backbone_runner, "checkpoint", None)
        r_esmc = getattr(backbone_runner, "esmc_checkpoint", None)
        r_cache = getattr(backbone_runner, "cache_dir", None)
        if (req_canon == "boltz2" or r_name == "boltz2") and r_ckpt is None and r_cache is not None:
            r_ckpt = Path(str(r_cache).strip()).expanduser() / "boltz2_conf.ckpt"
        for label, req_val, run_val in (
            ("checkpoint", env_ckpt, r_ckpt),
            ("esmc_checkpoint", env_esmc, r_esmc),
            ("cache_dir", env_cache, r_cache),
        ):
            req_p = _canonical_compare_path(req_val)
            run_p = _canonical_compare_path(run_val)
            if req_p is not None and run_p is not None and req_p != run_p:
                raise ValueError(
                    f"Injected backbone_runner {label} {run_val!r} conflicts with resolved {label} {req_val!r}"
                )
        eff_ckpt = r_ckpt if r_ckpt is not None else env_ckpt
        eff_esmc = r_esmc if r_esmc is not None else env_esmc
        eff_cache = r_cache if r_cache is not None else env_cache
    else:
        eff_ckpt = env_ckpt
        eff_esmc = env_esmc
        eff_cache = env_cache

    parts: list[tuple[str, str]] = []
    for tag, raw in (("ckpt", eff_ckpt), ("esmc", eff_esmc), ("cache", eff_cache)):
        fp = _fingerprint_single_path(raw)
        if fp is not None:
            parts.append((tag, fp))
    if not parts:
        return f"default:{backbone_name}"
    if len(parts) == 1 and parts[0][0] == "ckpt":
        return parts[0][1]
    return "|".join(f"{tag}={fp}" for tag, fp in parts)


def _load_validated_steered_outputs(
    steer_dir: Path,
    num_samples: int,
) -> tuple[list[str], list[float], bool, dict[str, Any]]:
    """Validate and load steered ``sample_0..N-1.cif`` paths and matched confidence scores."""
    n_req = int(num_samples)
    expected_idxs = list(range(n_req))
    expected_cifs = [steer_dir / f"sample_{i}.cif" for i in expected_idxs]
    missing_cifs = [str(p) for p in expected_cifs if not p.is_file() or p.is_symlink()]
    if missing_cifs:
        raise ValueError(f"missing sample CIF(s): {missing_cifs}")

    steer_conf_file = steer_dir / "confidence.json"
    if not steer_conf_file.is_file() or steer_conf_file.is_symlink():
        raise ValueError(f"missing confidence.json at {steer_conf_file}")
    conf = _read_json(steer_conf_file)
    if conf is None:
        raise ValueError(f"unreadable confidence.json at {steer_conf_file}")

    score_map: dict[int, float] = {}
    for item in conf.get("samples", []):
        if not isinstance(item, dict) or "sample_idx" not in item or "ranking_score" not in item:
            raise ValueError("confidence.json entry missing sample_idx/ranking_score")
        s_i = int(item["sample_idx"])
        sc = float(item["ranking_score"])
        if not np.isfinite(sc) or s_i in score_map:
            raise ValueError(f"invalid/duplicate ranking_score for sample_idx={s_i}")
        score_map[s_i] = sc
    if sorted(score_map.keys()) != expected_idxs:
        raise ValueError(
            f"confidence.json sample indices {sorted(score_map.keys())} != {expected_idxs}"
        )
    return (
        [str(p) for p in expected_cifs],
        [score_map[i] for i in expected_idxs],
        bool(conf.get("is_noop", False)),
        dict(conf.get("tto_metrics") or {}),
    )


def _baseline_file_sha256s(cache_dir: Path) -> dict[str, str | None]:
    return {
        name: _sha256_file(cache_dir / name)
        for name in ("b0_sample_0.cif", "x0_extra.npz", "di0_lite.npz", "token_map.json", "meta.json")
    }


def _parse_stages(stage: str | RunStage) -> tuple[bool, bool, bool, bool]:
    val = stage.value if isinstance(stage, RunStage) else str(stage).strip().lower()
    if val == "all":
        return True, True, True, True
    if val == "cache":
        return True, False, False, False
    if val == "agent":
        return False, True, False, False
    if val == "steer":
        return False, False, True, False
    if val == "evaluate":
        return False, False, False, True
    raise ValueError(f"Unknown stage {stage!r}; expected one of {STAGE_CHOICES}")


def _load_baseline_cache(cache_dir: Path) -> BaselineCache:
    """Load an existing baseline cache strictly restricted to sanitizer allowlists."""
    cif_path = cache_dir / "b0_sample_0.cif"
    x0_path = cache_dir / "x0_extra.npz"
    di0_path = cache_dir / "di0_lite.npz"
    tm_path = cache_dir / "token_map.json"
    meta_path = cache_dir / "meta.json"
    for p in (cif_path, x0_path, di0_path, tm_path, meta_path):
        if not p.is_file():
            raise FileNotFoundError(f"Missing baseline cache artifact: {p}")

    with np.load(x0_path) as z_x:
        x0_arrays = {k: np.asarray(z_x[k]) for k in X0_ALLOWLIST}
        asym_id = (
            np.asarray(z_x["chain_ids"], dtype=np.int32)
            if "chain_ids" in z_x.files
            else None
        )
    with np.load(di0_path) as z_d:
        di0_arrays = {k: np.asarray(z_d[k]) for k in DI0_ALLOWLIST}

    tm_raw = json.loads(tm_path.read_text(encoding="utf-8"))
    token_map = [TokenInfo(**row) for row in tm_raw]
    if asym_id is None:
        asym_id = np.asarray([int(t.asym_id) for t in token_map], dtype=np.int32)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    from talkfold.backbones.base import BaselineCache

    return BaselineCache(
        cif_path=cif_path,
        x0_arrays=x0_arrays,
        di0_arrays=di0_arrays,
        token_map=token_map,
        asym_id=asym_id,
        ranking_score=float(meta.get("ranking_score", 0.0)),
    )


def _evaluate_single_case(
    *,
    target_rec: dict[str, Any],
    gt_assets_dir: Path,
    cif_paths: Sequence[Path],
    ranking_scores: Sequence[float],
    baseline_cif: Path | None,
    seed_idx: int,
) -> dict[str, Any]:
    from talkfold.evaluation.geometry import (
        extract_backbone_residues,
        load_atom_array,
        score_samples_confornet,
    )

    tgt_rel = target_rec.get("gt_target_relpath")
    alt_rel = target_rec.get("gt_alt_relpath")
    if not tgt_rel or not alt_rel:
        raise ValueError("eval_target_rec must contain gt_target_relpath and gt_alt_relpath")
    tgt_cif = Path(gt_assets_dir) / tgt_rel
    alt_cif = Path(gt_assets_dir) / alt_rel
    ref_tgt_seq, ref_tgt_bb = extract_backbone_residues(load_atom_array(tgt_cif))
    ref_alt_seq, ref_alt_bb = extract_backbone_residues(load_atom_array(alt_cif))

    base_seq, base_bb = (None, None)
    if baseline_cif is not None and Path(baseline_cif).is_file():
        base_seq, base_bb = extract_backbone_residues(load_atom_array(Path(baseline_cif)))

    samples_meta = [
        {
            "seed_idx": int(seed_idx),
            "sample_idx": int(s_i),
            "cif_path": str(cp),
            "ranking_score": float(sc),
        }
        for s_i, (cp, sc) in enumerate(zip(cif_paths, ranking_scores))
    ]
    _, agg = score_samples_confornet(
        samples_meta,
        ref_tgt_seq,
        ref_tgt_bb,
        ref_alt_seq,
        ref_alt_bb,
        target_rec,
        base_seq=base_seq,
        base_bb=base_bb,
    )
    return agg


_PREFLIGHT_CACHE: dict[tuple[str, str, str], dict[str, Any]] = {}
_PREFLIGHT_LOCK = threading.Lock()


def _call_run_agent_loop(
    ws_dir: Path,
    ws_meta: dict[str, Any],
    backend: Any,
    py_exe: Path,
    steering_cfg: SteeringConfig,
    reference_note: str | None,
    trace_path: Path,
) -> dict[str, Any]:
    from talkfold.agent.runner import run_agent_loop
    from talkfold.isolation import run_preflight

    repo_root = Path(__file__).resolve().parents[2]
    pf_key = (os.path.abspath(str(py_exe)), str(Path(py_exe).resolve()), str(repo_root))
    with _PREFLIGHT_LOCK:
        pf = _PREFLIGHT_CACHE.get(pf_key)
        if pf is None:
            pf = run_preflight(py_exe=py_exe, repo_root=repo_root)
            if not pf.get("passed"):
                raise RuntimeError(f"bwrap isolation preflight failed: {pf}")
            _PREFLIGHT_CACHE[pf_key] = dict(pf)
        pf = dict(pf)

    res = dict(
        run_agent_loop(
            ws_dir,
            ws_meta,
            backend,
            py_exe=py_exe,
            max_turns=int(steering_cfg.max_agent_turns),
            py_timeout_s=float(steering_cfg.python_timeout_s),
            step_timeout_s=int(steering_cfg.agent_timeout_s),
            trace_path=trace_path,
            reference_note=reference_note,
        )
    )
    res["preflight"] = pf
    return res


def _call_write_audit_json(
    audit_path: Path,
    *,
    target_id: str,
    backbone: str,
    backend_name: str,
    model: str,
    effort: str,
    baseline_digest: str,
    agent_digest: str,
    steer_digest: str,
    edit_json_sha256: str | None,
    status: str,
    ws_meta: dict[str, Any] | None,
    agent_result: dict[str, Any] | None,
    se3_randomize: bool = True,
    error: str = "",
) -> Path:
    from talkfold.agent.audit import write_audit_json

    ar = dict(agent_result or {})
    rec: dict[str, Any] = {
        "key": (ws_meta or {}).get("case_id", target_id),
        "case_id": (ws_meta or {}).get("case_id", ""),
        "target_id": target_id,
        "sanitizer_version": (ws_meta or {}).get("sanitizer_version", SANITIZER_VERSION),
        "ok": status == "VALID" and bool(ar.get("ok", True)),
        "status": status,
        "is_noop": bool(ar.get("is_noop", False)),
        "zero_tool_verified": bool(ar.get("zero_tool_verified", status == "VALID")),
        "repl_turns": int(ar.get("repl_turns", ar.get("turns", 0))),
        "usage_total": dict(ar.get("usage_total") or {}),
        "verify_report": dict(ar.get("verify_report") or {"status": status}),
        "trace_path": ar.get("trace_path"),
    }
    extra_fields: dict[str, Any] = {
        "target_id": target_id,
        "case_id": (ws_meta or {}).get("case_id", ""),
        "backbone": backbone,
        "backend": backend_name,
        "model": model,
        "effort": effort,
        "baseline_digest": baseline_digest,
        "agent_digest": agent_digest,
        "steer_digest": steer_digest,
        "edit_json_sha256": edit_json_sha256,
        "is_noop": bool(ar.get("is_noop", False)),
        "prompt_warnings": list((ws_meta or {}).get("prompt_warnings") or []),
        "error": error,
    }
    if status != "VALID":
        extra_fields["status"] = "FAILED"
    return write_audit_json(
        audit_path.parent,
        records=[rec] if agent_result is not None else [],
        case_map=[{"key": rec["key"], "target_id": target_id}],
        preflight=ar.get("preflight"),
        se3_randomize=se3_randomize,
        sanitizer_version=(ws_meta or {}).get("sanitizer_version", SANITIZER_VERSION),
        cache_digest=agent_digest,
        extra=extra_fields,
    )


def _safe_rmtree(path: Path) -> None:
    if path.is_symlink():
        raise RuntimeError(f"Refusing to remove symlinked workspace path: {path}")
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)


def _tto_cfg_dict(cfg: SteeringConfig) -> dict[str, Any]:
    return {
        "rank": int(cfg.rank),
        "lr": float(cfg.lr),
        "steps": int(cfg.steps),
        "exists_mode": str(cfg.exists_mode),
        "exists_beta": float(cfg.exists_beta),
        "keep_weight": float(cfg.keep_weight),
        "zreg_weight": float(cfg.zreg_weight),
        "final_recycle_only": bool(cfg.final_recycle_only),
        "grad_clip_norm": float(cfg.grad_clip_norm),
        "eta_min_ratio": float(cfg.eta_min_ratio),
    }


def _call_dump_baseline(
    runner: BackboneRunner,
    target_spec: TargetSpec,
    base_cache_dir: Path,
    *,
    seed: int,
    num_sampling_steps: int,
    num_recycles: int | None,
    num_samples: int,
) -> BaselineCache:
    """Invoke ``runner.dump_baseline`` passing ``num_samples`` when supported."""
    import inspect

    sig = inspect.signature(runner.dump_baseline)
    kwargs: dict[str, Any] = {
        "seed": seed,
        "num_sampling_steps": num_sampling_steps,
        "num_recycles": num_recycles,
    }
    if "num_samples" in sig.parameters:
        kwargs["num_samples"] = num_samples
    return runner.dump_baseline(target_spec, base_cache_dir, **kwargs)


def run_case(
    *,
    target_spec: TargetSpec,
    out_dir: Path,
    backbone_name: str,
    backend_name: str,
    model: str | None = None,
    effort: str = "medium",
    steering_cfg: SteeringConfig | None = None,
    seed_idx: int = 0,
    stage: str | RunStage = RunStage.ALL,
    overwrite: bool = False,
    checkpoint: str | Path | None = None,
    cache_dir: str | Path | None = None,
    device: str | None = None,
    backbone_runner: BackboneRunner | None = None,
    backend: Any | None = None,
    py_exe: Path | None = None,
    reference_note: str | None = None,
    eval_target_rec: dict[str, Any] | None = None,
    gt_assets_dir: Path | None = None,
    forbidden_tokens: Sequence[str] = (),
    num_recycles: int | None = None,
    api_provider: str | None = None,
    verbose: bool = False,
) -> CaseResult:
    """Run one target/seed through ``cache -> agent -> steer -> evaluate`` under an exclusive lock."""
    out_path = Path(out_dir)
    if out_path.is_symlink():
        raise ValueError(f"Output directory must not be a symlink: {out_path}")
    with _case_lock(out_path):
        return _run_case_locked(
            target_spec=target_spec,
            out_path=out_path,
            backbone_name=backbone_name,
            backend_name=backend_name,
            model=model,
            effort=effort,
            steering_cfg=steering_cfg,
            seed_idx=seed_idx,
            stage=stage,
            overwrite=overwrite,
            checkpoint=checkpoint,
            cache_dir=cache_dir,
            device=device,
            backbone_runner=backbone_runner,
            backend=backend,
            py_exe=py_exe,
            reference_note=reference_note,
            eval_target_rec=eval_target_rec,
            gt_assets_dir=gt_assets_dir,
            forbidden_tokens=forbidden_tokens,
            num_recycles=num_recycles,
            api_provider=api_provider,
            verbose=verbose,
        )


def _run_case_locked(
    *,
    target_spec: TargetSpec,
    out_path: Path,
    backbone_name: str,
    backend_name: str,
    model: str | None,
    effort: str,
    steering_cfg: SteeringConfig | None,
    seed_idx: int,
    stage: str | RunStage,
    overwrite: bool,
    checkpoint: str | Path | None,
    cache_dir: str | Path | None,
    device: str | None,
    backbone_runner: BackboneRunner | None,
    backend: Any | None,
    py_exe: Path | None,
    reference_note: str | None,
    eval_target_rec: dict[str, Any] | None,
    gt_assets_dir: Path | None,
    forbidden_tokens: Sequence[str],
    num_recycles: int | None,
    api_provider: str | None,
    verbose: bool = False,
) -> CaseResult:
    t0 = time.time()
    cfg = steering_cfg or SteeringConfig()
    cfg.validate()
    do_cache, do_agent, do_steer, do_eval = _parse_stages(stage)

    def _log(msg: str) -> None:
        if verbose:
            print(msg, flush=True)

    def _edit_summary(path: Path) -> str:
        doc = _read_json(path) or {}
        clauses = doc.get("clauses") or []
        free = doc.get("free_residues") or []
        if not clauses:
            return "NO-OP"
        return f"{len(clauses)} clauses, {len(free)} free residues"

    base_cache_dir = out_path / "cache"
    steer_dir = out_path / "steer"
    audit_path = out_path / "audit.json"
    result_path = out_path / "result.json"
    eval_path = out_path / "eval_metrics.json"
    edit_out_path = out_path / "edit.json"
    dec_out_path = out_path / "decision_summary.json"
    trace_path = out_path.absolute() / "trace.jsonl"

    seed = int(cfg.base_seed + seed_idx * cfg.seed_stride)
    eff_model = str(model or getattr(backend, "model", "") or "")
    eff_ref_note = reference_note
    if eff_ref_note is None:
        raw_note = target_spec.metadata.get("reference_note")
        eff_ref_note = str(raw_note) if raw_note else None
    eff_se3_seed = None if not cfg.se3_randomize else int(cfg.se3_seed + seed_idx)
    if num_recycles is not None:
        eff_rec = int(num_recycles)
    elif cfg.num_recycles is not None:
        eff_rec = int(cfg.num_recycles)
    elif backbone_runner is not None:
        eff_rec = int(backbone_runner.default_num_recycles(target_spec))
    else:
        eff_rec = 0 if target_spec.is_single_protein else 19
    ckpt_fp = ""
    tpl_hash = prompt_template_sha256()
    b_digest = ""
    a_digest = ""
    s_digest = ""
    py_path = Path(py_exe) if py_exe is not None else Path(sys.executable)

    runner: BackboneRunner | None = backbone_runner
    active_backend: Any | None = backend
    baseline_cache: BaselineCache | None = None
    ws_meta: dict[str, Any] | None = None
    edit_json_path: Path | None = None
    edit_json_sha: str | None = None
    decision_summary_path: Path | None = None
    is_noop = False
    steered_cifs: list[str] = []
    ranking_scores: list[float] = []
    tto_metrics: dict[str, Any] = {}
    eval_metrics: dict[str, Any] = {}
    warnings: list[str] = []

    def _get_runner() -> BackboneRunner:
        nonlocal runner
        if runner is None:
            from talkfold.backbones.registry import load_backbone

            runner = load_backbone(
                backbone_name,
                checkpoint=checkpoint,
                cache_dir=cache_dir,
                device=device,
            )
        return runner

    def _get_backend() -> Any:
        nonlocal active_backend, eff_model
        if active_backend is None:
            from talkfold.backends import make_backend

            b_kwargs: dict[str, Any] = {"effort": effort}
            if model:
                b_kwargs["model"] = model
            if api_provider:
                b_kwargs["api_provider"] = api_provider
            active_backend = make_backend(backend_name, **b_kwargs)
        if not eff_model:
            eff_model = str(getattr(active_backend, "model", "") or "")
        return active_backend

    def _compute_a_digest(b_hashes: dict[str, str | None]) -> str:
        return compute_agent_digest(
            baseline_digest=b_digest,
            baseline_file_sha256s=b_hashes,
            prompt_template_hash=tpl_hash,
            instruction=target_spec.instruction,
            reference_note=eff_ref_note,
            reference_cifs=target_spec.reference_cifs,
            backend=backend_name,
            api_provider=str(api_provider or ""),
            model=eff_model,
            effort=effort,
            max_agent_turns=int(cfg.max_agent_turns),
            se3_randomize=cfg.se3_randomize,
            se3_seed=eff_se3_seed,
        )

    def _fail(msg: str, agent_res: dict[str, Any] | None = None, *, preserve_valid_audit: bool = False) -> CaseResult:
        _log(f"[FAILED] {msg}")
        existing_audit = _read_json(audit_path) if preserve_valid_audit else None
        if not (preserve_valid_audit and existing_audit is not None and existing_audit.get("status") == "VALID"):
            _call_write_audit_json(
                audit_path,
                target_id=target_spec.target_id,
                backbone=backbone_name,
                backend_name=backend_name,
                model=eff_model,
                effort=effort,
                baseline_digest=b_digest,
                agent_digest=a_digest,
                steer_digest=s_digest,
                edit_json_sha256=edit_json_sha,
                status="FAILED",
                ws_meta=ws_meta,
                agent_result=agent_res,
                se3_randomize=cfg.se3_randomize,
                error=msg,
            )
        res = CaseResult(
            target_id=target_spec.target_id,
            backbone=backbone_name,
            backend=backend_name,
            model=eff_model,
            cache_digest=s_digest or a_digest or b_digest,
            out_dir=str(out_path),
            status="FAILED",
            seed_idx=seed_idx,
            is_noop=False,
            audit_json_path=str(audit_path),
            baseline_cif_path=str(baseline_cache.cif_path) if baseline_cache is not None else None,
            warnings=warnings,
            error=msg,
            elapsed_s=round(time.time() - t0, 3),
        )
        _atomic_write_json(result_path, res.to_dict())
        return res

    try:
        ckpt_fp = _checkpoint_fingerprint(
            backbone_name, checkpoint, cache_dir, backbone_runner=backbone_runner
        )
    except ValueError as exc:
        return _fail(f"checkpoint configuration conflict: {exc}", preserve_valid_audit=not do_agent)
    b_digest = compute_baseline_digest(
        target_spec,
        seed=seed,
        backbone=backbone_name,
        checkpoint_fingerprint=ckpt_fp,
        num_recycles=eff_rec,
        num_samples=int(cfg.num_samples),
        num_sampling_steps=int(cfg.num_sampling_steps),
    )

    # Stage 1: Baseline cache
    if do_cache:
        cache_digest_file = base_cache_dir / "digest.json"
        cached_meta = _read_json(cache_digest_file)
        if (
            not overwrite
            and cached_meta is not None
            and cached_meta.get("baseline_digest") == b_digest
            and (base_cache_dir / "b0_sample_0.cif").is_file()
            and (base_cache_dir / "meta.json").is_file()
        ):
            baseline_cache = _load_baseline_cache(base_cache_dir)
            _log(
                f"[1/3] Baseline ({backbone_name}): cached "
                f"({len(baseline_cache.token_map)} tokens, top score {baseline_cache.ranking_score:.3f})"
            )
        else:
            try:
                t_stage = time.time()
                _log(f"[1/3] Baseline ({backbone_name}): running...")
                _unlink_if_present(cache_digest_file)
                r = _get_runner()
                run_rec = eff_rec if eff_rec is not None else r.default_num_recycles(target_spec)
                baseline_cache = _call_dump_baseline(
                    r,
                    target_spec,
                    base_cache_dir,
                    seed=seed,
                    num_sampling_steps=int(cfg.num_sampling_steps),
                    num_recycles=run_rec,
                    num_samples=int(cfg.num_samples),
                )
                _atomic_write_json(
                    cache_digest_file,
                    {
                        "baseline_digest": b_digest,
                        "checkpoint_fingerprint": ckpt_fp,
                        "seed": seed,
                        "num_samples": int(cfg.num_samples),
                        "num_recycles": run_rec,
                    },
                )
                _log(
                    f"[1/3] Baseline ({backbone_name}): done in {time.time() - t_stage:.1f}s "
                    f"({len(baseline_cache.token_map)} tokens, top score {baseline_cache.ranking_score:.3f})"
                )
            except Exception as exc:
                return _fail(f"cache stage failed: {exc}")
    elif do_agent or do_steer or do_eval:
        cache_digest_file = base_cache_dir / "digest.json"
        meta_file = base_cache_dir / "meta.json"
        if not cache_digest_file.is_file() or not meta_file.is_file():
            return _fail(
                f"baseline cache missing required digest.json/meta.json under {base_cache_dir}",
                preserve_valid_audit=not do_agent,
            )
        cached_meta = _read_json(cache_digest_file)
        if cached_meta is None:
            return _fail(
                f"baseline cache digest.json unreadable under {base_cache_dir}",
                preserve_valid_audit=not do_agent,
            )
        # Cross-machine HPC staging: adopt recorded GPU checkpoint_fingerprint ONLY on
        # CPU-only agent/evaluate stages (never on steer, which must match resolved GPU weights).
        if (
            not do_steer
            and checkpoint is None
            and cache_dir is None
            and cached_meta.get("checkpoint_fingerprint")
        ):
            ckpt_fp = str(cached_meta["checkpoint_fingerprint"])
            b_digest = compute_baseline_digest(
                target_spec,
                seed=seed,
                backbone=backbone_name,
                checkpoint_fingerprint=ckpt_fp,
                num_recycles=eff_rec,
                num_samples=int(cfg.num_samples),
                num_sampling_steps=int(cfg.num_sampling_steps),
            )
        if cached_meta.get("baseline_digest") != b_digest:
            return _fail(
                "baseline cache digest mismatch; re-run cache stage or pass --overwrite",
                preserve_valid_audit=not do_agent,
            )
        baseline_cache = _load_baseline_cache(base_cache_dir)

    b_file_hashes = _baseline_file_sha256s(base_cache_dir) if baseline_cache is not None else {}
    a_digest = _compute_a_digest(b_file_hashes)

    # Stage 2: Ephemeral sanitized workspace + isolated LLM agent
    if do_agent:
        if baseline_cache is None:
            return _fail("agent stage requires a baseline cache (run cache stage first).")
        prev_audit = _read_json(audit_path)
        can_reuse_agent = False
        if (
            not overwrite
            and prev_audit is not None
            and prev_audit.get("status") == "VALID"
            and prev_audit.get("baseline_digest") == b_digest
            and prev_audit.get("agent_digest") == a_digest
            and edit_out_path.is_file()
            and not edit_out_path.is_symlink()
        ):
            actual_sha = _sha256_file(edit_out_path)
            recorded_sha = prev_audit.get("edit_json_sha256") or (
                (prev_audit.get("provenance_sha256") or {}).get("edit.json")
            )
            if actual_sha and actual_sha == recorded_sha:
                try:
                    from talkfold.agent.verifier import verify_edit_json

                    check_ws = Path(tempfile.mkdtemp(prefix="tf_vchk_"))
                    try:
                        shutil.copy2(edit_out_path, check_ws / "edit.json")
                        shutil.copy2(base_cache_dir / "di0_lite.npz", check_ws / "di0.npz")
                        v_status, _, _ = verify_edit_json(
                            check_ws,
                            baseline_cache.asym_id,
                            np.asarray([t.is_protein for t in baseline_cache.token_map], dtype=bool),
                        )
                        can_reuse_agent = v_status == "VALID"
                        if can_reuse_agent:
                            edit_json_sha = actual_sha
                    finally:
                        _safe_rmtree(check_ws)
                except Exception:
                    can_reuse_agent = False

        if can_reuse_agent:
            edit_json_path = edit_out_path
            decision_summary_path = dec_out_path if dec_out_path.is_file() else None
            from talkfold.steering.losses import is_noop_edit_file

            is_noop = bool(is_noop_edit_file(edit_json_path))
            agent_label = f"{backend_name}/{eff_model}" if eff_model else backend_name
            _log(f"[2/3] Agent ({agent_label}): cached ({_edit_summary(edit_json_path)})")
        else:
            t_stage = time.time()
            # Remove prior exported edit/decision artifacts so failures can never reuse stale files.
            try:
                _unlink_if_present(edit_out_path)
                _unlink_if_present(dec_out_path)
            except Exception as exc:
                return _fail(f"failed to invalidate stale agent outputs: {exc}")

            tmp_ws = Path(tempfile.mkdtemp(prefix="tf_ws_"))
            try:
                try:
                    ws_meta = prepare_sanitized_workspace(
                        tmp_ws,
                        target_spec=target_spec,
                        instruction=target_spec.instruction,
                        baseline_cif=baseline_cache.cif_path,
                        x0_arrays=baseline_cache.x0_arrays,
                        di0_arrays=baseline_cache.di0_arrays,
                        token_map=baseline_cache.token_map,
                        reference_cifs=target_spec.reference_cifs,
                        se3_randomize=cfg.se3_randomize,
                        se3_seed=eff_se3_seed,
                        forbidden_tokens=forbidden_tokens,
                    )
                    warnings.extend(ws_meta.get("prompt_warnings") or [])
                except Exception as exc:
                    return _fail(f"workspace sanitization failed: {exc}")

                try:
                    bk = _get_backend()
                    agent_label = f"{backend_name}/{eff_model}" if eff_model else backend_name
                    _log(f"[2/3] Agent ({agent_label}): running...")
                    a_digest = _compute_a_digest(b_file_hashes)
                    agent_res = _call_run_agent_loop(
                        ws_dir=tmp_ws,
                        ws_meta=ws_meta,
                        backend=bk,
                        py_exe=py_path,
                        steering_cfg=cfg,
                        reference_note=eff_ref_note,
                        trace_path=trace_path,
                    )
                except Exception as exc:
                    return _fail(f"agent stage raised exception: {exc}")

                agent_status = str(agent_res.get("status", "FAILED")).upper()
                if agent_status != "VALID":
                    err_msg = str(agent_res.get("error") or f"agent returned status={agent_status}")
                    return _fail(f"agent failed: {err_msg}", agent_res=agent_res)

                # Descriptor-safe read from ephemeral workspace (never follow symlinks/FIFOs/hardlinks).
                try:
                    edit_bytes = read_regular_file_nofollow(tmp_ws, "edit.json")
                except Exception as exc:
                    return _fail(f"failed to safely read edit.json: {exc}", agent_res=agent_res)

                # Re-verify schema in a clean host temp directory before exporting to out_path.
                from talkfold.agent.verifier import verify_edit_json

                v_ws = Path(tempfile.mkdtemp(prefix="tf_vexp_"))
                try:
                    (v_ws / "edit.json").write_bytes(edit_bytes)
                    shutil.copy2(base_cache_dir / "di0_lite.npz", v_ws / "di0.npz")
                    v_status, v_rep, v_clean = verify_edit_json(
                        v_ws,
                        baseline_cache.asym_id,
                        np.asarray([t.is_protein for t in baseline_cache.token_map], dtype=bool),
                    )
                finally:
                    _safe_rmtree(v_ws)

                if v_status != "VALID" or v_clean is None:
                    return _fail(f"exported edit.json failed schema verification: {v_rep}", agent_res=agent_res)

                clean_bytes = (json.dumps(v_clean, indent=2) + "\n").encode("utf-8")
                _atomic_write_bytes(edit_out_path, clean_bytes)
                edit_json_path = edit_out_path
                edit_json_sha = _sha256_bytes(clean_bytes)

                if (tmp_ws / "decision_summary.json").exists() or (tmp_ws / "decision_summary.json").is_symlink():
                    try:
                        dec_bytes = read_regular_file_nofollow(tmp_ws, "decision_summary.json")
                        json.loads(dec_bytes.decode("utf-8"))
                        _atomic_write_bytes(dec_out_path, dec_bytes)
                        decision_summary_path = dec_out_path
                    except Exception as exc:
                        warnings.append(f"Skipped invalid decision_summary.json: {exc}")

                from talkfold.steering.losses import is_noop_edit_file

                is_noop = bool(is_noop_edit_file(edit_json_path))
                _call_write_audit_json(
                    audit_path,
                    target_id=target_spec.target_id,
                    backbone=backbone_name,
                    backend_name=backend_name,
                    model=eff_model,
                    effort=effort,
                    baseline_digest=b_digest,
                    agent_digest=a_digest,
                    steer_digest="",
                    edit_json_sha256=edit_json_sha,
                    status="VALID",
                    ws_meta=ws_meta,
                    agent_result=agent_res,
                    se3_randomize=cfg.se3_randomize,
                )
                audit_doc = _read_json(audit_path) or {}
                if audit_doc.get("status") != "VALID":
                    err_detail = str(audit_doc.get("audit_error") or f"leak_arm_count={audit_doc.get('leak_arm_count', 0)}")
                    try:
                        _unlink_if_present(edit_out_path)
                        _unlink_if_present(dec_out_path)
                    except Exception as ul_exc:
                        err_detail = f"{err_detail}; cleanup failed: {ul_exc}"
                    edit_json_path = None
                    edit_json_sha = None
                    decision_summary_path = None
                    res = CaseResult(
                        target_id=target_spec.target_id,
                        backbone=backbone_name,
                        backend=backend_name,
                        model=eff_model,
                        cache_digest=a_digest,
                        out_dir=str(out_path),
                        status="FAILED",
                        seed_idx=seed_idx,
                        is_noop=False,
                        audit_json_path=str(audit_path),
                        baseline_cif_path=str(baseline_cache.cif_path) if baseline_cache is not None else None,
                        warnings=warnings,
                        error=f"audit failed closed: {err_detail}",
                        elapsed_s=round(time.time() - t0, 3),
                    )
                    _atomic_write_json(result_path, res.to_dict())
                    _log(f"[FAILED] audit failed closed: {err_detail}")
                    return res
                _log(
                    f"[2/3] Agent ({agent_label}): VALID in {time.time() - t_stage:.1f}s "
                    f"({_edit_summary(edit_json_path)})"
                )
            finally:
                _safe_rmtree(tmp_ws)

    elif do_steer:
        # Standalone --stage steer: strictly fail closed on missing/mismatched audit or edit.json.
        if baseline_cache is None:
            return _fail("steer stage requires baseline cache (run cache stage first).", preserve_valid_audit=True)
        prev_audit = _read_json(audit_path)
        if prev_audit is None:
            return _fail(f"steer stage requires valid audit.json at {audit_path}")
        if prev_audit.get("status") != "VALID":
            return _fail(f"refusing to steer from non-VALID audit status={prev_audit.get('status')!r}")
        if prev_audit.get("baseline_digest") != b_digest:
            return _fail("steer stage baseline_digest mismatch against audit.json", preserve_valid_audit=True)
        if prev_audit.get("agent_digest") != a_digest:
            return _fail("steer stage agent_digest mismatch against audit.json", preserve_valid_audit=True)
        if not edit_out_path.is_file() or edit_out_path.is_symlink():
            return _fail(f"steer stage missing regular edit.json at {edit_out_path}", preserve_valid_audit=True)
        actual_sha = _sha256_file(edit_out_path)
        recorded_sha = prev_audit.get("edit_json_sha256") or (
            (prev_audit.get("provenance_sha256") or {}).get("edit.json")
        )
        if not actual_sha or actual_sha != recorded_sha:
            return _fail(f"steer stage edit_json_sha256 mismatch: actual={actual_sha} recorded={recorded_sha}", preserve_valid_audit=True)

        from talkfold.agent.verifier import verify_edit_json

        v_ws = Path(tempfile.mkdtemp(prefix="tf_vsteer_"))
        try:
            shutil.copy2(edit_out_path, v_ws / "edit.json")
            shutil.copy2(base_cache_dir / "di0_lite.npz", v_ws / "di0.npz")
            v_status, v_rep, _ = verify_edit_json(
                v_ws,
                baseline_cache.asym_id,
                np.asarray([t.is_protein for t in baseline_cache.token_map], dtype=bool),
            )
        finally:
            _safe_rmtree(v_ws)
        if v_status != "VALID":
            return _fail(f"steer stage edit.json failed schema check: {v_rep}")

        edit_json_path = edit_out_path
        edit_json_sha = actual_sha
        decision_summary_path = dec_out_path if dec_out_path.is_file() else None
        from talkfold.steering.losses import is_noop_edit_file

        is_noop = bool(is_noop_edit_file(edit_json_path))

    # Stage 3: Steering TTO + 3D rollout
    if do_steer:
        if edit_json_path is None or edit_json_sha is None:
            return _fail("steer stage missing validated edit.json")
        s_digest = compute_steer_digest(
            baseline_digest=b_digest,
            agent_digest=a_digest,
            edit_json_sha256=edit_json_sha,
            num_recycles=eff_rec,
            num_samples=int(cfg.num_samples),
            num_sampling_steps=int(cfg.num_sampling_steps),
            tto_cfg=_tto_cfg_dict(cfg),
        )
        steer_digest_file = steer_dir / "digest.json"
        steer_conf_file = steer_dir / "confidence.json"
        prev_steer = _read_json(steer_digest_file)
        reused_steer = False
        if (
            not overwrite
            and prev_steer is not None
            and prev_steer.get("baseline_digest") == b_digest
            and prev_steer.get("agent_digest") == a_digest
            and prev_steer.get("steer_digest") == s_digest
        ):
            try:
                steered_cifs, ranking_scores, is_noop, tto_metrics = _load_validated_steered_outputs(
                    steer_dir, int(cfg.num_samples)
                )
                reused_steer = True
                top_sc = max(ranking_scores) if ranking_scores else 0.0
                if is_noop:
                    _log(
                        f"[3/3] Steering ({backbone_name}): cached NO-OP, baseline retained "
                        f"({len(steered_cifs)} samples)"
                    )
                else:
                    _log(
                        f"[3/3] Steering ({backbone_name}): cached "
                        f"({len(steered_cifs)} samples, top score {top_sc:.3f})"
                    )
            except ValueError:
                reused_steer = False
        if not reused_steer:
            try:
                t_stage = time.time()
                if is_noop:
                    _log(f"[3/3] Steering ({backbone_name}): NO-OP, retaining baseline...")
                else:
                    _log(
                        f"[3/3] Steering ({backbone_name}): running TTO "
                        f"({int(cfg.steps)} steps) + {int(cfg.num_samples)} samples..."
                    )
                _unlink_if_present(steer_digest_file)
                _unlink_if_present(steer_conf_file)
                if steer_dir.is_dir() and not steer_dir.is_symlink():
                    for old_cif in steer_dir.glob("sample_*.cif"):
                        _unlink_if_present(old_cif)
                r = _get_runner()
                run_rec = eff_rec if eff_rec is not None else r.default_num_recycles(target_spec)
                rollout = r.steer_and_rollout(
                    target_spec,
                    edit_json_path,
                    steer_dir,
                    steering_cfg=cfg,
                    seed=seed,
                    num_recycles=run_rec,
                    baseline_cif_path=baseline_cache.cif_path if baseline_cache is not None else None,
                    baseline_ranking_score=(
                        baseline_cache.ranking_score if baseline_cache is not None else None
                    ),
                )
                if len(rollout.cif_paths) != int(cfg.num_samples) or len(rollout.ranking_scores) != int(cfg.num_samples):
                    raise RuntimeError(
                        f"steer_and_rollout returned {len(rollout.cif_paths)} CIF(s) and "
                        f"{len(rollout.ranking_scores)} score(s); expected {int(cfg.num_samples)}"
                    )
                if not all(np.isfinite(float(x)) for x in rollout.ranking_scores):
                    raise RuntimeError("steer_and_rollout returned non-finite ranking score(s)")
                steered_cifs = [str(p) for p in rollout.cif_paths]
                ranking_scores = [float(x) for x in rollout.ranking_scores]
                is_noop = bool(rollout.is_noop)
                tto_metrics = dict(rollout.tto_metrics)
                _atomic_write_json(
                    steer_digest_file,
                    {
                        "baseline_digest": b_digest,
                        "agent_digest": a_digest,
                        "steer_digest": s_digest,
                        "edit_json_sha256": edit_json_sha,
                        "is_noop": is_noop,
                    },
                )
                top_sc = max(ranking_scores) if ranking_scores else 0.0
                if is_noop:
                    _log(
                        f"[3/3] Steering ({backbone_name}): NO-OP, baseline retained "
                        f"({len(steered_cifs)} samples, top score {top_sc:.3f})"
                    )
                else:
                    fl = tto_metrics.get("first_loss")
                    bl = tto_metrics.get("best_loss")
                    loss_note = (
                        f"loss {float(fl):.3f} -> {float(bl):.3f}, "
                        if isinstance(fl, (int, float)) and isinstance(bl, (int, float))
                        else ""
                    )
                    _log(
                        f"[3/3] Steering ({backbone_name}): done in {time.time() - t_stage:.1f}s "
                        f"({loss_note}top score {top_sc:.3f})"
                    )
            except Exception as exc:
                return _fail(f"steer stage failed: {exc}")
    elif do_eval:
        # Standalone --stage evaluate: verify full digest chain and exact 0..num_samples-1 pose/score alignment.
        prev_audit = _read_json(audit_path)
        if prev_audit is None:
            return _fail(f"evaluate stage requires valid audit.json at {audit_path}")
        if prev_audit.get("status") != "VALID":
            return _fail(f"refusing to evaluate non-VALID audit status={prev_audit.get('status')!r}")
        if prev_audit.get("baseline_digest") != b_digest:
            return _fail("evaluate stage baseline_digest mismatch against audit.json", preserve_valid_audit=True)
        if prev_audit.get("agent_digest") != a_digest:
            return _fail("evaluate stage agent_digest mismatch against audit.json", preserve_valid_audit=True)
        if not edit_out_path.is_file() or edit_out_path.is_symlink():
            return _fail(f"evaluate stage missing regular edit.json at {edit_out_path}", preserve_valid_audit=True)
        actual_sha = _sha256_file(edit_out_path)
        recorded_sha = prev_audit.get("edit_json_sha256") or (
            (prev_audit.get("provenance_sha256") or {}).get("edit.json")
        )
        if not actual_sha or actual_sha != recorded_sha:
            return _fail(
                f"evaluate stage edit_json_sha256 mismatch: actual={actual_sha} recorded={recorded_sha}",
                preserve_valid_audit=True,
            )
        edit_json_path = edit_out_path
        edit_json_sha = actual_sha
        decision_summary_path = dec_out_path if dec_out_path.is_file() else None

        s_digest = compute_steer_digest(
            baseline_digest=b_digest,
            agent_digest=a_digest,
            edit_json_sha256=edit_json_sha,
            num_recycles=eff_rec,
            num_samples=int(cfg.num_samples),
            num_sampling_steps=int(cfg.num_sampling_steps),
            tto_cfg=_tto_cfg_dict(cfg),
        )
        steer_digest_file = steer_dir / "digest.json"
        prev_steer = _read_json(steer_digest_file)
        if prev_steer is None:
            return _fail(f"evaluate stage missing steer digest.json at {steer_digest_file}", preserve_valid_audit=True)
        if (
            prev_steer.get("baseline_digest") != b_digest
            or prev_steer.get("agent_digest") != a_digest
            or prev_steer.get("steer_digest") != s_digest
        ):
            return _fail("evaluate stage steer digest mismatch against steer/digest.json", preserve_valid_audit=True)
        try:
            steered_cifs, ranking_scores, is_noop, tto_metrics = _load_validated_steered_outputs(
                steer_dir, int(cfg.num_samples)
            )
        except ValueError as exc:
            return _fail(f"evaluate stage {exc}", preserve_valid_audit=True)

    # Stage 4: Optional host-only GT evaluation (fail closed when explicitly requested).
    stage_is_eval = (stage.value if isinstance(stage, RunStage) else str(stage).strip().lower()) == "evaluate"
    if do_eval and (stage_is_eval or eval_target_rec is not None):
        if eval_target_rec is None or gt_assets_dir is None or not steered_cifs:
            return _fail(
                "evaluate stage requires eval_target_rec, gt_assets_dir, and steered sample CIFs",
                preserve_valid_audit=True,
            )
        try:
            eval_metrics = _evaluate_single_case(
                target_rec=eval_target_rec,
                gt_assets_dir=Path(gt_assets_dir),
                cif_paths=[Path(p) for p in steered_cifs],
                ranking_scores=ranking_scores,
                baseline_cif=baseline_cache.cif_path if baseline_cache is not None else None,
                seed_idx=seed_idx,
            )
            eval_metrics["per_seed_tto"] = [
                {"seed_idx": int(seed_idx), "is_noop": is_noop, **tto_metrics}
            ]
            _atomic_write_json(eval_path, eval_metrics)
        except Exception as exc:
            return _fail(f"evaluate stage failed: {exc}", preserve_valid_audit=True)

    res = CaseResult(
        target_id=target_spec.target_id,
        backbone=backbone_name,
        backend=backend_name,
        model=eff_model,
        cache_digest=s_digest or a_digest or b_digest,
        out_dir=str(out_path),
        status="OK",
        seed_idx=seed_idx,
        is_noop=is_noop,
        edit_json_path=str(edit_json_path) if edit_json_path is not None else None,
        decision_summary_path=str(decision_summary_path) if decision_summary_path is not None else None,
        audit_json_path=str(audit_path) if audit_path.is_file() else None,
        baseline_cif_path=str(baseline_cache.cif_path) if baseline_cache is not None else None,
        steered_cif_paths=steered_cifs,
        ranking_scores=ranking_scores,
        tto_metrics=tto_metrics,
        eval_metrics=eval_metrics,
        warnings=warnings,
        elapsed_s=round(time.time() - t0, 3),
    )
    _atomic_write_json(result_path, res.to_dict())
    return res


def run_batch(
    jobs: Sequence[tuple[TargetSpec, dict[str, Any] | None, Path]],
    *,
    backbone_name: str,
    backend_name: str,
    model: str | None = None,
    effort: str = "medium",
    steering_cfg: SteeringConfig | None = None,
    stage: str | RunStage = RunStage.ALL,
    overwrite: bool = False,
    workers: int = 1,
    checkpoint: str | Path | None = None,
    cache_dir: str | Path | None = None,
    device: str | None = None,
    backbone_runner: BackboneRunner | None = None,
    backend: Any | None = None,
    py_exe: Path | None = None,
    gt_assets_dir: Path | None = None,
    num_recycles: int | None = None,
    api_provider: str | None = None,
    verbose: bool = False,
) -> list[CaseResult]:
    """Run multiple ``(target_spec, eval_target_rec, target_out_dir)`` entries across ``num_seeds``."""
    cfg = steering_cfg or SteeringConfig()
    cfg.validate()
    do_cache, do_agent, do_steer, do_eval = _parse_stages(stage)

    runner = backbone_runner
    if runner is None and (do_cache or do_steer):
        from talkfold.backbones.registry import load_backbone

        runner = load_backbone(
            backbone_name,
            checkpoint=checkpoint,
            cache_dir=cache_dir,
            device=device,
        )

    active_backend = backend
    if active_backend is None and do_agent:
        from talkfold.backends import make_backend

        b_kwargs: dict[str, Any] = {"effort": effort}
        if model:
            b_kwargs["model"] = model
        if api_provider:
            b_kwargs["api_provider"] = api_provider
        active_backend = make_backend(backend_name, **b_kwargs)

    tasks: list[tuple[TargetSpec, dict[str, Any] | None, Path, int]] = []
    for spec, eval_rec, t_dir in jobs:
        for s_idx in range(int(cfg.num_seeds)):
            tasks.append((spec, eval_rec, Path(t_dir) / f"seed_{s_idx:02d}", s_idx))

    results: list[CaseResult] = []
    can_parallel = (workers > 1) and do_agent and (not do_cache) and (not do_steer)
    if can_parallel:
        with ThreadPoolExecutor(max_workers=int(workers)) as pool:
            futs = [
                pool.submit(
                    run_case,
                    target_spec=spec,
                    out_dir=s_dir,
                    backbone_name=backbone_name,
                    backend_name=backend_name,
                    model=model,
                    effort=effort,
                    steering_cfg=cfg,
                    seed_idx=s_idx,
                    stage=stage,
                    overwrite=overwrite,
                    checkpoint=checkpoint,
                    cache_dir=cache_dir,
                    device=device,
                    backbone_runner=runner,
                    backend=active_backend,
                    py_exe=py_exe,
                    eval_target_rec=eval_rec,
                    gt_assets_dir=gt_assets_dir,
                    num_recycles=num_recycles,
                    api_provider=api_provider,
                    verbose=verbose,
                )
                for spec, eval_rec, s_dir, s_idx in tasks
            ]
            for fut in as_completed(futs):
                results.append(fut.result())
        results.sort(key=lambda r: (r.target_id, r.seed_idx))
    else:
        for spec, eval_rec, s_dir, s_idx in tasks:
            results.append(
                run_case(
                    target_spec=spec,
                    out_dir=s_dir,
                    backbone_name=backbone_name,
                    backend_name=backend_name,
                    model=model,
                    effort=effort,
                    steering_cfg=cfg,
                    seed_idx=s_idx,
                    stage=stage,
                    overwrite=overwrite,
                    checkpoint=checkpoint,
                    cache_dir=cache_dir,
                    device=device,
                    backbone_runner=runner,
                    backend=active_backend,
                    py_exe=py_exe,
                    eval_target_rec=eval_rec,
                    gt_assets_dir=gt_assets_dir,
                    num_recycles=num_recycles,
                    api_provider=api_provider,
                    verbose=verbose,
                )
            )

    if do_eval and gt_assets_dir is not None:
        by_target: dict[str, tuple[Path, dict[str, Any] | None, list[CaseResult]]] = {}
        for spec, eval_rec, t_dir in jobs:
            matching = [r for r in results if r.target_id == spec.target_id and r.eval_metrics]
            by_target[spec.target_id] = (Path(t_dir), eval_rec, matching)
        for tid, (t_dir, eval_rec, rows) in by_target.items():
            if not rows:
                continue
            rows.sort(key=lambda r: r.seed_idx)
            all_samples: list[dict[str, Any]] = []
            per_seed_tto: list[dict[str, Any]] = []
            for r in rows:
                all_samples.extend(r.eval_metrics.get("samples", []))
                per_seed_tto.extend(r.eval_metrics.get("per_seed_tto", []))
            agg_doc = {
                "target_id": tid,
                "family": (eval_rec or {}).get("family", "gpcr"),
                "test_case": (eval_rec or {}).get("test_case", ""),
                "target_state": (eval_rec or {}).get("target_state", "active"),
                "rmsd_cutoff_A": float((eval_rec or {}).get("rmsd_cutoff_A", 2.0)),
                "num_seeds": int(cfg.num_seeds),
                "num_samples_per_seed": int(cfg.num_samples),
                "samples": all_samples,
                "per_seed_tto": per_seed_tto,
            }
            _atomic_write_json(t_dir / "metrics.json", agg_doc)

    return results
