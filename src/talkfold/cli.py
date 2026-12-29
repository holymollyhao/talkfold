"""TalkFold command-line interface (`predict`, `benchmark gpcr`, `sanity-check`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from talkfold.types import RunStage, SteeringConfig

STAGE_CHOICES: tuple[str, ...] = tuple(s.value for s in RunStage)


def _add_common_runtime_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--backbone",
        default="boltz2",
        choices=("mol1", "boltz2", "of3", "esmfold2", "protenix", "opendde_v2"),
        help="Frozen co-folding backbone (default: boltz2).",
    )
    parser.add_argument(
        "--backend",
        default="codex",
        choices=("codex", "agy", "claude", "api"),
        help="Isolated LLM agent backend (default: codex).",
    )
    parser.add_argument("--api-provider", default=None, help="Direct API provider when --backend api (openai|gemini|anthropic).")
    parser.add_argument("--model", default=None, help="LLM model name override.")
    parser.add_argument("--effort", default="medium", help="Reasoning effort level (default: medium).")
    parser.add_argument("--out-dir", type=Path, default=Path("runs/talkfold"), help="Output directory.")
    parser.add_argument("--stage", default="all", choices=STAGE_CHOICES, help="Pipeline stage to execute (default: all).")
    parser.add_argument("--seeds", type=int, default=1, help="Number of independent seeds (default: 1).")
    parser.add_argument("--samples", type=int, default=5, help="Diffusion samples per seed (default: 5).")
    parser.add_argument("--base-seed", type=int, default=42, help="Base RNG seed (default: 42).")
    parser.add_argument("--num-recycles", type=int, default=None, help="Override recycle count (default: backbone/task default).")
    parser.add_argument("--no-se3", action="store_true", help="Disable SE(3) coordinate randomization in sanitized workspace.")
    parser.add_argument("--overwrite", action="store_true", help="Recompute stages even if cached digest matches.")
    parser.add_argument("--checkpoint", default=None, help="Explicit backbone checkpoint path (overrides TALKFOLD_* env var).")
    parser.add_argument("--cache-dir", default=None, help="Explicit backbone cache directory (e.g., Boltz-2 cache).")
    parser.add_argument("--device", default=None, help="Torch device string (e.g., cuda:0 or cpu).")
    parser.add_argument("--py-exe", type=Path, default=None, help="Python executable for sandboxed agent REPL.")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="talkfold",
        description="TalkFold: natural-language, training-free test-time distogram steering for frozen co-folding models.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. talkfold predict
    p_pred = sub.add_parser(
        "predict",
        help="Steer a custom target (raw sequence, FASTA, YAML, or JSON) with an editable prompt.",
    )
    p_pred.add_argument("target", help="Raw amino-acid sequence, FASTA, YAML, or JSON target specification.")
    prompt_grp = p_pred.add_mutually_exclusive_group()
    prompt_grp.add_argument("--prompt", default=None, help="Inline natural-language steering instruction.")
    prompt_grp.add_argument("--prompt-file", type=Path, default=None, help="Path to a UTF-8 file containing the instruction.")
    p_pred.add_argument(
        "--reference",
        action="append",
        default=None,
        help="Optional reference pose CIF to sanitize and attach (repeatable).",
    )
    p_pred.add_argument("--target-id", default=None, help="Optional target identifier override.")
    _add_common_runtime_args(p_pred)

    # 2. talkfold benchmark gpcr
    p_bench = sub.add_parser("benchmark", help="Run or evaluate packaged TalkFold benchmarks.")
    bench_sub = p_bench.add_subparsers(dest="benchmark_name", required=True)
    p_gpcr = bench_sub.add_parser(
        "gpcr",
        help="Run or score the packaged ConforNets GPCR benchmark (0/1/3/5-shot).",
    )
    p_gpcr.add_argument("--shots", type=int, default=0, choices=(0, 1, 3, 5), help="Number of active-state GPCR exemplars (default: 0).")
    p_gpcr.add_argument(
        "--subset",
        default="repro10",
        help="Target subset: all (50 excl_centroid), repro10 (10 stratified), all_including_centroid, or comma-separated IDs/names.",
    )
    p_gpcr.add_argument("--state", default="active", choices=("active", "inactive"), help="Target state prompt (default: active).")
    gpcr_prompt_grp = p_gpcr.add_mutually_exclusive_group()
    gpcr_prompt_grp.add_argument("--prompt", default=None, help="Override canonical GPCR prompt inline.")
    gpcr_prompt_grp.add_argument("--prompt-file", type=Path, default=None, help="Override canonical GPCR prompt from file.")
    p_gpcr.add_argument("--workers", type=int, default=1, help="Parallel worker count for agent stage (default: 1).")
    p_gpcr.add_argument("--data-dir", type=Path, default=None, help="Path to packaged GPCR data directory (default: data/gpcr).")
    p_gpcr.add_argument(
        "--eval-metrics-root",
        type=Path,
        default=None,
        help="Score an existing directory containing <target_id>/metrics.json without running inference.",
    )
    p_gpcr.add_argument("--expected-samples", type=int, default=None, help="Optional strict sample-count assertion in --eval-metrics-root mode.")
    p_gpcr.add_argument("--out-json", type=Path, default=None, help="Optional path to write aggregated GPCR JSON report.")
    _add_common_runtime_args(p_gpcr)

    # 3. talkfold sanity-check
    p_san = sub.add_parser(
        "sanity-check",
        help="Verify bubblewrap namespace isolation, workspace sanitization, and optional live backend canary checks.",
    )
    p_san.add_argument(
        "--backend",
        default="codex",
        choices=("codex", "agy", "claude", "api"),
        help="Backend CLI/SDK to probe (default: codex).",
    )
    p_san.add_argument("--model", default=None, help="Model name for optional --live probe.")
    p_san.add_argument("--effort", default="medium", help="Reasoning effort for optional --live probe.")
    p_san.add_argument("--live", action="store_true", help="Run live isolated canary probes through the real backend.")
    p_san.add_argument("--out-json", type=Path, default=None, help="Optional path to save supervisor sanity-check report.")
    p_san.add_argument("--py-exe", type=Path, default=None, help="Python executable for sandbox checks.")
    return parser


def _cmd_predict(args: argparse.Namespace) -> int:
    if args.backend == "api" and not args.model:
        raise SystemExit("error: --model is required when --backend api is selected.")
    from talkfold.inputs import load_target_spec
    from talkfold.pipeline import run_batch, run_case

    spec = load_target_spec(
        args.target,
        prompt=args.prompt,
        prompt_file=args.prompt_file,
        references=args.reference,
        target_id=args.target_id,
    )
    cfg = SteeringConfig(
        num_samples=int(args.samples),
        num_seeds=int(args.seeds),
        base_seed=int(args.base_seed),
        se3_randomize=not bool(args.no_se3),
        se3_seed=int(args.base_seed),
    )
    if cfg.num_seeds == 1:
        res = run_case(
            target_spec=spec,
            out_dir=args.out_dir,
            backbone_name=args.backbone,
            backend_name=args.backend,
            model=args.model,
            effort=args.effort,
            steering_cfg=cfg,
            seed_idx=0,
            stage=args.stage,
            overwrite=bool(args.overwrite),
            checkpoint=args.checkpoint,
            cache_dir=args.cache_dir,
            device=args.device,
            py_exe=args.py_exe,
            num_recycles=args.num_recycles,
            api_provider=args.api_provider,
        )
        print(json.dumps(res.to_dict(), indent=2))
        return 0 if res.status == "OK" else 1

    from talkfold.pipeline import run_batch

    results = run_batch(
        [(spec, None, args.out_dir)],
        backbone_name=args.backbone,
        backend_name=args.backend,
        model=args.model,
        effort=args.effort,
        steering_cfg=cfg,
        stage=args.stage,
        overwrite=bool(args.overwrite),
        checkpoint=args.checkpoint,
        cache_dir=args.cache_dir,
        device=args.device,
        py_exe=args.py_exe,
        num_recycles=args.num_recycles,
        api_provider=args.api_provider,
    )
    print(json.dumps([r.to_dict() for r in results], indent=2))
    return 0 if all(r.status == "OK" for r in results) else 1


def _cmd_benchmark_gpcr(args: argparse.Namespace) -> int:
    if args.eval_metrics_root is None and args.backend == "api" and not args.model:
        raise SystemExit("error: --model is required when --backend api is selected.")
    from talkfold.inputs import (
        build_gpcr_target_spec,
        default_gpcr_data_dir,
        load_gpcr_manifest,
        resolve_gpcr_eval_record,
        select_gpcr_targets,
    )

    data_dir = args.data_dir if args.data_dir is not None else default_gpcr_data_dir()
    manifest = load_gpcr_manifest(data_dir)
    selected = select_gpcr_targets(manifest, args.subset, shots=int(args.shots))

    if args.eval_metrics_root is not None:
        from talkfold.evaluation.gpcr import evaluate_gpcr_arms, load_arm_metrics

        target_ids = [t["target_id"] for t in selected]
        arm_name = f"{args.shots}-shot"
        arm_data = load_arm_metrics(
            args.eval_metrics_root,
            target_ids,
            expected_samples=args.expected_samples,
        )
        report = evaluate_gpcr_arms(manifest, {arm_name: arm_data}, target_ids=target_ids)
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report["arms"][arm_name]["subsets"], indent=2))
        return 0

    cfg = SteeringConfig(
        num_samples=int(args.samples),
        num_seeds=int(args.seeds),
        base_seed=int(args.base_seed),
        se3_randomize=not bool(args.no_se3),
        se3_seed=int(args.base_seed),
    )
    jobs = []
    for rec in selected:
        spec, _, _ = build_gpcr_target_spec(
            manifest,
            rec,
            data_dir=data_dir,
            shots=args.shots,
            state=args.state,
            prompt_override=args.prompt,
            prompt_file=args.prompt_file,
        )
        jobs.append((spec, resolve_gpcr_eval_record(rec, state=args.state), args.out_dir / rec["target_id"]))

    from talkfold.pipeline import run_batch

    results = run_batch(
        jobs,
        backbone_name=args.backbone,
        backend_name=args.backend,
        model=args.model,
        effort=args.effort,
        steering_cfg=cfg,
        stage=args.stage,
        overwrite=bool(args.overwrite),
        workers=int(args.workers),
        checkpoint=args.checkpoint,
        cache_dir=args.cache_dir,
        device=args.device,
        py_exe=args.py_exe,
        gt_assets_dir=data_dir,
        num_recycles=args.num_recycles,
        api_provider=args.api_provider,
    )
    summary = {
        "benchmark": "confornets_gpcr_v1",
        "subset": args.subset,
        "shots": int(args.shots),
        "n_cases": len(results),
        "n_ok": sum(1 for r in results if r.status == "OK"),
        "n_failed": sum(1 for r in results if r.status == "FAILED"),
        "out_dir": str(args.out_dir),
    }
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps({"summary": summary, "cases": [r.to_dict() for r in results]}, indent=2) + "\n",
            encoding="utf-8",
        )
    print(json.dumps(summary, indent=2))
    return 0 if summary["n_failed"] == 0 else 1


def _cmd_sanity_check(args: argparse.Namespace) -> int:
    from talkfold.sanity import run_sanity_check

    report = run_sanity_check(
        backend=args.backend,
        model=args.model,
        effort=args.effort,
        live=bool(args.live),
        out_json=args.out_json,
        py_exe=args.py_exe,
    )
    print(json.dumps(report, indent=2))
    return 0 if report.get("status") == "PASS" else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "predict":
        return _cmd_predict(args)
    if args.command == "benchmark" and args.benchmark_name == "gpcr":
        return _cmd_benchmark_gpcr(args)
    if args.command == "sanity-check":
        return _cmd_sanity_check(args)
    parser.error(f"Unhandled command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
