"""Tests for GPCR data integrity, inputs, evaluation, setup_env.sh, CLI, and pipeline."""

from __future__ import annotations

import gzip
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from talkfold.cli import main as cli_main
from talkfold.evaluation.gpcr import evaluate_gpcr_arms, exact_hypergeom_success_at_k, load_arm_metrics
from talkfold.evaluation.two_axis import eval_logw_clause
from talkfold.inputs import (
    build_gpcr_target_spec,
    default_gpcr_data_dir,
    load_gpcr_manifest,
    load_target_spec,
    materialize_msa_a3m,
    parse_a3m_query_sequence,
    resolve_gpcr_eval_record,
    select_gpcr_targets,
    sha256_file,
)
from talkfold.pipeline import run_case
from talkfold.steering.bins import of3_distogram_bins
from talkfold.types import SteeringConfig, TargetSpec, TokenInfo

REPO_ROOT = Path(__file__).resolve().parents[1]

FORBIDDEN_SUBSTRINGS = (str(REPO_ROOT), "/home/", "/Users/", "/scratch/", "/mnt/")

EXEMPLAR_LEAK_TOKENS = (
    "8FEG", "7PIU", "7Y65", "6PB0", "7D77",
    "OPRK", "MC4R", "C5AR1", "CRHR1", "ADGRG3",
    "P41145", "P32245", "P21730", "P34998", "Q86Y34",
)


def _write_minimal_cif(path: Path, seq: str = "ACDEF", chain_id: str = "A") -> None:
    aa_map = {"A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE", "G": "GLY"}
    lines = [
        "data_test",
        "#",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_alt_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_asym_id",
        "_atom_site.label_entity_id",
        "_atom_site.label_seq_id",
        "_atom_site.pdbx_PDB_ins_code",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.occupancy",
        "_atom_site.B_iso_or_equiv",
        "_atom_site.auth_seq_id",
        "_atom_site.auth_comp_id",
        "_atom_site.auth_asym_id",
        "_atom_site.auth_atom_id",
        "_atom_site.pdbx_PDB_model_num",
    ]
    aid = 1
    for idx, ch in enumerate(seq, start=1):
        comp = aa_map.get(ch, "ALA")
        x0 = float(idx - 1) * 3.8
        for aname, sym, dx, dy, dz in (
            ("N", "N", -0.6, 0.0, 0.0),
            ("CA", "C", 0.0, 0.0, 0.0),
            ("C", "C", 0.6, 0.5, 0.0),
            ("O", "O", 0.6, 1.5, 0.0),
            ("CB", "C", 0.0, -1.0, 0.5),
        ):
            lines.append(
                f"ATOM {aid} {sym} {aname} . {comp} {chain_id} 1 {idx} ? "
                f"{x0 + dx:.3f} {dy:.3f} {dz:.3f} 1.00 85.00 {idx} {comp} {chain_id} {aname} 1"
            )
            aid += 1
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _make_mock_backbone(seq: str) -> Any:
    from talkfold.backbones.base import BackboneRunner, BaselineCache, RolloutOutput

    class _MockBackbone(BackboneRunner):
        name = "mock"

        def __init__(self, target_seq: str) -> None:
            self._seq = target_seq
            self._edges, self._centers = of3_distogram_bins()
            self.steer_calls = 0
            self.dump_num_samples: list[int] = []
            self.noop_seen: list[bool] = []

        @property
        def bin_edges(self) -> np.ndarray:
            return self._edges

        @property
        def bin_centers(self) -> np.ndarray:
            return self._centers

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
            self.dump_num_samples.append(int(num_samples))
            out_dir.mkdir(parents=True, exist_ok=True)
            cif_path = out_dir / "b0_sample_0.cif"
            _write_minimal_cif(cif_path, seq=self._seq, chain_id="A")
            for k in range(int(num_samples)):
                _write_minimal_cif(out_dir / f"sample_{k}.cif", seq=self._seq, chain_id="A")
            L = len(self._seq)
            ca = np.array([[i * 3.8, 0.0, 0.0] for i in range(L)], dtype=np.float32)
            cb = np.array([[i * 3.8, -1.0, 0.5] for i in range(L)], dtype=np.float32)
            x0 = {
                "coords_ca": ca,
                "coords_cb": cb,
                "plddt": np.full((L,), 85.0, dtype=np.float32),
                "valid_mask": np.ones((L,), dtype=bool),
            }
            dists = np.linalg.norm(cb[:, None, :] - cb[None, :, :], axis=-1).astype(np.float32)
            di0 = {
                "expected_dist": dists,
                "entropy_norm": np.full((L, L), 0.25, dtype=np.float32),
                "p_contact_8a": (dists < 8.0).astype(np.float32),
                "bin_edges": self._edges.astype(np.float32),
                "bin_centers": self._centers.astype(np.float32),
            }
            token_map = [
                TokenInfo(
                    global_index=i,
                    asym_id=0,
                    chain_id="A",
                    entity_type="protein",
                    seq_index=i + 1,
                    res_name="ALA",
                    atom_name="CA",
                    is_protein=True,
                    is_modified=False,
                )
                for i in range(L)
            ]
            asym_id = np.zeros((L,), dtype=np.int32)
            np.savez_compressed(
                out_dir / "x0_extra.npz",
                **x0,
                is_protein_token=np.ones((L,), dtype=bool),
                chain_ids=asym_id,
            )
            np.savez_compressed(out_dir / "di0_lite.npz", **di0)
            (out_dir / "token_map.json").write_text(
                json.dumps([t.__dict__ for t in token_map], indent=2), encoding="utf-8"
            )
            (out_dir / "meta.json").write_text(
                json.dumps({"ranking_score": 0.77, "num_samples": int(num_samples)}), encoding="utf-8"
            )
            return BaselineCache(
                cif_path=cif_path,
                x0_arrays=x0,
                di0_arrays=di0,
                token_map=token_map,
                asym_id=asym_id,
                ranking_score=0.77,
            )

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
            from talkfold.steering.losses import is_noop_edit_file

            self.steer_calls += 1
            noop = is_noop_edit_file(edit_json_path)
            self.noop_seen.append(noop)
            n_samp = int(steering_cfg.num_samples)
            out_dir.mkdir(parents=True, exist_ok=True)
            cif_paths: list[Path] = []
            scores: list[float] = []
            for s_i in range(n_samp):
                out_cif = out_dir / f"sample_{s_i}.cif"
                if noop and baseline_cif_path is not None:
                    out_cif.write_bytes(Path(baseline_cif_path).read_bytes())
                    score = float(baseline_ranking_score or 0.0)
                else:
                    _write_minimal_cif(out_cif, seq=self._seq, chain_id="A")
                    score = 0.88 - 0.01 * s_i
                cif_paths.append(out_cif)
                scores.append(score)
            (out_dir / "confidence.json").write_text(
                json.dumps(
                    {
                        "is_noop": noop,
                        "samples": [
                            {"sample_idx": s_i, "ranking_score": scores[s_i]} for s_i in range(n_samp)
                        ],
                        "tto_metrics": {"is_noop": noop, "best_loss": 0.0 if noop else 0.123},
                    }
                ),
                encoding="utf-8",
            )
            return RolloutOutput(
                cif_paths=cif_paths,
                ranking_scores=scores,
                is_noop=noop,
                tto_metrics={"is_noop": noop, "best_loss": 0.0 if noop else 0.123},
                elapsed_s=0.01,
            )

    return _MockBackbone(seq)


def test_gpcr_manifest_integrity_and_zero_leaks() -> None:
    data_dir = default_gpcr_data_dir()
    assert data_dir.is_dir(), f"Missing packaged data dir: {data_dir}"
    manifest = load_gpcr_manifest(data_dir, verify_sha256=True)

    assert manifest["centroid_target_id"] == "ax2_gpcr_044"
    excl = select_gpcr_targets(manifest, "all")
    all_inc = select_gpcr_targets(manifest, "all_including_centroid")
    repro10 = select_gpcr_targets(manifest, "repro10")
    assert len(excl) == 50
    assert len(all_inc) == 51
    assert len(repro10) == 10
    assert sum(1 for t in repro10 if not t["is_class_a"]) == 2
    assert sum(1 for t in repro10 if t["is_class_a"]) == 8
    assert all(not t["is_oprk_overlap"] for t in repro10)
    assert len(manifest["exemplars"]) == 5
    assert manifest["shot_sets"] == {
        "0": [],
        "1": ["example_01"],
        "3": ["example_01", "example_02", "example_03"],
        "5": ["example_01", "example_02", "example_03", "example_04", "example_05"],
    }

    # Nonzero-shot centroid guard: auto-excluded on all_including_centroid and rejected explicitly.
    all_shot1 = select_gpcr_targets(manifest, "all_including_centroid", shots=1)
    assert len(all_shot1) == 50
    assert all(t["target_id"] != "ax2_gpcr_044" for t in all_shot1)
    with pytest.raises(ValueError, match="ax2_gpcr_044"):
        select_gpcr_targets(manifest, "ax2_gpcr_044", shots=1)
    with pytest.raises(ValueError, match="ax2_gpcr_044"):
        select_gpcr_targets(manifest, "OPRK", shots=3)

    # Inactive state swaps GT target/alt and align/metric ranges cleanly.
    act_rec = excl[0]
    inact_rec = resolve_gpcr_eval_record(act_rec, state="inactive")
    assert inact_rec["target_state"] == "inactive"
    assert inact_rec["gt_target_relpath"] == act_rec["gt_alt_relpath"]
    assert inact_rec["gt_alt_relpath"] == act_rec["gt_target_relpath"]
    assert inact_rec["tgt_align_ranges"] == act_rec["alt_align_ranges"]
    assert inact_rec["tgt_metric_ranges"] == act_rec["alt_metric_ranges"]

    # Verify every .a3m.gz query sequence matches manifest 100%
    for t in all_inc:
        msa_p = data_dir / t["msa_relpath"]
        qseq = parse_a3m_query_sequence(msa_p)
        assert qseq == t["sequence"], f"MSA query mismatch for {t['target_id']}"

    for p in (
        data_dir / "manifest.json",
        data_dir / "exemplars" / "exemplars_manifest.json",
        data_dir / "README.md",
    ):
        txt = p.read_text(encoding="utf-8")
        hits = [s for s in FORBIDDEN_SUBSTRINGS if s in txt]
        assert not hits, f"Forbidden strings {hits} found in {p}"

    for ex in manifest["exemplars"]:
        ep = data_dir / ex["cif_relpath"]
        assert sha256_file(ep) == ex["sha256"]
        txt = ep.read_text(encoding="utf-8")
        for tok in (*FORBIDDEN_SUBSTRINGS, *EXEMPLAR_LEAK_TOKENS):
            assert tok not in txt, f"Leak token {tok!r} found in {ep.name}"

    spec, ex_paths, ref_note = build_gpcr_target_spec(manifest, excl[0], data_dir=data_dir, shots=3)
    assert len(ex_paths) == 3
    assert ref_note is not None and "{listed}" in ref_note
    assert spec.chains[0].msa_path is not None and spec.chains[0].msa_path.name.endswith(".a3m.gz")


@pytest.mark.parametrize("state", ["active", "inactive"])
def test_gpcr_state_only_prompt(state):
    manifest = load_gpcr_manifest()
    expected = f"Adopt the {state} GPCR conformation."
    assert (REPO_ROOT / manifest["prompt_files"][state]).read_text().strip() == expected
    for record in manifest["targets"]:
        assert record["prompts_by_state"][state] == expected
        spec, references, note = build_gpcr_target_spec(manifest, record, state=state)
        assert spec.instruction == expected
        assert not references and note is None


def test_inputs_parsing_and_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Long 350-residue inline sequence (must NOT trigger OSError 36 File name too long)
    long_seq = "MKTLLLTLVVVTIVCLDLGYTLKSVQEVLAAVRQRG" * 10  # 360 aa
    raw_spec = load_target_spec(long_seq, prompt="Switch state.")
    assert raw_spec.is_single_protein
    assert len(raw_spec.chains[0].sequence or "") == 360

    # 2. Inline FASTA with empty header falls back cleanly
    fa_inline = load_target_spec(">\nACDEFGHIK\n>\nLMNPQRSTV\n", prompt="Dock.")
    assert len(fa_inline.chains) == 2
    assert fa_inline.chains[0].chain_id == "A"
    assert fa_inline.chains[1].chain_id == "B"

    # 3. target_id path-traversal rejected
    with pytest.raises(ValueError, match="Invalid target_id"):
        load_target_spec("ACDEFGHIK", prompt="Test.", target_id="../escape")

    # 4. YAML with omitted chain_id auto-assigns unique chain IDs + .a3m.gz materialization
    msa_gz = tmp_path / "query.a3m.gz"
    with gzip.open(msa_gz, "wt", encoding="utf-8") as fh:
        fh.write(">101\nACDEFGHIK\n>hit1\nACDEFGHIK\n")
    yml = tmp_path / "complex.yaml"
    yml.write_text(
        "target_id: prot_lig\n"
        "prompt: Keep ligand bound.\n"
        "chains:\n"
        "  - entity_type: protein\n"
        "    sequence: ACDEFGHIK\n"
        "    msa_path: query.a3m.gz\n"
        "  - entity_type: ligand\n"
        "    smiles: CCO\n",
        encoding="utf-8",
    )
    y_spec = load_target_spec(yml)
    assert y_spec.chains[0].chain_id == "A"
    assert y_spec.chains[1].chain_id == "B"
    assert y_spec.chains[0].msa_path == msa_gz.resolve()

    # 5. TALKFOLD_GPCR_DATA_DIR override
    monkeypatch.setenv("TALKFOLD_GPCR_DATA_DIR", str(tmp_path / "custom_gpcr"))
    assert default_gpcr_data_dir() == tmp_path / "custom_gpcr"
    monkeypatch.delenv("TALKFOLD_GPCR_DATA_DIR", raising=False)

    # 6. JSON parsing & .a3m.gz materialization
    js = tmp_path / "target.json"
    js.write_text(
        json.dumps(
            {
                "target_id": "json_case",
                "prompt": "Open gate.",
                "chains": [{"chain_id": "A", "entity_type": "protein", "sequence": "ACDEFGHIK"}],
            }
        ),
        encoding="utf-8",
    )
    j_spec = load_target_spec(js)
    assert j_spec.target_id == "json_case"
    out_a3m = materialize_msa_a3m(msa_gz, tmp_path / "mat", filename="colabfold_main.a3m")
    assert out_a3m.name == "colabfold_main.a3m"
    assert parse_a3m_query_sequence(out_a3m) == "ACDEFGHIK"


def test_gpcr_evaluation_hypergeom_strict_coverage(tmp_path: Path) -> None:
    assert exact_hypergeom_success_at_k(25, 0, k=5) == 0.0
    assert exact_hypergeom_success_at_k(25, 25, k=5) == 1.0
    assert exact_hypergeom_success_at_k(25, 21, k=5) == 1.0
    expected = 1.0 - (15504 / 53130)
    assert abs(exact_hypergeom_success_at_k(25, 5, k=5) - expected) < 1e-12

    manifest = load_gpcr_manifest()
    all_50 = select_gpcr_targets(manifest, "all")
    zero_arm: dict[str, dict[str, Any]] = {}
    three_arm: dict[str, dict[str, Any]] = {}
    for idx, t in enumerate(all_50):
        tid = t["target_id"]
        zero_arm[tid] = {
            "target_id": tid,
            "test_case": t["test_case"],
            "n_samples": 25,
            "n_success": 5,
            "geom_valid_pct": 100.0,
            "top1_success": idx % 2 == 0,
            "top1_rmsd_A": 2.2,
            "best_rmsd_A": 1.4,
            "reachability": True,
            "success_at_5": exact_hypergeom_success_at_k(25, 5, 5),
        }
        three_arm[tid] = {
            "target_id": tid,
            "test_case": t["test_case"],
            "n_samples": 25,
            "n_success": 10,
            "geom_valid_pct": 100.0,
            "top1_success": idx % 2 == 0 or idx < 5,
            "top1_rmsd_A": 1.6,
            "best_rmsd_A": 1.2,
            "reachability": True,
            "success_at_5": exact_hypergeom_success_at_k(25, 10, 5),
        }
    report = evaluate_gpcr_arms(manifest, {"0-shot": zero_arm, "3-shot": three_arm})
    assert report["subset_counts"] == {
        "all_50": 50,
        "excl_oprk_overlap_45": 45,
        "class_a_45": 45,
        "non_class_a_5": 5,
    }
    assert report["arms"]["3-shot"]["paired_vs_zero"]["all_50"]["top1_rmsd_delta_mean_A"] == -0.6

    # Reject empty/partial runs
    with pytest.raises(ValueError, match="empty"):
        evaluate_gpcr_arms(manifest, {"0-shot": {}})
    with pytest.raises(ValueError, match="missing metrics"):
        evaluate_gpcr_arms(manifest, {"0-shot": {"ax2_gpcr_001": zero_arm["ax2_gpcr_001"]}})

    tdir = tmp_path / "ax2_gpcr_001"
    tdir.mkdir()
    (tdir / "metrics.json").write_text(
        json.dumps(
            {
                "num_seeds": 2,
                "samples": [
                    {"seed_idx": 0, "sample_idx": 0, "ranking_score": 0.9, "rmsd_target_A": 1.5, "geom_valid": True, "success_strict": True},
                    {"seed_idx": 0, "sample_idx": 1, "ranking_score": 0.8, "rmsd_target_A": 2.5, "geom_valid": True, "success_strict": False},
                    {"seed_idx": 1, "sample_idx": 0, "ranking_score": 0.7, "rmsd_target_A": 1.8, "geom_valid": True, "success_strict": True},
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Incomplete per-seed"):
        load_arm_metrics(tmp_path, ["ax2_gpcr_001"], expected_samples=None)


def test_two_axis_bimodal_disjoint_bin_error() -> None:
    edges, centers = of3_distogram_bins()
    # Two disjoint accepted bins around ~5 A and ~15 A, forbidden gap (penalty=50) at ~10 A.
    lw = [-50.0] * 64
    b_lo = int(np.argmin(np.abs(centers - 5.0)))
    b_hi = int(np.argmin(np.abs(centers - 15.0)))
    lw[b_lo] = 0.0
    lw[b_hi] = 0.0
    clause = {"op": "pair", "anchor": 0, "partners": [1], "log_w": lw}

    coords_gap = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]], dtype=np.float64)
    res_gap = eval_logw_clause(clause, coords_gap, edges, centers)
    assert res_gap is not None
    assert res_gap["pen"] == pytest.approx(50.0)
    assert res_gap["sat"] is False
    assert res_gap["err_A"] > 4.0

    coords_ok = np.array([[0.0, 0.0, 0.0], [float(centers[b_lo]), 0.0, 0.0]], dtype=np.float64)
    res_ok = eval_logw_clause(clause, coords_ok, edges, centers)
    assert res_ok is not None
    assert res_ok["err_A"] == pytest.approx(0.0)
    assert res_ok["sat"] is True


def test_cli_help_api_model_req_and_setup_env_dry_run() -> None:
    for argv in (
        ["--help"],
        ["predict", "--help"],
        ["benchmark", "gpcr", "--help"],
        ["sanity-check", "--help"],
    ):
        with pytest.raises(SystemExit) as exc:
            cli_main(argv)
        assert exc.value.code == 0

    with pytest.raises(SystemExit):
        cli_main(["predict", "ACDEFGHIK", "--prompt", "Open.", "--backend", "api"])

    script = REPO_ROOT / "scripts" / "setup_env.sh"
    assert script.is_file()
    for comp in ("core", "boltz2", "all"):
        proc = subprocess.run(
            ["bash", str(script), "--component", comp, "--venv", "/tmp/tf_dry_venv", "--dry-run"],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "[dry-run]" in proc.stdout


def test_pipeline_ephemeral_ws_stage_digests_and_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seq = "ACDEF"
    spec = load_target_spec(seq, prompt="Shift residues apart.", target_id="mock_case")
    cfg = SteeringConfig(num_samples=2, num_seeds=1, se3_randomize=True, se3_seed=7)

    class _DummyBackend:
        model = "dummy-model"

    seen_ws: list[Path] = []
    backbone_act = _make_mock_backbone(seq)

    def _fake_active_agent(**kwargs: Any) -> dict[str, Any]:
        ws = Path(kwargs["ws_dir"])
        seen_ws.append(ws)
        assert (ws / ".git").exists()
        assert (ws / "b0.cif").is_file()
        assert (ws / "x0.npz").is_file()
        assert (ws / "di0.npz").is_file()
        assert (ws / "task.json").is_file()
        lw = [-10.0] * 64
        lw[30] = 0.0
        (ws / "edit.json").write_text(
            json.dumps(
                {
                    "clauses": [{"op": "pair", "anchor": 0, "partners": [3], "log_w": lw}],
                    "free_residues": [0, 3],
                }
            ),
            encoding="utf-8",
        )
        (ws / "decision_summary.json").write_text(json.dumps({"decision": "EDIT"}), encoding="utf-8")
        tp = Path(kwargs["trace_path"])
        tp.write_text(json.dumps({"turn": 1, "ok": True, "verify_status": "VALID"}) + "\n", encoding="utf-8")
        return {"status": "VALID", "ok": True, "is_noop": False, "turns": 1, "trace_path": str(tp)}

    monkeypatch.setattr("talkfold.pipeline._call_run_agent_loop", _fake_active_agent)
    monkeypatch.chdir(tmp_path)
    act_out = Path("runs/active")
    res_act = run_case(
        target_spec=spec,
        out_dir=act_out,
        backbone_name="mock",
        backend_name="codex",
        steering_cfg=cfg,
        backbone_runner=backbone_act,
        backend=_DummyBackend(),
    )
    assert res_act.status == "OK", res_act.error
    assert res_act.is_noop is False
    assert backbone_act.dump_num_samples == [2]
    assert backbone_act.steer_calls == 1
    assert backbone_act.noop_seen == [False]
    # Ephemeral workspace must NOT persist inside act_out and must be cleaned up.
    assert not (act_out / "workspace").exists()
    assert not seen_ws[0].exists()
    assert (act_out / "edit.json").is_file()
    assert Path(res_act.audit_json_path or "").is_file()

    # Standalone --stage steer fails closed when audit.json is missing.
    no_audit_out = tmp_path / "no_audit"
    no_audit_out.mkdir()
    res_missing_audit = run_case(
        target_spec=spec,
        out_dir=no_audit_out,
        backbone_name="mock",
        backend_name="codex",
        steering_cfg=cfg,
        stage="steer",
        backbone_runner=_make_mock_backbone(seq),
        backend=_DummyBackend(),
    )
    assert res_missing_audit.status == "FAILED"

    # Standalone --stage steer fails closed on agent_digest mismatch (e.g. prompt changed).
    changed_spec = load_target_spec(seq, prompt="Different prompt.", target_id="mock_case")
    bb_stale = _make_mock_backbone(seq)
    res_mismatch = run_case(
        target_spec=changed_spec,
        out_dir=act_out,
        backbone_name="mock",
        backend_name="codex",
        steering_cfg=cfg,
        stage="steer",
        backbone_runner=bb_stale,
        backend=_DummyBackend(),
    )
    assert res_mismatch.status == "FAILED"
    assert "agent_digest mismatch" in res_mismatch.error
    assert bb_stale.steer_calls == 0

    # NO-OP path copies baseline directly and uses a brand-new clean ephemeral workspace.
    backbone_noop = _make_mock_backbone(seq)

    def _fake_noop_agent(**kwargs: Any) -> dict[str, Any]:
        ws = Path(kwargs["ws_dir"])
        seen_ws.append(ws)
        assert not (ws / "edit.json").exists()
        assert not (ws / "examples").exists()
        (ws / "edit.json").write_text(json.dumps({"clauses": [], "free_residues": []}), encoding="utf-8")
        (ws / "decision_summary.json").write_text(json.dumps({"decision": "NOOP"}), encoding="utf-8")
        tp = Path(kwargs["trace_path"])
        tp.write_text(json.dumps({"turn": 1, "ok": True, "verify_status": "VALID"}) + "\n", encoding="utf-8")
        return {"status": "VALID", "ok": True, "is_noop": True, "turns": 1, "trace_path": str(tp)}

    monkeypatch.setattr("talkfold.pipeline._call_run_agent_loop", _fake_noop_agent)
    res_noop = run_case(
        target_spec=spec,
        out_dir=tmp_path / "noop",
        backbone_name="mock",
        backend_name="codex",
        steering_cfg=cfg,
        backbone_runner=backbone_noop,
        backend=_DummyBackend(),
    )
    assert res_noop.status == "OK", res_noop.error
    assert res_noop.is_noop is True
    assert seen_ws[1] != seen_ws[0]
    assert not seen_ws[1].exists()
    assert (
        Path(res_noop.steered_cif_paths[0]).read_bytes()
        == Path(res_noop.baseline_cif_path or "").read_bytes()
    )

    # Failed agent run NEVER promotes stale edit.json or becomes NO-OP
    backbone_fail = _make_mock_backbone(seq)
    fail_out = tmp_path / "failed"
    fail_out.mkdir()
    stale_edit = fail_out / "edit.json"
    stale_edit.write_text(json.dumps({"clauses": [], "free_residues": []}), encoding="utf-8")

    def _fake_failed_agent(**kwargs: Any) -> dict[str, Any]:
        ws = Path(kwargs["ws_dir"])
        (ws / "edit.json").write_text(json.dumps({"clauses": [], "free_residues": []}), encoding="utf-8")
        return {"status": "FAILED", "ok": False, "error": "simulated backend error"}

    monkeypatch.setattr("talkfold.pipeline._call_run_agent_loop", _fake_failed_agent)
    res_fail = run_case(
        target_spec=spec,
        out_dir=fail_out,
        backbone_name="mock",
        backend_name="codex",
        steering_cfg=cfg,
        backbone_runner=backbone_fail,
        backend=_DummyBackend(),
    )
    assert res_fail.status == "FAILED"
    assert res_fail.is_noop is False
    assert backbone_fail.steer_calls == 0
    assert not stale_edit.exists()


def test_pipeline_stale_cache_cross_machine_eval_guards_and_two_axis_cache_layout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from talkfold.evaluation.two_axis import precompute_gt_and_b0

    seq = "ACDEF"
    spec = load_target_spec(seq, prompt="Shift residues apart.", target_id="mock_hpc")
    cfg = SteeringConfig(num_samples=2, num_seeds=1, se3_randomize=True, se3_seed=11)

    class _DummyBackend:
        model = "dummy-model"

    def _fake_agent(**kwargs: Any) -> dict[str, Any]:
        ws = Path(kwargs["ws_dir"])
        lw = [-10.0] * 64
        lw[30] = 0.0
        (ws / "edit.json").write_text(
            json.dumps(
                {
                    "clauses": [{"op": "pair", "anchor": 0, "partners": [3], "log_w": lw}],
                    "free_residues": [0, 3],
                }
            ),
            encoding="utf-8",
        )
        tp = Path(kwargs["trace_path"])
        tp.write_text(json.dumps({"turn": 1, "ok": True, "verify_status": "VALID"}) + "\n", encoding="utf-8")
        return {"status": "VALID", "ok": True, "is_noop": False, "turns": 1, "trace_path": str(tp)}

    # Also patch _MockBackbone steer_and_rollout to emit exact num_samples=2 CIFs & scores
    def _make_k_mock(target_seq: str) -> Any:
        bb = _make_mock_backbone(target_seq)
        orig_steer = bb.steer_and_rollout

        def _k_steer(target_spec: TargetSpec, edit_json_path: Path, out_dir: Path, **kw: Any) -> Any:
            from talkfold.backbones.base import RolloutOutput

            k = int(kw["steering_cfg"].num_samples)
            out_dir.mkdir(parents=True, exist_ok=True)
            cifs: list[Path] = []
            scores: list[float] = []
            for i in range(k):
                cp = out_dir / f"sample_{i}.cif"
                _write_minimal_cif(cp, seq=target_seq, chain_id="A")
                cifs.append(cp)
                scores.append(0.9 - 0.1 * i)
            (out_dir / "confidence.json").write_text(
                json.dumps(
                    {
                        "is_noop": False,
                        "samples": [{"sample_idx": i, "ranking_score": scores[i]} for i in range(k)],
                        "tto_metrics": {"is_noop": False, "best_loss": 0.1},
                    }
                ),
                encoding="utf-8",
            )
            return RolloutOutput(
                cif_paths=cifs,
                ranking_scores=scores,
                is_noop=False,
                tto_metrics={"is_noop": False, "best_loss": 0.1},
                elapsed_s=0.01,
            )

        bb.steer_and_rollout = _k_steer
        del orig_steer
        return bb

    monkeypatch.setattr("talkfold.pipeline._call_run_agent_loop", _fake_agent)
    case_out = tmp_path / "mock_hpc" / "seed_00"
    ckpt_file = tmp_path / "gpu_weights.ckpt"
    ckpt_file.write_bytes(b"fake-ckpt-bytes")

    # 1. GPU host caches baseline with explicit checkpoint
    res_cache = run_case(
        target_spec=spec,
        out_dir=case_out,
        backbone_name="mock",
        backend_name="codex",
        steering_cfg=cfg,
        stage="cache",
        checkpoint=ckpt_file,
        backbone_runner=_make_k_mock(seq),
        backend=_DummyBackend(),
    )
    assert res_cache.status == "OK", res_cache.error
    saved_digest = json.loads((case_out / "cache" / "digest.json").read_text(encoding="utf-8"))
    assert "checkpoint_fingerprint" in saved_digest and saved_digest["checkpoint_fingerprint"].startswith("file:")

    # 2. Standalone --stage agent rejects stale sequence or num_samples changes
    bad_seq_spec = load_target_spec("ACDEG", prompt="Shift residues apart.", target_id="mock_hpc")
    res_bad_seq = run_case(
        target_spec=bad_seq_spec,
        out_dir=case_out,
        backbone_name="mock",
        backend_name="codex",
        steering_cfg=cfg,
        stage="agent",
        checkpoint=None,
        backend=_DummyBackend(),
    )
    assert res_bad_seq.status == "FAILED"
    assert "baseline cache digest mismatch" in res_bad_seq.error

    res_bad_ns = run_case(
        target_spec=spec,
        out_dir=case_out,
        backbone_name="mock",
        backend_name="codex",
        steering_cfg=SteeringConfig(num_samples=3, num_seeds=1, se3_randomize=True, se3_seed=11),
        stage="agent",
        checkpoint=None,
        backend=_DummyBackend(),
    )
    assert res_bad_ns.status == "FAILED"
    assert "baseline cache digest mismatch" in res_bad_ns.error

    # 3. Cross-machine HPC staging: CPU host runs --stage agent with checkpoint=None and succeeds!
    res_agent = run_case(
        target_spec=spec,
        out_dir=case_out,
        backbone_name="mock",
        backend_name="codex",
        steering_cfg=cfg,
        stage="agent",
        checkpoint=None,
        cache_dir=None,
        backend=_DummyBackend(),
    )
    assert res_agent.status == "OK", res_agent.error

    # 4. Run --stage steer, then test standalone --stage evaluate guards
    res_steer = run_case(
        target_spec=spec,
        out_dir=case_out,
        backbone_name="mock",
        backend_name="codex",
        steering_cfg=cfg,
        stage="steer",
        checkpoint=ckpt_file,
        backbone_runner=_make_k_mock(seq),
        backend=_DummyBackend(),
    )
    assert res_steer.status == "OK", res_steer.error

    # Evaluate fails closed when eval_target_rec / gt_assets_dir missing
    res_eval_missing = run_case(
        target_spec=spec,
        out_dir=case_out,
        backbone_name="mock",
        backend_name="codex",
        steering_cfg=cfg,
        stage="evaluate",
        checkpoint=ckpt_file,
        backend=_DummyBackend(),
    )
    assert res_eval_missing.status == "FAILED"

    gt_dir = tmp_path / "gt"
    _write_minimal_cif(gt_dir / "tgt.cif", seq=seq, chain_id="A")
    _write_minimal_cif(gt_dir / "alt.cif", seq=seq, chain_id="A")
    eval_rec = {
        "target_id": "mock_hpc",
        "family": "gpcr",
        "test_case": "MOCK",
        "target_state": "active",
        "gt_target_relpath": "tgt.cif",
        "gt_alt_relpath": "alt.cif",
        "rmsd_cutoff_A": 2.0,
    }
    res_eval_ok = run_case(
        target_spec=spec,
        out_dir=case_out,
        backbone_name="mock",
        backend_name="codex",
        steering_cfg=cfg,
        stage="evaluate",
        checkpoint=ckpt_file,
        eval_target_rec=eval_rec,
        gt_assets_dir=gt_dir,
        backend=_DummyBackend(),
    )
    assert res_eval_ok.status == "OK", res_eval_ok.error
    assert res_eval_ok.eval_metrics["n_samples"] == 2

    # Partial sample file fails closed
    (case_out / "steer" / "sample_1.cif").unlink()
    res_eval_partial = run_case(
        target_spec=spec,
        out_dir=case_out,
        backbone_name="mock",
        backend_name="codex",
        steering_cfg=cfg,
        stage="evaluate",
        checkpoint=ckpt_file,
        eval_target_rec=eval_rec,
        gt_assets_dir=gt_dir,
        backend=_DummyBackend(),
    )
    assert res_eval_partial.status == "FAILED"
    assert "missing sample CIF" in res_eval_partial.error

    # Stale steer/digest.json fails closed
    _write_minimal_cif(case_out / "steer" / "sample_1.cif", seq=seq, chain_id="A")
    sd_p = case_out / "steer" / "digest.json"
    sd_doc = json.loads(sd_p.read_text(encoding="utf-8"))
    sd_doc["steer_digest"] = "0" * 64
    sd_p.write_text(json.dumps(sd_doc), encoding="utf-8")
    res_eval_stale = run_case(
        target_spec=spec,
        out_dir=case_out,
        backbone_name="mock",
        backend_name="codex",
        steering_cfg=cfg,
        stage="evaluate",
        checkpoint=ckpt_file,
        eval_target_rec=eval_rec,
        gt_assets_dir=gt_dir,
        backend=_DummyBackend(),
    )
    assert res_eval_stale.status == "FAILED"
    assert "steer digest mismatch" in res_eval_stale.error

    # 5. two_axis.precompute_gt_and_b0 reads release seed_00/cache/ layout seamlessly
    gt_cache = precompute_gt_and_b0(
        [{**eval_rec, "sequence": seq}],
        tmp_path,
        gt_dir,
        num_seeds=1,
    )
    assert gt_cache["mock_hpc"]["seeds"][0]["b0_cb"].shape == (len(seq), 3)


def test_pipeline_env_checkpoint_steer_guard_11sample_resume_and_preflight_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    import sys
    import threading
    import time

    from talkfold.backbones.base import RolloutOutput
    from talkfold.pipeline import _PREFLIGHT_CACHE, _call_run_agent_loop

    seq = "ACDEF"
    spec = load_target_spec(seq, prompt="Shift residues apart.", target_id="mock_cp2")

    class _DummyBackend:
        model = "dummy-model"

    def _fake_agent(**kwargs: Any) -> dict[str, Any]:
        ws = Path(kwargs["ws_dir"])
        lw = [-10.0] * 64
        lw[30] = 0.0
        (ws / "edit.json").write_text(
            json.dumps(
                {
                    "clauses": [{"op": "pair", "anchor": 0, "partners": [3], "log_w": lw}],
                    "free_residues": [0, 3],
                }
            ),
            encoding="utf-8",
        )
        tp = Path(kwargs["trace_path"])
        tp.write_text(json.dumps({"turn": 1, "ok": True, "verify_status": "VALID"}) + "\n", encoding="utf-8")
        return {"status": "VALID", "ok": True, "is_noop": False, "turns": 1, "trace_path": str(tp)}

    def _write_shifted_cif(path: Path, shift_x: float) -> None:
        _write_minimal_cif(path, seq=seq, chain_id="A")
        if shift_x == 0.0:
            return
        import biotite.structure.io.pdbx as pdbx

        cf = pdbx.CIFFile.read(str(path))
        arr = pdbx.get_structure(cf, model=1)
        # Deform residue positions linearly along x so Kabsch superposition still yields >5 A RMSD.
        coords = np.asarray(arr.coord, dtype=np.float32).copy()
        res_ids = np.asarray(arr.res_id, dtype=np.int32)
        coords[:, 0] += shift_x * (res_ids == int(res_ids.max())).astype(np.float32)
        arr.coord = coords
        out_cf = pdbx.CIFFile()
        pdbx.set_structure(out_cf, arr, data_block="test")
        out_cf.write(str(path))

    def _make_11_mock(*, fail_after_write: bool = False) -> Any:
        bb = _make_mock_backbone(seq)

        def _steer_11(target_spec: TargetSpec, edit_json_path: Path, out_dir: Path, **kw: Any) -> Any:
            bb.steer_calls += 1
            out_dir.mkdir(parents=True, exist_ok=True)
            k = int(kw["steering_cfg"].num_samples)
            if fail_after_write:
                _write_minimal_cif(out_dir / "sample_0.cif", seq=seq, chain_id="A")
                raise RuntimeError("boom")
            cifs: list[Path] = []
            scores: list[float] = []
            for i in range(k):
                cp = out_dir / f"sample_{i}.cif"
                if i == 2:
                    _write_shifted_cif(cp, shift_x=0.0)
                    sc = 0.99
                elif i == 10:
                    _write_shifted_cif(cp, shift_x=25.0)
                    sc = 0.10
                else:
                    _write_shifted_cif(cp, shift_x=15.0)
                    sc = 0.20 + 0.01 * i
                cifs.append(cp)
                scores.append(sc)
            # Deliberately put sample_10 BEFORE sample_2 in confidence.json order.
            shuffled = [
                {"sample_idx": i, "ranking_score": scores[i]}
                for i in ([10, 0, 1, 3, 4, 5, 6, 7, 8, 9, 2] if k == 11 else list(range(k)))
            ]
            (out_dir / "confidence.json").write_text(
                json.dumps(
                    {
                        "is_noop": False,
                        "samples": shuffled,
                        "tto_metrics": {"is_noop": False, "best_loss": 0.05},
                    }
                ),
                encoding="utf-8",
            )
            return RolloutOutput(
                cif_paths=cifs,
                ranking_scores=scores,
                is_noop=False,
                tto_metrics={"is_noop": False, "best_loss": 0.05},
                elapsed_s=0.01,
            )

        bb.steer_and_rollout = _steer_11
        return bb

    monkeypatch.setattr("talkfold.pipeline._call_run_agent_loop", _fake_agent)

    # 1. Env-resolved checkpoint guard on standalone --stage steer (mol1).
    ckpt_a = tmp_path / "mol1_a.pt"
    ckpt_b = tmp_path / "mol1_b.pt"
    ckpt_a.write_bytes(b"weights-a")
    ckpt_b.write_bytes(b"weights-b-different")
    env_case = tmp_path / "env_ckpt" / "seed_00"
    cfg_1 = SteeringConfig(num_samples=2, num_seeds=1, se3_randomize=True, se3_seed=3)

    monkeypatch.setenv("TALKFOLD_MOL1_CKPT", str(ckpt_a))
    res_c = run_case(
        target_spec=spec,
        out_dir=env_case,
        backbone_name="mol1",
        backend_name="codex",
        steering_cfg=cfg_1,
        stage="cache",
        checkpoint=None,
        backbone_runner=_make_11_mock(),
        backend=_DummyBackend(),
    )
    assert res_c.status == "OK", res_c.error

    # CPU-only agent stage with env unset adopts recorded fingerprint.
    monkeypatch.delenv("TALKFOLD_MOL1_CKPT", raising=False)
    res_a = run_case(
        target_spec=spec,
        out_dir=env_case,
        backbone_name="mol1",
        backend_name="codex",
        steering_cfg=cfg_1,
        stage="agent",
        checkpoint=None,
        backend=_DummyBackend(),
    )
    assert res_a.status == "OK", res_a.error

    # Steer stage with a DIFFERENT env-selected checkpoint MUST fail closed.
    monkeypatch.setenv("TALKFOLD_MOL1_CKPT", str(ckpt_b))
    bb_wrong = _make_11_mock()
    res_wrong = run_case(
        target_spec=spec,
        out_dir=env_case,
        backbone_name="mol1",
        backend_name="codex",
        steering_cfg=cfg_1,
        stage="steer",
        checkpoint=None,
        backbone_runner=bb_wrong,
        backend=_DummyBackend(),
    )
    assert res_wrong.status == "FAILED"
    assert "baseline cache digest mismatch" in res_wrong.error
    assert bb_wrong.steer_calls == 0

    # Steer stage with injected runner loaded from ckpt_b while env selects ckpt_a MUST fail closed.
    monkeypatch.setenv("TALKFOLD_MOL1_CKPT", str(ckpt_a))
    bb_conflict = _make_11_mock()
    bb_conflict.checkpoint = ckpt_b
    res_conflict = run_case(
        target_spec=spec,
        out_dir=env_case,
        backbone_name="mol1",
        backend_name="codex",
        steering_cfg=cfg_1,
        stage="steer",
        checkpoint=None,
        backbone_runner=bb_conflict,
        backend=_DummyBackend(),
    )
    assert res_conflict.status == "FAILED"
    assert "conflict" in res_conflict.error
    assert bb_conflict.steer_calls == 0

    # Steer stage with env unset and injected runner loaded from ckpt_b fingerprints ckpt_b and rejects mismatch.
    monkeypatch.delenv("TALKFOLD_MOL1_CKPT", raising=False)
    bb_wrong_runner = _make_11_mock()
    bb_wrong_runner.checkpoint = ckpt_b
    res_wrong_runner = run_case(
        target_spec=spec,
        out_dir=env_case,
        backbone_name="mol1",
        backend_name="codex",
        steering_cfg=cfg_1,
        stage="steer",
        checkpoint=None,
        backbone_runner=bb_wrong_runner,
        backend=_DummyBackend(),
    )
    assert res_wrong_runner.status == "FAILED"
    assert "baseline cache digest mismatch" in res_wrong_runner.error
    assert bb_wrong_runner.steer_calls == 0

    # Steer stage with matching env-selected checkpoint succeeds.
    monkeypatch.setenv("TALKFOLD_MOL1_CKPT", str(ckpt_a))
    bb_right = _make_11_mock()
    res_right = run_case(
        target_spec=spec,
        out_dir=env_case,
        backbone_name="mol1",
        backend_name="codex",
        steering_cfg=cfg_1,
        stage="steer",
        checkpoint=None,
        backbone_runner=bb_right,
        backend=_DummyBackend(),
    )
    assert res_right.status == "OK", res_right.error
    assert bb_right.steer_calls == 1

    # Unlink failure during digest invalidation MUST abort before overwriting sample CIFs.
    orig_s0_bytes = (env_case / "steer" / "sample_0.cif").read_bytes()
    orig_unlink = Path.unlink

    def _fail_digest_unlink(self: Path, missing_ok: bool = False) -> None:
        if self == env_case / "steer" / "digest.json":
            raise PermissionError("simulated unlink denial")
        orig_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", _fail_digest_unlink)
    bb_no_overwrite = _make_11_mock()
    res_unlink_fail = run_case(
        target_spec=spec,
        out_dir=env_case,
        backbone_name="mol1",
        backend_name="codex",
        steering_cfg=cfg_1,
        stage="steer",
        overwrite=True,
        checkpoint=None,
        backbone_runner=bb_no_overwrite,
        backend=_DummyBackend(),
    )
    monkeypatch.setattr(Path, "unlink", orig_unlink)
    assert res_unlink_fail.status == "FAILED"
    assert "simulated unlink denial" in res_unlink_fail.error
    assert bb_no_overwrite.steer_calls == 0
    assert (env_case / "steer" / "sample_0.cif").read_bytes() == orig_s0_bytes

    # Injected Boltz2Runner(checkpoint=None, cache_dir=...) resolves implicit boltz2_conf.ckpt
    # and rejects any conflicting TALKFOLD_BOLTZ2_CKPT.
    b2_cache = tmp_path / "b2_cache"
    b2_cache.mkdir()
    (b2_cache / "boltz2_conf.ckpt").write_bytes(b"b2-default")
    other_b2 = tmp_path / "other_b2.ckpt"
    other_b2.write_bytes(b"b2-override")
    b2_case = tmp_path / "b2_implicit" / "seed_00"
    bb_b2 = _make_11_mock()
    bb_b2.name = "boltz2"
    bb_b2.cache_dir = b2_cache
    bb_b2.checkpoint = None

    monkeypatch.setenv("TALKFOLD_BOLTZ2_CACHE", str(b2_cache))
    monkeypatch.setenv("TALKFOLD_BOLTZ2_CKPT", str(other_b2))
    res_b2_cache_conflict = run_case(
        target_spec=spec,
        out_dir=b2_case,
        backbone_name="boltz2",
        backend_name="codex",
        steering_cfg=cfg_1,
        stage="cache",
        checkpoint=None,
        cache_dir=None,
        backbone_runner=bb_b2,
        backend=_DummyBackend(),
    )
    assert res_b2_cache_conflict.status == "FAILED"
    assert "conflict" in res_b2_cache_conflict.error

    monkeypatch.delenv("TALKFOLD_BOLTZ2_CKPT", raising=False)
    assert run_case(
        target_spec=spec,
        out_dir=b2_case,
        backbone_name="boltz2",
        backend_name="codex",
        steering_cfg=cfg_1,
        stage="cache",
        checkpoint=None,
        cache_dir=None,
        backbone_runner=bb_b2,
        backend=_DummyBackend(),
    ).status == "OK"
    assert run_case(
        target_spec=spec,
        out_dir=b2_case,
        backbone_name="boltz2",
        backend_name="codex",
        steering_cfg=cfg_1,
        stage="agent",
        checkpoint=None,
        cache_dir=None,
        backend=_DummyBackend(),
    ).status == "OK"

    monkeypatch.setenv("TALKFOLD_BOLTZ2_CKPT", str(other_b2))
    res_b2_steer_conflict = run_case(
        target_spec=spec,
        out_dir=b2_case,
        backbone_name="boltz2",
        backend_name="codex",
        steering_cfg=cfg_1,
        stage="steer",
        checkpoint=None,
        cache_dir=None,
        backbone_runner=bb_b2,
        backend=_DummyBackend(),
    )
    assert res_b2_steer_conflict.status == "FAILED"
    assert "conflict" in res_b2_steer_conflict.error
    assert bb_b2.steer_calls == 0

    # 2. Resumed --stage all with 11 samples preserves index order (sample_2 != sample_10).
    gt_dir = tmp_path / "gt11"
    _write_shifted_cif(gt_dir / "tgt.cif", shift_x=0.0)
    _write_shifted_cif(gt_dir / "alt.cif", shift_x=20.0)
    eval_rec = {
        "target_id": "mock_cp2",
        "family": "gpcr",
        "test_case": "MOCK",
        "target_state": "active",
        "gt_target_relpath": "tgt.cif",
        "gt_alt_relpath": "alt.cif",
        "rmsd_cutoff_A": 2.0,
    }
    cfg_11 = SteeringConfig(num_samples=11, num_seeds=1, se3_randomize=True, se3_seed=5)
    case_11 = tmp_path / "resume_11" / "seed_00"
    res_first = run_case(
        target_spec=spec,
        out_dir=case_11,
        backbone_name="mock",
        backend_name="codex",
        steering_cfg=cfg_11,
        stage="all",
        checkpoint=ckpt_a,
        backbone_runner=_make_11_mock(),
        backend=_DummyBackend(),
        eval_target_rec=eval_rec,
        gt_assets_dir=gt_dir,
    )
    assert res_first.status == "OK", res_first.error

    # Delete eval_metrics.json and resume --stage all to hit cached steer/ branch.
    (case_11 / "eval_metrics.json").unlink()
    bb_resume = _make_11_mock()
    res_resume = run_case(
        target_spec=spec,
        out_dir=case_11,
        backbone_name="mock",
        backend_name="codex",
        steering_cfg=cfg_11,
        stage="all",
        checkpoint=ckpt_a,
        backbone_runner=bb_resume,
        backend=_DummyBackend(),
        eval_target_rec=eval_rec,
        gt_assets_dir=gt_dir,
    )
    assert res_resume.status == "OK", res_resume.error
    assert bb_resume.steer_calls == 0
    assert Path(res_resume.steered_cif_paths[2]).name == "sample_2.cif"
    assert Path(res_resume.steered_cif_paths[10]).name == "sample_10.cif"
    assert res_resume.ranking_scores[2] == pytest.approx(0.99)
    assert res_resume.ranking_scores[10] == pytest.approx(0.10)
    assert res_resume.eval_metrics["top1_rmsd_target_A"] < 0.01

    # Interrupted overwrite invalidates digest.json and blocks subsequent evaluate.
    res_int = run_case(
        target_spec=spec,
        out_dir=case_11,
        backbone_name="mock",
        backend_name="codex",
        steering_cfg=cfg_11,
        stage="steer",
        overwrite=True,
        checkpoint=ckpt_a,
        backbone_runner=_make_11_mock(fail_after_write=True),
        backend=_DummyBackend(),
    )
    assert res_int.status == "FAILED"
    assert not (case_11 / "steer" / "digest.json").exists()
    res_eval_after = run_case(
        target_spec=spec,
        out_dir=case_11,
        backbone_name="mock",
        backend_name="codex",
        steering_cfg=cfg_11,
        stage="evaluate",
        checkpoint=ckpt_a,
        eval_target_rec=eval_rec,
        gt_assets_dir=gt_dir,
        backend=_DummyBackend(),
    )
    assert res_eval_after.status == "FAILED"

    # 3. Preflight cache keys on original symlinked venv path and deduplicates concurrent misses.
    py_a = tmp_path / "venv_a" / "bin" / "python"
    py_b = tmp_path / "venv_b" / "bin" / "python"
    py_a.parent.mkdir(parents=True)
    py_b.parent.mkdir(parents=True)
    os.symlink(sys.executable, py_a)
    os.symlink(sys.executable, py_b)

    monkeypatch.undo()
    _PREFLIGHT_CACHE.clear()
    pf_calls: list[str] = []
    pf_lock = threading.Lock()

    def _fake_preflight(py_exe: Path, repo_root: Path) -> dict[str, Any]:
        time.sleep(0.05)
        with pf_lock:
            pf_calls.append(str(py_exe))
        return {"passed": True, "netns_lo_only": True, "py_exe": str(py_exe)}

    monkeypatch.setattr("talkfold.isolation.run_preflight", _fake_preflight)
    monkeypatch.setattr(
        "talkfold.agent.runner.run_agent_loop",
        lambda *a, **kw: {"status": "VALID", "ok": True, "turns": 1},
    )

    ws_dummy = tmp_path / "pf_ws"
    ws_dummy.mkdir()
    threads: list[threading.Thread] = []
    errs: list[BaseException] = []

    def _worker(exe: Path) -> None:
        try:
            res = _call_run_agent_loop(ws_dummy, {}, _DummyBackend(), exe, cfg_1, None, ws_dummy / "t.jsonl")
            assert res["preflight"]["passed"] is True
        except BaseException as exc:
            errs.append(exc)

    for _ in range(6):
        t = threading.Thread(target=_worker, args=(py_a,))
        threads.append(t)
        t.start()
    for t in threads:
        t.join()
    assert not errs
    _worker(py_b)
    assert len(pf_calls) == 2
    assert set(pf_calls) == {str(py_a), str(py_b)}


def test_pipeline_verbose_progress_logging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seq = "ACDEF"
    spec = load_target_spec(seq, prompt="Shift residues apart.", target_id="verbose_case")
    cfg = SteeringConfig(num_samples=2, num_seeds=1, se3_randomize=True, se3_seed=5)

    class _DummyBackend:
        model = "demo-model"

    def _fake_agent(**kwargs: Any) -> dict[str, Any]:
        ws = Path(kwargs["ws_dir"])
        lw = [-10.0] * 64
        lw[30] = 0.0
        (ws / "edit.json").write_text(
            json.dumps(
                {
                    "clauses": [{"op": "pair", "anchor": 0, "partners": [3], "log_w": lw}],
                    "free_residues": [0, 3],
                }
            ),
            encoding="utf-8",
        )
        tp = Path(kwargs["trace_path"])
        tp.write_text(json.dumps({"turn": 1, "ok": True, "verify_status": "VALID"}) + "\n", encoding="utf-8")
        return {"status": "VALID", "ok": True, "is_noop": False, "turns": 1, "trace_path": str(tp)}

    monkeypatch.setattr("talkfold.pipeline._call_run_agent_loop", _fake_agent)
    bb = _make_mock_backbone(seq)

    # Default verbose=False emits nothing to stdout
    res_quiet = run_case(
        target_spec=spec,
        out_dir=tmp_path / "quiet",
        backbone_name="mock",
        backend_name="codex",
        model="demo-model",
        steering_cfg=cfg,
        backbone_runner=bb,
        backend=_DummyBackend(),
    )
    assert res_quiet.status == "OK", res_quiet.error
    assert capsys.readouterr().out == ""

    # verbose=True prints clean 3-stage progress on fresh run and cached re-run
    out_v = tmp_path / "loud"
    res_fresh = run_case(
        target_spec=spec,
        out_dir=out_v,
        backbone_name="mock",
        backend_name="codex",
        model="demo-model",
        steering_cfg=cfg,
        backbone_runner=_make_mock_backbone(seq),
        backend=_DummyBackend(),
        verbose=True,
    )
    assert res_fresh.status == "OK", res_fresh.error
    fresh_out = capsys.readouterr().out
    assert "[1/3] Baseline (mock): running..." in fresh_out
    assert "[2/3] Agent (codex/demo-model): VALID" in fresh_out
    assert "1 clauses, 2 free residues" in fresh_out
    assert "[3/3] Steering (mock): done" in fresh_out

    res_cached = run_case(
        target_spec=spec,
        out_dir=out_v,
        backbone_name="mock",
        backend_name="codex",
        model="demo-model",
        steering_cfg=cfg,
        backbone_runner=_make_mock_backbone(seq),
        backend=_DummyBackend(),
        verbose=True,
    )
    assert res_cached.status == "OK", res_cached.error
    cached_out = capsys.readouterr().out
    assert "[1/3] Baseline (mock): cached" in cached_out
    assert "[2/3] Agent (codex/demo-model): cached" in cached_out
    assert "[3/3] Steering (mock): cached" in cached_out
