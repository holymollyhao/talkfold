"""Tests for `talkfold.sanity.run_sanity_check` positive controls and fail-closed reporting."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

from talkfold.sanity import run_sanity_check

PY_EXE = Path(sys.executable)


def test_sanity_check_positive_controls_and_report_schema(tmp_path: Path) -> None:
    out_json = tmp_path / "sanity_report.json"
    rep = run_sanity_check(backend="api", live=False, out_json=out_json, py_exe=PY_EXE)
    assert out_json.is_file()
    disk = json.loads(out_json.read_text(encoding="utf-8"))
    assert disk["nonce"] == rep["nonce"] and len(rep["nonce"]) == 32
    assert disk["config_digest"] == rep["config_digest"] and len(rep["config_digest"]) == 64
    assert rep["checks"]["positive_control"]["status"] == "PASS"
    assert rep["checks"]["positive_control"]["detected_count"] == rep["checks"]["positive_control"]["expected_count"]
    assert rep["checks"]["workspace_sanitizer"]["status"] == "PASS"
    assert rep["checks"]["workspace_sanitizer"]["canary_hits"] == 0
    assert rep["checks"]["workspace_sanitizer"]["extra_npz_key_rejected"] is True
    assert rep["checks"]["workspace_sanitizer"]["missing_bins_rejected"] is True
    assert rep["checks"]["workspace_sanitizer"]["missing_loop_gap_preserved"] is True
    assert rep["checks"]["workspace_sanitizer"]["hetatm_ligand_and_modified_ok"] is True
    assert rep["checks"]["workspace_sanitizer"]["ref_monotonic_insertion_gap_ok"] is True
    assert rep["checks"]["workspace_sanitizer"]["ref_independent_se3"] is True
    assert rep["checks"]["env_allowlist_clean"]["status"] == "PASS"
    assert rep["checks"]["cli_exec_ok"]["status"] == "SKIPPED"
    if shutil.which("bwrap"):
        assert rep["checks"]["bwrap_namespace"]["status"] == "PASS"
        assert rep["checks"]["bwrap_namespace"]["netns"]["netns_lo_only"] is True
        assert rep["checks"]["cli_namespace"]["status"] == "PASS"
        assert rep["checks"]["process_group_cleanup"]["status"] == "PASS"
        assert rep["status"] == "PASS"
    else:
        assert rep["status"] == "UNVERIFIED"


@pytest.mark.parametrize("cli_name", ["codex", "agy", "claude"])
def test_sanity_check_reports_real_cli_status(cli_name: str) -> None:
    rep = run_sanity_check(backend=cli_name, live=False, py_exe=PY_EXE)
    if shutil.which("bwrap") and shutil.which(cli_name):
        assert rep["checks"]["cli_exec_ok"]["status"] == "PASS"
        assert rep["binary_versions"]["cli"]
        assert rep["status"] == "PASS"
    else:
        assert rep["checks"]["cli_exec_ok"]["status"] == "UNVERIFIED"
        assert rep["status"] == "UNVERIFIED"


def test_sanity_check_missing_cli_never_fakes_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("talkfold.sanity.resolve_codex_binary", lambda: (_ for _ in ()).throw(FileNotFoundError("missing codex")))
    rep = run_sanity_check(backend="codex", live=True, py_exe=PY_EXE)
    assert rep["checks"]["cli_exec_ok"]["status"] == "UNVERIFIED"
    assert rep["checks"]["live_probe"]["status"] == "UNVERIFIED"
    assert rep["status"] == "UNVERIFIED"
