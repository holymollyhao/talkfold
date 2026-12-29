"""Unit and adversarial tests for isolation, workspace sanitizer, backends, and agent loop."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import biotite.structure.io.pdbx as pdbx
import numpy as np
import pytest

from talkfold.agent.audit import scan_text_leaks, validate_and_scan_trace, write_audit_json
from talkfold.agent.prompts import build_initial_prompt, render_user_instruction
from talkfold.agent.runner import run_agent_loop
from talkfold.agent.verifier import verify_edit_json
from talkfold.backends import AgyBackend, APIBackend, ClaudeBackend, CodexBackend, make_backend
from talkfold.isolation import (
    ALLOWLISTED_ENV_KEYS,
    ISO_HOME_MOUNT,
    build_bwrap_cli_cmd,
    build_bwrap_python_cmd,
    build_clean_env,
    build_cli_sandbox_env,
    build_python_sandbox_env,
    check_python_netns_isolated,
    discover_non_system_root_dirs,
    exec_in_bwrap,
    read_regular_file_nofollow,
    run_in_process_group,
    run_preflight,
)
from talkfold.types import SANITIZER_VERSION, ChainSpec, TargetSpec, TokenInfo
from talkfold.workspace import (
    _canonical_chain_label,
    apply_se3,
    assert_no_symlinks,
    compute_agent_digest,
    compute_baseline_digest,
    compute_cache_digest,
    compute_steer_digest,
    generate_case_id,
    prepare_sanitized_workspace,
    sample_se3,
    sanitize_cif,
    scan_prompt_identity_warnings,
)

PY_EXE = Path(sys.executable)
HAS_BWRAP = shutil.which("bwrap") is not None


def _write_dirty_complex_cif(path: Path) -> tuple[np.ndarray, np.ndarray, list[TokenInfo], TargetSpec]:
    """Create a multi-chain CIF with modified polymer, ligand HETATM, altloc, gap, insertion code, and dirty headers."""
    rows: list[tuple[str, ...]] = []
    ca_list: list[list[float]] = []
    cb_list: list[list[float]] = []
    token_map: list[TokenInfo] = []
    aid = 1

    # Chain P: res 10 (ALA), 11 (GLY), 12/ins A (SEP modified HETATM), 16 (LEU) -> gap 12 -> 16
    residues = [
        ("ATOM", "ALA", "10", "?", "10", [0.0, 0.0, 0.0], False),
        ("ATOM", "GLY", "11", "?", "11", [3.8, 0.0, 0.0], False),
        ("HETATM", "SEP", "12", "A", "11", [7.6, 0.6, 0.2], True),
        ("ATOM", "LEU", "16", "?", "16", [11.5, -0.2, 0.8], False),
    ]
    for gidx, (grp, comp, lseq, ins, aseq, xyz, is_mod) in enumerate(residues):
        x, y, z = xyz
        for aname, sym, alt, dx, dy, dz in (
            ("N", "N", ".", -0.7, 0.4, 0.0),
            ("CA", "C", "A", 0.0, 0.0, 0.0),
            ("CA", "C", "B", 12.0, 12.0, 12.0),  # duplicate altloc must be dropped
            ("CB", "C", ".", 0.0, 1.5, 0.0),
            ("C", "C", ".", 0.7, -0.4, 0.0),
            ("H", "H", ".", 0.0, 0.0, 1.0),
        ):
            if comp == "GLY" and aname == "CB":
                continue
            rows.append((
                grp, str(aid), sym, aname, alt, comp, "P", "1", lseq, ins,
                f"{x + dx:.3f}", f"{y + dy:.3f}", f"{z + dz:.3f}",
                "1.00", "90.00", aseq, comp, "P", aname, "1",
            ))
            aid += 1
        ca_list.append([x, y, z])
        cb_list.append([x, y + (0.0 if comp == "GLY" else 1.5), z])
        token_map.append(TokenInfo(
            global_index=gidx,
            asym_id=0,
            chain_id="P",
            entity_type="modified_protein" if is_mod else "protein",
            seq_index=int(lseq),
            res_name=comp,
            atom_name="CA",
            is_protein=True,
            is_modified=is_mod,
        ))

    # Chain Z: 2-atom ligand HETATM
    for k, (lx, ly, lz) in enumerate(((4.2, 4.5, 1.0), (5.7, 4.5, 1.0))):
        aname = f"C{k + 1}"
        rows.append((
            "HETATM", str(aid), "C", aname, ".", "ATP", "Z", "2", ".", "?",
            f"{lx:.3f}", f"{ly:.3f}", f"{lz:.3f}",
            "1.00", "70.00", "1", "ATP", "Z", aname, "1",
        ))
        aid += 1
        ca_list.append([lx, ly, lz])
        cb_list.append([lx, ly, lz])
        token_map.append(TokenInfo(
            global_index=len(token_map),
            asym_id=1,
            chain_id="Z",
            entity_type="ligand",
            seq_index=None,
            res_name="ATP",
            atom_name=aname,
            is_protein=False,
            is_modified=False,
        ))

    # Water solvent row (should remain HETATM with label_seq_id='.')
    rows.append((
        "HETATM", str(aid), "O", "O", ".", "HOH", "Z", "3", ".", "?",
        "8.000", "8.000", "8.000",
        "1.00", "30.00", "2", "HOH", "Z", "O", "1",
    ))

    # Second model row (must be ignored)
    rows.append((
        "ATOM", str(aid + 1), "C", "CA", ".", "ALA", "P", "1", "10", "?",
        "99.000", "99.000", "99.000",
        "1.00", "10.00", "10", "ALA", "P", "CA", "2",
    ))

    lines = [
        "data_9XYZ",
        "_entry.id 9XYZ",
        "_struct.title 'Secret Kinase Complex 9XYZ'",
        "_dbref.pdbx_db_accession P99999",
        "_citation.title 'Do Not Leak This Title'",
        "_audit_author.name 'Secret Author'",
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
    lines.extend(" ".join(r) for r in rows)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    spec = TargetSpec(
        target_id="9XYZ_kinase",
        chains=(
            ChainSpec(chain_id="P", entity_type="protein", sequence="AGSL"),
            ChainSpec(chain_id="Z", entity_type="ligand", ccd="ATP", smiles="CC"),
        ),
        instruction="Check active pocket geometry.",
    )
    return np.asarray(ca_list, dtype=np.float32), np.asarray(cb_list, dtype=np.float32), token_map, spec


def _make_di0_x0(ca: np.ndarray, cb: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    L = ca.shape[0]
    edges = np.linspace(2.0, 22.0, 65, dtype=np.float32)
    centers = (0.5 * (edges[:-1] + edges[1:])).astype(np.float32)
    dmat = np.linalg.norm(ca[:, None, :] - ca[None, :, :], axis=-1).astype(np.float32)
    x0 = {
        "coords_ca": ca,
        "coords_cb": cb,
        "plddt": np.full((L,), 85.0, dtype=np.float32),
        "valid_mask": np.ones((L,), dtype=bool),
    }
    di0 = {
        "expected_dist": dmat,
        "entropy_norm": np.full((L, L), 0.15, dtype=np.float32),
        "p_contact_8a": (dmat < 8.0).astype(np.float32),
        "bin_edges": edges,
        "bin_centers": centers,
    }
    return x0, di0


# ---------------------------------------------------------------------------
# Environment allowlist and bubblewrap isolation tests
# ---------------------------------------------------------------------------

def test_env_allowlist_strips_secrets_and_dbus() -> None:
    fake_env = {
        "PATH": "/usr/bin:/bin",
        "LANG": "en_US.UTF-8",
        "SECRET_TOKEN": "should_not_leak",
        "DBUS_SESSION_BUS_ADDRESS": "unix:path=/run/user/1000/bus",
        "OPENAI_API_KEY": "sk-secret",
        "AWS_SECRET_ACCESS_KEY": "aws-secret",
    }
    cleaned = build_clean_env(base_env=fake_env, py_bin_dir=Path("/opt/py/bin"))
    assert "SECRET_TOKEN" not in cleaned
    assert "DBUS_SESSION_BUS_ADDRESS" not in cleaned
    assert "OPENAI_API_KEY" not in cleaned
    assert "AWS_SECRET_ACCESS_KEY" not in cleaned
    assert cleaned["PATH"].startswith("/opt/py/bin:")
    assert set(cleaned.keys()).issubset(set(ALLOWLISTED_ENV_KEYS))

    trusted = build_clean_env(base_env=fake_env, extra_allowed=("OPENAI_API_KEY",))
    assert trusted["OPENAI_API_KEY"] == "sk-secret"
    assert "AWS_SECRET_ACCESS_KEY" not in trusted


def test_bwrap_cmd_builders_shape_and_mount_order(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    iso = tmp_path / "iso"
    ws.mkdir()
    iso.mkdir()
    fake_cli = tmp_path / "mycli"
    fake_cli.write_text("#!/bin/sh\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not executable"):
        build_bwrap_cli_cmd(fake_cli, PY_EXE, iso, ws, ["--version"])
    with pytest.raises(ValueError, match="must be absolute"):
        build_bwrap_cli_cmd(Path("relative_cli"), PY_EXE, iso, ws, ["--version"])
    fake_cli.chmod(0o755)

    py_cmd = build_bwrap_python_cmd(PY_EXE, ws, ["-c", "print(1)"])
    assert "--unshare-net" in py_cmd
    assert "--unshare-pid" in py_cmd
    assert "--die-with-parent" in py_cmd
    assert "--tmpfs" in py_cmd and "/home" in py_cmd
    assert "-I" in py_cmd

    cli_cmd = build_bwrap_cli_cmd(fake_cli, PY_EXE, iso, ws, ["--version"])
    assert "--unshare-net" not in cli_cmd
    assert "--unshare-pid" in cli_cmd
    assert "--ro-bind" in cli_cmd and "/etc" in cli_cmd
    # Isolated home MUST be mounted outside /tmp.
    assert ISO_HOME_MOUNT in cli_cmd
    assert not ISO_HOME_MOUNT.startswith("/tmp")
    assert "/tmp/iso_home" not in cli_cmd


def test_run_in_process_group_kills_background_child(tmp_path: Path) -> None:
    pid_file = tmp_path / "child.pid"
    script = (
        "import pathlib, subprocess, sys\n"
        f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], start_new_session=False)\n"
        f"pathlib.Path({str(pid_file)!r}).write_text(str(p.pid))\n"
    )
    proc = run_in_process_group([PY_EXE, "-c", script], timeout_s=10.0)
    assert proc.returncode == 0
    child_pid = int(pid_file.read_text(encoding="utf-8").strip())
    time.sleep(0.1)
    with pytest.raises(ProcessLookupError):
        os.kill(child_pid, 0)


@pytest.mark.skipif(not HAS_BWRAP, reason="bwrap not installed")
def test_bwrap_netns_preflight_and_exec_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TALKFOLD_TEST_SECRET", "top_secret_value")
    ws = tmp_path / "ws"
    ws.mkdir()
    neighbor = tmp_path / "neighbor_secret"
    neighbor.mkdir()
    (neighbor / "secret.txt").write_text("hidden", encoding="utf-8")

    netns = check_python_netns_isolated(PY_EXE, ws)
    assert netns == {"interfaces": ["lo"], "netns_lo_only": True}

    repo_root = Path(__file__).resolve().parents[1]
    pf = run_preflight(PY_EXE, repo_root)
    assert pf["passed"] is True
    assert pf["netns_lo_only"] is True
    assert pf["home_empty"] is True
    assert pf["repo_hidden"] is True
    assert pf["tmp_writable"] is True

    roots = discover_non_system_root_dirs()
    code = (
        "import os, json\n"
        f"roots = {roots!r}\n"
        "print(json.dumps({\n"
        "  'secret_env': 'TALKFOLD_TEST_SECRET' in os.environ,\n"
        f"  'neighbor_exists': os.path.exists({str(neighbor)!r}),\n"
        "  'roots_hidden': all(not os.path.exists(r) for r in roots),\n"
        "  'home_empty': os.listdir('/home') == [],\n"
        "}))\n"
    )
    ok, out, _ = exec_in_bwrap(code, ws, PY_EXE, timeout_s=15.0)
    assert ok is True, out
    payload = json.loads(out.splitlines()[-1])
    assert payload == {
        "secret_env": False,
        "neighbor_exists": False,
        "roots_hidden": True,
        "home_empty": True,
    }
    assert not (ws / "_turn_script.py").exists()


# ---------------------------------------------------------------------------
# Sanitizer, mmCIF, SE(3), and workspace contract tests
# ---------------------------------------------------------------------------

def test_case_id_is_random_opaque() -> None:
    ids = {generate_case_id() for _ in range(32)}
    assert len(ids) == 32
    for cid in ids:
        assert cid.startswith("case_") and len(cid) == 17


def test_sanitize_cif_multichain_hetatm_gap_insertion_and_metadata(tmp_path: Path) -> None:
    src = tmp_path / "dirty.cif"
    dst = tmp_path / "clean.cif"
    ref_dst = tmp_path / "ref_clean.cif"
    _, _, token_map, _ = _write_dirty_complex_cif(src)

    rot, trans = sample_se3(seed := 77)
    assert np.isclose(np.linalg.det(rot), 1.0, atol=1e-6)
    assert np.allclose(rot.T @ rot, np.eye(3), atol=1e-6)

    meta = sanitize_cif(src, dst, "case_abc123", token_map=token_map, rot=rot, trans=trans, strip_hydrogens=True)
    text = dst.read_text(encoding="utf-8")
    assert "9XYZ" not in text
    assert "Secret Kinase" not in text
    assert "P99999" not in text
    assert "Secret Author" not in text
    assert "_struct" not in text
    assert "_citation" not in text
    assert "_dbref" not in text
    assert meta["chain_map"] == {"P": "A", "Z": "B"}

    cf = pdbx.CIFFile.read(str(dst))
    cat = cf.block["atom_site"]
    lasym = cat["label_asym_id"].as_array()
    lseq = cat["label_seq_id"].as_array()
    grp = cat["group_PDB"].as_array()
    aname = cat["label_atom_id"].as_array()
    elem = cat["type_symbol"].as_array()
    ins = cat["pdbx_PDB_ins_code"].as_array()
    alt = cat["label_alt_id"].as_array()
    model = cat["pdbx_PDB_model_num"].as_array()

    assert set(model.tolist()) == {"1"}
    assert set(ins.tolist()) == {"?"}
    assert set(alt.tolist()) == {"."}
    assert "H" not in set(elem.tolist())
    # Altloc deduplicated: exactly 4 CA atoms in chain A
    assert int(np.sum((lasym == "A") & (aname == "CA"))) == 4
    # Missing-loop jump preserved via authoritative token_map: [10, 11, 12, 16]
    assert sorted({int(x) for x in lseq[lasym == "A"].tolist()}) == [10, 11, 12, 16]
    # Modified polymer SEP stays HETATM with polymer seq_id=12
    assert set(grp[(lasym == "A") & (lseq == "12")].tolist()) == {"HETATM"}
    # Ligand ATP and solvent HOH stay HETATM with label_seq_id='.'
    assert set(grp[lasym == "B"].tolist()) == {"HETATM"}
    assert set(lseq[lasym == "B"].tolist()) == {"."}

    # Reference CIF mode (no token_map): shifts first residue to 1, keeps insertion monotonic & gap width!
    sanitize_cif(src, ref_dst, "example_01", token_map=None, rot=None, trans=None, strip_hydrogens=True)
    rcf = pdbx.CIFFile.read(str(ref_dst))
    rcat = rcf.block["atom_site"]
    rlasym = rcat["label_asym_id"].as_array()
    rlseq = rcat["label_seq_id"].as_array()
    # Original polymer residues: 10, 11, 12A, 16 -> offset=9 -> [1, 2, 3, 7]
    assert sorted({int(x) for x in rlseq[rlasym == "A"].tolist()}) == [1, 2, 3, 7]


def test_sanitize_cif_insertion_same_number_preserves_downstream_gap(tmp_path: Path) -> None:
    src = tmp_path / "ins.cif"
    dst = tmp_path / "ins_clean.cif"
    lines = [
        "data_INS",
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
        "ATOM 1 C CA . ALA H 1 50 ? 0 0 0 1 80 50 ALA H CA 1",
        "ATOM 2 C CA . GLY H 1 51 ? 3 0 0 1 80 51 GLY H CA 1",
        "ATOM 3 C CA . SER H 1 51 A 6 0 0 1 80 51 SER H CA 1",
        "ATOM 4 C CA . VAL H 1 52 ? 9 0 0 1 80 52 VAL H CA 1",
        "ATOM 5 C CA . LEU H 1 60 ? 12 0 0 1 80 60 LEU H CA 1",
    ]
    src.write_text("\n".join(lines) + "\n", encoding="utf-8")
    sanitize_cif(src, dst, "example_01", token_map=None)
    cat = pdbx.CIFFile.read(str(dst)).block["atom_site"]
    seq_ids = [int(x) for x in cat["label_seq_id"].as_array().tolist()]
    # 50->1, 51->2, 51A->3 (offset bumped), 52->4, 60->12 (gap of 7 missing residues intact: 12-4=8)
    assert seq_ids == [1, 2, 3, 4, 12]


def test_prepare_sanitized_workspace_se3_invariance_and_rejections(tmp_path: Path) -> None:
    src = tmp_path / "b0_src.cif"
    ref = tmp_path / "ref_src.cif"
    ca, cb, token_map, spec = _write_dirty_complex_cif(src)
    _write_dirty_complex_cif(ref)
    x0, di0 = _make_di0_x0(ca, cb)

    # Reject arbitrary extra key in x0_arrays
    with pytest.raises(ValueError, match="Unexpected keys"):
        prepare_sanitized_workspace(
            tmp_path / "ws_extra_x0",
            target_spec=spec,
            instruction="test",
            baseline_cif=src,
            x0_arrays={**x0, "gt_secret": np.zeros((len(token_map),), dtype=np.float32)},
            di0_arrays=di0,
            token_map=token_map,
        )

    # Reject arbitrary extra key in di0_arrays
    with pytest.raises(ValueError, match="Unexpected keys"):
        prepare_sanitized_workspace(
            tmp_path / "ws_extra_di0",
            target_spec=spec,
            instruction="test",
            baseline_cif=src,
            x0_arrays=x0,
            di0_arrays={**di0, "hidden": np.zeros((1,), dtype=np.float32)},
            token_map=token_map,
        )

    # Reject missing bin_edges / bin_centers (never invent defaults!)
    with pytest.raises(ValueError, match="no default bins"):
        prepare_sanitized_workspace(
            tmp_path / "ws_nobins",
            target_spec=spec,
            instruction="test",
            baseline_cif=src,
            x0_arrays=x0,
            di0_arrays={k: v for k, v in di0.items() if k not in ("bin_edges", "bin_centers")},
            token_map=token_map,
        )

    # Reject pre-existing symlink inside workspace
    ws_sym = tmp_path / "ws_sym"
    ws_sym.mkdir()
    (ws_sym / "evil_link").symlink_to(src)
    with pytest.raises(ValueError, match="Symlink forbidden"):
        prepare_sanitized_workspace(
            ws_sym,
            target_spec=spec,
            instruction="test",
            baseline_cif=src,
            x0_arrays=x0,
            di0_arrays=di0,
            token_map=token_map,
        )

    # Valid sanitized workspace with independent reference SE(3)
    ws = tmp_path / "ws_ok"
    meta = prepare_sanitized_workspace(
        ws,
        target_spec=spec,
        instruction="Steer the complex.",
        baseline_cif=src,
        x0_arrays=x0,
        di0_arrays=di0,
        token_map=token_map,
        reference_cifs=(ref,),
        se3_randomize=True,
        se3_seed=99,
    )
    assert_no_symlinks(ws)
    assert (ws / ".git").exists()
    assert meta["sanitizer_version"] == SANITIZER_VERSION
    assert meta["example_files"] == ["examples/example_01.cif"]

    task = json.loads((ws / "task.json").read_text(encoding="utf-8"))
    assert set(task.keys()) == {"case_id", "length", "chains", "token_map_summary", "instruction", "example_files"}
    assert "9XYZ" not in json.dumps(task)
    assert "target_id" not in task

    with np.load(ws / "x0.npz") as z_x0:
        assert set(z_x0.files) == {"coords_ca", "coords_cb", "plddt", "valid_mask"}
        ca_rot = z_x0["coords_ca"]
    with np.load(ws / "di0.npz") as z_di0:
        assert set(z_di0.files) == {"expected_dist", "entropy_norm", "p_contact_8a", "bin_edges", "bin_centers"}

    d0 = np.linalg.norm(ca[:, None, :] - ca[None, :, :], axis=-1)
    d1 = np.linalg.norm(ca_rot[:, None, :] - ca_rot[None, :, :], axis=-1)
    assert float(np.max(np.abs(d0 - d1))) < 1e-4

    # CIF-NPZ agreement
    cat = pdbx.CIFFile.read(str(ws / "b0.cif")).block["atom_site"]
    cif_ca = np.column_stack([
        cat["Cartn_x"].as_array(np.float32),
        cat["Cartn_y"].as_array(np.float32),
        cat["Cartn_z"].as_array(np.float32),
    ])[(cat["label_asym_id"].as_array() == "A") & (cat["label_atom_id"].as_array() == "CA")]
    assert float(np.max(np.abs(cif_ca - ca_rot[:4]))) < 1e-3

    # Independent SE(3) for reference CIF
    rcat = pdbx.CIFFile.read(str(ws / "examples" / "example_01.cif")).block["atom_site"]
    ref_ca = np.column_stack([
        rcat["Cartn_x"].as_array(np.float32),
        rcat["Cartn_y"].as_array(np.float32),
        rcat["Cartn_z"].as_array(np.float32),
    ])[(rcat["label_asym_id"].as_array() == "A") & (rcat["label_atom_id"].as_array() == "CA")]
    assert float(np.max(np.abs(ref_ca - ca_rot[:4]))) > 0.1


def test_cache_digest_invalidates_on_every_input_change(tmp_path: Path) -> None:
    ref1 = tmp_path / "r1.cif"
    ref1.write_text("data_A\n", encoding="utf-8")
    spec = TargetSpec(target_id="t1", chains=(ChainSpec(chain_id="A", sequence="ACDE"),))
    base = compute_cache_digest(
        spec, seed=1, backbone="boltz2", backbone_version="2.0",
        prompt_template_hash="h1", instruction="inst A", reference_cifs=(ref1,),
        backend="codex", model="m1", effort="medium", se3_randomize=True,
    )
    assert base != compute_cache_digest(
        spec, seed=2, backbone="boltz2", backbone_version="2.0",
        prompt_template_hash="h1", instruction="inst A", reference_cifs=(ref1,),
        backend="codex", model="m1", effort="medium", se3_randomize=True,
    )
    assert base != compute_cache_digest(
        spec, seed=1, backbone="boltz2", backbone_version="2.0",
        prompt_template_hash="h2", instruction="inst A", reference_cifs=(ref1,),
        backend="codex", model="m1", effort="medium", se3_randomize=True,
    )
    assert base != compute_cache_digest(
        spec, seed=1, backbone="boltz2", backbone_version="2.0",
        prompt_template_hash="h1", instruction="inst B", reference_cifs=(ref1,),
        backend="codex", model="m1", effort="medium", se3_randomize=True,
    )
    assert base != compute_cache_digest(
        spec, seed=1, backbone="boltz2", backbone_version="2.0",
        prompt_template_hash="h1", instruction="inst A", reference_cifs=(ref1,),
        backend="codex", model="m1", effort="high", se3_randomize=True,
    )
    ref1.write_text("data_B\n", encoding="utf-8")
    assert base != compute_cache_digest(
        spec, seed=1, backbone="boltz2", backbone_version="2.0",
        prompt_template_hash="h1", instruction="inst A", reference_cifs=(ref1,),
        backend="codex", model="m1", effort="medium", se3_randomize=True,
    )


def test_prompt_identity_warnings_and_generic_reference_note() -> None:
    warns = scan_prompt_identity_warnings(
        "Fold target 9XYZ using /some/path/input.cif.",
        target_id="9XYZ_kinase",
        forbidden_tokens=("secret_name",),
    )
    assert any("9XYZ" in w for w in warns)
    assert any("input.cif" in w for w in warns)

    note = render_user_instruction("Switch to active.", ("examples/example_01.cif",))
    assert "GPCR" not in note
    assert "examples/example_01.cif" in note
    custom = render_user_instruction(
        "Switch to active.",
        ("examples/example_01.cif", "examples/example_02.cif"),
        reference_note="Ref poses: {listed} ({n}).",
    )
    assert custom.endswith("Ref poses: `examples/example_01.cif` and `examples/example_02.cif` (2).")
    p = build_initial_prompt("case_x", 4, [{"chain_label": "A", "entity_type": "protein", "n_tokens": 4, "slice": [0, 4], "sequence": "ACDE"}], "Act.")
    assert "case_x" in p


# ---------------------------------------------------------------------------
# Backend configs, CLI bwrap smoke checks, and stateless API SDK tests
# ---------------------------------------------------------------------------

def test_backend_configs_and_factory(tmp_path: Path) -> None:
    real_home = tmp_path / "real_home"
    (real_home / ".codex").mkdir(parents=True)
    (real_home / ".codex" / "auth.json").write_text('{"tok":"x"}', encoding="utf-8")
    (real_home / ".gemini" / "antigravity-cli").mkdir(parents=True)
    (real_home / ".gemini" / "antigravity-cli" / "antigravity-oauth-token").write_text("tok", encoding="utf-8")
    (real_home / ".gemini" / "config" / "rules").mkdir(parents=True)
    (real_home / ".gemini" / "config" / "rules" / "host.md").write_text("LEAK", encoding="utf-8")
    (real_home / ".claude").mkdir(parents=True)
    (real_home / ".claude" / ".credentials.json").write_text('{"tok":"c"}', encoding="utf-8")

    ws = tmp_path / "ws"
    ws.mkdir()

    codex = CodexBackend(model="m-codex", reasoning_effort="medium", real_home=real_home)
    c_args = codex.build_cli_args()
    assert "--skip-git-repo-check" in c_args
    assert "--ignore-rules" in c_args
    assert 'shell_environment_policy.inherit="core"' in c_args
    assert "features.multi_agent_v2=false" in c_args
    assert not any("features.multi_agent=" in a for a in c_args)
    assert not any('inherit="all"' in a for a in c_args)
    r_args = codex.build_cli_args(session_id="sid-1")
    assert r_args[:2] == ["exec", "resume"] and "sid-1" in r_args
    # Verify sibling codex-* helpers and bundled codex-resources/bwrap are mounted read-only.
    fake_release = tmp_path / "codex_release"
    fake_bin = fake_release / "bin"
    fake_res = fake_release / "codex-resources"
    fake_bin.mkdir(parents=True)
    fake_res.mkdir(parents=True)
    for fname in ("codex", "codex-code-mode-host", "codex-exec-server"):
        fp = fake_bin / fname
        fp.write_text("#!/bin/sh\n", encoding="utf-8")
        fp.chmod(0o755)
    fb = fake_res / "bwrap"
    fb.write_text("#!/bin/sh\n", encoding="utf-8")
    fb.chmod(0o755)
    (fake_bin / "unrelated_secret").write_text("nope", encoding="utf-8")
    codex_sib = CodexBackend(model="m-codex", cli_bin=fake_bin / "codex", py_exe=PY_EXE, real_home=real_home)
    sib_cmd = codex_sib.build_bwrap_cmd(cwd=ws, iso_home=tmp_path / "iso")
    assert "/opt/cli/codex-code-mode-host" in sib_cmd
    assert "/opt/cli/codex-exec-server" in sib_cmd
    assert "/opt/codex-resources/bwrap" in sib_cmd
    assert "/opt/cli/unrelated_secret" not in sib_cmd
    assert ISO_HOME_MOUNT in sib_cmd
    c_home = codex._get_isolated_home(ws)
    assert (c_home / ".codex" / "auth.json").is_file()
    assert (c_home / ".codex" / "auth.json").stat().st_mode & 0o777 == 0o600
    assert 'inherit="all"' not in (c_home / ".codex" / "config.toml").read_text(encoding="utf-8")
    assert "multi_agent_v2 = false" in (c_home / ".codex" / "config.toml").read_text(encoding="utf-8")
    codex.close()
    codex_sib.close()

    agy = AgyBackend(model="m-agy", cli_bin="agy", effort="medium", real_home=real_home)
    assert agy.profile == "antigravity-cli"
    a_args = agy.build_cli_args("hi")
    assert "--no-server" in a_args and "--app_data_dir=antigravity-cli" in a_args
    assert "--sandbox" in a_args and "--disable-slash-commands" in a_args
    assert "--effort" in a_args and "medium" in a_args
    agy_suffixed = AgyBackend(model="test-model-medium", cli_bin="agy", effort="low", real_home=real_home)
    assert "--effort" not in agy_suffixed.build_cli_args("hi")
    a_home = agy._get_isolated_home(ws)
    assert (a_home / ".gemini" / "antigravity-cli" / "antigravity-oauth-token").stat().st_mode & 0o777 == 0o600
    assert list((a_home / ".gemini" / "config" / "rules").iterdir()) == []
    assert json.loads((a_home / ".gemini" / "config" / "mcp_config.json").read_text()) == {"mcpServers": {}}
    agy.close()

    claude = ClaudeBackend(model="m-cl", effort="high", real_home=real_home)
    cl_args = claude.build_cli_args("hi", use_bare=True)
    assert "--bare" in cl_args and "--strict-mcp-config" in cl_args and "--setting-sources" in cl_args
    cl_home = claude._get_isolated_home(ws, copy_oauth=True)
    assert (cl_home / ".claude" / ".credentials.json").stat().st_mode & 0o777 == 0o600
    claude.close()

    assert isinstance(make_backend("api", "gpt-test", api_provider="openai"), APIBackend)
    with pytest.raises(ValueError):
        make_backend("unknown_backend")


def test_api_backend_stateless_multiturn_and_bwrap_repl(tmp_path: Path) -> None:
    calls: list[dict[str, Any]] = []

    class FakeCompletions:
        def create(self, **kwargs: Any) -> Any:
            calls.append(kwargs)
            n = len(calls)
            if n == 1:
                txt = (
                    "```python\n"
                    "import json\n"
                    "with open('edit.json', 'w') as fh:\n"
                    "    json.dump({'clauses': [], 'free_residues': []}, fh)\n"
                    "print('WROTE_NOOP')\n"
                    "```"
                )
            else:
                txt = "Verified.\nDONE"
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=txt))],
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
            )

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    bk = APIBackend("openai", "fake-model", py_exe=PY_EXE, client=fake_client)

    src = tmp_path / "b0.cif"
    ca, cb, token_map, spec = _write_dirty_complex_cif(src)
    x0, di0 = _make_di0_x0(ca, cb)
    ws = tmp_path / "ws"
    out = tmp_path / "out"
    meta = prepare_sanitized_workspace(
        ws, target_spec=spec, instruction="Check.", baseline_cif=src,
        x0_arrays=x0, di0_arrays=di0, token_map=token_map, se3_randomize=False,
    )
    res = run_agent_loop(ws, meta, bk, out_dir=out, py_exe=PY_EXE, max_turns=3)
    assert res["status"] == "VALID"
    assert res["ok"] is True
    assert res["is_noop"] is True
    assert res["turns"] == 2
    assert len(calls) == 2
    assert calls[0]["store"] is False
    # Full stateless client-side history passed on turn 2
    assert len(calls[1]["messages"]) == 3
    assert "WROTE_NOOP" in calls[1]["messages"][2]["content"]
    assert res["usage_total"] == {"input_tokens": 20, "output_tokens": 10}


def test_runner_never_promotes_last_clean_on_failed_turn(tmp_path: Path) -> None:
    src = tmp_path / "b0.cif"
    ca, cb, token_map, spec = _write_dirty_complex_cif(src)
    x0, di0 = _make_di0_x0(ca, cb)
    ws = tmp_path / "ws"
    out = tmp_path / "out"
    out.mkdir()
    (out / "edit.json").write_text('{"clauses": [], "free_residues": []}', encoding="utf-8")
    meta = prepare_sanitized_workspace(
        ws, target_spec=spec, instruction="Check.", baseline_cif=src,
        x0_arrays=x0, di0_arrays=di0, token_map=token_map, se3_randomize=False,
    )

    class FailingSecondTurnBackend:
        backend_id = "mock"
        model = "mock-model"
        effort = "low"
        native_tools = True
        cumulative_usage = False

        def __init__(self) -> None:
            self.n = 0

        def step(self, prompt: str, *, cwd: Path, session_id: str | None = None, timeout_s: int = 300, py_bin_dir: Path | None = None) -> dict[str, Any]:
            self.n += 1
            if self.n == 1:
                (cwd / "edit.json").write_text('{"clauses": [], "free_residues": []}', encoding="utf-8")
                return {
                    "ok": True,
                    "text": "Saved draft, verifying next turn.",
                    "session_id": "s1",
                    "usage": {"input_tokens": 5, "output_tokens": 3},
                    "duration_s": 0.1,
                    "zero_tool_ok": True,
                    "error": "",
                }
            return {
                "ok": False,
                "text": "",
                "session_id": "s1",
                "usage": {},
                "duration_s": 0.1,
                "zero_tool_ok": True,
                "error": "simulated crash",
            }

        def release_workspace(self, cwd: Path) -> None:
            return None

        def close(self) -> None:
            return None

    res = run_agent_loop(ws, meta, FailingSecondTurnBackend(), out_dir=out, py_exe=PY_EXE, max_turns=3)
    assert res["status"] == "FAILED"
    assert res["ok"] is False
    assert res["edit_json_path"] is None
    assert not (out / "edit.json").exists()
    assert not (ws / "edit.json").exists()

    audit_p = write_audit_json(out, preflight={"passed": True}, records=[res], se3_randomize=False, cache_digest="dig")
    audit = json.loads(audit_p.read_text(encoding="utf-8"))
    assert audit["status"] == "FAILED"
    assert audit["preflight_verified"] is True
    assert audit["sanitizer_version"] == SANITIZER_VERSION
    assert audit["cache_digest"] == "dig"
    assert audit["leak_arm_count"] == 0


def test_read_regular_file_nofollow_rejects_symlink_hardlink_and_fifo(tmp_path: Path) -> None:
    reg = tmp_path / "good.json"
    reg.write_text('{"ok": true}', encoding="utf-8")
    assert read_regular_file_nofollow(tmp_path, "good.json") == b'{"ok": true}'

    sym = tmp_path / "sym.json"
    sym.symlink_to(reg)
    with pytest.raises(OSError):
        read_regular_file_nofollow(tmp_path, "sym.json")

    hl_src = tmp_path / "hl_a.json"
    hl_dst = tmp_path / "hl_b.json"
    hl_src.write_text("x", encoding="utf-8")
    os.link(hl_src, hl_dst)
    with pytest.raises(ValueError, match="hardlinked"):
        read_regular_file_nofollow(tmp_path, "hl_a.json")

    fifo = tmp_path / "pipe.json"
    os.mkfifo(fifo)
    with pytest.raises(ValueError, match="non-regular"):
        read_regular_file_nofollow(tmp_path, "pipe.json")

    sym_dir = tmp_path / "sym_dir"
    sym_dir.symlink_to(tmp_path)
    with pytest.raises(OSError):
        read_regular_file_nofollow(sym_dir, "good.json")


def test_workspace_rejects_non_empty_and_symlink_root_and_enforces_nan_invalid(tmp_path: Path) -> None:
    src = tmp_path / "b0.cif"
    ca, cb, token_map, spec = _write_dirty_complex_cif(src)
    x0, di0 = _make_di0_x0(ca, cb)

    non_empty = tmp_path / "ws_nonempty"
    non_empty.mkdir()
    (non_empty / "leftover.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="must be empty"):
        prepare_sanitized_workspace(
            non_empty, target_spec=spec, instruction="t", baseline_cif=src,
            x0_arrays=x0, di0_arrays=di0, token_map=token_map,
        )

    real_ws = tmp_path / "real_ws"
    real_ws.mkdir()
    sym_ws = tmp_path / "sym_ws"
    sym_ws.symlink_to(real_ws)
    with pytest.raises(RuntimeError, match="symlink"):
        prepare_sanitized_workspace(
            sym_ws, target_spec=spec, instruction="t", baseline_cif=src,
            x0_arrays=x0, di0_arrays=di0, token_map=token_map,
        )
    with pytest.raises(RuntimeError, match="symlink"):
        build_bwrap_python_cmd(PY_EXE, sym_ws, ["-c", "print(1)"])

    # Invalid mask rows must be NaN before and after SE(3).
    x0_inv = {k: np.array(v, copy=True) for k, v in x0.items()}
    x0_inv["valid_mask"][0] = False
    x0_inv["coords_ca"][0] = np.array([123.0, 456.0, 789.0], dtype=np.float32)
    x0_inv["coords_cb"][0] = np.array([111.0, 222.0, 333.0], dtype=np.float32)
    ws_nan = tmp_path / "ws_nan"
    prepare_sanitized_workspace(
        ws_nan, target_spec=spec, instruction="t", baseline_cif=src,
        x0_arrays=x0_inv, di0_arrays=di0, token_map=token_map, se3_randomize=True, se3_seed=5,
    )
    with np.load(ws_nan / "x0.npz") as z:
        assert np.all(np.isnan(z["coords_ca"][0]))
        assert np.all(np.isnan(z["coords_cb"][0]))
        assert np.all(np.isfinite(z["coords_ca"][1:]))


def test_coherent_per_residue_altloc_and_over_26_chains(tmp_path: Path) -> None:
    src = tmp_path / "alt.cif"
    dst = tmp_path / "alt_clean.cif"
    # CA lists A then B; CB lists B then A (reversed!). Must keep A for BOTH CA and CB.
    lines = [
        "data_ALT",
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
        "ATOM 1 N N . ALA A 1 1 ? 0.0 0.0 0.0 1.0 90 1 ALA A N 1",
        "ATOM 2 C CA A ALA A 1 1 ? 1.0 0.0 0.0 0.5 90 1 ALA A CA 1",
        "ATOM 3 C CA B ALA A 1 1 ? 9.0 0.0 0.0 0.5 90 1 ALA A CA 1",
        "ATOM 4 C CB B ALA A 1 1 ? 9.0 1.5 0.0 0.5 90 1 ALA A CB 1",
        "ATOM 5 C CB A ALA A 1 1 ? 1.0 1.5 0.0 0.5 90 1 ALA A CB 1",
    ]
    src.write_text("\n".join(lines) + "\n", encoding="utf-8")
    sanitize_cif(src, dst, "case_alt")
    cat = pdbx.CIFFile.read(str(dst)).block["atom_site"]
    aname = cat["label_atom_id"].as_array().tolist()
    cx = cat["Cartn_x"].as_array(np.float32).tolist()
    by_atom = dict(zip(aname, cx))
    assert by_atom["CA"] == pytest.approx(1.0)
    assert by_atom["CB"] == pytest.approx(1.0)

    labels = [_canonical_chain_label(i) for i in range(60)]
    assert len(set(labels)) == 60
    assert labels[0] == "A" and labels[25] == "Z" and labels[26] == "AA" and labels[52] == "BA"


def test_stage_chained_digests() -> None:
    spec = TargetSpec(target_id="t1", chains=(ChainSpec(chain_id="A", sequence="ACDE"),))
    b1 = compute_baseline_digest(spec, seed=1, backbone="boltz2", checkpoint_fingerprint="sha_a", num_recycles=0, num_samples=5)
    b2 = compute_baseline_digest(spec, seed=1, backbone="boltz2", checkpoint_fingerprint="sha_b", num_recycles=0, num_samples=5)
    assert b1 != b2
    a1 = compute_agent_digest(
        baseline_digest=b1, baseline_file_sha256s={"b0": "x"}, prompt_template_hash="p",
        instruction="hi", reference_note="rn", backend="codex", model="m", effort="low", max_agent_turns=6,
    )
    a2 = compute_agent_digest(
        baseline_digest=b2, baseline_file_sha256s={"b0": "x"}, prompt_template_hash="p",
        instruction="hi", reference_note="rn", backend="codex", model="m", effort="low", max_agent_turns=6,
    )
    assert a1 != a2
    s1 = compute_steer_digest(
        baseline_digest=b1, agent_digest=a1, edit_json_sha256="e1",
        num_recycles=0, num_samples=5, num_sampling_steps=200, tto_cfg={"rank": 8, "lr": 0.03},
    )
    s2 = compute_steer_digest(
        baseline_digest=b1, agent_digest=a1, edit_json_sha256="e2",
        num_recycles=0, num_samples=5, num_sampling_steps=200, tto_cfg={"rank": 8, "lr": 0.03},
    )
    assert s1 != s2


def test_runner_rejects_failed_final_tool_event_and_audit_fails_on_bad_trace(tmp_path: Path) -> None:
    src = tmp_path / "b0.cif"
    ca, cb, token_map, spec = _write_dirty_complex_cif(src)
    x0, di0 = _make_di0_x0(ca, cb)
    ws = tmp_path / "ws"
    out = tmp_path / "out"
    meta = prepare_sanitized_workspace(
        ws, target_spec=spec, instruction="Check.", baseline_cif=src,
        x0_arrays=x0, di0_arrays=di0, token_map=token_map, se3_randomize=False,
    )

    class FailingToolBackend:
        backend_id = "mock"
        model = "m"
        effort = "low"
        native_tools = True
        cumulative_usage = False

        def step(self, prompt: str, *, cwd: Path, session_id: str | None = None, timeout_s: int = 300, py_bin_dir: Path | None = None) -> dict[str, Any]:
            (cwd / "edit.json").write_text('{"clauses": [], "free_residues": []}', encoding="utf-8")
            return {
                "ok": True,
                "text": "DONE",
                "session_id": "s1",
                "usage": {"input_tokens": 1, "output_tokens": 1},
                "duration_s": 0.1,
                "zero_tool_ok": True,
                "error": "",
                "tool_events": [{"command": "python fail.py", "exit_code": 1, "status": "completed", "output_preview": "err"}],
            }

        def release_workspace(self, cwd: Path) -> None:
            return None

        def close(self) -> None:
            return None

    res = run_agent_loop(ws, meta, FailingToolBackend(), out_dir=out, py_exe=PY_EXE, max_turns=1)
    assert res["status"] == "FAILED"
    assert res["ok"] is False
    assert res["edit_json_path"] is None

    # Malformed trace must fail audit.py cleanly.
    bad_trace = out / "trace.jsonl"
    bad_trace.write_text("{not-json\n", encoding="utf-8")
    audit_p = write_audit_json(
        out, preflight={"passed": False}, records=[{"ok": True, "trace_path": "trace.jsonl", "zero_tool_verified": True}],
        se3_randomize=False,
    )
    audit = json.loads(audit_p.read_text(encoding="utf-8"))
    assert audit["status"] == "FAILED"
    assert audit["preflight_verified"] is False
    assert audit["anonymized"] is False
    assert "malformed JSONL" in audit["audit_error"]

    # tool_events scanning catches leaked URL/canary inside command output.
    leaked_trace = out / "leaked.jsonl"
    leaked_trace.write_text(
        json.dumps({"turn": 1, "tool_events": [{"command": "curl https://example.com", "output_preview": "CANARY_ZZ"}]}) + "\n",
        encoding="utf-8",
    )
    hits, err = validate_and_scan_trace(leaked_trace, canaries=("CANARY_ZZ",))
    assert err is None
    assert len(hits) == 2


def test_verify_edit_json_noop_and_schema(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    L = 4
    edges = np.linspace(2.0, 22.0, 65, dtype=np.float32)
    centers = (0.5 * (edges[:-1] + edges[1:])).astype(np.float32)
    np.savez_compressed(
        ws / "di0.npz",
        expected_dist=np.zeros((L, L), dtype=np.float32),
        entropy_norm=np.zeros((L, L), dtype=np.float32),
        p_contact_8a=np.zeros((L, L), dtype=np.float32),
        bin_edges=edges,
        bin_centers=centers,
    )
    cids = np.array([0, 0, 1, 1], dtype=np.int32)
    (ws / "edit.json").write_text('{"clauses": [], "free_residues": []}', encoding="utf-8")
    st, rep, clean = verify_edit_json(ws, cids)
    assert st == "VALID" and rep["n_clauses"] == 0 and clean == {"clauses": [], "free_residues": []}

    lw = [0.0] * 64
    lw[0] = -5.0
    (ws / "edit.json").write_text(
        json.dumps({"clauses": [{"op": "pair", "anchor": 0, "partners": [2], "log_w": lw}], "free_residues": [1]}),
        encoding="utf-8",
    )
    st, rep, clean = verify_edit_json(ws, cids)
    assert st == "VALID" and rep["n_pair"] == 1 and rep["mask_inter_frac"] == 1.0


def test_scan_text_leaks_detects_canaries_urls_and_imports() -> None:
    hits = scan_text_leaks(
        "import socket\nhttps://example.com\nCANARY_123456\n",
        forbidden_ids=("9XYZ",),
        canaries=("CANARY_123456",),
    )
    cats = {h["category"] for h in hits}
    assert "net_import" in cats
    assert "url" in cats
    assert any(c.startswith("canary:") for c in cats)


@pytest.mark.skipif(not HAS_BWRAP, reason="bwrap not installed")
def test_bwrap_symlinked_venv_keeps_home_empty_and_strips_pyvenv_paths(tmp_path: Path) -> None:
    """Regression test for uv/venv interpreters whose resolved base lives under /home."""
    fake_venv = tmp_path / "sym_venv"
    (fake_venv / "bin").mkdir(parents=True)
    site_pkgs = fake_venv / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    site_pkgs.mkdir(parents=True)
    (site_pkgs / "tf_venv_marker.py").write_text("MARKER = 'from_venv'\n", encoding="utf-8")
    (fake_venv / "bin" / "python").symlink_to(PY_EXE.resolve())
    (fake_venv / "pyvenv.cfg").write_text(
        f"home = /home/fake_user/.local/share/uv/python/bin\n"
        f"include-system-site-packages = false\n"
        f"version = {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}\n"
        f"executable = /home/fake_user/.local/share/uv/python/bin/python3\n"
        f"command = /home/fake_user/bin/python -m venv /tmp/sym_venv\n",
        encoding="utf-8",
    )

    ws = tmp_path / "ws"
    ws.mkdir()
    probe = (
        "import json, os, sys, tf_venv_marker\n"
        "cfg = open('/opt/py/pyvenv.cfg', encoding='utf-8').read()\n"
        "print(json.dumps({\n"
        "  'marker': tf_venv_marker.MARKER,\n"
        "  'prefix': sys.prefix,\n"
        "  'home_empty': os.listdir('/home') == [],\n"
        "  'cfg_has_host_home': '/home/' in cfg,\n"
        "  'cfg_home_py_base': 'home = /opt/py_base/' in cfg or 'home = /usr/bin' in cfg,\n"
        "}))\n"
    )
    stage = tmp_path / "sup_stage"
    cmd = build_bwrap_python_cmd(fake_venv / "bin" / "python", ws, ["-c", probe], staging_dir=stage)
    # Supervisor pyvenv.cfg must live outside agent-writable ws/_tmp.
    assert (stage / "pyvenv.cfg").is_file()
    assert not any("pyvenv" in p.name for p in (ws / "_tmp").glob("*"))
    # Ensure no mount destination re-exposes any host /home/... subpath inside the container.
    mount_dsts = [
        cmd[i + 2] for i, tok in enumerate(cmd[:-2]) if tok in ("--ro-bind", "--bind")
    ]
    assert not any(dst.startswith("/home/") for dst in mount_dsts)
    proc = run_in_process_group(cmd, env=build_python_sandbox_env(), timeout_s=15.0)
    assert proc.returncode == 0, proc.stderr[-400:]
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    assert data == {
        "marker": "from_venv",
        "prefix": "/opt/py",
        "home_empty": True,
        "cfg_has_host_home": False,
        "cfg_home_py_base": True,
    }


@pytest.mark.skipif(not HAS_BWRAP, reason="bwrap not installed")
@pytest.mark.parametrize("cli_name", ["codex", "agy", "claude"])
def test_real_cli_binaries_execute_version_in_bwrap(tmp_path: Path, cli_name: str) -> None:
    found = shutil.which(cli_name)
    if not found:
        pytest.skip(f"{cli_name} not installed")
    ws = tmp_path / f"ws_{cli_name}"
    iso = tmp_path / f"iso_{cli_name}"
    ws.mkdir()
    iso.mkdir()
    cmd = build_bwrap_cli_cmd(Path(found), PY_EXE, iso, ws, ["--version"], cli_mount_name=cli_name)
    proc = run_in_process_group(cmd, cwd=ws, env=build_cli_sandbox_env(), timeout_s=20.0)
    assert proc.returncode == 0, f"{cli_name} failed: {proc.stderr[-300:]}"
    assert (proc.stdout or proc.stderr).strip()
