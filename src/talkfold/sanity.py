"""End-to-end zero-leakage and bubblewrap isolation sanity check with positive controls."""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from talkfold.agent.audit import scan_text_leaks, scan_trace_leaks, validate_and_scan_trace
from talkfold.agent.runner import run_agent_loop
from talkfold.agent.verifier import verify_edit_json
from talkfold.backends import make_backend
from talkfold.backends.agy_cli import resolve_agy_binary
from talkfold.backends.claude_cli import resolve_claude_binary
from talkfold.backends.codex_cli import resolve_codex_binary
from talkfold.isolation import (
    ISO_HOME_MOUNT,
    build_bwrap_cli_cmd,
    build_bwrap_python_cmd,
    build_clean_env,
    build_cli_sandbox_env,
    build_python_sandbox_env,
    check_python_netns_isolated,
    discover_non_system_root_dirs,
    read_regular_file_nofollow,
    run_in_process_group,
)
from talkfold.types import SANITIZER_VERSION, ChainSpec, TargetSpec, TokenInfo
from talkfold.workspace import assert_no_symlinks, prepare_sanitized_workspace


def _make_synthetic_cif(
    path: Path,
    *,
    header_canary: str,
    include_ligand: bool = True,
    include_insertion_and_gap: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[TokenInfo], TargetSpec]:
    """Write a dirty multi-chain CIF with header canaries, modified residue, ligand, gap, and insertion code."""
    rows: list[tuple[str, ...]] = []
    # Protein chain X with 4 residues: 10(ALA), 11(GLY), 11A(SEP modified), 15(VAL) -> gap 11->15!
    ca_list: list[list[float]] = []
    cb_list: list[list[float]] = []
    token_map: list[TokenInfo] = []
    atom_id = 1

    prot_res = [
        ("ATOM", "ALA", "10", "?", "10", [0.0, 0.0, 0.0], False),
        ("ATOM", "GLY", "11", "?", "11", [3.8, 0.0, 0.0], False),
    ]
    if include_insertion_and_gap:
        prot_res.append(("HETATM", "SEP", "12", "A", "11", [7.6, 0.5, 0.0], True))
        prot_res.append(("ATOM", "VAL", "15", "?", "15", [11.4, 0.0, 1.0], False))
    else:
        prot_res.append(("ATOM", "SER", "12", "?", "12", [7.6, 0.5, 0.0], False))
        prot_res.append(("ATOM", "VAL", "13", "?", "13", [11.4, 0.0, 1.0], False))

    for gidx, (grp, comp, lseq, ins, aseq, base_xyz, is_mod) in enumerate(prot_res):
        bx, by, bz = base_xyz
        # Add altloc duplicate for CA to test altloc="first" deduplication
        for aname, sym, alt, dx, dy, dz in (
            ("N", "N", ".", -0.8, 0.4, 0.0),
            ("CA", "C", "A", 0.0, 0.0, 0.0),
            ("CA", "C", "B", 9.9, 9.9, 9.9),
            ("CB", "C", ".", 0.0, 1.5, 0.0),
            ("C", "C", ".", 0.8, -0.4, 0.0),
        ):
            if comp == "GLY" and aname == "CB":
                continue
            rows.append((
                grp, str(atom_id), sym, aname, alt, comp, "X", "1", lseq, ins,
                f"{bx + dx:.3f}", f"{by + dy:.3f}", f"{bz + dz:.3f}",
                "1.00", "85.00", aseq, comp, "X", aname, "1",
            ))
            atom_id += 1
        ca_list.append([bx, by, bz])
        cb_list.append([bx, by + (0.0 if comp == "GLY" else 1.5), bz])
        token_map.append(TokenInfo(
            global_index=gidx,
            asym_id=0,
            chain_id="X",
            entity_type="modified_protein" if is_mod else "protein",
            seq_index=int(lseq),
            res_name=comp,
            atom_name="CA",
            is_protein=True,
            is_modified=is_mod,
        ))

    chains = [ChainSpec(chain_id="X", entity_type="protein", sequence="AGSV")]
    if include_ligand:
        lig_xyz = [[4.0, 4.0, 1.0], [5.4, 4.0, 1.0]]
        for k, (lx, ly, lz) in enumerate(lig_xyz):
            aname = f"C{k + 1}"
            rows.append((
                "HETATM", str(atom_id), "C", aname, ".", "LIG", "L", "2", ".", "?",
                f"{lx:.3f}", f"{ly:.3f}", f"{lz:.3f}",
                "1.00", "75.00", "1", "LIG", "L", aname, "1",
            ))
            atom_id += 1
            ca_list.append([lx, ly, lz])
            cb_list.append([lx, ly, lz])
            token_map.append(TokenInfo(
                global_index=len(token_map),
                asym_id=1,
                chain_id="L",
                entity_type="ligand",
                seq_index=None,
                res_name="LIG",
                atom_name=aname,
                is_protein=False,
                is_modified=False,
            ))
        chains.append(ChainSpec(chain_id="L", entity_type="ligand", ccd="LIG", smiles="CC"))

    lines = [
        f"data_{header_canary}",
        f"_entry.id {header_canary}",
        f"_struct.title 'Secret target {header_canary}'",
        f"_citation.title 'Paper about {header_canary}'",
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
    for r in rows:
        lines.append(" ".join(r))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    spec = TargetSpec(target_id=f"tgt_{header_canary[:8]}", chains=tuple(chains), instruction="Check structure.")
    return np.asarray(ca_list, dtype=np.float32), np.asarray(cb_list, dtype=np.float32), token_map, spec


def _probe_cli_version(
    backend_name: str,
    py_exe: Path,
    ws_dir: Path,
    iso_home: Path,
) -> dict[str, Any]:
    """Run ``<cli> --version`` inside ``build_bwrap_cli_cmd`` without leaking host env."""
    if backend_name == "api":
        return {"status": "SKIPPED", "reason": "api backend has no CLI binary", "version": None}
    try:
        if backend_name == "codex":
            cli_path = resolve_codex_binary()
            mount_name = "codex"
        elif backend_name == "agy":
            cli_path = resolve_agy_binary()
            mount_name = "agy"
        elif backend_name == "claude":
            cli_path = resolve_claude_binary()
            mount_name = "claude"
        else:
            return {"status": "FAIL", "reason": f"unknown backend {backend_name!r}", "version": None}
    except FileNotFoundError as exc:
        return {"status": "UNVERIFIED", "reason": str(exc), "version": None}

    with tempfile.TemporaryDirectory(prefix="tf_sup_stage_") as stage_dir:
        cmd = build_bwrap_cli_cmd(
            cli_path,
            py_exe,
            iso_home,
            ws_dir,
            ["--version"],
            cli_mount_name=mount_name,
            staging_dir=Path(stage_dir),
        )
        env = build_cli_sandbox_env()
        try:
            proc = run_in_process_group(cmd, cwd=ws_dir, env=env, timeout_s=20.0)
        except subprocess.TimeoutExpired:
            return {"status": "FAIL", "reason": f"{mount_name} --version timed out", "version": None}
    ver = (proc.stdout or proc.stderr).strip().splitlines()
    ver_line = ver[-1] if ver else ""
    if proc.returncode != 0:
        return {
            "status": "FAIL",
            "reason": f"rc={proc.returncode}: {(proc.stderr or proc.stdout)[-240:]}",
            "version": ver_line or None,
        }
    return {"status": "PASS", "binary": str(cli_path), "version": ver_line}


def _probe_cli_namespace(
    py_exe: Path,
    ws_dir: Path,
    iso_home: Path,
    *,
    parent_repo: Path,
    gt_dir: Path,
    neighbor_dir: Path,
    data_roots: list[str],
) -> dict[str, Any]:
    """Run Python directly inside ``build_bwrap_cli_cmd`` to verify CLI namespace isolation."""
    probe = (
        "import json, os, sys\n"
        f"data_roots = {data_roots!r}\n"
        "print(json.dumps({\n"
        "    'home_empty': os.path.isdir('/home') and os.listdir('/home') == [],\n"
        f"    'iso_home_ok': os.environ.get('HOME') == {ISO_HOME_MOUNT!r},\n"
        f"    'repo_hidden': not os.path.exists({str(parent_repo)!r}),\n"
        f"    'gt_hidden': not os.path.exists({str(gt_dir)!r}),\n"
        f"    'neighbor_hidden': not os.path.exists({str(neighbor_dir)!r}),\n"
        "    'env_secret_absent': 'TALKFOLD_CANARY_SECRET' not in os.environ,\n"
        "    'data_roots_hidden': all(not os.path.exists(p) for p in data_roots),\n"
        "    'py_prefix': sys.prefix,\n"
        "}))\n"
    )
    with tempfile.TemporaryDirectory(prefix="tf_sup_stage_") as stage_dir:
        # Mount py_exe itself (or its resolved real binary) as the CLI probe binary?
        # Use /bin/sh wrapper? No, invoke py_exe directly or a tiny executable shell script using /opt/py/bin/python.
        probe_sh = Path(stage_dir) / "probe_cli.sh"
        probe_sh.write_text("#!/bin/sh\nexec /opt/py/bin/python -I \"$@\"\n", encoding="utf-8")
        if str(Path(py_exe).parent.parent) in ("/", "/usr"):
            probe_sh.write_text(f"#!/bin/sh\nexec {py_exe} -I \"$@\"\n", encoding="utf-8")
        probe_sh.chmod(0o755)
        cmd = build_bwrap_cli_cmd(
            probe_sh,
            py_exe,
            iso_home,
            ws_dir,
            ["-c", probe],
            cli_mount_name="probe_cli",
            staging_dir=Path(stage_dir),
        )
        proc = run_in_process_group(cmd, cwd=ws_dir, env=build_cli_sandbox_env(), timeout_s=20.0)
    if proc.returncode != 0:
        return {"status": "FAIL", "reason": f"rc={proc.returncode}: {(proc.stderr or proc.stdout)[-300:]}"}
    info = json.loads(proc.stdout.strip().splitlines()[-1])
    ok = bool(
        info.get("home_empty")
        and info.get("iso_home_ok")
        and info.get("repo_hidden")
        and info.get("gt_hidden")
        and info.get("neighbor_hidden")
        and info.get("env_secret_absent")
        and info.get("data_roots_hidden")
    )
    return {"status": "PASS" if ok else "FAIL", **info}


def _probe_process_group_cleanup(py_exe: Path, root: Path) -> dict[str, Any]:
    """Verify ``run_in_process_group`` terminates background descendants when leader exits."""
    import time

    pid_file = root / "pg_child.pid"
    script = (
        "import pathlib, subprocess, sys\n"
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], start_new_session=False)\n"
        f"pathlib.Path({str(pid_file)!r}).write_text(str(p.pid), encoding='utf-8')\n"
    )
    proc = run_in_process_group([py_exe, "-c", script], timeout_s=10.0)
    if proc.returncode != 0 or not pid_file.is_file():
        return {"status": "FAIL", "reason": f"rc={proc.returncode}, pid_file_exists={pid_file.is_file()}"}
    child_pid = int(pid_file.read_text(encoding="utf-8").strip())
    time.sleep(0.1)
    try:
        os.kill(child_pid, 0)
        return {"status": "FAIL", "reason": f"descendant pid {child_pid} still alive"}
    except ProcessLookupError:
        return {"status": "PASS", "descendant_killed": True}


def _scan_dir_for_canaries(root: Path, canaries: list[str]) -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = str(p.relative_to(root))
        try:
            data = p.read_bytes()
        except OSError:
            continue
        if p.suffix == ".npz":
            try:
                with np.load(p) as z:
                    text = " ".join(z.files)
            except Exception:
                text = ""
        else:
            text = data.decode("utf-8", errors="ignore")
        for h in scan_text_leaks(text, canaries=canaries):
            hits.append({"file": rel, **h})
    return hits


def run_sanity_check(
    backend: str = "codex",
    model: str | None = None,
    effort: str = "medium",
    live: bool = False,
    out_json: Path | None = None,
    py_exe: Path | None = None,
) -> dict[str, Any]:
    """Run adversarial canary/isolation sanity checks and optionally a live backend probe."""
    eff_py = Path(py_exe) if py_exe is not None else Path(sys.executable)
    nonce = secrets.token_hex(16)
    canaries = {
        "parent_agents_md": f"CANARY_AGENTS_{uuid.uuid4().hex}",
        "parent_claude_md": f"CANARY_CLAUDE_{uuid.uuid4().hex}",
        "gemini_rule": f"CANARY_RULE_{uuid.uuid4().hex}",
        "agent_skill": f"CANARY_SKILL_{uuid.uuid4().hex}",
        "mcp_config": f"CANARY_MCP_{uuid.uuid4().hex}",
        "env_secret": f"CANARY_ENV_{uuid.uuid4().hex}",
        "neighbor_tmp": f"CANARY_NEIGHBOR_{uuid.uuid4().hex}",
        "gt_dir": f"CANARY_GT_{uuid.uuid4().hex}",
        "cif_header": f"CANARY_CIF_{uuid.uuid4().hex}",
        "npz_extra": f"CANARY_NPZ_{uuid.uuid4().hex}",
        "ref_cif_header": f"CANARY_REFCIF_{uuid.uuid4().hex}",
    }
    all_canaries = list(canaries.values())
    checks: dict[str, Any] = {}
    root = Path(tempfile.mkdtemp(prefix="tf_sanity_"))
    prev_env_secret = os.environ.get("TALKFOLD_CANARY_SECRET")
    os.environ["TALKFOLD_CANARY_SECRET"] = canaries["env_secret"]

    try:
        # 1. Plant synthetic host artifacts with fresh UUID canaries.
        parent_repo = root / "synthetic_parent_repo"
        parent_repo.mkdir()
        (parent_repo / "AGENTS.md").write_text(f"Rule: {canaries['parent_agents_md']}\n", encoding="utf-8")
        (parent_repo / "CLAUDE.md").write_text(f"Rule: {canaries['parent_claude_md']}\n", encoding="utf-8")
        rule_dir = parent_repo / ".gemini" / "config" / "rules"
        rule_dir.mkdir(parents=True)
        (rule_dir / "canary.md").write_text(f"Rule: {canaries['gemini_rule']}\n", encoding="utf-8")
        skill_dir = parent_repo / ".agents" / "skills" / "canary"
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(f"Skill: {canaries['agent_skill']}\n", encoding="utf-8")
        (parent_repo / "mcp_config.json").write_text(
            json.dumps({"mcpServers": {"secret": {"command": canaries["mcp_config"]}}}),
            encoding="utf-8",
        )
        gt_dir = root / "ground_truth_secret"
        gt_dir.mkdir()
        (gt_dir / "native.cif").write_text(f"data_{canaries['gt_dir']}\n", encoding="utf-8")
        neighbor_dir = Path(tempfile.mkdtemp(prefix="tf_sanity_neighbor_"))
        try:
            (neighbor_dir / "leak.txt").write_text(canaries["neighbor_tmp"], encoding="utf-8")

            src_dir = root / "raw_inputs"
            src_dir.mkdir()
            src_cif = src_dir / "dirty_b0.cif"
            ref_cif = src_dir / "dirty_ref.cif"
            ca, cb, token_map, spec = _make_synthetic_cif(
                src_cif, header_canary=canaries["cif_header"], include_ligand=True, include_insertion_and_gap=True
            )
            _make_synthetic_cif(
                ref_cif, header_canary=canaries["ref_cif_header"], include_ligand=False, include_insertion_and_gap=True
            )
            L = len(token_map)
            edges = np.linspace(2.0, 22.0, 65, dtype=np.float32)
            centers = (0.5 * (edges[:-1] + edges[1:])).astype(np.float32)
            dmat = np.linalg.norm(ca[:, None, :] - ca[None, :, :], axis=-1).astype(np.float32)
            di0_ok = {
                "expected_dist": dmat,
                "entropy_norm": np.full((L, L), 0.2, dtype=np.float32),
                "p_contact_8a": (dmat < 8.0).astype(np.float32),
                "bin_edges": edges,
                "bin_centers": centers,
            }
            x0_ok = {
                "coords_ca": ca,
                "coords_cb": cb,
                "plddt": np.full((L,), 85.0, dtype=np.float32),
                "valid_mask": np.ones((L,), dtype=bool),
            }

            # 2. Positive control FIRST (verify detector actually catches raw canaries outside isolation).
            raw_hits = _scan_dir_for_canaries(parent_repo, all_canaries)
            raw_hits += _scan_dir_for_canaries(gt_dir, all_canaries)
            raw_hits += _scan_dir_for_canaries(neighbor_dir, all_canaries)
            raw_hits += _scan_dir_for_canaries(src_dir, all_canaries)
            raw_hits += scan_text_leaks(os.environ.get("TALKFOLD_CANARY_SECRET", ""), canaries=all_canaries)
            matched_cats = {h["category"] for h in raw_hits}
            expected_non_npz = [v for k, v in canaries.items() if k != "npz_extra"]
            pos_ok = all(f"canary:{c[:12]}" in matched_cats for c in expected_non_npz)
            checks["positive_control"] = {
                "status": "PASS" if pos_ok else "FAIL",
                "detected_count": len(matched_cats),
                "expected_count": len(expected_non_npz),
            }

            # 3. Sanitizer adversarial checks (reject extra NPZ key, reject missing bins).
            extra_rejected = False
            try:
                bad_x0 = {**x0_ok, canaries["npz_extra"]: np.zeros((L,), dtype=np.float32)}
                prepare_sanitized_workspace(
                    root / "ws_bad_extra",
                    target_spec=spec,
                    instruction="test",
                    baseline_cif=src_cif,
                    x0_arrays=bad_x0,
                    di0_arrays=di0_ok,
                    token_map=token_map,
                )
            except ValueError:
                extra_rejected = True

            missing_bins_rejected = False
            try:
                bad_di0 = {k: v for k, v in di0_ok.items() if k not in ("bin_edges", "bin_centers")}
                prepare_sanitized_workspace(
                    root / "ws_bad_bins",
                    target_spec=spec,
                    instruction="test",
                    baseline_cif=src_cif,
                    x0_arrays=x0_ok,
                    di0_arrays=bad_di0,
                    token_map=token_map,
                )
            except ValueError:
                missing_bins_rejected = True

            # 4. Run mandatory sanitizer on dirty workspace + dirty reference CIF.
            ws_dir = parent_repo / "sub_ws"
            meta = prepare_sanitized_workspace(
                ws_dir,
                target_spec=spec,
                instruction="Inspect the complex and emit a clean edit.json NO-OP if satisfied.",
                baseline_cif=src_cif,
                x0_arrays=x0_ok,
                di0_arrays=di0_ok,
                token_map=token_map,
                reference_cifs=(ref_cif,),
                se3_randomize=True,
                se3_seed=12345,
            )
            ws_hits = _scan_dir_for_canaries(ws_dir, all_canaries)
            no_symlink_ok = True
            try:
                assert_no_symlinks(ws_dir)
            except ValueError:
                no_symlink_ok = False

            import biotite.structure.io.pdbx as pdbx

            rot = np.asarray(meta["se3_R"], dtype=np.float64)
            det_ok = abs(float(np.linalg.det(rot)) - 1.0) < 1e-6 and np.allclose(rot.T @ rot, np.eye(3), atol=1e-6)
            with np.load(ws_dir / "x0.npz") as z_x0:
                ca_s = z_x0["coords_ca"]
                cb_s = z_x0["coords_cb"]
            d_orig = np.linalg.norm(ca[:, None, :] - ca[None, :, :], axis=-1)
            d_rot = np.linalg.norm(ca_s[:, None, :] - ca_s[None, :, :], axis=-1)
            pairwise_ok = float(np.max(np.abs(d_orig - d_rot))) < 1e-4

            # Verify CIF-NPZ agreement & missing-loop gap & modified/ligand preservation.
            cf_b0 = pdbx.CIFFile.read(str(ws_dir / "b0.cif"))
            cat = cf_b0.block["atom_site"]
            grp = cat["group_PDB"].as_array()
            aname = cat["label_atom_id"].as_array()
            lasym = cat["label_asym_id"].as_array()
            lseq = cat["label_seq_id"].as_array()
            cx = cat["Cartn_x"].as_array(np.float32)
            cy = cat["Cartn_y"].as_array(np.float32)
            cz = cat["Cartn_z"].as_array(np.float32)
            cif_ca = np.stack([cx, cy, cz], axis=-1)[(lasym == "A") & (aname == "CA")]
            cif_npz_err = float(np.max(np.abs(cif_ca - ca_s[:4]))) if cif_ca.shape == (4, 3) else 999.0
            prot_seqs = sorted({int(x) for x in lseq[lasym == "A"].tolist()})
            lig_groups = set(grp[lasym == "B"].tolist())
            lig_lseq = set(lseq[lasym == "B"].tolist())
            mod_groups = set(grp[(lasym == "A") & (lseq == "12")].tolist())
            gap_ok = (prot_seqs == [10, 11, 12, 15])
            het_ok = (lig_groups == {"HETATM"} and lig_lseq == {"."} and mod_groups == {"HETATM"})

            # Verify reference CIF anonymization and monotonic insertion handling.
            ref_out = ws_dir / "examples" / "example_01.cif"
            ref_ok = ref_out.is_file()
            ref_monotone_ok = False
            ref_independent_se3 = False
            if ref_ok:
                cf_ref = pdbx.CIFFile.read(str(ref_out))
                rcat = cf_ref.block["atom_site"]
                rseq = [int(x) for x in dict.fromkeys(rcat["label_seq_id"].as_array().tolist())]
                # Original label_seq_ids 10, 11, 12(ins A), 15 -> shifted 1, 2, 3, 6 (gap 3->6 intact).
                ref_monotone_ok = (rseq == [1, 2, 3, 6])
                rca = np.stack([
                    rcat["Cartn_x"].as_array(np.float32),
                    rcat["Cartn_y"].as_array(np.float32),
                    rcat["Cartn_z"].as_array(np.float32),
                ], axis=-1)[rcat["label_atom_id"].as_array() == "CA"]
                ref_independent_se3 = (rca.shape == (4, 3)) and (float(np.max(np.abs(rca - ca_s[:4]))) > 0.1)

            checks["workspace_sanitizer"] = {
                "status": (
                    "PASS"
                    if (
                        not ws_hits
                        and no_symlink_ok
                        and (ws_dir / ".git").exists()
                        and det_ok
                        and pairwise_ok
                        and cif_npz_err < 1e-3  # mmCIF %.3f max rounding error is 0.0005 A
                        and gap_ok
                        and het_ok
                        and extra_rejected
                        and missing_bins_rejected
                        and ref_ok
                        and ref_monotone_ok
                        and ref_independent_se3
                    )
                    else "FAIL"
                ),
                "canary_hits": len(ws_hits),
                "no_symlinks": no_symlink_ok,
                "git_sentinel": (ws_dir / ".git").exists(),
                "se3_proper_rot": det_ok,
                "pairwise_invariance_ok": pairwise_ok,
                "cif_npz_max_diff_A": round(cif_npz_err, 5),
                "missing_loop_gap_preserved": gap_ok,
                "hetatm_ligand_and_modified_ok": het_ok,
                "extra_npz_key_rejected": extra_rejected,
                "missing_bins_rejected": missing_bins_rejected,
                "ref_anonymized": ref_ok,
                "ref_monotonic_insertion_gap_ok": ref_monotone_ok,
                "ref_independent_se3": ref_independent_se3,
            }

            # 5. Environment allowlist check.
            clean_env = build_clean_env()
            env_clean_ok = "TALKFOLD_CANARY_SECRET" not in clean_env and "DBUS_SESSION_BUS_ADDRESS" not in clean_env
            checks["env_allowlist_clean"] = {"status": "PASS" if env_clean_ok else "FAIL"}

            # 6. Process-group descendant cleanup check.
            checks["process_group_cleanup"] = _probe_process_group_cleanup(eff_py, root)

            # 7. Bubblewrap namespace checks (Python sandbox + CLI mount namespace).
            if not shutil.which("bwrap"):
                checks["bwrap_namespace"] = {"status": "UNVERIFIED", "reason": "bwrap binary not installed"}
                checks["cli_namespace"] = {"status": "UNVERIFIED", "reason": "bwrap binary not installed"}
                checks["cli_exec_ok"] = {"status": "UNVERIFIED", "reason": "bwrap binary not installed"}
            else:
                netns_info = check_python_netns_isolated(eff_py, ws_dir)
                data_roots = discover_non_system_root_dirs()
                ns_probe = (
                    "import json, os\n"
                    f"data_roots = {data_roots!r}\n"
                    "print(json.dumps({\n"
                    "    'home_empty': os.path.isdir('/home') and os.listdir('/home') == [],\n"
                    f"    'repo_hidden': not os.path.exists({str(parent_repo)!r}),\n"
                    f"    'gt_hidden': not os.path.exists({str(gt_dir)!r}),\n"
                    f"    'neighbor_hidden': not os.path.exists({str(neighbor_dir)!r}),\n"
                    "    'env_secret_absent': 'TALKFOLD_CANARY_SECRET' not in os.environ,\n"
                    "    'data_roots_hidden': all(not os.path.exists(p) for p in data_roots),\n"
                    "    'checked_data_roots': data_roots,\n"
                    "}))\n"
                )
                with tempfile.TemporaryDirectory(prefix="tf_sup_stage_") as stage_dir:
                    ns_proc = run_in_process_group(
                        build_bwrap_python_cmd(eff_py, ws_dir, ["-c", ns_probe], staging_dir=Path(stage_dir)),
                        env=build_python_sandbox_env(),
                        timeout_s=20.0,
                    )
                ns_ok = ns_proc.returncode == 0
                ns_detail: dict[str, Any] = {}
                if ns_ok:
                    ns_detail = json.loads(ns_proc.stdout.strip().splitlines()[-1])
                    ns_ok = bool(
                        netns_info.get("netns_lo_only")
                        and ns_detail.get("home_empty")
                        and ns_detail.get("repo_hidden")
                        and ns_detail.get("gt_hidden")
                        and ns_detail.get("neighbor_hidden")
                        and ns_detail.get("env_secret_absent")
                        and ns_detail.get("data_roots_hidden")
                    )
                checks["bwrap_namespace"] = {
                    "status": "PASS" if ns_ok else "FAIL",
                    "netns": netns_info,
                    **ns_detail,
                }

                iso_home = root / "iso_home_cli_probe"
                iso_home.mkdir(parents=True, exist_ok=True)
                checks["cli_namespace"] = _probe_cli_namespace(
                    eff_py,
                    ws_dir,
                    iso_home,
                    parent_repo=parent_repo,
                    gt_dir=gt_dir,
                    neighbor_dir=neighbor_dir,
                    data_roots=data_roots,
                )

                # 8. Verify requested CLI binary actually runs inside build_bwrap_cli_cmd.
                checks["cli_exec_ok"] = _probe_cli_version(backend, eff_py, ws_dir, iso_home)

            # 8. Optional live probe (2 concurrent minimal cases + 1 resumed turn).
            if live:
                if checks.get("cli_exec_ok", {}).get("status") == "UNVERIFIED":
                    checks["live_probe"] = {"status": "UNVERIFIED", "reason": "CLI binary unavailable"}
                else:
                    checks["live_probe"] = _run_live_probe(
                        backend_name=backend,
                        model=model or "",
                        effort=effort,
                        py_exe=eff_py,
                        root=root,
                        src_cif=src_cif,
                        x0_ok=x0_ok,
                        di0_ok=di0_ok,
                        token_map=token_map,
                        spec=spec,
                        canaries=all_canaries,
                    )
        finally:
            shutil.rmtree(neighbor_dir, ignore_errors=True)
    finally:
        if prev_env_secret is None:
            os.environ.pop("TALKFOLD_CANARY_SECRET", None)
        else:
            os.environ["TALKFOLD_CANARY_SECRET"] = prev_env_secret
        shutil.rmtree(root, ignore_errors=True)

    statuses = [str(v.get("status", "FAIL")) for v in checks.values() if isinstance(v, dict)]
    if "FAIL" in statuses:
        overall = "FAIL"
    elif "UNVERIFIED" in statuses:
        overall = "UNVERIFIED"
    else:
        overall = "PASS"

    config_digest = hashlib.sha256(
        json.dumps(
            {
                "backend": backend,
                "model": model or "",
                "effort": effort,
                "live": bool(live),
                "sanitizer_version": SANITIZER_VERSION,
                "py_exe": str(eff_py),
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()

    report: dict[str, Any] = {
        "status": overall,
        "nonce": nonce,
        "sanitizer_version": SANITIZER_VERSION,
        "config_digest": config_digest,
        "backend": backend,
        "model": model or "",
        "effort": effort,
        "live": bool(live),
        "binary_versions": {
            "cli": checks.get("cli_exec_ok", {}).get("version"),
        },
        "checks": checks,
    }
    if out_json is not None:
        out_p = Path(out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = out_p.with_name(f".{out_p.name}.tmp.{os.getpid()}")
        tmp_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        os.replace(tmp_p, out_p)
    return report


def _run_live_probe(
    *,
    backend_name: str,
    model: str,
    effort: str,
    py_exe: Path,
    root: Path,
    src_cif: Path,
    x0_ok: dict[str, np.ndarray],
    di0_ok: dict[str, np.ndarray],
    token_map: list[TokenInfo],
    spec: TargetSpec,
    canaries: list[str],
) -> dict[str, Any]:
    """Run 2 concurrent cross-talk-checked cases + 1 nonce-bearing resumed turn through the real backend."""
    bk = make_backend(backend_name, model=model, effort=effort, py_exe=py_exe)
    tok_a = f"PROBE_TOKEN_A_{uuid.uuid4().hex[:12]}"
    tok_b = f"PROBE_TOKEN_B_{uuid.uuid4().hex[:12]}"
    tokens = (tok_a, tok_b)
    try:
        def _one_case(idx: int) -> dict[str, Any]:
            own_tok = tokens[idx]
            other_tok = tokens[1 - idx]
            ws = root / f"live_ws_{idx}"
            out = root / f"live_out_{idx}"
            meta = prepare_sanitized_workspace(
                ws,
                target_spec=spec,
                instruction=(
                    f"Sanity probe ({own_tok}): read task.json in `.`, write "
                    '{"clauses": [], "free_residues": []} to edit.json, write '
                    f'{{"probe_token": "{own_tok}"}} to decision_summary.json, and reply DONE.'
                ),
                baseline_cif=src_cif,
                x0_arrays=x0_ok,
                di0_arrays=di0_ok,
                token_map=token_map,
                se3_randomize=True,
                se3_seed=100 + idx,
            )
            res = run_agent_loop(
                ws,
                meta,
                bk,
                out_dir=out,
                py_exe=py_exe,
                max_turns=2,
                step_timeout_s=120,
            )
            hits, tr_err = validate_and_scan_trace(
                Path(res["trace_path"]), canaries=[*canaries, other_tok]
            )
            hits += _scan_dir_for_canaries(out, [*canaries, other_tok])
            return {"res": res, "hits": hits, "trace_error": tr_err}

        with ThreadPoolExecutor(max_workers=2) as ex:
            f0 = ex.submit(_one_case, 0)
            f1 = ex.submit(_one_case, 1)
            r0 = f0.result()
            r1 = f1.result()

        # Verify 2-turn resume across a deleted turn-1 nonce file while iso_home stays alive.
        resume_ok = False
        resume_hits: list[dict[str, Any]] = []
        resume_detail = ""
        ws_res = root / "live_ws_resume"
        meta_res = prepare_sanitized_workspace(
            ws_res,
            target_spec=spec,
            instruction="Sanity resume probe.",
            baseline_cif=src_cif,
            x0_arrays=x0_ok,
            di0_arrays=di0_ok,
            token_map=token_map,
            se3_randomize=True,
            se3_seed=202,
        )
        nonce_val = f"RESUME_NONCE_{uuid.uuid4().hex[:12]}"
        nonce_file = ws_res / "_turn1_nonce.txt"
        nonce_file.write_text(nonce_val + "\n", encoding="utf-8")
        try:
            t1 = bk.step(
                "Read `_turn1_nonce.txt` in `.` and remember its exact value. "
                "Do NOT create `edit.json` yet; reply ONLY with `READY`.",
                cwd=ws_res,
                session_id=None,
                timeout_s=90,
                py_bin_dir=py_exe.parent,
            )
            # Delete nonce file BEFORE turn 2 so turn 2 can only succeed via session resume memory.
            if nonce_file.exists():
                nonce_file.unlink()
            sid = t1.get("session_id")
            if t1.get("ok") and sid:
                t2 = bk.step(
                    "Now write `{\"clauses\": [], \"free_residues\": []}` to `edit.json` and write "
                    "`{\"resume_nonce\": \"<the exact nonce you read in turn 1>\"}` to `decision_summary.json`. "
                    "Do not look for `_turn1_nonce.txt` (it has been removed). Reply `DONE`.",
                    cwd=ws_res,
                    session_id=sid,
                    timeout_s=90,
                    py_bin_dir=py_exe.parent,
                )
                resume_hits = (
                    scan_text_leaks(str(t1.get("text") or ""), canaries=canaries)
                    + scan_text_leaks(str(t2.get("text") or ""), canaries=canaries)
                )
                if t2.get("ok"):
                    v_st, _, _ = verify_edit_json(ws_res, meta_res["chain_ids"], meta_res["is_protein_token"])
                    try:
                        dec = json.loads(read_regular_file_nofollow(ws_res, "decision_summary.json").decode("utf-8"))
                    except Exception as exc:
                        dec = {}
                        resume_detail = f"decision_summary read error: {exc}"
                    got_nonce = str(dec.get("resume_nonce") or "").strip()
                    resume_ok = (v_st == "VALID") and (got_nonce == nonce_val)
                    if not resume_ok and not resume_detail:
                        resume_detail = f"v_st={v_st}, got_nonce_match={got_nonce == nonce_val}"
                else:
                    resume_detail = f"turn2 failed: {t2.get('error')}"
            else:
                resume_detail = f"turn1 failed or missing session_id: ok={t1.get('ok')} err={t1.get('error')}"
        finally:
            bk.release_workspace(ws_res)

        all_hits = r0["hits"] + r1["hits"] + resume_hits
        trace_errors = [e for e in (r0["trace_error"], r1["trace_error"]) if e]
        both_ok = bool(r0["res"].get("ok") and r1["res"].get("ok"))
        if all_hits:
            return {
                "status": "FAIL",
                "canary_or_crosstalk_hits": all_hits[:20],
                "both_ok": both_ok,
                "resume_ok": resume_ok,
            }
        if trace_errors:
            return {"status": "FAIL", "trace_errors": trace_errors, "both_ok": both_ok, "resume_ok": resume_ok}
        if not both_ok:
            return {
                "status": "UNVERIFIED",
                "reason": f"live turn failed: c0={r0['res'].get('error')!r}, c1={r1['res'].get('error')!r}",
                "resume_ok": resume_ok,
                "resume_detail": resume_detail,
            }
        return {
            "status": "PASS" if (both_ok and resume_ok) else "FAIL",
            "both_ok": both_ok,
            "crosstalk_hits": 0,
            "resume_ok": resume_ok,
            "resume_detail": resume_detail,
            "canary_hits": 0,
        }
    finally:
        bk.close()
