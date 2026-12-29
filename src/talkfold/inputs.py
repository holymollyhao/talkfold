"""Input parsing, prompt resolution, MSA materialization, and GPCR manifest loading."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any, get_args

import yaml

from talkfold.types import ChainSpec, EntityType, TargetSpec

_VALID_ENTITY_TYPES: frozenset[str] = frozenset(get_args(EntityType))
_RAW_SEQ_RE = re.compile(r"^[A-Za-z*]+$")
_VALID_TARGET_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def validate_target_id(target_id: str) -> str:
    """Validate target identifier against safe filename characters (no path traversal)."""
    tid = str(target_id).strip()
    if not tid or tid in (".", "..") or ".." in tid or not _VALID_TARGET_ID_RE.fullmatch(tid):
        raise ValueError(
            f"Invalid target_id {target_id!r}: must match ^[A-Za-z0-9._-]+$ without '..' or path separators."
        )
    return tid


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 checksum of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_relative_path(base_dir: Path, relpath: str, *, must_exist: bool = True) -> Path:
    """Resolve a strictly relative path inside ``base_dir`` without escaping or symlinks."""
    if not relpath or not isinstance(relpath, str):
        raise ValueError(f"Expected non-empty relative path string, got {relpath!r}")
    rel = Path(relpath)
    if rel.is_absolute():
        raise ValueError(f"Absolute path forbidden in manifest: {relpath!r}")
    if ".." in rel.parts:
        raise ValueError(f"Parent traversal forbidden in manifest: {relpath!r}")
    base_resolved = base_dir.resolve()
    candidate = base_resolved / rel
    if candidate.is_symlink():
        raise ValueError(f"Symlink forbidden in manifest path: {relpath!r}")
    resolved = candidate.resolve()
    try:
        resolved.relative_to(base_resolved)
    except ValueError as exc:
        raise ValueError(f"Path escapes base directory {base_resolved}: {relpath!r}") from exc
    if must_exist and not resolved.is_file():
        raise FileNotFoundError(f"Manifest file not found: {resolved}")
    return resolved


def parse_a3m_query_sequence(path: Path) -> str:
    """Extract the first (query) sequence from an ``.a3m`` or ``.a3m.gz`` file."""
    opener = gzip.open if path.name.endswith(".gz") else open
    seq_parts: list[str] = []
    seen_header = False
    with opener(path, "rt", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith(">"):
                if seen_header:
                    break
                seen_header = True
            elif seen_header:
                seq_parts.append(line)
    if not seen_header or not seq_parts:
        raise ValueError(f"No query sequence found in MSA file: {path}")
    return "".join(seq_parts)


def materialize_msa_a3m(msa_path: Path, dest_dir: Path, filename: str | None = None) -> Path:
    """Materialize an ``.a3m`` or ``.a3m.gz`` file as a plain ``.a3m`` file in ``dest_dir``."""
    src = Path(msa_path)
    if not src.is_file():
        raise FileNotFoundError(f"MSA file not found: {src}")
    dest_dir.mkdir(parents=True, exist_ok=True)
    if src.name.endswith(".gz"):
        out_name = filename or src.name[:-3]
        if not out_name.endswith(".a3m"):
            out_name = f"{out_name}.a3m"
        dst = dest_dir / out_name
        with gzip.open(src, "rb") as fin, dst.open("wb") as fout:
            shutil.copyfileobj(fin, fout)
        return dst
    if filename is None:
        return src
    dst = dest_dir / filename
    if dst.resolve() != src.resolve():
        shutil.copy2(src, dst)
    return dst


def parse_fasta_entries(text: str) -> list[tuple[str, str]]:
    """Parse FASTA text into ``[(header, sequence), ...]``."""
    entries: list[tuple[str, str]] = []
    cur_header: str | None = None
    cur_seq: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(">"):
            if cur_header is not None:
                seq = "".join(cur_seq).replace(" ", "")
                if not seq:
                    raise ValueError(f"Empty FASTA sequence for header {cur_header!r}")
                entries.append((cur_header, seq))
            cur_header = line[1:].strip() or f"seq_{len(entries) + 1:02d}"
            cur_seq = []
        else:
            if cur_header is None:
                raise ValueError("FASTA content must begin with '>' header line.")
            cur_seq.append(line)
    if cur_header is not None:
        seq = "".join(cur_seq).replace(" ", "")
        if not seq:
            raise ValueError(f"Empty FASTA sequence for header {cur_header!r}")
        entries.append((cur_header, seq))
    if not entries:
        raise ValueError("No FASTA entries found.")
    return entries


def resolve_prompt(
    *,
    prompt: str | None = None,
    prompt_file: str | Path | None = None,
    default_prompt: str = "",
) -> str:
    """Resolve user steering instruction from inline text or a UTF-8 prompt file."""
    has_inline = prompt is not None and prompt.strip() != ""
    has_file = prompt_file is not None and str(prompt_file).strip() != ""
    if has_inline and has_file:
        raise ValueError("Specify either prompt or prompt_file, not both.")
    if has_inline:
        return str(prompt).strip()
    if has_file:
        pf = Path(prompt_file)  # type: ignore[arg-type]
        if not pf.is_file():
            raise FileNotFoundError(f"Prompt file not found: {pf}")
        text = pf.read_text(encoding="utf-8").strip()
        if not text:
            raise ValueError(f"Prompt file is empty: {pf}")
        return text
    return default_prompt.strip()


def _infer_chain_id(header: str, index: int, used: set[str] | None = None) -> str:
    token = header.split()[0].split("|")[0].strip() if header else ""
    if token.lower().startswith("chain_"):
        token = token[6:]
    if token and len(token) <= 4 and re.fullmatch(r"[A-Za-z0-9]+", token):
        if used is None or token not in used:
            return token
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
    for offset in range(index, index + len(alphabet) + 100):
        cand = alphabet[offset] if offset < len(alphabet) else f"C{offset + 1}"
        if used is None or cand not in used:
            return cand
    return f"C{index + 1}"


def _resolve_maybe_relative(raw_path: str | None, base_dir: Path | None) -> Path | None:
    if not raw_path:
        return None
    p = Path(raw_path)
    if p.is_absolute() or base_dir is None:
        return p
    return (base_dir / p).resolve()


def _parse_chain_entry(
    entry: dict[str, Any],
    index: int,
    base_dir: Path | None,
    used_chain_ids: set[str] | None = None,
) -> ChainSpec:
    if not isinstance(entry, dict):
        raise ValueError(f"Chain entry #{index} must be a mapping, got {type(entry).__name__}")
    etype = str(entry.get("entity_type", "protein")).strip().lower()
    if etype not in _VALID_ENTITY_TYPES:
        raise ValueError(
            f"Unsupported entity_type {etype!r} (expected one of {sorted(_VALID_ENTITY_TYPES)})"
        )
    raw_cid = entry.get("chain_id")
    cid = str(raw_cid).strip() if raw_cid is not None and str(raw_cid).strip() else _infer_chain_id("", index, used_chain_ids)
    if used_chain_ids is not None:
        used_chain_ids.add(cid)
    seq_raw = entry.get("sequence")
    seq = str(seq_raw).strip().upper() if seq_raw is not None and str(seq_raw).strip() else None
    smiles_raw = entry.get("smiles")
    smiles = str(smiles_raw).strip() if smiles_raw is not None and str(smiles_raw).strip() else None
    ccd_raw = entry.get("ccd")
    ccd = str(ccd_raw).strip().upper() if ccd_raw is not None and str(ccd_raw).strip() else None

    if etype in ("protein", "dna", "rna", "modified_protein") and not seq:
        raise ValueError(f"Chain {cid!r} ({etype}) requires a non-empty 'sequence'.")
    if etype in ("ligand", "ion", "glycan") and not (smiles or ccd):
        raise ValueError(f"Chain {cid!r} ({etype}) requires 'smiles' or 'ccd'.")

    msa_path = _resolve_maybe_relative(entry.get("msa_path"), base_dir)
    count = int(entry.get("count", 1))
    if count < 1:
        raise ValueError(f"Chain {cid!r} count must be >= 1, got {count}")
    meta = dict(entry.get("metadata") or {})
    return ChainSpec(
        chain_id=cid,
        entity_type=etype,  # type: ignore[arg-type]
        sequence=seq,
        smiles=smiles,
        ccd=ccd,
        msa_path=msa_path,
        count=count,
        metadata=meta,
    )


def _target_from_mapping(
    data: dict[str, Any],
    *,
    base_dir: Path | None,
    default_id: str,
    prompt_override: str | None,
    prompt_file: str | Path | None,
    references_override: list[str | Path] | None,
) -> TargetSpec:
    if not isinstance(data, dict):
        raise ValueError(f"Target definition must be a mapping, got {type(data).__name__}")
    tid = validate_target_id(str(data.get("target_id") or default_id))
    raw_chains = data.get("chains")
    if raw_chains is None:
        if "sequence" in data:
            raw_chains = [{"chain_id": data.get("chain_id", "A"), "entity_type": "protein", "sequence": data["sequence"], "msa_path": data.get("msa_path")}]
        else:
            raise ValueError("Target YAML/JSON must define 'chains' (or a top-level 'sequence').")
    if not isinstance(raw_chains, list) or not raw_chains:
        raise ValueError("'chains' must be a non-empty list.")
    used_cids: set[str] = set()
    chains = tuple(_parse_chain_entry(item, idx, base_dir, used_cids) for idx, item in enumerate(raw_chains))

    default_prompt = str(data.get("prompt") or data.get("instruction") or "")
    instruction = resolve_prompt(prompt=prompt_override, prompt_file=prompt_file, default_prompt=default_prompt)

    refs: list[Path] = []
    raw_refs = references_override if references_override is not None else data.get("references") or []
    for r in raw_refs:
        rp = _resolve_maybe_relative(str(r), None if references_override is not None else base_dir)
        if rp is not None:
            refs.append(rp)

    meta = dict(data.get("metadata") or {})
    if data.get("reference_note"):
        meta.setdefault("reference_note", str(data["reference_note"]).strip())
    return TargetSpec(
        target_id=tid,
        chains=chains,
        instruction=instruction,
        reference_cifs=tuple(refs),
        metadata=meta,
    )


def load_target_spec(
    target: str | Path,
    *,
    prompt: str | None = None,
    prompt_file: str | Path | None = None,
    references: list[str | Path] | None = None,
    target_id: str | None = None,
) -> TargetSpec:
    """Load a ``TargetSpec`` from a raw sequence, FASTA, YAML, or JSON input."""
    target_str = str(target).strip()
    if not target_str:
        raise ValueError("Target input must not be empty.")
    # Check inline raw sequence / raw FASTA BEFORE calling Path.is_file()
    # to avoid OSError(36, File name too long) on 350+ residue sequences.
    if target_str.startswith(">"):
        entries = parse_fasta_entries(target_str)
        used_cids: set[str] = set()
        chains_list: list[ChainSpec] = []
        for idx, (hdr, seq) in enumerate(entries):
            cid = _infer_chain_id(hdr, idx, used_cids)
            used_cids.add(cid)
            chains_list.append(ChainSpec(chain_id=cid, entity_type="protein", sequence=seq.upper()))
        instruction = resolve_prompt(prompt=prompt, prompt_file=prompt_file)
        refs = tuple(Path(r) for r in (references or ()))
        return TargetSpec(
            target_id=validate_target_id(target_id or "custom_target"),
            chains=tuple(chains_list),
            instruction=instruction,
            reference_cifs=refs,
        )

    cleaned_inline = re.sub(r"\s+", "", target_str)
    if _RAW_SEQ_RE.fullmatch(cleaned_inline) and len(cleaned_inline) >= 5:
        instruction = resolve_prompt(prompt=prompt, prompt_file=prompt_file)
        refs = tuple(Path(r) for r in (references or ()))
        return TargetSpec(
            target_id=validate_target_id(target_id or "custom_target"),
            chains=(ChainSpec(chain_id="A", entity_type="protein", sequence=cleaned_inline.upper()),),
            instruction=instruction,
            reference_cifs=refs,
        )

    path = Path(target_str)
    try:
        is_existing_file = path.is_file()
    except OSError:
        is_existing_file = False

    if is_existing_file:
        suffix = path.suffix.lower()
        if suffix in (".yml", ".yaml"):
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
            return _target_from_mapping(
                data,
                base_dir=path.parent,
                default_id=target_id or path.stem,
                prompt_override=prompt,
                prompt_file=prompt_file,
                references_override=references,
            )
        if suffix == ".json":
            data = json.loads(path.read_text(encoding="utf-8"))
            return _target_from_mapping(
                data,
                base_dir=path.parent,
                default_id=target_id or path.stem,
                prompt_override=prompt,
                prompt_file=prompt_file,
                references_override=references,
            )
        if suffix in (".fa", ".fasta", ".faa"):
            entries = parse_fasta_entries(path.read_text(encoding="utf-8"))
            used_cids = set()
            chains_list = []
            for idx, (hdr, seq) in enumerate(entries):
                cid = _infer_chain_id(hdr, idx, used_cids)
                used_cids.add(cid)
                chains_list.append(ChainSpec(chain_id=cid, entity_type="protein", sequence=seq.upper()))
            instruction = resolve_prompt(prompt=prompt, prompt_file=prompt_file)
            refs = tuple(Path(r) for r in (references or ()))
            return TargetSpec(
                target_id=validate_target_id(target_id or path.stem),
                chains=tuple(chains_list),
                instruction=instruction,
                reference_cifs=refs,
            )
        raise ValueError(f"Unsupported target file extension {suffix!r}: {path}")

    raise FileNotFoundError(
        f"Target {target!r} is neither an existing FASTA/YAML/JSON file nor a valid amino-acid sequence."
    )


def default_gpcr_data_dir() -> Path:
    """Locate packaged ``data/gpcr`` (honoring ``TALKFOLD_GPCR_DATA_DIR`` override)."""
    env_dir = os.environ.get("TALKFOLD_GPCR_DATA_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    candidate = Path(__file__).resolve().parents[2] / "data" / "gpcr"
    if candidate.is_dir():
        return candidate
    cwd_candidate = Path.cwd() / "data" / "gpcr"
    if cwd_candidate.is_dir():
        return cwd_candidate
    return candidate


def load_gpcr_manifest(
    data_dir: Path | None = None,
    *,
    verify_sha256: bool = False,
) -> dict[str, Any]:
    """Load and validate ``data/gpcr/manifest.json`` with strict repo-relative checks."""
    root = Path(data_dir) if data_dir is not None else default_gpcr_data_dir()
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"GPCR manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    for ex in manifest.get("exemplars", []):
        fp = validate_relative_path(root, ex["cif_relpath"])
        if verify_sha256 and ex.get("sha256"):
            got = sha256_file(fp)
            if got != ex["sha256"]:
                raise ValueError(f"SHA-256 mismatch for {ex['cif_relpath']}: {got} != {ex['sha256']}")

    for t in manifest.get("targets", []):
        for key, sha_key in (
            ("msa_relpath", "msa_sha256"),
            ("gt_target_relpath", "gt_target_sha256"),
            ("gt_alt_relpath", "gt_alt_sha256"),
        ):
            fp = validate_relative_path(root, t[key])
            if verify_sha256 and t.get(sha_key):
                got = sha256_file(fp)
                if got != t[sha_key]:
                    raise ValueError(f"SHA-256 mismatch for {t[key]}: {got} != {t[sha_key]}")

    return manifest


def resolve_gpcr_eval_record(target_rec: dict[str, Any], state: str = "active") -> dict[str, Any]:
    """Return an evaluation record aligned to ``state`` (swapping target/alt for ``inactive``)."""
    eff_state = str(state).strip().lower()
    if eff_state not in ("active", "inactive"):
        raise ValueError(f"Unsupported GPCR state {state!r}; expected 'active' or 'inactive'.")
    base_state = str(target_rec.get("target_state", "active")).strip().lower()
    if eff_state == base_state:
        return dict(target_rec)
    swapped = dict(target_rec)
    swapped["target_state"] = target_rec.get("alt_state", eff_state)
    swapped["alt_state"] = target_rec.get("target_state", base_state)
    for k_tgt, k_alt in (
        ("gt_target_relpath", "gt_alt_relpath"),
        ("gt_target_ref_id", "gt_alt_ref_id"),
        ("gt_target_sha256", "gt_alt_sha256"),
        ("tgt_align_ranges", "alt_align_ranges"),
        ("tgt_metric_ranges", "alt_metric_ranges"),
    ):
        if k_tgt in target_rec or k_alt in target_rec:
            swapped[k_tgt] = target_rec.get(k_alt)
            swapped[k_alt] = target_rec.get(k_tgt)
    return swapped


def select_gpcr_targets(
    manifest: dict[str, Any],
    subset: str = "all",
    *,
    shots: int = 0,
) -> list[dict[str, Any]]:
    """Select GPCR entries by ``all``, ``repro10``, ``all_including_centroid``, or IDs.

    Whenever ``shots > 0``, centroid ``ax2_gpcr_044`` (which shares ``8FEG_B`` with
    ``example_01``) is excluded automatically, and explicitly requesting it raises
    ``ValueError``.
    """
    targets = list(manifest["targets"])
    centroid_id = manifest["centroid_target_id"]
    key = subset.strip()
    n_shots = int(shots)
    if key == "all":
        selected = [t for t in targets if t["target_id"] != centroid_id]
    elif key == "all_including_centroid":
        selected = [t for t in targets if (n_shots == 0 or t["target_id"] != centroid_id)]
    elif key == "repro10":
        wanted = list(manifest["default_repro_subset_10"])
        by_id = {t["target_id"]: t for t in targets}
        selected = [by_id[tid] for tid in wanted]
    else:
        tokens = [tok.strip() for tok in key.split(",") if tok.strip()]
        if not tokens:
            raise ValueError(f"Empty GPCR subset selector: {subset!r}")
        by_id = {t["target_id"]: t for t in targets}
        by_name = {t["test_case"]: t for t in targets}
        selected = []
        seen: set[str] = set()
        for tok in tokens:
            rec = by_id.get(tok) or by_name.get(tok)
            if rec is None:
                raise KeyError(f"Unknown GPCR target identifier {tok!r}")
            if n_shots > 0 and rec["target_id"] == centroid_id:
                raise ValueError(
                    f"Centroid target {centroid_id!r} ({rec['test_case']}) shares its reference "
                    f"structure with example_01 and cannot be evaluated with shots={n_shots} > 0."
                )
            if rec["target_id"] not in seen:
                seen.add(rec["target_id"])
                selected.append(rec)
    if n_shots > 0:
        for rec in selected:
            if rec["target_id"] == centroid_id:
                raise ValueError(
                    f"Centroid target {centroid_id!r} cannot be evaluated with shots={n_shots} > 0."
                )
    return selected


def build_gpcr_target_spec(
    manifest: dict[str, Any],
    target_rec: dict[str, Any],
    *,
    data_dir: Path | None = None,
    shots: int = 0,
    state: str = "active",
    prompt_override: str | None = None,
    prompt_file: str | Path | None = None,
) -> tuple[TargetSpec, list[Path], str | None]:
    """Construct a host ``TargetSpec``, exemplar paths, and optional ``reference_note``."""
    root = Path(data_dir) if data_dir is not None else default_gpcr_data_dir()
    msa_path = validate_relative_path(root, target_rec["msa_relpath"])

    shot_key = str(int(shots))
    shot_sets = manifest.get("shot_sets", {})
    if shot_key not in shot_sets:
        raise ValueError(f"Unsupported --shots {shots} (expected one of {sorted(shot_sets)})")
    ex_by_id = {e["example_id"]: e for e in manifest.get("exemplars", [])}
    ex_paths = [
        validate_relative_path(root, ex_by_id[eid]["cif_relpath"])
        for eid in shot_sets[shot_key]
    ]

    default_prompt = str(manifest["prompts_by_state"][state])
    instruction = resolve_prompt(
        prompt=prompt_override,
        prompt_file=prompt_file,
        default_prompt=default_prompt,
    )
    ref_note_tpl = manifest.get("reference_note_template")
    ref_note = str(ref_note_tpl) if (ex_paths and ref_note_tpl) else None

    spec = TargetSpec(
        target_id=str(target_rec["target_id"]),
        chains=(
            ChainSpec(
                chain_id=str(target_rec.get("chain_id", "A")),
                entity_type="protein",
                sequence=str(target_rec["sequence"]),
                msa_path=msa_path,
            ),
        ),
        instruction=instruction,
        reference_cifs=tuple(ex_paths),
        metadata={
            "benchmark": manifest.get("benchmark", "confornets_gpcr_v1"),
            "state": state,
            "shots": int(shots),
            "reference_note": ref_note,
        },
    )
    return spec, ex_paths, ref_note
