#!/usr/bin/env bash
# Portable environment bootstrap script for TalkFold.
# Usage:
#   bash scripts/setup_env.sh --component core|boltz2|mol1|protenix|of3|esmfold2|all [--venv <path>] [--dry-run]
set -euo pipefail

COMPONENT="core"
VENV_PATH=".venv"
DRY_RUN=0
USE_CONDA=0

usage() {
  cat <<'EOF'
Usage: bash scripts/setup_env.sh [options]

Options:
  --component NAME   core | boltz2 | mol1 | protenix | of3 | esmfold2 | all (default: core)
  --venv PATH        Target virtualenv or conda env prefix (default: .venv)
  --conda            Create a conda environment from envs/<spec>.yml instead of python venv
  --dry-run          Print planned commands without modifying the system
  -h, --help         Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --component)
      COMPONENT="${2:-}"
      shift 2
      ;;
    --venv)
      VENV_PATH="${2:-}"
      shift 2
      ;;
    --conda)
      USE_CONDA=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

case "${COMPONENT}" in
  core|boltz2|mol1|protenix|of3|esmfold2|all)
    ;;
  *)
    echo "Invalid --component: ${COMPONENT} (expected core|boltz2|mol1|protenix|of3|esmfold2|all)" >&2
    exit 2
    ;;
esac

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

run_cmd() {
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    printf '[dry-run]'
    printf ' %q' "$@"
    printf '\n'
  else
    "$@"
  fi
}

select_env_yml() {
  case "$1" in
    core) echo "${REPO_ROOT}/envs/core.yml" ;;
    boltz2) echo "${REPO_ROOT}/envs/boltz2.yml" ;;
    mol1|protenix) echo "${REPO_ROOT}/envs/mol1_protenix.yml" ;;
    of3) echo "${REPO_ROOT}/envs/of3.yml" ;;
    esmfold2) echo "${REPO_ROOT}/envs/esmfold2.yml" ;;
    all) echo "${REPO_ROOT}/envs/core.yml" ;;
  esac
}

echo "[setup_env] component=${COMPONENT} venv=${VENV_PATH} use_conda=${USE_CONDA} dry_run=${DRY_RUN}"

if [[ "${USE_CONDA}" -eq 1 ]]; then
  ENV_YML="$(select_env_yml "${COMPONENT}")"
  if [[ ! -d "${VENV_PATH}" ]]; then
    run_cmd conda env create -p "${VENV_PATH}" -f "${ENV_YML}"
  else
    run_cmd conda env update -p "${VENV_PATH}" -f "${ENV_YML}" --prune
  fi
  PY="${VENV_PATH}/bin/python"
  PIP="${VENV_PATH}/bin/pip"
else
  PYTHON_BIN="${PYTHON_BIN:-python3}"
  if [[ ! -d "${VENV_PATH}" ]]; then
    run_cmd "${PYTHON_BIN}" -m venv "${VENV_PATH}"
  fi
  PY="${VENV_PATH}/bin/python"
  PIP="${VENV_PATH}/bin/pip"
  run_cmd "${PIP}" install --upgrade pip
fi

EXTRAS="dev"
case "${COMPONENT}" in
  core)
    EXTRAS="dev"
    ;;
  boltz2)
    EXTRAS="dev,boltz2"
    run_cmd "${PIP}" install einops gemmi tqdm
    ;;
  mol1|protenix)
    EXTRAS="dev,structure"
    run_cmd "${PIP}" install gemmi biopython ml-collections einops optree dm-tree tqdm
    echo "[setup_env] Note: install upstream Mol-1 / Protenix-v2 package and set TALKFOLD_MOL1_CKPT / TALKFOLD_PROTENIX_CKPT."
    ;;
  of3)
    EXTRAS="dev,structure"
    run_cmd "${PIP}" install gemmi biopython ml-collections einops dm-tree lightning hydra-core tqdm
    echo "[setup_env] Note: install upstream OpenFold3-preview2 package and set TALKFOLD_OF3_CKPT."
    ;;
  esmfold2)
    EXTRAS="dev,structure"
    run_cmd "${PIP}" install einops omegaconf hydra-core safetensors huggingface_hub transformers tqdm
    echo "[setup_env] Note: install upstream ESM / ESMFold2 package and set TALKFOLD_ESMFOLD2_CKPT and TALKFOLD_ESMC_CKPT."
    ;;
  all)
    EXTRAS="dev,structure,api,boltz2"
    run_cmd "${PIP}" install gemmi biopython ml-collections einops optree dm-tree lightning hydra-core omegaconf safetensors huggingface_hub transformers tqdm
    echo "[setup_env] Note: install upstream Mol-1, Protenix-v2, OpenFold3-preview2, and ESMFold2 sources separately as needed."
    ;;
esac

run_cmd "${PIP}" install -e "${REPO_ROOT}[${EXTRAS}]"

VERIFY_CODE="import numpy, scipy, biotite, yaml, talkfold; print('talkfold_ok', talkfold.__version__)"
if [[ "${COMPONENT}" == "boltz2" || "${COMPONENT}" == "all" ]]; then
  VERIFY_CODE="${VERIFY_CODE}; import importlib.util; print('torch_present', importlib.util.find_spec('torch') is not None, 'boltz_present', importlib.util.find_spec('boltz') is not None)"
fi
run_cmd "${PY}" -c "${VERIFY_CODE}"
echo "[setup_env] DONE: ${VENV_PATH} (component=${COMPONENT})"
