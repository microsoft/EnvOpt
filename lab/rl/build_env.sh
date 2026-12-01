#!/usr/bin/env bash
# Build the pinned Slime/Megatron/SGLang runtime into SLIME_ENV_PREFIX.
set -euo pipefail

SLIME_SOURCE="${SLIME_SOURCE:-$HOME/slime}"
SLIME_ENV_PREFIX="${SLIME_ENV_PREFIX:-$HOME/envs/envopt-slime}"
SLIME_BUILD_ROOT="${SLIME_BUILD_ROOT:-$HOME/slime-build}"
EXPECTED_COMMIT="${EXPECTED_COMMIT:-4c193f1f37509cca70f0e88807a9305b70f63f4e}"

if [[ ! -f "${SLIME_SOURCE}/build_conda.sh" ]]; then
  echo "missing Slime checkout: ${SLIME_SOURCE}" >&2
  exit 2
fi
actual_commit="$(git -C "${SLIME_SOURCE}" rev-parse HEAD)"
if [[ "${actual_commit}" != "${EXPECTED_COMMIT}" ]]; then
  echo "Slime revision mismatch: expected ${EXPECTED_COMMIT}, got ${actual_commit}" >&2
  exit 2
fi
if [[ -e "${SLIME_ENV_PREFIX}" ]]; then
  echo "refusing to overwrite existing environment: ${SLIME_ENV_PREFIX}" >&2
  exit 2
fi

mkdir -p "${SLIME_BUILD_ROOT}" "$(dirname "${SLIME_ENV_PREFIX}")"
patched="$(mktemp)"
trap 'rm -f "${patched}"' EXIT

sed \
  -e 's/micromamba create -n slime/micromamba create -p "$SLIME_ENV_PREFIX"/' \
  -e 's/micromamba install -n slime/micromamba install -p "$SLIME_ENV_PREFIX"/g' \
  -e 's/micromamba activate slime/micromamba activate "$SLIME_ENV_PREFIX"/' \
  -e 's/-c conda-forge rust -y/-c conda-forge rust libprotobuf -y/' \
  "${SLIME_SOURCE}/build_conda.sh" > "${patched}"

# Exclude unused Go examples before checkout; keep pinned Python/Rust installs.
python3 - "$patched" <<'PY'
from pathlib import Path
import sys
path = Path(sys.argv[1])
source = path.read_text()
clone = 'git clone https://github.com/sgl-project/sglang.git'
checkout = 'git checkout ${SGLANG_COMMIT}'
assert source.count(clone) == source.count(checkout) == 1, 'Unreviewed upstream SGLang preparation'
source = source.replace(clone, clone.replace('git clone ', 'git clone --filter=blob:none --no-checkout '))
source = source.replace(checkout, '''git sparse-checkout init --no-cone
printf '/*\\n!/sgl-model-gateway/bindings/golang/examples/\\n' | git sparse-checkout set --no-cone --stdin
git checkout ${SGLANG_COMMIT}
PREFIX="$(dirname "$SLIME_BUILD_ROOT")" BUILD_DIR="$SLIME_BUILD_ROOT" bash "$SLIME_PREPARE_SCRIPT" check''')
path.write_text(source)
PY

export SLIME_SOURCE SLIME_ENV_PREFIX SLIME_BUILD_ROOT SLIME_PREPARE_SCRIPT
export SLIME_DIR="${SLIME_SOURCE}"
export BASE_DIR="${SLIME_BUILD_ROOT}"
export SHELL=/bin/bash
bash "${patched}"
PREFIX="$(dirname "$SLIME_BUILD_ROOT")" BUILD_DIR="$SLIME_BUILD_ROOT" \
  bash "$SLIME_PREPARE_SCRIPT" check

"${SLIME_ENV_PREFIX}/bin/python" - <<'PY'
import importlib.util
import torch

for package in ("slime", "sglang", "megatron", "ray"):
    assert importlib.util.find_spec(package), f"missing {package}"
assert torch.cuda.is_available(), "CUDA is not available"
print("envopt-slime ready", torch.__version__, torch.version.cuda)
PY
