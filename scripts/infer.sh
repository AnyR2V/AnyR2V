#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "${ROOT}"
export PYTHONDONTWRITEBYTECODE=1
export NVTE_FUSED_ATTN=0
export IMAGINAIRE_OUTPUT_ROOT="${ROOT}/outputs/runtime"
export PYTHONPATH="${ROOT}:${ROOT}/packages/cosmos-oss:${ROOT}/packages/cosmos-cuda${PYTHONPATH:+:${PYTHONPATH}}"
exec torchrun --standalone --nproc_per_node=8 -m anyr2v.infer "$@"
