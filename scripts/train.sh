#!/usr/bin/env bash
set -euo pipefail

: "${ANYR2V_TRAIN_INDEX:?Set ANYR2V_TRAIN_INDEX to a labeled training index.}"
: "${ANYR2V_INIT_CHECKPOINT:?Set ANYR2V_INIT_CHECKPOINT to the pretrained auto/multiview .pt file.}"
: "${IMAGINAIRE_OUTPUT_ROOT:?Set IMAGINAIRE_OUTPUT_ROOT to a training output directory.}"
if [[ ! -f "$ANYR2V_INIT_CHECKPOINT" || "$ANYR2V_INIT_CHECKPOINT" != *.pt ]]; then
  echo "Expected a consolidated auto/multiview .pt checkpoint." >&2
  exit 2
fi
python -m anyr2v.training "$ANYR2V_TRAIN_INDEX"
export TOKENIZERS_PARALLELISM=false
export NVTE_FUSED_ATTN=0
if [[ "${1:-}" == "--dry-run" ]]; then
  shift
  exec python -m cosmos_oss.scripts.train --dryrun \
    --config=cosmos_transfer2/_src/transfer2_multiview/configs/vid2vid_transfer/config.py \
    -- experiment=anyr2v_training "$@"
fi
exec torchrun --standalone --nproc_per_node=8 -m cosmos_oss.scripts.train \
  --config=cosmos_transfer2/_src/transfer2_multiview/configs/vid2vid_transfer/config.py \
  -- experiment=anyr2v_training "$@"

