#!/usr/bin/env bash
set -euo pipefail

export USE_WANDB="${USE_WANDB:-0}"
# 三路 640×480 视频的长轨迹会占用较多预取内存。
export DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-1}"
export EPISODE_SAMPLING_RATE="${EPISODE_SAMPLING_RATE:-0.05}"
export SHARD_SIZE="${SHARD_SIZE:-256}"

exec bash examples/finetune.sh \
    --base-model-path "${BASE_MODEL_PATH:-nvidia/GR00T-N1.7-3B}" \
    --dataset-path "${DATASET_PATH:-data/dual_rm75}" \
    --modality-config-path examples/DUAL_RM75/dual_rm75_config.py \
    --embodiment-tag NEW_EMBODIMENT \
    --output-dir "${OUTPUT_DIR:-outputs/dual_rm75}" \
    "$@"
