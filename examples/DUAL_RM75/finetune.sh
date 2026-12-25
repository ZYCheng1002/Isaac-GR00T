#!/usr/bin/env bash
set -euo pipefail

CUDA_VISIBLE_DEVICES=0 python gr00t/experiment/launch_finetune.py \
    --base-model-path nvidia/GR00T-N1.7-3B \
    --dataset-path data/dual_rm75 \
    --embodiment-tag NEW_EMBODIMENT \
    --modality-config-path examples/DUAL_RM75/dual_rm75_config.py \
    --num-gpus 1 \
    --output-dir outputs/dual_rm75 \
    --max-steps 2000 \
    --global-batch-size 32 \
    --dataloader-num-workers 4 \
    "$@"
