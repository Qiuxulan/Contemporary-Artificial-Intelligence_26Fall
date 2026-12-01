#!/usr/bin/env bash
# Data augmentation comparison: same model (baseline_cnn), same recipe,
# only the augmentation pipeline differs. Runs are launched in parallel,
# one per GPU id listed in GPUS.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs

TS=$(date +%Y%m%d_%H%M%S)
GPUS=(0 1 2)
AUGS=(none standard strong)

pids=()
for i in "${!AUGS[@]}"; do
    CUDA_VISIBLE_DEVICES="${GPUS[$i]}" python main.py train \
        --model baseline_cnn --aug "${AUGS[$i]}" --epochs 100 \
        --output "results/aug_${AUGS[$i]}_${TS}" \
        > "logs/aug_${AUGS[$i]}_${TS}.log" 2>&1 &
    pids+=($!)
    echo "launched aug=${AUGS[$i]} on GPU ${GPUS[$i]} (pid ${pids[-1]})"
done
for p in "${pids[@]}"; do wait "$p"; done

python main.py summarize \
    --runs results/aug_none_"${TS}" results/aug_standard_"${TS}" results/aug_strong_"${TS}" \
    --output "results/aug_comparison_${TS}"
