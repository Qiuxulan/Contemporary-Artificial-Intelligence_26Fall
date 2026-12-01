#!/usr/bin/env bash
# SE attention ablation: baseline_cnn vs baseline_cnn_se, resnet18 vs
# resnet18_se, identical training recipe. Parallel, one run per GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs

TS=$(date +%Y%m%d_%H%M%S)
GPUS=(0 1 2)
MODELS=(resnet18 baseline_cnn_se resnet18_se)
# baseline_cnn reference: reuse the identical-recipe run from the augmentation study
BASELINE_REF="results/aug_standard_20261118_131409"

pids=()
for i in "${!MODELS[@]}"; do
    m="${MODELS[$i]}"
    CUDA_VISIBLE_DEVICES="${GPUS[$i]}" python main.py train \
        --model "$m" --epochs 100 \
        --output "results/attn_${m}_${TS}" \
        > "logs/attn_${m}_${TS}.log" 2>&1 &
    pids+=($!)
    echo "launched $m on GPU ${GPUS[$i]} (pid ${pids[-1]})"
done
for p in "${pids[@]}"; do wait "$p"; done

python main.py summarize \
    --runs "${BASELINE_REF}" results/attn_baseline_cnn_se_"${TS}" \
           results/attn_resnet18_"${TS}" results/attn_resnet18_se_"${TS}" \
    --output "results/attn_comparison_${TS}"
