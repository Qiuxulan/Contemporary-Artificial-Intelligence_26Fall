#!/usr/bin/env bash
# Grad-CAM visualizations for a fine-tuned pretrained model and the from-scratch
# baseline CNN. Each job runs on its own GPU id listed in GPUS.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs

TS=$(date +%Y%m%d_%H%M%S)
GPUS=(0 1)
PT_RUN="results/pt_resnet50_pt_20261118_131133"
BASE_RUN="results/aug_standard_20261118_131409"

CUDA_VISIBLE_DEVICES="${GPUS[0]}" python main.py gradcam \
    --model resnet50_pt --checkpoint "${PT_RUN}/checkpoints/best.pt" \
    --output "results/gradcam_resnet50_pt_${TS}" \
    > "logs/gradcam_resnet50_pt_${TS}.log" 2>&1 &
p1=$!
CUDA_VISIBLE_DEVICES="${GPUS[1]}" python main.py gradcam \
    --model baseline_cnn --checkpoint "${BASE_RUN}/checkpoints/best.pt" \
    --output "results/gradcam_baseline_cnn_${TS}" \
    > "logs/gradcam_baseline_cnn_${TS}.log" 2>&1 &
p2=$!
wait "$p1" "$p2"
echo "done: results/gradcam_*_${TS}"
