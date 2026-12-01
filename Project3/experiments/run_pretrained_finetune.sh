#!/usr/bin/env bash
# Pretrained fine-tuning: ImageNet backbones fine-tuned on CIFAR-10 at
# 224x224. One run per GPU id listed in GPUS, launched in parallel.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs

TS=$(date +%Y%m%d_%H%M%S)
GPUS=(3 4 5 6 7)
MODELS=(resnet18_pt resnet50_pt mobilenet_v2_pt vgg16_pt vit_b16_pt)

pids=()
for i in "${!MODELS[@]}"; do
    m="${MODELS[$i]}"
    if [ "$m" = "vit_b16_pt" ]; then
        OPT=(--optimizer adamw --lr 3e-4 --weight_decay 0.05)
    else
        OPT=(--optimizer sgd --lr 0.01 --weight_decay 1e-4)
    fi
    CUDA_VISIBLE_DEVICES="${GPUS[$i]}" python main.py train \
        --model "$m" --img_size 224 --epochs 20 --early_stop_patience 10 \
        --batch_size 128 "${OPT[@]}" \
        --output "results/pt_${m}_${TS}" \
        > "logs/pt_${m}_${TS}.log" 2>&1 &
    pids+=($!)
    echo "launched $m on GPU ${GPUS[$i]} (pid ${pids[-1]})"
done
for p in "${pids[@]}"; do wait "$p"; done

python main.py summarize \
    --runs results/pt_resnet18_pt_"${TS}" results/pt_resnet50_pt_"${TS}" \
           results/pt_mobilenet_v2_pt_"${TS}" results/pt_vgg16_pt_"${TS}" \
           results/pt_vit_b16_pt_"${TS}" \
    --output "results/pt_comparison_${TS}"
