#!/usr/bin/env bash
# trains all four architectures with the
# same recipe and writes a comparison table + plots to results/comparison_*/
set -euo pipefail
cd "$(dirname "$0")/.."

python main.py compare \
    --models baseline_cnn resnet18 vgg16 mobilenet_v2 \
    --epochs 100 --batch_size 128 --gpus 0 "$@"
