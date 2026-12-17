#!/usr/bin/env bash
set -eu
dataset="$1"
for epoch in 010 015 020; do
    bash ml/gan/evaluation/flowers-wsl2.sh --data "$dataset" --model "artifacts/checkpoints/phase6-flowers/generator-ema-${epoch}.keras" --output "artifacts/metrics/phase6-flowers-tuning-${epoch}" --split tuning --count 128 --seed 6061
done
