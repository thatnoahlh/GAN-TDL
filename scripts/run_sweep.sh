#!/usr/bin/env bash
set -euo pipefail

SEED="${1:-42}"
N_GEN="${2:-5000}"

# Format: "subset_size epochs checkpoint_every"
RUNS=(
  "500 1000 100"
  "2000 400 40"
  "10000 150 15"
  "60000 100 10"
)

for run in "${RUNS[@]}"; do
  read -r SIZE EPOCHS CKPT_EVERY <<< "$run"
  echo "============================================================"
  echo "Running subset_size=${SIZE}, seed=${SEED}, epochs=${EPOCHS}"
  echo "============================================================"
  python -m src.train \
    --subset-size "$SIZE" \
    --seed "$SEED" \
    --epochs "$EPOCHS" \
    --checkpoint-every "$CKPT_EVERY"

  python -m src.evaluate \
    --subset-size "$SIZE" \
    --seed "$SEED" \
    --n-gen "$N_GEN"
done
