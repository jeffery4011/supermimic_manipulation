#!/usr/bin/env bash
# DIAGNOSTIC ONLY (not a deliverable): state-only SuperMimic on banana at the repo's recipe, to separate
# "budget/reward/world model" from "vision" as the cause of 0% from the home pose.
# 1024 envs (16 GB card), policy batch 4096 as in the repo recipe, 4000 iterations (repo: 8000 at 4096 envs).
# usage: scripts/train_banana_state_diag.sh [SEED] [ITERATIONS]
SEED=${1:-0}; ITERS=${2:-4000}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$(dirname "$0")/../runs"
cd "$(dirname "$0")/../supermimic_manipulation" || exit 1
uv run clab train supermimic --task banana \
  --reset-bank ../runs/banks/banana_train.pt --num-envs 1024 --seed "$SEED" --iterations "$ITERS" \
  --world-model-only-iterations 1000 --optimizer hybrid \
  --wm-hidden 1024,1024,1024,1024,1024 --wm-batch-size 2048 --policy-batch-size 4096 \
  --action-noise 0.1 --action-noise-after-model-phase 0.1 \
  --log-interval 10 --cuda-graph-mode plain --output "../runs/banana_state_diag_s$SEED" \
  > "../runs/banana_state_diag_s$SEED.log" 2>&1
