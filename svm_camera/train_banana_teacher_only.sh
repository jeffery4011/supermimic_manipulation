#!/usr/bin/env bash
# DIAGNOSTIC: teacher branch alone (state encoder -> 32-D tanh latent -> decoder with proprioception), all 1024 worlds
# acting through it, policy batch 4096 (repo recipe). Same architecture as the vision teacher minus the student.
# usage: scripts/train_banana_teacher_only.sh [SEED] [ITERATIONS]
SEED=${1:-0}; ITERS=${2:-4000}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$(dirname "$0")/../runs"
cd "$(dirname "$0")/../supermimic_manipulation" || exit 1
uv run clab train supermimic --task banana --teacher-only \
  --reset-bank ../runs/banks/banana_train.pt --num-envs 1024 --seed "$SEED" --iterations "$ITERS" \
  --world-model-only-iterations 1000 --optimizer hybrid \
  --wm-hidden 1024,1024,1024,1024,1024 --wm-batch-size 2048 --policy-batch-size 4096 \
  --action-noise 0.1 --action-noise-after-model-phase 0.1 \
  --log-interval 10 --cuda-graph-mode plain --output "../runs/banana_teacher_only_s$SEED" \
  > "../runs/banana_teacher_only_s$SEED.log" 2>&1
