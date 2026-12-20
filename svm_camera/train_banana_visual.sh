#!/usr/bin/env bash
# Vision + proprioception actor on banana (no object pose in the actor input), trained through the world model.
# 1024 envs / policy batch 2048 to fit the 16 GB card. Checkpoints every 1000 iterations under runs/banana_visual_s$SEED.
# usage: scripts/train_banana_visual.sh [SEED] [ITERATIONS]
SEED=${1:-0}; ITERS=${2:-4000}
mkdir -p "$(dirname "$0")/../runs"
cd "$(dirname "$0")/../supermimic_manipulation" || exit 1
uv run clab train supermimic --task banana --visual --camera wrist_camera --image-size 64 36 \
  --reset-bank ../runs/banks/banana_train.pt --num-envs 1024 --seed "$SEED" --iterations "$ITERS" \
  --world-model-only-iterations 1000 --optimizer hybrid \
  --wm-hidden 1024,1024,1024,1024,1024 --wm-batch-size 2048 --policy-batch-size 2048 \
  --log-interval 10 --cuda-graph-mode plain --output "../runs/banana_visual_s$SEED" \
  > "../runs/banana_visual_s$SEED.log" 2>&1
