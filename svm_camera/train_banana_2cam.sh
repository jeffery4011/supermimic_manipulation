#!/usr/bin/env bash
# Env camera + wrist camera, RGB 128x72 each (one CNN tower per camera) + proprioception; no object pose in the actor.
# usage: scripts/train_banana_2cam.sh [SEED] [ITERATIONS]
SEED=${1:-0}; ITERS=${2:-3000}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$(dirname "$0")/../runs"
cd "$(dirname "$0")/../supermimic_manipulation" || exit 1
uv run clab train supermimic --task banana --visual --camera env_camera,wrist_camera --modality rgb --image-size 128 72 \
  --reset-bank ../runs/banks/banana_train.pt --num-envs 1024 --seed "$SEED" --iterations "$ITERS" \
  --world-model-only-iterations 1000 --optimizer hybrid \
  --wm-hidden 1024,1024,1024,1024,1024 --wm-batch-size 2048 --policy-batch-size 1024 --policy-microbatch-size 256 \
  --log-interval 10 --cuda-graph-mode plain --output "../runs/banana_rgb_2cam_s$SEED" \
  > "../runs/banana_rgb_2cam_s$SEED.log" 2>&1
