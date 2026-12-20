#!/usr/bin/env bash
# Fixed env camera RGB + proprioception actor on banana (no object pose in the actor input).
# The 64x36 wrist-depth run failed (0% from the home pose; depth cannot show a 3 cm banana against the table).
# Policy batch 1024 in microbatches of 512 keeps peak GPU memory near 12 GB at 128x72 RGB.
# usage: scripts/train_banana_rgb.sh [SEED] [ITERATIONS]
SEED=${1:-0}; ITERS=${2:-3000}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$(dirname "$0")/../runs"
cd "$(dirname "$0")/../supermimic_manipulation" || exit 1
uv run clab train supermimic --task banana --visual --camera env_camera --modality rgb --image-size 128 72 \
  --reset-bank ../runs/banks/banana_train.pt --num-envs 1024 --seed "$SEED" --iterations "$ITERS" \
  --world-model-only-iterations 1000 --optimizer hybrid \
  --wm-hidden 1024,1024,1024,1024,1024 --wm-batch-size 2048 --policy-batch-size 1024 --policy-microbatch-size 512 \
  --log-interval 10 --cuda-graph-mode plain --output "../runs/banana_rgb_env128_s$SEED" \
  > "../runs/banana_rgb_env128_s$SEED.log" 2>&1
