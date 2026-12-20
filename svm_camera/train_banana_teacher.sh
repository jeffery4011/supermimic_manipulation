#!/usr/bin/env bash
# SuperVisualMimic-style joint training on banana: privileged state-encoder teacher + image student (env + wrist RGB
# 128x72) sharing one decoder, latent alignment weight 0.1, half the worlds acting through the teacher.
# Deployed/evaluated actor is image-only (teacher_fraction forced to 0 in inference.load_policy).
# usage: scripts/train_banana_teacher.sh [SEED] [ITERATIONS]
SEED=${1:-0}; ITERS=${2:-3000}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$(dirname "$0")/../runs"
cd "$(dirname "$0")/../supermimic_manipulation" || exit 1
uv run clab train supermimic --task banana --visual --teacher --camera env_camera,wrist_camera --modality rgb \
  --image-size 128 72 --reset-bank ../runs/banks/banana_train.pt --num-envs 1024 --seed "$SEED" --iterations "$ITERS" \
  --world-model-only-iterations 1000 --optimizer hybrid \
  --wm-hidden 1024,1024,1024,1024,1024 --wm-batch-size 2048 --policy-batch-size 1024 --policy-microbatch-size 256 \
  --log-interval 10 --cuda-graph-mode plain --output "../runs/banana_teacher_2cam_s$SEED" \
  > "../runs/banana_teacher_2cam_s$SEED.log" 2>&1
