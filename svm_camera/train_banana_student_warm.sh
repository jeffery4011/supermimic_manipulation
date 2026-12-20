#!/usr/bin/env bash
# Student on top of a WORKING teacher: world model, critic, teacher encoder and decoder come from the finished
# teacher-only run; the image encoder starts fresh and learns by latent alignment (weight 1.0 so it catches up
# fast); student rows cannot update the decoder, so the teacher is not disrupted. Deployment = images + proprio only.
# usage: scripts/train_banana_student_warm.sh [SEED] [ITERATIONS]
SEED=${1:-0}; ITERS=${2:-2000}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/supermimic_manipulation" || exit 1
uv run clab train supermimic --task banana --visual --teacher --camera env_camera,wrist_camera --modality rgb \
  --image-size 128 72 --reset-bank ../runs/banks/banana_train.pt --num-envs 1024 --seed "$SEED" --iterations "$ITERS" \
  --init-from "$ROOT/runs/banana_teacher_only_s0/model_004000.pt" --freeze-decoder-for-student --alignment-weight 1.0 \
  --world-model-only-iterations 100 --optimizer hybrid \
  --wm-hidden 1024,1024,1024,1024,1024 --wm-batch-size 2048 --policy-batch-size 2048 --policy-microbatch-size 256 \
  --action-noise 0.1 --action-noise-after-model-phase 0.1 --log-interval 10 --cuda-graph-mode plain \
  --output "../runs/banana_student_warm_s$SEED" > "../runs/banana_student_warm_s$SEED.log" 2>&1
