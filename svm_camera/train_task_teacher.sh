#!/usr/bin/env bash
# State-based teacher for any task at the recipe that worked for banana (teacher-only: 32-D bottleneck + decoder).
# usage: scripts/train_task_teacher.sh TASK [SEED] [ITERATIONS]
TASK=${1:?task}; SEED=${2:-0}; ITERS=${3:-4000}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")/../supermimic_manipulation" || exit 1
uv run clab train supermimic --task "$TASK" --teacher-only \
  --reset-bank ../runs/banks/${TASK}_train.pt --num-envs 1024 --seed "$SEED" --iterations "$ITERS" \
  --world-model-only-iterations 1000 --world-model-epochs "${WM_EPOCHS:-1}" --optimizer hybrid \
  --wm-hidden 1024,1024,1024,1024,1024 --wm-batch-size 2048 --policy-batch-size 4096 \
  --action-noise 0.1 --action-noise-after-model-phase 0.1 \
  --log-interval 10 --cuda-graph-mode plain --output "../runs/${TASK}_teacher_s$SEED" \
  > "../runs/${TASK}_teacher_s$SEED.log" 2>&1
