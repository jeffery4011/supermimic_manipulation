#!/usr/bin/env bash
# Plain state-only SuperMimic (the repo's own policy, none of our teacher/visual code) on any task, at the box_in_bin
# README recipe as far as a 16 GB card allows: world-model epochs 4, policy batch 4096, hybrid optimizer.
# usage: scripts/train_task_state.sh TASK [SEED] [ITERATIONS] [NUM_ENVS]
TASK=${1:?task}; SEED=${2:-0}; ITERS=${3:-3000}; ENVS=${4:-1024}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")/../supermimic_manipulation" || exit 1
uv run clab train supermimic --task "$TASK" \
  --reset-bank ../runs/banks/${TASK}_train.pt --num-envs "$ENVS" --seed "$SEED" --iterations "$ITERS" \
  --world-model-only-iterations 1000 --world-model-epochs 4 --optimizer hybrid \
  --wm-hidden 1024,1024,1024,1024,1024 --wm-batch-size 2048 --policy-batch-size 4096 --policy-microbatch-size "${MICRO:-4096}" \
  --action-noise 0.1 --action-noise-after-model-phase 0.1 \
  --log-interval 10 --cuda-graph-mode plain --output "../runs/${TASK}_state_s$SEED" \
  > "../runs/${TASK}_state_s$SEED.log" 2>&1
