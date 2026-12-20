#!/usr/bin/env bash
# Sequential GPU jobs for the "get the teacher working" investigation (jobs never share the GPU):
#  1. wait for the state-only diagnostic run to finish, evaluate its final checkpoint (64/category)
#  2. train the teacher-only diagnostic (same bottleneck + decoder as the vision teacher, all worlds, batch 4096)
#  3. evaluate it (64/category)
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT" || exit 1
until [ -f runs/banana_state_diag_s0/completion.json ]; do sleep 30; done
echo "[chain] state diag finished $(date -u +%H:%M)"
# the 3000-checkpoint eval (eval_when_ready) may still hold the GPU
while pgrep -f "eval_when_ready" > /dev/null; do sleep 20; done
scripts/eval_visual.sh "$ROOT/runs/banana_state_diag_s0/model_004000.pt" "$ROOT/runs/eval_state_diag_final.json" 64 64 0
echo "[chain] teacher-only training $(date -u +%H:%M)"
scripts/train_banana_teacher_only.sh 0 4000
echo "[chain] teacher-only finished $(date -u +%H:%M)"
CK=$(ls runs/banana_teacher_only_s0/model_*.pt | sort | tail -1)
scripts/eval_visual.sh "$ROOT/$CK" "$ROOT/runs/eval_teacher_only_final.json" 64 64 0
echo "[chain] done $(date -u +%H:%M)"
