#!/usr/bin/env bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT/supermimic_manipulation" || exit 1
OUT="$ROOT/runs/multitask_s0"
echo "[chain] distill $(date -u +%H:%M)"
uv run python ../scripts/distill_multitask.py --tasks banana box_in_bin \
  --teachers ../runs/banana_state_diag_s0/model_004000.pt ../runs/box_in_bin_state_s0_resumed/model_005000.pt \
  --template ../runs/banana_student_warm_s0/model_002000.pt --out "$OUT" --iterations 4000 --envs 512 --buffer 80000 \
  --beta-iterations 800 --norm-iterations 300 --save-every 500 > "$ROOT/runs/multitask_s0.log" 2>&1
echo "[chain] eval $(date -u +%H:%M)"
cd "$ROOT"
scripts/eval_visual.sh "$OUT/model_004000_banana.pt" "$ROOT/runs/eval_multitask_banana.json" 64 64 0 banana
scripts/eval_visual.sh "$OUT/model_004000_box_in_bin.pt" "$ROOT/runs/eval_multitask_box.json" 64 64 0 box_in_bin
echo "[chain] done $(date -u +%H:%M)"
