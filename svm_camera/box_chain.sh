#!/usr/bin/env bash
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT" || exit 1
echo "[chain] banks skipped (done)"
echo "[chain] teacher $(date -u +%H:%M)"; WM_EPOCHS=4 scripts/train_task_teacher.sh box_in_bin 0 5000
CK=$(ls runs/box_in_bin_teacher_s0/model_*.pt | sort | tail -1); echo "[chain] eval $CK $(date -u +%H:%M)"
scripts/eval_visual.sh "$ROOT/$CK" "$ROOT/runs/eval_box_teacher.json" 64 64 0 box_in_bin
echo "[chain] done $(date -u +%H:%M)"
