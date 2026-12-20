#!/usr/bin/env bash
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT" || exit 1
echo "[chain] student training $(date -u +%H:%M)"
scripts/train_banana_student_warm.sh 0 2000
CK=$(ls runs/banana_student_warm_s0/model_*.pt | sort | tail -1); echo "[chain] trained, eval $CK $(date -u +%H:%M)"
scripts/eval_visual.sh "$ROOT/$CK" "$ROOT/runs/eval_student_warm_final.json" 64 64 0
echo "[chain] done $(date -u +%H:%M)"
