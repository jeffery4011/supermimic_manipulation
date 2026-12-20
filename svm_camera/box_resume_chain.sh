#!/usr/bin/env bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT/supermimic_manipulation" || exit 1
echo "[chain] resume $(date -u +%H:%M)"
uv run clab train supermimic --task box_in_bin --resume "$ROOT/runs/box_in_bin_state_s0/model_003000.pt" --iterations 2000 \
  > "$ROOT/runs/box_in_bin_state_s0_resume.log" 2>&1
CK=$(ls "$ROOT"/runs/box_in_bin_state_s0/model_*.pt | sort | tail -1); echo "[chain] eval $CK $(date -u +%H:%M)"
cd "$ROOT" && scripts/eval_visual.sh "$CK" "$ROOT/runs/eval_box_state.json" 64 64 0 box_in_bin
echo "[chain] done $(date -u +%H:%M)"
