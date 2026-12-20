#!/usr/bin/env bash
# Wait for the banana visual training to exit, then render rollout videos from its final checkpoint.
# usage: scripts/video_after_training.sh [SEED]
SEED=${1:-0}
OUT="$(dirname "$0")/../runs/banana_visual_s$SEED"
while pgrep -f "clab train supermimic" > /dev/null; do sleep 30; done
CKPT=$(ls "$OUT"/model_*.pt | sort | tail -1)
echo "training finished; using $CKPT"
cd "$(dirname "$0")/../supermimic_manipulation" || exit 1
uv run python ../scripts/rollout_video.py --checkpoint "../runs/banana_visual_s$SEED/$(basename "$CKPT")" \
  --bank ../runs/banks/banana_heldout.pt --category 0 --episodes 4 --out ../outputs/video 2>&1 | grep -vE "^\[INFO\]|^\+|^\|"
