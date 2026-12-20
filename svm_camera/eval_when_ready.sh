#!/usr/bin/env bash
# Wait for a checkpoint file, then run the held-out evaluation on it (shares the GPU with any running training).
# usage: scripts/eval_when_ready.sh CHECKPOINT OUTPUT.json [EPISODES_PER_CATEGORY] [NUM_ENVS]
CKPT=$1; OUT=$2; EPS=${3:-32}; ENVS=${4:-32}
until [ -f "$CKPT" ]; do sleep 20; done
sleep 20  # let the checkpoint finish writing
"$(dirname "$0")/eval_visual.sh" "$CKPT" "$OUT" "$EPS" "$ENVS" 0
