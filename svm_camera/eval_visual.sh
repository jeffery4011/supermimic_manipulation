#!/usr/bin/env bash
# Evaluate a visual checkpoint on the held-out banana bank with the repo's evaluator; reports peak GPU memory.
# usage: scripts/eval_visual.sh CHECKPOINT OUTPUT.json [EPISODES_PER_CATEGORY] [NUM_ENVS] [CLAB_SEEDS] [TASK=banana]
CKPT=$1; OUT=$2; EPS=${3:-64}; ENVS=${4:-64}; SEEDS=${5:-0}; TASK=${6:-banana}
cd "$(dirname "$0")/../supermimic_manipulation" || exit 1
: > /tmp/evmem.txt
( while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> /tmp/evmem.txt; sleep 1; done ) &
MP=$!
uv run clab eval policy --task $TASK --checkpoint "$CKPT" --bank ../runs/banks/${TASK}_heldout.pt \
  --episodes-per-category "$EPS" --clab-seeds "$SEEDS" --num-envs "$ENVS" --cuda-graph-mode plain --output "$OUT" \
  > "${OUT%.json}.log" 2>&1
echo "exit $?"; kill $MP
echo "peak_MiB=$(sort -n /tmp/evmem.txt | tail -1)"
