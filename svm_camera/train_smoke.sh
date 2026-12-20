#!/usr/bin/env bash
# Short SuperMimic training run to measure iteration time and peak GPU memory. Run from repo root.
# usage: scripts/train_smoke.sh TASK BANK NUM_ENVS ITERS [extra clab train args...]
set -u
cd "$(dirname "$0")/../supermimic_manipulation"
TASK=$1; BANK=$2; N=$3; IT=$4; shift 4
OUT=../runs/train_smoke_${TASK}_$N; rm -rf $OUT; : > /tmp/trainmem.txt
( while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> /tmp/trainmem.txt; sleep 1; done ) &
MP=$!
uv run clab train supermimic --task $TASK --reset-bank $BANK --num-envs $N --iterations $IT \
  --world-model-only-iterations 3 --wm-hidden 1024,1024,1024,1024,1024 --wm-batch-size 1024 \
  --policy-batch-size 1024 --log-interval 1 --output $OUT --cuda-graph-mode plain "$@" > $OUT.log 2>&1
echo "exit $?"; kill $MP
echo "peak_MiB=$(sort -n /tmp/trainmem.txt | tail -1)"
