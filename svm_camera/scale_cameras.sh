#!/usr/bin/env bash
# Peak nvidia-smi memory + step time vs num_envs for the camera smoke test. Run from repo root.
cd "$(dirname "$0")/../supermimic_manipulation"
for n in "$@"; do
  : > /tmp/mem_$n.txt
  ( while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> /tmp/mem_$n.txt; sleep 0.5; done ) &
  P=$!
  uv run python ../scripts/smoke_cameras.py --task square --num-envs $n --steps 10 --out ../outputs/smoke_$n 2>&1 | grep -E "step time|Error|OutOfMemory|out of memory"
  kill $P 2>/dev/null
  echo "n=$n peak_MiB=$(sort -n /tmp/mem_$n.txt | tail -1)"
done
