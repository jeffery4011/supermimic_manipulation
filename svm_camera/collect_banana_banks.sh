#!/usr/bin/env bash
# Collect banana reset banks: training (4000/category) and held-out (256/category, disjoint seeds).
# Resumable: continues from OUT.partial when one exists (--resume fails without it). Run from anywhere.
mkdir -p "$(dirname "$0")/../runs/banks"
cd "$(dirname "$0")/../supermimic_manipulation" || exit 1
collect() {  # name per_category seed_start num_envs
  out=../runs/banks/banana_$1.pt
  resume=""; [ -f "$out.partial" ] && resume="--resume"
  [ -f "$out" ] && { echo "$out exists, skipping"; return 0; }
  uv run clab resets collect --task banana --per-category "$2" --seed-start "$3" --num-envs "$4" --out "$out" $resume \
    > ../runs/banks/collect_$1.log 2>&1
}
collect train 4000 0 512 || exit 1
collect heldout 256 1000000 256
