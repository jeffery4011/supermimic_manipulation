#!/usr/bin/env bash
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT/supermimic_manipulation" || exit 1
M=../runs/multitask_s0; T=box_in_bin
uv run python ../scripts/start_pose_eval.py --task $T --checkpoint $M/model_004000_$T.pt --bank ../runs/banks/${T}_heldout.pt --sigmas 0 30 60 90 --episodes 64 --max-steps 400 --out ../runs/start_pose_multitask_$T.json > ../runs/start_pose_multitask_$T.log 2>&1
for T in banana box_in_bin; do
  uv run python ../scripts/rollout_video.py --task $T --checkpoint $M/model_004000_$T.pt --bank ../runs/banks/${T}_heldout.pt --category 0 --episodes 6 --max-steps 400 --seed 21 --start-offset 40 --view overview --render-size 640 360 --out ../outputs/video_multitask_$T > ../runs/video_multitask_$T.log 2>&1
done
echo extras-done
