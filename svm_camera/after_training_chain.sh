#!/usr/bin/env bash
# After the 64x36 wrist run finishes: held-out eval -> rollout videos -> allocator smoke test -> 128x72 wrist run.
# Everything is sequential so jobs never share the GPU. Logs under runs/.
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT" || exit 1
# completion.json is written when the run ends (pgrep -f also matches unrelated shells that mention the command)
until [ -f runs/banana_visual_s0/completion.json ]; do sleep 30; done
CKPT=$(ls runs/banana_visual_s0/model_*.pt | sort | tail -1)
echo "[chain] training finished; checkpoint $CKPT"

echo "[chain] eval"
[ -f runs/eval_s0_final.json ] || scripts/eval_visual.sh "$ROOT/$CKPT" "$ROOT/runs/eval_s0_final.json" 64 64 0

echo "[chain] video"
(cd supermimic_manipulation && uv run python ../scripts/rollout_video.py --checkpoint "../$CKPT" \
  --bank ../runs/banks/banana_heldout.pt --category 0 --episodes 4 --out ../outputs/video 2>&1 | grep -vE "^\[INFO\]|^\+|^\|")

echo "[chain] smoke: 128x72 wrist, expandable_segments, microbatch 1024"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
scripts/train_smoke.sh banana ../runs/banks/banana_train.pt 256 6 --visual --image-size 128 72 --policy-microbatch-size 1024 \
  > runs/chain_smoke.txt 2>&1
cat runs/chain_smoke.txt
if grep -q "^exit 0" runs/chain_smoke.txt; then
  echo "[chain] launching 128x72 run"
  cd supermimic_manipulation || exit 1
  uv run clab train supermimic --task banana --visual --camera wrist_camera --image-size 128 72 \
    --reset-bank ../runs/banks/banana_train.pt --num-envs 1024 --seed 0 --iterations 4000 \
    --world-model-only-iterations 1000 --optimizer hybrid \
    --wm-hidden 1024,1024,1024,1024,1024 --wm-batch-size 2048 --policy-batch-size 2048 --policy-microbatch-size 1024 \
    --log-interval 10 --cuda-graph-mode plain --output ../runs/banana_visual_128_s0 \
    > ../runs/banana_visual_128_s0.log 2>&1
  echo "[chain] 128x72 run exited $?"
else
  echo "[chain] smoke failed; not launching the long run"
fi
