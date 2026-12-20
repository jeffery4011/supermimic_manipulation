#!/usr/bin/env bash
# imagined-render cost for several camera configs. Run from repo root.
cd "$(dirname "$0")/../supermimic_manipulation"
run() { uv run python ../scripts/imagined_render.py --batches 256 1024 2048 "$@" 2>&1 | grep -E "validity|gpu_used|Traceback|Error"; }
run --width 320 --height 180 --cams wrist_camera --data rgb depth
run --width 128 --height 72 --cams wrist_camera --data depth
run --width 64 --height 36 --cams wrist_camera --data depth
run --width 128 --height 72 --cams env_camera wrist_camera --data rgb
run --width 64 --height 36 --cams env_camera wrist_camera --data rgb
