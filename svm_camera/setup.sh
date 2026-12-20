#!/usr/bin/env bash
# Clone the three upstream repos next to this one (shallow). Pin commits in notes/pins.md.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -d mjlab ] || git clone --depth 1 https://github.com/mujocolab/mjlab.git
[ -d supermimic_manipulation ] || git clone --depth 1 https://github.com/emoPointer/supermimic_manipulation.git
[ -d SuperVisualMimic ] || git clone --depth 1 https://github.com/SuperVisualMimic/SuperVisualMimic.git
(cd supermimic_manipulation && git lfs pull && uv sync --locked --extra dev)
