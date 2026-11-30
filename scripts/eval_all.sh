#!/usr/bin/env bash
# Evaluate every policy through the same runtime, same seeds.
set -euo pipefail
export MUJOCO_GL=egl
N=${N:-50}
python pb_eval.py --policy outputs/train/act_pusht/checkpoints/last/pretrained_model \
  --episodes "$N" --gif assets/act_pusht.gif --out results/act_pusht.json
python pb_eval.py --policy lerobot/diffusion_pusht \
  --episodes "$N" --gif assets/diffusion_pusht.gif --out results/diffusion_pusht_pretrained.json
