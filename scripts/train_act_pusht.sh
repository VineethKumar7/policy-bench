#!/usr/bin/env bash
# Train ACT from scratch on the PushT demos (206 human demos, 2-D push-T task).
# ~40 min on an RTX 3060 Laptop, < 1 GB VRAM.
set -euo pipefail
export MUJOCO_GL=egl
lerobot-train \
  --policy.type=act \
  --dataset.repo_id=lerobot/pusht \
  --env.type=pusht \
  --policy.chunk_size=20 \
  --policy.n_action_steps=8 \
  --policy.push_to_hub=false \
  --policy.device=cuda \
  --batch_size=64 \
  --steps=20000 \
  --log_freq=500 \
  --env_eval_freq=0 \
  --save_freq=20000 \
  --seed=1000 \
  --job_name=act_pusht \
  --output_dir=outputs/train/act_pusht
