#!/usr/bin/env python
"""Evaluate any policy behind the policy-bench runtime on PushT.

    python pb_eval.py --policy lerobot/diffusion_pusht --episodes 50
    python pb_eval.py --policy outputs/train/act_pusht/checkpoints/last/pretrained_model --gif assets/act.gif
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import gymnasium as gym
import gym_pusht  # noqa: F401  (registers the env)
import imageio.v2 as imageio
import numpy as np

from policy_bench import LeRobotPolicy, check_compat


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * (c - h), 100 * (c + h))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--seed", type=int, default=100000)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--gif", default=None, help="save the first episode as a GIF")
    ap.add_argument("--out", default=None, help="write results JSON here")
    args = ap.parse_args()

    env = gym.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos",
                   render_mode="rgb_array", max_episode_steps=args.max_steps)
    policy = LeRobotPolicy(args.policy)
    print(f"policy      : {policy.name}\nobs_spec    : {policy.obs_spec}\naction_spec : {policy.action_spec}")
    problems = check_compat(policy, env.observation_space)
    if problems:
        raise SystemExit("incompatible policy/env:\n  " + "\n  ".join(problems))

    successes, max_rewards, t0 = [], [], time.time()
    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + ep)
        policy.reset()
        frames, best, ok = [], 0.0, False
        for _ in range(args.max_steps):
            if args.gif and ep == 0:
                frames.append(env.render())
            obs, reward, terminated, truncated, info = env.step(policy.act(obs))
            best = max(best, float(reward))
            ok = ok or bool(info.get("is_success", False))
            if terminated or truncated:
                break
        successes.append(ok)
        max_rewards.append(best)
        if args.gif and ep == 0 and frames:
            Path(args.gif).parent.mkdir(parents=True, exist_ok=True)
            imageio.mimsave(args.gif, frames[::2], duration=1 / 15, loop=0)
        print(f"episode {ep:3d}  success={ok!s:5}  max_coverage={best:.3f}")

    k, n = int(sum(successes)), len(successes)
    lo, hi = wilson(k, n)
    res = {
        "policy": args.policy,
        "episodes": n,
        "success_rate": 100 * k / n,
        "success_ci95": [round(lo, 1), round(hi, 1)],
        "mean_max_coverage": float(np.mean(max_rewards)),
        "seed_start": args.seed,
        "eval_seconds": round(time.time() - t0, 1),
    }
    print(json.dumps(res, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
