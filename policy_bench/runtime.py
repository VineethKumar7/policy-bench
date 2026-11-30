"""A minimal, model-agnostic policy runtime.

Every policy (ACT, Diffusion Policy, later SmolVLA / pi0) is wrapped behind the
same three things:

* ``obs_spec``    - which observations it needs (cameras, state, language)
* ``action_spec`` - what it outputs (action dim, chunk length, steps executed per chunk)
* ``reset()`` / ``act(obs)`` - called by the eval loop, one env step at a time

The eval loop never imports model-specific code. Adding a model = writing an adapter.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
import torch


@dataclass(frozen=True)
class ObsSpec:
    images: tuple[str, ...]          # e.g. ("observation.image",)
    state_dim: int | None            # proprioceptive state size, None if unused
    language: bool = False           # needs a task instruction?


@dataclass(frozen=True)
class ActionSpec:
    dim: int                         # action dimensionality
    chunk_size: int = 1              # actions predicted per forward pass
    n_action_steps: int = 1          # actions executed before re-planning


class Policy(Protocol):
    name: str
    obs_spec: ObsSpec
    action_spec: ActionSpec

    def reset(self) -> None: ...
    def act(self, obs: dict[str, Any]) -> np.ndarray: ...


# Raw gym observation keys -> LeRobot feature keys
_ENV_TO_LEROBOT = {"pixels": "observation.image", "agent_pos": "observation.state"}


def check_compat(policy: Policy, env_obs_space) -> list[str]:
    """Fail loudly *before* a rollout if the env cannot feed the policy."""
    problems: list[str] = []
    env_keys = {_ENV_TO_LEROBOT.get(k, k): v for k, v in env_obs_space.spaces.items()}
    for cam in policy.obs_spec.images:
        if cam not in env_keys:
            problems.append(f"policy needs camera '{cam}', env provides {sorted(env_keys)}")
    if policy.obs_spec.state_dim is not None:
        state = env_keys.get("observation.state")
        if state is None:
            problems.append("policy needs observation.state, env has none")
        elif state.shape[-1] != policy.obs_spec.state_dim:
            problems.append(f"state dim mismatch: policy {policy.obs_spec.state_dim}, env {state.shape[-1]}")
    return problems


class LeRobotPolicy:
    """Adapter for any LeRobot policy checkpoint (hub id or local `pretrained_model` dir)."""

    def __init__(self, path: str, device: str = "cuda"):
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies import make_pre_post_processors
        from lerobot.policies.factory import get_policy_class

        cfg = PreTrainedConfig.from_pretrained(path)
        cfg.device = device
        self.policy = get_policy_class(cfg.type).from_pretrained(path, config=cfg)
        self.policy.to(device).eval()
        self.pre, self.post = make_pre_post_processors(
            policy_cfg=cfg,
            pretrained_path=path,
            preprocessor_overrides={"device_processor": {"device": device}},
        )
        self.name = f"{cfg.type}:{path}"

        feats = cfg.input_features
        images = tuple(k for k in feats if "image" in k)
        state = feats.get("observation.state")
        self.obs_spec = ObsSpec(
            images=images,
            state_dim=int(state.shape[0]) if state is not None else None,
            language=cfg.type in {"smolvla", "pi0", "pi05"},
        )
        act = cfg.output_features["action"]
        self.action_spec = ActionSpec(
            dim=int(act.shape[0]),
            chunk_size=int(getattr(cfg, "chunk_size", getattr(cfg, "horizon", 1))),
            n_action_steps=int(getattr(cfg, "n_action_steps", 1)),
        )

    def reset(self) -> None:
        self.policy.reset()
        self.pre.reset()
        self.post.reset()

    @torch.inference_mode()
    def act(self, obs: dict[str, Any]) -> np.ndarray:
        from lerobot.envs import preprocess_observation

        batch = preprocess_observation(obs)          # numpy HWC uint8 -> torch BCHW float, add batch dim
        batch = self.pre(batch)                      # normalise + move to device
        action = self.policy.select_action(batch)    # internally pops from the action-chunk queue
        action = self.post(action)                   # un-normalise
        return action.squeeze(0).cpu().numpy()
