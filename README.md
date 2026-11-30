# policy-bench

**One small runtime for imitation-learning and VLA policies: load any policy behind the same
interface, evaluate it in simulation with identical seeds, and compare.**

| ACT (trained here, from scratch): episode 0 | Diffusion Policy (pretrained reference): episode 0 |
|:---:|:---:|
| ![ACT on PushT](assets/act_pusht.gif) | ![Diffusion Policy on PushT](assets/diffusion_pusht.gif) |

> **Status: v0.1 (Nov 2026).** Imitation learning on PushT works end to end: I trained ACT on a
> laptop GPU, and it runs alongside a pretrained Diffusion Policy through the same runtime.
> Next: SmolVLA fine-tuned on LIBERO, and observation/embodiment ablations (see [Roadmap](#roadmap)).

## Results: PushT (2-D physics push task in pymunk, 10 Hz, 300-step limit)

| Policy | Trained by | Training | Success (50 eps) | 95 % CI | Mean max coverage | Eval time / episode |
|---|---|---|---:|---:|---:|---:|
| **ACT** (chunk 20, exec 8) | me, this repo | 20k steps × bs 64, 46 min, RTX 3060 Laptop | **10 %** (5/50) | 4–21 % | 0.63 | **1.5 s** |
| Diffusion Policy (DDPM, 100 steps) | LeRobot (`lerobot/diffusion_pusht`) | much longer, on bigger GPUs | **64 %** (32/50) | 50–76 % | 0.91 | 52.6 s |

- Success = the T block covers ≥ 95 % of the green target. 95 % CIs are Wilson intervals.
- Same evaluation seeds for every policy (`--seed 100000`, episodes 100000…).
- Hardware: **RTX 3060 Laptop (6 GB)**, PyTorch 2.11 + CUDA 12.8, LeRobot 0.7.0.
- Raw numbers: [`results/`](results/). Every bug I hit along the way: [`DEBUG_LOG.md`](DEBUG_LOG.md).

### What the numbers say

- **ACT gets the T close but not precise.** A mean max coverage of 0.63 means it usually pushes the block
  most of the way onto the target, then fails the final ≥ 95 % alignment. That last part needs small,
  reactive corrections.
- **Multimodality is the likely cause, and it's testable.** PushT demos solve the task in different ways
  (push from the left or the right). At inference ACT sets its CVAE latent to the prior mean, which tends
  to average those modes. Diffusion Policy samples one mode per chunk. That is exactly the case
  diffusion/flow-matching heads were designed for.
- **But it isn't a fair fight yet.** My ACT run was a 46-minute laptop budget. The diffusion checkpoint is
  LeRobot's fully trained reference. A Diffusion Policy trained by me with the *same* budget is next on the list.
- **Inference cost is a real trade-off.** On the same laptop, ACT needs one forward pass per chunk (1.5 s per
  episode). Diffusion runs 100 denoising passes per chunk (52.6 s per episode, ~35× slower). For a robot
  on a real shift, that latency matters, so DDIM/fewer-step sampling and flow matching (as in pi0/SmolVLA) are next.

## The runtime

Every policy is wrapped behind the same small interface ([`policy_bench/runtime.py`](policy_bench/runtime.py)):

```python
class Policy(Protocol):
    obs_spec: ObsSpec        # cameras, proprio state dim, needs language?
    action_spec: ActionSpec  # action dim, chunk size, steps executed per chunk
    def reset(self) -> None: ...
    def act(self, obs: dict) -> np.ndarray: ...
```

- **`LeRobotPolicy`** adapts any LeRobot checkpoint (hub id or local folder): it reads the
  policy's config to fill `obs_spec` / `action_spec`, and runs its normalisation pre/post-processors.
- **`check_compat(policy, env.observation_space)`** fails *before* a rollout if the env can't feed
  the policy (missing camera, wrong state dimension) instead of producing a silent 0 % success rate.
- **`pb_eval.py`** is model-agnostic: it never imports ACT or diffusion code.

```text
$ python pb_eval.py --policy lerobot/diffusion_pusht --episodes 2
policy      : diffusion:lerobot/diffusion_pusht
obs_spec    : ObsSpec(images=('observation.image',), state_dim=2, language=False)
action_spec : ActionSpec(dim=2, chunk_size=16, n_action_steps=8)
```

Adding a model (SmolVLA, pi0 via openpi) = writing one adapter. The eval loop stays the same.

## Reproduce

```bash
./scripts/setup.sh                  # uv env, CUDA 12.8 wheels
source .venv/bin/activate
./scripts/train_act_pusht.sh        # ~40 min on an RTX 3060 Laptop, < 1 GB VRAM
./scripts/eval_all.sh               # both policies, same seeds, writes results/ + GIFs
```

## What I trained

**ACT (Action Chunking with Transformers)**: a ResNet-18 image encoder plus a transformer
encoder/decoder, trained as a conditional VAE. It predicts a *chunk* of future actions instead of
one action. Chunking shortens the effective decision horizon, which reduces compounding errors
(covariate shift) in behaviour cloning.

| Setting | Value | Why |
|---|---|---|
| Data | `lerobot/pusht`: 206 human demos, 96×96 image + 2-D agent position | |
| Chunk size / executed | 20 / 8 | ALOHA's default of 100 means 10 s open-loop at 10 Hz, too blind for PushT. 8 matches Diffusion Policy's re-planning rate |
| Batch × steps | 64 × 20 000 (≈ 50 epochs) | Budget run: 46 min on the laptop GPU, 0.95 GB VRAM |
| Loss | L1 on actions + KL (weight 10) | ACT defaults |

## Roadmap

- [x] PushT: ACT trained from scratch, Diffusion Policy reference, one runtime, same-seed eval
- [ ] Longer ACT run + Diffusion Policy trained from scratch; DDIM (10 steps) vs DDPM (100) latency
- [ ] **LIBERO** (Franka arm, language-conditioned): fine-tune **SmolVLA**, with ACT/DP baselines on the same suite
- [ ] `Pi0Adapter` via the openpi policy server (inference only)
- [ ] Ablations: front vs wrist vs both cameras, with or without proprio state, chunk size, image resolution
- [ ] Cross-embodiment: same task on a different arm in robosuite via an action adapter

## Credits

Built on [LeRobot](https://github.com/huggingface/lerobot) (policies, datasets, PushT env).
ACT: Zhao et al., 2023. Diffusion Policy: Chi et al., 2023. Pretrained reference checkpoint:
`lerobot/diffusion_pusht`.
