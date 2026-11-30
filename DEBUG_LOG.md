# Debug log

Real problems hit while building this, and how they were fixed. Newest last.

## 2026-11-30: first setup (LeRobot 0.7.0, RTX 3060 Laptop 6 GB)

**1. Only ~5 GB free disk, and PyTorch + CUDA wheels are ~4 GB.**
Used `uv`, which hard-links wheels from its cache instead of copying them. Pinned
`torch==2.11.0` / `torchvision==0.26.0` (cu128) because that pair was already cached.
My first pin (`torch 2.10` + `torchvision 0.26`) was unsatisfiable: torchvision 0.26 requires torch 2.11.
→ Lesson: torch and torchvision versions are locked pairs; pin both from the compatibility table.

**2. `ImportError: 'diffusers' is required` when loading `lerobot/diffusion_pusht`.**
LeRobot 0.7 splits dependencies into extras. Diffusion Policy needs `lerobot[diffusion]`.

**3. `ImportError: 'accelerate' is required` on the first `lerobot-train`.**
Training needs `lerobot[training]`. Final install: `lerobot[pusht,diffusion,training]`.

**4. CLI flags from older tutorials don't exist any more.**
`--eval_freq` and `--wandb.enable` → `unrecognized arguments`. In 0.7 they are
`--env_eval_freq` and `--trackio.enable`. Checked `lerobot-train --help` instead of trusting blog posts.

**5. Headless rendering.** Set `MUJOCO_GL=egl` so the simulators render without a display.
Sanity check before training anything: evaluated the pretrained `lerobot/diffusion_pusht`
(8/10 successes), which shows the env, rendering and GPU path all work. That way a later failure
can be blamed on *my* training, not the setup.

**6. Picking ACT's chunk size for PushT.**
ACT's default `chunk_size=100` / `n_action_steps=100` comes from ALOHA (50 Hz, long bimanual motions).
PushT runs at 10 Hz and needs reactive corrections when the T slides, and executing 100 actions
open-loop means 10 s blind. Used `chunk_size=20`, `n_action_steps=8` (similar to Diffusion Policy's
horizon 16 / 8 executed) so both policies re-plan at the same rate, which makes the comparison fair.

**7. Measured cost before the real run.**
A 300-step probe: ~13.5 steps/s at batch 32, 0.95 GB VRAM. The 6 GB GPU is not the bottleneck,
so the real run used batch 64 × 20k steps (~40 min).
Running an eval on the same GPU at the same time halved training speed (8.6 → 4.3 steps/s);
evals are scheduled after training now.

**8. Diffusion Policy inference is slow on this laptop.**
100 DDPM denoising steps per action chunk → ~10 s per episode in LeRobot's batched eval
(10 envs at once), and 52.6 s per episode in my one-env-at-a-time runtime (50 episodes = 44 min). ACT needs one forward pass per chunk. That is a real deployment
trade-off: diffusion handles multimodal demos better, ACT is far cheaper at inference.
Next: try DDIM with ~10 steps for Diffusion Policy.

**9. First result: ACT 10 % vs Diffusion 64 %. Read it carefully, don't oversell it.**
ACT's loss fell nicely (13.4 → 0.075) but success is only 10 %. *Loss going down ≠ task success.*
Mean max coverage (0.63) shows it gets close and fails the precise final alignment.
Not yet a fair comparison: my ACT got a 46 min budget, the diffusion checkpoint is fully trained.
Next: train Diffusion Policy myself with the same budget, then run a longer ACT run and a KL-weight sweep.
Also: a progress bar for `pb_eval.py` (I filtered per-episode lines and was blind during a 44-minute eval).
