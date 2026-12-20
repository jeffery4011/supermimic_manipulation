"""Held-out success of a visual actor when one camera's image is replaced by a constant grey frame.

Tells which camera the policy relies on. Conditions: both cameras, env camera blanked, wrist camera blanked.
Same episodes (same seeds) in every condition. Run from supermimic_manipulation/:
  uv run python ../scripts/camera_ablation.py --checkpoint ../runs/banana_teacher_2cam_s0/model_003000.pt \
      --bank ../runs/banks/banana_heldout.pt --categories 3 5 --episodes 32
"""
import argparse
import json

import torch
from mjlab.envs import ManagerBasedRlEnv

from clab.algorithms.supermimic.config import SuperMimicConfig
from clab.algorithms.supermimic.visual import VisualPolicy, image_channels, prepare_images, sensor_images
from clab.rl.adapter import KukaAdapter
from clab.rl.env_cfg import make_train_env_cfg

ap = argparse.ArgumentParser()
ap.add_argument("--checkpoint", required=True)
ap.add_argument("--bank", required=True)
ap.add_argument("--task", default="banana")
ap.add_argument("--categories", type=int, nargs="+", default=[3, 5])
ap.add_argument("--episodes", type=int, default=32)
ap.add_argument("--max-steps", type=int, default=200)
ap.add_argument("--teacher-only", action="store_true",
                help="act through the privileged state encoder (object poses) instead of the images")
ap.add_argument("--out")
a = ap.parse_args()
dev = "cuda:0"
ckpt = torch.load(a.checkpoint, map_location=dev, weights_only=True)
cfg = SuperMimicConfig(**ckpt["config"])
N = a.episodes
results = {}
for cat in a.categories:
    env = ManagerBasedRlEnv(make_train_env_cfg(a.task, N, a.bank, cameras=True, camera_size=(cfg.image_width, cfg.image_height),
                                               seed=0, forced_category=cat), device=dev)
    KukaAdapter(env)
    obs_dim, = env.observation_manager.group_obs_dim["actor"]
    policy = VisualPolicy(obs_dim, env.action_manager.total_action_dim, (cfg.image_height, cfg.image_width),
                          image_channels(cfg), hidden=cfg.policy_hidden, amp=cfg.amp, cameras=len(cfg.cameras),
                          teacher=cfg.teacher).to(dev)
    policy.load_state_dict(ckpt["agent"]["policy"])
    policy.teacher_fraction = 0.0
    policy.eval().requires_grad_(False)
    conditions = ((("teacher path", None),) if a.teacher_only else
                  (("both", None), ("env blanked", "env_camera"), ("wrist blanked", "wrist_camera")))
    if a.teacher_only:
        policy.teacher_fraction = 1.0
    for condition, blank in conditions:
        observations, _ = env.reset(seed=0)
        done = torch.zeros(N, dtype=torch.bool, device=dev)
        ok = torch.zeros(N, dtype=torch.bool, device=dev)
        for _ in range(a.max_steps):
            images = sensor_images(env.scene.sensors, cfg)
            if blank is not None:
                images = {n: ({k: torch.full_like(v, 128 if v.dtype == torch.uint8 else 0) for k, v in d.items()}
                              if n == blank else d) for n, d in images.items()}
            with torch.no_grad():
                action = policy(observations["actor"], prepare_images(images, cfg))
            observations, _, terminated, truncated, _ = env.step(action)
            finishing = ~done & (terminated | truncated)
            ok |= finishing & env.termination_manager.get_term("success")
            done |= finishing
            if done.all():
                break
        results[f"cat{cat} {condition}"] = int(ok.sum())
        print(f"category {cat} | {condition:14s}: {int(ok.sum())}/{N} success", flush=True)
    env.close()
if a.out:
    json.dump(results, open(a.out, "w"), indent=1)
