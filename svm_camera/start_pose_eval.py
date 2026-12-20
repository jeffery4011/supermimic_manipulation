"""Held-out success from the home pose when the ARM'S START JOINTS are perturbed (the policy was trained on one fixed home).

Per condition: every world's 7 arm joints get an independent uniform offset in [-s, +s] degrees (clipped to the joint
limits), on top of the usual random banana/plate layout. Layouts are identical across conditions (same episode seeds).
Optionally records a video of the first episodes. Run from supermimic_manipulation/:
  uv run python ../scripts/start_pose_eval.py --checkpoint ../runs/banana_student_warm_s0/model_002000.pt \
      --bank ../runs/banks/banana_heldout.pt --sigmas 0 5 10 20 --episodes 64 --out ../runs/start_pose_eval.json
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
ap.add_argument("--sigmas", type=float, nargs="+", default=[0, 5, 10, 20], help="max joint offset in degrees")
ap.add_argument("--episodes", type=int, default=64)
ap.add_argument("--max-steps", type=int, default=300)
ap.add_argument("--seed", type=int, default=1_000_000)
ap.add_argument("--out")
a = ap.parse_args()
dev, N = "cuda:0", a.episodes

ckpt = torch.load(a.checkpoint, map_location=dev, weights_only=True)
cfg = SuperMimicConfig(**ckpt["config"])
env = ManagerBasedRlEnv(make_train_env_cfg(a.task, N, a.bank, cameras=True, camera_size=(cfg.image_width, cfg.image_height),
                                           seed=0, forced_category=0,
                                           episode_seeds=list(range(a.seed, a.seed + N))), device=dev)
KukaAdapter(env)
obs_dim, = env.observation_manager.group_obs_dim["actor"]
policy = VisualPolicy(obs_dim, env.action_manager.total_action_dim, (cfg.image_height, cfg.image_width),
                      image_channels(cfg), hidden=cfg.policy_hidden, amp=cfg.amp, cameras=len(cfg.cameras),
                      teacher=cfg.teacher, num_tasks=cfg.num_tasks).to(dev)
policy.actor.task_id = cfg.task_id
policy.load_state_dict(ckpt["agent"]["policy"])
policy.teacher_fraction = 0.0
policy.eval().requires_grad_(False)

robot = env.scene["robot"]
arm_q = robot.indexing.joint_q_adr.long()[:7]  # the 7 arm joints' qpos addresses
arm_ids = torch.arange(7, device=dev)
limits = robot.data.soft_joint_pos_limits[0, :7]
base = robot.data.default_joint_pos.clone()
env.reset()  # populate the home-pose caches (prop placement keeps clear of the fingers at the TRUE home)
g = torch.Generator(dev).manual_seed(123)
unit = torch.rand(N, 7, device=dev, generator=g) * 2 - 1  # same offsets pattern in every condition
results = {}
for sigma in a.sigmas:
    q = base[:, :7] + unit * torch.deg2rad(torch.tensor(sigma, device=dev))
    robot.data.default_joint_pos[:, :7] = torch.maximum(torch.minimum(q, limits[:, 1]), limits[:, 0])
    observations, _ = env.reset()
    robot.data.default_joint_pos[:] = base
    start = env.sim.data.qpos[:, arm_q].clone()
    moved = torch.rad2deg((start - start[0]).abs()).max(1).values.mean().item()
    done = torch.zeros(N, dtype=torch.bool, device=dev)
    ok = torch.zeros(N, dtype=torch.bool, device=dev)
    stopped = torch.zeros(N, dtype=torch.bool, device=dev)
    for _ in range(a.max_steps):
        images = sensor_images(env.scene.sensors, cfg)
        with torch.no_grad():
            action = policy(observations["actor"], prepare_images(images, cfg))
        observations, _, terminated, truncated, _ = env.step(action)
        finishing = ~done & (terminated | truncated)
        success = env.termination_manager.get_term("success")
        ok |= finishing & success
        stopped |= finishing & ~success & terminated
        done |= finishing
        if done.all():
            break
    results[f"+-{sigma:g} deg"] = {"success": int(ok.sum()), "stopped_or_failed_terminal": int(stopped.sum()),
                                  "episodes": N, "mean_max_offset_deg_vs_ep0": round(moved, 2)}
    print(f"start offset +-{sigma:g} deg: {int(ok.sum())}/{N} success, {int(stopped.sum())} terminated without success, "
          f"mean max joint offset vs episode 0 = {moved:.1f} deg", flush=True)
env.close()
if a.out:
    json.dump(results, open(a.out, "w"), indent=1)
