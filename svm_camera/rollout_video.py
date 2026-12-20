"""Roll a trained visual actor out on held-out banana episodes and write one video per episode.

Each frame is a 2x2 grid: overview RGB | env-camera RGB / wrist depth (320x180, turbo colormap) | the exact 64x36
depth the actor sees (upscaled). Episodes run the training env without exploration noise and end at the first termination.

The policy is rolled out in one env at the training camera size; its (state, context) per step is then re-rendered at
320x180 by a second env's `ImaginationRenderer` (pixel-exact for the same state), so the video is sharp without
changing what the actor sees.

Run from supermimic_manipulation/ (needs ~2 GB of GPU memory):
  uv run python ../scripts/rollout_video.py --checkpoint ../runs/banana_visual_s0/model_004000.pt \
      --bank ../runs/banks/banana_heldout.pt --category 0 --episodes 4 --out ../outputs/video
"""
import argparse
import subprocess
from pathlib import Path

import cv2
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv

from clab.algorithms.supermimic.config import SuperMimicConfig
from clab.algorithms.supermimic.visual import VisualPolicy, image_channels, prepare_images, sensor_images
from clab.rl.adapter import KukaAdapter, _binding, capture_state
from clab.rl.env_cfg import make_train_env_cfg
from clab.rl.render import ImaginationRenderer

ap = argparse.ArgumentParser()
ap.add_argument("--checkpoint", type=Path, required=True)
ap.add_argument("--bank", type=Path, required=True)
ap.add_argument("--task", default="banana")
ap.add_argument("--category", type=int, default=0, help="reset category (0 = full task from the home pose)")
ap.add_argument("--episodes", type=int, default=4)
ap.add_argument("--max-steps", type=int, default=200, help="policy steps (20 Hz)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--start-offset", type=float, default=0.0,
                help="max random offset [deg] added to each of the 7 arm joints at the start (0 = the fixed home pose)")
ap.add_argument("--view", choices=("grid", "env_camera", "overview"), default="grid",
                help="grid = the 2x2 panel; otherwise one camera alone, rendered at --render-size")
ap.add_argument("--render-size", type=int, nargs=2, default=(320, 180), metavar=("W", "H"))
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
dev, N = "cuda:0", a.episodes

ckpt = torch.load(a.checkpoint, map_location=dev, weights_only=True)
cfg = SuperMimicConfig(**ckpt["config"])
assert cfg.visual, "checkpoint is not a visual actor"
size = (cfg.image_width, cfg.image_height)

# --- rollout env (the actor's camera size)
env = ManagerBasedRlEnv(make_train_env_cfg(a.task, N, a.bank, cameras=True, camera_size=size, seed=a.seed,
                                           forced_category=a.category,
                                           episode_seeds=list(range(1_000_000, 1_000_000 + N)) if a.start_offset > 0 else None),
                       device=dev)
KukaAdapter(env)
obs_dim, = env.observation_manager.group_obs_dim["actor"]
policy = VisualPolicy(obs_dim, env.action_manager.total_action_dim, (cfg.image_height, cfg.image_width), image_channels(cfg),
                      hidden=cfg.policy_hidden, amp=cfg.amp, cameras=len(cfg.cameras), teacher=cfg.teacher,
                      num_tasks=cfg.num_tasks).to(dev)
policy.actor.task_id = cfg.task_id
policy.load_state_dict(ckpt["agent"]["policy"])
policy.teacher_fraction = 0.0  # image-only, as deployed
policy.eval().requires_grad_(False)

if a.start_offset > 0:
    robot = env.scene["robot"]
    env.reset()  # populate the home-pose caches at the true home before perturbing
    arm_q = robot.indexing.joint_q_adr.long()[:7]
    base = robot.data.default_joint_pos.clone()
    lim = robot.data.soft_joint_pos_limits[0, :7]
    g = torch.Generator(dev).manual_seed(123)
    q = base[:, :7] + (torch.rand(N, 7, device=dev, generator=g) * 2 - 1) * np.deg2rad(a.start_offset)
    robot.data.default_joint_pos[:, :7] = torch.maximum(torch.minimum(q, lim[:, 1]), lim[:, 0])
observations, _ = env.reset()
if a.start_offset > 0:
    robot.data.default_joint_pos[:] = base
    print("start offsets [deg] from home, per episode:",
          [round(float(x), 1) for x in torch.rad2deg((env.sim.data.qpos[:, arm_q] - base[:, :7]).abs().max(1).values)])
states, contexts, policy_depth, success, done_at = [], [], [], [], [None] * N
for t in range(a.max_steps):
    state, context = capture_state(env)
    seen_now = {n: {k: v.clone() for k, v in d.items()} for n, d in sensor_images(env.scene.sensors, cfg).items()}
    with torch.no_grad():
        action = policy(observations["actor"], prepare_images(seen_now, cfg))
    states.append(state.clone()); contexts.append(context.clone()); policy_depth.append(seen_now)
    observations, reward, terminated, truncated, extras = env.step(action)
    succ = env.termination_manager.get_term("success").clone()
    success.append(succ)
    for i in range(N):
        if done_at[i] is None and bool((terminated | truncated)[i]):
            done_at[i] = t
    if all(d is not None for d in done_at):
        break
T = len(states)
print("steps recorded:", T, "episode end step per env:", done_at)
print("success at end per env:", [bool(any(s[i] for s in success)) for i in range(N)])
del env
torch.cuda.empty_cache()

# --- re-render the recorded states at 320x180
env2 = ManagerBasedRlEnv(make_train_env_cfg(a.task, N, a.bank, cameras=True, camera_size=tuple(a.render_size), seed=a.seed,
                                            forced_category=a.category), device=dev)
KukaAdapter(env2)
renderer = ImaginationRenderer(env2, _binding(env2), batch=N, cameras=("overview", "env_camera", "wrist_camera"),
                               data=("rgb", "depth"))


def colorize(depth, near, far):
    d = depth[..., 0].float().cpu().numpy()
    valid = (d > 0) & np.isfinite(d)
    u8 = (np.clip((np.where(valid, d, far) - near) / (far - near), 0, 1) * 255).astype(np.uint8)
    out = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)
    out[~valid] = 0
    return out


def label(img, text):
    cv2.putText(img, text, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(img, text, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return img


frames = [[] for _ in range(N)]
for t in range(T):
    out = renderer.render(states[t], contexts[t])
    for i in range(N):
        if done_at[i] is not None and t > done_at[i]:
            continue  # the env auto-resets at termination: later states belong to the next episode
        overview = cv2.cvtColor(out["overview"]["rgb"][i].cpu().numpy(), cv2.COLOR_RGB2BGR)
        envcam = cv2.cvtColor(out["env_camera"]["rgb"][i].cpu().numpy(), cv2.COLOR_RGB2BGR)
        wrist = colorize(out["wrist_camera"]["depth"][i], cfg.depth_near, cfg.depth_far)
        views = []
        for name in cfg.cameras:
            if cfg.modality == "rgb":
                v = cv2.cvtColor(policy_depth[t][name]["rgb"][i].cpu().numpy(), cv2.COLOR_RGB2BGR)
            else:
                v = colorize(policy_depth[t][name]["depth"][i], cfg.depth_near, cfg.depth_far)
            views.append(cv2.resize(v, (320 // len(cfg.cameras), 180), interpolation=cv2.INTER_NEAREST))
        seen = np.hstack(views)
        ok = bool(success[t][i])
        if a.view != "grid":
            single = overview if a.view == "overview" else envcam
            frames[i].append(label(single, f"{a.view}   t={t / 20:.1f}s" + ("   SUCCESS" if ok else "")))
            continue
        grid = np.vstack((
            np.hstack((label(overview, f"overview  t={t / 20:.1f}s"), label(envcam, "env camera"))),
            np.hstack((label(wrist, "wrist depth 320x180"), label(seen, f"actor input {cfg.modality} {size[0]}x{size[1]} " + "+".join(c[:3] for c in cfg.cameras)
                                                                  + ("  SUCCESS" if ok else "")))),
        ))
        frames[i].append(grid)

for i in range(N):
    raw = a.out / f"episode{i}_raw.mp4"
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), 20, (frames[i][0].shape[1], frames[i][0].shape[0]))
    for f in frames[i]:
        writer.write(f)
    writer.release()
    final = a.out / f"banana_wrist_depth_ep{i}.mp4"  # re-encode to H.264 so browsers/Discord play it
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", "26", str(final)], check=True)
    raw.unlink()
    print("wrote", final, len(frames[i]), "frames", final.stat().st_size // 1024, "KiB")
