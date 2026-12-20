"""Smoke test: build a supermimic_manipulation task with cameras, step it, save images, report GPU memory/speed.

Run from supermimic_manipulation/:  uv run python ../scripts/smoke_cameras.py --task square --num-envs 4
"""
import argparse, time
from pathlib import Path
import numpy as np, torch, cv2
from clab.env.make import camera_images, make_env, reset_episodes
from clab.tasks import load_task

ap = argparse.ArgumentParser()
ap.add_argument("--task", default="square")
ap.add_argument("--num-envs", type=int, default=4)
ap.add_argument("--steps", type=int, default=20)
ap.add_argument("--out", default="../outputs/smoke")
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

env = make_env(load_task(a.task), num_envs=a.num_envs, device="cuda:0", cameras=True, controller="imp")
reset_episodes(env, list(range(a.num_envs)))
print("after build/reset: allocated GB", torch.cuda.memory_allocated() / 1e9,
      "peak GB", torch.cuda.max_memory_allocated() / 1e9)
act = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
t = time.time()
for _ in range(a.steps):
    env.step(act)
torch.cuda.synchronize()
dt = (time.time() - t) / a.steps
print(f"step time {dt*1000:.1f} ms (incl. camera render) for {a.num_envs} envs")
imgs = camera_images(env)
for name, im in imgs.items():
    im = im.cpu().numpy()
    print(name, im.shape, im.dtype, "mean", im.mean())
    cv2.imwrite(str(out / f"{a.task}_{name}.png"), cv2.cvtColor(np.concatenate(list(im), 1), cv2.COLOR_RGB2BGR))
print("peak GB", torch.cuda.max_memory_allocated() / 1e9)
