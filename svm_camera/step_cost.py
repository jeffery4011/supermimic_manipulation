"""Real-env step time with cameras off vs a small camera on (zero actions, `square`).

Run from supermimic_manipulation/:  uv run python ../scripts/step_cost.py --num-envs 1024 --cams none|wrist64 ...
"""
import argparse, time
import torch
from clab.env.make import make_env, reset_episodes
from clab.tasks import load_task

ap = argparse.ArgumentParser()
ap.add_argument("--task", default="square")
ap.add_argument("--num-envs", type=int, default=1024)
ap.add_argument("--cams", choices=["none", "all"], default="none")
ap.add_argument("--width", type=int, default=64)
ap.add_argument("--height", type=int, default=36)
ap.add_argument("--steps", type=int, default=30)
a = ap.parse_args()
env = make_env(load_task(a.task), num_envs=a.num_envs, device="cuda:0", cameras=a.cams == "all",
               width=a.width, height=a.height, controller="imp")
reset_episodes(env, list(range(a.num_envs)))
act = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
for _ in range(5):
    env.step(act)
torch.cuda.synchronize(); t = time.time()
for _ in range(a.steps):
    env.step(act)
torch.cuda.synchronize()
print(f"RESULT cams={a.cams} {a.width}x{a.height} envs={a.num_envs}: {(time.time()-t)/a.steps*1000:.1f} ms/step")
