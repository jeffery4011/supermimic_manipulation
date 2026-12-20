"""Render the wrist and env cameras at each banana reset category (task stages) and save one labelled gallery image.

Rows: the reset categories (full_task/approach, pre_grasp, grasped_on_table, grasped_in_air, over_plate).
Columns: env camera RGB | wrist RGB | wrist depth (turbo colormap, near 0.1 m .. far 1.5 m as the actor sees it).

Run from supermimic_manipulation/:  uv run python ../scripts/camera_gallery.py --bank ../runs/banks/banana_heldout.pt --out ../outputs/gallery.png
"""
import argparse

import cv2
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv

from clab.rl.adapter import KukaAdapter
from clab.rl.env_cfg import make_train_env_cfg

ap = argparse.ArgumentParser()
ap.add_argument("--bank", required=True)
ap.add_argument("--task", default="banana")
ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=int, default=3)
ap.add_argument("--near", type=float, default=0.1)
ap.add_argument("--far", type=float, default=1.5)
a = ap.parse_args()

names = ["full task (home pose)", "approach", "pre-grasp", "grasped on table", "grasped in air", "over plate"]
n = len(names)
bank = torch.load(a.bank, weights_only=True, map_location="cpu")
print("bank categories:", bank["categories"])
cfg = make_train_env_cfg(a.task, n, a.bank, cameras=True, camera_size=(320, 180), seed=a.seed,
                         forced_category=list(range(n)))
env = ManagerBasedRlEnv(cfg, device="cuda:0")
KukaAdapter(env)
env.reset()
env.step(torch.zeros(n, env.action_manager.total_action_dim, device="cuda:0"))
env.sim.sense()
torch.cuda.synchronize()
sensors = env.scene.sensors
env_rgb = sensors["env_camera"].data.rgb
wrist_rgb = sensors["wrist_camera"].data.rgb
wrist_depth = sensors["wrist_camera"].data.depth


def colorize(d):
    d = d[..., 0].float().cpu().numpy()
    valid = (d > 0) & np.isfinite(d)
    u8 = (np.clip((np.where(valid, d, a.far) - a.near) / (a.far - a.near), 0, 1) * 255).astype(np.uint8)
    out = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)
    out[~valid] = 0
    return out


def tag(img, text):
    cv2.putText(img, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(img, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return img


rows = []
for i in range(n):
    e = cv2.cvtColor(env_rgb[i].cpu().numpy(), cv2.COLOR_RGB2BGR)
    w = cv2.cvtColor(wrist_rgb[i].cpu().numpy(), cv2.COLOR_RGB2BGR)
    d = colorize(wrist_depth[i])
    rows.append(np.hstack((tag(e, names[i] + ": env camera"), tag(w, "wrist RGB"), tag(d, "wrist depth"))))
cv2.imwrite(a.out, np.vstack(rows))
print("wrote", a.out, np.vstack(rows).shape)
