"""One image-only policy for several tasks, distilled from per-task state-based teachers (DAgger on real physics).

Teachers: the working plain SuperMimic state policies (banana, box_in_bin). Student: the visual actor (env + wrist RGB
128x72 + proprioception) plus a learned task embedding; the object columns of the observation are never read.
Each iteration, per task: roll the student (mixed with its teacher by `beta`, decayed to 0) in that task's env for T
steps, label every visited state with the teacher's action on the same observation, store (obs, images, label) in a
per-task ring buffer; then regress the student on batches from all tasks. No world model, no reward.
Writes one checkpoint per task (identical student weights, that task's `task`/`task_id`) in the repo's format, so
`clab eval policy` / scripts/eval_visual.sh evaluate it unchanged.

Run from supermimic_manipulation/:
  uv run python ../scripts/distill_multitask.py --tasks banana box_in_bin \
      --teachers ../runs/banana_state_diag_s0/model_004000.pt ../runs/box_in_bin_state_s0_resumed/model_005000.pt \
      --template ../runs/banana_student_warm_s0/model_002000.pt --out ../runs/multitask_s0 --iterations 3000
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv

from clab.algorithms.supermimic.config import SuperMimicConfig
from clab.algorithms.supermimic.networks import Policy
from clab.algorithms.supermimic.visual import VisualPolicy, image_channels, prepare_images, sensor_images
from clab.rl.adapter import KukaAdapter
from clab.rl.env_cfg import make_train_env_cfg

ap = argparse.ArgumentParser()
ap.add_argument("--tasks", nargs="+", required=True)
ap.add_argument("--teachers", nargs="+", type=Path, required=True)
ap.add_argument("--banks", nargs="+", type=Path, help="training reset banks (default runs/banks/<task>_train.pt)")
ap.add_argument("--template", type=Path, required=True, help="a visual checkpoint whose config fixes cameras/size/hidden")
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--iterations", type=int, default=3000)
ap.add_argument("--envs", type=int, default=384, help="worlds per task")
ap.add_argument("--steps", type=int, default=8, help="env steps per task per iteration")
ap.add_argument("--grad-steps", type=int, default=12)
ap.add_argument("--batch", type=int, default=256, help="samples per task per gradient step")
ap.add_argument("--buffer", type=int, default=24000, help="ring-buffer samples per task")
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--beta-iterations", type=int, default=600, help="teacher mixing decays 1 -> 0 over this many iterations")
ap.add_argument("--norm-iterations", type=int, default=300, help="student observation statistics update this long")
ap.add_argument("--noise", type=float, default=0.05, help="Gaussian action noise on executed actions")
ap.add_argument("--save-every", type=int, default=500)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--resume", type=Path, help="a checkpoint of THIS script (any task's file) to continue from")
a = ap.parse_args()
assert len(a.tasks) == len(a.teachers)
dev, K, N = "cuda:0", len(a.tasks), a.envs
a.out.mkdir(parents=True, exist_ok=True)
torch.manual_seed(a.seed)

template = torch.load(a.template, map_location="cpu", weights_only=True)
cfg_dict = dict(template["config"])
cfg_dict.update(teacher=False, teacher_only=False, visual=True, num_tasks=K)
cfg = SuperMimicConfig(**cfg_dict)
size = (cfg.image_width, cfg.image_height)

envs, teachers, tmeta = [], [], []
for k, task in enumerate(a.tasks):
    bank = a.banks[k] if a.banks else Path(f"../runs/banks/{task}_train.pt")
    env = ManagerBasedRlEnv(make_train_env_cfg(task, N, bank, cameras=True, camera_size=size, seed=a.seed + k), device=dev)
    KukaAdapter(env)
    envs.append(env)
    state = torch.load(a.teachers[k], map_location=dev, weights_only=True)
    assert state["task"] == task and not SuperMimicConfig(**state["config"]).visual, "teacher must be state-only"
    obs_dim, = env.observation_manager.group_obs_dim["actor"]
    action_dim = env.action_manager.total_action_dim
    teacher = Policy(obs_dim, action_dim, SuperMimicConfig(**state["config"]).policy_hidden,
                     amp=SuperMimicConfig(**state["config"]).amp).to(dev)
    teacher.load_state_dict(state["agent"]["policy"], strict=True)
    teacher.eval().requires_grad_(False)
    teachers.append(teacher)
    tmeta.append({k_: v for k_, v in state.items() if k_ not in ("agent", "config", "rng")})
    print(f"task {k} {task}: obs {obs_dim} action {action_dim}, teacher {a.teachers[k].name}", flush=True)
assert all(e.observation_manager.group_obs_dim["actor"] == envs[0].observation_manager.group_obs_dim["actor"] for e in envs)

policy = VisualPolicy(obs_dim, action_dim, (cfg.image_height, cfg.image_width), image_channels(cfg),
                      hidden=cfg.policy_hidden, amp=cfg.amp, cameras=len(cfg.cameras), teacher=False,
                      num_tasks=K).to(dev)
opt = torch.optim.AdamW(policy.parameters(), lr=a.lr, weight_decay=1e-4)
start_it = 0
if a.resume:
    saved = torch.load(a.resume, map_location=dev, weights_only=True)
    policy.load_state_dict(saved["agent"]["policy"])
    start_it = saved["iteration"]
    print("resumed from", a.resume, "at iteration", start_it, flush=True)
total = a.iterations
print(f"student parameters {sum(p.numel() for p in policy.parameters()) / 1e6:.2f}M, tasks {a.tasks}", flush=True)

# --- per-task ring buffers
buf = []
for k in range(K):
    sample_imgs = sensor_images(envs[k].scene.sensors, cfg)
    buf.append(dict(
        obs=torch.zeros(a.buffer, obs_dim, device=dev),
        label=torch.zeros(a.buffer, action_dim, device=dev),
        rgb=[torch.zeros(a.buffer, *sample_imgs[c]["rgb"].shape[1:], dtype=sample_imgs[c]["rgb"].dtype, device=dev)
             for c in cfg.cameras],
        ptr=0, size=0,
    ))
print("rgb buffer layout", [tuple(r.shape[1:]) + (str(r.dtype),) for r in buf[0]["rgb"]], flush=True)


def push(k, obs, imgs, label):
    b, n = buf[k], obs.shape[0]
    idx = (b["ptr"] + torch.arange(n, device=dev)) % a.buffer
    b["obs"][idx], b["label"][idx] = obs, label
    for cam, store in zip(cfg.cameras, b["rgb"], strict=True):
        store[idx] = imgs[cam]["rgb"]
    b["ptr"] = (b["ptr"] + n) % a.buffer
    b["size"] = min(b["size"] + n, a.buffer)


def sample(k, n):
    b = buf[k]
    idx = torch.randint(0, b["size"], (n,), device=dev)
    return b["obs"][idx], {c: {"rgb": store[idx]} for c, store in zip(cfg.cameras, b["rgb"], strict=True)}, b["label"][idx]


observations = [env.reset()[0] for env in envs]
ctrl = [torch.ones(N, 1, dtype=torch.bool, device=dev) for _ in range(K)]  # True: the teacher drives this world
stats = [{"done": 0, "ok": 0} for _ in range(K)]
t0, step_count = time.time(), 0
for it in range(start_it + 1, total + 1):
    beta = max(0.0, 1.0 - it / a.beta_iterations)
    policy.train()
    # ---- collect
    for k in range(K):
        env, teacher = envs[k], teachers[k]
        policy.actor.task_id = k
        for _ in range(a.steps):
            obs = observations[k]["actor"]
            imgs = sensor_images(env.scene.sensors, cfg)
            with torch.no_grad():
                t_act = teacher(obs)
                if it <= a.norm_iterations:
                    policy.obs_norm.update(obs)
                s_act = policy(obs, prepare_images(imgs, cfg)) if beta < 1.0 else t_act
            push(k, obs, {c: {"rgb": imgs[c]["rgb"].clone()} for c in cfg.cameras}, t_act)
            if step_count % 10 == 0:  # re-draw who drives each world (held for 10 steps, so motion stays smooth)
                ctrl[k] = torch.rand(N, 1, device=dev) < beta
            act = torch.where(ctrl[k], t_act, s_act) + a.noise * torch.randn_like(t_act)
            observations[k], _, terminated, truncated, _ = env.step(act)
            finished = terminated | truncated
            if beta == 0.0 and finished.any():
                stats[k]["done"] += int(finished.sum())
                stats[k]["ok"] += int((finished & env.termination_manager.get_term("success")).sum())
            step_count += 1
    # ---- learn
    lr = a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * it / total)))
    for g in opt.param_groups:
        g["lr"] = lr
    losses = [0.0] * K
    for _ in range(a.grad_steps):
        loss = 0.0
        for k in range(K):
            obs_b, imgs_b, label_b = sample(k, a.batch)
            policy.actor.task_id = k
            pred = policy(obs_b, prepare_images(imgs_b, cfg))
            lk = torch.nn.functional.mse_loss(pred, label_b)
            loss = loss + lk / K
            losses[k] += float(lk.detach()) / a.grad_steps
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
    if it % 10 == 0 or it == start_it + 1:
        rates = [f"{s['ok']}/{s['done']}" if s["done"] else "-" for s in stats]
        print(f"it {it} beta {beta:.2f} lr {lr:.2e} loss {[round(x, 4) for x in losses]} student episodes ok "
              f"{dict(zip(a.tasks, rates, strict=True))} wall {(time.time() - t0) / 60:.1f}min "
              f"peakMiB {torch.cuda.max_memory_allocated() // 2**20}", flush=True)
        stats = [{"done": 0, "ok": 0} for _ in range(K)]
    if it % a.save_every == 0 or it == total:
        for k, task in enumerate(a.tasks):
            ck = dict(tmeta[k])
            ck.update(config={**cfg_dict, "task_id": k}, agent={"policy": policy.state_dict()}, iteration=it)
            torch.save(ck, a.out / f"model_{it:06d}_{task}.pt")
        json.dump({"iteration": it, "tasks": a.tasks}, open(a.out / "last.json", "w"))
        print("saved", it, flush=True)
