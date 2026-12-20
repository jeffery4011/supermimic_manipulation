"""Check ImaginationRenderer against the env's own cameras on real banana states from the training env.

Run from supermimic_manipulation/:  uv run python ../scripts/state_render_check.py --bank ../runs/banana_bank_tiny.pt
"""
import argparse
import torch
from mjlab.envs import ManagerBasedRlEnv

from clab.rl.adapter import KukaAdapter, _binding, capture_state
from clab.rl.env_cfg import make_train_env_cfg
from clab.rl.render import ImaginationRenderer
from clab.env.make import camera_images

ap = argparse.ArgumentParser()
ap.add_argument("--task", default="banana")
ap.add_argument("--bank", required=True)
ap.add_argument("--num-envs", type=int, default=8)
ap.add_argument("--width", type=int, default=320)
ap.add_argument("--height", type=int, default=180)
ap.add_argument("--steps", type=int, default=30)
a = ap.parse_args()

cfg = make_train_env_cfg(a.task, a.num_envs, a.bank, cameras=True, camera_size=(a.width, a.height))
env = ManagerBasedRlEnv(cfg, device="cuda:0")
adapter = KukaAdapter(env)
env.reset()
gen = torch.Generator(env.device).manual_seed(0)
dim = env.action_manager.total_action_dim
for t in range(a.steps):
    env.step(0.3 * torch.randn(env.num_envs, dim, device=env.device, generator=gen))
env.sim.sense()                                  # cameras at the env's current state
torch.cuda.synchronize()
state, context = capture_state(env)
binding = _binding(env)
print("state", tuple(state.shape), "context", tuple(context.shape), "fixture", binding.fixture_name)
print("expanded fields:", sorted(env.sim.expanded_fields))
renderer = ImaginationRenderer(env, binding, batch=a.num_envs)
out = renderer.render(state, context)
ref = camera_images(env)
for name, images in out.items():
    d = (images["rgb"].float() - ref[name].float()).abs()
    print(f"{name}: mean|diff|={d.mean().item():.4f} max={d.max().item():.0f} "
          f"frac_pixels_differing={(d.sum(-1) > 0).float().mean().item():.4f}")

# --- cost with the real assembler: wrist depth, tiled states, batch != num_envs
import time
for B in (1024, 2048):
    r = ImaginationRenderer(env, binding, batch=B, cameras=("wrist_camera",), data=("depth",))
    reps = (B + a.num_envs - 1) // a.num_envs
    s, c = state.repeat(reps, 1)[:B], context.repeat(reps, 1)[:B]
    r.render(s, c); torch.cuda.synchronize(); t = time.time()
    for _ in range(5):
        r.render(s + 1e-3 * torch.randn_like(s), c)
    torch.cuda.synchronize()
    print(f"BENCH B={B}: {(time.time()-t)/5*1000:.1f} ms (wrist depth, {env.scene.sensors['wrist_camera'].cfg.width}x{env.scene.sensors['wrist_camera'].cfg.height})")
