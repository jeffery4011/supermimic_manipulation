"""Prototype: render arbitrary (imagined) states with a second mjwarp Data, outside the env's own sensor pipeline.

1. Validity: write the env's own qpos/qvel into a second Data (same nworld) and check the rendered pixels equal
   the env's camera images.
2. Cost: time kinematics + refit_bvh + render for imagined batches B (state tensors written from torch).

Run from supermimic_manipulation/:  uv run python ../scripts/imagined_render.py --batches 64 256 1024
"""
import argparse, time
import mujoco_warp as mjw
import torch
import warp as wp
from clab.env.make import camera_images, make_env, reset_episodes
from clab.tasks import load_task

ap = argparse.ArgumentParser()
ap.add_argument("--task", default="square")
ap.add_argument("--num-envs", type=int, default=8)
ap.add_argument("--batches", type=int, nargs="+", default=[64, 256, 1024])
ap.add_argument("--width", type=int, default=320)
ap.add_argument("--height", type=int, default=180)
ap.add_argument("--cams", nargs="+", default=["overview", "env_camera", "wrist_camera"])
ap.add_argument("--data", nargs="+", default=["rgb", "depth"], help="rgb and/or depth")
ap.add_argument("--reps", type=int, default=5)
a = ap.parse_args()

env = make_env(load_task(a.task), num_envs=a.num_envs, device="cuda:0", cameras=True, width=a.width, height=a.height, controller="imp")
reset_episodes(env, list(range(a.num_envs)))
env.step(torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device))
sim = env.sim
ctx0 = sim._sensor_context
print("expanded model fields:", sim.expanded_fields)
sensors = [x for x in ctx0.camera_sensors if x.cfg.name in a.cams]
print("cameras:", [(s.cfg.name, s.cfg.width, s.cfg.height, s.cfg.data_types) for s in sensors])


def make_ctx(B):
    ref = sensors[0].cfg
    return mjw.create_render_context(
        mjm=sim.mj_model, nworld=B,
        cam_res=[(s.cfg.width, s.cfg.height) for s in sensors],
        render_rgb=["rgb" in a.data] * len(sensors),
        render_depth=["depth" in a.data] * len(sensors),
        use_textures=ref.use_textures, use_shadows=ref.use_shadows,
        enabled_geom_groups=sorted(ref.enabled_geom_groups),
        cam_active=[i in {s.camera_idx for s in sensors} for i in range(sim.mj_model.ncam)],
        use_precomputed_rays=True,
        render_seg=[False] * len(sensors),
        render_skybox=True, background_color=(0.1, 0.1, 0.2, 1.0))


def unpack(rc, B):
    packed = wp.to_torch(rc.rgb_data).view(torch.int32)  # (B, npix) ABGR packed
    r = (packed >> 16) & 255; g = (packed >> 8) & 255; b = packed & 255
    return torch.stack([r, g, b], -1).to(torch.uint8)


def render_states(model, data, rc, qpos, qvel, mpos=None, mquat=None):
    if mpos is not None:
        wp.to_torch(data.mocap_pos)[:] = mpos
        wp.to_torch(data.mocap_quat)[:] = mquat
    wp.to_torch(data.qpos)[:] = qpos
    wp.to_torch(data.qvel)[:] = qvel
    mjw.kinematics(model, data)
    mjw.camlight(model, data)
    mjw.refit_bvh(model, data, rc)
    mjw.render(model, data, rc)


model = sim.wp_model
sim.sense()  # re-render the env's own cameras at its current state (images may predate the last physics step)
torch.cuda.synchronize()
qpos0 = wp.to_torch(sim.wp_data.qpos).clone()
qvel0 = wp.to_torch(sim.wp_data.qvel).clone()
mpos0 = wp.to_torch(sim.wp_data.mocap_pos).clone()
mquat0 = wp.to_torch(sim.wp_data.mocap_quat).clone()
print('nmocap', mpos0.shape)

# --- 1. validity at B = num_envs
N = a.num_envs
d2 = mjw.put_data(sim.mj_model, sim.mj_data, nworld=N, nconmax=sim.cfg.nconmax, njmax=sim.cfg.njmax)
rc = make_ctx(N)
render_states(model, d2, rc, qpos0, qvel0, mpos0, mquat0)
torch.cuda.synchronize()
img = unpack(rc, N)
ref = camera_images(env)
adr = rc.rgb_adr.numpy().tolist()
for i, s in enumerate(sensors if 'rgb' in a.data else []):
    h, w = s.cfg.height, s.cfg.width
    mine = img[:, adr[i]:adr[i] + h * w].view(N, h, w, 3).float()
    theirs = ref[s.cfg.name].float()
    print('  corner pixel env', theirs[0,0,0].tolist(), 'mine', mine[0,0,0].tolist())
    diff = (mine - theirs).abs()
    diff_swapped = (mine.flip(-1) - theirs).abs().mean().item()
    print(f'  (channel-swapped mean diff {diff_swapped:.3f})')
    import cv2, numpy as np
    cv2.imwrite(f'../outputs/cmp_{s.cfg.name}.png', cv2.cvtColor(np.concatenate([theirs[0].byte().cpu().numpy(), mine[0].byte().cpu().numpy()], 1), cv2.COLOR_RGB2BGR))
    print(f"validity {s.cfg.name}: mean|diff|={diff.mean().item():.4f} max={diff.max().item():.0f} "
          f"frac_pixels_differing={(diff.sum(-1) > 0).float().mean().item():.4f}")

# --- 2. cost for imagined batches (states = env states tiled, plus noise on qpos to avoid caching effects)
can_scale = not sim.expanded_fields
print("can scale batch beyond num_envs:", can_scale)
for B in (a.batches if can_scale else []):
    d = mjw.put_data(sim.mj_model, sim.mj_data, nworld=B, nconmax=sim.cfg.nconmax, njmax=sim.cfg.njmax)
    rcB = make_ctx(B)
    reps = (B + N - 1) // N
    q = qpos0.repeat(reps, 1)[:B]; v = qvel0.repeat(reps, 1)[:B]
    mp = mpos0.repeat(reps, 1, 1)[:B]; mq = mquat0.repeat(reps, 1, 1)[:B]
    render_states(model, d, rcB, q, v, mp, mq)  # warm-up / compile
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(a.reps):
        render_states(model, d, rcB, q + 1e-3 * torch.randn_like(q), v, mp, mq)
    torch.cuda.synchronize()
    import subprocess; mem = subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits']).decode().strip()
    print(f"[{a.width}x{a.height} {a.cams} {a.data}] gpu_used_MiB={mem} B={B}: {(time.time()-t)/a.reps*1000:.1f} ms per render of {B} states ({len(sensors)} cameras)")
    del d, rcB
