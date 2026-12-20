# Findings

## Verified by running (RTX 4080 SUPER 16 GB, WSL, 2026-12-17)
supermimic_manipulation @ 89eb1c9 (task `square`, `make_env(..., cameras=True, controller="imp")`):
- Three cameras render correctly (wrist, env, overview; 180x320 RGB uint8); distinct layouts per world.
- Zero-action stepping, 3 cameras on, step time / peak nvidia-smi memory (includes ~1.4 GB used by Windows):
  - 64 envs: 184 ms, 2.3 GB
  - 256 envs: 247 ms, 3.7 GB
  - 1024 envs: 545 ms, 9.1 GB  (~7 MiB per env marginal)
- Extrapolation (not measured): 4096 envs would need ~30 GB, so does not fit; roughly 1.5-1.9k envs is the ceiling on 16 GB.
  SuperVisualMimic trains with 4096 envs, and half of them render depth.
- torch.cuda.memory_allocated() misses Warp allocations; use nvidia-smi.

## Imagined-state rendering prototype (scripts/imagined_render.py, run 2026-12-17)
A second `mjwarp.Data` (nworld=B) + its own render context, fed qpos/qvel/mocap from torch, then
`kinematics -> camlight -> refit_bvh -> render`, using the env's own `wp_model`. No env step involved.
- Validity: with the env's own state written in, all 3 cameras are pixel-identical to the env's images
  (mean|diff|=0, 8 worlds). Two traps found: mocap_pos/mocap_quat must be copied (fixtures like the peg are mocap
  bodies) and the clab env's background is (0.1,0.1,0.2), not mjlab's default black.
- Cost, 3 cameras at 320x180 RGB+depth, per call: B=64 24 ms, 256 41 ms, 512 77 ms, 1024 150 ms (~0.15 ms/state).
- Rough implication (extrapolated, not measured): SVM-style imagination of 2048 visual rollouts x 32 steps = ~65k
  renders/iteration, ~10 s with these 3 cameras, vs 1.4-3.5 s/iteration for the state-only run. One small camera
  (e.g. 64x64 depth) should be far cheaper; needs measuring. Model has no expanded fields here, so B != num_envs works.
- Gradients: render output is not differentiable here, which matches SVM's stop-gradient design.

### Small cameras (scripts/scale_imagined.sh, measured on the 4080S, `square`)
ms per imagined-render call (kinematics+camlight+refit_bvh+render) and total nvidia-smi memory (includes 1.4 GB Windows
and the 8-env sim). Wrist camera only unless noted.
- 320x180 rgb+depth: B=256 37 ms, 1024 86 ms, 2048 165 ms; 3.3 GB at B=2048.
- 128x72 depth:      B=256 27 ms, 1024 29 ms, 2048 46 ms; 2.4 GB at B=2048.
- 64x36 depth:       B=256 32 ms, 1024 26 ms, 2048 28 ms; 2.4 GB at B=2048.
- 2 cameras (env+wrist) 128x72 rgb: 2048 -> 58 ms; 64x36 rgb: 2048 -> 27 ms (pixel-identical to env images, diff 0).
- There is a ~26 ms floor independent of resolution at small sizes (kinematics + BVH refit of the scene, not
  rasterization). So per-iteration imagination render cost ~= 32 steps x 27-46 ms = ~0.9-1.5 s at B=2048, which is
  comparable to the whole state-only iteration (1.4-3.5 s on A100). Memory is not the constraint; time is.
- Not measured: the world-model/actor training cost itself on the 4080S, image encoder cost, 4096-env data collection.

## State-only training on the 4080S (scripts/train_smoke.sh, task `banana`, tiny 320-row bank, measured 2026-12-17)
- Reset bank collection: 64 envs, 5 categories x 64 states took 84 s (~4 states/s). Collector accepts up to 512 envs.
  Not measured at the repo's recommended 4000 per category (would be ~80 min at the same rate; likely faster at 512 envs).
- Training step phases with wm-hidden 1024x5, wm/policy batch 1024, compile ON (default), --cuda-graph-mode plain:
  - 256 envs : iteration 8.4 s (collection 7.8, world model 0.49, actor 0.11, critic 0.01), peak nvidia-smi 7.2 GB
  - 1024 envs: iteration 3.0 s (collection 2.4, world model 0.49, actor 0.11, critic 0.01), peak 8.3 GB
  - `--no-compile` was ~8x slower (iteration 65 s at 256 envs, world model 51 s): keep compile on.
  - Each iteration collects ~10k real transitions regardless of env count, so more envs = fewer sequential steps.
- Projection (not measured): 4000 iterations at ~3 s = ~3.5 h at 1024 envs; default batch sizes (wm 2048, policy
  4096) will add learning time. Memory is fine at 1024 envs.
- Released HF checkpoints are for the older ARX5 tasks (lemon/box_in_bin/mug_hang). The repo main branch was rewritten
  to an iiwa7 + Robotiq cell with 12 tasks; I did not test whether the old checkpoints load, but ARX code was deleted
  on this branch, so assume a state-only baseline has to be trained here (needs a reset bank first).

## Banana: render from SuperMimic (state, context) vectors (src/clab/rl/render.py on branch `vision`, 2026-12-17)
`ImaginationRenderer(env, binding, batch=B)`: assembles qpos (arm_q, gripper_q, free-object pose from the 6D rotation)
and the plate's mocap pose from the context, then kinematics -> camlight -> refit_bvh -> render on a second Data.
- Validity: `scripts/state_render_check.py` on the banana training env (bank states, 30 random-action steps, 8 worlds):
  all 3 cameras pixel-identical (diff 0) at 320x180, 128x72 and 64x36. So the state vector (91 dims) and context (217)
  contain everything the cameras see for banana.
- The training env randomizes dynamics, so many model fields are expanded per world; none of them are geometry/camera
  fields, so a render batch different from num_envs is safe (the renderer refuses if geometry were expanded).
- Cost with the real banana scene, wrist camera depth only, B != num_envs: 64x36: 1024 -> 31.5 ms, 2048 -> 71 ms;
  128x72: 1024 -> 51 ms, 2048 -> 108 ms. Heavier than the ~28 ms measured on `square` earlier, so the scene matters.
  16 imagination steps at B=2048 ~ 1.1 s (64x36) to 1.7 s (128x72) per iteration, on top of a ~3 s state-only iteration.

## From reading code (not run)
- Policy in supermimic_manipulation is still state-only. Camera plumbing exists (wrist D405 / env D455 calibrations,
  Rectifier for real frames), 12 tasks, iiwa7 + Robotiq 2F85 (the earlier README showed ARX5; repo changed).
- mjlab `CameraSensor` renders from the live `mjwarp.Data` of each env (RGB, depth, segmentation), all cameras share
  texture/shadow/geom-group settings. It has no path to render an *imagined* state.
- SuperVisualMimic avoids this: closed-form ray-box depth from forward kinematics, no simulator involved, stop-gradient.
  Depth encoder: 3 conv (16/32/64, stride 2) + linear 128, input 58x87; latent 32; world model has no images.

## Open
1. (Option a below works, see prototype.) Rendering imagined states for manipulation. Options: (a) second mjwarp Data with nworld = imagined batch, write
   predicted qpos, run kinematics then render; (b) render only real states and train the visual branch by
   distillation/latent alignment from real rollouts; (c) analytic depth for simple props.
2. Cost of rendering at imagination scale (32 steps x batch) is unmeasured.
3. Which camera(s) and resolution; SVM uses a single small depth image, here 3 RGB cameras at 320x180 by default.
4. Whether to start from `Mjlab-Lift-Cube-Yam-Depth` (camera plumbing built into mjlab) as a smaller testbed.
