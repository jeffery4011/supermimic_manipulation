"""Render imagined states: the cameras' view of a (state, context) pair that the simulator is not in.

Owns a second `mjwarp.Data` with its own render context, and the map from the SuperMimic state/context vectors
(`clab.rl.capture`) to qpos and mocap poses. It does not step physics, read the env's own cameras, or touch
gradients: pixels are a stop-gradient input, as in SuperVisualMimic.

    renderer = ImaginationRenderer(env, batch=2048, cameras=("wrist_camera",), data=("depth",))
    state, context = capture_state(env)             # or imagined tensors of the same layout
    images = renderer.render(state, context)        # {"wrist_camera": (B, H, W, 1) float32 metres}

State -> qpos covers arm joints, gripper joints and the free object (`PlantCapture`); every other qpos keeps the
env's default. Fixtures are mocap bodies posed from the context. Hinge/drawer tasks need their joint added.
Metres, radians, quaternions wxyz, base frame as in the simulator world.
"""

from __future__ import annotations

import mujoco_warp as mjw
import torch
import warp as wp
from mjlab.utils.lab_api.math import quat_from_matrix

from clab.rl.kuka_mdp import six_to_matrix

# The cell's scene background; mjlab's default is black, which would change every empty pixel.
BACKGROUND = (0.1, 0.1, 0.2, 1.0)


_RENDER_FIELDS = frozenset({"body_pos", "body_quat", "geom_pos", "geom_quat", "geom_size", "geom_rgba", "geom_matid"})


class ImaginationRenderer:
    def __init__(self, env, binding, *, batch: int, cameras=None, data=("rgb", "depth"), contact_budget: int = 8):
        sim = env.sim
        # Dynamics randomization expands mass/friction/damping per world; kinematics and rendering never read those.
        # Geometry, pose or camera fields expanded per world would index out of range for another batch size.
        geometry = {f for f in sim.expanded_fields if f in _RENDER_FIELDS or f.startswith(("cam_", "mesh_", "light_"))}
        if geometry:
            raise ValueError(f"Imagined rendering needs per-world geometry fields unexpanded, got {sorted(geometry)}")
        sensors = sim._sensor_context.camera_sensors
        self.sensors = [s for s in sensors if cameras is None or s.cfg.name in cameras]
        if not self.sensors:
            raise ValueError("No matching camera sensors; build the env with cameras=True")
        self.env, self.binding, self.batch, self.data_types = env, binding, batch, tuple(data)
        self.model = sim.wp_model
        mj_model = sim.mj_model
        # Rendering never reads contacts or constraints, so its Data gets a token budget instead of the physics one
        # (which is sized for the collection worlds and would be allocated again for every imagined state). The
        # template mj_data's own contacts/constraints must still fit (put_data checks).
        self.data = mjw.put_data(
            mj_model, sim.mj_data, nworld=batch,
            nconmax=max(contact_budget, sim.mj_data.ncon), njmax=max(contact_budget, sim.mj_data.nefc),
        )
        ref = self.sensors[0].cfg
        active = {s.camera_idx for s in self.sensors}
        self.rc = mjw.create_render_context(
            mjm=mj_model,
            nworld=batch,
            cam_res=[(s.cfg.width, s.cfg.height) for s in self.sensors],
            render_rgb=["rgb" in self.data_types] * len(self.sensors),
            render_depth=["depth" in self.data_types] * len(self.sensors),
            use_textures=ref.use_textures,
            use_shadows=ref.use_shadows,
            enabled_geom_groups=sorted(ref.enabled_geom_groups),
            cam_active=[i in active for i in range(mj_model.ncam)],
            use_precomputed_rays=True,
            render_seg=[False] * len(self.sensors),
            render_skybox=True,
            background_color=BACKGROUND,
        )
        self.base_qpos = wp.to_torch(sim.wp_data.qpos)[:1].clone()
        self.fixture_mocap = None
        if binding.fixture is not None:
            self.fixture_mocap = int(mj_model.body_mocapid[_fixture_body(env, binding).id])
        self.base_mocap_pos = wp.to_torch(sim.wp_data.mocap_pos)[:1].clone()
        self.base_mocap_quat = wp.to_torch(sim.wp_data.mocap_quat)[:1].clone()

    def qpos_mocap(self, state, context):
        """Assemble (qpos, mocap_pos, mocap_quat) for a batch of states and contexts."""
        b = self.binding
        n = state.shape[0]
        qpos = self.base_qpos.expand(n, -1).clone()
        qpos[:, b.arm_q] = b.layout.get(state, "arm_q")
        qpos[:, b.gripper_q] = b.layout.get(state, "gripper_q")
        o = b.object_q
        qpos[:, o : o + 3] = b.layout.get(state, "object_position")
        qpos[:, o + 3 : o + 7] = quat_from_matrix(six_to_matrix(b.layout.get(state, "object_rotation")))
        mocap_pos = self.base_mocap_pos.expand(n, -1, -1).clone()
        mocap_quat = self.base_mocap_quat.expand(n, -1, -1).clone()
        if self.fixture_mocap is not None:
            mocap_pos[:, self.fixture_mocap] = b.context_fields.get(context, "fixture_position")
            rotation = six_to_matrix(b.context_fields.get(context, "fixture_rotation"))
            mocap_quat[:, self.fixture_mocap] = quat_from_matrix(rotation)
        return qpos, mocap_pos, mocap_quat

    @torch.no_grad()
    def render(self, state, context):
        """Images for each camera: rgb (B,H,W,3) uint8 and/or depth (B,H,W,1) float32 (stop-gradient)."""
        if state.shape[0] != self.batch:
            raise ValueError(f"Renderer was built for {self.batch} states, got {state.shape[0]}")
        qpos, mocap_pos, mocap_quat = self.qpos_mocap(state, context)
        wp.to_torch(self.data.qpos)[:] = qpos
        wp.to_torch(self.data.mocap_pos)[:] = mocap_pos
        wp.to_torch(self.data.mocap_quat)[:] = mocap_quat
        mjw.kinematics(self.model, self.data)
        mjw.camlight(self.model, self.data)
        mjw.refit_bvh(self.model, self.data, self.rc)
        mjw.render(self.model, self.data, self.rc)
        out = {}
        rgb = depth = None
        if "rgb" in self.data_types:
            packed = wp.to_torch(self.rc.rgb_data).view(torch.int32)  # ABGR packed per pixel
            rgb = torch.stack(((packed >> 16) & 255, (packed >> 8) & 255, packed & 255), -1).to(torch.uint8)
        if "depth" in self.data_types:
            depth = wp.to_torch(self.rc.depth_data)
        rgb_adr, depth_adr = self.rc.rgb_adr.numpy().tolist(), self.rc.depth_adr.numpy().tolist()
        for i, sensor in enumerate(self.sensors):
            h, w = sensor.cfg.height, sensor.cfg.width
            images = {}
            if rgb is not None:
                images["rgb"] = rgb[:, rgb_adr[i] : rgb_adr[i] + h * w].reshape(self.batch, h, w, 3)
            if depth is not None:
                images["depth"] = depth[:, depth_adr[i] : depth_adr[i] + h * w].reshape(self.batch, h, w, 1)
            out[sensor.cfg.name] = images
        return out


def _fixture_body(env, binding):
    """Model body of the mocap fixture (the entity's root body)."""
    return env.sim.mj_model.body(f"{binding.fixture_name}/{binding.fixture_name}")
