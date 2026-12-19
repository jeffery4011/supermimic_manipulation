"""Visual actor: a privileged state encoder and a depth/RGB encoder that share one motor decoder.

The layout follows SuperVisualMimic (Liu, You et al.): both encoders map to a tanh-bounded latent z; one decoder
maps (z, proprioception history) to the action; the visual latent is pulled toward the stop-gradient state latent
on the same state (latent alignment). Only the visual encoder and the decoder are needed at deployment.
The CNN is written from the paper's description (3 conv layers 16/32/64, stride 2, ELU, linear 128), not copied.

Owns the modules and the alignment loss. Does not render images (clab.rl.render), choose which worlds use which
encoder, or touch the world model/critic. Observations are the 5-frame actor history of 51-D frames
(clab.rl.kuka_mdp): per frame the proprioception is previous action, arm joints, driver angle and the tool pose.

    actor = VisualActor(obs_dim=255, action_dim=7, image_shape=(36, 64), image_channels=1)
    action = actor(obs, image)          # visual path
    action = actor(obs)                 # privileged state path (teacher)
    loss = actor.alignment_loss(obs, image)
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from rsl_rl.modules import EmpiricalNormalization
from torch import nn

from .networks import mlp, run_mlp

FRAME_DIM = 51
HISTORY = 5
# Per-frame columns the real robot measures without vision (see clab.rl.kuka_mdp.actor_frame):
# previous_action (7), arm_q (7), driver_angle (1), tcp pose (9).
PROPRIO_COLUMNS = tuple(range(9, 33))


def proprio_index(frame_dim: int = FRAME_DIM, history: int = HISTORY, columns=PROPRIO_COLUMNS) -> torch.Tensor:
    """Indices into the flattened (history * frame_dim) observation that carry proprioception."""
    return torch.tensor([t * frame_dim + c for t in range(history) for c in columns], dtype=torch.long)


def _tower(image_shape, channels, feature_dim):
    cnn = nn.Sequential(
        nn.Conv2d(channels, 16, 5, stride=2, padding=2), nn.ELU(),
        nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ELU(),
        nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ELU(),
        nn.Flatten(),
    )
    with torch.no_grad():
        flat = cnn(torch.zeros(1, channels, *image_shape)).shape[1]
    return nn.ModuleDict({"cnn": cnn, "project": nn.Linear(flat, feature_dim)})


class ImageEncoder(nn.Module):
    """One small CNN tower per camera (the views are not spatially aligned, so they are not stacked as one image),
    then an MLP joining the features with the proprioception history. `image_channels` is the total over cameras."""

    def __init__(self, image_shape, image_channels, proprio_dim, hidden, latent_dim, feature_dim=128, cameras=1):
        super().__init__()
        if image_channels % cameras:
            raise ValueError("image_channels must be a multiple of the camera count")
        self.per_camera = image_channels // cameras
        self.towers = nn.ModuleList(_tower(image_shape, self.per_camera, feature_dim) for _ in range(cameras))
        self.head = mlp(cameras * feature_dim + proprio_dim, hidden, latent_dim)

    def forward(self, image: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        views = image.split(self.per_camera, dim=1)
        features = [nn.functional.elu(t["project"](t["cnn"](v))) for t, v in zip(self.towers, views, strict=True)]
        return self.head(torch.cat((*features, proprio), -1))


class VisualActor(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        image_shape: tuple[int, int],
        image_channels: int = 1,
        *,
        latent_dim: int = 32,
        hidden=(2048, 1024, 512, 256),
        image_hidden=(512, 256),
        amp: str = "none",
        teacher: bool = False,
        cameras: int = 1,
        num_tasks: int = 1,
        task_dim: int = 16,
    ):
        super().__init__()
        self.amp, self.latent_dim = amp, latent_dim
        self.student_decoder_grad = True
        # One policy for several tasks: a learned embedding of the task index joins the proprioception wherever it is
        # used (image-encoder head and decoder). num_tasks=1 adds nothing, so single-task checkpoints load unchanged.
        self.task_embed = nn.Embedding(num_tasks, task_dim) if num_tasks > 1 else None
        self.task_id = 0
        self.register_buffer("proprio_index", proprio_index(), persistent=False)
        proprio_dim = len(self.proprio_index) + (task_dim if num_tasks > 1 else 0)
        if obs_dim != FRAME_DIM * HISTORY:
            raise ValueError(f"expected a {HISTORY}-frame history of {FRAME_DIM}-D frames, got obs_dim {obs_dim}")
        # The teacher reads object poses from the observation, so the deployable actor never needs it; it exists only
        # for the latent-alignment ablation. Default off: the actor sees images and proprioception only.
        self.state_encoder = mlp(obs_dim, hidden, latent_dim) if teacher else None
        self.image_encoder = ImageEncoder(
            image_shape, image_channels, proprio_dim, image_hidden, latent_dim, cameras=cameras
        )
        self.decoder = mlp(latent_dim + proprio_dim, hidden, action_dim)
        with torch.no_grad():
            self.decoder[-1].weight.mul_(0.01)
            self.decoder[-1].bias.zero_()

    def _proprio(self, obs):
        proprio = obs[..., self.proprio_index]
        if self.task_embed is None:
            return proprio
        index = torch.full(proprio.shape[:-1], self.task_id, dtype=torch.long, device=obs.device)
        return torch.cat((proprio, self.task_embed(index)), -1)

    def latent(self, obs: torch.Tensor, image: torch.Tensor | None = None) -> torch.Tensor:
        if image is None:
            if self.state_encoder is None:
                raise ValueError("This actor has no privileged state encoder (teacher=False)")
            return torch.tanh(run_mlp(self.state_encoder, obs, self.amp))
        return torch.tanh(self.image_encoder(image, self._proprio(obs)))

    def forward(self, obs: torch.Tensor, image: torch.Tensor | None = None) -> torch.Tensor:
        z = self.latent(obs, image)
        return run_mlp(self.decoder, torch.cat((z, self._proprio(obs)), -1), self.amp)

    def act(self, obs: torch.Tensor, images: torch.Tensor, teacher_rows: int = 0):
        """Action and per-row alignment for a batch whose first `teacher_rows` rows act through the privileged state
        encoder and the rest through the images (SuperVisualMimic's slot split). The alignment of a visual row is the
        mean squared distance of its latent to the stop-gradient state latent of the same observation (zero for
        teacher rows and without a teacher)."""
        n = obs.shape[0]
        if teacher_rows and self.state_encoder is None:
            raise ValueError("teacher_rows needs an actor built with teacher=True")
        visual = self.latent(obs[teacher_rows:], images[teacher_rows:])
        z = visual
        align = obs.new_zeros(n)
        if self.state_encoder is not None:
            with torch.no_grad():
                target = self.latent(obs[teacher_rows:])
            align = torch.cat((obs.new_zeros(teacher_rows), ((visual - target) ** 2).mean(-1)))
            if teacher_rows:
                z = torch.cat((self.latent(obs[:teacher_rows]), visual))
        x = torch.cat((z, self._proprio(obs)), -1)
        if self.student_decoder_grad or teacher_rows == 0:
            return run_mlp(self.decoder, x, self.amp), align
        # Student rows go through a detached copy of the decoder: their gradient reaches the image encoder only.
        action = torch.cat((run_mlp(self.decoder, x[:teacher_rows], self.amp),
                            self._decode_detached(x[teacher_rows:])))
        return action, align

    def _decode_detached(self, x: torch.Tensor) -> torch.Tensor:
        """The decoder applied with detached weights (same math as run_mlp, gradient only to the input)."""
        def run(h):
            for layer in self.decoder:
                h = F.linear(h, layer.weight.detach(), layer.bias.detach()) if isinstance(layer, nn.Linear) else layer(h)
            return h

        if self.amp == "none":
            return run(x)
        with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16):
            return run(x).float()

    def alignment_loss(self, obs: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
        """Per-sample mean squared distance of the visual latent to the stop-gradient state latent.

        Only the visual encoder receives gradient (the target is detached, and the proprioception input is shared).
        Needs teacher=True."""
        with torch.no_grad():
            target = self.latent(obs)
        return ((self.latent(obs, image) - target) ** 2).mean(-1)


def prepare_depth(depth: torch.Tensor, near: float, far: float) -> torch.Tensor:
    """(B, H, W, 1) metres from the renderer or a camera sensor -> (B, 1, H, W) in [-0.5, 0.5]. Shared by collection
    and imagination so both feed the encoder identical statistics. Misses (<= 0 or inf) read as far."""
    depth = torch.where(depth > 0, depth, torch.full_like(depth, far)).clamp(near, far)
    return ((depth - near) / (far - near) - 0.5).permute(0, 3, 1, 2)


def prepare_rgb(rgb: torch.Tensor) -> torch.Tensor:
    """(B, H, W, 3) uint8 -> (B, 3, H, W) float in [-0.5, 0.5]."""
    return (rgb.float() / 255.0 - 0.5).permute(0, 3, 1, 2)


def prepare_images(images: dict, cfg) -> torch.Tensor:
    """Encoder input from {camera: {'rgb': ..., 'depth': ...}} (renderer or sensor data), per `cfg.modality`:
    the cameras' channels concatenated in `cfg.cameras` order."""
    out = []
    for name in cfg.cameras:
        view = images[name]
        out.append(prepare_rgb(view["rgb"]) if cfg.modality == "rgb"
                   else prepare_depth(view["depth"], cfg.depth_near, cfg.depth_far))
    return torch.cat(out, dim=1)


def image_channels(cfg) -> int:
    return (3 if cfg.modality == "rgb" else 1) * len(cfg.cameras)


def sensor_images(scene_sensors, cfg) -> dict:
    """Current camera-sensor data of the cfg's cameras, in the layout `prepare_images` takes."""
    return {name: {"rgb": scene_sensors[name].data.rgb, "depth": scene_sensors[name].data.depth}
            for name in cfg.cameras}


class VisualPolicy(nn.Module):
    """`Policy`-compatible wrapper: running observation normalization, then `VisualActor(obs, images)`."""

    def __init__(self, obs_dim: int, action_dim: int, image_shape, image_channels=1, *, hidden=(2048, 1024, 512, 256),
                 amp="none", teacher=False, cameras=1, teacher_fraction=0.5, student_decoder_grad=True,
                 **actor_kwargs):
        super().__init__()
        # Fraction of each batch (leading rows = leading worlds) that acts through the teacher while training. The
        # deployed/evaluated policy sets it to 0, so it is image-only.
        self.teacher_fraction = teacher_fraction if teacher else 0.0
        self.obs_norm = EmpiricalNormalization(obs_dim)
        self.actor = VisualActor(obs_dim, action_dim, image_shape, image_channels, hidden=hidden, amp=amp,
                                 teacher=teacher, cameras=cameras, **actor_kwargs)
        self.actor.student_decoder_grad = student_decoder_grad

    @property
    def mlps(self):
        """The MLP stacks whose hidden matrices the Muon optimizer handles."""
        actor = self.actor
        return tuple(m for m in (actor.state_encoder, actor.image_encoder.head, actor.decoder) if m is not None)

    def forward(self, obs, images=None):
        return self.act(obs, images)[0]

    def act(self, obs, images=None):
        """(action, per-row alignment). See `VisualActor.act`."""
        if images is None:
            raise ValueError("VisualPolicy needs images")
        return self.actor.act(self.obs_norm(obs), images, round(obs.shape[0] * self.teacher_fraction))

    def validate_normalization(self) -> None:
        from .networks import Policy

        Policy.validate_normalization(self)


class TeacherPolicy(nn.Module):
    """The privileged half of the visual actor on its own: state encoder -> 32-D tanh latent -> shared-style decoder
    (latent + proprioception). No images and no student. It isolates whether the teacher's bottleneck and decoder can
    learn the task when every world acts through it; `Policy`-compatible (obs_norm, forward, act, mlps)."""

    def __init__(self, obs_dim: int, action_dim: int, *, latent_dim=32, hidden=(2048, 1024, 512, 256), amp="none"):
        super().__init__()
        if obs_dim != FRAME_DIM * HISTORY:
            raise ValueError(f"expected a {HISTORY}-frame history of {FRAME_DIM}-D frames, got obs_dim {obs_dim}")
        self.amp = amp
        self.obs_norm = EmpiricalNormalization(obs_dim)
        self.register_buffer("proprio_index", proprio_index(), persistent=False)
        self.state_encoder = mlp(obs_dim, hidden, latent_dim)
        self.decoder = mlp(latent_dim + len(self.proprio_index), hidden, action_dim)
        with torch.no_grad():
            self.decoder[-1].weight.mul_(0.01)
            self.decoder[-1].bias.zero_()

    @property
    def mlps(self):
        return (self.state_encoder, self.decoder)

    def forward(self, obs, images=None):
        x = self.obs_norm(obs)
        z = torch.tanh(run_mlp(self.state_encoder, x, self.amp))
        return run_mlp(self.decoder, torch.cat((z, x[..., self.proprio_index]), -1), self.amp)

    def act(self, obs, images=None):
        return self(obs), obs.new_zeros(obs.shape[0])

    def validate_normalization(self) -> None:
        from .networks import Policy

        Policy.validate_normalization(self)
