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


class ImageEncoder(nn.Module):
    """Small CNN over an image, then an MLP joining its feature with the proprioception history."""

    def __init__(self, image_shape, image_channels, proprio_dim, hidden, latent_dim, feature_dim=128):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(image_channels, 16, 5, stride=2, padding=2), nn.ELU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ELU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            flat = self.cnn(torch.zeros(1, image_channels, *image_shape)).shape[1]
        self.project = nn.Linear(flat, feature_dim)
        self.head = mlp(feature_dim + proprio_dim, hidden, latent_dim)

    def forward(self, image: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        feature = nn.functional.elu(self.project(self.cnn(image)))
        return self.head(torch.cat((feature, proprio), -1))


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
    ):
        super().__init__()
        self.amp, self.latent_dim = amp, latent_dim
        self.register_buffer("proprio_index", proprio_index(), persistent=False)
        proprio_dim = len(self.proprio_index)
        if obs_dim != FRAME_DIM * HISTORY:
            raise ValueError(f"expected a {HISTORY}-frame history of {FRAME_DIM}-D frames, got obs_dim {obs_dim}")
        # The teacher reads object poses from the observation, so the deployable actor never needs it; it exists only
        # for the latent-alignment ablation. Default off: the actor sees images and proprioception only.
        self.state_encoder = mlp(obs_dim, hidden, latent_dim) if teacher else None
        self.image_encoder = ImageEncoder(image_shape, image_channels, proprio_dim, image_hidden, latent_dim)
        self.decoder = mlp(latent_dim + proprio_dim, hidden, action_dim)
        with torch.no_grad():
            self.decoder[-1].weight.mul_(0.01)
            self.decoder[-1].bias.zero_()

    def _proprio(self, obs):
        return obs[..., self.proprio_index]

    def latent(self, obs: torch.Tensor, image: torch.Tensor | None = None) -> torch.Tensor:
        if image is None:
            if self.state_encoder is None:
                raise ValueError("This actor has no privileged state encoder (teacher=False)")
            return torch.tanh(run_mlp(self.state_encoder, obs, self.amp))
        return torch.tanh(self.image_encoder(image, self._proprio(obs)))

    def forward(self, obs: torch.Tensor, image: torch.Tensor | None = None) -> torch.Tensor:
        z = self.latent(obs, image)
        return run_mlp(self.decoder, torch.cat((z, self._proprio(obs)), -1), self.amp)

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
    """Encoder input from a renderer or camera-sensor result ({'rgb': ..., 'depth': ...}), per `cfg.modality`."""
    if cfg.modality == "rgb":
        return prepare_rgb(images["rgb"])
    return prepare_depth(images["depth"], cfg.depth_near, cfg.depth_far)


def image_channels(cfg) -> int:
    return 3 if cfg.modality == "rgb" else 1


class VisualPolicy(nn.Module):
    """`Policy`-compatible wrapper: running observation normalization, then `VisualActor(obs, images)`."""

    def __init__(self, obs_dim: int, action_dim: int, image_shape, image_channels=1, *, hidden=(2048, 1024, 512, 256),
                 amp="none", teacher=False, **actor_kwargs):
        super().__init__()
        self.obs_norm = EmpiricalNormalization(obs_dim)
        self.actor = VisualActor(obs_dim, action_dim, image_shape, image_channels, hidden=hidden, amp=amp,
                                 teacher=teacher, **actor_kwargs)

    @property
    def mlps(self):
        """The MLP stacks whose hidden matrices the Muon optimizer handles."""
        actor = self.actor
        return tuple(m for m in (actor.state_encoder, actor.image_encoder.head, actor.decoder) if m is not None)

    def forward(self, obs, images=None):
        if images is None:
            raise ValueError("VisualPolicy needs images; the object-state path is only for a teacher actor")
        return self.actor(self.obs_norm(obs), images)

    def validate_normalization(self) -> None:
        from .networks import Policy

        Policy.validate_normalization(self)
