"""CPU tests of the visual actor: shapes, latent bound, which parameters receive gradient from which loss."""

import torch

from clab.algorithms.supermimic.visual import FRAME_DIM, HISTORY, VisualActor, proprio_index

B, A, SHAPE = 6, 7, (36, 64)


def _actor(channels=1, teacher=True):
    return VisualActor(FRAME_DIM * HISTORY, A, SHAPE, channels, hidden=(64, 32), image_hidden=(32,), teacher=teacher)


def _grads(module):
    return [p.grad for p in module.parameters()]


def test_shapes_and_latent_bound():
    actor, obs = _actor(), torch.randn(B, FRAME_DIM * HISTORY)
    image = torch.rand(B, 1, *SHAPE)
    assert actor(obs).shape == actor(obs, image).shape == (B, A)
    assert actor.latent(obs).abs().max() <= 1 and actor.latent(obs, image).abs().max() <= 1


def test_proprio_index_excludes_object_columns():
    index = proprio_index()
    columns = {int(i) % FRAME_DIM for i in index}
    assert columns == set(range(9, 33))
    assert len(index) == HISTORY * 24


def test_alignment_loss_trains_only_the_image_encoder():
    actor = _actor()
    obs, image = torch.randn(B, FRAME_DIM * HISTORY), torch.rand(B, 1, *SHAPE)
    actor.alignment_loss(obs, image).mean().backward()
    assert all(g is not None for g in _grads(actor.image_encoder))
    assert all(g is None for g in _grads(actor.state_encoder))
    assert all(g is None for g in _grads(actor.decoder))


def test_action_loss_through_visual_path_reaches_decoder_and_image_encoder_not_state_encoder():
    actor = _actor()
    obs, image = torch.randn(B, FRAME_DIM * HISTORY), torch.rand(B, 1, *SHAPE)
    actor(obs, image).sum().backward()
    assert all(g is not None for g in _grads(actor.decoder))
    assert all(g is not None for g in _grads(actor.image_encoder))
    assert all(g is None for g in _grads(actor.state_encoder))


def test_visual_path_ignores_object_columns_of_the_observation():
    """The image path may only use proprioception from obs: scrambling object-pose columns must not change it."""
    actor = _actor().eval()
    obs, image = torch.randn(B, FRAME_DIM * HISTORY), torch.rand(B, 1, *SHAPE)
    scrambled = obs.clone().view(B, HISTORY, FRAME_DIM)
    scrambled[:, :, :9] = torch.randn_like(scrambled[:, :, :9])
    scrambled[:, :, 33:] = torch.randn_like(scrambled[:, :, 33:])
    assert torch.equal(actor(obs, image), actor(scrambled.view(B, -1), image))
    assert not torch.equal(actor(obs), actor(scrambled.view(B, -1)))


def test_rgb_channels():
    actor = _actor(3)
    assert actor(torch.randn(B, FRAME_DIM * HISTORY), torch.rand(B, 3, *SHAPE)).shape == (B, A)


def test_default_actor_has_no_object_state_path():
    actor = VisualActor(FRAME_DIM * HISTORY, A, SHAPE, 1, hidden=(64, 32), image_hidden=(32,))
    assert actor.state_encoder is None
    obs, image = torch.randn(B, FRAME_DIM * HISTORY), torch.rand(B, 1, *SHAPE)
    assert actor(obs, image).shape == (B, A)
    try:
        actor(obs)
    except ValueError:
        return
    raise AssertionError("state path should be unavailable without a teacher")
