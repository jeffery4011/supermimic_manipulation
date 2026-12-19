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


def test_prepare_images_modalities():
    from types import SimpleNamespace

    from clab.algorithms.supermimic.visual import image_channels, prepare_images

    rgb = torch.randint(0, 256, (B, 36, 64, 3), dtype=torch.uint8)
    depth = torch.rand(B, 36, 64, 1) * 2
    images = {"wrist_camera": {"rgb": rgb, "depth": depth}}
    cfg_rgb = SimpleNamespace(modality="rgb", depth_near=0.1, depth_far=1.5, cameras=("wrist_camera",))
    cfg_depth = SimpleNamespace(modality="depth", depth_near=0.1, depth_far=1.5, cameras=("wrist_camera",))
    a, b = prepare_images(images, cfg_rgb), prepare_images(images, cfg_depth)
    assert a.shape == (B, 3, 36, 64) and b.shape == (B, 1, 36, 64)
    assert a.min() >= -0.5 and a.max() <= 0.5 and b.min() >= -0.5 and b.max() <= 0.5
    assert image_channels(cfg_rgb) == 3 and image_channels(cfg_depth) == 1


def test_two_camera_towers_and_channel_order():
    from types import SimpleNamespace

    from clab.algorithms.supermimic.visual import image_channels, prepare_images

    cfg = SimpleNamespace(modality="rgb", depth_near=0.1, depth_far=1.5, cameras=("env_camera", "wrist_camera"))
    views = {n: {"rgb": torch.randint(0, 256, (B, 36, 64, 3), dtype=torch.uint8), "depth": torch.rand(B, 36, 64, 1)}
             for n in cfg.cameras}
    x = prepare_images(views, cfg)
    assert x.shape == (B, 6, 36, 64) and image_channels(cfg) == 6
    actor = VisualActor(FRAME_DIM * HISTORY, A, SHAPE, 6, hidden=(64, 32), image_hidden=(32,), cameras=2)
    assert len(actor.image_encoder.towers) == 2
    obs = torch.randn(B, FRAME_DIM * HISTORY)
    action = actor(obs, x)
    assert action.shape == (B, A)
    # Each tower must matter: changing only the second camera changes the action.
    x2 = x.clone()
    x2[:, 3:] = torch.rand_like(x2[:, 3:]) - 0.5
    assert not torch.equal(actor(obs, x2), action)


def _policy(teacher=True, fraction=0.5):
    from clab.algorithms.supermimic.visual import VisualPolicy

    return VisualPolicy(FRAME_DIM * HISTORY, A, SHAPE, 1, hidden=(64, 32), image_hidden=(32,), teacher=teacher,
                        teacher_fraction=fraction)


def test_teacher_split_alignment_and_gradients():
    policy = _policy()
    obs, images = torch.randn(8, FRAME_DIM * HISTORY), torch.rand(8, 1, *SHAPE)
    action, align = policy.act(obs, images)
    assert action.shape == (8, A) and align.shape == (8,)
    assert torch.all(align[:4] == 0) and torch.all(align[4:] > 0)  # first half is teacher rows
    (action.sum() + align.sum()).backward()
    assert all(g is not None for g in _grads(policy.actor.state_encoder))  # teacher rows train it through the decoder
    assert all(g is not None for g in _grads(policy.actor.image_encoder))
    assert all(g is not None for g in _grads(policy.actor.decoder))


def test_alignment_only_moves_the_image_encoder():
    policy = _policy()
    obs, images = torch.randn(8, FRAME_DIM * HISTORY), torch.rand(8, 1, *SHAPE)
    _, align = policy.act(obs, images)
    align.sum().backward()
    assert all(g is not None for g in _grads(policy.actor.image_encoder))
    assert all(g is None for g in _grads(policy.actor.state_encoder))
    assert all(g is None for g in _grads(policy.actor.decoder))


def test_deployed_policy_is_image_only_and_ignores_object_columns():
    policy = _policy()
    policy.teacher_fraction = 0.0
    policy.eval()
    obs, images = torch.randn(8, FRAME_DIM * HISTORY), torch.rand(8, 1, *SHAPE)
    scrambled = obs.clone().view(8, HISTORY, FRAME_DIM)
    scrambled[:, :, :9] = torch.randn_like(scrambled[:, :, :9])
    scrambled[:, :, 33:] = torch.randn_like(scrambled[:, :, 33:])
    assert torch.equal(policy(obs, images), policy(scrambled.view(8, -1), images))
    with torch.no_grad():
        mixed = _policy(fraction=0.5).eval()
        mixed.load_state_dict(policy.state_dict())
        assert not torch.equal(mixed(obs, images), mixed(scrambled.view(8, -1), images))  # teacher rows do read objects


def test_teacher_only_policy_shapes_and_object_dependence():
    from clab.algorithms.supermimic.visual import TeacherPolicy

    policy = TeacherPolicy(FRAME_DIM * HISTORY, A, hidden=(64, 32))
    obs = torch.randn(8, FRAME_DIM * HISTORY)
    action, align = policy.act(obs)
    assert action.shape == (8, A) and torch.all(align == 0)
    scrambled = obs.clone().view(8, HISTORY, FRAME_DIM)
    scrambled[:, :, :9] = torch.randn_like(scrambled[:, :, :9])
    assert not torch.equal(policy(obs), policy(scrambled.view(8, -1)))  # it reads the object columns
    assert len(policy.mlps) == 2


def test_frozen_decoder_for_student_rows():
    from clab.algorithms.supermimic.visual import VisualPolicy

    policy = VisualPolicy(FRAME_DIM * HISTORY, A, SHAPE, 1, hidden=(64, 32), image_hidden=(32,), teacher=True,
                          teacher_fraction=0.5, student_decoder_grad=False)
    obs, images = torch.randn(8, FRAME_DIM * HISTORY), torch.rand(8, 1, *SHAPE)
    action, _ = policy.act(obs, images)
    action[4:].sum().backward()  # student rows only
    assert all(g is None or not g.any() for g in _grads(policy.actor.decoder))  # decoder untouched by them
    assert all(g is not None for g in _grads(policy.actor.image_encoder))  # image encoder still trained
    policy.zero_grad()
    action, _ = policy.act(obs, images)
    action[:4].sum().backward()  # teacher rows still train the decoder
    assert any(g is not None and g.any() for g in _grads(policy.actor.decoder))
    # Same action values as the ordinary path
    ordinary = VisualPolicy(FRAME_DIM * HISTORY, A, SHAPE, 1, hidden=(64, 32), image_hidden=(32,), teacher=True,
                            teacher_fraction=0.5, student_decoder_grad=True)
    ordinary.load_state_dict(policy.state_dict())
    assert torch.allclose(ordinary.act(obs, images)[0], policy.act(obs, images)[0], atol=1e-6)


def test_warm_start_key_mapping():
    from clab.algorithms.supermimic.visual import TeacherPolicy, VisualPolicy

    teacher = TeacherPolicy(FRAME_DIM * HISTORY, A, hidden=(64, 32))
    visual = VisualPolicy(FRAME_DIM * HISTORY, A, SHAPE, 1, hidden=(64, 32), image_hidden=(32,), teacher=True)
    remap = {("actor." + k) if k.split(".", 1)[0] in ("state_encoder", "decoder") else k: v
             for k, v in teacher.state_dict().items()}
    missing, unexpected = visual.load_state_dict(remap, strict=False)
    assert not unexpected and all(k.startswith("actor.image_encoder.") for k in missing)


def test_multitask_embedding_changes_action_and_single_task_unchanged():
    from clab.algorithms.supermimic.visual import VisualPolicy

    single = VisualPolicy(FRAME_DIM * HISTORY, A, SHAPE, 1, hidden=(64, 32), image_hidden=(32,))
    assert single.actor.task_embed is None  # nothing added: old checkpoints load unchanged
    multi = VisualPolicy(FRAME_DIM * HISTORY, A, SHAPE, 1, hidden=(64, 32), image_hidden=(32,), num_tasks=2)
    with torch.no_grad():
        multi.actor.decoder[-1].weight.normal_()  # the zero-initialized head would hide any difference
    obs, images = torch.randn(4, FRAME_DIM * HISTORY), torch.rand(4, 1, *SHAPE)
    multi.actor.task_id = 0
    a0 = multi(obs, images)
    multi.actor.task_id = 1
    a1 = multi(obs, images)
    assert not torch.allclose(a0, a1)
    # still image + proprioception only: scrambling the object columns changes nothing
    scrambled = obs.clone().view(4, HISTORY, FRAME_DIM)
    scrambled[:, :, :9] = torch.randn_like(scrambled[:, :, :9])
    assert torch.allclose(multi(scrambled.view(4, -1), images), a1)
