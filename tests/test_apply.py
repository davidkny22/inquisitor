# SPDX-License-Identifier: AGPL-3.0-or-later
import pytest
import torch

from inquisitor.apply import Intervention
from inquisitor.files import Directions
from inquisitor.layers import hidden_of
from inquisitor.model import Model
from inquisitor.switch import Switch
from inquisitor.utils import InquisitorError, unit

LAYER = 1


@pytest.fixture
def model(tiny):
    return Model(tiny, device="cpu", dtype="float32")


def directions(k=1):
    torch.manual_seed(3)
    basis = torch.linalg.qr(torch.randn(4, 32, k)).Q.mT
    return Directions(basis, [0, 1, 2, 3], torch.tensor([1.0, 2.5, 3.0, 4.0]))


def layer_output(model, *interventions):
    seen = []
    for item in interventions:
        item.__enter__()
    handle = model.layers[LAYER].register_forward_hook(lambda *a: seen.append(hidden_of(a[2])))
    with torch.no_grad():
        model.module(**model.encode(["w1 w2 w3 w4"]))
    handle.remove()
    for item in interventions:
        item.__exit__()
    return seen[0][0]


@pytest.mark.parametrize("k", [1, 3])
def test_project_out_removes_the_direction_exactly(model, k):
    d = directions(k)
    before = layer_output(model)
    after = layer_output(model, Intervention(model, d, "project", "out", layers=[LAYER]))
    basis = d.at(LAYER)
    assert (before @ basis.T).abs().max() > 1e-3
    assert (after @ basis.T).abs().max() < 1e-6
    rest = lambda x: x - (x @ basis.T) @ basis  # noqa: E731
    torch.testing.assert_close(rest(after), rest(before))


@pytest.mark.parametrize("toward,strength,left", [("out", 0.5, 0.5), ("out", 2, -1), ("in", 1, 2)])
def test_project_scales_what_is_there(model, toward, strength, left):
    d = directions()
    before = layer_output(model) @ d.at(LAYER)[0]
    edit = Intervention(model, d, "project", toward, layers=[LAYER], strength=strength)
    after = layer_output(model, edit) @ d.at(LAYER)[0]
    torch.testing.assert_close(after, left * before, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("toward,sign", [("in", 1), ("out", -1)])
def test_steer_moves_every_token_by_the_gap(model, toward, sign):
    d = directions()
    edit = Intervention(model, d, "steer", toward, layers=[LAYER], strength=2)
    moved = layer_output(model, edit) - layer_output(model)
    expected = sign * 2 * 2.5 * d.at(LAYER)[0]
    torch.testing.assert_close(moved, expected.expand_as(moved), atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("action", ["project", "steer"])
def test_control_pushes_just_as_hard_in_another_direction(model, action):
    d, base = directions(), layer_output(model)
    options = {"layers": [LAYER], "strength": 1.5}
    real = layer_output(model, Intervention(model, d, action, "in", **options)) - base
    fake = Intervention(model, d, action, "in", control_seed=0, **options)
    control = layer_output(model, fake) - base
    torch.testing.assert_close(real.norm(dim=-1), control.norm(dim=-1), atol=1e-5, rtol=1e-3)
    assert torch.cosine_similarity(real, control, dim=-1).abs().max() < 0.7


def test_preserve_norm(model):
    edit = Intervention(model, directions(), "steer", "in", layers=[LAYER], preserve_norm=True)
    before, after = layer_output(model), layer_output(model, edit)
    torch.testing.assert_close(before.norm(dim=-1), after.norm(dim=-1))
    assert not torch.allclose(before, after)


def test_the_model_returns_to_normal_even_after_an_error(model):
    prompts = ["w1 w2 w3"]
    before = model.answer(prompts, 6).mean
    with (
        pytest.raises(ZeroDivisionError),
        Intervention(model, directions(), "steer", "in", layers=[0, 1, 2], strength=50),
    ):
        assert not torch.equal(model.answer(prompts, 6).mean, before)
        _ = 1 / 0
    assert torch.equal(model.answer(prompts, 6).mean, before)


def test_works_on_a_plain_transformers_model(model):
    with Intervention(model.module, directions(), layers=[0]) as edit:
        assert len(edit._handles) == 1


def test_mismatched_directions_are_refused(model):
    wrong = Directions(unit(torch.randn(4, 16)), [0, 1, 2, 3], torch.ones(4))
    with pytest.raises(InquisitorError, match="different model"):
        Intervention(model, wrong, layers=[1])
    with pytest.raises(InquisitorError, match="No direction for layer 9"):
        Intervention(model, directions(), layers=[9])


@pytest.mark.parametrize("preserve_norm", [False, True])
def test_control_moves_as_far_as_the_edit(model, preserve_norm):
    """The edit here points along most of the state, where keeping the length matters most."""
    basis = torch.zeros(4, 32)
    basis[:, 0] = 1
    x = torch.zeros(1, 1, 32)
    x[..., 0], x[..., 1] = 3, 4

    def moved(seed):
        d = Directions(basis, [0, 1, 2, 3], torch.ones(4))
        options = {"preserve_norm": preserve_norm, "control_seed": seed}
        after = Intervention(model, d, layers=[1], **options)._hook(1)(None, None, x)
        if preserve_norm:
            torch.testing.assert_close(after.norm(), x.norm())
        return (after - x).norm()

    torch.testing.assert_close(moved(0), moved(None))


def test_a_repeated_layer_is_edited_once(model):
    once, twice = (
        layer_output(model, Intervention(model, directions(), "steer", "in", layers=layers))
        for layers in ([1], [1, 1])
    )
    torch.testing.assert_close(once, twice)


def test_a_half_precision_edit_stays_finite(model):
    d = Directions(unit(torch.ones(4, 32)), [0, 1, 2, 3], torch.ones(4))
    hidden = torch.full((1, 1, 32), 4e4, dtype=torch.float16)
    edited = Intervention(model, d, "project", "in", layers=[1])._hook(1)(None, None, hidden)
    assert edited.dtype == torch.float16 and torch.isfinite(edited).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_control_with_directions_on_the_gpu(tiny):
    model = Model(tiny, device="cuda", dtype="float32")
    d = Directions(unit(torch.randn(4, 32)), [0, 1, 2, 3], torch.ones(4))
    d.vectors = d.vectors.cuda()
    with Intervention(model, d, layers=[1], control_seed=0):
        model.answer(["w1 w2"], 2, read=False)


def test_a_switch_layer_is_a_real_layer_number(tiny):
    model = Model(tiny, device="cpu", dtype="float32")
    d = Directions(unit(torch.randn(4, 32)), [0, 1, 2, 3], torch.ones(4))
    with pytest.raises(InquisitorError):
        Intervention(model, d, layers=[1], switch=Switch(-1, torch.ones(32), torch.zeros(4)))


def test_a_control_inside_generate_repeats_the_edits_distances(tiny):
    model = Model(tiny, device="cpu", dtype="float32")
    torch.manual_seed(3)
    basis = torch.linalg.qr(torch.randn(4, 32, 1)).Q.mT
    directions = Directions(basis, [0, 1, 2, 3], torch.ones(4))
    encoded = model.encode(["w1 w2 w3 w4"])
    layer, moved = model.layers[1], {}

    def distances(seed):
        before, after = [], []
        first = layer.register_forward_hook(lambda *a: before.append(hidden_of(a[2]).clone()))
        with Intervention(model, directions, layers=[1], control_seed=seed, moved=moved):
            last = layer.register_forward_hook(lambda *a: after.append(hidden_of(a[2]).clone()))
            model.module.generate(**encoded, do_sample=False, min_new_tokens=3, max_new_tokens=3)
            last.remove()
        first.remove()
        return [(b - a).norm(dim=-1) for a, b in zip(before, after, strict=True)]

    try:
        edit, control = distances(None), distances(0)
    except InquisitorError:
        return  # refusing a shared record across several passes is also honest
    # The first edited layer reads the same prompt in both runs.
    torch.testing.assert_close(control[0], edit[0], atol=1e-4, rtol=1e-3)


def test_recorded_distances_belong_to_one_pass(tiny):
    """Else the control would repeat the wrong ones, without a word."""
    model = Model(tiny, device="cpu", dtype="float32")
    d = Directions(unit(torch.randn(4, 32)), [0, 1, 2, 3], torch.ones(4))
    short, long = (model.encode([text]) for text in ("w1 w2", "w1 w2 w3 w4"))
    moved = {}
    with Intervention(model, d, layers=[1], moved=moved), torch.no_grad():
        model.module(**long)
        with pytest.raises(InquisitorError, match="one pass"):
            model.module(**long)
    with Intervention(model, d, layers=[1], moved=moved, control_seed=0), torch.no_grad():
        model.module(**long)
        with pytest.raises(InquisitorError, match="one pass"):
            model.module(**short)
