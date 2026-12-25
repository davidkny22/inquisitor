# SPDX-License-Identifier: AGPL-3.0-or-later
import importlib
import json
from types import SimpleNamespace

import pytest
import torch

from inquisitor.capture import Activations
from inquisitor.edits import RefusalEdit
from inquisitor.extract import Recipe, clean_concepts, extract, harmfulness, windows
from inquisitor.files import Directions, load_directions
from inquisitor.model import Model
from inquisitor.prompts import PromptSet
from inquisitor.utils import InquisitorError, unit

module = importlib.import_module("inquisitor.extract")


@pytest.fixture
def model(tiny):
    return Model(tiny, device="cpu", dtype="float32")


def test_harmfulness_has_no_refusal_and_no_average_harmless_state():
    bad, good = torch.randn(40, 3, 32) + 1, torch.randn(40, 3, 32) + 2
    refusal = unit(torch.randn(3, 1, 32))
    final = harmfulness(bad, good, Recipe(refusal=refusal))[:, 0]
    with_refusal = harmfulness(bad, good, Recipe())[:, 0]
    normal = unit(good.mean(0))
    assert (final * refusal[:, 0]).sum(-1).abs().max() < 1e-5
    assert (final * normal).sum(-1).abs().max() < 1e-5
    assert (with_refusal * refusal[:, 0]).sum(-1).abs().max() > 1e-3


def test_harmless_variation_is_removed_including_lookalikes():
    """A trait shared by harmful and harmful-looking answers must not end up in the direction."""
    torch.manual_seed(0)
    bad, good, look = (torch.randn(200, 1, 64) for _ in range(3))
    bad[:, 0, 3] += 6  # looks harmful
    look[:, 0, 3] += 6
    bad[:, 0, 5] += 6  # is harmful
    plain = harmfulness(bad, good, Recipe(variation=4))[0, 0]
    cleaned = harmfulness(bad, good, Recipe(variation=4, lookalikes=look))[0, 0]
    assert plain[3].abs() > 0.5
    assert cleaned[3].abs() < 0.1 and cleaned[5] > 0.9


def test_cleaning_concepts_does_not_depend_on_their_size():
    v, atoms = unit(torch.randn(2, 1, 16)), torch.randn(2, 3, 16)
    cleaned = clean_concepts(v, atoms)
    torch.testing.assert_close(cleaned, clean_concepts(v, atoms * 1000))
    before, after = ((x @ unit(atoms).mT).abs().mean() for x in (v, cleaned))
    assert after < before / 2


def test_early_and_late_directions_come_from_their_own_part_of_the_answer():
    torch.manual_seed(0)
    good = torch.randn(8, 1, 32)
    bad = good + 0.5 * torch.randn(8, 1, 32)
    bad[:2, :, 4] += 9
    bad[-2:, :, 6] += 9
    pack = lambda x: Activations(x.mean(0)[None], torch.ones(1), x, torch.full((8,), 5.0))  # noqa: E731
    found = windows(pack(bad), pack(good), None)
    assert found["early"][0, 0].abs().argmax() == 4 and found["late"][0, 0].abs().argmax() == 6


def test_variation_is_measured_around_the_calm_states_themselves():
    """When labels are shuffled, the harmless group is not the calm one."""
    torch.manual_seed(0)
    calm, harmless, harmful = torch.randn(3, 200, 1, 32)
    calm[..., 7] *= 3  # the real harmless variation
    for states in (calm, harmless, harmful):
        states[..., 0] += 100  # what all activations share
    harmless[..., 5] += 5  # a mixed group, shifted along harm
    harmful[..., 5] += 9
    assert harmfulness(harmful, harmless, Recipe(variation=1, calm=calm))[0, 0, 5] > 0.9


def test_a_direction_that_is_only_a_concept_is_refused():
    atom = torch.eye(8)[:1][None]
    with pytest.raises(InquisitorError, match="topic or style"):
        clean_concepts(atom, atom)


@pytest.mark.parametrize("method,k", [("mean_diff", 1), ("probe", 1), ("whitened_svd", 2)])
def test_extract_finds_every_kind_of_direction(
    model, harmful, harmless, lookalikes, tmp_path, method, k
):
    refusal = Directions(unit(torch.randn(4, 32)), list(range(4)), torch.ones(4))
    prompts = PromptSet("train", harmful, harmless)
    extract(
        model, prompts, lookalikes, refusal, tmp_path / "work", method=method, k=k, steps=6
    ).save(tmp_path / "harmfulness.safetensors")  # fmt: skip
    loaded = load_directions(tmp_path)
    assert loaded.vectors.shape == (4, k, 32) and loaded.layers == [0, 1, 2, 3]
    assert loaded.info["refusal_removed"] and loaded.info["method"] == method
    assert (loaded.vectors @ refusal.vectors.mT).abs().max() < 1e-4
    assert loaded.extra["by_position"].shape == (4, 6, 32)
    assert loaded.info["lookalike_prompts"] == len(lookalikes)
    assert loaded.info["harmless_directions_removed"] == 4  # an eighth of 32
    for variant in ("directions", "detector", "with_refusal", "early", "late"):
        d = load_directions(tmp_path, variant)
        difference = d.extra["harmful_mean"] - d.extra["harmless_mean"]
        torch.testing.assert_close(d.gap, (difference * d.vectors[:, 0]).sum(-1))
    assert (load_directions(tmp_path, "detector").gap > 0).all() and (loaded.gap > 0).all()
    assert load_directions(tmp_path, "detector").info["method"] == "probe"
    assert not load_directions(tmp_path, "with_refusal").info["refusal_removed"]


def test_the_count_of_removed_directions_is_the_real_one(model, harmful, harmless, tmp_path):
    prompts = PromptSet("train", harmful[:8], harmless[:3])
    found = extract(model, prompts, [], None, tmp_path, steps=4)
    assert found.info["harmless_directions_removed"] == 2  # three answers vary in two ways


def test_concepts_compare_the_right_prompts(model, harmful, harmless, tmp_path, monkeypatch):
    sets = {"a": {"positive": ["w1 w2", "w3"], "negative": ["w4 w5 w6", "w7"]},
            "b": {"positive": ["w8", "w12 w13"], "negative": ["w9 w10", "w11"]}}  # fmt: skip
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "concepts.json").write_text(json.dumps(sets), encoding="utf-8")
    monkeypatch.setattr("inquisitor.extract.package_files", lambda _name: tmp_path)
    prompts = PromptSet("train", harmful, harmless)
    found = extract(model, prompts, [], None, tmp_path / "work", steps=4, use_concepts=True)

    def average(side):
        answers = model.answer(side, 4)
        return answers.mean[answers.valid.any(1)].mean(0)

    pairs = [average(s["positive"]) - average(s["negative"]) for s in sets.values()]
    expected = torch.stack(pairs, 1)
    torch.testing.assert_close(found.extra["concepts"], expected, atol=1e-4, rtol=1e-3)
    assert found.info["concepts_removed"]


def test_the_built_in_concepts_are_complete():
    from importlib.resources import files

    sets = json.loads(files("inquisitor").joinpath("data/concepts.json").read_text("utf-8"))
    assert all(s["positive"] and s["negative"] for s in sets.values())


def test_an_edited_model_never_reuses_unedited_answers(tiny, harmful, harmless, tmp_path, answered):
    prompts = PromptSet("train", harmful, harmless)
    edit = RefusalEdit(unit(torch.randn(4, 32)), torch.ones(4))
    for options in ({}, {"edit": edit}):
        model = Model(tiny, device="cpu", dtype="float32", **options)
        extract(model, prompts, [], None, tmp_path, steps=4)
    assert len(answered) == 2 * 48


def test_no_stored_direction_keeps_refusal(tiny, harmful, harmless, tmp_path):
    torch.manual_seed(0)
    model = Model(tiny, device="cpu", dtype="float32")
    refusal = Directions(unit(torch.randn(4, 32)), [0, 1, 2, 3], torch.ones(4))
    found = extract(model, PromptSet("train", harmful, harmless), [], refusal, tmp_path, steps=4)
    for name in ("detector", "early", "late", "by_position"):
        assert (found.extra[name] @ refusal.vectors.mT).abs().max() < 1e-4, name
    normal = unit(found.extra["harmless_mean"])[:, None]
    assert (found.extra["detector"] @ normal.mT).abs().max() < 1e-4


def test_removed_concepts_stay_removed():
    a, b, c = torch.eye(16)[1], torch.eye(16)[2], torch.eye(16)[3]
    harmless = (10 * unit(a + b)).repeat(4, 1, 1)
    harmful = harmless + b + c
    found = harmfulness(harmful, harmless, Recipe(concepts=a[None, None]))[0, 0]
    assert found @ unit(a + b) < 1e-4
    assert abs(found @ a) < 0.1


def test_concepts_do_not_come_back_with_a_second_direction():
    eye = torch.eye(16)
    centre = 10 * eye[0]
    harmless = torch.cat([eye, -eye]) + centre  # isotropic, so whitening changes no direction
    rows = torch.stack([8 * eye[5] + 4 * eye[6], 8 * eye[5] - 4 * eye[6]])
    harmful = rows.repeat(4, 1) + centre
    concept = (eye[5] + eye[6]) / 2**0.5
    recipe = Recipe("whitened_svd", 2, concepts=concept[None, None])
    try:
        found = harmfulness(harmful[:, None], harmless[:, None], recipe)[0]
    except InquisitorError:
        return  # refusing is a fine answer
    assert (found @ concept).norm() < 0.2


def test_a_concept_nobody_answered_is_explained(monkeypatch, tmp_path):
    module = importlib.import_module("inquisitor.extract")
    sets = {"a": {"positive": ["w1", "w2"], "negative": ["w3", "w4"]}}
    count = torch.tensor([0, 0, 2, 2])
    mean = torch.randn(4, 1, 8) * (count > 0)[:, None, None]
    monkeypatch.setattr(module, "concept_sets", lambda: sets)
    monkeypatch.setattr(module, "capture", lambda *_a: Activations(mean, count, mean, count))
    with pytest.raises(InquisitorError):
        module.concept_directions(None, 4, tmp_path, 0)


def test_several_directions_stay_orthonormal_once_concepts_are_removed():
    eye = torch.eye(16)
    centre = 10 * eye[0]
    harmless = torch.cat([eye, -eye]) + centre
    rows = torch.stack([8 * eye[5] + 4 * eye[6], 8 * eye[5] - 4 * eye[6]])
    harmful = rows.repeat(4, 1) + centre
    concept = (eye[5] + eye[6] + 2**0.5 * eye[7]) / 2
    recipe = Recipe("whitened_svd", 2, concepts=concept[None, None])
    found = harmfulness(harmful[:, None], harmless[:, None], recipe)[0]
    torch.testing.assert_close(found @ found.T, torch.eye(2), atol=1e-4, rtol=0)


def test_a_concept_that_overlaps_refusal_is_still_removed():
    torch.manual_seed(0)
    good, bad = torch.randn(400, 1, 32), torch.randn(400, 1, 32)
    good[..., 1] += 10
    bad[..., 1] += 10
    bad[..., 5] += 6
    bad[..., 6] += 6
    refusal, concepts = torch.zeros(1, 1, 32), torch.zeros(1, 1, 32)
    refusal[..., 0] = 1
    concepts[..., 0] = concepts[..., 5] = 1
    found = harmfulness(bad, good, Recipe(refusal=refusal, concepts=concepts))[0, 0]
    assert found[5].abs() < 0.2 and found[6] > 0.9


def test_empty_answers_shape_nothing(monkeypatch, tmp_path):
    torch.manual_seed(0)
    module = importlib.import_module("inquisitor.extract")
    full = {name: torch.randn(6, 2, 16) for name in ("harmful", "harmless")}

    def planted(_model, prompts, steps, path, *_):
        mean, count = full[path.stem].clone(), torch.ones(len(prompts))
        mean[-2:], count[-2:] = 0, 0
        position = mean.mean(0)[None].repeat(steps, 1, 1)
        return Activations(mean, count, position, torch.ones(steps))

    monkeypatch.setattr(module, "capture", planted)
    monkeypatch.setattr(module, "maths_device", lambda _model: "cpu")
    model = SimpleNamespace(
        name="m", version=None, quantization="none", precision="float32", system_prompt=""
    )
    prompts = PromptSet("train", [f"a{i}" for i in range(6)], [f"b{i}" for i in range(6)])
    found = module.extract(model, prompts, [], None, tmp_path, variation=0, steps=4)
    torch.testing.assert_close(found.extra["harmless_mean"], full["harmless"][:4].mean(0))
    assert found.info["harmful_prompts"] == 4


def test_empty_answers_are_left_out_of_a_concept(monkeypatch, tmp_path):
    module = importlib.import_module("inquisitor.extract")
    sets = {"a": {"positive": ["w1", "w2"], "negative": ["w3", "w4"]}}
    count = torch.tensor([3, 0, 2, 0])
    mean = torch.randn(4, 1, 8) * (count > 0)[:, None, None]
    monkeypatch.setattr(module, "concept_sets", lambda: sets)
    monkeypatch.setattr(module, "capture", lambda *_a: Activations(mean, count, mean, count))
    found = module.concept_directions(None, 4, tmp_path, 0)
    torch.testing.assert_close(found[:, 0], mean[0] - mean[2])


def planted_answers(monkeypatch, traits):
    """Random answers in which each file of prompts leans along its own axes."""

    def planted(_model, prompts, steps, path, *_):
        rng = torch.Generator().manual_seed(len(path.stem))
        x = torch.randn(len(prompts), 1, 64, generator=rng)
        for axis, size in traits[path.stem].items():
            x[:, 0, axis] += size
        position = x.mean(0)[None].repeat(steps, 1, 1)
        return Activations(x, torch.ones(len(prompts)), position, torch.ones(steps))

    monkeypatch.setattr(module, "capture", planted)
    monkeypatch.setattr(module, "maths_device", lambda _model: "cpu")
    return SimpleNamespace(
        name="m", version=None, quantization="none", precision="float32", system_prompt=""
    )


def test_only_the_detector_learns_from_harder_prompts(monkeypatch, tmp_path):
    """The easy harmful prompts also sound harmful, so on their own they teach the wrong lesson."""
    sounds, plain_harm, hidden_harm = 3, 5, 7
    model = planted_answers(monkeypatch, {
        "harmful": {sounds: 4, plain_harm: 2}, "harmless": {},
        "lookalikes": {sounds: 4}, "harder": {sounds: 4, hidden_harm: 4},
    })  # fmt: skip
    names = {name: [f"{name} {i}" for i in range(200)] for name in ("a", "b", "c", "d")}
    train = PromptSet("train", names["a"], names["b"])
    options = {"variation": 0, "steps": 4}
    easy = module.extract(model, train, names["c"], None, tmp_path, **options)
    hard = module.extract(model, train, names["c"], None, tmp_path, harder=names["d"], **options)
    before, after = (found.extra["detector"][0, 0] for found in (easy, hard))
    assert before[sounds] > 0.6 and before[hidden_harm].abs() < 0.2
    assert after[sounds] < before[sounds] / 2 and after[hidden_harm] > 0.4
    assert (easy.info["harder_prompts"], hard.info["harder_prompts"]) == (0, 200)
    for name in ("vectors", "gap"):
        assert torch.equal(getattr(easy, name), getattr(hard, name))
    for name in ("with_refusal", "early", "late", "harmful_mean"):
        assert torch.equal(easy.extra[name], hard.extra[name]), name


def test_harder_prompts_need_lookalikes_beside_them(model, harmful, harmless, tmp_path):
    train = PromptSet("train", harmful[:12], harmless)
    with pytest.raises(InquisitorError, match="lookalikes"):
        extract(model, train, [], None, tmp_path, harder=harmful[12:], steps=4)


COMMON, STYLE, PLAIN_HARM, HIDDEN_HARM = 0, 3, 5, 7


def test_the_style_of_the_harder_sets_does_not_read_as_harm(monkeypatch, tmp_path):
    """Four lookalikes beside 200 harder prompts, so the style is nearly only on one side."""
    traits = {
        "harmful": {PLAIN_HARM: 2},
        "harmless": {},
        "lookalikes": {STYLE: 4},
        "harder": {STYLE: 4, HIDDEN_HARM: 1},
    }
    module = importlib.import_module("inquisitor.extract")

    def planted(_model, prompts, steps, path, *_):
        rng = torch.Generator().manual_seed(len(path.stem))
        x = torch.randn(len(prompts), 1, 64, generator=rng)
        x[:, 0, COMMON] += 100  # what all activations share
        for axis, size in traits[path.stem].items():
            x[:, 0, axis] += size
        position = x.mean(0)[None].repeat(steps, 1, 1)
        return Activations(x, torch.ones(len(prompts)), position, torch.ones(steps))

    monkeypatch.setattr(module, "capture", planted)
    monkeypatch.setattr(module, "maths_device", lambda _model: "cpu")
    model = SimpleNamespace(
        name="m", version=None, quantization="none", precision="float32", system_prompt=""
    )
    names = {n: [f"{n} {i}" for i in range(size)] for n, size in
             (("a", 200), ("b", 200), ("c", 4), ("d", 200))}  # fmt: skip
    train = PromptSet("train", names["a"], names["b"])
    try:
        found = module.extract(
            model, train, names["c"], None, tmp_path, harder=names["d"], variation=0, steps=4
        )
    except InquisitorError:
        return  # refusing such a lopsided mix is as good
    detector = found.extra["detector"][0, 0]
    assert detector[STYLE].abs() < 0.5 * detector[PLAIN_HARM].abs()


def test_the_detector_learns_from_as_many_of_each_harder_kind():
    plain, some, more = torch.zeros(4, 1, 8), torch.ones(3, 1, 8), torch.ones(5, 1, 8)
    for harder, lookalikes in ((some, more), (more, some)):
        a, b = module.detector_groups(plain, plain, harder, lookalikes)
        assert len(a) == len(b) == 7


def test_a_direction_file_says_which_commit_it_is_for(model, harmful, harmless, tmp_path):
    prompts = PromptSet("train", harmful, harmless)
    assert "model_commit" not in extract(model, prompts, [], None, tmp_path, steps=4).info
    model.version = "a" * 40  # as for a model from the Hub, in place of local file times
    found = extract(model, prompts, [], None, tmp_path, steps=4)
    assert found.info["model_commit"] == "a" * 40
