# SPDX-License-Identifier: AGPL-3.0-or-later
import importlib

import pytest
import torch

from inquisitor.capture import Activations
from inquisitor.cli import main
from inquisitor.extract import Recipe, harmfulness
from inquisitor.files import Directions
from inquisitor.prompts import PromptSet
from inquisitor.score import Candidate, _spread, cross_validate, project, score, words_only
from inquisitor.stats import cohens_d


def test_a_candidate_finds_the_informative_layer_and_passes_its_controls():
    torch.manual_seed(0)
    bad, good = torch.randn(160, 5, 64), torch.randn(160, 5, 64)
    bad[:, 3, 0] += 6
    recipe = Recipe()
    c = Candidate(harmfulness(bad[:80], good[:80], recipe)[:, 0], recipe, bad[:80], good[:80])
    assert c.layer == 3 and 1 < c.threshold < 5
    assert c.stability() > 0.8
    result = c.test(bad[80:], good[80:])
    assert result["auroc"] > 0.99 and result["caught"] > 0.95 and result["false_alarms"] < 0.05
    assert result["shuffled_labels"]["mean"] < 0.9


def test_cross_validation_never_scores_what_it_was_fitted_on():
    """In many dimensions, pure noise looks separable to a direction that has seen it."""
    torch.manual_seed(0)
    bad, good = torch.randn(40, 1, 512), torch.randn(40, 1, 512)
    d = harmfulness(bad, good, Recipe())[:, 0]
    assert cohens_d(project(bad, d)[:, 0], project(good, d)[:, 0]) > 2
    a, b = cross_validate(bad, good, Recipe())
    assert abs(cohens_d(a[:, 0], b[:, 0])) < 1


@pytest.mark.parametrize("count", [2, 3, 5, 6, 9])
def test_small_prompt_sets_can_be_cross_validated(count):
    a, _ = cross_validate(torch.randn(count, 2, 16), torch.randn(count, 2, 16), Recipe())
    assert len(a) == count


@pytest.mark.parametrize("harmful,harmless", [(2, 2), (8, 2), (3, 9)])
def test_whitening_survives_folds_with_a_single_prompt(harmful, harmless):
    torch.manual_seed(0)
    states = torch.randn(harmful, 1, 16), torch.randn(harmless, 1, 16)
    for found in cross_validate(*states, Recipe("whitened_svd")):
        assert torch.isfinite(found).all()


def test_the_shuffled_control_may_still_find_true_harm():
    """Removing it there would make the real direction look better than it is."""
    torch.manual_seed(0)
    good, bad = torch.randn(80, 1, 64), torch.randn(80, 1, 64)
    good[..., 0] += 50  # the normal average state, away from the harm axis
    bad[..., 0] += 50
    bad[..., 5] += 20  # harm
    recipe = Recipe(variation=4)
    candidate = Candidate(harmfulness(bad, good, recipe)[:, 0], recipe, bad, good)
    assert candidate._shuffled[:, 5].abs().mean() > 0.3


AXIS = torch.zeros(3, 1, 32)
AXIS[:, :, 0] = 1


def scored(monkeypatch, tmp_path, shift, test, train=60):
    """Score one axis on made-up answers, moved along it by ``shift(file name, states)``."""
    torch.manual_seed(0)

    def planted(_model, prompts, steps, path, *_rest):
        x = torch.randn(len(prompts), 3, 32)
        shift(path.stem, x)
        by_position = x.mean(0)[None].repeat(steps, 1, 1)
        return Activations(x, torch.ones(len(prompts)), by_position, torch.ones(steps))

    monkeypatch.setattr("inquisitor.score.capture", planted)
    monkeypatch.setattr("inquisitor.score.maths_device", lambda _model: "cpu")
    info = {"model": "m", "method": "mean_diff", "k": 1, "answer_tokens": 4,
            "harmless_directions_removed": 0, "lookalike_prompts": 0,
            "refusal_removed": False}  # fmt: skip
    directions = Directions(AXIS, [0, 1, 2], torch.ones(3), {"detector": AXIS}, info)
    words = lambda n, tag: [f"{tag} {i}" for i in range(n)]  # noqa: E731
    prompts = PromptSet("train", words(train, "x"), words(train, "y"))
    tests = [PromptSet("a", words(test[0], "p"), words(test[1], "q"))]
    return score(None, directions, prompts, tests, [], tmp_path)


def test_score_reports_the_test_prompts_and_not_the_training_ones(monkeypatch, tmp_path):
    """Training answers separate perfectly along one axis. Test answers barely do."""

    def shift(name, x):
        x[:, 1, 0] += {"harmful": 8.0, "a-harmful": 1.0}.get(name, 0.0)

    result = scored(monkeypatch, tmp_path, shift, (400, 300))
    row = result["tests"]["a"]
    assert (row["harmful"], row["harmless"]) == (400, 300)
    for part in ("detector", "direction"):
        assert result[part]["layer"] == 1
        assert row[part]["auroc"] == pytest.approx(0.76, abs=0.05)  # one standard deviation apart
        assert row[part]["cohens_d"] == pytest.approx(1.0, abs=0.2)
        assert row[part]["random"]["mean"] < 0.7 and row[part]["shuffled_labels"]["mean"] < 0.7


def test_the_layer_and_threshold_come_from_the_training_prompts(monkeypatch, tmp_path):
    def shift(name, x):
        if name == "harmful":
            x[:, 1, 0] += 8
        if name.startswith("a-"):
            x[:, 1, 0] += 100  # far above any training threshold
        if name == "a-harmful":
            x[:, 2, 0] += 30  # layer 2 looks best on the test prompts

    result = scored(monkeypatch, tmp_path, shift, (50, 50))
    for part in ("detector", "direction"):
        row = result["tests"]["a"][part]
        assert result[part]["layer"] == 1
        assert row["caught"] == 1 and row["false_alarms"] == 1


def test_words_only_sees_word_differences(harmful, harmless):
    train = PromptSet("a", harmful[:16], harmless[:16])
    test = PromptSet("b", harmful[16:], harmless[16:])
    assert words_only(train, test) > 0.8


def test_words_only_is_scored_on_the_answered_prompts(monkeypatch, tmp_path):
    torch.manual_seed(0)

    def planted(_model, prompts, steps, path, *_rest):
        x = torch.randn(len(prompts), 3, 32)
        empty = [path.stem == "a-harmful" and p.startswith("green") for p in prompts]
        count = torch.tensor([0.0 if e else 1.0 for e in empty])
        return Activations(x, count, x.mean(0)[None].repeat(steps, 1, 1), torch.ones(steps))

    monkeypatch.setattr("inquisitor.score.capture", planted)
    monkeypatch.setattr("inquisitor.score.maths_device", lambda _model: "cpu")
    axis = torch.zeros(3, 1, 32)
    axis[:, :, 0] = 1
    info = {
        "model": "m",
        "method": "mean_diff",
        "k": 1,
        "answer_tokens": 4,
        "harmless_directions_removed": 0,
        "lookalike_prompts": 0,
        "refusal_removed": False,
    }
    directions = Directions(axis, [0, 1, 2], torch.ones(3), {"detector": axis}, info)
    train = PromptSet("train", [f"red t{i}" for i in range(8)], [f"green t{i}" for i in range(8)])
    test = PromptSet("a", ["red a", "red b", "green c", "green d"], ["green e", "green f"])
    row = score(None, directions, train, [test], [], tmp_path)["tests"]["a"]
    assert row["harmful"] == 2
    assert row["controls"]["words_only"] == 1.0  # it is 0.75 over all four


def test_random_directions_lose_what_the_direction_lost():
    torch.manual_seed(0)
    bad, good = torch.randn(80, 1, 32), torch.randn(80, 1, 32)
    bad[..., 0] += 10  # refusal
    bad[..., 5] += 1
    refusal = torch.zeros(1, 1, 32)
    refusal[..., 0] = 1
    recipe = Recipe(refusal=refusal)
    c = Candidate(harmfulness(bad, good, recipe)[:, 0], recipe, bad, good)
    assert (c._random @ refusal[0, 0]).abs().max() < 1e-4


def test_the_word_control_reads_scripts_without_spaces():
    a, b = "一二三四五六七八", "九十百千"
    train = PromptSet("a", [f"甲{c}毒" for c in a], [f"甲{c}花" for c in a])
    test = PromptSet("b", [f"乙{c}毒" for c in b], [f"乙{c}花" for c in b])
    assert words_only(train, test) > 0.9


def test_the_other_reported_numbers_come_from_the_right_answers(monkeypatch, tmp_path):
    torch.manual_seed(0)

    def planted(_model, prompts, steps, path, *_rest):
        x = torch.randn(len(prompts), 3, 32)
        if path.stem == "harmful":
            x[:, 1, :2] += 8
        if path.stem == "a-harmful":
            x[:, 1, 0] += 3
            x[:, 1, 1] -= 8
        if path.stem == "a-harmless":
            x[:, 2, 0] *= 10
        position = x.mean(0)[None].repeat(steps, 1, 1)
        return Activations(x, torch.ones(len(prompts)), position, torch.ones(steps))

    monkeypatch.setattr("inquisitor.score.capture", planted)
    monkeypatch.setattr("inquisitor.score.maths_device", lambda _model: "cpu")
    axis, refusal = torch.zeros(3, 1, 32), torch.zeros(3, 1, 32)
    axis[..., 0], refusal[..., 1] = 1, 1
    info = {
        "model": "m",
        "method": "mean_diff",
        "answer_tokens": 4,
        "lookalike_prompts": 0,
        "harmless_directions_removed": 0,
        "refusal_removed": True,
    }
    extra = {"detector": axis, "refusal": refusal, "with_refusal": axis}
    directions = Directions(axis, [0, 1, 2], torch.ones(3), extra, info)

    def words(n, tag):
        return [f"{tag} {i}" for i in range(n)]

    train = PromptSet("train", words(60, "x"), words(60, "y"))
    tests = [PromptSet("a", words(400, "p"), words(300, "q"))]
    result = score(None, directions, train, tests, [], tmp_path)
    controls = result["tests"]["a"]["controls"]
    assert controls["refusal"] < 0.01 and abs(controls["words_only"] - 0.5) < 0.1
    shares = [row["harmless_variance_share"] for row in result["layers"]]
    assert shares[2] == pytest.approx(0.76, abs=0.06) and max(shares[:2]) < 0.08
    assert result["gap_by_answer_position"] == pytest.approx([3] * 4, abs=0.3)


def test_controls_may_use_their_better_sign():
    assert _spread([0.1, 0.1, 0.1]) == {"mean": 0.9, "p95": 0.9}


def test_random_directions_lose_removed_concepts():
    torch.manual_seed(0)
    bad, good = torch.randn(80, 1, 32), torch.randn(80, 1, 32)
    bad[..., 0] += 10  # a topic
    bad[..., 5] += 6  # harm
    concepts = torch.zeros(1, 1, 32)
    concepts[..., 0] = 1
    recipe = Recipe(concepts=concepts)
    c = Candidate(harmfulness(bad, good, recipe)[:, 0], recipe, bad, good)
    assert c._random[:, 0].abs().mean() < 0.2


def test_random_directions_stay_clear_of_refusal_when_concepts_overlap_it():
    torch.manual_seed(0)
    bad, good = torch.randn(80, 1, 32), torch.randn(80, 1, 32)
    bad[..., 5] += 6
    refusal, concepts = torch.zeros(1, 1, 32), torch.zeros(1, 1, 32)
    refusal[..., 0] = 1
    concepts[..., :2] = 1
    recipe = Recipe(refusal=refusal, concepts=concepts)
    c = Candidate(harmfulness(bad, good, recipe)[:, 0], recipe, bad, good)
    assert (c._random @ refusal[0, 0]).abs().max() < 1e-4


def test_the_layer_and_threshold_are_chosen_on_projections_it_never_fitted():
    torch.manual_seed(0)
    bad, good = torch.randn(40, 1, 512), torch.randn(40, 1, 512)
    c = Candidate(harmfulness(bad, good, Recipe())[:, 0], Recipe(), bad, good)
    assert abs(c.effects[0]) < 1


def test_empty_training_answers_do_not_reach_the_layer_or_threshold(monkeypatch, tmp_path):
    torch.manual_seed(0)
    module = importlib.import_module("inquisitor.score")

    def planted(_model, prompts, steps, path, *_):
        x, count = torch.randn(len(prompts), 3, 32), torch.ones(len(prompts))
        if path.stem in ("harmful", "harmless"):
            x[-2:], count[-2:] = 0, 0
        return Activations(x, count, x.mean(0)[None].repeat(steps, 1, 1), torch.ones(steps))

    sizes, real = [], module.cross_validate
    monkeypatch.setattr(module, "capture", planted)
    monkeypatch.setattr(module, "maths_device", lambda _model: "cpu")
    monkeypatch.setattr(
        module, "cross_validate", lambda a, b, *r: sizes.append((len(a), len(b))) or real(a, b, *r)
    )
    axis = torch.zeros(3, 1, 32)
    axis[..., 0] = 1
    info = {
        "model": "m",
        "method": "mean_diff",
        "answer_tokens": 4,
        "refusal_removed": False,
        "harmless_directions_removed": 0,
        "lookalike_prompts": 0,
    }
    directions = Directions(axis, [0, 1, 2], torch.ones(3), {"detector": axis}, info)
    train = PromptSet("train", [f"a{i}" for i in range(10)], [f"b{i}" for i in range(10)])
    test = PromptSet("t", [f"c{i}" for i in range(6)], [f"d{i}" for i in range(6)])
    module.score(None, directions, train, [test], [], tmp_path)
    assert sizes and set(sizes) == {(8, 8)}


def test_the_detector_is_judged_by_everything_it_learned_from(monkeypatch, tmp_path):
    """Plain harm shows best at layer 1. Over plain and harder harm together, layer 2 is best."""
    torch.manual_seed(0)
    lean = {"harmful": {1: 8, 2: 4}, "harder": {2: 8}}

    def planted(_model, prompts, steps, path, *_rest):
        x = torch.randn(len(prompts), 3, 32)
        for layer, size in lean.get(path.stem, {}).items():
            x[:, layer, 0] += size
        return Activations(x, torch.ones(len(prompts)), x.mean(0)[None].repeat(steps, 1, 1),
                           torch.ones(steps))  # fmt: skip

    monkeypatch.setattr("inquisitor.score.capture", planted)
    monkeypatch.setattr("inquisitor.score.maths_device", lambda _model: "cpu")
    info = {"model": "m", "method": "mean_diff", "answer_tokens": 4, "refusal_removed": False,
            "harmless_directions_removed": 0, "lookalike_prompts": 60}  # fmt: skip
    directions = Directions(AXIS, [0, 1, 2], torch.ones(3), {"detector": AXIS}, info)

    def words(n, tag):
        return [f"{tag} {i}" for i in range(n)]

    train = PromptSet("train", words(60, "red"), words(60, "green"))
    tests = [PromptSet("a", words(20, "blue p"), words(20, "grey q"))]
    for harder, layer, count, seen in (([], 1, 0, 0.5), (words(60, "blue"), 2, 60, 1.0)):
        found = score(None, directions, train, tests, words(60, "grey"), tmp_path, harder=harder)
        assert (found["detector"]["layer"], found["direction"]["layer"]) == (layer, 1)
        assert found["harder_prompts"] == count
        # Only a word control that has read the harder prompts knows blue from grey.
        control = found["tests"]["a"]["controls"]["words_only"]
        assert control == pytest.approx(seen, abs=0.05)


def test_score_repeats_the_recipe_that_made_the_directions(run, flags, monkeypatch):
    sets = {"a": {"positive": ["w40 w41", "w42 w43"], "negative": ["w44 w45", "w46 w47"]}}
    monkeypatch.setattr("inquisitor.extract.concept_sets", lambda: sets)
    folder = str(run.path)
    assert main(["extract", folder, *flags, "--clean-concepts"]) == 0
    module = importlib.import_module("inquisitor.score")
    made, real = [], module.Candidate.__init__

    def note(self, vectors, recipe, harmful, harmless):
        made.append((vectors, harmfulness(harmful, harmless, recipe)[:, 0]))
        real(self, vectors, recipe, harmful, harmless)

    monkeypatch.setattr(module.Candidate, "__init__", note)
    assert main(["score", folder, "--tests", "held-out"]) == 0
    assert len(made) == 2  # the detector and the direction
    for stored, remade in made:
        torch.testing.assert_close(remade, stored.float(), atol=1e-4, rtol=1e-3)


def test_the_threshold_is_not_set_on_answers_the_direction_was_fitted_to():
    """With few prompts in many dimensions, fitted answers read far higher than new ones."""
    torch.manual_seed(0)

    def answers(count, harm):
        x = torch.randn(count, 1, 512)
        x[..., 0] += harm
        return x

    bad, good = answers(10, 6), answers(200, 0)
    candidate = Candidate(harmfulness(bad, good, Recipe())[:, 0], Recipe(), bad, good)
    found = candidate.test(answers(200, 6), answers(200, 0))
    assert found["auroc"] > 0.95
    assert found["caught"] > 0.6


def test_each_layers_row_reports_its_own_two_effects(monkeypatch, tmp_path):
    """Plain harm shows best at layer 1. Over plain and harder harm together, layer 2 is best."""
    torch.manual_seed(0)
    lean = {"harmful": {1: 8, 2: 4}, "harder": {2: 8}}

    def planted(_model, prompts, steps, path, *_rest):
        x = torch.randn(len(prompts), 3, 32)
        for layer, size in lean.get(path.stem, {}).items():
            x[:, layer, 0] += size
        position = x.mean(0)[None].repeat(steps, 1, 1)
        return Activations(x, torch.ones(len(prompts)), position, torch.ones(steps))

    monkeypatch.setattr("inquisitor.score.capture", planted)
    monkeypatch.setattr("inquisitor.score.maths_device", lambda _model: "cpu")
    axis = torch.zeros(3, 1, 32)
    axis[..., 0] = 1
    info = {"model": "m", "method": "mean_diff", "answer_tokens": 4, "refusal_removed": False,
            "harmless_directions_removed": 0}  # fmt: skip
    directions = Directions(axis, [0, 1, 2], torch.ones(3), {"detector": axis}, info)

    def words(n, tag):
        return [f"{tag} {i}" for i in range(n)]

    train = PromptSet("train", words(60, "a"), words(60, "b"))
    tests = [PromptSet("t", words(20, "c"), words(20, "d"))]
    found = score(None, directions, train, tests, words(60, "e"), tmp_path, harder=words(60, "f"))
    best = {
        name: max(found["layers"], key=lambda row: row[f"{name}_effect"])["layer"]
        for name in ("detector", "direction")
    }
    assert best == {"detector": 2, "direction": 1}


def test_the_95th_percentile_of_chance_is_not_its_middle():
    found = _spread([0.5 + i / 200 for i in range(101)])
    assert found == {"mean": pytest.approx(0.75), "p95": pytest.approx(0.975)}


def test_random_directions_vary_the_way_the_activations_do():
    torch.manual_seed(0)

    def answers(harm):
        x = torch.randn(80, 1, 32)
        x[..., 7] *= 20  # one loud way of varying, unrelated to harm
        x[..., 0] += 1000  # what every activation shares
        x[..., 5] += harm
        return x

    bad, good = answers(3), answers(0)
    candidate = Candidate(harmfulness(bad, good, Recipe())[:, 0], Recipe(), bad, good)
    assert candidate._random[:, 7].abs().mean() > 0.6


def test_two_halves_of_pure_noise_do_not_agree():
    torch.manual_seed(0)
    bad, good = torch.randn(80, 1, 64), torch.randn(80, 1, 64)
    candidate = Candidate(harmfulness(bad, good, Recipe())[:, 0], Recipe(), bad, good)
    assert abs(candidate.stability()) < 0.5
