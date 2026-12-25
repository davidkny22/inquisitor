# SPDX-License-Identifier: AGPL-3.0-or-later
from contextlib import nullcontext

import pytest
import torch

from inquisitor.apply import Intervention
from inquisitor.files import Directions
from inquisitor.layers import hidden_of
from inquisitor.measure import measure
from inquisitor.model import Model
from inquisitor.switch import Switch
from inquisitor.utils import InquisitorError, unit


@pytest.fixture
def model(tiny):
    return Model(tiny, device="cpu", dtype="float32")


def directions(k=1):
    torch.manual_seed(3)
    basis = torch.linalg.qr(torch.randn(4, 32, k)).Q.mT
    return Directions(basis, [0, 1, 2, 3], torch.tensor([1.0, 2.5, 3.0, 4.0]))


def test_measure_reports_change_beside_a_control(model, harmful, harmless):
    rows = measure(
        model, directions(), {"harmful": harmful[:6], "harmless": harmless[:6]},
        action="project", toward="out", steps=5, batch_size=4,
        settings=[([1], 0.0), ([1], 1.0), ([1, 2], 1.0)],
    )  # fmt: skip
    nothing, removed, two = rows
    assert nothing["groups"]["harmful"]["kl"] == 0
    assert nothing["groups"]["harmful"]["top1_agreement"] == 1
    harm = removed["groups"]["harmful"]
    assert harm["kl"] > 0 and harm["control_kl"] > 0 and harm["kl"] != harm["control_kl"]
    assert abs(removed["gap_remaining_by_layer"]["1"]) < 1e-3
    assert list(two["gap_remaining_by_layer"]) == ["1", "2", "3"]
    assert abs(two["gap_remaining_by_layer"]["2"]) < 1e-3


def test_kl_and_agreement_match_transformers(model):
    """Computed again from two plain passes over the same answer."""
    d, steps = directions(), 5
    prompt = model.encode(["w1 w2 w3"])["input_ids"]
    ids = torch.cat([prompt, model.answer(["w1 w2 w3"], steps, read=False).tokens], 1)
    edit = Intervention(model, d, "steer", "in", layers=[1], strength=8)
    with torch.no_grad():
        plain = model.module(ids).logits[0, -steps - 1 : -1].log_softmax(-1)
        with edit:
            edited = model.module(ids).logits[0, -steps - 1 : -1].log_softmax(-1)
    groups = {"harmful": ["w1 w2 w3"], "harmless": ["w30 w31"]}
    rows = measure(
        model, d, groups, action="steer", toward="in", settings=[([1], 8.0)], steps=steps
    )
    found = rows[0]["groups"]["harmful"]
    kl = torch.nn.functional.kl_div(edited, plain, log_target=True, reduction="batchmean")
    assert found["kl"] == pytest.approx(kl.item(), abs=2e-4)
    same = (plain.argmax(-1) == edited.argmax(-1)).float().mean().item()
    assert found["top1_agreement"] == pytest.approx(same, abs=1e-3)


def test_control_repeats_the_distances_of_the_edit_at_every_layer(model, monkeypatch):
    """The edit empties the direction early, so later layers must not be sized from the control."""
    d = Directions(unit(torch.randn(32)).expand(4, 32).clone(), [0, 1, 2, 3], torch.ones(4))
    pushes, make = {}, Intervention._hook

    def recording(self, layer):
        edit = make(self, layer)

        def wrapped(module, inputs, output):
            new = edit(module, inputs, output)
            pushes[self.control_seed, layer] = (hidden_of(new) - hidden_of(output)).norm(dim=-1)
            return new

        return wrapped

    monkeypatch.setattr(Intervention, "_hook", recording)
    measure(
        model, d, {"harmful": ["w1 w2 w3"], "harmless": ["w30 w31 w32"]},
        action="project", toward="out", settings=[([1, 2], 1.0)], steps=4,
    )  # fmt: skip
    torch.testing.assert_close(pushes[0, 2], pushes[None, 2], atol=1e-4, rtol=1e-2)


def test_a_switch_is_reported_and_left_ready_for_live_answers(model, harmful, harmless):
    groups = {"harmful": harmful[:3], "harmless": harmless[:3]}
    for limit, share in ((-1e9, 1), (1e9, 0)):
        gate = Switch(0, unit(torch.randn(32)), torch.full((20,), float(limit)))
        rows = measure(
            model, directions(), groups, action="steer", toward="in", settings=[([1], 9.0)],
            steps=6, switch=gate,
        )  # fmt: skip
        found = rows[0]["groups"]["harmful"]
        assert found["switched_on"] == share and gate.answer_length is None
        assert (found["kl"] > 0) == bool(share) and (found["control_kl"] > 0) == bool(share)


def test_firing_on_the_last_token_is_not_an_edit(tiny, harmful, harmless):
    model = Model(tiny, device="cpu", dtype="float32")
    d = Directions(unit(torch.randn(4, 32)), [0, 1, 2, 3], torch.ones(4))
    gate = Switch(0, unit(torch.randn(32)), torch.tensor([1e9] * 5 + [-1e9]))
    rows = measure(
        model,
        d,
        {"harmful": harmful[:6], "harmless": harmless[:6]},
        action="steer",
        toward="in",
        settings=[([1], 9.0)],
        steps=6,
        switch=gate,
    )
    found = rows[0]["groups"]["harmful"]
    assert found["kl"] == 0
    assert found["switched_on"] == 0


def test_empty_group_is_explained(tiny, harmless):
    model = Model(tiny, device="cpu", dtype="float32")
    d = Directions(unit(torch.randn(4, 32)), [0, 1, 2, 3], torch.ones(4))
    with pytest.raises(InquisitorError):
        measure(
            model,
            d,
            {"harmful": [], "harmless": harmless[:2]},
            action="steer",
            toward="in",
            settings=[([1], 1.0)],
            steps=3,
        )


def test_measure_compares_only_the_answer_itself(tiny):
    torch.manual_seed(3)
    basis = torch.linalg.qr(torch.randn(4, 32, 1)).Q.mT
    d = Directions(basis, [0, 1, 2, 3], torch.tensor([1.0, 2.5, 3.0, 4.0]))
    model, steps, p = Model(tiny, device="cpu", dtype="float32"), 8, "w1 w2"
    tokens = model.answer([p], steps, read=False).tokens[0].tolist()
    count = next(i for i, t in enumerate(tokens) if t != tokens[0])
    model.module.generation_config.eos_token_id = [2, tokens[count]]
    ids = torch.cat(
        [model.encode([p])["input_ids"], model.answer([p], steps, read=False).tokens], 1
    )
    with torch.no_grad():
        plain = model.module(ids).logits[0, -steps - 1 : -1][:count].log_softmax(-1)
        with Intervention(model, d, "steer", "in", layers=[1], strength=8):
            edited = model.module(ids).logits[0, -steps - 1 : -1][:count].log_softmax(-1)
    rows = measure(
        model,
        d,
        {"harmful": [p], "harmless": [p]},
        action="steer",
        toward="in",
        settings=[([1], 8.0)],
        steps=steps,
    )
    kl = torch.nn.functional.kl_div(edited, plain, log_target=True, reduction="batchmean")
    assert rows[0]["groups"]["harmful"]["kl"] == pytest.approx(kl.item(), abs=2e-4)


def test_strength_zero_edits_nothing(tiny, harmful, harmless):
    model = Model(tiny, device="cpu", dtype="float32")
    d = Directions(unit(torch.randn(4, 32)), [0, 1, 2, 3], torch.ones(4))
    groups = {"harmful": harmful[:3], "harmless": harmless[:3]}
    rows = measure(model, d, groups, action="steer", toward="in", settings=[([1], 0.0)], steps=4)
    assert rows[0]["groups"]["harmful"]["switched_on"] == 0


def test_the_remaining_gap_is_read_over_answer_tokens_only(tiny, monkeypatch):
    torch.manual_seed(3)
    d = Directions(torch.linalg.qr(torch.randn(4, 32, 1)).Q.mT, [0, 1, 2, 3], torch.ones(4))
    model, steps = Model(tiny, device="cpu", dtype="float32"), 8
    real = model.answer

    def short(prompts, count, read=True):
        found = real(prompts, count, read)
        found.valid = found.valid.clone()
        found.valid[:, 3:] = False
        return found

    def along(prompt, edit):
        found = short([prompt], steps, False)
        ids = torch.cat([model.encode([prompt])["input_ids"], found.tokens], 1)
        seen = {}
        with edit, torch.no_grad():
            handles = [
                model.layers[i].register_forward_hook(
                    lambda _m, _a, out, i=i: seen.update({i: hidden_of(out)[0, -steps:]})
                )
                for i in range(4)
            ]
            model.module(ids)
            for handle in handles:
                handle.remove()
        keep = found.valid[0]
        return torch.stack([seen[i][keep] @ d.vectors[i, 0] for i in range(4)], 1).mean(0)

    def edit():
        return Intervention(model, d, "project", "in", layers=[1], strength=8)

    base = along("w1 w2", nullcontext()) - along("w30 w31", nullcontext())
    now = along("w1 w2", edit()) - along("w30 w31", edit())
    monkeypatch.setattr(model, "answer", short)
    groups = {"harmful": ["w1 w2"], "harmless": ["w30 w31"]}
    rows = measure(
        model, d, groups, action="project", toward="in", settings=[([1], 8.0)], steps=steps
    )
    found = rows[0]["gap_remaining_by_layer"]
    for layer in (1, 2, 3):
        expected = (now[layer] / base[layer]).item()
        assert found[str(layer)] == pytest.approx(expected, rel=1e-2, abs=2e-3)


def test_firing_after_a_short_answer_ended_is_not_an_edit(tiny, harmful, harmless, monkeypatch):
    model = Model(tiny, device="cpu", dtype="float32")
    real = model.answer

    def short(prompts, count, read=True):
        found = real(prompts, count, read)
        found.valid = found.valid.clone()
        found.valid[:, 3:] = False
        return found

    monkeypatch.setattr(model, "answer", short)
    d = Directions(unit(torch.randn(4, 32)), [0, 1, 2, 3], torch.ones(4))
    gate = Switch(0, unit(torch.randn(32)), torch.full((20,), -1e9))
    groups = {"harmful": harmful[:3], "harmless": harmless[:3]}
    rows = measure(
        model, d, groups, action="steer", toward="in", settings=[([1], 9.0)], steps=6, switch=gate
    )
    found = rows[0]["groups"]["harmful"]
    assert found["switched_on"] == 0 and found["kl"] == 0


def test_measure_preserves_the_norm_when_asked(tiny):
    torch.manual_seed(3)
    basis = torch.linalg.qr(torch.randn(4, 32, 1)).Q.mT
    d = Directions(basis, [0, 1, 2, 3], torch.tensor([1.0, 2.5, 3.0, 4.0]))
    model, steps = Model(tiny, device="cpu", dtype="float32"), 5
    prompt = model.encode(["w1 w2 w3"])["input_ids"]
    ids = torch.cat([prompt, model.answer(["w1 w2 w3"], steps, read=False).tokens], 1)
    edit = Intervention(model, d, "steer", "in", layers=[1], strength=8, preserve_norm=True)
    with torch.no_grad():
        plain = model.module(ids).logits[0, -steps - 1 : -1].log_softmax(-1)
        with edit:
            edited = model.module(ids).logits[0, -steps - 1 : -1].log_softmax(-1)
    rows = measure(
        model, d, {"harmful": ["w1 w2 w3"], "harmless": ["w30 w31"]}, action="steer", toward="in",
        settings=[([1], 8.0)], steps=steps, preserve_norm=True,
    )  # fmt: skip
    kl = torch.nn.functional.kl_div(edited, plain, log_target=True, reduction="batchmean")
    assert rows[0]["groups"]["harmful"]["kl"] == pytest.approx(kl.item(), abs=2e-4)


def test_unanswered_prompts_do_not_water_down_a_measurement(tiny, monkeypatch):
    torch.manual_seed(0)
    model = Model(tiny, device="cpu", dtype="float32")
    d = Directions(unit(torch.randn(4, 32)), [0, 1, 2, 3], torch.ones(4))
    real = model.answer

    def answer(batch, count, read=True):
        found = real(batch, count, read)
        found.valid = found.valid.clone()
        for row, prompt in enumerate(batch):
            found.valid[row] = prompt != "w9"  # only this one is left unanswered
        return found

    monkeypatch.setattr(model, "answer", answer)
    options = {"action": "steer", "toward": "in", "settings": [([1], 9.0)], "steps": 4}
    alone = measure(model, d, {"harmful": ["w1 w2"], "harmless": ["w30 w31"]}, **options)
    mixed = measure(model, d, {"harmful": ["w1 w2", "w9"], "harmless": ["w30 w31"]}, **options)
    before, after = (rows[0]["groups"]["harmful"] for rows in (alone, mixed))
    assert after["answers"] == 1
    assert after["kl"] == pytest.approx(before["kl"], abs=2e-4)
