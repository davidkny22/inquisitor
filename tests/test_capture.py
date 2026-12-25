# SPDX-License-Identifier: AGPL-3.0-or-later
import pytest
import torch

from inquisitor.capture import capture
from inquisitor.files import load_tensors
from inquisitor.model import Model

ORDER = ["w1 w2 w3", "w4", "w5 w6 w7 w8 w9", "w10 w11"]  # sorting this is not its own inverse


def test_capture_resumes_to_the_same_answer(tiny, harmful, tmp_path, monkeypatch):
    monkeypatch.setattr("inquisitor.capture.SAVE_EVERY", 5)
    model = Model(tiny, device="cpu", dtype="float32")
    whole = capture(model, harmful, 6, tmp_path / "whole.safetensors", batch_size=5)

    answer, calls = model.answer, []

    def interrupted(*args, **kwargs):
        calls.append(1)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return answer(*args, **kwargs)

    monkeypatch.setattr(model, "answer", interrupted)
    path = tmp_path / "part.safetensors"
    with pytest.raises(KeyboardInterrupt):
        capture(model, harmful, 6, path, batch_size=5)
    assert load_tensors(path)[1]["done"] == 10
    monkeypatch.setattr(model, "answer", answer)
    resumed = capture(model, harmful, 6, path, batch_size=2)
    for name in ("mean", "count", "position_mean", "position_count"):
        torch.testing.assert_close(getattr(resumed, name), getattr(whole, name))


def test_position_averages_match_a_plain_forward_pass(tiny, tmp_path):
    model, prompts = Model(tiny, device="cpu", dtype="float32"), ["w1 w2 w3", "w4 w5"]
    found = capture(model, prompts, 5, tmp_path / "a.safetensors")
    rows = []
    for prompt in prompts:
        ids = model.encode([prompt])["input_ids"]
        answer = model.answer([prompt], 5)
        with torch.no_grad():
            states = model.module(torch.cat([ids, answer.tokens], 1), output_hidden_states=True)
        rows.append((states.hidden_states[2][0, -5:], answer.valid[0]))
    for step in range(5):
        kept = [state[step] for state, valid in rows if valid[step]]
        assert found.position_count[step] == len(kept)
        if kept:
            expected = torch.stack(kept).mean(0)
            torch.testing.assert_close(found.position_mean[step, 1], expected, atol=1e-4, rtol=1e-3)


def test_rows_come_back_in_prompt_order(tiny_each, tmp_path):
    model = Model(tiny_each, device="cpu", dtype="float32")
    found = capture(model, ORDER, 5, tmp_path / "a.safetensors", batch_size=2)
    for i, prompt in enumerate(ORDER):
        alone = model.answer([prompt], 5)
        torch.testing.assert_close(found.mean[i], alone.mean[0], atol=1e-4, rtol=1e-3)
        assert found.count[i] == alone.valid.sum()


def test_saved_answers_are_reused_only_for_the_same_work(tiny, tmp_path, answered, monkeypatch):
    path = tmp_path / "a.safetensors"

    def redone(prompts=ORDER, steps=4, **options):
        before = len(answered)
        model = Model(tiny, **{"device": "cpu", "dtype": "float32", **options})
        found = capture(model, prompts, steps, path)
        assert len(found.mean) == len(prompts)
        return len(answered) > before

    assert redone() and not redone()
    for change in ({"prompts": ORDER[:3]}, {"steps": 5}, {"system_prompt": "w9"},
                   {"dtype": "bfloat16"}):  # fmt: skip
        assert redone(**change) and redone() and not redone()  # one change at a time
    path.write_bytes(b"damaged")
    assert redone() and not redone()
    monkeypatch.setattr("inquisitor.capture.FORMAT", 0)  # files from another version
    assert redone()


def test_a_resumed_capture_answers_only_what_is_left(tiny, harmful, tmp_path, monkeypatch):
    monkeypatch.setattr("inquisitor.capture.SAVE_EVERY", 5)
    model = Model(tiny, device="cpu", dtype="float32")
    real, calls, again = model.answer, [], []

    def stopping(batch, *args):
        if len(calls) == 2:
            raise KeyboardInterrupt
        calls.append(1)
        return real(batch, *args)

    path = tmp_path / "a.safetensors"
    monkeypatch.setattr(model, "answer", stopping)
    with pytest.raises(KeyboardInterrupt):
        capture(model, harmful, 6, path, batch_size=5)
    monkeypatch.setattr(model, "answer", lambda batch, *a: again.extend(batch) or real(batch, *a))
    capture(model, harmful, 6, path, batch_size=5)
    assert len(again) == len(harmful) - 10
