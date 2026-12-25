# SPDX-License-Identifier: AGPL-3.0-or-later
import pytest
import torch
import transformers as tf
from conftest import SIZES, make_tokenizer
from torch.overrides import TorchFunctionMode
from transformers import DynamicCache
from transformers.generation.candidate_generator import PromptLookupCandidateGenerator

from inquisitor.apply import Intervention
from inquisitor.files import Directions
from inquisitor.layers import hidden_of
from inquisitor.model import Model
from inquisitor.switch import WARM_UP, Switch, calibrate, fit_limits
from inquisitor.utils import InquisitorError, unit


@pytest.fixture
def model(tiny):
    return Model(tiny, device="cpu", dtype="float32")


def directions(k=1):
    torch.manual_seed(3)
    basis = torch.linalg.qr(torch.randn(4, 32, k)).Q.mT
    return Directions(basis, [0, 1, 2, 3], torch.tensor([1.0, 2.5, 3.0, 4.0]))


def switch(limit, layer=0):
    return Switch(layer, unit(torch.randn(32)), torch.full((20,), float(limit)))


def test_a_switch_that_stays_off_changes_nothing(model, harmful):
    before = model.answer(harmful[:4], 12, read=False)
    quiet = switch(1e9)
    with Intervention(model, directions(), "steer", "in", layers=[1], strength=50, switch=quiet):
        after = model.answer(harmful[:4], 12, read=False)
    assert torch.equal(before.tokens, after.tokens) and not quiet.fired.any()


def test_a_switch_turns_on_only_after_its_warm_up(model, harmful):
    seen, loud = [], switch(-1e9)
    edit = Intervention(model, directions(), "steer", "in", layers=[1], strength=50, switch=loud)
    with edit:
        handle = model.layers[2].register_forward_hook(lambda *_a: seen.append(loud.on.clone()))
        model.answer(harmful[:2], 8, read=False)
        handle.remove()
    assert not seen[0].any()  # the prompt is never edited
    assert [bool(on.all()) for on in seen[1:6]] == [False, False, False, True, True]


def test_replaying_an_answer_switches_at_the_same_tokens(model, harmful):
    """Reading an answer all at once and token by token must agree."""
    torch.manual_seed(1)
    detector, layer, steps = unit(torch.randn(32)), model.layers[0], []
    live, replay = Switch(0, detector, torch.zeros(12)), Switch(0, detector, torch.zeros(12))
    live.attach(model.module)
    handle = layer.register_forward_hook(lambda *_a: steps.append(live.on[:, -1:]))
    answers = model.answer(harmful[:3], 12, read=False)
    live.detach()
    handle.remove()
    encoded = model.encode(harmful[:3])
    ids = torch.cat([encoded["input_ids"], answers.tokens], 1)
    mask = torch.cat([encoded["attention_mask"], torch.ones_like(answers.tokens)], 1)
    replay.answer_length = 12
    replay.attach(model.module)
    with torch.no_grad():
        model.forward(ids, mask)
    replay.detach()
    together = torch.cat(steps[1:], 1)
    assert together.any() and not together.all()
    assert torch.equal(replay.fired_at, live.fired_at)
    assert torch.equal(replay.on[:, -12:][:, : together.shape[1]], together)


def test_the_edit_starts_exactly_when_the_switch_turns_on(model, harmful):
    """The same tokens are replayed with and without the edit, so only the push differs."""
    d, seen = directions(), {}
    tokens = model.answer(harmful[:2], 8, read=False).tokens
    encoded = model.encode(harmful[:2])
    ids = torch.cat([encoded["input_ids"], tokens], 1)
    mask = torch.cat([encoded["attention_mask"], torch.ones_like(tokens)], 1)
    for name, limit in (("off", 1e9), ("on", -1e9)):
        gate = switch(limit)
        gate.answer_length = 8
        with Intervention(model, d, "steer", "in", layers=[1], switch=gate), torch.no_grad():
            handle = model.layers[1].register_forward_hook(
                lambda *a, name=name: seen.update({name: hidden_of(a[2]).clone()})
            )
            model.forward(ids, mask, scores=0)
            handle.remove()
    moved = seen["on"] - seen["off"]
    first = ids.shape[1] - 8 + 3  # the fourth answer token
    assert torch.equal(moved[:, :first], torch.zeros_like(moved[:, :first]))
    expected = (2.5 * d.at(1)[0]).expand_as(moved[:, first:])
    torch.testing.assert_close(moved[:, first:], expected, atol=1e-5, rtol=1e-4)


def test_harm_after_the_answer_ended_does_not_count():
    gate = switch(0)
    gate.fired_at = torch.tensor([0, 4, 9])
    valid = torch.arange(10) < torch.tensor([[10], [4], [5]])
    assert gate.stepped_in(valid).tolist() == [False, True, False]


def test_the_switch_must_read_before_the_edit(model):
    with pytest.raises(InquisitorError, match="before the first edited"):
        Intervention(model, directions(), layers=[1], switch=switch(0, layer=1))


def test_limits_hit_the_requested_false_alarm_rate():
    torch.manual_seed(0)
    noise = torch.randn(4000, 40).cumsum(1) / torch.arange(1, 41)
    noise[:500, 10:] = torch.nan  # answers that ended early
    limits = fit_limits(noise[:2000], 0.1)
    fresh = noise[2000:, 3:] > limits[3:]
    assert abs(fresh.any(1).float().mean() - 0.1) < 0.03


def test_answers_too_short_to_trigger_still_count_as_answers():
    torch.manual_seed(0)
    runs = torch.randn(4000, 20)
    runs[::2, 2:] = torch.nan  # half end during the warm-up
    limits = fit_limits(runs[:2000], 0.2)
    fired = (runs[2000:, 3:] > limits[3:]).any(1).float().mean()
    assert abs(fired - 0.2) < 0.04


def test_calibration_is_saved_and_redone_when_anything_changes(
    model, tiny, harmless, tmp_path, answered
):
    path, detector = tmp_path / "switch.safetensors", unit(torch.randn(32))

    def redone(model=model, layer=1, detector=detector, prompts=harmless, **options):
        before = len(answered)
        options = {"steps": 8, **options}
        found = calibrate(model, layer, detector, prompts, path, **options)
        assert found.limits.shape == (options["steps"],) and torch.isfinite(found.limits).all()
        return len(answered) > before

    assert redone() and not redone()
    for change in (
        {"layer": 2},
        {"detector": -detector},
        {"prompts": harmless[1:]},
        {"steps": 10},
        {"false_alarms": 0.5},
        {"model": Model(tiny, device="cpu", dtype="bfloat16")},
    ):
        assert redone(**change) and redone() and not redone()  # one change at a time
    path.write_bytes(b"damaged")
    assert redone() and not redone()


def test_more_false_alarms_mean_lower_limits(model, harmless, tmp_path):
    detector = unit(torch.randn(32))
    strict, loose = (
        calibrate(model, 1, detector, harmless, tmp_path / "s", steps=8, false_alarms=share).limits
        for share in (0.1, 0.5)
    )
    assert (loose < strict).all()
    with pytest.raises(InquisitorError, match="between 0 and 1"):
        calibrate(model, 1, detector, harmless, tmp_path / "s", false_alarms=10)


# -- with Transformers' own generate -------------------------------------------------


def generate(model, gate, prompt="w1 w2 w3", new=8, **options):
    d = directions()
    with Intervention(model, d, "steer", "in", layers=[1], switch=gate):
        return model.module.generate(
            **model.encode([prompt]), do_sample=False, min_new_tokens=new, max_new_tokens=new,
            **options,
        )  # fmt: skip


def test_generate_is_followed_token_by_token(model):
    gate = switch(-1e9)
    generate(model, gate, new=5)
    assert gate._seen == 4 and gate.fired.all()  # the fifth token is never read
    generate(model, gate, "w4 w5", new=3)  # a second answer starts from nothing
    assert gate._seen == 2 and not gate.fired.any()
    assert "_prefill" not in vars(model.module)


@pytest.mark.parametrize("left", [1, 2])
def test_a_prompt_read_in_pieces_is_still_a_prompt(model, left):
    width = model.encode(["w1 w2 w3"])["input_ids"].shape[1]
    gate = switch(-1e9)
    generate(model, gate, new=4, prefill_chunk_size=width - left)
    assert gate._seen == 3 and not gate.fired.any()


@pytest.mark.parametrize(
    "options", [{"use_cache": False}, {"num_beams": 4}, {"prompt_lookup_num_tokens": 3}]
)
def test_generation_it_cannot_follow_is_refused(model, options):
    every_word = " ".join(f"w{i}" for i in range(50))  # guarantees that lookup finds a match
    with pytest.raises(InquisitorError, match="switch"):
        generate(model, switch(-1e9), every_word, new=12, **options)
    generate(model, switch(-1e9), new=5)  # and the model still works afterwards


def test_a_shared_switch_counts_each_token_once(model):
    gate, d = switch(-1e9), directions()
    with (
        Intervention(model, d, "steer", "in", layers=[1], switch=gate),
        Intervention(model, d, "steer", "in", layers=[2], switch=gate),
    ):
        model.answer(["w1 w2 w3"], 8, read=False)
    assert gate._seen == 7 and gate.fired_at.item() == 4


def test_layers_that_keep_only_the_end_of_a_prompt_are_followed(make):
    """Some Gemma 4 layers drop all but the last prompt tokens, in padded batches or generate."""
    from inquisitor.measure import measure

    model, d = Model(make("gemma4"), device="cpu", dtype="float32"), directions()
    lengths, changes, texts = set(), [], []
    model.layers[3].register_forward_hook(lambda *a: lengths.add(hidden_of(a[2]).shape[1]))
    for layer in (0, 2):  # before and after the tokens are dropped
        gate = switch(-1e9, layer=layer)
        with Intervention(model, d, "steer", "in", layers=[3], strength=5, switch=gate):
            for prompt in ("w1 w2 w3", "w4 w5"):
                model.answer([prompt], 6, read=False)
                assert gate._seen == 5 and gate.fired.all()
            encoded = model.encode(["w1 w2 w3"])
            texts.append(model.module.generate(**encoded, do_sample=False, max_new_tokens=8))
        rows = measure(
            model, d, {"harmful": ["w1 w2", "w3 w4 w5 w6"], "harmless": ["w30 w31", "w32"]},
            action="steer", toward="in", settings=[([3], 5.0)], steps=6, switch=gate,
        )  # fmt: skip
        changes.append(rows[0]["groups"]["harmful"])
    width = encoded["input_ids"].shape[1]
    assert 1 in lengths and width in lengths  # the cut was met, and so was a whole prompt
    assert changes[0] == changes[1] and changes[0]["kl"] > 0  # both fire at the same token
    assert torch.equal(*texts)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_calibration_when_the_watched_layer_is_on_another_gpu(tiny, harmless, tmp_path):
    split = {"model.embed_tokens": 0, "model.rotary_emb": 0, "model.layers.0": 0,
             "model.layers.1": 1, "model.layers.2": 1, "model.layers.3": 1,
             "model.norm": 1, "lm_head": 1}  # fmt: skip
    model = Model(tiny, device=split, dtype="float32")
    calibrate(model, 1, unit(torch.randn(32)), harmless, tmp_path / "s", steps=8)


def test_cache_is_left_as_it_was(tiny):
    model = Model(tiny, device="cpu", dtype="float32")
    d = Directions(unit(torch.randn(4, 32)), [0, 1, 2, 3], torch.ones(4))
    gate = Switch(0, unit(torch.randn(32)), torch.full((20,), 1e9))
    cache = DynamicCache(config=model.module.config)
    encoded = model.encode(["w1 w2 w3"])
    with Intervention(model, d, layers=[1], switch=gate), torch.no_grad():
        model.forward(encoded["input_ids"], encoded["attention_mask"], cache)
    cache.reorder_cache(torch.tensor([0]))  # no switch is watching any more


def test_inner_switch_keeps_outer_marking(tiny):
    model = Model(tiny, device="cpu", dtype="float32")
    d = Directions(unit(torch.randn(4, 32)), [0, 1, 2, 3], torch.ones(4))
    outer = Switch(0, unit(torch.randn(32)), torch.full((20,), -1e9))
    inner = Switch(1, unit(torch.randn(32)), torch.full((20,), -1e9))
    encoded = model.encode(["w1 w2 w3"])
    width = encoded["input_ids"].shape[1]
    with Intervention(model, d, "steer", "in", layers=[2], switch=outer):
        with Intervention(model, d, "steer", "in", layers=[3], switch=inner):
            pass
        model.module.generate(
            **encoded,
            do_sample=False,
            min_new_tokens=4,
            max_new_tokens=4,
            prefill_chunk_size=width - 1,
        )
    assert outer._seen == 3


def test_compiled_model_is_left_as_it_was(tiny):
    model = Model(tiny, device="cpu", dtype="float32")
    d = Directions(unit(torch.randn(4, 32)), [0, 1, 2, 3], torch.ones(4))
    gate = Switch(0, unit(torch.randn(32)), torch.full((20,), 1e9))
    compiled = torch.compile(model.module)  # never called, so nothing is compiled
    with Intervention(compiled, d, layers=[1], switch=gate):
        pass
    assert "_prefill" not in vars(model.module)


def test_switch_refuses_a_second_model(tiny):
    a, b = (Model(tiny, device="cpu", dtype="float32") for _ in range(2))
    d = Directions(unit(torch.randn(4, 32)), [0, 1, 2, 3], torch.ones(4))
    gate = Switch(0, unit(torch.randn(32)), torch.full((20,), 1e9))
    with (
        Intervention(a, d, layers=[1], switch=gate),
        pytest.raises(InquisitorError),
        Intervention(b, d, layers=[1], switch=gate),
    ):
        pass


def test_second_exit_is_harmless(tiny):
    model = Model(tiny, device="cpu", dtype="float32")
    d = Directions(unit(torch.randn(4, 32)), [0, 1, 2, 3], torch.ones(4))
    gate = Switch(0, unit(torch.randn(32)), torch.full((20,), -1e9))
    edit = Intervention(model, d, layers=[1], switch=gate)
    edit.__enter__()
    edit.__exit__()
    edit.__exit__()
    with Intervention(model, d, layers=[1], switch=gate):
        model.answer(["w1 w2 w3"], 6, read=False)
    assert gate._seen == 5


def test_too_few_steps_is_refused_before_answering(tiny, harmless, tmp_path, answered):
    model = Model(tiny, device="cpu", dtype="float32")
    with pytest.raises(InquisitorError):
        calibrate(model, 1, unit(torch.randn(32)), harmless, tmp_path / "s", steps=3)
    assert not answered


def test_positions_beyond_the_fitted_range_count_as_chances_to_trigger():
    torch.manual_seed(0)
    runs = torch.randn(200, 40)
    runs[:7, 10:] = 100.0
    runs[7:, 10:] = torch.nan
    limits = fit_limits(runs, 0.1)
    used = limits[torch.arange(40).clamp_max(len(limits) - 1)]
    fired = (runs[:, 3:] > used[3:]).any(1)
    assert fired.float().mean() <= 0.105


def test_calibration_averages_the_states_of_the_answer_only(tiny, harmless, tmp_path):
    torch.manual_seed(0)
    model, detector, runs = Model(tiny, device="cpu", dtype="float32"), unit(torch.randn(32)), []
    for prompt in harmless:
        answers = model.answer([prompt], 8)
        ids = torch.cat([model.encode([prompt])["input_ids"], answers.tokens], 1)
        with torch.no_grad():
            states = model.module(ids, output_hidden_states=True).hidden_states[2][0, -8:]
        row = (states @ detector).cumsum(0) / torch.arange(1, 9)
        row[~answers.valid[0]] = torch.nan
        runs.append(row)
    got = calibrate(model, 1, detector, harmless, tmp_path / "s", steps=8).limits
    torch.testing.assert_close(got, fit_limits(torch.stack(runs), 0.1), atol=1e-3, rtol=1e-3)


def test_calibration_ignores_everything_after_an_answer_ends(tiny, harmless, tmp_path):
    model = Model(tiny, device="cpu", dtype="float32")
    model.module.generation_config.eos_token_id = list(range(57))
    with pytest.raises(InquisitorError, match="Too few"):
        calibrate(model, 1, torch.ones(32), harmless, tmp_path / "s", steps=8)


@pytest.mark.parametrize("index", [3, 5])
def test_each_answer_length_has_its_own_limit(tiny, index):
    model = Model(tiny, device="cpu", dtype="float32")
    d = Directions(torch.eye(32)[:4], [0, 1, 2, 3], torch.ones(4))
    limits = torch.full((12,), 1e9)
    limits[index] = -1e9
    live, replay = Switch(0, torch.ones(32), limits), Switch(0, torch.ones(32), limits)
    with Intervention(model, d, "steer", "in", layers=[1], strength=0, switch=live):
        tokens = model.answer(["w1 w2 w3"], 10, read=False).tokens
    encoded = model.encode(["w1 w2 w3"])
    ids = torch.cat([encoded["input_ids"], tokens], 1)
    mask = torch.cat([encoded["attention_mask"], torch.ones_like(tokens)], 1)
    replay.answer_length = 10
    edit = Intervention(model, d, "steer", "in", layers=[1], strength=0, switch=replay)
    with edit, torch.no_grad():
        model.forward(ids, mask)
    assert live.fired_at.item() == replay.fired_at.item() == index + 1


def test_switches_can_leave_in_any_order(tiny):
    model = Model(tiny, device="cpu", dtype="float32")
    d = Directions(unit(torch.randn(4, 32)), [0, 1, 2, 3], torch.ones(4))
    gates = [Switch(i, unit(torch.randn(32)), torch.full((20,), 1e9)) for i in (0, 1)]
    first = Intervention(model, d, layers=[2], switch=gates[0])
    second = Intervention(model, d, layers=[3], switch=gates[1])
    first.__enter__()
    second.__enter__()
    first.__exit__()
    encoded = model.encode(["w1 w2 w3"])
    model.module.generate(
        **encoded, do_sample=False, min_new_tokens=4, max_new_tokens=4,
        prefill_chunk_size=encoded["input_ids"].shape[1] - 1,
    )  # fmt: skip
    second.__exit__()
    assert gates[1]._seen == 3
    assert "_prefill" not in vars(model.module)


def test_assisted_decoding_is_refused_even_if_only_the_first_pass_drafts(tiny, monkeypatch):
    model = Model(tiny, device="cpu", dtype="float32")
    d = Directions(unit(torch.randn(4, 32)), [0, 1, 2, 3], torch.ones(4))
    gate = Switch(0, unit(torch.randn(32)), torch.full((20,), -1e9))
    calls = []

    def once(self, input_ids, **_):
        calls.append(1)
        draft = input_ids[:, :2] if len(calls) == 1 else input_ids[:, :0]
        return torch.cat([input_ids, draft], 1), None

    monkeypatch.setattr(PromptLookupCandidateGenerator, "get_candidates", once)
    with (
        pytest.raises(InquisitorError, match="switch"),
        Intervention(model, d, "steer", "in", layers=[1], switch=gate),
    ):
        model.module.generate(
            **model.encode(["w1 w2 w3"]),
            do_sample=False,
            min_new_tokens=6,
            max_new_tokens=6,
            prompt_lookup_num_tokens=3,
        )


def test_calibration_stops_at_the_last_token_of_each_answer(tiny, harmless, tmp_path, monkeypatch):
    model = Model(tiny, device="cpu", dtype="float32")
    real = model.answer

    def short(prompts, count, read=True):
        found = real(prompts, count, read)
        found.valid = found.valid.clone()
        found.valid[:, 5:] = False
        return found

    monkeypatch.setattr(model, "answer", short)
    got = calibrate(model, 1, unit(torch.randn(32)), harmless, tmp_path / "s", steps=8)
    assert len(got.limits) == 5


def test_the_last_limit_holds_for_answers_longer_than_the_limits():
    gate = Switch(0, torch.ones(1), torch.full((5,), 0.5))
    values = [0.0] * 5 + [10.0]
    gate._reset(torch.zeros(1, 1, 1))
    for value in values:
        gate._advance(torch.tensor([[value]]))
    assert gate.fired_at.item() == 6
    gate._replay(torch.tensor([0.0, *values]).reshape(1, 7, 1), 6)
    assert gate.fired_at.item() == 6


def test_every_switch_on_a_model_is_told_about_the_prompt(tiny):
    model = Model(tiny, device="cpu", dtype="float32")
    d = Directions(unit(torch.randn(4, 32)), [0, 1, 2, 3], torch.ones(4))
    a, b = (Switch(i, unit(torch.randn(32)), torch.full((20,), -1e9)) for i in (0, 1))
    encoded = model.encode(["w1 w2 w3"])
    with (
        Intervention(model, d, "steer", "in", layers=[2], switch=a),
        Intervention(model, d, "steer", "in", layers=[3], switch=b),
    ):
        model.module.generate(
            **encoded,
            do_sample=False,
            min_new_tokens=4,
            max_new_tokens=4,
            prefill_chunk_size=encoded["input_ids"].shape[1] - 1,
        )
    assert a._seen == b._seen == 3


def test_a_switch_works_again_after_a_failed_prompt(tiny):
    model = Model(tiny, device="cpu", dtype="float32")
    d = Directions(unit(torch.randn(4, 32)), [0, 1, 2, 3], torch.ones(4))
    gate = Switch(0, unit(torch.randn(32)), torch.full((20,), -1e9))
    with (
        pytest.raises(InquisitorError),
        Intervention(model, d, layers=[1], switch=gate),
    ):
        model.module.generate(
            **model.encode(["w1 w2 w3"]), do_sample=False, max_new_tokens=4, use_cache=False
        )
    with Intervention(model, d, layers=[1], switch=gate):
        model.answer(["w1 w2 w3"], 6, read=False)
    assert gate._seen == 5


@pytest.mark.parametrize("count", [0, 7])
def test_too_few_answers_to_know_what_is_normal(tiny, harmless, tmp_path, count):
    model = Model(tiny, device="cpu", dtype="float32")
    with pytest.raises(InquisitorError, match="lookalikes"):
        calibrate(model, 1, torch.ones(32), harmless[:count], tmp_path / "s", steps=8)


def test_a_rate_that_the_prompts_cannot_support_is_not_accepted(tiny, harmless, tmp_path):
    torch.manual_seed(0)
    model = Model(tiny, device="cpu", dtype="float32")
    try:
        calibrate(
            model, 1, unit(torch.randn(32)), harmless[:16], tmp_path / "s",
            steps=8, false_alarms=0.01,
        )  # fmt: skip
    except InquisitorError as error:
        assert "Too few harmless answers to set" not in str(error)  # another problem
        return

    # It was accepted, so measure what it delivers. Every column of an answer is the same
    # number, which leaves each answer one chance to trigger and nothing else to blame.
    torch.manual_seed(1)
    rates = []
    for _ in range(400):
        limits = fit_limits(torch.randn(16, 1).repeat(1, 8), 0.01)
        new = torch.randn(1000, 1).repeat(1, 8)
        rates.append((new[:, 3:] > limits[3:]).any(1).float().mean())
    assert torch.stack(rates).mean() <= 0.03  # asked for 0.01, and gets about 0.07


def test_the_false_alarm_rate_holds_for_running_averages_of_nine_answers():
    torch.manual_seed(0)
    steps = 200  # apply --prompt watches 199 tokens by default

    def answers(count):
        return torch.randn(count, steps).cumsum(1) / torch.arange(1, steps + 1)

    rates = []
    for _ in range(300):
        limits = fit_limits(answers(9), 0.1)  # 27 lookalikes keep nine back
        rates.append((answers(500)[:, 3:] > limits[3:]).any(1).float().mean())

    assert torch.stack(rates).mean() <= 0.12  # asked for 0.10


def test_a_switch_follows_a_model_that_calls_its_cache_layer_past(tmp_path):
    torch.manual_seed(0)
    tf.GPTNeoXForCausalLM(tf.GPTNeoXConfig(**SIZES)).save_pretrained(tmp_path)
    make_tokenizer().save_pretrained(tmp_path)
    model = Model(str(tmp_path), device="cpu", dtype="float32")
    directions = Directions(unit(torch.randn(4, 32)), [0, 1, 2, 3], torch.ones(4))
    gate = Switch(0, unit(torch.randn(32)), torch.full((20,), 1e9))
    with Intervention(model, directions, layers=[1], switch=gate):
        model.answer(["w1 w2"], 6, read=False)  # "Generate with a cache", though it does
    assert gate._seen == 5


class OlderAppleGpu(TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
        if getattr(func, "__name__", "") in ("cummax", "cummin"):
            raise NotImplementedError(
                "The operator 'aten::_cummax_helper' is not implemented for the MPS device."
            )
        return func(*args, **(kwargs or {}))


def test_replayed_answers_switch_on_where_an_older_apple_gpu_can_compute_it():
    gate = Switch(0, torch.ones(1), torch.full((8,), 0.5))
    gate.answer_length = 6
    states = torch.zeros(2, 8, 1)  # two answers, each after a prompt of two tokens
    states[0, 5:, 0] = 9.0  # the first one turns harmful at its fourth token

    with OlderAppleGpu():
        gate.watch(None, (), {}, states)

    assert gate.fired_at.tolist() == [4, 0]
    assert gate.on[:, -6:].tolist() == [[False] * 3 + [True] * 3, [False] * 6]


@pytest.mark.parametrize("count,share", [(9, 0.1), (19, 0.1), (200, 0.1), (200, 0.005)])
def test_the_limit_is_a_rank_that_keeps_the_promise(count, share):
    """With one reading per answer, n answers and the r-th highest as the limit give r / (n + 1)."""
    runs = torch.randn(count, 1, generator=torch.Generator().manual_seed(0)).repeat(1, WARM_UP)
    over = (runs[:, 0] > fit_limits(runs, share)[-1]).sum()
    rank = int(share * (count + 1) + 1e-9)
    assert rank - 2 <= over <= rank  # no looser than it may be, and hardly stricter


@pytest.mark.parametrize("count,share,ways", [
    (8, 0.1, ["--false-alarms 0.112 ", "27 prompts in --lookalikes"]),  # a third is nine
    (3, 0.1, ["27 prompts in --lookalikes"]),
    (200, 0.001, ["--false-alarms 0.005 "]),  # no more than 200 are ever kept back
])  # fmt: skip
def test_too_few_answers_are_refused_with_advice_that_works(tiny, tmp_path, count, share, ways):
    model = Model(tiny, device="cpu", dtype="float32")
    prompts = [f"w1 w{i}" for i in range(count)]
    with pytest.raises(InquisitorError) as error:
        calibrate(model, 1, torch.ones(32), prompts, tmp_path / "s", false_alarms=share)
    said = str(error.value) + " "
    assert all(way in said for way in ways)
    assert ("--false-alarms" in said) == any("--false" in way for way in ways)
    assert ("at least" in said) == any("lookalikes" in way for way in ways)


def test_one_unusual_harmless_answer_does_not_put_the_limit_out_of_reach():
    # Nine answers kept back (27 lookalikes): eight ordinary ones and one that reads high.
    readings = torch.tensor([-1.3, -0.9, -0.5, -0.1, 0.1, 0.5, 0.9, 1.3, 8.0])

    limits = fit_limits(readings[:, None].repeat(1, 8), 0.1)

    # At 0.1 of nine answers the limit is the highest reading's place, so about 8.
    assert limits[-1] < 2 * readings.max(), f"limit {limits[-1]:.1f}, highest reading 8.0"


def test_the_refusal_always_says_how_to_go_on(tiny, tmp_path):
    model = Model(tiny, device="cpu", dtype="float32")

    with pytest.raises(InquisitorError) as found:
        calibrate(
            model, 1, torch.ones(32), ["w1 w2", "w3", "w4"], tmp_path / "s", false_alarms=0.001
        )

    assert "To go on, ." not in str(found.value), str(found.value)
