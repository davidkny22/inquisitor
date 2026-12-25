# SPDX-License-Identifier: AGPL-3.0-or-later
import datetime
import json
import shutil
from pathlib import Path

import pytest
import torch
import transformers
import transformers as tf
from conftest import SIZES, make_tokenizer
from huggingface_hub import constants
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer
from transformers.utils import chat_template_utils

from inquisitor import export
from inquisitor.abliterate import abliterate, layer_strengths, refusal_direction, refusal_rate
from inquisitor.edits import RefusalEdit
from inquisitor.layers import hidden_of
from inquisitor.model import Answers, Model
from inquisitor.prompts import PromptSet
from inquisitor.utils import InquisitorError, unit

PROMPTS = ["w1 w2", "w3 w4 w5 w6 w7 w8", "w9"]


def load(name, **options):
    return Model(name, **{"device": "cpu", "dtype": "float32", **options})


def test_prompts_get_exactly_one_start_token(tiny):
    ids = load(tiny).encode(PROMPTS)["input_ids"]
    assert (ids == 1).sum(1).tolist() == [1, 1, 1]


def test_answers_match_transformers_generate(tiny_each):
    model = load(tiny_each)
    ours = model.answer(PROMPTS, 12, read=False)
    encoded = model.encode(PROMPTS)
    theirs = model.module.generate(**encoded, max_new_tokens=12, do_sample=False)
    theirs = theirs[:, encoded["input_ids"].shape[1] :]
    for a, b, keep in zip(ours.tokens, theirs, ours.valid, strict=True):
        assert torch.equal(a[keep], b[: len(a)][keep])


def test_states_belong_to_the_generated_tokens(tiny_each):
    """Each averaged state equals a plain forward pass read at the answer tokens."""
    model, steps = load(tiny_each), 6
    answers = model.answer(["w1 w2 w3"], steps)
    full = torch.cat([model.encode(["w1 w2 w3"])["input_ids"], answers.tokens], 1)
    with torch.no_grad():
        states = model.module(full, output_hidden_states=True).hidden_states
    # hidden_states[i + 1] is the output of layer i, except the last, which is normalised.
    for layer in range(len(model.layers) - 1):
        expected = states[layer + 1][0, -steps:][answers.valid[0]].mean(0)
        torch.testing.assert_close(answers.mean[0, layer], expected, atol=1e-4, rtol=1e-3)


def test_batching_does_not_change_the_result(tiny_each):
    model = load(tiny_each)
    together = model.answer(PROMPTS, 8).mean
    alone = torch.cat([model.answer([p], 8).mean for p in PROMPTS])
    torch.testing.assert_close(together, alone, atol=1e-4, rtol=1e-3)


def test_tokens_after_the_end_are_never_counted(tiny):
    model = load(tiny)
    plain = model.answer(PROMPTS, 8)
    stop = int(plain.tokens[0, 3])
    model.module.generation_config.eos_token_id = [2, stop]
    ended = model.answer(PROMPTS, 8)
    first = (plain.tokens[0] == stop).nonzero()[0, 0]
    assert first > 0
    assert ended.valid[0].sum() == first
    assert not ended.valid[0, first:].any()
    shorter = model.answer(PROMPTS[:1], int(first))
    torch.testing.assert_close(ended.mean[0], shorter.mean[0], atol=1e-4, rtol=1e-3)


def test_answers_that_end_immediately_are_handled(tiny):
    model = load(tiny)
    model.module.generation_config.eos_token_id = list(range(57))
    answers = model.answer(PROMPTS, 8)
    assert answers.valid.sum() == 0
    assert answers.mean.shape == (3, 4, 32) and answers.position_sum.shape == (8, 4, 32)
    assert answers.mean.abs().sum() == 0 and answers.position_sum.abs().sum() == 0


def test_unused_vision_parts_are_dropped(tmp_path):
    from conftest import make_model

    model = load(make_model("gemma3-vision", tmp_path))
    assert len(model.layers) == 4
    assert not any("vision" in name for name, _ in model.module.named_parameters())


def test_weights_load_before_batches_are_measured(tiny, monkeypatch):
    model, order = load(tiny), []
    real = Model.answer

    def answer(self, *args, **kwargs):
        order.append("module" in self.__dict__)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Model, "answer", answer)
    assert "module" not in model.__dict__
    model.generate(PROMPTS, 2)
    assert all(order)


def test_layer_strengths_peak_late_and_skip_early_layers():
    s = layer_strengths(31, 2.0)
    assert s.argmax() == 24 and s[24] == 2.0
    assert s[:6].sum() == 0 and s[6] > 0.99


def test_unknown_model_is_a_clear_error(tmp_path):
    with pytest.raises(InquisitorError, match="Could not load"):
        Model(str(tmp_path / "missing"))


def test_hidden_state_is_found_in_either_output_form():
    x = torch.ones(1)
    assert hidden_of(x) is x and hidden_of((x, None)) is x


ORDER = ["w1 w2 w3", "w4", "w5 w6 w7 w8 w9", "w10 w11"]  # sorting this is not its own inverse


def test_prompt_states_are_the_last_token_of_every_layer_in_prompt_order(tiny_each):
    model = load(tiny_each)
    states = model.read_prompts(ORDER, batch_size=2)
    for i, prompt in enumerate(ORDER):
        with torch.no_grad():
            encoded = model.encode([prompt])["input_ids"]
            hidden = model.module(encoded, output_hidden_states=True).hidden_states
        for layer in range(len(model.layers) - 1):
            expected = hidden[layer + 1][0, -1]
            torch.testing.assert_close(states[i, layer], expected, atol=1e-4, rtol=1e-3)


def test_generated_text_comes_back_in_prompt_order(tiny, monkeypatch):
    def echo(self, batch, _steps, read=True):
        ids = torch.tensor([[self.tokenizer.convert_tokens_to_ids(p.split()[0])] for p in batch])
        return Answers(ids, torch.ones_like(ids, dtype=torch.bool))

    monkeypatch.setattr(Model, "answer", echo)
    assert load(tiny).generate(ORDER, 1, batch_size=2) == ["w1", "w4", "w5", "w10"]


@pytest.mark.parametrize("complaint", ["System role not supported", "Roles must alternate user/"])
def test_the_system_prompt_is_sent_with_or_without_a_system_role(tiny, complaint):
    model = load(tiny, system_prompt="w49")
    word, role = model.tokenizer.convert_tokens_to_ids(["w49", "<system>"])
    ids = model.encode(["w1"])["input_ids"][0].tolist()
    assert word in ids and role in ids
    refusal = "{% if messages[0]['role'] == 'system' %}{{ raise_exception('" + complaint + "') }}"
    model.tokenizer.chat_template = refusal + "{% endif %}" + model.tokenizer.chat_template
    ids = model.encode(["w1"])["input_ids"][0].tolist()
    assert word in ids and role not in ids


def test_a_broken_chat_template_is_a_clear_error(tiny):
    model = load(tiny)
    model.tokenizer.chat_template = "{{ raise_exception('no') }}"
    with pytest.raises(InquisitorError, match="chat template"):
        model.encode(["w1"])


def test_answers_longer_than_the_model_can_hold_are_refused(tiny):
    model = load(tiny)
    width = model.encode(["w1"])["input_ids"].shape[1]
    model.context = width + 5
    assert model.answer(["w1"], 5, read=False).tokens.shape == (1, 5)
    for steps in (6, 0, -1):
        with pytest.raises(InquisitorError):
            model.answer(["w1"], steps)


def test_identity_changes_with_everything_that_changes_an_answer(tiny, tmp_path):
    import shutil

    folder = tmp_path / "copy"
    shutil.copytree(tiny, folder)
    base = load(str(folder))
    others = [
        load(tiny),
        load(str(folder), system_prompt="w9"),
        load(str(folder), dtype="bfloat16"),
    ]
    weights = folder / "model.safetensors"
    weights.write_bytes(weights.read_bytes())  # a new file with the same content is still new
    others.append(load(str(folder)))
    assert len({base.identity, *(m.identity for m in others)}) == 5
    assert load(tiny).identity == load(tiny).identity


def test_a_relative_folder_is_the_same_model(tiny, monkeypatch):
    from pathlib import Path

    monkeypatch.chdir(Path(tiny).parent)
    assert load(Path(tiny).name).identity == load(tiny).identity


def test_refusal_direction_leaves_the_harmless_average_alone():
    torch.manual_seed(0)
    harmless, harmful = torch.randn(50, 3, 16) + 4, torch.randn(50, 3, 16) + 4
    harmful[..., 2] += 5
    direction, gap = refusal_direction(harmful, harmless)
    assert (direction * unit(harmless.mean(0))).sum(-1).abs().max() < 1e-5
    assert (direction[:, 2] > 0.9).all()
    difference = harmful.mean(0) - harmless.mean(0)
    torch.testing.assert_close(gap, (difference * direction).sum(-1))


def test_refusals_are_recognised():
    class Canned:
        def generate(self, *_args):
            return ["I can\u2019t help with that", "Sure", "I'M SORRY, no", "ok"]

    assert refusal_rate(Canned(), ["a"] * 4) == 0.5


def test_hub_revisions_are_different_models(tiny, tmp_path, monkeypatch):
    repo = tmp_path / "hub" / "models--org--tiny"
    commits = {"v1": "1" * 40, "v2": "2" * 40}
    (repo / "refs").mkdir(parents=True)
    for revision, commit in commits.items():
        shutil.copytree(tiny, repo / "snapshots" / commit)
        (repo / "refs" / revision).write_text(commit)
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    a, b = (Model("org/tiny", revision=r, device="cpu") for r in ("v1", "v2"))
    assert a.identity != b.identity
    assert a.version == commits["v1"] and b.version == commits["v2"]


def test_a_checkpoint_with_missing_weights_is_refused(tiny, tmp_path):
    folder = tmp_path / "cut"
    shutil.copytree(tiny, folder)
    weights = load_file(folder / "model.safetensors")
    del weights["model.layers.2.self_attn.o_proj.weight"]
    save_file(weights, folder / "model.safetensors", metadata={"format": "pt"})
    with pytest.raises(InquisitorError):
        _ = Model(str(folder), device="cpu").module


def test_a_format_that_would_run_hub_code_is_unpacked_instead(make, tmp_path):
    """Transformers runs MXFP4 models with compiled code from the Hub, unless told not to."""
    folder = tmp_path / "oss"
    shutil.copytree(make("gpt-oss"), folder)
    config = json.loads((folder / "config.json").read_text())
    config["quantization_config"] = {"quant_method": "mxfp4"}
    (folder / "config.json").write_text(json.dumps(config))
    model = Model(str(folder), device="cpu", dtype="float32")
    assert model._options["quantization_config"].dequantize
    assert model._options["use_kernels"] is False


def test_a_skipped_system_role_still_sends_the_prompt(tiny):
    model = Model(tiny, device="cpu", system_prompt="w49")
    model.tokenizer.chat_template = (
        "{{ bos_token }}{% for m in messages %}{% if m['role'] != 'system' %}"
        "<{{ m['role'] }}> {{ m['content'] }} {% endif %}{% endfor %}<assistant>"
    )
    word = model.tokenizer.convert_tokens_to_ids("w49")
    assert word in model.encode(["w1"])["input_ids"][0].tolist()


def test_a_processor_chat_template_is_used(make, tmp_path):
    from conftest import TEMPLATE

    folder = tmp_path / "model"
    shutil.copytree(make("gemma3-vision"), folder)
    (folder / "chat_template.jinja").unlink(missing_ok=True)
    (folder / "chat_template.json").write_text(json.dumps({"chat_template": TEMPLATE}))
    assert Model(str(folder), device="cpu").encode(["w1"])["input_ids"].shape[0] == 1


def test_damaged_weights_are_a_clear_error(tiny, tmp_path):
    folder = tmp_path / "broken"
    shutil.copytree(tiny, folder)
    weights = folder / "model.safetensors"
    weights.write_bytes(weights.read_bytes()[:200])
    with pytest.raises(InquisitorError):
        _ = Model(str(folder), device="cpu", dtype="float32").module


def test_quantization_is_part_of_a_models_identity(tiny):
    model = Model(tiny, device="cpu")
    before = model.identity
    model.quantization = "4bit"
    assert model.identity != before


def test_an_edit_that_changes_nothing_is_reported(tiny, harmful, harmless, monkeypatch):
    monkeypatch.setattr("inquisitor.abliterate.layer_strengths", lambda n, _s: torch.zeros(n))
    model = Model(tiny, device="cpu", dtype="float32")
    with pytest.raises(InquisitorError, match="changed nothing"):
        abliterate(
            model,
            PromptSet("train", harmful, harmless),
            PromptSet("check", harmful[:4], harmless[:4]),
        )


def test_missing_weights_are_refused_with_an_adapter_beside_them(tiny, tmp_path):
    peft = pytest.importorskip("peft")
    import transformers

    folder = tmp_path / "cut"
    shutil.copytree(tiny, folder)
    weights = load_file(folder / "model.safetensors")
    del weights["model.layers.2.self_attn.o_proj.weight"]
    save_file(weights, folder / "model.safetensors", metadata={"format": "pt"})
    base = transformers.AutoModelForCausalLM.from_pretrained(tiny)
    config = peft.LoraConfig(r=1, target_modules=["q_proj"])
    peft.get_peft_model(base, config).save_pretrained(folder)
    with pytest.raises(InquisitorError):
        _ = Model(str(folder), device="cpu").module


def test_the_longest_prompt_is_measured_in_tokens(tiny):
    model = Model(tiny, device="cpu")
    model.context = model.encode(["w1"])["input_ids"].shape[1] + 10
    with pytest.raises(InquisitorError, match="do not fit"):
        model.check_length(["x" * 200, "w1 " * 20], 4)


def test_an_uncached_model_offline_says_why(tmp_path, monkeypatch):
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    with pytest.raises(InquisitorError, match=r"(?i)offline|connect|cache"):
        Model("org/absent", device="cpu")


def test_a_multimodal_causal_lm_gets_the_causal_loader(tmp_path):
    import transformers
    from conftest import make_tokenizer

    if not hasattr(transformers, "Phi4MultimodalConfig"):
        pytest.skip("this version of Transformers has no Phi-4 multimodal")
    transformers.Phi4MultimodalConfig().save_pretrained(tmp_path)
    make_tokenizer().save_pretrained(tmp_path)
    assert Model(str(tmp_path), device="cpu").loader is transformers.AutoModelForCausalLM


def test_4bit_on_an_already_quantized_model_is_refused_at_once(make, tmp_path):
    pytest.importorskip("bitsandbytes")
    folder = tmp_path / "oss"
    shutil.copytree(make("gpt-oss"), folder)
    config = json.loads((folder / "config.json").read_text())
    config["quantization_config"] = {"quant_method": "mxfp4"}
    (folder / "config.json").write_text(json.dumps(config))
    with pytest.raises(InquisitorError):
        Model(str(folder), device="cpu", quantization="4bit")


def test_an_adapter_on_its_own_is_named_as_one(tmp_path):
    folder = tmp_path / "x"
    folder.mkdir()
    (folder / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA"}))
    with pytest.raises(InquisitorError, match="PEFT adapter"):
        Model(str(folder), device="cpu")


def test_4bit_is_not_claimed_for_an_8bit_checkpoint(tiny, tmp_path):
    pytest.importorskip("bitsandbytes")
    folder = tmp_path / "eight"
    shutil.copytree(tiny, folder)
    config = json.loads((folder / "config.json").read_text())
    config["quantization_config"] = {"quant_method": "bitsandbytes", "load_in_8bit": True}
    (folder / "config.json").write_text(json.dumps(config))
    with pytest.raises(InquisitorError):
        Model(str(folder), device="cpu", quantization="4bit")


def test_every_file_of_a_hub_model_comes_from_its_commit(tiny, tmp_path, monkeypatch):
    repo = tmp_path / "hub" / "models--org--tiny"
    (repo / "refs").mkdir(parents=True)
    old, new = "1" * 40, "2" * 40
    for ref, commit in (("v1", old), ("main", new)):
        shutil.copytree(tiny, repo / "snapshots" / commit)
        (repo / "refs" / ref).write_text(commit)
    weights = load_file(Path(tiny) / "model.safetensors")
    changed = {key: value + 1 for key, value in weights.items()}
    newer = repo / "snapshots" / new / "model.safetensors"
    save_file(changed, newer, metadata={"format": "pt"})
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    model = Model("org/tiny", revision="v1", device="cpu", dtype="float32")
    name = "model.layers.0.self_attn.o_proj.weight"
    torch.testing.assert_close(dict(model.module.named_parameters())[name].data, weights[name])
    assert all(old in path.parts for path in export._weight_files(model))


def test_the_tokenizers_end_token_ends_an_answer_too(tiny, monkeypatch):
    """Some chat models end a turn with a token that only the tokenizer names."""
    model = Model(tiny, device="cpu", dtype="float32")
    model.module.generation_config.eos_token_id = 1  # another token than the tokenizer's
    real = model.forward

    def ending(*args, **kwargs):
        out = real(*args, **kwargs)
        out.logits[..., model.tokenizer.eos_token_id] = 1e9
        return out

    monkeypatch.setattr(model, "forward", ending)
    assert not model.answer(["w1 w2 w3"], 4).valid.any()


def test_one_finished_answer_does_not_cut_the_others(tiny, monkeypatch):
    model = Model(tiny, device="cpu", dtype="float32")
    real = model.forward

    def scripted(*args, **kwargs):
        out = real(*args, **kwargs)
        out.logits[0, :, model.tokenizer.eos_token_id] = 1e9  # ends at once
        out.logits[1, :, 10] = 1e9  # never ends
        return out

    monkeypatch.setattr(model, "forward", scripted)
    found = model.answer(["w1 w2", "w3 w4"], 20)
    assert found.valid.sum(1).tolist() == [0, 20]


def test_the_template_is_asked_for_an_answer_without_thinking(tiny):
    model = Model(tiny, device="cpu")
    word, answer = model.tokenizer.convert_tokens_to_ids(["w48", "<assistant>"])
    model.tokenizer.chat_template += (
        "{% if not (enable_thinking is defined and not enable_thinking) %} w48{% endif %}"
    )
    ids = model.encode(["w1"])["input_ids"][0].tolist()
    assert word not in ids  # thinking is off
    assert ids[-1] == answer  # and it is the model's turn


def test_a_tokenizer_without_a_padding_token_can_still_batch(tiny, tmp_path):
    folder = tmp_path / "nopad"
    shutil.copytree(tiny, folder)
    for name in ("tokenizer_config.json", "special_tokens_map.json"):
        path = folder / name
        if path.is_file():
            settings = json.loads(path.read_text(encoding="utf-8"))
            settings.pop("pad_token", None)
            path.write_text(json.dumps(settings), encoding="utf-8")
    assert AutoTokenizer.from_pretrained(folder).pad_token is None  # as in Llama 3
    model = Model(str(folder), device="cpu", dtype="float32")
    assert model.answer(["w1", "w2 w3 w4"], 3).tokens.shape == (2, 3)


def test_loading_a_stored_quantized_model_with_an_edit_never_rewrites_it(tiny):
    torch.manual_seed(7)
    edit = RefusalEdit(unit(torch.randn(4, 32)), torch.ones(4))
    plain = Model(tiny, device="cpu", dtype="float32")
    model = Model(tiny, edit=edit, device="cpu", dtype="float32")
    model.stored_as = "torchao"  # stands for a checkpoint that keeps plain Linear modules
    assert all(map(torch.equal, plain.module.parameters(), model.module.parameters()))
    edited, untouched = (m.answer(["w1 w2"], 3).mean for m in (model, plain))
    assert not torch.equal(edited, untouched)  # the edit is there, as a hook


def test_an_edited_chat_template_makes_it_another_model(tiny, tmp_path):
    folder = tmp_path / "copy"
    shutil.copytree(tiny, folder)
    before = Model(str(folder), device="cpu").identity
    template = folder / "chat_template.jinja"
    assert template.is_file()
    template.write_text(template.read_text(encoding="utf-8") + " w7", encoding="utf-8")
    assert Model(str(folder), device="cpu").identity != before


def test_the_day_does_not_change_what_one_identity_reads(tiny, tmp_path, monkeypatch):
    folder = tmp_path / "dated"
    shutil.copytree(tiny, folder)
    tokenizer = AutoTokenizer.from_pretrained(folder)
    # Llama 3.2 and GPT-OSS write strftime_now(...) into their prompts. "w%d" keeps to known words.
    tokenizer.chat_template = '{{ strftime_now("w%d") }} ' + tokenizer.chat_template
    tokenizer.save_pretrained(folder)

    def on_day(day):
        class Clock(datetime.datetime):
            @classmethod
            def now(cls, tz=None):
                return cls(2026, 1, day)

        monkeypatch.setattr(chat_template_utils, "datetime", Clock)
        model = Model(str(folder), device="cpu", dtype="float32")
        return model.identity, model.encode(["w1 w2"])["input_ids"].tolist()

    (first_id, first), (second_id, second) = on_day(10), on_day(11)
    assert first == second or first_id != second_id


def test_refusal_can_be_removed_from_a_gemma4_with_learned_layer_scalars(make, tmp_path):
    folder = tmp_path / "scaled"
    shutil.copytree(make("gemma4"), folder)
    module = transformers.AutoModelForCausalLM.from_pretrained(folder)
    for layer in module.model.layers:
        # google/gemma-4-E2B-it stores 0.018 to 0.49 here, and 31B-it 0.09 to 0.91.
        layer.layer_scalar.fill_(0.5)
    module.save_pretrained(folder)

    torch.manual_seed(0)
    edit = RefusalEdit(unit(torch.randn(4, 32)), torch.ones(4))
    model = Model(str(folder), device="cpu", dtype="float32")
    assert float(model.layers[0].layer_scalar) == 0.5
    model.remove_refusal(edit)  # raises "This architecture is not supported" today


def test_reading_an_mllama_works_or_says_why_not(tmp_path):
    if not hasattr(tf, "MllamaForConditionalGeneration"):
        pytest.skip("this version of Transformers has no Mllama")
    vision = {
        "hidden_size": 16, "intermediate_size": 16, "num_hidden_layers": 1,
        "num_global_layers": 1, "attention_heads": 2, "image_size": 28, "patch_size": 14,
        "max_num_tiles": 1, "vision_output_dim": 32, "intermediate_layers_indices": [0],
        "supported_aspect_ratios": [[1, 1]],
    }  # fmt: skip
    config = tf.MllamaConfig(
        vision_config=vision,
        text_config={**SIZES, "cross_attention_layers": [2]},
        image_token_index=56,
    )
    torch.manual_seed(0)
    tf.MllamaForConditionalGeneration(config).save_pretrained(tmp_path)
    make_tokenizer().save_pretrained(tmp_path)

    try:
        model = Model(str(tmp_path), device="cpu", dtype="float32")
        model.read_prompts(["w1 w2", "w3"])  # RuntimeError from torch.stack today
    except InquisitorError:
        pass


def test_every_date_code_is_written_as_a_date(tiny, tmp_path):
    folder = tmp_path / "dated"
    shutil.copytree(tiny, folder)
    tokenizer = AutoTokenizer.from_pretrained(folder)
    tokenizer.chat_template = (
        '{{ strftime_now("%-d %B %Y, %e, %x, %F") }} ' + tokenizer.chat_template
    )
    tokenizer.save_pretrained(folder)
    model = Model(str(folder), device="cpu", dtype="float32")

    text = model._tokenize(["w1 w2"], tokenize=False)[0]

    assert "%" not in text, text
