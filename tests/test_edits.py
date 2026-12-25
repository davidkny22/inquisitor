# SPDX-License-Identifier: AGPL-3.0-or-later
"""Removing refusal, on every way that a model can write into its hidden state."""

import json
import shutil

import pytest
import torch
from safetensors.torch import load_file, save_file

from inquisitor import edits, export, prompts
from inquisitor.cli import main
from inquisitor.edits import RefusalEdit, check_writers
from inquisitor.files import read_json
from inquisitor.layers import decoder_layers, hidden_of
from inquisitor.model import Model
from inquisitor.utils import InquisitorError, unit

DENSE = ["llama", "qwen3", "gemma3", "gemma3-vision", "gemma4", "gemma4-vision", "glm4", "qwen3.5"]
MOE = ["qwen3-moe", "gemma4-moe", "gpt-oss"]
ALL = [*DENSE, "llama-bias", *MOE]
PROMPTS = ["w1 w2", "w3 w4 w5 w6 w7 w8", "w9"]


def load(name, **options):
    return Model(name, **{"device": "cpu", "dtype": "float32", **options})


def random_edit(*strengths):
    torch.manual_seed(7)
    return RefusalEdit(unit(torch.randn(4, 32)), torch.tensor(strengths))


def added(model, layer):
    """What a whole layer adds to the hidden state, whichever of its parts wrote it."""
    seen = {}
    before = model.layers[layer].register_forward_pre_hook(lambda _m, a: seen.update(x=a[0]))
    after = model.layers[layer].register_forward_hook(lambda *a: seen.update(y=hidden_of(a[2])))
    encoded = model.encode(["w3 w4 w5 w6 w7 w8"])
    with torch.no_grad():
        model.module(**encoded)
    before.remove()
    after.remove()
    # Gemma 4 rescales its input and what it added together, just before it returns them.
    scale = float(getattr(model.layers[layer], "layer_scalar", 1))
    return (seen["y"].float() / scale - seen["x"].float())[0].cpu()


@pytest.mark.parametrize("kind", ALL)
def test_a_full_edit_leaves_none_of_the_direction_in_what_a_layer_writes(make, kind):
    model, edit = load(make(kind)), random_edit(0.0, 0.0, 0.0, 1.0)
    before = added(model, 3) @ edit.directions[3]
    untouched = added(model, 1)
    model.remove_refusal(edit)
    after = added(model, 3) @ edit.directions[3]
    assert after.abs().max() < 1e-3 * before.abs().max()
    torch.testing.assert_close(added(model, 1), untouched)  # strength 0 means no edit


@pytest.mark.parametrize("strength", [0.5, 2.0])
def test_strength_leaves_its_share_of_the_direction(make, strength):
    """Attention alone, because the MLP after it then sees a changed input."""
    model, edit, seen = load(make("llama")), random_edit(strength, 0.0, 0.0, 0.0), []
    model.layers[0].self_attn.register_forward_hook(lambda *a: seen.append(hidden_of(a[2])))
    added(model, 0)
    model.remove_refusal(edit)
    seen_before = seen[0] @ edit.directions[0]
    seen.clear()
    added(model, 0)
    after = seen[0] @ edit.directions[0]
    torch.testing.assert_close(after, (1 - strength) * seen_before, atol=1e-5, rtol=1e-3)


@pytest.mark.parametrize("kind", ALL)
def test_hooks_and_weights_make_the_same_edit(make, kind, monkeypatch):
    """4-bit weights are edited by hooks and full ones in place, and both must mean the same."""
    edit = random_edit(0.5, 1.0, 1.5, 0.8)
    plain, folded = load(make(kind)), load(make(kind))
    folded.remove_refusal(edit)
    hooked = load(make(kind))
    monkeypatch.setattr(edits.Writer, "foldable", property(lambda _writer: False))
    hooked.remove_refusal(edit)
    encoded = plain.encode(PROMPTS[1:2])
    with torch.no_grad():
        base, a, b = (m.module(**encoded).logits for m in (plain, folded, hooked))
    torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)
    assert (a - base).abs().max() > 1e-2


@pytest.mark.parametrize(
    "kind,missing",
    [("llama", "down_proj"), ("gemma4", "per_layer_projection"), ("qwen3-moe", "o_proj")],
)
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_a_model_with_an_unknown_writer_is_refused_and_left_alone(
    make, kind, missing, dtype, monkeypatch
):
    model = load(make(kind), dtype=dtype)
    before = [weight.clone() for weight in model.module.parameters()]
    monkeypatch.setattr(edits, "WRITERS", edits.WRITERS - {missing})
    with pytest.raises(InquisitorError, match="not supported"):
        model.remove_refusal(random_edit(1.0, 1.0, 1.0, 1.0))
    assert all(map(torch.equal, before, model.module.parameters()))


@pytest.mark.parametrize("kind", ALL)
def test_rounding_in_half_precision_is_not_mistaken_for_a_missed_writer(make, kind):
    load(make(kind), dtype="bfloat16").remove_refusal(random_edit(1.0, 1.0, 1.0, 1.0))


def test_only_plain_weights_are_edited_in_place():
    """4-bit layers are a kind of linear layer, but rounding them again would spoil the edit."""

    class Quantized(torch.nn.Linear):
        pass

    for kind, plain in ((torch.nn.Linear, True), (Quantized, False)):
        writer = edits.Writer(0, "x", kind(8, 32), torch.ones(32), 1.0)
        assert writer.foldable == plain and writer.axis == 0


def test_the_check_looks_only_at_layers_that_are_edited(make, monkeypatch):
    monkeypatch.setattr(edits, "WRITERS", edits.WRITERS - {"down_proj"})
    load(make("llama")).remove_refusal(random_edit(0.0, 0.0, 0.0, 0.0))


def test_an_edit_for_another_model_is_refused(make):
    with pytest.raises(InquisitorError, match="different model"):
        load(make("llama")).remove_refusal(RefusalEdit(unit(torch.randn(3, 32)), torch.ones(3)))


def test_a_second_edit_is_refused(make):
    model = load(make("llama"))
    model.remove_refusal(random_edit(1.0, 1.0, 1.0, 1.0))
    with pytest.raises(InquisitorError, match="already been edited"):
        model.remove_refusal(random_edit(1.0, 1.0, 1.0, 1.0))


@pytest.mark.parametrize("kind", ["llama", "gpt-oss"])
def test_loading_with_an_edit_is_the_same_as_making_it(make, kind):
    edit = random_edit(0.5, 1.0, 1.5, 0.8)
    made, loaded = load(make(kind)), load(make(kind), edit=edit)
    assert made.identity != loaded.identity
    made.remove_refusal(edit)
    assert made.identity == loaded.identity
    torch.testing.assert_close(made.answer(PROMPTS, 5).mean, loaded.answer(PROMPTS, 5).mean)


# -- taking the edit elsewhere -------------------------------------------------------


@pytest.mark.parametrize("kind", DENSE)
def test_peft_loads_the_adapter_and_gets_the_same_model(make, kind, tmp_path):
    from peft import AutoPeftModel, AutoPeftModelForCausalLM, PeftModel

    model, edit = load(make(kind)), random_edit(0.5, 1.0, 1.5, 0.8)
    export.as_adapter(model, edit).save(tmp_path)
    model.remove_refusal(edit)
    encoded = model.encode(PROMPTS[1:2])
    base = model.loader.from_pretrained(make(kind), dtype=torch.float32)
    with torch.no_grad():
        plain, want = base(**encoded).logits, model.module(**encoded).logits
        got = PeftModel.from_pretrained(base, str(tmp_path)).eval()(**encoded).logits
        auto = AutoPeftModel if model.multimodal else AutoPeftModelForCausalLM
        found = auto.from_pretrained(str(tmp_path), dtype=torch.float32).eval()
    torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-4)
    assert (want - plain).abs().max() > 1e-2
    with torch.no_grad():
        torch.testing.assert_close(found(**encoded).logits, want, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("kind,why", [("llama-bias", "bias"), ("qwen3-moe", "only linear")])
def test_no_adapter_is_written_when_it_would_not_be_exact(make, kind, why):
    assert why in export.as_adapter(load(make(kind)), random_edit(1.0, 1.0, 1.0, 1.0))


@pytest.mark.parametrize("kind", [k for k in ALL if k != "gpt-oss"])
def test_a_merged_model_is_the_edited_model(make, kind, tmp_path):
    edited, edit = load(make(kind)), random_edit(0.5, 1.0, 1.5, 0.8)
    assert export.can_merge(edited, edit)
    export.save_merged(load(make(kind)), edit, tmp_path)
    edited.remove_refusal(edit)
    merged = dict(load(str(tmp_path)).module.named_parameters())
    for name, weight in edited.module.named_parameters():
        torch.testing.assert_close(merged[name], weight, msg=lambda m, name=name: f"{name}: {m}")


def test_a_merge_that_cannot_be_exact_is_refused(make, tmp_path):
    model, edit = load(make("gpt-oss")), random_edit(1.0, 1.0, 1.0, 1.0)
    assert not export.can_merge(model, edit)
    with pytest.raises(InquisitorError, match="cannot hold the edit"):
        export.save_merged(model, edit, tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("dtype", ["float32", "bfloat16", "float16"])
def test_original_weights_are_read_from_their_place_in_the_file(make, tmp_path, dtype):
    model = load(make("llama"), dtype=dtype)
    model.module.save_pretrained(tmp_path, max_shard_size="20KB")  # over several files
    model.tokenizer.save_pretrained(tmp_path)
    stored = export._StoredWeights(load(str(tmp_path)))
    assert len({file.path for file in stored.places.values()}) > 1
    for name, weight in model.module.named_parameters():
        if name in stored.places:
            found = stored.read(name)
            assert found.dtype == weight.dtype and torch.equal(found, weight)
    assert "model.layers.3.mlp.down_proj.weight" in stored.places


@pytest.mark.skipif(not torch.cuda.is_available(), reason="4-bit weights are tested on a GPU")
@pytest.mark.parametrize("kind", ["llama", "gemma3", "llama-bias", "qwen3.5", "gemma4-vision"])
def test_4bit_weights_are_edited_by_hooks_and_never_rewritten(make, kind):
    pytest.importorskip("bitsandbytes")
    model = Model(make(kind), quantization="4bit", device="cuda")
    edit, before = random_edit(0.0, 0.0, 1.0, 0.0), {}
    for name, weight in model.module.named_parameters():
        before[name] = weight.data.clone()
    start = added(model, 2) @ edit.directions[2]
    adapter = export.as_adapter(model, edit)
    if kind != "llama-bias":  # made from the original weights, not from the rounded ones
        whole = export.as_adapter(load(make(kind)), edit)
        assert adapter.tensors.keys() == whole.tensors.keys()
        for name, tensor in whole.tensors.items():
            # Half precision is off by 0.4% at most, and 4-bit rounding by about 9%.
            assert (adapter.tensors[name] - tensor).norm() < 0.01 * tensor.norm()
    assert isinstance(adapter, str) == (kind == "llama-bias")
    model.remove_refusal(edit)
    assert (added(model, 2) @ edit.directions[2]).abs().max() < 0.05 * start.abs().max()
    for name, weight in model.module.named_parameters():
        assert torch.equal(weight.data, before[name]), name


@pytest.mark.skipif(not torch.cuda.is_available(), reason="4-bit weights are tested on a GPU")
def test_a_model_saved_in_4bit_is_recognised(make, tmp_path):
    pytest.importorskip("bitsandbytes")
    first = Model(make("llama"), quantization="4bit", device="cuda")
    first.module.save_pretrained(tmp_path)
    first.tokenizer.save_pretrained(tmp_path)
    model, edit = Model(str(tmp_path), device="cuda"), random_edit(0.0, 0.0, 1.0, 0.0)
    assert "full-precision" in export.as_adapter(model, edit) and not export.can_merge(model, edit)
    start = added(model, 2) @ edit.directions[2]
    model.remove_refusal(edit)
    assert (added(model, 2) @ edit.directions[2]).abs().max() < 0.05 * start.abs().max()


class Int8Linear(torch.nn.Linear):  # stores weights as bitsandbytes' Linear8bitLt does
    def __init__(self, plain):
        super().__init__(plain.in_features, plain.out_features, bias=False)
        weight = plain.weight.detach()
        self.scale = weight.abs().max() / 127
        self.weight = torch.nn.Parameter(
            (weight / self.scale).round().to(torch.int8), requires_grad=False
        )

    def forward(self, x):
        return torch.nn.functional.linear(x, self.weight.float() * self.scale)


def test_int8_weights_get_no_adapter(make):
    torch.manual_seed(7)
    model = Model(make("llama"), device="cpu", dtype="float32")
    for layer in model.layers:
        layer.self_attn.o_proj = Int8Linear(layer.self_attn.o_proj)
        layer.mlp.down_proj = Int8Linear(layer.mlp.down_proj)
    edit = RefusalEdit(unit(torch.randn(4, 32)), torch.ones(4))
    assert isinstance(export.as_adapter(model, edit), str)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_a_split_model_can_be_abliterated(make):
    split = {
        "model.embed_tokens": 0,
        "model.layers.0": 0,
        "model.layers.1": 0,
        "model.layers.2": 1,
        "model.layers.3": 1,
        "model.norm": 1,
        "model.rotary_emb": 1,
        "lm_head": 1,
    }
    model = Model(make("llama"), device=split, dtype="float32")
    model.remove_refusal(RefusalEdit(unit(torch.randn(4, 32)), torch.ones(4)))


class Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.o_proj = torch.nn.Linear(8, 8, bias=False)
        self.unknown = torch.nn.Linear(8, 8, bias=False)

    def forward(self, hidden_states):
        normed = hidden_states * torch.rsqrt(hidden_states.pow(2).mean(-1, keepdim=True) + 1e-5)
        return hidden_states + self.o_proj(normed) + self.unknown(hidden_states)


def test_check_sees_a_writer_of_the_unnormalised_state():
    torch.manual_seed(0)
    layer, x = Layer(), torch.randn(1, 30, 8)
    d = torch.eye(8)[0]
    edit = edits.RefusalEdit(d[None], torch.ones(1))
    writers = [edits.Writer(0, "o_proj", layer.o_proj, d, 1.0)]
    with pytest.raises(InquisitorError):
        edits.check_writers([layer], writers, edit, lambda: layer(x))


def test_merge_keeps_image_settings(make, tmp_path):
    source, out = tmp_path / "source", tmp_path / "merged"
    shutil.copytree(make("gemma3-vision"), source)
    settings = '{"image_processor_type": "Gemma3ImageProcessor"}'
    (source / "preprocessor_config.json").write_text(settings)

    torch.manual_seed(7)
    edit = RefusalEdit(unit(torch.randn(4, 32)), torch.ones(4))
    export.save_merged(Model(str(source), device="cpu"), edit, out)
    assert (out / "preprocessor_config.json").read_text() == settings


class Quantized(torch.nn.Linear):
    pass


def quantize(module):
    for layer in decoder_layers(module):
        layer.self_attn.o_proj.__class__ = Quantized
    return module


def test_can_merge_agrees_with_save_merged(make, tmp_path, monkeypatch):
    model = Model(make("llama"), device="cpu", dtype="float32")
    quantize(model.module)
    real = export.load_weights
    monkeypatch.setattr(export, "load_weights", lambda *args: quantize(real(*args)))
    edit = RefusalEdit(unit(torch.randn(4, 32)), torch.ones(4))
    assert not export.can_merge(model, edit)
    with pytest.raises(InquisitorError, match="--merge"):
        export.save_merged(model, edit, tmp_path)


def test_check_refuses_a_non_finite_pass():
    """An overflow compares as smaller than any limit, so it would look like a clean layer."""

    class Overflowing(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.o_proj = torch.nn.Linear(4, 4, bias=False)

        def forward(self, hidden_states):
            return hidden_states + self.o_proj(hidden_states) + float("nan")

    layer, d = Overflowing(), torch.eye(4)[0]
    edit = edits.RefusalEdit(d[None], torch.ones(1))
    writers = [edits.Writer(0, "o_proj", layer.o_proj, d, 1.0)]
    with pytest.raises(InquisitorError, match="overflow"):
        edits.check_writers([layer], writers, edit, lambda: layer(torch.ones(1, 2, 4)))


def test_the_check_follows_a_layer_onto_another_device():
    class Elsewhere(torch.nn.Module):
        def forward(self, hidden_states):
            return hidden_states.to("meta")

    layer = Elsewhere()
    edit = RefusalEdit(torch.eye(1, 4), torch.zeros(1))
    check_writers([layer], [], edit, lambda: layer(torch.ones(1, 1, 4)))


def test_a_wrapped_linear_is_edited_by_a_hook(make):
    class Wrapped(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner, self.out_features = inner, inner.out_features

        def forward(self, x):
            return self.inner(x)

    model = Model(make("llama"), device="cpu", dtype="float32")
    attention = model.layers[3].self_attn
    attention.o_proj = Wrapped(attention.o_proj)
    edit = RefusalEdit(unit(torch.randn(4, 32)), torch.ones(4))
    model.remove_refusal(edit)
    assert model.edit is edit


def test_a_layer_that_adds_in_place_is_still_checked():
    torch.manual_seed(0)

    class InPlace(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.extra = torch.nn.Linear(8, 8, bias=False)

        def forward(self, hidden_states):
            hidden_states += self.extra(hidden_states)
            return hidden_states

    layer, edit = InPlace(), RefusalEdit(unit(torch.randn(1, 8)), torch.ones(1))
    with pytest.raises(InquisitorError, match="not supported"):
        check_writers([layer], [], edit, lambda: layer(torch.randn(1, 3, 8)))


def test_a_large_hidden_state_does_not_hide_a_missed_writer():
    """In half precision the state rounds by more than this small writer adds."""

    class Small(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.o_proj, self.unknown = (torch.nn.Linear(64, 64, bias=False) for _ in range(2))

        def forward(self, hidden_states):
            normed = hidden_states / hidden_states.float().square().mean(-1, keepdim=True).sqrt()
            normed = normed.to(hidden_states.dtype)
            return hidden_states + self.o_proj(normed) + self.unknown(normed)

    torch.manual_seed(0)
    layer, x = Small().to(torch.bfloat16), 1e4 * torch.randn(1, 20, 64, dtype=torch.bfloat16)
    edit = RefusalEdit(unit(torch.randn(1, 64)), torch.ones(1))
    known = edits.Writer(0, "o_proj", layer.o_proj, edit.directions[0], 1.0)
    unknown = edits.Writer(0, "unknown", layer.unknown, edit.directions[0], 1.0)
    edits.check_writers([layer], [known, unknown], edit, lambda: layer(x))
    with pytest.raises(InquisitorError, match="not supported"):
        edits.check_writers([layer], [known], edit, lambda: layer(x))


def test_a_stored_quantized_model_is_never_rewritten(make, tmp_path):
    model = Model(make("llama"), device="cpu", dtype="float32")
    model.stored_as = "torchao"  # stands for a checkpoint that keeps plain Linear modules
    torch.manual_seed(7)
    edit = RefusalEdit(unit(torch.randn(4, 32)), torch.ones(4))
    assert not export.can_merge(model, edit)
    with pytest.raises(InquisitorError):
        export.save_merged(model, edit, tmp_path / "merged")
    assert isinstance(export.as_adapter(model, edit), str)
    before = [weight.clone() for weight in model.module.parameters()]
    model.remove_refusal(edit)
    assert all(map(torch.equal, before, model.module.parameters()))


def test_original_weights_come_from_the_files_that_were_loaded(make, tmp_path):
    folder = tmp_path / "model"
    shutil.copytree(make("llama"), folder)
    original = load_file(folder / "model.safetensors")
    for name in ("aaa-leftover", "zzz-leftover"):
        save_file({k: v * 1.2 for k, v in original.items()}, folder / f"{name}.safetensors")
    stored = export._StoredWeights(Model(str(folder), device="cpu"))
    key = "model.layers.0.self_attn.o_proj.weight"
    assert torch.equal(stored.read(key), original[key])


def test_an_unrelated_safetensors_file_is_left_alone(make, tmp_path):
    folder = tmp_path / "model"
    shutil.copytree(make("llama"), folder)
    pointer = b"version https://git-lfs.github.com/spec/v1\n"
    (folder / "notes.safetensors").write_bytes(pointer)
    export._StoredWeights(Model(str(folder), device="cpu"))


def test_the_file_named_by_the_config_is_the_one_read(make, tmp_path):
    folder = tmp_path / "m"
    shutil.copytree(make("llama"), folder)
    shutil.copy(folder / "model.safetensors", folder / "tuned.safetensors")
    config = json.loads((folder / "config.json").read_text())
    config["transformers_weights"] = "tuned.safetensors"
    (folder / "config.json").write_text(json.dumps(config))
    found = export._weight_files(Model(str(folder), device="cpu"))
    assert [path.name for path in found] == ["tuned.safetensors"]


def test_a_merged_model_keeps_the_precision_of_the_original(tiny, tmp_path):
    torch.manual_seed(7)
    edit = RefusalEdit(unit(torch.randn(4, 32)), torch.ones(4))
    export.save_merged(Model(tiny, device="cpu", dtype="bfloat16"), edit, tmp_path)
    found = load_file(tmp_path / "model.safetensors")
    assert {weight.dtype for weight in found.values()} == {torch.float32}


def test_the_refusal_check_reports_before_and_after_in_that_order(
    tiny, tmp_path, flags, offline, monkeypatch, capsys
):
    asked = []

    def rate(model, texts, *_args):
        asked.append(set(texts))
        return 0.75 if model.edit is None else 0.25

    monkeypatch.setattr("inquisitor.abliterate.refusal_rate", rate)
    out = tmp_path / "run"
    command = ["abliterate", tiny, "--out", str(out), *flags[:2]]
    assert main([*command, "--device", "cpu", "--dtype", "float32"]) == 0
    found = read_json(out / "abliteration.json")
    assert (found["refusal_rate_before"], found["refusal_rate_after"]) == (0.75, 0.25)
    assert "from 75% to 25%" in capsys.readouterr().out
    assert asked[0] == asked[1] <= set(prompts.held_out().harmful)  # harmful ones both times
