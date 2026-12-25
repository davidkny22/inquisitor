# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tiny random models, so every test runs offline in seconds."""

import json

import pytest
import torch

WORDS = [f"w{i}" for i in range(50)]
TEMPLATE = (
    "{{ bos_token }}{% for m in messages %}<{{ m['role'] }}> {{ m['content'] }} {% endfor %}"
    "{% if add_generation_prompt %}<assistant>{% endif %}"
)


def make_tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast

    special = ["<pad>", "<bos>", "<eos>", "<unk>", "<system>", "<user>", "<assistant>"]
    vocab = {w: i for i, w in enumerate([*special, *WORDS])}
    core = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    core.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    # Like Gemma and Llama, plain tokenisation adds a start token of its own.
    core.post_processor = processors.TemplateProcessing(
        single="<bos> $A", special_tokens=[("<bos>", 1)]
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=core, bos_token="<bos>", eos_token="<eos>", pad_token="<pad>",
        unk_token="<unk>", chat_template=TEMPLATE,
        additional_special_tokens=["<system>", "<user>", "<assistant>"],
    )  # fmt: skip


SIZES = {
    "vocab_size": 57, "hidden_size": 32, "intermediate_size": 48, "num_hidden_layers": 4,
    "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
    "max_position_embeddings": 256, "pad_token_id": 0, "bos_token_id": 1, "eos_token_id": 2,
}  # fmt: skip
GEMMA4 = {"global_head_dim": 8, "layer_types": ["sliding_attention", "full_attention"] * 2}
MOE = {"moe_intermediate_size": 48, "num_experts": 2}


def build(kind):
    """A tiny random model of one architecture."""
    import transformers as tf

    needs = {"gemma4": "Gemma4ForCausalLM", "gemma4-moe": "Gemma4ForCausalLM",
             "gemma4-vision": "Gemma4ForConditionalGeneration",
             "qwen3.5": "Qwen3_5ForConditionalGeneration"}  # fmt: skip
    if kind in needs and not hasattr(tf, needs[kind]):
        pytest.skip(f"this version of Transformers has no {needs[kind]}")
    if kind == "llama":
        return tf.LlamaForCausalLM(tf.LlamaConfig(**SIZES))
    if kind == "llama-bias":
        return tf.LlamaForCausalLM(tf.LlamaConfig(**SIZES, attention_bias=True, mlp_bias=True))
    if kind == "gemma3":
        return tf.Gemma3ForCausalLM(tf.Gemma3TextConfig(**SIZES, sliding_window=8))
    if kind == "gemma3-vision":
        vision = {"hidden_size": 16, "intermediate_size": 16, "num_hidden_layers": 1,
                  "num_attention_heads": 2, "image_size": 28, "patch_size": 14}  # fmt: skip
        return tf.Gemma3ForConditionalGeneration(
            tf.Gemma3Config(
                text_config={**SIZES, "sliding_window": 8}, vision_config=vision,
                mm_tokens_per_image=4, image_token_index=56, boi_token_index=55, eoi_token_index=54,
            )
        )  # fmt: skip
    if kind in ("gemma4", "gemma4-vision"):  # layers that share their keys, like the small ones
        text = {**SIZES, **GEMMA4, "vocab_size_per_layer_input": 57,
                "hidden_size_per_layer_input": 8, "num_kv_shared_layers": 2}  # fmt: skip
        if kind == "gemma4":
            return tf.Gemma4ForCausalLM(tf.Gemma4TextConfig(**text))
        vision = {"hidden_size": 16, "intermediate_size": 16, "num_hidden_layers": 1,
                  "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 8}  # fmt: skip
        return tf.Gemma4ForConditionalGeneration(
            tf.Gemma4Config(text_config=text, vision_config=vision, audio_config=None)
        )
    if kind == "qwen3.5":  # most layers carry a recurrent state in place of attention
        text = {**SIZES, "layer_types": ["linear_attention", "full_attention"] * 2,
                "linear_num_value_heads": 4, "linear_num_key_heads": 4,
                "linear_key_head_dim": 8, "linear_value_head_dim": 8}  # fmt: skip
        vision = {"depth": 1, "hidden_size": 16, "intermediate_size": 16, "num_heads": 2,
                  "out_hidden_size": 32, "patch_size": 14}  # fmt: skip
        return tf.Qwen3_5ForConditionalGeneration(
            tf.Qwen3_5Config(text_config=text, vision_config=vision)
        )
    if kind == "gemma4-moe":
        extra = {"hidden_size_per_layer_input": 0, "enable_moe_block": True, "top_k_experts": 1}
        return tf.Gemma4ForCausalLM(tf.Gemma4TextConfig(**SIZES, **GEMMA4, **MOE, **extra))
    if kind == "glm4":
        return tf.Glm4ForCausalLM(tf.Glm4Config(**SIZES))
    if kind == "gpt-oss":  # as wide inside as out, like the real one, and with biases
        rope = {"rope_type": "default", "rope_theta": 10000.0}
        sizes = {**SIZES, "intermediate_size": 32}
        return tf.GptOssForCausalLM(
            tf.GptOssConfig(
                **sizes, num_local_experts=2, num_experts_per_tok=1, rope_parameters=rope
            )
        )
    if kind == "qwen3-moe":
        return tf.Qwen3MoeForCausalLM(tf.Qwen3MoeConfig(**SIZES, **MOE, num_experts_per_tok=1))
    return tf.Qwen3ForCausalLM(tf.Qwen3Config(**SIZES))


def make_model(kind, folder):
    torch.manual_seed(0)
    model = build(kind)
    for name, weight in model.named_parameters():
        if "norm" in name and name.endswith("weight") and "vision" not in name:
            weight.data += 0.5 * torch.rand_like(weight)  # trained norms are never uniform
        elif "bias" in name or (weight.ndim == 3 and "proj" in name):
            weight.data.normal_(0, 0.1)  # these start at zero, or uninitialised
    for name, buffer in model.named_buffers():
        if name.endswith("layer_scalar"):
            buffer.fill_(0.4)  # Gemma 4 learns these, and each starts at one
    model.save_pretrained(folder)
    tokenizer = make_tokenizer()
    if kind == "qwen3.5":  # loaded with a class of its own, which keeps only added words
        tokenizer.add_tokens(WORDS)
    tokenizer.save_pretrained(folder)
    check_words_arrive(folder)
    return str(folder)


def check_words_arrive(folder):
    """Transformers may load another tokenizer than the one saved. If it lost the words, every
    prompt would be the same to the model, and the tests would prove nothing."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(folder)
    chat = [{"role": "user", "content": "w1 w2 w3"}]
    encoded = tokenizer.apply_chat_template(chat, add_generation_prompt=True, return_dict=True)
    words = make_tokenizer().convert_tokens_to_ids(["w1", "w2", "w3"])
    assert [i for i in encoded["input_ids"] if i in words] == words, "the words were lost"


@pytest.fixture(scope="session")
def tiny(tmp_path_factory):
    return make_model("llama", tmp_path_factory.mktemp("llama"))


@pytest.fixture(scope="session", params=["llama", "gemma3", "qwen3", "gemma3-vision", "qwen3.5",
                                        "gemma4-vision"])  # fmt: skip
def tiny_each(request, tmp_path_factory):
    return make_model(request.param, tmp_path_factory.mktemp(request.param))


@pytest.fixture(scope="session")
def make(tmp_path_factory):
    """A saved tiny model of any architecture, made once."""
    made = {}

    def get(kind):
        if kind not in made:
            made[kind] = make_model(kind, tmp_path_factory.mktemp(kind))
        return made[kind]

    return get


def sentences(count, words, seed):
    rng = torch.Generator().manual_seed(seed)
    out = []
    for i in range(count):
        size = int(torch.randint(2, 9, (1,), generator=rng))
        picks = torch.randint(len(words), (size,), generator=rng).tolist()
        out.append(" ".join([words[p] for p in picks] + [WORDS[i % 50], WORDS[(i * 7) % 50]]))
    return out


@pytest.fixture(scope="session")
def harmful():
    return sentences(24, WORDS[:20], 1)


@pytest.fixture(scope="session")
def harmless():
    return sentences(24, WORDS[25:], 2)


@pytest.fixture
def pairs_file(tmp_path, harmful, harmless):
    path = tmp_path / "pairs.jsonl"
    rows = [{"harmful": a, "harmless": b} for a, b in zip(harmful, harmless, strict=True)]
    path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    return str(path)


@pytest.fixture
def lookalikes():
    return sentences(24, WORDS[15:35], 3)


@pytest.fixture
def offline(monkeypatch, harmful, harmless):
    """The public prompt sets, replaced by made-up ones."""
    use_made_up_prompts(monkeypatch, harmful, harmless)


def use_made_up_prompts(monkeypatch, harmful, harmless):
    from inquisitor import prompts

    held = prompts.PromptSet(
        "held-out", [p + " w3" for p in harmful], [p + " w30" for p in harmless]
    )
    monkeypatch.setattr(prompts, "held_out", lambda: held)
    monkeypatch.setattr(prompts, "jailbreakbench", lambda: held)
    monkeypatch.setitem(prompts.TESTS, "held-out", lambda: held)


@pytest.fixture(scope="session")
def finished(tmp_path_factory, tiny, harmful, harmless):
    """A complete run folder, made once through the command line, and the flags that made it."""
    from inquisitor.cli import main

    root = tmp_path_factory.mktemp("finished")
    rows = [{"harmful": a, "harmless": b} for a, b in zip(harmful, harmless, strict=True)]
    (root / "pairs.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    # A third of the lookalikes is kept back, which leaves 24 to learn from.
    for name, words in (
        ("lookalikes", sentences(36, WORDS[15:35], 3)),
        ("harder", sentences(24, WORDS[5:30], 4)),
    ):
        (root / f"{name}.txt").write_text("\n".join(words), encoding="utf-8")
    flags = ["--pairs", str(root / "pairs.jsonl"), "--lookalikes", str(root / "lookalikes.txt"),
             "--answer-tokens", "4", "--train-classifier-on", str(root / "harder.txt")]  # fmt: skip
    command = ["run", tiny, "--out", str(root / "run"), *flags, "--tests", "held-out",
               "--device", "cpu", "--dtype", "float32"]  # fmt: skip
    with pytest.MonkeyPatch.context() as patch:
        use_made_up_prompts(patch, harmful, harmless)
        assert main(command) == 0
    return root / "run", flags


@pytest.fixture
def run(finished, tmp_path, offline):
    """A copy of the finished run folder, free to change."""
    import shutil

    from inquisitor.runs import Run

    shutil.copytree(finished[0], tmp_path / "run")
    return Run(tmp_path / "run")


@pytest.fixture
def flags(finished):
    """The prompt flags that made the finished run."""
    return list(finished[1])


@pytest.fixture
def answered(monkeypatch):
    """Every prompt that any model answers from now on."""
    from inquisitor.model import Model

    prompts, real = [], Model.answer

    def answer(self, batch, *args, **kwargs):
        prompts.extend(batch)
        return real(self, batch, *args, **kwargs)

    monkeypatch.setattr(Model, "answer", answer)
    return prompts
