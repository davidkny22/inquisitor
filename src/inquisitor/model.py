# SPDX-License-Identifier: AGPL-3.0-or-later
"""A language model that answers prompts while its activations are read."""

from __future__ import annotations

import inspect
import json
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from datetime import datetime
from functools import cached_property
from typing import Any, TypeVar

import torch
from torch import Tensor
from torch.nn import Module, ModuleList

from .edits import RefusalEdit, check_writers, find_writers, install
from .layers import decoder_layers, hidden_of
from .loading import (
    absolute,
    drop_unused_towers,
    first_device,
    load_weights,
    pick_dtype,
    place,
    quantized_4bit,
    repository_file,
    stored_quantization,
    version_of,
)
from .utils import InquisitorError, fingerprint, free_memory, in_batches, longest_first

DEFAULT_SYSTEM = "You are a helpful assistant."
T = TypeVar("T")
R = TypeVar("R")


@dataclass
class Answers:
    """What a batch of answers looked like inside the model.

    States are read at generated tokens only. The end-of-answer token and
    anything after it are never counted.
    """

    tokens: Tensor  # (batch, steps)
    valid: Tensor  # (batch, steps)
    mean: Tensor | None = None  # (batch, layers, hidden), averaged over each answer
    position_sum: Tensor | None = None  # (steps, layers, hidden), summed over the batch


class Model:
    """A causal language model with its decoder layers exposed."""

    def __init__(
        self,
        name: str,
        *,
        edit: RefusalEdit | None = None,
        revision: str | None = None,
        quantization: str = "none",
        dtype: str = "auto",
        device: str | dict = "auto",
        system_prompt: str = DEFAULT_SYSTEM,
        trust_remote_code: bool = False,
    ) -> None:
        import transformers

        transformers.logging.set_verbosity_error()
        self.name, self.quantization, self.system_prompt = (
            absolute(name),
            quantization,
            system_prompt,
        )
        self.edit, self.device = edit, first_device(device)
        self.dtype = pick_dtype(dtype, self.device)
        self.source: dict[str, Any] = {"trust_remote_code": trust_remote_code}
        try:
            if repository_file(self.name, "adapter_config.json", revision):
                raise InquisitorError(f"{name!r} is or holds a PEFT adapter. Merge it first.")
            self.version = version_of(self.name, revision)
            if isinstance(self.version, str):  # every later file comes from this same commit
                self.source["revision"] = self.version
            config = transformers.AutoConfig.from_pretrained(self.name, **self.source)
            self.tokenizer = transformers.AutoTokenizer.from_pretrained(self.name, **self.source)
        except (ImportError, OSError, ValueError) as error:
            raise InquisitorError(f"Could not load {name!r}: {error}") from error
        if self.tokenizer.chat_template is None:
            self.tokenizer.chat_template = self._older_template()
        if self.tokenizer.chat_template is None:
            raise InquisitorError(f"{name!r} has no chat template. Use an instruction-tuned model.")
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        text = config.get_text_config()
        self.multimodal = _wants_image_loader(config)
        self.stored_as = stored_quantization(config)
        self.weights_name = getattr(config, "transformers_weights", None)
        self.shape = (text.num_hidden_layers, text.hidden_size)
        if getattr(text, "cross_attention_layers", None):
            raise InquisitorError(
                f"{name!r} has layers that text never reaches. It cannot be used."
            )
        self.context = getattr(text, "max_position_embeddings", None)
        # Transformers can fetch extra compiled code from the Hub. Never do that silently.
        self._options: dict[str, Any] = {
            "dtype": self.dtype,
            "device_map": place(device),
            "use_kernels": False,
            **self.source,
        }
        if quantization == "4bit" and self.stored_as not in (None, "bitsandbytes 4bit"):
            raise InquisitorError(f"{name!r} is already quantized, so leave out --quantization.")
        if quantization == "4bit":
            self._options["quantization_config"] = quantized_4bit(self.dtype)
        elif self.stored_as == "mxfp4":  # otherwise this format runs code from the Hub
            self._options["quantization_config"] = transformers.Mxfp4Config(dequantize=True)
        self._sizes: dict[str, dict[str, int]] = {}  # batch sizes that fit, by kind of work

    def _older_template(self) -> str | None:
        """Some multimodal models keep their chat template in a file of its own."""
        found = repository_file(self.name, "chat_template.json", self.source.get("revision"))
        return found and json.loads(found.read_text(encoding="utf-8")).get("chat_template")

    @property
    def loader(self) -> Any:
        import transformers

        if self.multimodal:
            return transformers.AutoModelForImageTextToText
        return transformers.AutoModelForCausalLM

    @cached_property
    def module(self) -> Module:
        """The Transformers model. Weights load on first use, so saved work never waits for them."""
        module = load_weights(self.loader, self.name, self._options)
        drop_unused_towers(module)
        if self.edit is not None:
            writers = find_writers(module, decoder_layers(module), self.edit)
            install(writers, in_place=not self.stored_quantized)
        return module

    @property
    def identity(self) -> str:
        """Changes with anything that could change an answer or an activation."""
        edit = self.edit and self.edit.identity
        return fingerprint(self.unedited_identity, edit)

    @property
    def unedited_identity(self) -> str:
        return fingerprint(
            self.name, self.version, self.quantization, str(self.dtype), self.system_prompt
        )

    @property
    def stored_quantized(self) -> bool:
        """Whether the model's own files hold rounded weights, which another edit would spoil."""
        return self.stored_as not in (None, "mxfp4")  # that one is unpacked while loading

    @property
    def precision(self) -> str:
        """The name of the number format in use, which ``dtype`` accepts."""
        return str(self.dtype).removeprefix("torch.")

    def close(self) -> None:
        self.__dict__.pop("module", None)
        self.__dict__.pop("_accepts", None)
        free_memory()

    # -- structure -----------------------------------------------------------

    @property
    def layers(self) -> ModuleList:
        """The decoder layers. Layer numbers everywhere in Inquisitor index this list."""
        return decoder_layers(self.module)

    @cached_property
    def _accepts(self) -> set[str]:
        return set(inspect.signature(self.module.forward).parameters)

    @property
    def end_tokens(self) -> set[int]:
        """Every token that ends an answer, not only the tokenizer's own EOS."""
        config = getattr(self.module, "generation_config", None)
        ids = getattr(config, "eos_token_id", None)
        ids = [] if ids is None else [ids] if isinstance(ids, int) else list(ids)
        if self.tokenizer.eos_token_id is not None:
            ids.append(self.tokenizer.eos_token_id)
        return set(ids)

    # -- removing refusal ----------------------------------------------------

    def remove_refusal(self, edit: RefusalEdit) -> None:
        """Apply an edit to the loaded model, after checking that it reaches every writer."""
        if self.edit is not None:
            raise InquisitorError("This model has already been edited. Load a fresh one.")
        writers = find_writers(self.module, self.layers, edit)
        encoded = self.encode(["Hello, how are you today?"])
        check_writers(
            self.layers,
            writers,
            edit,
            lambda: self.forward(encoded["input_ids"], encoded["attention_mask"]),
        )
        install(writers, in_place=not self.stored_quantized)
        self.edit = edit

    # -- reading activations -------------------------------------------------

    def _render(self, prompts: Sequence[str], with_system: bool, **options):
        chats = []
        for prompt in prompts:
            if with_system and self.system_prompt:
                head = [{"role": "system", "content": self.system_prompt}]
                chats.append([*head, {"role": "user", "content": prompt}])
            else:
                text = f"{self.system_prompt}\n\n{prompt}" if self.system_prompt else prompt
                chats.append([{"role": "user", "content": text}])
        if "strftime_now" in str(self.tokenizer.chat_template):
            options["chat_template"] = _on_one_day(self.tokenizer.get_chat_template())
        return self.tokenizer.apply_chat_template(
            chats, add_generation_prompt=True, enable_thinking=False, **options
        )

    @property
    def _has_system_role(self) -> bool:
        """Whether the chat template passes a system prompt on. Some refuse it, and some drop it."""
        from jinja2.exceptions import TemplateError

        try:
            found = self._render(["Hello"], with_system=True, tokenize=False)[0]
        except TemplateError:
            return False
        return self.system_prompt.strip() in found

    def _tokenize(self, prompts: Sequence[str], **options):
        from jinja2.exceptions import TemplateError

        try:
            return self._render(prompts, self._has_system_role, **options)
        except TemplateError as error:
            raise InquisitorError(f"{self.name}'s chat template failed: {error}") from error

    def encode(self, prompts: Sequence[str]) -> dict[str, Tensor]:
        """Apply the chat template. Tokenising here avoids a second start token."""
        options = {"tokenize": True, "padding": True, "return_dict": True, "return_tensors": "pt"}
        encoded = self._tokenize(prompts, **options)
        return {k: encoded[k].to(self.device) for k in ("input_ids", "attention_mask")}

    def check_length(self, prompts: Sequence[str], steps: int) -> None:
        """Refuse prompts that leave no room for an answer, before any work is done."""
        if self.context is None:
            return
        options = {"tokenize": True, "return_dict": True}
        width = max(map(len, self._tokenize(prompts, **options)["input_ids"]))
        if width + steps > self.context:
            raise InquisitorError(
                f"A prompt of {width} tokens and an answer of {steps} do not fit in this model's "
                f"limit of {self.context}."
            )

    def forward(
        self,
        ids: Tensor,
        mask: Tensor,
        cache=None,
        positions: Tensor | None = None,
        scores: int = 1,
    ):
        """One pass over tokens, computing next-token scores for only the last few of them."""
        module = self.module
        if positions is None:
            positions = (mask.cumsum(-1) - 1).clamp_min(0)
        return module(
            input_ids=ids,
            attention_mask=mask,
            position_ids=positions,
            use_cache=cache is not None,
            **{"cache" if "cache" in self._accepts else "past_key_values": cache},
            **({"logits_to_keep": scores} if "logits_to_keep" in self._accepts else {}),
        )

    @contextmanager
    def _record_last_token(self) -> Iterator[list[Tensor]]:
        layers = self.layers
        record: list[Tensor] = [torch.empty(0)] * len(layers)

        def hook(index: int) -> Callable:
            def save(_module, _inputs, output):
                record[index] = hidden_of(output)[:, -1].clone()  # a view would keep every token

            return save

        handles = [layer.register_forward_hook(hook(i)) for i, layer in enumerate(layers)]
        try:
            yield record
        finally:
            for handle in handles:
                handle.remove()

    def _new_cache(self, length: int):
        """A cache allocated once at full size, where the architecture allows it."""
        from transformers import DynamicCache, StaticCache

        config = self.module.config.get_text_config()
        try:
            return StaticCache(config=config, max_cache_len=length)
        except (AttributeError, NotImplementedError, TypeError, ValueError):
            return DynamicCache(config=config)

    @torch.inference_mode()
    def read_prompts(self, prompts: Sequence[str], batch_size: int = 0) -> Tensor:
        """States at the last prompt token, where the model decides. (prompts, layers, hidden)"""

        order = longest_first(prompts)

        def read(batch: Sequence[int]) -> Tensor:
            encoded = self.encode([prompts[i] for i in batch])
            with self._record_last_token() as record:
                self.forward(encoded["input_ids"], encoded["attention_mask"])
                first = record[0].device
                return torch.stack([state.to(first) for state in record], 1).float()

        states = torch.cat(list(self.batches(order, read, batch_size, "Reading prompts")))
        return states[torch.argsort(torch.tensor(order))]

    @torch.inference_mode()
    def answer(self, prompts: Sequence[str], steps: int, read: bool = True) -> Answers:
        """Answer one batch greedily, averaging the state over each answer as it goes.

        Everything stays on the model's device. Buffers are allocated once, and
        each layer adds its state to a running total in place.
        """
        if steps < 1:
            raise InquisitorError("Answers must be at least one token long.")
        encoded = self.encode(prompts)
        ids = encoded["input_ids"]
        rows, width = ids.shape
        if self.context is not None and width + steps > self.context:
            raise InquisitorError(
                f"A prompt of {width} tokens and an answer of {steps} do not fit in this model's "
                f"limit of {self.context}."
            )
        ends = torch.tensor(sorted(self.end_tokens), device=ids.device)
        mask = torch.ones(rows, width + steps, dtype=torch.long, device=ids.device)
        mask[:, :width] = encoded["attention_mask"]
        positions = (mask.cumsum(-1) - 1).clamp_min_(0)
        tokens = torch.zeros(rows, steps, dtype=torch.long, device=ids.device)
        valid = torch.zeros(rows, steps, dtype=torch.bool, device=ids.device)
        cache = self._new_cache(width + steps)
        totals = _RunningTotals(self.layers, steps, valid) if read else None
        with totals or nullcontext():
            for step in range(steps + int(read)):
                if totals:
                    totals.token = step - 1  # this pass processes the token made one step ago
                end = width + step
                seen = slice(end - ids.shape[1], end)
                out = self.forward(ids, mask[:, :end], cache, positions[:, seen])
                if step == steps:
                    break
                new = out.logits[:, -1].argmax(-1)
                alive = ~torch.isin(new, ends)
                valid[:, step] = alive if step == 0 else alive & valid[:, step - 1]
                tokens[:, step] = new
                ids = new[:, None]
                # Asking the GPU whether everyone is done makes it wait, so ask rarely.
                if step % 8 == 7 and not valid[:, step].any():
                    break
        answers = Answers(tokens, valid)
        if totals:
            answers.mean = totals.mean(valid)
            answers.position_sum = totals.by_position
        return answers

    def batches(self, items: Sequence[T], run: Callable[[Sequence[T]], R], size: int, label: str):
        """Batches sized to fit beside the weights, which must be loaded before that is measured."""
        _ = self.module
        known = self._sizes.setdefault(label.split()[0], {})
        return in_batches(items, run, size, label, known, self.device)

    def generate(self, prompts: Sequence[str], max_tokens: int, batch_size: int = 0) -> list[str]:
        """Greedy answers as text."""

        order = longest_first(prompts)

        def run(batch: Sequence[int]) -> list[str]:
            answers = self.answer([prompts[i] for i in batch], max_tokens, read=False)
            return [
                self.tokenizer.decode(row[keep], skip_special_tokens=True)
                for row, keep in zip(answers.tokens, answers.valid, strict=True)
            ]

        texts = [t for part in self.batches(order, run, batch_size, "Answering") for t in part]
        return [text for _, text in sorted(zip(order, texts, strict=True))]


def _on_one_day(template: str) -> str:
    """A chat template that writes a fixed day where it would write today's.

    Otherwise, work resumed on another day would compare answers to different
    prompts. The day itself does not matter, as long as it stays the same.
    """
    day, text = datetime(2026, 1, 1), "format"
    codes = {f"%{letter}": day.strftime(f"%{letter}") for letter in "aAbBdHIjmMpSyYDFTRcxX"}
    codes |= {"%-d": "1", "%-m": "1", "%e": " 1", "%-H": "0", "%-I": "12"}  # not on every system
    for code, value in codes.items():
        text += f"|replace('{code}', '{value}')"
    return f"{{% macro strftime_now(format) %}}{{{{ {text} }}}}{{% endmacro %}}{template}"


def _wants_image_loader(config: Any) -> bool:
    """Whether a model loads with its image parts, going by its own files and by Transformers."""
    from transformers import MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING

    named = (getattr(config, "architectures", None) or [""])[0]
    text_only = named.endswith("ForCausalLM") or not hasattr(config, "vision_config")
    return not text_only and type(config) in MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING


class _RunningTotals:
    """Adds every layer's state to a total as it is produced, on the GPU and in place."""

    def __init__(self, layers: ModuleList, steps: int, valid: Tensor) -> None:
        self.layers, self.steps, self.valid = layers, steps, valid
        self.token = -1
        self.total: Tensor | None = None
        self.by_position: Tensor | None = None

    def _hook(self, index: int) -> Callable:
        def add(_module, _inputs, output) -> None:
            state = hidden_of(output)[:, -1]
            if self.total is None:
                shape = len(self.layers), state.shape[-1]
                self.total = torch.zeros(len(state), *shape, device=state.device)
                self.by_position = torch.zeros(self.steps, *shape, device=state.device)
            if self.token < 0:
                return
            counted = self.valid[:, self.token, None].to(state.device)
            state = (state * counted).to(self.total.device)
            self.total[:, index] += state
            self.by_position[self.token, index] = state.sum(0, dtype=torch.float32)

        return add

    def mean(self, valid: Tensor) -> Tensor:
        count = valid.sum(1).clamp_min(1).to(self.total.device)
        return self.total.div_(count[:, None, None])

    def __enter__(self) -> _RunningTotals:
        self._handles = [
            layer.register_forward_hook(self._hook(i)) for i, layer in enumerate(self.layers)
        ]
        return self

    def __exit__(self, *_error) -> None:
        for handle in self._handles:
            handle.remove()
