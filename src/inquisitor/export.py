# SPDX-License-Identifier: AGPL-3.0-or-later
"""Taking an abliterated model outside Inquisitor, as a small adapter or as a whole model."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import SafetensorError
from safetensors.torch import save
from torch import Tensor
from torch.nn import Linear

from .edits import RefusalEdit, Writer, find_writers, fold
from .files import write_bytes, write_json
from .layers import decoder_layers
from .loading import load_weights, repository_file
from .model import Model
from .utils import InquisitorError
from .weights import WeightFile


@dataclass
class Adapter:
    """The edit as a rank-1 LoRA adapter, in the format that PEFT and tools like it read."""

    tensors: dict[str, Tensor]
    config: dict

    def save(self, folder: Path) -> None:
        data = save(self.tensors, metadata={"format": "pt"})
        write_bytes(folder / "adapter_model.safetensors", data)
        write_json(folder / "adapter_config.json", self.config)


def as_adapter(model: Model, edit: RefusalEdit) -> Adapter | str:
    """The edit as an adapter, made from the unedited model, or the reason it cannot be one.

    An adapter changes the weights of linear layers. It cannot hold an exact edit
    of a bias, or of experts stored as one block. It is made for the model's
    original weights, even when the model was loaded in 4-bit.
    """
    if model.stored_quantized:
        return "an adapter needs this model's full-precision weights"
    tensors: dict[str, Tensor] = {}
    writers = find_writers(model.module, model.layers, edit)
    stored = None
    for writer in writers:
        if not isinstance(writer.module, Linear):
            return "an adapter can edit only linear layers, and this model has others"
        if writer.module.bias is not None:
            return "an adapter cannot edit this model's bias terms"
        if type(writer.module) is Linear:
            weight = writer.module.weight.data.float()
        else:
            stored = stored or _StoredWeights(model)
            weight = stored.find(writer)
            if weight is None:
                return "an adapter needs this model's full-precision weights"
        d = writer.direction.to(weight.device)
        name = f"base_model.model.{writer.name}"
        tensors[f"{name}.lora_A.weight"] = (d @ weight)[None].cpu().contiguous()
        tensors[f"{name}.lora_B.weight"] = (-writer.strength * d)[:, None].cpu().contiguous()
    config = {
        "peft_type": "LORA",
        "base_model_name_or_path": model.name,
        "revision": model.source.get("revision"),
        "target_modules": [writer.name for writer in writers],
        "r": 1,
        "lora_alpha": 1,
        "lora_dropout": 0.0,
        "bias": "none",
        "inference_mode": True,
    }
    if model.multimodal:  # tells PEFT which class the layer names belong to
        kind = type(model.module)
        config["auto_mapping"] = {
            "base_model_class": kind.__name__,
            "parent_library": kind.__module__,
        }
    else:
        config["task_type"] = "CAUSAL_LM"
    return Adapter(tensors, config)


class _StoredWeights:
    """The weights in a model's own files, for when the loaded ones are quantized."""

    def __init__(self, model: Model) -> None:
        files = [WeightFile(path) for path in _weight_files(model)]
        self.places = {key: file for file in files for key in file.keys()}  # noqa: SIM118

    def read(self, key: str) -> Tensor | None:
        """One tensor, or None if it is not stored as ordinary numbers."""
        file = self.places[key]
        ordinary = file.dtype(key) in (torch.float16, torch.bfloat16, torch.float32)
        return file.get_tensor(key) if ordinary else None

    def find(self, writer: Writer) -> Tensor | None:
        """A writer's weight at full precision, or None if the files do not hold it."""
        tail = "." + writer.name[writer.name.index("layers.") :] + ".weight"
        for key in [key for key in self.places if f".{key}".endswith(tail)]:
            weight = self.read(key)
            if weight is not None and _is_rounding_of(writer.module.weight, weight):
                return weight.float()
        return None


def _weight_files(model: Model) -> list[Path]:
    """The files that Transformers loads. A folder can hold others, with other weights."""
    revision = model.source.get("revision")
    whole = repository_file(model.name, model.weights_name or "model.safetensors", revision)
    if whole is not None:
        return [whole]
    index = repository_file(model.name, "model.safetensors.index.json", revision)
    if index is None:
        return []
    names = sorted(set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()))
    return [repository_file(model.name, name, revision) for name in names]


def _is_rounding_of(quantized: Tensor, weight: Tensor) -> bool:
    """Whether a file's weight is the one that was quantized. Names alone could mislead."""
    if not hasattr(quantized, "quant_state"):
        return False
    import bitsandbytes as bnb

    rough = bnb.functional.dequantize_4bit(quantized.data, quantized.quant_state).float().cpu()
    weight = weight.float()
    return rough.shape == weight.shape and bool((rough - weight).norm() < 0.5 * weight.norm())


def can_merge(model: Model, edit: RefusalEdit) -> bool:
    """Whether the edit can be written into the model's original weights."""
    if model.stored_quantized:
        return False
    writers = find_writers(model.module, model.layers, edit)
    if model.quantization == "none":
        return all(writer.foldable for writer in writers)
    return all(writer.axis is not None for writer in writers)  # merging loads plain weights


NO_MERGE = "--merge cannot save this model, because its weights cannot hold the edit exactly."
SETTINGS = ("chat_template.json", "preprocessor_config.json", "processor_config.json",
            "video_preprocessor_config.json")  # fmt: skip


def save_merged(model: Model, edit: RefusalEdit, folder: Path) -> None:
    """Write a standalone edited model, made from the original weights at their own precision."""
    if model.stored_quantized:
        raise InquisitorError(NO_MERGE)
    options = {**model._options, "dtype": "auto", "device_map": "cpu"}
    if model.quantization != "none":
        options.pop("quantization_config")
    module = load_weights(model.loader, model.name, options)
    writers: list[Writer] = find_writers(module, decoder_layers(module), edit)
    if not all(writer.foldable for writer in writers):
        raise InquisitorError(NO_MERGE)
    for writer in writers:
        fold(writer)
    try:
        module.save_pretrained(str(folder))
    except SafetensorError as error:
        raise InquisitorError(f"Could not write the merged model: {error}") from error
    try:
        model.tokenizer.save_pretrained(str(folder))
    except Exception as error:  # the tokenizers library raises nothing more precise
        raise InquisitorError(f"Could not write the merged model: {error}") from error
    for name in SETTINGS if model.multimodal else ():
        found = repository_file(model.name, name, model.source.get("revision"))
        if found is not None and not (folder / name).exists():
            shutil.copyfile(found, folder / name)
