# SPDX-License-Identifier: AGPL-3.0-or-later
"""Getting a model's weights onto the right device, whole, or saying plainly why not."""

from __future__ import annotations

import time
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import torch
from safetensors import SafetensorError
from torch.nn import Module

from .utils import InquisitorError, forbid_shared_memory, free_memory, out_of_memory
from .weights import light_reading

MODEL_FILES = {".bin", ".jinja", ".json", ".model", ".py", ".safetensors", ".txt"}


def absolute(name: str) -> str:
    """Keep local model folders usable from any working directory."""
    return str(Path(name).resolve()) if Path(name).is_dir() else name


def repository_file(name: str, file: str, revision: str | None = None) -> Path | None:
    """One file of a model, from a local folder or the Hub, or None if there is no such file."""
    from transformers.utils.hub import cached_file

    found = cached_file(name, file, revision=revision, _raise_exceptions_for_missing_entries=False)
    return found and Path(found)


def version_of(name: str, revision: str | None = None) -> str | list:
    """What changes when a model's files change: a Hub commit, or local file sizes and times."""
    from transformers.utils.hub import extract_commit_hash

    if not Path(name).is_dir():
        config = repository_file(name, "config.json", revision)
        commit = config and extract_commit_hash(str(config), None)
        if not commit:
            raise OSError(
                "it is not a local folder, and no such model could be read from Hugging Face or "
                "from the cache. Check the name and the connection"
            )
        return commit
    files = sorted(p for p in Path(name).iterdir() if p.suffix in MODEL_FILES and p.is_file())
    return [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in files]


def first_device(device: str | dict) -> torch.device:
    """Where a model's inputs go."""
    if isinstance(device, dict):
        return torch.device(next(iter(device.values())))
    if device == "auto":
        cuda, mps = torch.cuda.is_available(), torch.backends.mps.is_available()
        return torch.device("cuda:0" if cuda else "mps" if mps else "cpu")
    try:
        found = torch.device(device)
    except RuntimeError as error:
        raise InquisitorError(f"Unknown device {device!r}. Try auto, cuda, or cpu.") from error
    gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if (found.type == "cuda" and (found.index or 0) >= gpus) or (
        found.type == "mps" and not torch.backends.mps.is_available()
    ):
        raise InquisitorError(f"PyTorch finds no {device!r} device here. Try --device auto.")
    return torch.device("cuda:0") if device == "cuda" else found


def place(device: str | dict) -> dict | str:
    """Where the weights go. One GPU holds the whole model or loading fails."""
    if device != "auto":
        return device
    if torch.cuda.device_count() > 1:
        return "auto"
    return {"": str(first_device("auto"))}


def pick_dtype(dtype: str, device: torch.device) -> torch.dtype:
    if dtype != "auto":
        return getattr(torch, dtype)
    apple = device.type == "mps" and torch.backends.mps.is_macos_or_newer(14, 0)
    fast = apple or (device.type == "cuda" and torch.cuda.is_bf16_supported())
    return torch.bfloat16 if fast else torch.float32


def quantized_4bit(dtype: torch.dtype):
    """The settings that load a model in 4-bit. Raises if bitsandbytes is not installed."""
    if find_spec("bitsandbytes") is None:
        raise InquisitorError("4-bit loading needs the bitsandbytes package. Install it first.")
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=dtype,
    )


def stored_quantization(config: Any) -> str | None:
    """How a checkpoint's own weights are quantized, if they are."""
    text = config.get_text_config()
    found = getattr(config, "quantization_config", None)
    found = found or getattr(text, "quantization_config", None) or {}
    found = found if isinstance(found, dict) else found.to_dict()
    method = found.get("quant_method")
    method = method and str(getattr(method, "value", method))
    return "bitsandbytes 4bit" if method == "bitsandbytes" and found.get("load_in_4bit") else method


def load_weights(loader: Any, name: str, options: dict) -> Module:
    """Load a model entirely onto its device."""
    too_big = InquisitorError(f"{name} does not fit in GPU memory. Try --quantization 4bit.")
    where = options["device_map"]
    places = where.values() if isinstance(where, dict) else (where,)
    to_gpu = all(isinstance(p, int) or str(p).startswith(("auto", "cuda")) for p in places)
    if to_gpu:
        forbid_shared_memory()
    for attempt in range(5):
        if attempt:  # outside the handler, so that the failed try can be freed
            free_memory()
            time.sleep(3)
        try:
            with light_reading(to_gpu):
                module, report = loader.from_pretrained(name, output_loading_info=True, **options)
        except (ImportError, OSError, RuntimeError, SafetensorError, ValueError) as error:
            if isinstance(error, RuntimeError) and out_of_memory(error):
                raise too_big from None
            # Windows grows its page file only after a request has failed.
            if "1455" not in str(error) or attempt == 4:
                raise InquisitorError(f"Could not load {name!r}: {error}") from error
        except MemoryError:
            raise InquisitorError(
                f"There is not enough free memory to load {name}. Close other programs first."
            ) from None
        else:
            placed = set(map(str, (getattr(module, "hf_device_map", None) or {}).values()))
            if options["device_map"] == "auto" and placed & {"cpu", "disk"}:
                raise too_big
            absent = sorted(map(str, (*report["missing_keys"], *report["mismatched_keys"])))
            if absent:  # Transformers would go on with random numbers in their place
                raise InquisitorError(
                    f"{name} lacks {len(absent)} of the weights this architecture needs, "
                    f"such as {absent[0]}."
                )
            return module.eval()
    raise AssertionError


def drop_unused_towers(module: Module) -> None:
    """Free the image and audio parts of a multimodal model. Text prompts never use them."""
    inner = getattr(module, "model", module)
    for name in ("vision_tower", "audio_tower", "visual", "vision_model"):
        if isinstance(getattr(inner, name, None), Module):
            setattr(inner, name, None)
    free_memory()
