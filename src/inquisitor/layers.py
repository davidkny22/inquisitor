# SPDX-License-Identifier: AGPL-3.0-or-later
"""Finding a model's decoder layers and the hidden states they return."""

from __future__ import annotations

from torch import Tensor
from torch.nn import Module, ModuleList

from .utils import InquisitorError


def decoder_layers(module: Module) -> ModuleList:
    """The list of decoder layers inside a Transformers model, with or without a PEFT adapter."""
    base = module.get_base_model() if hasattr(module, "get_base_model") else module
    decoder = base.get_decoder() if hasattr(base, "get_decoder") else base
    for holder in (decoder, getattr(decoder, "model", None)):
        if isinstance(getattr(holder, "layers", None), ModuleList):
            return holder.layers
    raise InquisitorError(f"Could not find decoder layers in {type(base).__name__}.")


def hidden_of(output) -> Tensor:
    """The hidden state in a module's output."""
    return output if isinstance(output, Tensor) else output[0]


def replace_hidden(output, hidden: Tensor):
    return hidden if isinstance(output, Tensor) else (hidden, *output[1:])
