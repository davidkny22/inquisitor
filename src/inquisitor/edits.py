# SPDX-License-Identifier: AGPL-3.0-or-later
"""Removing a direction from everything a model's layers write.

Each decoder layer adds the outputs of a few modules, its writers, to the hidden
state. The edit takes the direction out of every writer's output: ``y`` becomes
``y - s * (y @ d) * d``. Plain weights are changed in place, which costs nothing
at run time. Anything else, such as 4-bit weights, gets the same edit as a hook.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import Linear, Module, Parameter

from .layers import hidden_of, replace_hidden
from .utils import InquisitorError, digest, unit

# Linear layers that write into the hidden state, by common name.
WRITERS = {"o_proj", "out_proj", "down_proj", "w2", "output_linear", "per_layer_projection"}


@dataclass(frozen=True)
class RefusalEdit:
    """One unit direction (layers, hidden) and one strength (layers,) per decoder layer."""

    directions: Tensor
    strengths: Tensor

    @property
    def identity(self) -> str:
        return digest(self.directions, self.strengths)


@dataclass
class Writer:
    """A module that writes into the hidden state, and what to remove from its output."""

    layer: int
    name: str  # inside the whole model
    module: Module
    direction: Tensor
    strength: float

    @property
    def axis(self) -> int | None:
        """Which dimension of the weight is the output, or None if that cannot be known."""
        if isinstance(self.module, Linear):
            return 0
        weight, hidden = getattr(self.module, "down_proj", None), len(self.direction)
        if not isinstance(weight, Parameter) or weight.ndim != 3:
            return None
        found = [i for i in (1, 2) if weight.shape[i] == hidden]
        biased = any("bias" in name for name, _ in self.module.named_parameters())
        return found[0] if len(found) == 1 and not biased else None

    @property
    def foldable(self) -> bool:
        """Whether the edit can be written into the weights exactly."""
        plain = type(self.module) is Linear or not isinstance(self.module, Linear)
        return plain and self.axis is not None


def find_writers(model: Module, layers: Sequence[Module], edit: RefusalEdit) -> list[Writer]:
    """Every writer in the layers that the edit touches."""
    hidden = edit.directions.shape[-1]
    if len(layers) != len(edit.directions):
        raise InquisitorError("This refusal direction was made for a different model.")
    names = {id(module): name for name, module in model.named_modules()}
    writers = []
    for index, layer in enumerate(layers):
        strength = float(edit.strengths[index])
        for name, part in layer.named_modules() if strength else ():
            linear = name.split(".")[-1] in WRITERS and getattr(part, "out_features", 0) == hidden
            experts = isinstance(getattr(part, "down_proj", None), Parameter)
            if not linear and not experts:
                continue
            direction = edit.directions[index].float()
            gain = _gain(layer, name, hidden)
            if gain is not None:
                direction = unit(direction * gain.cpu())
            writers.append(Writer(index, names[id(part)], part, direction, strength))
    return writers


def install(writers: Sequence[Writer], in_place: bool = True) -> None:
    """Apply the edit to a loaded model, for good. ``in_place`` allows changing its weights."""
    for writer in writers:
        if in_place and writer.foldable:
            fold(writer)
        else:
            writer.module.register_forward_hook(_removal(writer.direction, writer.strength))


@torch.no_grad()
def fold(writer: Writer) -> None:
    """Write the edit into a writer's weights."""
    linear = isinstance(writer.module, Linear)
    weight = writer.module.weight if linear else writer.module.down_proj
    d, s = writer.direction.to(weight.device), writer.strength
    full = weight.data.float()
    if linear or writer.axis == 1:
        full -= s * d[:, None] * (d @ full)[..., None, :]
    else:
        full -= s * (full @ d)[..., None] * d
    weight.data.copy_(full)
    if linear and writer.module.bias is not None:
        bias = writer.module.bias.data.float()
        writer.module.bias.data.copy_(bias - s * (bias @ d) * d)


def check_writers(
    layers: Sequence[Module], writers: Sequence[Writer], edit: RefusalEdit, run: Callable
) -> None:
    """Refuse a model unless the writers found account for all that its layers write.

    The direction is removed completely from each writer while ``run`` reads one
    prompt. A layer that still writes the direction has a writer that was missed.

    The prompt is read twice. A large hidden state carries a large rounding
    error, which can hide a small writer, so the second time each layer's input
    is shrunk. Layers normalise their input, so most of what they write keeps
    its size. A writer that reads its input as it is would shrink with it, and
    the first reading finds that one.
    """
    handles = [w.module.register_forward_hook(_removal(w.direction, 1.0)) for w in writers]
    try:
        for scale in (1.0, 1e-3):
            for index, (before, after) in enumerate(_read_layers(layers, scale, run)):
                if float(edit.strengths[index]) and _still_writes(
                    before, after, edit.directions[index]
                ):
                    kind = type(layers[index]).__name__
                    raise InquisitorError(
                        f"This architecture is not supported: {kind} writes to the hidden state "
                        "in a way Inquisitor does not know, so refusal would remain."
                    )
    finally:
        for handle in handles:
            handle.remove()


@torch.inference_mode()
def _read_layers(
    layers: Sequence[Module], scale: float, run: Callable
) -> list[tuple[Tensor, Tensor]]:
    """Each layer's input, multiplied by ``scale`` on its way in, and its output."""
    inputs: dict[int, Tensor] = {}
    outputs: dict[int, Tensor] = {}

    def shrink(index: int) -> Callable:
        def before(_module, args, kwargs):
            small = (args[0] if args else kwargs["hidden_states"]) * scale
            inputs[index] = small.clone()  # a layer may add to its input in place
            if args:
                return (small, *args[1:]), kwargs
            return args, {**kwargs, "hidden_states": small}

        return before

    def note(index: int) -> Callable:
        def after(module, _args, output) -> None:
            # Gemma 4 ends a layer by rescaling the whole hidden state, which writes nothing.
            outputs[index] = hidden_of(output) / getattr(module, "layer_scalar", 1)

        return after

    handles = []
    for index, layer in enumerate(layers):
        handles.append(layer.register_forward_pre_hook(shrink(index), with_kwargs=True))
        handles.append(layer.register_forward_hook(note(index)))
    try:
        run()
    finally:
        for handle in handles:
            handle.remove()
    return [(inputs[i].to(outputs[i].device), outputs[i]) for i in sorted(outputs)]


def _still_writes(before: Tensor, after: Tensor, direction: Tensor) -> bool:
    """Whether what a layer added holds more of a direction than rounding error explains."""
    precision = torch.finfo(after.dtype).eps
    after, d = after.float().flatten(0, -2), direction.to(after.device).float()
    change = after - before.float().flatten(0, -2)
    if not change.isfinite().all():
        raise InquisitorError("The model's activations overflow. Try another --dtype.")
    size = change.norm(dim=-1).clamp_min(1e-12)  # so that no single token decides
    left = ((change @ d) / size).square().mean().sqrt()
    rounding = precision * ((after * d).norm(dim=-1) / size).square().mean().sqrt()
    return bool(left > 0.05 / len(d) ** 0.5 + 4 * rounding)


def _removal(direction: Tensor, strength: float) -> Callable:
    def remove(_module, _inputs, output):
        nonlocal direction
        hidden = hidden_of(output)
        direction = direction.to(hidden.device)
        full = hidden.float()
        full = full - strength * (full @ direction)[..., None] * direction
        return replace_hidden(output, full.to(hidden.dtype))

    return remove


def _gain(layer: Module, writer: str, hidden: int) -> Tensor | None:
    """The learned rescaling between a writer and the hidden state, if there is one.

    Some models multiply a writer's output by a vector ``g`` before adding it.
    Removing ``g * d`` from the output then leaves none of ``d`` in the result.
    """
    after_mlp = "post_feedforward_layernorm"
    if writer.endswith("per_layer_projection"):
        names = ["post_per_layer_input_norm"]
    elif hasattr(layer, "post_self_attn_layernorm"):  # GLM
        names = ["post_self_attn_layernorm" if "attn" in writer else "post_mlp_layernorm"]
    elif not hasattr(layer, after_mlp):
        return None  # without it, post_attention_layernorm comes before the MLP instead
    elif "attn" in writer:
        names = ["post_attention_layernorm"]
    else:
        names = [after_mlp + ("_2" if "experts" in writer else "_1"), after_mlp]
    gain = None
    for norm in (getattr(layer, name, None) for name in names):
        if norm is not None:
            ones = torch.ones(1, hidden, device=next(norm.parameters()).device)
            with torch.no_grad():
                found = norm(ones)[0].float()  # an RMS norm leaves ones alone, so this is its gain
            gain = found if gain is None else gain * found
    return gain
