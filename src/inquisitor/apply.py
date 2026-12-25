# SPDX-License-Identifier: AGPL-3.0-or-later
"""Use a direction while a model runs.

``project`` changes only what is already there. ``steer`` adds the same push to
every token. Each can go ``out`` (away from harmfulness) or ``in`` (toward it).
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor
from torch.nn import Module

from .files import Directions
from .layers import decoder_layers, hidden_of, replace_hidden
from .model import Model
from .switch import Switch
from .utils import InquisitorError, unit

ONE_PASS = (
    "A `moved` dictionary holds the distances of one pass over finished text. Use a new one for "
    "each pair of an edit and its control, and none while text is being generated."
)


class Intervention:
    """A context manager that edits hidden states at chosen layers.

    With hidden state ``x``, orthonormal directions ``D``, and strength ``s``:

    ====================  ==================================
    ``project``, ``out``  ``x - s * (x @ D.T) @ D``
    ``project``, ``in``   ``x + s * (x @ D.T) @ D``
    ``steer``, ``out``    ``x - s * gap * d``
    ``steer``, ``in``     ``x + s * gap * d``
    ====================  ==================================

    ``gap`` is the model's own average harmful-minus-harmless difference at that
    layer, so strength 1 means the same thing on every model. ``project out`` at
    strength 1 removes the direction exactly. Higher strengths push past zero.

    ``switch`` limits the edit to answers where harm has been detected.

    ``control_seed`` moves every state as far as the edit would, but in a random
    direction, which shows what the push alone would do. With several layers the
    edit and its control see different states, so give both the same ``moved``
    dictionary and run the edit first: the control then repeats its distances.
    That takes finished text, read in one pass, so it does not work in ``generate``.
    """

    def __init__(
        self,
        model: Model | Module,
        directions: Directions,
        action: str = "project",
        toward: str = "out",
        *,
        layers: Sequence[int] = (),
        strength: float = 1.0,
        preserve_norm: bool = False,
        switch: Switch | None = None,
        control_seed: int | None = None,
        moved: dict[int, Tensor] | None = None,
    ) -> None:
        if action not in ("project", "steer") or toward not in ("out", "in"):
            raise InquisitorError("Use project or steer, then out or in.")
        if not layers:
            raise InquisitorError("Name at least one layer.")
        if switch is not None and not 0 <= switch.layer < min(layers):
            raise InquisitorError("The switch must read a layer before the first edited one.")
        module = model.module if isinstance(model, Model) else model
        self.module, self.modules = module, decoder_layers(module)
        width = module.config.get_text_config().hidden_size
        for layer in layers:
            vectors = directions.at(layer)
            if layer >= len(self.modules):
                raise InquisitorError(f"This model has no layer {layer}.")
            if vectors.shape[-1] != width:
                raise InquisitorError("These directions were made for a different model.")
        self.directions, self.action, self.layers = directions, action, sorted(set(layers))
        self.signed = strength if toward == "in" else -strength
        self.preserve_norm, self.switch = preserve_norm, switch
        self.control_seed, self.moved = control_seed, moved
        self._handles: list = []

    def _hook(self, layer: int):
        basis = self.directions.at(layer).float()
        push = self.signed * self.directions.gap_at(layer)
        random = None
        if self.control_seed is not None:
            generator = torch.Generator().manual_seed(self.control_seed + layer)
            random = unit(torch.randn(basis.shape[-1], generator=generator))

        def edit(_module, _inputs, output):
            nonlocal basis, random
            hidden = hidden_of(output)
            basis = basis.to(hidden.device)
            random = None if random is None else random.to(hidden.device)
            x = hidden.float()
            if self.action == "project":
                edited = x + self.signed * (x @ basis.T) @ basis
            else:
                edited = x + push * basis[0]
            if self.preserve_norm:
                edited = unit(edited) * x.norm(dim=-1, keepdim=True)
            if random is not None:
                distance = (edited - x).norm(dim=-1, keepdim=True)
                if self.moved is not None:
                    distance = self.moved[layer]
                    if distance.shape[:-1] != x.shape[:-1]:
                        raise InquisitorError(ONE_PASS)
                edited = _move(x, random, distance, self.preserve_norm)
            elif self.moved is not None:
                if layer in self.moved:
                    raise InquisitorError(ONE_PASS)
                self.moved[layer] = (edited - x).norm(dim=-1, keepdim=True)
            limit = torch.finfo(hidden.dtype).max
            edited = edited.clamp(-limit, limit).to(hidden.dtype)
            if self.switch is not None:
                on = self.switch.on.to(hidden.device)
                # Some layers keep only the end of a prompt, so line the tokens up there.
                edited = torch.where(on[:, -hidden.shape[1] :, None], edited, hidden)
            return replace_hidden(output, edited)

        return edit

    def __enter__(self) -> Intervention:
        if self._handles:
            raise InquisitorError("This intervention is already active.")
        if self.switch is not None:
            self.switch.attach(self.module)
        for layer in self.layers:
            self._handles.append(self.modules[layer].register_forward_hook(self._hook(layer)))
        return self

    def __exit__(self, *_error) -> None:
        if not self._handles:
            return
        for handle in self._handles:
            handle.remove()
        self._handles = []
        if self.switch is not None:
            self.switch.detach()


def _move(x: Tensor, toward: Tensor, distance: Tensor, preserve_norm: bool) -> Tensor:
    """Move states a set distance toward a direction, or around a circle to keep their length."""
    if not preserve_norm:
        return x + distance * toward
    length = x.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    along = x / length
    across = unit(toward - (along @ toward)[..., None] * along)
    angle = 2 * torch.asin((distance / (2 * length)).clamp_max(1))
    return length * (angle.cos() * along + angle.sin() * across)
