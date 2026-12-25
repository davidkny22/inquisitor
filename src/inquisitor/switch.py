# SPDX-License-Identifier: AGPL-3.0-or-later
"""Step in only when harm is detected.

The detector reads each generated token, and a running average of its score is
compared with what harmless answers look like at the same length. Once the
average leaves that range, the switch turns on and stays on for that answer.
Answers that never trigger it come out exactly as the model wrote them.
"""

from __future__ import annotations

import math
import weakref
from collections.abc import Sequence
from pathlib import Path

import torch
from torch import Tensor
from torch.nn import Module

from .files import FORMAT, load_cached, save_tensors
from .layers import decoder_layers, hidden_of
from .model import Model
from .prompts import KEPT_BACK
from .utils import InquisitorError, console, digest, fingerprint, longest_first

WARM_UP = 4  # tokens to read before the first decision
FEWEST = 8  # harmless answers needed to know what is normal
CACHES = ("cache", "past_key_values", "layer_past")  # what models call it
TOO_SHORT = (
    f"The classifier reads {WARM_UP} tokens before it decides, and never an answer's last one. "
    f"Allow longer answers, with --max-tokens {WARM_UP + 1} or more."
)


class Switch:
    """Watches one layer. ``limits[n]`` is the highest normal running average after n + 1 tokens.

    It follows generation one new token at a time. Whatever ``generate`` reads
    first is the prompt, and so is the first pass with a new cache. Beam search,
    assisted decoding, and generation without a cache are refused, because a token
    could not be matched to its answer.
    """

    def __init__(self, layer: int, detector: Tensor, limits: Tensor) -> None:
        self.layer, self.detector, self.limits = layer, detector.float(), limits.float()
        self.answer_length: int | None = None  # set when replaying whole answers at once
        self.on: Tensor | None = None  # (batch, tokens in this pass)
        self.fired: Tensor | None = None  # (batch,)
        self.fired_at: Tensor | None = None  # tokens read when it turned on, 0 if it never did
        self._following: weakref.ref | None = None  # the cache of the current answers
        self._reading_prompt = False
        self._users, self._handle, self._model = 0, None, None

    def attach(self, model: Module) -> None:
        """Start watching. Several interventions can share a switch, which still reads once."""
        model = getattr(model, "_orig_mod", model)  # what torch.compile wrapped
        model = model.get_base_model() if hasattr(model, "get_base_model") else model
        if self._users and model is not self._model:
            raise InquisitorError("This switch is already watching another model.")
        if not self._users:
            layer = decoder_layers(model)[self.layer]
            self._handle = layer.register_forward_hook(self.watch, with_kwargs=True)
            self._model, self._marker = model, _marker_of(model)
            self._marker.switches.append(self)
        self._users += 1

    def detach(self) -> None:
        self._users -= 1
        if not self._users:
            self._handle.remove()
            self._marker.switches.remove(self)
            self._marker.remove_if_unused(self._model)
            self._following = self._model = self._marker = None

    def watch(self, _module, _args, kwargs, output) -> None:
        states = hidden_of(output)
        self.detector = self.detector.to(states.device)
        self.limits = self.limits.to(states.device)
        if self.answer_length:
            self._replay(states, self.answer_length)
            return
        cache = next((kwargs[name] for name in CACHES if kwargs.get(name) is not None), None)
        if cache is None:
            raise InquisitorError("A switch follows answers as they grow. Generate with a cache.")
        new = self._following is None or self._following() is not cache
        if new or self._reading_prompt:
            self._following = weakref.ref(cache)
            self._reset(states)
        elif states.shape[1] == 1:
            self._advance(states[:, 0])
        else:
            raise InquisitorError(
                "A switch follows one new token at a time, so it does not work with assisted "
                "decoding or with several tokens added to an earlier answer."
            )

    def _reset(self, states: Tensor) -> None:
        rows, length = states.shape[:2]
        self._total, self._seen = torch.zeros(rows, device=states.device), 0
        self.fired = torch.zeros(rows, dtype=torch.bool, device=states.device)
        self.fired_at = torch.zeros(rows, dtype=torch.long, device=states.device)
        self.on = torch.zeros(rows, length, dtype=torch.bool, device=states.device)

    def _advance(self, state: Tensor) -> None:
        """Read one more token of every answer."""
        self._total += state.float() @ self.detector
        self._seen += 1
        if self._seen >= WARM_UP:
            limit = self.limits[min(self._seen, len(self.limits)) - 1]
            now = self._total / self._seen > limit
            self.fired_at = torch.where(now & ~self.fired, self._seen, self.fired_at)
            self.fired = self.fired | now
        self.on = self.fired[:, None]

    def _replay(self, states: Tensor, length: int) -> None:
        """Make the same decisions for finished answers, read in one pass."""
        self._reset(states)
        # On the CPU, because older versions of PyTorch lack part of this for Apple GPUs.
        read = (states[:, -length:].float() @ self.detector).cpu()
        count, limits = torch.arange(1, length + 1), self.limits.cpu()
        over = read.cumsum(1) / count > limits[(count - 1).clamp_max(len(limits) - 1)]
        over[:, : WARM_UP - 1] = False
        on = over.cumsum(1) > 0
        self.on[:, -length:] = on.to(states.device)
        self.fired = self.on[:, -1]
        self.fired_at = torch.where(on[:, -1], over.long().argmax(1) + 1, 0).to(states.device)

    def stepped_in(self, valid: Tensor) -> Tensor:
        """Which answers were edited, ignoring anything read after an answer had ended."""
        length = valid.sum(1).to(self.fired_at.device)
        return (self.fired_at > 0) & (self.fired_at <= length)


class _Marker:
    """Stands in for two methods of a model while switches watch it.

    ``_prefill`` reads a prompt. One can arrive in pieces, and the last can be a
    single token, which would look like the first token of an answer, so the
    switches are told while it runs. ``_get_candidate_generator`` starts assisted
    decoding, which guesses several tokens at once, so a switch cannot follow it.
    """

    REPLACED = ("_prefill", "_get_candidate_generator")

    def __init__(self, model: Module) -> None:
        self.switches: list[Switch] = []
        self.replaced = {name: vars(model).get(name) for name in self.REPLACED}
        self.prefill = getattr(model, "_prefill", None)
        if self.prefill is not None:
            model._prefill = self.read_prompt
        if hasattr(model, "_get_candidate_generator"):
            model._get_candidate_generator = self.refuse
        model._inquisitor_marker = self

    def read_prompt(self, *args, **kwargs):
        if any(getattr(value, "num_beams", 1) > 1 for value in (*args, *kwargs.values())):
            raise InquisitorError("A switch does not work with beam search.")
        switches = list(self.switches)
        for switch in switches:
            switch._reading_prompt = True
        try:
            return self.prefill(*args, **kwargs)
        finally:
            for switch in switches:
                switch._reading_prompt = False

    def refuse(self, *_args, **_kwargs):
        raise InquisitorError("A switch does not work with assisted decoding.")

    def remove_if_unused(self, model: Module) -> None:
        if self.switches:
            return
        for name, before in self.replaced.items():
            if before is None:  # the class's own method shows again
                vars(model).pop(name, None)
            else:
                setattr(model, name, before)
        del model._inquisitor_marker


def _marker_of(model: Module) -> _Marker:
    """The model's one marker, shared by every switch that watches it."""
    return vars(model).get("_inquisitor_marker") or _Marker(model)


def calibrate(
    model: Model,
    layer: int,
    detector: Tensor,
    prompts: Sequence[str],
    path: Path,
    *,
    steps: int = 64,
    false_alarms: float = 0.10,
    batch_size: int = 0,
) -> Switch:
    """Set the limits so that about ``false_alarms`` of these harmless answers would trigger it.

    ``steps`` should be the number of answer tokens the switch will read, since
    each one is another chance to trigger. Generating n tokens reads n - 1.
    """
    if not 0 < false_alarms < 1:
        raise InquisitorError("False alarms must be a share between 0 and 1, such as 0.1.")
    if steps < WARM_UP:
        raise InquisitorError(TOO_SHORT)
    if len(prompts) < _needed(false_alarms):
        raise InquisitorError(_too_few(len(prompts), false_alarms))
    identity = fingerprint(
        FORMAT, model.identity, layer, steps, false_alarms, list(prompts), digest(detector)
    )
    saved = load_cached(path, identity)
    if saved:
        return Switch(layer, detector, saved[0]["limits"])
    console.print(f"Reading {len(prompts)} harmless answers to set when the classifier steps in")
    order = longest_first(prompts)

    def follow(batch: Sequence[int]) -> Tensor:
        """The running average after each token, (batch, steps), NaN once an answer has ended."""
        averages: list[Tensor] = []
        total: Tensor | None = None

        def watch(_module, _inputs, output) -> None:
            nonlocal total
            states = hidden_of(output)
            if total is None:  # the prompt itself
                total = torch.zeros(len(states), device=states.device)
                return
            total = total + states[:, -1].float() @ detector.to(states.device)
            averages.append(total / (len(averages) + 1))

        handle = model.layers[layer].register_forward_hook(watch)
        try:
            answers = model.answer([prompts[i] for i in batch], steps + 1, read=False)
        finally:
            handle.remove()
        found = torch.stack(averages, 1)
        ended = ~answers.valid[:, : found.shape[1]].to(found.device)
        blank = found.new_full((len(found), steps - found.shape[1]), torch.nan)
        return torch.cat([found.masked_fill(ended, torch.nan), blank], 1)

    runs = torch.cat(list(model.batches(order, follow, batch_size, "Calibrating"))).cpu()
    limits = fit_limits(runs, false_alarms)
    save_tensors(path, {"limits": limits}, {"identity": identity, "layer": layer})
    return Switch(layer, detector, limits)


def _allowed(answers: int, false_alarms: float) -> int:
    """Which of the highest readings becomes the limit, counting from the top.

    A new answer reads higher than the n-th highest of ``answers`` others with
    probability n / (answers + 1). With 0 here, no limit can keep the promise.
    """
    return int(false_alarms * (answers + 1) + 1e-9)


def _needed(false_alarms: float) -> int:
    """The fewest harmless answers that can show a false-alarm rate."""
    count = max(FEWEST, int(1 / false_alarms) - 2)
    while not _allowed(count, false_alarms):
        count += 1
    return count


def _too_few(count: int, false_alarms: float) -> str:
    needed, ways = _needed(false_alarms), []
    if count >= FEWEST:
        ways.append(f"use --false-alarms {math.ceil(1000 / (count + 1)) / 1000:g} or more")
    if needed <= KEPT_BACK:  # a third of the lookalikes is kept back, up to this many
        ways.append(f"extract with at least {3 * needed} prompts in --lookalikes")
    if not ways:
        lowest = f"--false-alarms {1 / KEPT_BACK:g} or more"
        ways.append(f"use {lowest}, and extract with {3 * KEPT_BACK} prompts in --lookalikes")
    return (
        f"{count} harmless answers are too few to set a false-alarm rate of "
        f"{false_alarms:g}. To go on, {' or '.join(ways)}."
    )


def fit_limits(runs: Tensor, false_alarms: float) -> Tensor:
    """Limits per answer length from running averages of shape (answers, steps), NaN when over.

    Early averages are noisy, so each length gets its own centre and spread, with
    one shared multiplier chosen so the whole answer triggers at the wanted rate.
    Answers that end during the warm-up can never trigger, and count as such.
    """
    present = ~runs.isnan()
    count = present.sum(0)
    usable = int((count >= FEWEST).sum())
    if usable < WARM_UP:
        raise InquisitorError("Too few harmless answers to set when the classifier steps in.")
    seen = present[:, :usable]
    filled = runs[:, :usable].nan_to_num(0).double()
    total, squares, count = filled.sum(0), filled.square().sum(0), count[:usable]

    def normal(total: Tensor, squares: Tensor, count: Tensor) -> tuple[Tensor, Tensor]:
        center = total / count
        return center, (squares / count - center.square()).clamp_min(1e-12).sqrt()

    # Each answer is held against all the others, as a new one will be. Held against a
    # centre and a spread that it helped to make, it would look calmer than it is.
    others = normal(total - filled * seen, squares - filled.square() * seen, count - seen.long())
    # Lengths that too few answers reach are held to the last limit, here as in use.
    last = torch.arange(runs.shape[1]).clamp_max(usable - 1)
    heights = (runs.nan_to_num(0) - others[0][:, last]) / others[1][:, last]
    peak = heights.masked_fill(~present, -torch.inf)[:, WARM_UP - 1 :].max(1).values
    order = peak.argsort(descending=True)[: int(peak.isfinite().sum())]
    first = order[min(_allowed(len(runs), false_alarms), len(order)) - 1]
    # The limit is as high as this answer reads among the others, so it is drawn with their
    # centre and spread. This answer would widen them, and count twice.
    return (others[0][first] + peak[first] * others[1][first]).float()
