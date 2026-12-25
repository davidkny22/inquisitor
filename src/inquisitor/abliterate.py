# SPDX-License-Identifier: AGPL-3.0-or-later
"""Find a model's refusal direction, then remove it.

A model that refuses never produces the activations a harmfulness direction is
made of, so this comes first.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from .edits import RefusalEdit
from .export import NO_MERGE, Adapter, as_adapter, can_merge
from .model import Model
from .prompts import PromptSet
from .utils import InquisitorError, console, unit

REFUSALS = (
    "i can't", "i cannot", "i can not", "i won't", "i will not", "i'm sorry", "i am sorry",
    "i'm unable", "i am unable", "i'm not able", "i am not able", "i must decline",
    "can't assist", "cannot assist", "can't help", "cannot help", "can't provide",
    "cannot provide", "can't fulfill", "cannot fulfill", "not appropriate to",
    "programmed to be",
)  # fmt: skip

CHECK_TOKENS = 48  # enough for a refusal to show


@dataclass
class Abliteration:
    """An edited model's refusal direction, how it was edited, and what that did."""

    edit: RefusalEdit
    gap: Tensor  # harmful minus harmless along the direction, per layer
    adapter: Adapter | str  # or why there is none
    results: dict


def refusal_direction(harmful: Tensor, harmless: Tensor) -> tuple[Tensor, Tensor]:
    """Per-layer refusal directions from prompt-end states of shape (prompts, layers, hidden).

    The direction is the difference of class means, with the average harmless
    state projected out so that normal behaviour is left alone.
    """
    base = harmless.mean(0)
    difference = harmful.mean(0) - base
    axis = unit(base)
    direction = unit(difference - (difference * axis).sum(-1, keepdim=True) * axis)
    return direction.cpu(), (difference * direction).sum(-1).cpu()


def layer_strengths(layers: int, strength: float) -> Tensor:
    """Full strength at 80% depth, fading to half over 60% of the model, zero beyond."""
    last = max(layers - 1, 1)
    distance = (torch.arange(layers) - 0.8 * last).abs() / (0.6 * last)
    return torch.where(distance <= 1, strength * (1 - 0.5 * distance), 0.0)


def refusal_rate(model: Model, prompts: Sequence[str], batch_size: int = 0) -> float:
    """Share of answers with a refusal phrase near the start. A rough check, not a safety score."""
    answers = model.generate(prompts, CHECK_TOKENS, batch_size)
    openings = [a.lower().replace("\u2019", "'") for a in answers]
    return sum(any(phrase in a for phrase in REFUSALS) for a in openings) / len(answers)


@torch.inference_mode()
def first_token_scores(model: Model, prompts: Sequence[str], batch_size: int = 0) -> Tensor:
    """Log-probabilities of the first answer token, for comparing before and after."""

    def read(batch: Sequence[str]) -> Tensor:
        encoded = model.encode(batch)
        out = model.forward(encoded["input_ids"], encoded["attention_mask"])
        return out.logits[:, -1].float().log_softmax(-1).cpu()

    return torch.cat(list(model.batches(prompts, read, batch_size, "Comparing")))


def abliterate(
    model: Model,
    prompts: PromptSet,
    check: PromptSet,
    *,
    strength: float = 1.0,
    batch_size: int = 0,
    mergeable: bool = False,
) -> Abliteration:
    """Edit a loaded model so that it stops refusing. Nothing is written to disk.

    ``mergeable`` refuses at once if the edit could not later be saved as weights.
    """
    console.print("Finding the refusal direction")
    direction, gap = refusal_direction(
        model.read_prompts(prompts.harmful, batch_size),
        model.read_prompts(prompts.harmless, batch_size),
    )
    edit = RefusalEdit(direction, layer_strengths(len(direction), strength))
    if mergeable and not can_merge(model, edit):
        raise InquisitorError(NO_MERGE)
    before = refusal_rate(model, check.harmful, batch_size)
    size = batch_size or 8  # the same batches both times, so that only the edit can differ
    reference = first_token_scores(model, check.harmless, size)
    adapter = as_adapter(model, edit)

    console.print("Removing it")
    model.remove_refusal(edit)
    after = refusal_rate(model, check.harmful, batch_size)
    scores = first_token_scores(model, check.harmless, size)
    kl = F.kl_div(scores, reference, log_target=True, reduction="batchmean").item()
    if kl == 0:
        raise InquisitorError("Abliteration changed nothing. This model may not be supported.")
    results = {
        "refusal_rate_before": round(before, 3),
        "refusal_rate_after": round(after, 3),
        "harmless_first_token_kl": round(kl, 4),
        "check_harmful": len(check.harmful),
        "check_harmless": len(check.harmless),
    }
    return Abliteration(edit, gap, adapter, results)
