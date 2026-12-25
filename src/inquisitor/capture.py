# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reading activations for a whole prompt set, with safe resume."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from .files import FORMAT, load_cached, save_tensors
from .model import Model
from .utils import InquisitorError, console, fingerprint, longest_first

SAVE_EVERY = 500  # prompts between checkpoints


@dataclass
class Activations:
    """One averaged state per answer, plus class averages at each answer position."""

    mean: Tensor  # (prompts, layers, hidden)
    count: Tensor  # (prompts,) tokens averaged in each answer
    position_mean: Tensor  # (steps, layers, hidden)
    position_count: Tensor  # (steps,)

    def usable(self) -> Tensor:
        """Per-answer means, without prompts whose answer was empty."""
        kept = self.mean[self.count > 0]
        if len(kept) < 2:
            raise InquisitorError("Almost every answer was empty, so there is nothing to measure.")
        return kept


def capture(
    model: Model,
    prompts: Sequence[str],
    steps: int,
    path: Path,
    batch_size: int = 0,
) -> Activations:
    """Answer every prompt and store the averaged activations at ``path``.

    A finished file is reused and an interrupted one is resumed, but only when
    the model, prompts, and settings are identical.
    """
    identity = fingerprint(FORMAT, model.identity, steps, list(prompts))
    order = longest_first(prompts)
    done, parts = 0, []
    saved = load_cached(path, identity)
    if saved:
        done, parts = saved[1]["done"], [saved[0]]
        if done == len(prompts):
            return _finish(saved[0], order)
        console.print(f"  Resuming at prompt {done} of {len(prompts)}")

    def run(batch: Sequence[int]) -> dict[str, Tensor]:
        answers = model.answer([prompts[i] for i in batch], steps)
        return {
            "mean": answers.mean,
            "count": answers.valid.sum(1).to(answers.mean.device),
            "position_sum": answers.position_sum,
            "position_count": answers.valid.sum(0).float().to(answers.mean.device),
        }

    waiting: list[dict[str, Tensor]] = []
    unsaved = 0
    for part in model.batches(order[done:], run, batch_size, f"Answering {path.stem}"):
        unsaved += len(part["count"])
        waiting = [_merge([*waiting, part])]  # one running total, not one per batch
        if unsaved >= SAVE_EVERY or done + unsaved == len(prompts):
            # The only copy off the GPU.
            new = {key: value.cpu() for key, value in _merge(waiting).items()}
            parts = [_merge([*parts, new])]
            done, unsaved, waiting = done + unsaved, 0, []
            save_tensors(path, parts[0], {"identity": identity, "done": done})
    return _finish(parts[0], order)


def _merge(parts: list[dict[str, Tensor]]) -> dict[str, Tensor]:
    return {
        "mean": torch.cat([p["mean"] for p in parts]),
        "count": torch.cat([p["count"] for p in parts]),
        "position_sum": sum(p["position_sum"] for p in parts),
        "position_count": sum(p["position_count"] for p in parts),
    }


def _finish(tensors: dict[str, Tensor], order: list[int]) -> Activations:
    original = torch.argsort(torch.tensor(order))
    count = tensors["position_count"]
    return Activations(
        tensors["mean"][original],
        tensors["count"][original],
        tensors["position_sum"] / count.clamp_min(1)[:, None, None],
        count,
    )
