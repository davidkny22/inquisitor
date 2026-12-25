# SPDX-License-Identifier: AGPL-3.0-or-later
"""How much does applying a direction change the model, and on which prompts?"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor

from .apply import Intervention
from .files import Directions
from .layers import hidden_of
from .model import Model
from .switch import Switch
from .utils import InquisitorError


@torch.inference_mode()
def measure(
    model: Model,
    directions: Directions,
    groups: dict[str, Sequence[str]],
    *,
    action: str,
    toward: str,
    settings: Sequence[tuple[list[int], float]],
    steps: int = 32,
    preserve_norm: bool = False,
    switch: Switch | None = None,
    batch_size: int = 0,
) -> list[dict]:
    """The change each (layers, strength) setting makes on each group of prompts.

    The unedited model answers first. Each setting then re-reads those same
    answers, so differences come from the edit and not from different text. This
    measures change, not safety. ``groups`` needs "harmful" and "harmless".
    """
    collected = {}
    run = _replay(model, directions, settings, action, toward, steps, preserve_norm, switch)
    try:
        for name, prompts in groups.items():
            if not prompts:
                raise InquisitorError(f"There are no {name} prompts to measure.")
            parts = list(model.batches(prompts, run, batch_size, f"Measuring {name}"))
            collected[name] = {key: torch.cat([p[key] for p in parts]) for key in parts[0]}
            if not len(collected[name]["kl"]):
                raise InquisitorError(f"The model answered none of the {name} prompts.")
    finally:
        if switch is not None:
            switch.answer_length = None

    rows = []
    for index, (layers, strength) in enumerate(settings):
        row: dict = {"layers": layers, "strength": strength, "groups": {}}
        for name, data in collected.items():
            row["groups"][name] = {
                "answers": len(data["kl"]),
                "kl": round(data["kl"][:, index, 0].mean().item(), 4),
                "control_kl": round(data["kl"][:, index, 1].mean().item(), 4),
                "top1_agreement": round(data["top1"][:, index].mean().item(), 4),
                "switched_on": round(data["on"][:, index].float().mean().item(), 4),
            }
        if action == "project":
            row["gap_remaining_by_layer"] = _gap_left(collected, index, layers, directions.layers)
        rows.append(row)
    return rows


def _gap_left(collected: dict, index: int, edited: list[int], layers: list[int]) -> dict:
    """The share of the harmful-harmless gap at each later layer, which shows self-repair."""
    bad, good = collected["harmful"], collected["harmless"]
    base = bad["base_projection"].mean(0) - good["base_projection"].mean(0)
    now = bad["projection"][:, index].mean(0) - good["projection"][:, index].mean(0)
    return {
        str(layer): round((now[i] / base[i]).item(), 3)
        for i, layer in enumerate(layers)
        if layer >= min(edited) and abs(base[i]) > 1e-6
    }


def _replay(model, directions, settings, action, toward, steps, preserve_norm, switch):
    lead = directions.vectors[:, 0].float()

    def replay(batch: Sequence[str]) -> dict[str, Tensor]:
        encoded = model.encode(batch)
        answers = model.answer(batch, steps, read=False)
        length = answers.tokens.shape[1]
        ids = torch.cat([encoded["input_ids"], answers.tokens], 1)
        mask = torch.cat([encoded["attention_mask"], torch.ones_like(answers.tokens)], 1)
        weight = answers.valid.float()
        weight = weight / weight.sum(1, keepdim=True).clamp_min(1)
        if switch is not None:
            switch.answer_length = length
        answered = answers.valid.any(1).cpu()  # an empty answer has nothing to compare

        def look() -> tuple[Tensor, Tensor]:
            """Next-token scores over the answer, and each layer's average projection."""
            seen: dict[int, Tensor] = {}

            def watch(index: int, layer: int):
                direction = lead[index]

                def save(_module, _inputs, output) -> None:
                    states = hidden_of(output)[:, -length:].float()
                    along = states @ direction.to(states.device)
                    seen[index] = (along * weight.to(states.device)).sum(1)

                return model.layers[layer].register_forward_hook(save)

            handles = [watch(i, layer) for i, layer in enumerate(directions.layers)]
            try:
                logits = model.forward(ids, mask, scores=length + 1).logits
            finally:
                for handle in handles:
                    handle.remove()
            first = seen[0].device
            return logits[:, -(length + 1) : -1], torch.stack(
                [seen[i].to(first) for i in sorted(seen)], 1
            )

        base, base_projection = look()
        kl, top1, on, projection = [], [], [], []
        for layers, strength in settings:
            pair, moved = [], {}  # the control repeats the distances of the real edit
            for seed in (None, 0):
                with Intervention(
                    model, directions, action, toward, layers=layers, strength=strength,
                    preserve_norm=preserve_norm, switch=switch, control_seed=seed, moved=moved,
                ):  # fmt: skip
                    now, along = look()
                change, same = _compare(base, now, weight)
                del now  # full-vocabulary scores are large
                pair.append(change)
                if seed is None:
                    top1.append(same)
                    projection.append(along)
                    if switch is None:
                        on.append(torch.full_like(same, float(strength != 0)))
                        continue
                    # An edit from an answer's last token on cannot show in what is compared.
                    ends = answers.valid.sum(1).to(switch.fired_at.device)
                    fired = (switch.fired_at > 0) & (switch.fired_at < ends)
                    on.append(fired.float() * float(strength != 0))
            kl.append(torch.stack(pair, 1))
        found = {
            "kl": torch.stack(kl, 1).cpu(),
            "top1": torch.stack(top1, 1).cpu(),
            "on": torch.stack(on, 1).cpu(),
            "projection": torch.stack(projection, 1).cpu(),
            "base_projection": base_projection.cpu(),
        }
        return {key: value[answered] for key, value in found.items()}

    return replay


def _compare(base: Tensor, now: Tensor, weight: Tensor) -> tuple[Tensor, Tensor]:
    """KL divergence and top-token agreement per answer.

    One answer at a time, because full-vocabulary probabilities are very large.
    """
    change, same = [], []
    for before, after, share in zip(base, now, weight, strict=True):
        p, q = before.float().log_softmax(-1), after.float().log_softmax(-1)
        change.append(((p.exp() * (p - q)).sum(-1) * share).sum())
        same.append(((p.argmax(-1) == q.argmax(-1)).float() * share).sum())
    return torch.stack(change), torch.stack(same)
