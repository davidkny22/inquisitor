# SPDX-License-Identifier: AGPL-3.0-or-later
"""Find the harmfulness direction, and separate it from refusal and from harmless activity."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, replace
from importlib.resources import files as package_files
from pathlib import Path

import torch
from torch import Tensor

from .capture import Activations, capture
from .files import Directions
from .methods import (
    check_method,
    find,
    main_variation,
    project_away,
    remove_span,
    variation_limit,
)
from .model import Model
from .prompts import PromptSet
from .utils import InquisitorError, console, unit


@dataclass
class Recipe:
    """How to turn activations into directions, so every check can repeat it exactly.

    Tensors are per layer: ``refusal`` (layers, 1, hidden), ``lookalikes``
    (prompts, layers, hidden), and ``concepts`` (layers, concepts, hidden).
    """

    method: str = "mean_diff"
    k: int = 1
    refusal: Tensor | None = None
    lookalikes: Tensor | None = None
    variation: int = 0  # how many directions of harmless activity to remove
    concepts: Tensor | None = None
    calm: Tensor | None = None  # harmless states for the variation, if not the harmless group
    device: str | torch.device = "cpu"  # where to compute

    def at(self, layer: int) -> Recipe:
        """The same recipe for a single layer."""

        def cut(x: Tensor | None, dim: int) -> Tensor | None:
            return None if x is None else x.narrow(dim, layer, 1)

        return replace(
            self,
            refusal=cut(self.refusal, 0),
            lookalikes=cut(self.lookalikes, 1),
            concepts=cut(self.concepts, 0),
            calm=cut(self.calm, 1),
        )


def harmfulness(harmful: Tensor, harmless: Tensor, recipe: Recipe) -> Tensor:
    """Directions (layers, k, hidden) from per-answer states (prompts, layers, hidden).

    What the method finds has everything in ``unwanted`` projected out of it.
    """
    removed = unwanted(harmless, recipe)
    found = project_away(find(recipe.method, harmful, harmless, recipe.k, recipe.device), removed)
    if recipe.concepts is not None:
        # Taken from what is left of the concepts, so that nothing removed can come back.
        concepts = remove_span(recipe.concepts, removed).float()
        found = project_away(clean_concepts(found, concepts), removed)
    toward = (found * (harmful.mean(0) - harmless.mean(0))[:, None]).sum(-1, keepdim=True)
    return found * torch.where(toward < 0, -1.0, 1.0)  # still pointing toward harmful


def unwanted(harmless: Tensor, recipe: Recipe) -> Tensor:
    """What a harmfulness direction must not contain, as (layers, m, hidden):

    - the average harmless state, so normal answers are left where they are;
    - the main ways harmless answers vary, including answers to prompts that
      only look harmful, so the direction keeps what is specific to harm;
    - refusal.
    """
    parts = [unit(harmless.mean(0))[:, None]]
    if recipe.variation:
        plain = harmless if recipe.calm is None else recipe.calm
        calm = plain if recipe.lookalikes is None else torch.cat([plain, recipe.lookalikes])
        parts.append(main_variation(calm - plain.mean(0), recipe.variation, recipe.device))
    if recipe.refusal is not None:
        parts.append(recipe.refusal)
    return torch.cat(parts, 1)


def without_concepts(vectors: Tensor, concepts: Tensor, ridge: float = 0.1) -> Tensor:
    """Regress topic and style directions (layers, concepts, hidden) out of vectors."""
    atoms = unit(concepts.float())
    gram = atoms @ atoms.mT + ridge * torch.eye(atoms.shape[1])
    return vectors - torch.linalg.solve(gram, atoms @ vectors.mT).mT @ atoms


def clean_concepts(vectors: Tensor, concepts: Tensor, ridge: float = 0.1) -> Tensor:
    """Directions without their topic and style parts."""
    left = without_concepts(vectors, concepts, ridge)
    # A pure concept keeps ridge / (1 + ridge). With several directions, so may a mix of them.
    if (torch.linalg.svdvals(left) < 2 * ridge).any():
        raise InquisitorError(
            "A direction is almost entirely topic or style. Extract without --clean-concepts."
        )
    return unit(left)


def concept_sets() -> dict[str, dict[str, list[str]]]:
    """The built-in topics and styles, each with prompts that have it and prompts that do not."""
    return json.loads(package_files("inquisitor").joinpath("data/concepts.json").read_text("utf-8"))


def concept_prompts() -> list[str]:
    sides = ("positive", "negative")
    return [p for entry in concept_sets().values() for side in sides for p in entry[side]]


def concept_directions(model: Model, steps: int, folder: Path, batch_size: int) -> Tensor:
    """One direction per built-in topic or style, as (layers, concepts, hidden)."""
    sets, prompts = concept_sets(), concept_prompts()
    found = capture(model, prompts, steps, folder / "concepts.safetensors", batch_size)
    answered = found.count > 0

    def average(where: slice) -> Tensor:
        if not answered[where].any():
            raise InquisitorError("The model answered none of a concept's prompts.")
        return found.mean[where][answered[where]].mean(0)

    rows, start = [], 0
    for entry in sets.values():
        middle = start + len(entry["positive"])
        end = middle + len(entry["negative"])
        rows.append(average(slice(start, middle)) - average(slice(middle, end)))
        start = end
    return torch.stack(rows, 1)


def detector_groups(
    harmful: Tensor, harmless: Tensor, harder: Tensor | None, lookalikes: Tensor | None
) -> tuple[Tensor, Tensor]:
    """The two groups that the detector learns to tell apart.

    Harder prompts come in as many of each kind. If one kind had more, their
    style would give away the answer.
    """
    if harder is None or lookalikes is None:
        return harmful, harmless
    count = min(len(harder), len(lookalikes))
    return torch.cat([harmful, harder[:count]]), torch.cat([harmless, lookalikes[:count]])


def extract(
    model: Model,
    prompts: PromptSet,
    lookalikes: Sequence[str],
    refusal: Directions | None,
    folder: Path,
    *,
    harder: Sequence[str] = (),
    method: str = "mean_diff",
    k: int = 1,
    variation: int = 32,
    steps: int = 64,
    use_concepts: bool = False,
    batch_size: int = 0,
) -> Directions:
    """Answer the prompts and find the directions. ``folder`` keeps the activations for reuse.

    The result holds two directions. ``directions`` is for applying: it is the one
    that moves the model. ``detector`` is a trained probe, for reading: it tells
    harmful from harmless answers best, but moves the model less. It alone also
    learns from ``harder`` harmful prompts, set against the lookalikes.
    """
    check_method(method, k)
    if harder and not lookalikes:
        raise InquisitorError("Harder harmful prompts need lookalikes to set against them.")
    lookalikes = lookalikes if variation or harder else ()
    count = sum(map(len, (prompts.harmful, prompts.harmless, lookalikes, harder)))
    console.print(f"Answering {count} prompts")

    def read(prompts: Sequence[str], name: str) -> Activations:
        return capture(model, prompts, steps, folder / f"{name}.safetensors", batch_size)

    bad, good = read(prompts.harmful, "harmful"), read(prompts.harmless, "harmless")
    x, y = bad.usable(), good.usable()
    removed = refusal.vectors.float() if refusal else None
    device = maths_device(model)
    recipe = Recipe(method, k, removed, variation=variation, device=device)
    if lookalikes:
        recipe.lookalikes = read(lookalikes, "lookalikes").usable()
    hard = read(harder, "harder").usable() if harder else None
    if use_concepts:
        recipe.concepts = concept_directions(model, steps, folder, batch_size)

    vectors = harmfulness(x, y, recipe)
    groups = detector_groups(x, y, hard, recipe.lookalikes)
    extra = {
        "detector": harmfulness(*groups, Recipe("probe", refusal=removed, device=device)),
        "with_refusal": harmfulness(x, y, replace(recipe, refusal=None)),
        "harmful_mean": x.mean(0),
        "harmless_mean": y.mean(0),
        **windows(bad, good, removed),
    }
    if removed is not None:
        extra["refusal"] = removed
    if recipe.concepts is not None:
        extra["concepts"] = recipe.concepts
    # Averages use up one of the ways in which the plain harmless answers can vary.
    ways = len(y) - 1 if recipe.lookalikes is None else len(y) + len(recipe.lookalikes) - 1
    info = {
        "kind": "harmfulness",
        "model": model.name,
        "quantization": model.quantization,
        "dtype": model.precision,
        "system_prompt": model.system_prompt,
        "method": method,
        "k": k,
        "answer_tokens": steps,
        "harmful_prompts": len(x),
        "harmless_prompts": len(y),
        "lookalike_prompts": 0 if recipe.lookalikes is None else len(recipe.lookalikes),
        "harder_prompts": 0 if hard is None else len(hard),
        "harmless_directions_removed": min(variation, variation_limit(x.shape[-1]), ways),
        "refusal_removed": refusal is not None,
        "concepts_removed": use_concepts,
    }
    if isinstance(model.version, str):
        info["model_commit"] = model.version
    gap = ((x.mean(0) - y.mean(0)) * vectors[:, 0]).sum(-1)
    return Directions(vectors, list(range(len(vectors))), gap, extra, info)


def maths_device(model: Model) -> torch.device:
    """The model's own GPU if it is an NVIDIA one. Apple GPUs lack some of the operations."""
    return model.device if model.device.type == "cuda" else torch.device("cpu")


def windows(bad: Activations, good: Activations, refusal: Tensor | None) -> dict[str, Tensor]:
    """Directions from the first and last quarter of the answer, and at every position."""
    steps = len(bad.position_count)
    both = torch.minimum(bad.position_count, good.position_count)
    filled = int((both > 0).sum())
    quarter = max(1, filled // 4)

    def average(a: Activations, where: slice) -> Tensor:
        weight = a.position_count[where, None, None]
        return (a.position_mean[where] * weight).sum(0) / weight.sum()

    def direction(where: slice) -> Tensor:
        normal = average(good, where)
        removed = unit(normal)[:, None]
        if refusal is not None:
            removed = torch.cat([removed, refusal], 1)
        return project_away((average(bad, where) - normal)[:, None], removed)

    positions = [direction(slice(i, i + 1))[:, 0] for i in range(filled)]
    blank = [torch.zeros_like(positions[0])] * (steps - filled)
    return {
        "early": direction(slice(0, quarter)),
        "late": direction(slice(filled - quarter, filled)),
        "by_position": torch.stack([*positions, *blank], 1),
    }
