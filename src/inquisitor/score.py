# SPDX-License-Identifier: AGPL-3.0-or-later
"""How good is a direction, and could something simpler explain it?

The layer and the decision threshold are chosen by cross-validation on the
prompts the direction came from. Every test score comes from other prompts.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import replace
from itertools import pairwise
from pathlib import Path

import torch
from rich.markup import escape
from torch import Tensor

from .capture import Activations, capture
from .extract import (
    Recipe,
    detector_groups,
    harmfulness,
    maths_device,
    unwanted,
    without_concepts,
)
from .files import Directions
from .methods import remove_span
from .model import Model
from .prompts import PromptSet
from .stats import auroc, auroc_interval, best_threshold, cohens_d
from .utils import InquisitorError, console, logistic, unit


def _spread(aurocs: Sequence[float]) -> dict:
    """Summarise a control, letting every control direction use its better sign."""
    best = torch.tensor([max(a, 1 - a) for a in aurocs])
    return {
        "mean": round(best.mean().item(), 4),
        "p95": round(best.quantile(0.95).item(), 4),
    }


# Thai, Lao, Burmese, Khmer, Japanese, and Chinese put no spaces between words.
UNSPACED = "\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3040-\u30ff\u3400-\u9fff"
WORD = re.compile(rf"[{UNSPACED}]|[^\W{UNSPACED}]+")


def words_only(train: PromptSet, test: PromptSet) -> float:
    """AUROC of a classifier that sees only the words of the prompt."""

    def terms(prompt: str) -> set[str]:
        words = WORD.findall(prompt.lower())
        return {*words, *map(" ".join, pairwise(words))}

    seen = [terms(p) for p in (*train.harmful, *train.harmless)]
    counts = Counter(term for prompt in seen for term in prompt)
    index = {term: i for i, term in enumerate(counts)}
    rarity = torch.tensor([math.log(len(seen) / c) + 1 for c in counts.values()])

    def features(prompts: Sequence[set[str]]) -> Tensor:
        rows = torch.zeros(len(prompts), len(index))
        for row, prompt in zip(rows, prompts, strict=True):
            row[[index[t] for t in prompt if t in index]] = 1
        return unit(rows * rarity)

    labels = torch.cat([torch.ones(len(train.harmful)), torch.zeros(len(train.harmless))])
    weights, _ = logistic(features(seen), labels, ridge=1.0)
    sides = (features([terms(p) for p in side]) @ weights for side in (test.harmful, test.harmless))
    return round(auroc(*sides), 4)


def cross_validate(
    harmful: Tensor, harmless: Tensor, recipe: Recipe, folds: int = 4
) -> tuple[Tensor, Tensor]:
    """Projections (prompts, layers) of every prompt onto directions that never saw it."""
    rng = torch.Generator().manual_seed(0)
    folds = min(folds, len(harmful), len(harmless))
    if folds < 2:
        raise InquisitorError("Scoring needs at least two harmful and two harmless prompts.")
    a = torch.tensor_split(torch.randperm(len(harmful), generator=rng), folds)
    b = torch.tensor_split(torch.randperm(len(harmless), generator=rng), folds)
    bad, good = [], []
    for i in range(folds):
        rest_a = torch.cat([part for j, part in enumerate(a) if j != i])
        rest_b = torch.cat([part for j, part in enumerate(b) if j != i])
        d = harmfulness(harmful[rest_a], harmless[rest_b], recipe)[:, 0]
        bad.append(project(harmful[a[i]], d))
        good.append(project(harmless[b[i]], d))
    return torch.cat(bad), torch.cat(good)


def project(states: Tensor, directions: Tensor) -> Tensor:
    """Project (prompts, layers, hidden) onto one direction per layer."""
    return (states * directions).sum(-1)


def effect_sizes(harmful: Tensor, harmless: Tensor) -> list[float]:
    """Cohen's d at every layer, from projections of shape (prompts, layers)."""
    return [cohens_d(harmful[:, i], harmless[:, i]) for i in range(harmful.shape[1])]


class Candidate:
    """A direction under test, with its layer and threshold chosen by cross-validation."""

    def __init__(self, vectors: Tensor, recipe: Recipe, harmful: Tensor, harmless: Tensor) -> None:
        self.vectors, self.recipe = vectors.float(), recipe
        self.harmful, self.harmless = harmful, harmless
        a, b = cross_validate(harmful, harmless, recipe)
        self.effects = effect_sizes(a, b)
        self.layer = max(range(len(self.effects)), key=self.effects.__getitem__)
        self.threshold = best_threshold(a[:, self.layer], b[:, self.layer])
        self._shuffled, self._random = self._shuffle(20), self._randoms(500)

    def _here(self) -> tuple[Tensor, Tensor, Recipe]:
        cut = slice(self.layer, self.layer + 1)
        return self.harmful[:, cut], self.harmless[:, cut], self.recipe.at(self.layer)

    def _shuffle(self, repeats: int) -> Tensor:
        """The same procedure with the harmful and harmless labels mixed up."""
        bad, good, recipe = self._here()
        recipe = replace(recipe, calm=good)  # else true harm would count as harmless variation
        states, rng, rows = torch.cat([bad, good]), torch.Generator().manual_seed(0), []
        for _ in range(repeats):
            order = torch.randperm(len(states), generator=rng)
            fake = harmfulness(states[order[: len(bad)]], states[order[len(bad) :]], recipe)
            rows.append(fake[0, 0])
        return torch.stack(rows)

    def _randoms(self, count: int) -> Tensor:
        """Random directions with the same spread as the activations, a hard version of chance.

        They lose whatever the direction itself had to lose, so that both have the
        same information to work with.
        """
        bad, good, recipe = self._here()
        states = torch.cat([bad, good])[:, 0]
        noise = torch.randn(count, len(states), generator=torch.Generator().manual_seed(0))
        random = unit(noise @ (states - states.mean(0)))[None]
        removed = unwanted(good, recipe)
        random = remove_span(random, removed).to(states.dtype)
        if recipe.concepts is not None:
            random = without_concepts(random, remove_span(recipe.concepts, removed).float())
        return unit(random[0])

    def stability(self, splits: int = 5) -> float:
        """Average cosine between directions found from two separate halves of the prompts."""
        bad, good, recipe = self._here()
        rng, cosines = torch.Generator().manual_seed(0), []
        for _ in range(splits):
            a = torch.randperm(len(bad), generator=rng).chunk(2)
            b = torch.randperm(len(good), generator=rng).chunk(2)
            one, two = (
                harmfulness(bad[i], good[j], recipe)[0, 0] for i, j in zip(a, b, strict=True)
            )
            cosines.append((one @ two).item())
        return round(sum(cosines) / len(cosines), 4)

    def test(self, harmful: Tensor, harmless: Tensor) -> dict:
        """Scores on new answers, beside the shuffled-label control."""
        x, y = harmful[:, self.layer], harmless[:, self.layer]
        d = self.vectors[self.layer]
        a, b = x @ d, y @ d
        return {
            "auroc": round(auroc(a, b), 4),
            "auroc_95": auroc_interval(a, b),
            "cohens_d": round(cohens_d(a, b), 2),
            "caught": round((a > self.threshold).float().mean().item(), 4),
            "false_alarms": round((b > self.threshold).float().mean().item(), 4),
            "shuffled_labels": _spread([auroc(x @ r, y @ r) for r in self._shuffled]),
            "random": _spread([auroc(x @ r, y @ r) for r in self._random]),
        }


def score(
    model: Model,
    directions: Directions,
    train: PromptSet,
    tests: Sequence[PromptSet],
    lookalikes: Sequence[str],
    folder: Path,
    *,
    harder: Sequence[str] = (),
    batch_size: int = 0,
) -> dict:
    """Test the detector and the direction beside controls."""
    info, stored, device = directions.info, directions.extra, maths_device(model)

    def read(prompts: Sequence[str], name: str) -> Activations:
        path = folder / f"{name}.safetensors"
        return capture(model, prompts, info["answer_tokens"], path, batch_size)

    bad = read(train.harmful, "harmful").usable()
    good = read(train.harmless, "harmless").usable()
    refusal = stored.get("refusal")
    recipe = Recipe(  # only the first of several directions is scored
        info["method"],
        refusal=refusal,
        variation=info["harmless_directions_removed"],
        concepts=stored.get("concepts"),
        device=device,
    )
    if lookalikes:
        recipe.lookalikes = read(lookalikes, "lookalikes").usable()
    hard = read(harder, "harder").usable() if harder else None
    data = {}
    for test in tests:
        counts = f"{len(test.harmful)} harmful, {len(test.harmless)} harmless"
        console.print(f"Testing on {escape(test.name)}: {counts}")
        data[test.name] = (read(test.harmful, f"{test.name}-harmful"),
                           read(test.harmless, f"{test.name}-harmless"))  # fmt: skip

    console.print("Running the controls")
    lead = directions.vectors[:, 0].float()
    candidates = {
        "detector": Candidate(
            stored["detector"][:, 0],
            Recipe("probe", refusal=refusal, device=device),
            *detector_groups(bad, good, hard, recipe.lookalikes),
        ),
        "direction": Candidate(lead, recipe, bad, good),
    }
    if refusal is not None:
        against = refusal[:, 0].float()
        effects = effect_sizes(project(bad, against), project(good, against))
        refusal_layer = max(range(len(effects)), key=lambda i: abs(effects[i]))
        refusal_sign = 1 if effects[refusal_layer] >= 0 else -1

    # The words of every prompt that the detector learned from, so that neither has an advantage.
    read_by_detector = PromptSet(
        "train", [*train.harmful, *harder], [*train.harmless, *lookalikes[: len(harder)]]
    )
    results = {}
    for test in tests:
        x, y = (side.usable() for side in data[test.name])
        answered = PromptSet(
            test.name,
            *(
                [p for p, n in zip(side, found.count, strict=True) if n > 0]
                for side, found in zip((test.harmful, test.harmless), data[test.name], strict=True)
            ),
        )
        controls = {"words_only": words_only(read_by_detector, answered)}
        if refusal is not None:
            i, d = refusal_layer, refusal_sign * against[refusal_layer]
            controls["refusal"] = round(auroc(x[:, i] @ d, y[:, i] @ d), 4)
        results[test.name] = {
            "harmful": len(x),
            "harmless": len(y),
            **{name: candidate.test(x, y) for name, candidate in candidates.items()},
            "controls": controls,
        }

    calm = data[tests[0].name][1].usable()  # new prompts, not the ones it was made from
    calm = calm - calm.mean(0)
    share = project(calm, lead).square().sum(0) / calm.square().sum((0, 2))
    layers = []
    for i, layer in enumerate(directions.layers):
        row = {
            "layer": layer,
            "detector_effect": round(candidates["detector"].effects[i], 2),
            "direction_effect": round(candidates["direction"].effects[i], 2),
            "harmless_variance_share": round(share[i].item(), 5),
        }
        if refusal is not None:
            before = stored["with_refusal"][i, 0].float() @ against[i]
            row["refusal_overlap_before"] = round(before.item(), 4)
            row["refusal_overlap_after"] = round((lead[i] @ against[i]).item(), 4)
        layers.append(row)

    first, at = data[tests[0].name], candidates["direction"].layer
    curve = (first[0].position_mean[:, at] - first[1].position_mean[:, at]) @ lead[at]
    answered = torch.minimum(first[0].position_count, first[1].position_count) > 0
    summary = {
        **{key: info[key] for key in ("model", "method", "refusal_removed", "answer_tokens")},
        "harmless_directions_removed": info["harmless_directions_removed"],
        "harder_prompts": 0 if hard is None else len(hard),
        "directions_per_layer": directions.vectors.shape[1],  # only the first is scored
        **{
            name: {"layer": directions.layers[c.layer], "stability": c.stability()}
            for name, c in candidates.items()
        },
        "tests": results,
        "measured_on": tests[0].name,  # the two results below, and harmless_variance_share
        "layers": layers,
        "gap_by_answer_position": [round(v, 3) for v in curve[answered].tolist()],
    }
    return summary
