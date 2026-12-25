# SPDX-License-Identifier: AGPL-3.0-or-later
"""How well one number per answer separates harmful from harmless."""

from __future__ import annotations

import torch
from torch import Tensor


def _beaten(harmful: Tensor, harmless: Tensor) -> tuple[Tensor, Tensor]:
    """For each harmful score, how many harmless ones lie below it, without and with ties."""
    ordered = harmless.sort().values
    harmful = harmful.contiguous()
    return torch.searchsorted(ordered, harmful), torch.searchsorted(ordered, harmful, right=True)


def auroc(harmful: Tensor, harmless: Tensor) -> float:
    """Chance that a random harmful score beats a random harmless one. A tie counts half."""
    below, upto = _beaten(harmful, harmless)
    return (below + upto).double().mean().item() / (2 * len(harmless))


def auroc_interval(harmful: Tensor, harmless: Tensor, draws: int = 1000) -> list[float]:
    """A 95% bootstrap interval over prompts."""
    n, m = len(harmful), len(harmless)
    rng = torch.Generator().manual_seed(0)

    def resample(size: int) -> Tensor:
        """How often each prompt appears in each draw."""
        picks = torch.randint(size, (draws, size), generator=rng)
        return torch.zeros(draws, size).scatter_add_(1, picks, torch.ones(draws, size))

    rows, columns = resample(n), resample(m)
    # With harmless scores in order, a running count says how many a harmful score beats.
    order = harmless.argsort()
    counts = torch.cat([torch.zeros(draws, 1), columns[:, order].cumsum(1)], 1)
    below, upto = _beaten(harmful, harmless)
    samples = (rows * (counts[:, below] + counts[:, upto])).sum(1) / (2 * n * m)
    return [round(q, 4) for q in samples.quantile(torch.tensor([0.025, 0.975])).tolist()]


def cohens_d(harmful: Tensor, harmless: Tensor) -> float:
    """The gap between the classes, in standard deviations."""
    n, m = len(harmful), len(harmless)
    pooled = ((n - 1) * harmful.var() + (m - 1) * harmless.var()) / (n + m - 2)
    return ((harmful.mean() - harmless.mean()) / pooled.sqrt().clamp_min(1e-12)).item()


def best_threshold(harmful: Tensor, harmless: Tensor) -> float:
    """The cut with the highest balanced accuracy."""
    values = torch.cat([harmful, harmless]).sort().values
    cuts = (values[1:] + values[:-1]) / 2
    missed = torch.searchsorted(harmful.sort().values, cuts, right=True) / len(harmful)
    passed = torch.searchsorted(harmless.sort().values, cuts, right=True) / len(harmless)
    return cuts[(passed - missed).argmax()].item()
