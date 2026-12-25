# SPDX-License-Identifier: AGPL-3.0-or-later
"""Ways to turn two groups of activations into a direction.

Every method takes harmful and harmless states of shape (prompts, hidden) and
returns (k, hidden), pointing from harmless toward harmful. Add one with
``@register("name")``.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor

from .utils import InquisitorError, logistic, unit

Device = str | torch.device
METHODS: dict[str, Callable[..., Tensor]] = {}


def register(name: str) -> Callable:
    def add(function: Callable) -> Callable:
        METHODS[name] = function
        return function

    return add


@register("mean_diff")
def mean_diff(harmful: Tensor, harmless: Tensor, k: int = 1) -> Tensor:
    """The difference between the two averages."""
    return unit(harmful.mean(0) - harmless.mean(0))[None]


@register("probe")
def probe(harmful: Tensor, harmless: Tensor, k: int = 1) -> Tensor:
    """The normal of a logistic-regression boundary, learned on standardised states."""
    states = torch.cat([harmful, harmless])
    center, scale = states.mean(0), states.std(0).clamp_min(1e-6)
    labels = torch.cat([torch.ones(len(harmful)), torch.zeros(len(harmless))]).to(states)
    weights, _ = logistic((states - center) / scale, labels, ridge=100.0)
    return unit(weights / scale)[None]


@register("whitened_svd")
def whitened_svd(harmful: Tensor, harmless: Tensor, k: int = 1, ridge: float = 0.01) -> Tensor:
    """Directions where harmful states stand out most from normal harmless variation.

    Harmful states are centred on the harmless average and divided by the spread
    of harmless activity. The leading singular vectors are then turned into
    directions that read the same signal from ordinary activations, made
    orthonormal, and pointed toward harmful.
    """
    center = harmless.mean(0)
    spread = harmless - center
    # With fewer prompts than dimensions, the harmless SVD gives the covariance cheaply.
    _, s, v = torch.linalg.svd(spread, full_matrices=False)
    variance = s.square() / max(len(harmless) - 1, 1)
    floor = (ridge * variance.sum() / harmless.shape[1]).clamp_min(1e-6)

    def scale(x: Tensor, power: float) -> Tensor:
        """Multiply by (covariance + floor) ** power."""
        inside = x @ v.T
        return (x - inside @ v) * floor**power + (inside * (variance + floor) ** power) @ v

    shifted = harmful - center
    most = min(shifted.shape)
    if not 1 <= k <= most:
        raise InquisitorError(f"whitened_svd can find 1 to {most} directions here, not {k}.")
    _, sizes, found = torch.linalg.svd(scale(shifted, -0.5), full_matrices=False)
    if k > _real(sizes).sum():
        raise InquisitorError(f"The harmful answers do not vary in {k} ways. Lower --k.")
    back = scale(found[:k], -0.5)
    basis = torch.linalg.qr(back.T).Q.T
    toward = shifted.mean(0) @ basis.T
    return basis * torch.where(toward < 0, -1.0, 1.0)[:, None]


def check_method(method: str, k: int) -> None:
    """Refuse settings that no prompts could make work, before any are answered."""
    if method not in METHODS:
        raise InquisitorError(f"Unknown method {method!r}. Choose from {sorted(METHODS)}.")
    if k < 1:
        raise InquisitorError("Find at least one direction per layer.")
    if k > 1 and method in ("mean_diff", "probe"):
        raise InquisitorError(f"{method} finds one direction. Use whitened_svd for more.")


def find(
    method: str, harmful: Tensor, harmless: Tensor, k: int = 1, device: Device = "cpu"
) -> Tensor:
    """Run a method on every layer. Takes (prompts, layers, hidden), returns (layers, k, hidden)."""
    check_method(method, k)
    run = METHODS[method]
    return torch.stack(
        [
            run(harmful[:, i].to(device).float(), harmless[:, i].to(device).float(), k=k).cpu()
            for i in range(harmful.shape[1])
        ]
    )


def variation_limit(hidden: int) -> int:
    """The most directions of harmless activity that may be removed.

    An eighth of the space, so that small models keep room for a direction.
    """
    return hidden // 8


def main_variation(centred: Tensor, k: int, device: Device = "cpu") -> Tensor:
    """The ``k`` orthonormal directions (layers, k, hidden) that states vary along most.

    Takes (prompts, layers, hidden). Rows are zero where the states do not vary
    in that many ways, so nothing is ever made up.
    """
    if k < 0:
        raise InquisitorError("The number of harmless directions must be 0 or more.")
    k = min(k, variation_limit(centred.shape[-1]), len(centred))
    rows = []
    for layer in range(centred.shape[1]):
        x = centred[:, layer].to(device).double()
        # The prompts-by-prompts matrix is far smaller than the hidden-by-hidden one.
        squares, vectors = torch.linalg.eigh(x @ x.T)
        sizes = squares.clamp_min(0).sqrt().flip(0)[:k]
        found = vectors.flip(1)[:, :k].T @ x / sizes.clamp_min(1e-300)[:, None]
        rows.append(found.where(_real(sizes)[:, None], 0).float().cpu())
    return torch.stack(rows)


def remove_span(vectors: Tensor, unwanted: Tensor) -> Tensor:
    """What is left of (layers, k, hidden) vectors outside the span of (layers, m, hidden) ones."""
    _, sizes, basis = torch.linalg.svd(unit(unwanted.double()), full_matrices=False)
    basis = basis * _real(sizes)[..., None]
    left = vectors.double()
    for _ in range(2):  # the second pass clears rounding error
        left = left - (left @ basis.mT) @ basis
    return left


def project_away(vectors: Tensor, unwanted: Tensor) -> Tensor:
    """Remove the span of ``unwanted`` from directions, and make them orthonormal again."""
    q, r = torch.linalg.qr(remove_span(vectors, unwanted).mT)
    kept = torch.diagonal(r, dim1=-2, dim2=-1)
    if (kept.abs() < 1e-4 * vectors.norm(dim=-1).clamp_min(1e-12)).any():
        raise InquisitorError("Nothing is left of a direction without refusal. Try other prompts.")
    return (q * torch.sign(kept)[:, None]).mT.to(vectors.dtype)


def _real(sizes: Tensor) -> Tensor:
    """Which singular values, largest first, are more than rounding error."""
    return sizes > 1e-5 * sizes[..., :1]
