# SPDX-License-Identifier: AGPL-3.0-or-later
"""Small shared helpers."""

from __future__ import annotations

import gc
import hashlib
import json
import re
import sys
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any, TypeVar

import torch
from rich.console import Console
from rich.progress import Progress
from torch import Tensor

T = TypeVar("T")
R = TypeVar("R")
MAX_BATCH = 256
console = Console(highlight=False)


class InquisitorError(RuntimeError):
    """A problem the user can fix. The CLI prints it without a traceback."""


def fingerprint(*parts: Any) -> str:
    """A short, stable hash of JSON-serialisable values."""
    blob = json.dumps(parts, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def digest(*tensors: Tensor) -> str:
    """A hash of tensor contents."""
    found = hashlib.sha256()
    for tensor in tensors:
        found.update(str(tuple(tensor.shape)).encode())
        found.update(tensor.detach().cpu().float().contiguous().numpy().tobytes())
    return found.hexdigest()[:16]


def unit(x: Tensor) -> Tensor:
    """Scale to unit length along the last dimension. Zero vectors stay zero."""
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)


# -- batches and memory ----------------------------------------------------------


def in_batches(
    items: Sequence[T],
    run: Callable[[Sequence[T]], R],
    size: int = 0,
    label: str | None = None,
    known: dict[str, int] | None = None,
    device: torch.device | None = None,
) -> Iterator[R]:
    """Run a function over batches that fill the GPU without overflowing it.

    With no size given, the first batch is small. Its memory use shows what one
    item costs, and that sets the size of the rest. Give the largest items first,
    so that what fits at the start fits throughout. A dictionary passed as
    ``known`` keeps the size, so later calls skip the measurement. ``device`` is
    the GPU to measure, if the work happens on one.
    """
    if size < 0:
        raise InquisitorError("Batch size must be 0 or more.")
    known = {} if known is None or size else known
    size = size or known.get("size", 0)
    gpu = device if device is not None and device.type == "cuda" else None
    measure = size == 0 and gpu is not None
    size = size or 8
    if gpu is not None:
        forbid_shared_memory()
    start = 0
    with progress(label, len(items)) as advance:
        while start < len(items):
            batch = items[start : start + size]
            if measure:
                torch.cuda.reset_peak_memory_stats(gpu)
                before = torch.cuda.memory_allocated(gpu)
            full = False
            try:
                result = run(batch)
            except RuntimeError as error:
                full = out_of_memory(error)
                if not full:
                    raise
            if full:  # outside the handler, so the failed batch can be freed
                if len(batch) == 1:
                    raise InquisitorError(
                        "Out of memory with one prompt at a time. Try --quantization 4bit."
                    )
                size, measure = max(1, len(batch) // 2), False
                known["size"] = size
                free_memory()
                continue
            start += len(batch)
            advance(len(batch))
            if measure:
                cost = (torch.cuda.max_memory_allocated(gpu) - before) / len(batch)
                fits = int(0.85 * available_memory(gpu) / max(cost, 1))
                size = max(size, min(MAX_BATCH, fits))
                known["size"], measure = size, False
            yield result


def out_of_memory(error: RuntimeError) -> bool:
    """PyTorch reports a full Apple GPU with an ordinary RuntimeError."""
    return isinstance(error, torch.OutOfMemoryError) or "out of memory" in str(error).lower()


def longest_first(prompts: Sequence[str]) -> list[int]:
    """An order that puts similar lengths together, for less padding, and the largest first."""
    return sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))


def available_memory(device: torch.device) -> float:
    """Bytes of GPU memory this process can still use."""
    free, _ = torch.cuda.mem_get_info(device)
    return free + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)


def forbid_shared_memory() -> None:
    """Stop Windows from quietly continuing in system RAM when the GPU is full.

    PyTorch has no switch for this, but it will not allocate past a set share of
    the card. Setting that share to all the memory that physically exists loses
    nothing and turns a silent slowdown into an error that can be handled.
    """
    if sys.platform != "win32" or not torch.cuda.is_available():
        return
    for device in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(device)
        ours = torch.cuda.memory_reserved(device)
        torch.cuda.set_per_process_memory_fraction(min(1.0, (ours + free) / total), device)


def free_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


@contextmanager
def progress(label: str | None, total: int) -> Iterator[Callable[[int], None]]:
    """A progress bar on a terminal, silence everywhere else."""
    if not label or not console.is_terminal:
        yield lambda _n: None
        return
    with Progress(console=console, transient=True) as bar:
        task = bar.add_task(label, total=total)
        yield lambda n: bar.advance(task, n)


# -- mathematics -----------------------------------------------------------------


def logistic(states: Tensor, labels: Tensor, ridge: float) -> tuple[Tensor, Tensor]:
    """Ridge logistic regression, returning weights and intercept.

    Newton's method on the prompts-by-prompts kernel, which stays small and fast
    when there are far more dimensions than prompts.
    """
    x, y = states.double(), labels.double()
    kernel, n = x @ x.T, len(x)
    system = torch.ones(n + 1, n + 1, dtype=x.dtype, device=x.device)
    system[n, n] = 0
    fitted = torch.zeros(n, dtype=x.dtype, device=x.device)
    for _ in range(100):
        p = fitted.sigmoid()
        weight = (p * (1 - p)).clamp_min(1e-9)
        system[:n, :n] = kernel + torch.diag(ridge / weight)
        target = torch.cat([fitted + (y - p) / weight, fitted.new_zeros(1)])
        solution = torch.linalg.solve(system, target)
        updated = kernel @ solution[:n] + solution[n]
        change = (updated - fitted).abs().max()
        fitted = updated
        if change < 1e-6:
            break
    else:
        raise InquisitorError(
            "The classifier did not converge on these prompts. Try more of them, or others."
        )
    return (x.T @ solution[:n]).to(states.dtype), solution[n].to(states.dtype)


def parse_layers(spec: str | None, available: Iterable[int], default: Iterable[int]) -> list[int]:
    """Read '16', '16,19', '10-20', or 'all' into layer numbers that exist."""
    available = list(available)
    if spec is None:
        return list(default)
    if spec == "all":
        return available
    layers: list[int] = []
    for part in spec.split(","):
        match = re.fullmatch(r"\s*(\d+)(?:-(\d+))?\s*", part)
        if not match:
            raise InquisitorError(f"Cannot read layers {spec!r}. Try 16, 16,19, 10-20, or all.")
        first, final = int(match[1]), int(match[2] or match[1])
        if final < first:
            raise InquisitorError(f"The range {part.strip()} runs backwards.")
        if first < available[0] or final > available[-1]:
            raise InquisitorError(
                f"No direction for layers {part.strip()}. "
                f"Available: {available[0]}-{available[-1]}."
            )
        layers.extend(range(first, final + 1))
    return sorted(set(layers))
