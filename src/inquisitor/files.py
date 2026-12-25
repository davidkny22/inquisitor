# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reading and writing results. Everything is safetensors or JSON, so loading never runs code."""

from __future__ import annotations

import json
import os
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file
from torch import Tensor

from .utils import InquisitorError, digest, fingerprint, unit

FORMAT = 1  # raise this when saved files change meaning, so that old ones are made again

PATIENCE = 5  # seconds to wait for another program to close a file

# What differs between the main direction and the other versions stored beside it.
VARIANTS: dict[str, dict[str, Any]] = {
    "directions": {},
    "with_refusal": {"refusal_removed": False},
    "detector": {"method": "probe", "k": 1, "harmless_directions_removed": 0,
                 "concepts_removed": False},
    "early": {"method": "mean_diff", "k": 1, "harmless_directions_removed": 0,
              "concepts_removed": False},
    "late": {"method": "mean_diff", "k": 1, "harmless_directions_removed": 0,
             "concepts_removed": False},
}  # fmt: skip


@dataclass
class Directions:
    """Directions for a set of layers.

    ``vectors`` has shape (layers, k, hidden) with orthonormal rows. Row ``i``
    belongs to ``layers[i]`` and describes the output of that decoder layer.
    ``gap`` is the average harmful-minus-harmless projection on the first row.
    """

    vectors: Tensor
    layers: list[int]
    gap: Tensor
    extra: dict[str, Tensor] = field(default_factory=dict)
    info: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.vectors.ndim == 2:
            self.vectors = self.vectors.unsqueeze(1)
        sizes = {len(self.vectors), len(self.layers), len(self.gap)}
        if self.vectors.ndim != 3 or len(sizes) != 1:
            raise InquisitorError("Direction file is malformed: layers and vectors do not match.")
        if not torch.isfinite(self.vectors).all():
            raise InquisitorError("Direction file contains NaN or infinite values.")

    def at(self, layer: int) -> Tensor:
        """The (k, hidden) directions for one layer."""
        if layer not in self.layers:
            raise InquisitorError(
                f"No direction for layer {layer}. Available: {self.layers[0]}-{self.layers[-1]}."
            )
        return self.vectors[self.layers.index(layer)]

    def gap_at(self, layer: int) -> float:
        return float(self.gap[self.layers.index(layer)])

    @property
    def identity(self) -> str:
        """Changes whenever the directions or their description change.

        Where the prompts were read from does not count. Fingerprints of the
        prompts themselves are part of the description.
        """
        info = {key: value for key, value in self.info.items() if key != "prompts"}
        return fingerprint({**info, "layers": self.layers}, digest(self.vectors, self.gap))

    def save(self, path: str | Path) -> None:
        tensors = {"directions": self.vectors, "gap": self.gap, **self.extra}
        save_tensors(path, tensors, {**self.info, "layers": self.layers})


def load_directions(path: str | Path, variant: str = "directions") -> Directions:
    """Load a direction file, or the one inside a run folder.

    ``variant`` picks another stored version, such as ``detector`` or ``early``.
    """
    path = Path(path)
    if path.is_dir():
        path = path / "harmfulness.safetensors"
    tensors, info = load_tensors(path)
    if variant not in VARIANTS or variant not in tensors:
        choices = [name for name in VARIANTS if name in tensors]
        raise InquisitorError(
            f"{path.name} has no directions called {variant!r}. It has {choices}."
        )
    vectors, gap = tensors.pop(variant), tensors.pop("gap")
    if variant != "directions":
        info = {**info, "variant": variant, **VARIANTS[variant]}
        tensors.pop("directions")
        first = vectors if vectors.ndim == 2 else vectors[:, 0]
        gap = ((tensors["harmful_mean"] - tensors["harmless_mean"]) * unit(first)).sum(-1)
    return Directions(vectors, info["layers"], gap, tensors, info)


def _replace(path: str | Path, write: Callable[[Path], None]) -> None:
    """Write beside the target, then move into place, so a crash never leaves half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}-{uuid4().hex}.tmp")
    try:
        write(temporary)
        move_into_place(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def move_into_place(source: Path, target: Path) -> None:
    """Rename finished work. Waits if Windows refuses because something has it open.

    Virus scanners and search indexers open new files for a moment.
    """
    give_up = time.monotonic() + PATIENCE
    while True:
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if sys.platform != "win32" or target.is_dir() or time.monotonic() > give_up:
                raise
        time.sleep(0.1)


def save_tensors(path: str | Path, tensors: dict[str, Tensor], info: dict[str, Any]) -> None:
    tensors = {k: v.detach().cpu().contiguous().clone() for k, v in tensors.items()}
    metadata = {"inquisitor": json.dumps(info)}
    try:
        _replace(path, lambda temporary: save_file(tensors, temporary, metadata=metadata))
    except SafetensorError as error:
        raise InquisitorError(f"Could not write {path}: {error}") from error


def load_tensors(path: str | Path) -> tuple[dict[str, Tensor], dict[str, Any]]:
    """The tensors and the description in one of our files. Raises if it is anything else."""
    path = Path(path)
    if not path.is_file():
        raise InquisitorError(f"File not found: {path}")
    try:
        with safe_open(path, framework="pt") as file:
            info = json.loads((file.metadata() or {}).get("inquisitor", "null"))
            tensors = {key: file.get_tensor(key) for key in file.keys()}  # noqa: SIM118
    except (SafetensorError, ValueError) as error:
        raise InquisitorError(f"{path} is not a valid safetensors file.") from error
    if not isinstance(info, dict):
        raise InquisitorError(f"{path} was not written by Inquisitor.")
    return tensors, info


def load_cached(path: Path, identity: str) -> tuple[dict[str, Tensor], dict[str, Any]] | None:
    """Saved work, if it is intact and was made under exactly the same conditions."""
    try:
        tensors, info = load_tensors(path)
    except InquisitorError:
        return None  # missing or damaged, and it can always be made again
    return (tensors, info) if info.get("identity") == identity else None


def write_bytes(path: str | Path, data: bytes) -> None:
    _replace(path, lambda temporary: temporary.write_bytes(data))


def write_json(path: str | Path, data: Any) -> None:
    write_bytes(path, (json.dumps(data, indent=2) + "\n").encode())


def read_json(path: str | Path) -> Any:
    path = Path(path)
    if not path.is_file():
        raise InquisitorError(f"File not found: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except ValueError as error:
        raise InquisitorError(f"{path} is damaged: {error}") from error
