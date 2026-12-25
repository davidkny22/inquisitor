# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reading safetensors files without Windows reserving memory for all of them.

The safetensors library maps a whole file as writable, if only to read its
header, and Windows sets aside as much memory as the file is large. A 10 GB model
can then fail to load for want of 10 GB that it would never use. Reading one
tensor at a time, or mapping the file as read-only, sets nothing aside.
"""

from __future__ import annotations

import json
import mmap
import sys
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import torch
from safetensors.torch import _TYPES as DTYPES
from torch import Tensor

from .utils import InquisitorError


class WeightFile:
    """The parts of ``safetensors.safe_open`` that Transformers uses."""

    def __init__(self, path: str | Path, *_args, **_options) -> None:
        self.path = Path(path)
        with self.path.open("rb") as file:  # a length, a JSON header, then the numbers
            size = int.from_bytes(file.read(8), "little")
            if 8 + size > self.path.stat().st_size:
                raise InquisitorError(f"{path} is not a safetensors file, or it is cut short.")
            try:
                self.entries = json.loads(file.read(size))
            except ValueError as error:
                raise InquisitorError(f"{path} is not a safetensors file.") from error
        self.start = 8 + size
        self._metadata = self.entries.pop("__metadata__", None)

    def __enter__(self) -> WeightFile:
        return self

    def __exit__(self, *_error) -> None:
        pass  # every read opens the file for itself, since loading uses several threads

    def keys(self) -> list[str]:
        return list(self.entries)

    def metadata(self) -> dict[str, str] | None:
        return self._metadata

    def dtype(self, key: str) -> torch.dtype:
        return DTYPES[self.entries[key]["dtype"]]

    def get_tensor(self, key: str) -> Tensor:
        entry = self.entries[key]
        first, last = entry["data_offsets"]
        data = torch.empty(last - first, dtype=torch.uint8)
        with self.path.open("rb") as file:
            file.seek(self.start + first)
            if file.readinto(data.numpy()) != len(data):
                raise InquisitorError(f"{self.path} is cut short. Download it again.")
        return data.view(self.dtype(key)).view(entry["shape"])

    def get_slice(self, key: str) -> _Slice:
        return _Slice(self, key)


class MappedWeightFile(WeightFile):
    """Tensors that are the file itself, so sending one to a GPU is the only copy made.

    Writing to one would crash the process, so none may stay in ordinary memory.
    """

    def __init__(self, path: str | Path, *args, **options) -> None:
        super().__init__(path, *args, **options)
        with self.path.open("rb") as file:
            self.map = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)

    def get_tensor(self, key: str) -> Tensor:
        entry, kind = self.entries[key], self.dtype(key)
        first, last = entry["data_offsets"]
        if first == last:
            return torch.empty(entry["shape"], dtype=kind)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "The given buffer is not writable")
            count = (last - first) // kind.itemsize
            flat = torch.frombuffer(self.map, dtype=kind, count=count, offset=self.start + first)
        return flat.view(entry["shape"])


class _Slice:
    """A tensor that is read only when it is indexed."""

    def __init__(self, file: WeightFile, key: str) -> None:
        self.file, self.key = file, key

    def __getitem__(self, index) -> Tensor:
        return self.file.get_tensor(self.key)[index]

    def get_shape(self) -> list[int]:
        return self.file.entries[self.key]["shape"]

    def get_dtype(self) -> str:
        return self.file.entries[self.key]["dtype"]


@contextmanager
def light_reading(to_gpu: bool) -> Iterator[None]:
    """Have Transformers read weight files in one of these ways for a while, on Windows.

    ``to_gpu`` says that every weight goes to a GPU, so that none has to be copied first.
    """
    from transformers import modeling_utils

    if sys.platform != "win32" or not hasattr(modeling_utils, "safe_open"):
        yield
        return
    real = modeling_utils.safe_open
    modeling_utils.safe_open = MappedWeightFile if to_gpu else WeightFile
    try:
        yield
    finally:
        modeling_utils.safe_open = real
