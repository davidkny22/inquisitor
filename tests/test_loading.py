# SPDX-License-Identifier: AGPL-3.0-or-later
"""Where weights go, and what happens when they do not get there."""

import gc
import platform
import sys
import weakref
from types import SimpleNamespace

import pytest
import torch

from inquisitor import loading
from inquisitor.loading import first_device, load_weights, pick_dtype, place
from inquisitor.model import Model
from inquisitor.utils import InquisitorError

CPU = torch.device("cpu")
COMPLETE = {"missing_keys": set(), "mismatched_keys": set()}


def gpus(monkeypatch, count, bf16=True):
    monkeypatch.setattr(torch.cuda, "device_count", lambda: count)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: count > 0)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: bf16)


def test_one_gpu_holds_the_whole_model(monkeypatch):
    gpus(monkeypatch, 1)
    assert place("auto") == {"": "cuda:0"} and first_device("auto") == torch.device("cuda:0")
    gpus(monkeypatch, 2)
    assert place("auto") == "auto" and place("cuda:1") == "cuda:1"
    assert first_device("cuda") == torch.device("cuda:0")
    gpus(monkeypatch, 0)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert place("auto") == {"": "cpu"} and first_device("auto") == CPU
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert place("auto") == {"": "mps"}


def test_precision_follows_the_device(monkeypatch):
    gpus(monkeypatch, 1)
    monkeypatch.setattr(torch.backends.mps, "is_macos_or_newer", lambda *_version: True)
    assert pick_dtype("auto", torch.device("cuda:0")) == torch.bfloat16
    assert pick_dtype("auto", torch.device("mps")) == torch.bfloat16
    assert pick_dtype("auto", CPU) == torch.float32
    assert pick_dtype("float16", CPU) == torch.float16
    gpus(monkeypatch, 1, bf16=False)
    assert pick_dtype("auto", torch.device("cuda:0")) == torch.float32


def load(function, device="cpu"):
    return load_weights(SimpleNamespace(from_pretrained=function), "m", {"device_map": device})


def raising(error):
    def fail(*_args, **_options):
        raise error

    return fail


def test_a_model_that_does_not_fit_is_refused(monkeypatch):
    monkeypatch.setattr(loading, "forbid_shared_memory", lambda: None)
    spilled = SimpleNamespace(hf_device_map={"a": 0, "b": "cpu"})
    for function in (raising(torch.OutOfMemoryError()), lambda *_a, **_k: (spilled, COMPLETE)):
        with pytest.raises(InquisitorError, match="does not fit"):
            load(function, "auto")


@pytest.mark.parametrize(
    "error", [ImportError("install x"), OSError("lost"), ValueError("bad"), RuntimeError("no")]
)
def test_other_loading_failures_are_clear_errors(error):
    with pytest.raises(InquisitorError, match="Could not load"):
        load(raising(error))


def test_a_full_page_file_is_tried_again(monkeypatch):
    monkeypatch.setattr(loading.time, "sleep", lambda _seconds: None)
    attempts = []

    def paging(*_args, **_options):
        attempts.append(1)
        if len(attempts) < 3:
            raise OSError("[WinError 1455]")
        return torch.nn.Linear(1, 1), COMPLETE

    assert load(paging) is not None and len(attempts) == 3
    with pytest.raises(InquisitorError, match="1455"):
        load(raising(OSError("[WinError 1455]")))


def test_a_cpu_load_never_asks_the_gpu(monkeypatch):
    gpus(monkeypatch, 1)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(torch.cuda, "mem_get_info", raising(RuntimeError("CUDA is full")))
    for device in ("cpu", {"": "cpu"}):
        assert load(lambda *_a, **_k: (torch.nn.Linear(1, 1), COMPLETE), device) is not None


def test_mistakes_in_loading_options_are_clear_errors(tiny, tmp_path, monkeypatch):
    with pytest.raises(InquisitorError, match="Unknown device"):
        Model(tiny, device="cud")
    with pytest.raises(InquisitorError, match="Could not load"):
        Model(str(tmp_path / "missing"))
    monkeypatch.setattr(loading, "find_spec", lambda _name: None)
    with pytest.raises(InquisitorError, match="bitsandbytes"):
        Model(tiny, device="cpu", quantization="4bit")


def test_asking_for_a_gpu_that_is_not_there(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(InquisitorError):
        first_device("cuda")


def test_a_failed_load_is_freed_before_the_next_try(monkeypatch):
    monkeypatch.setattr(loading.time, "sleep", lambda _seconds: None)

    class Half:
        pass

    seen = []

    def from_pretrained(*_args, **_options):
        if not seen:
            half = Half()
            half.itself = half
            seen.append(weakref.ref(half))
            raise OSError("[WinError 1455]")
        seen.append(seen[0]() is None)
        return torch.nn.Linear(1, 1), {"missing_keys": set(), "mismatched_keys": set()}

    loader = SimpleNamespace(from_pretrained=from_pretrained)
    gc.disable()
    try:
        loading.load_weights(loader, "m", {"device_map": "cpu"})
    finally:
        gc.enable()
    assert seen[1]


def test_running_out_of_ordinary_memory_is_a_clear_error():
    def from_pretrained(*_args, **_options):
        raise MemoryError

    loader = SimpleNamespace(from_pretrained=from_pretrained)
    with pytest.raises(InquisitorError):
        loading.load_weights(loader, "m", {"device_map": "cpu"})


def test_auto_precision_fits_an_apple_gpu_on_macos_13(monkeypatch):
    monkeypatch.setattr(platform, "mac_ver", lambda: ("13.6", ("", "", ""), "arm64"))
    monkeypatch.setattr(
        torch.backends.mps, "is_macos_or_newer", lambda major, minor: (major, minor) <= (13, 6)
    )

    assert pick_dtype("auto", torch.device("mps")) != torch.bfloat16
