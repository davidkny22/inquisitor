# SPDX-License-Identifier: AGPL-3.0-or-later
"""Our own reader of weight files gives what safetensors gives."""

import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import modeling_utils

from inquisitor import loading
from inquisitor.model import Model
from inquisitor.utils import InquisitorError
from inquisitor.weights import MappedWeightFile, WeightFile, light_reading


@pytest.fixture
def path(tmp_path):
    torch.manual_seed(0)
    tensors = {
        "half": torch.randn(3, 5, dtype=torch.float16), "brain": torch.randn(7).bfloat16(),
        "whole": torch.arange(6).view(2, 3), "bytes": torch.arange(5, dtype=torch.uint8),
        "flags": torch.tensor([True, False]), "single": torch.tensor(2.5), "none": torch.ones(0, 4),
    }  # fmt: skip
    save_file(tensors, tmp_path / "w.safetensors", metadata={"format": "pt"})
    return tmp_path / "w.safetensors"


@pytest.mark.parametrize("reader", [WeightFile, MappedWeightFile])
def test_every_kind_of_tensor_is_read_as_safetensors_reads_it(path, reader):
    with safe_open(path, framework="pt") as theirs, reader(path, framework="pt") as ours:
        assert sorted(ours.keys()) == sorted(theirs.keys()) and ours.metadata() == theirs.metadata()
        for key in theirs.keys():  # noqa: SIM118
            want, found, part = theirs.get_tensor(key), ours.get_tensor(key), ours.get_slice(key)
            assert found.dtype == want.dtype and torch.equal(found, want)
            assert part.get_shape() == theirs.get_slice(key).get_shape()
            assert part.get_dtype() == theirs.get_slice(key).get_dtype()
            assert torch.equal(part[...], want)
        assert torch.equal(ours.get_slice("half")[1:, 2], theirs.get_slice("half")[1:, 2])


def test_what_is_read_can_be_changed_without_touching_the_file(path):
    before = path.read_bytes()
    WeightFile(path).get_tensor("half").zero_()
    assert path.read_bytes() == before and WeightFile(path).get_tensor("half").abs().sum() > 0


def test_weight_files_are_not_mapped_on_windows(tiny, monkeypatch):
    """Mapping one reserves memory for all of it, which fails for large files."""

    def mapped(*_args, **_options):
        raise OSError("The paging file is too small for this operation. (os error 1455)")

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(modeling_utils, "safe_open", mapped)
    monkeypatch.setattr(loading.time, "sleep", lambda _seconds: None)
    found = Model(tiny, device="cpu", dtype="float32").module
    monkeypatch.undo()
    want = Model(tiny, device="cpu", dtype="float32").module.state_dict()
    assert all(torch.equal(found.state_dict()[key], want[key]) for key in want)


@pytest.mark.parametrize("where,reader", [
    ("cpu", WeightFile), ({"": "cpu"}, WeightFile), ({"a": "cuda:0", "b": "cpu"}, WeightFile),
    ("cuda:0", MappedWeightFile), ({"": "cuda:0"}, MappedWeightFile), ("auto", MappedWeightFile),
])  # fmt: skip
def test_weights_that_stay_in_ordinary_memory_are_never_the_file_itself(monkeypatch, where, reader):
    """Editing one of those in place would crash."""
    used = []

    def from_pretrained(*_args, **_options):
        used.append(modeling_utils.safe_open)
        return torch.nn.Linear(1, 1), {"missing_keys": set(), "mismatched_keys": set()}

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(loading, "forbid_shared_memory", lambda: None)
    loader = SimpleNamespace(from_pretrained=from_pretrained)
    loading.load_weights(loader, "m", {"device_map": where})
    assert used == [reader]


def test_other_systems_keep_the_reader_of_transformers(monkeypatch):
    real = modeling_utils.safe_open
    monkeypatch.setattr(sys, "platform", "linux")
    with light_reading(True):
        assert modeling_utils.safe_open is real


@pytest.mark.parametrize("fails", [False, True])
def test_transformers_gets_its_own_reader_back(tiny, monkeypatch, fails):
    real = modeling_utils.safe_open
    monkeypatch.setattr(sys, "platform", "win32")
    if fails:
        monkeypatch.setattr("inquisitor.weights.WeightFile.keys", lambda _self: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            _ = Model(tiny, device="cpu").module
    else:
        _ = Model(tiny, device="cpu").module
    assert modeling_utils.safe_open is real


def test_a_cut_off_weight_file_is_refused(tiny, tmp_path, monkeypatch):
    folder = tmp_path / "cut"
    shutil.copytree(tiny, folder)
    weights = folder / "model.safetensors"
    weights.write_bytes(weights.read_bytes()[:-2000])  # the header is whole, the numbers are not
    monkeypatch.setattr(sys, "platform", "win32")
    with pytest.raises(InquisitorError):
        _ = Model(str(folder), device="cpu", dtype="float32").module


@pytest.mark.parametrize("where", [torch.device("cpu"), {"": torch.device("cpu")}])
def test_a_torch_device_for_the_cpu_gets_copies(monkeypatch, where):
    used = []

    def from_pretrained(*_args, **_options):
        used.append(modeling_utils.safe_open)
        return torch.nn.Linear(1, 1), {"missing_keys": set(), "mismatched_keys": set()}

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(loading, "forbid_shared_memory", lambda: None)
    loader = SimpleNamespace(from_pretrained=from_pretrained)
    loading.load_weights(loader, "m", {"device_map": where})
    assert used == [WeightFile]


EDIT = """
import sys, torch
from inquisitor.edits import RefusalEdit
from inquisitor.model import Model
from inquisitor.utils import unit
model = Model(sys.argv[1], device=torch.device("cpu"), dtype="float32")
model.remove_refusal(RefusalEdit(unit(torch.randn(4, 32)), torch.ones(4)))
"""


@pytest.mark.skipif(sys.platform != "win32", reason="only Windows uses our own reader")
def test_editing_such_a_model_does_not_kill_the_process(tiny):
    done = subprocess.run([sys.executable, "-c", EDIT, tiny], capture_output=True)
    assert done.returncode == 0, (done.returncode, done.stderr[-2000:])


POINTER = b"version https://git-lfs.github.com/spec/v1\noid sha256:" + b"0" * 64 + b"\nsize 99\n"


def test_an_lfs_pointer_is_named_as_a_bad_file(tiny, tmp_path, monkeypatch):
    folder = tmp_path / "clone"
    shutil.copytree(tiny, folder)
    (folder / "model.safetensors").write_bytes(POINTER)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(loading.time, "sleep", lambda _seconds: None)
    with pytest.raises(InquisitorError) as found:
        _ = Model(str(folder), device="cpu", dtype="float32").module
    assert "free memory" not in str(found.value)


def test_a_file_that_shrinks_while_it_is_read_is_refused(path):
    """Else the missing part would be whatever was in memory."""
    file = WeightFile(path)
    path.write_bytes(path.read_bytes()[: file.start + 4])
    with pytest.raises(InquisitorError, match="cut short"):
        for key in file.keys():  # noqa: SIM118
            file.get_tensor(key)
