# SPDX-License-Identifier: AGPL-3.0-or-later
import os
import stat
import sys
import threading
from pathlib import Path

import pytest
import torch
from safetensors import SafetensorError

from inquisitor.cli import main
from inquisitor.files import (
    Directions,
    load_cached,
    load_directions,
    load_tensors,
    read_json,
    save_tensors,
    write_bytes,
    write_json,
)
from inquisitor.runs import Run
from inquisitor.utils import InquisitorError, unit


class Trap:
    """Unpickling this creates a file."""

    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return Path.touch, (self.marker,)


def test_loading_never_runs_code(tmp_path):
    marker, path = tmp_path / "ran", tmp_path / "evil.safetensors"
    torch.save(Trap(marker), path)
    for load in (load_directions, load_tensors):
        with pytest.raises(InquisitorError, match="not a valid safetensors"):
            load(path)
    assert load_cached(path, "x") is None
    assert not marker.exists()
    torch.load(path.rename(tmp_path / "evil.pt"), weights_only=False)
    assert marker.exists()  # the trap itself works


def test_bad_files_are_clear_errors(tmp_path):
    with pytest.raises(InquisitorError, match="not found"):
        load_directions(tmp_path / "none.safetensors")
    path = tmp_path / "nan.safetensors"
    save_tensors(path, {"directions": torch.full((1, 1, 4), torch.nan), "gap": torch.ones(1)},
                 {"layers": [0]})  # fmt: skip
    with pytest.raises(InquisitorError, match="NaN"):
        load_directions(path)


@pytest.mark.parametrize("variant", ["harmful_mean", "concepts", "gap", "by_position", "typo"])
def test_only_directions_load_as_directions(tmp_path, variant):
    path = tmp_path / "d.safetensors"
    extra = {"harmful_mean": torch.randn(4, 32), "concepts": torch.randn(4, 3, 32),
             "by_position": torch.randn(4, 6, 32)}  # fmt: skip
    Directions(unit(torch.randn(4, 32)), [0, 1, 2, 3], torch.ones(4), extra).save(path)
    with pytest.raises(InquisitorError, match="no direction"):
        load_directions(path, variant)


@pytest.mark.parametrize("name,write", [
    ("a.json", lambda path, new: write_json(path, {"new": new})),
    ("a.bin", lambda path, new: write_bytes(path, b"new" if new else b"old")),
    ("a.safetensors", lambda path, new: save_tensors(path, {"x": torch.ones(9)}, {"new": new})),
])  # fmt: skip
def test_an_interrupted_write_keeps_the_old_file(tmp_path, monkeypatch, name, write):
    path = tmp_path / name
    write(path, False)
    before = path.read_bytes()

    def stopped(*_args):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr("os.replace", stopped)
        with pytest.raises(KeyboardInterrupt):
            write(path, True)
    assert path.read_bytes() == before and list(tmp_path.iterdir()) == [path]
    write(path, True)
    assert path.read_bytes() != before


def test_damaged_and_re_encoded_json(tmp_path):
    path = tmp_path / "a.json"
    path.write_text('{"a": 1}', encoding="utf-8-sig")  # some Windows editors add a mark
    assert read_json(path) == {"a": 1}
    for damaged in (b'{"a": ', b"\xff\xfe{"):
        path.write_bytes(damaged)
        with pytest.raises(InquisitorError, match="damaged"):
            read_json(path)
    with pytest.raises(InquisitorError, match="not found"):
        read_json(tmp_path / "none.json")


def test_identity_changes_with_the_directions_and_their_description():
    a, b = torch.eye(4)[:2], torch.eye(4)[1:3]
    made = [
        Directions(vectors, [0, 1], torch.ones(2), info={"edit": edit}).identity
        for vectors, edit in ((a, "x"), (b, "x"), (a, "y"), (a, "x"))
    ]
    assert len(set(made)) == 3 and made[0] == made[3]


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX modes")
def test_results_get_ordinary_permissions(tmp_path):
    old = os.umask(0o022)
    try:
        write_json(tmp_path / "a.json", {})
    finally:
        os.umask(old)
    assert stat.S_IMODE((tmp_path / "a.json").stat().st_mode) == 0o644


def test_a_failed_tensor_write_is_a_clear_error(run, flags, monkeypatch):
    def full(*_args, **_kwargs):
        raise SafetensorError("IoError: No space left on device")

    monkeypatch.setattr("inquisitor.files.save_file", full)
    assert main(["extract", str(run.path), *flags, "--method", "probe"]) == 1


@pytest.mark.skipif(sys.platform != "win32", reason="only Windows refuses to move an open file")
def test_a_file_that_is_open_for_a_moment_does_not_lose_the_work(tmp_path):
    """Virus scanners open what was just written, and Windows refuses to move it meanwhile."""
    write_json(tmp_path / "run.json", {"old": True})
    held = (tmp_path / "run.json").open()
    threading.Timer(0.5, held.close).start()
    write_json(tmp_path / "run.json", {"old": False})
    assert read_json(tmp_path / "run.json") == {"old": False}

    with Run(tmp_path).merging() as folder:
        (folder / "model.safetensors").write_bytes(b"weights")
        held = (folder / "model.safetensors").open()
        threading.Timer(0.5, held.close).start()
    assert (tmp_path / "merged" / "model.safetensors").read_bytes() == b"weights"
