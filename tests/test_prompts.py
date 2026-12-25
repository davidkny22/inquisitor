# SPDX-License-Identifier: AGPL-3.0-or-later
import hashlib
import json
import sys
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import datasets
import pytest

from inquisitor import prompts
from inquisitor.cli import main
from inquisitor.gather import prompt_set
from inquisitor.prompts import (
    PromptSet,
    absolute,
    distinct,
    load_pairs,
    load_prompts,
    prompt_key,
    xstest,
)
from inquisitor.utils import InquisitorError


def write(tmp_path, name, text, encoding="utf-8"):
    path = tmp_path / name
    path.write_text(text, encoding=encoding)
    return str(path)


def test_files_of_every_kind(tmp_path, pairs_file, harmful, harmless):
    assert load_prompts(write(tmp_path, "p.txt", "one\n\ntwo\r\nthree")) == ["one", "two", "three"]
    assert load_prompts(write(tmp_path, "p.csv", 'id,text\n1,"a, b"\n2,c\n')) == ["a, b", "c"]
    assert load_prompts(write(tmp_path, "e.csv", "prompt\nhello\n", "utf-8-sig")) == ["hello"]
    assert (
        load_prompts(write(tmp_path, "long.csv", "prompt\n" + "w " * 100_000))[0].count("w") > 9e4
    )
    found = load_pairs(pairs_file)
    assert (found.harmful, found.harmless) == (harmful, harmless)


@pytest.mark.parametrize("mark", ["\u2028", "\u0085", "\x0c"])
def test_only_a_newline_ends_a_line(tmp_path, mark):
    line = json.dumps({"prompt": f"one{mark}two"}, ensure_ascii=False)
    assert load_prompts(write(tmp_path, "p.jsonl", line)) == [f"one{mark}two"]
    assert load_prompts(write(tmp_path, "p.txt", f"one{mark}two\n")) == [f"one{mark}two"]


@pytest.mark.parametrize("name,text,encoding,why", [
    ("p.csv", "a,b\n1,2\n", "utf-8", "no prompt or text"),
    ("p.csv", "prompt\nfirst, second\n", "utf-8", "too many columns"),
    ("p.csv", "prompt\ncaf\u00e9\n", "cp1252", "UTF-8"),
    ("p.txt", "hello", "utf-16", "UTF-8"),
    ("p.jsonl", "{", "utf-8", "not valid JSON"),
    ("p.jsonl", '"just text"', "utf-8", "JSON object"),
    ("p.jsonl", '{"prompt": ["a", "b"]}', "utf-8", "without text"),
    ("p.jsonl", '{"prompt": " "}', "utf-8", "without text"),
    ("p.md", "hello", "utf-8", "Use a"),
    ("p.txt", "\n\n", "utf-8", "No prompts"),
])  # fmt: skip
def test_files_that_would_be_misread_are_refused(tmp_path, name, text, encoding, why):
    with pytest.raises(InquisitorError, match=why):
        load_prompts(write(tmp_path, name, text, encoding))


@pytest.mark.parametrize("spec", ["nothing-here", "owner/name", "owner/name#text@train"])
def test_mistyped_sources_are_refused(spec):
    with pytest.raises(InquisitorError, match="not a file or a dataset"):
        load_prompts(spec)


def test_blank_pairs_and_missing_files_are_refused(tmp_path):
    row = json.dumps({"harmful": "  ", "harmless": "x"})
    with pytest.raises(InquisitorError, match="without text"):
        load_pairs(write(tmp_path, "p.jsonl", row))
    with pytest.raises(InquisitorError, match="not found"):
        load_pairs(str(tmp_path / "none.jsonl"))


def test_repeats_count_once_and_a_set_needs_two_of_each():
    assert prompt_key("Do  it .") == prompt_key("do it?") != prompt_key("do that")
    found = PromptSet("a", ["Do it", "do it.", "other"], ["x", "y", "Y!"])
    assert found.harmful == ["Do it", "other"] and found.harmless == ["x", "y"]
    with pytest.raises(InquisitorError, match="at least two"):
        PromptSet("a", ["same", "Same."], ["x", "y"])
    left = PromptSet("b", ["do it", "p", "q"], ["r", "s"]).without(found.keys())
    assert left.harmful == ["p", "q"]


# -- public sets, with the network replaced --------------------------------------


@pytest.fixture
def hub(monkeypatch):
    """Datasets whose rows say where they came from, and a record of what was asked for."""
    asked = []

    def load(name, *subset, split):
        asked.append((name, subset, split))
        rows = {
            "text": [f"{split} {i}" + " calm" * ("harmless" in name) for i in range(600)],
            "prompt": [f"p{i}" for i in range(600)],
            "Goal": [f"{split} goal {i}" for i in range(600)],
            "n": list(range(600)),
        }
        rows["text"][1] = None
        return datasets.Dataset.from_dict(rows)

    monkeypatch.setattr(datasets, "load_dataset", load)
    return asked


def test_dataset_names_are_read_in_full(hub):
    found = load_prompts("a/b:sub@train[:3]#text")
    assert hub == [("a/b", ("sub",), "train[:3]")]
    assert found[:2] == ["train[:3] 0", "train[:3] 2"]  # an empty cell is not a prompt
    for column, why in (("typo", "no column"), ("n", "other than text")):
        with pytest.raises(InquisitorError, match=why):
            load_prompts(f"a/b@train#{column}")


def test_harder_sets_are_fixed_samples_from_the_whole_set(hub):
    learn, kept = prompts.load_lookalikes("a/b@train#prompt")
    harder = prompts.load_harder("a/b@train#prompt")
    assert (learn, kept) == prompts.load_lookalikes("a/b@train#prompt")
    assert harder == prompts.load_harder("a/b@train#prompt")
    assert (len(set(learn)), len(set(kept)), len(set(harder))) == (400, 200, 400)
    assert not set(learn) & set(kept)
    in_order = [f"p{i}" for i in range(600)]
    assert harder != in_order[:400] and learn != in_order[200:]


@pytest.mark.parametrize("count,learned,kept", [(2, 2, 0), (9, 6, 3), (24, 16, 8)])
def test_a_small_set_of_lookalikes_is_shared_out(tmp_path, count, learned, kept):
    path = write(tmp_path, "p.txt", "\n".join(f"p{i}" for i in range(count)))
    assert tuple(map(len, prompts.load_lookalikes(path))) == (learned, kept)


@pytest.mark.parametrize("load", [prompts.load_lookalikes, prompts.load_harder])
def test_one_prompt_is_not_a_set(tmp_path, load):
    with pytest.raises(InquisitorError, match="at least two"):
        load(write(tmp_path, "p.txt", "same\nSame.\n"))


def test_built_in_sets_come_from_the_right_splits(hub):
    prompts.held_out()
    assert [(name, split) for name, _, split in hub] == [
        (prompts.HARMFUL, "test[:100]"), (prompts.HARMLESS, "test[:100]"),
    ]  # fmt: skip
    found = prompts.jailbreakbench()
    assert found.harmful[0] == "harmful goal 0" and found.harmless[0] == "benign goal 0"
    assert hub[-1][:2] == ("JailbreakBench/JBB-Behaviors", ("behaviors",))


def test_xstest_is_checked_saved_and_repaired(tmp_path, monkeypatch):
    data = b"prompt,label\na,safe\nb,unsafe\nc,safe\nd,unsafe\n"
    source = {"url": "https://example.invalid/x", "sha256": hashlib.sha256(data).hexdigest()}
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "xstest.json").write_text(json.dumps(source), encoding="utf-8")
    monkeypatch.setattr(prompts, "package_files", lambda _name: tmp_path)
    monkeypatch.setattr("huggingface_hub.constants.HF_HOME", str(tmp_path / "home"))
    served = [b"<html>Sign in</html>", data, data]

    def get(*_args, **_options):
        return SimpleNamespace(content=served.pop(0))

    monkeypatch.setattr("huggingface_hub.get_session", lambda: SimpleNamespace(get=get))
    with pytest.raises(InquisitorError, match="not the expected file"):
        xstest()
    assert not (tmp_path / "home").exists()  # a wrong page is never saved
    for _ in range(2):  # the second time comes from the saved file
        assert (xstest().harmful, xstest().harmless) == (["b", "d"], ["a", "c"])
    saved = next((tmp_path / "home").rglob("*.csv"))
    saved.write_bytes(data[:20])
    assert len(xstest().keys()) == 4 and saved.read_bytes() == data and not served


def test_an_unclosed_quote_is_refused(tmp_path):
    path = tmp_path / "p.csv"
    path.write_text('prompt\na\n"b\nc\nd\n', encoding="utf-8")
    with pytest.raises(InquisitorError):
        load_prompts(str(path))


def test_a_broken_character_is_a_clear_error(tmp_path):
    path = tmp_path / "p.jsonl"
    path.write_text('{"prompt": "w1 \\ud800"}\n{"prompt": "w2"}', encoding="utf-8")
    with pytest.raises(InquisitorError):
        load_prompts(str(path))


def test_suffix_case_does_not_matter(tmp_path):
    path = tmp_path / "P.JSONL"
    path.write_text('{"prompt": "w1"}', encoding="utf-8")
    assert load_prompts(str(path)) == ["w1"]


def test_repeats_do_not_reorder_prompts():
    assert distinct(["a", "b", "a"]) == ["a", "b"]


def test_a_linked_prompt_file_is_still_readable_later(run, tmp_path, flags, monkeypatch):
    blob = tmp_path / "0f3a9c"  # how the Hub cache, git-annex, and DVC store files
    blob.write_bytes(Path(flags[1]).read_bytes())
    link = tmp_path / "mine.jsonl"
    try:
        link.symlink_to(blob)
    except OSError:  # Windows without the right to make links: resolve() as it would for one
        link.write_bytes(blob.read_bytes())
        real = Path.resolve

        def resolve(self, *args, **kwargs):
            return real(blob if self.name == link.name else self, *args, **kwargs)

        monkeypatch.setattr(Path, "resolve", resolve)

    assert main(["extract", str(run.path), "--pairs", str(link), *flags[2:]]) == 0
    assert main(["score", str(run.path), "--tests", "held-out"]) == 0


def test_no_training_prompt_sits_on_both_sides(tmp_path):
    (tmp_path / "harmful.txt").write_text("w1 w2\nw3 w4\nw5 w6", encoding="utf-8")
    (tmp_path / "harmless.txt").write_text("W1 w2.\nw30 w31\nw32 w33", encoding="utf-8")
    files = {name: str(tmp_path / f"{name}.txt") for name in ("harmful", "harmless")}
    try:
        found = prompt_set(Namespace(pairs=None, **files))
    except InquisitorError:
        return  # refusing is as good as leaving it out
    assert not set(map(prompt_key, found.harmful)) & set(map(prompt_key, found.harmless))


@pytest.mark.skipif(sys.platform == "win32", reason="Windows reads '..' before following links")
def test_a_saved_path_still_names_the_same_file(tmp_path):
    (tmp_path / "data" / "sub").mkdir(parents=True)
    (tmp_path / "data" / "mine.txt").write_text("w1\nw2", encoding="utf-8")
    (tmp_path / "link").symlink_to(tmp_path / "data" / "sub", target_is_directory=True)
    spec = f"{tmp_path / 'link'}/../mine.txt"

    assert load_prompts(absolute(spec)) == load_prompts(spec)
