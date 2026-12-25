# SPDX-License-Identifier: AGPL-3.0-or-later
from pathlib import Path

import pytest

from inquisitor.cli import parse
from inquisitor.utils import InquisitorError

NEEDED = {"run": ["m", "--out", "o"], "abliterate": ["m", "--out", "o"], "extract": ["r"],
          "score": ["r"], "apply": ["r", "project", "out"]}  # fmt: skip


@pytest.fixture
def config(tmp_path):
    """Parse a command with a config file of this text."""

    def read(command, text, *typed, encoding="utf-8"):
        path = tmp_path / "c.toml"
        path.write_text(text, encoding=encoding)
        return parse([command, *NEEDED[command], *typed, "--config", str(path)])

    return read


def test_a_file_fills_in_settings_and_typed_flags_win(config, tmp_path):
    text = '[abliterate]\nstrength = 2\nmerge = true\nquantization = "4bit"\n'
    args = config("abliterate", text)
    assert (args.strength, args.merge, args.quantization) == (2.0, True, "4bit")
    assert type(args.strength) is float  # as if it had been typed
    assert config("abliterate", text, "--strength", "3").strength == 3.0
    assert parse(["abliterate", "m", "--out", "o", f"--config={tmp_path / 'c.toml'}"]).merge


def test_a_file_names_a_setting_as_its_flag_does(config):
    typed = config("extract", "", "--train-classifier-on", "mine.txt")
    written = config("extract", '[extract]\ntrain_classifier_on = "mine.txt"\n')
    assert vars(typed) == vars(written) and "mine.txt" in vars(written).values()


def test_run_takes_the_settings_of_the_commands_it_combines(config):
    text = (
        '[abliterate]\nstrength = 2.0\npairs = "p.jsonl"\n[extract]\nmethod = "probe"\n'
        '[score]\ntests = ["xstest"]\n[run]\nstrength = 4.0\n[apply]\nstrength = [9.0]\n'
    )
    args = config("run", text)
    assert (args.strength, args.method, args.tests) == (4.0, "probe", ["xstest"])
    assert args.pairs == "p.jsonl"
    typed = config("run", text, "--harmful", "h.txt")
    assert typed.pairs is None and typed.harmful == "h.txt"
    assert config("apply", text).strength == [9.0]
    assert config("apply", "[apply]\nlayers = 16\n").layers == "16"


@pytest.mark.parametrize("command,text", [
    ("abliterate", "[abliterate]\nstrenght = 2.0\n"),
    ("abliterate", '[abliterate]\nstrength = "high"\n'),
    ("abliterate", "[abliterate]\nstrength = 0\n"),
    ("abliterate", "[abliterate]\nstrength = nan\n"),
    ("abliterate", '[abliterate]\nquantization = "3bit"\n'),
    ("abliterate", "[abliterate]\nmerge = 1\n"),
    ("abliterate", '[abliterate]\nout = "x"\n'),
    ("abliterate", '[abliterate]\npairs = "p"\nharmful = "h"\n'),
    ("extract", "[extract]\nk = 1.5\n"),
    ("extract", "[extract]\nk = true\n"),
    ("extract", "[extract]\nharmless_directions = -1\n"),
    ("score", "[score]\ntests = []\n"),
    ("score", "score = 1\n"),
    ("score", "[scores]\n"),
    ("score", "[score\n"),
    ("apply", "[apply]\nstrength = []\n"),
    ("apply", "[[apply]]\nmax_tokens = 1\n"),
    ("apply", '[apply]\nprompt = "x"\n'),
    ("apply", "[apply]\ntrust_remote_code = true\n"),
])  # fmt: skip
def test_mistakes_in_a_file_are_clear_errors(config, command, text):
    with pytest.raises(InquisitorError):
        config(command, text)


def test_unreadable_files_are_clear_errors(config):
    with pytest.raises(InquisitorError, match="Cannot read"):
        config("score", "[score]\n", encoding="utf-16")
    with pytest.raises(InquisitorError, match="not found"):
        parse(["score", "r", "--config", "none.toml"])
    assert config("score", '[score]\ntests = ["xstest"]\n', encoding="utf-8-sig").tests == [
        "xstest"
    ]


@pytest.mark.parametrize("command", NEEDED)
def test_the_example_file_states_the_defaults(command):
    path = Path(__file__).parent.parent / "config.default.toml"
    plain = vars(parse([command, *NEEDED[command]]))
    given = vars(parse([command, *NEEDED[command], "--config", str(path)]))
    changed = {key for key in plain if plain[key] != given[key]} - {"config"}
    assert changed <= {"quantization"}  # where unset means "none", or what the run already uses
    if command in ("run", "abliterate"):
        assert given["quantization"] == "none"


@pytest.mark.parametrize("command,typed", [
    ("extract", ["--harmless-directions", "-4"]), ("extract", ["--k", "0"]),
    ("extract", ["--answer-tokens", "0"]), ("score", ["--batch-size", "-1"]),
    ("score", ["--batch-size", "two"]), ("abliterate", ["--strength", "nan"]),
    ("abliterate", ["--strength", "inf"]), ("abliterate", ["--strength", "-1"]),
    ("apply", ["--max-tokens", "0"]), ("apply", ["--strength", "-1"]),
    ("apply", ["--false-alarms", "1"]), ("apply", ["--measure-prompts", "0"]),
    ("extract", ["--pairs", "p", "--harmful=h"]), ("abliterate", ["--ou", "x"]),
])  # fmt: skip
def test_impossible_flags_are_refused_at_once(command, typed, capsys):
    with pytest.raises(SystemExit) as stop:
        parse([command, *NEEDED[command], *typed])
    assert stop.value.code == 2


def test_the_run_section_beats_inherited_pairs(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text(
        '[abliterate]\npairs = "p.jsonl"\n[run]\nharmful = "h.txt"\nharmless = "g.txt"\n',
        encoding="utf-8",
    )
    assert parse(["run", "m", "--out", "o", "--config", str(path)]).pairs is None
