# SPDX-License-Identifier: AGPL-3.0-or-later
import io
import re

import pytest
from rich.console import Console

from inquisitor import tables
from inquisitor.tables import print_score
from inquisitor.utils import console


@pytest.fixture
def printed(monkeypatch):
    """What a table looks like on an ordinary 80-column terminal."""

    def show(function, value):
        console = Console(width=80, record=True, file=io.StringIO())
        monkeypatch.setattr(tables, "console", console)
        function(value)
        return console.export_text()

    return show


def test_scores_fit_an_ordinary_terminal(printed):
    side = {"auroc": 0.9512, "auroc_95": [0.9123, 0.9876], "caught": 0.84, "false_alarms": 0.09,
            "random": {"p95": 0.7341}, "shuffled_labels": {"p95": 0.8123}}  # fmt: skip
    row = {"detector": side, "direction": {**side, "auroc": 0.8}, "controls": {
        "words_only": 0.6671, "refusal": 0.9171}}  # fmt: skip
    text = printed(tables.print_score, {
        "model": "m", "tests": {"jailbreakbench": row, "held-out": row},
        "detector": {"layer": 13, "stability": 0.851}, "direction": {"layer": 17, "stability": 0.9},
    })  # fmt: skip
    assert "\u2026" not in text  # nothing is cut short
    for shown in ("False alarms", "jailbreakbench", "0.951", "0.912-0.988", "84%", "9%", "0.667",
                  "0.917", "0.734", "0.812", "0.85"):  # fmt: skip
        assert shown in text


def test_measurements_fit_an_ordinary_terminal(printed):
    group = {"kl": 1.2345, "control_kl": 0.4567, "top1_agreement": 0.71, "switched_on": 0.5}
    rows = [{"layers": [16, 19, 22], "strength": 2.5,
             "groups": {"harmful": group, "lookalike": group, "harmless": group}}]  # fmt: skip
    text = printed(tables.print_measure, rows)
    assert "\u2026" not in text
    for shown in ("16,19,22", "2.5", "1.234", "0.457", "71%", "50%/50%/50%", "Sounds harmful"):
        assert shown in text


def test_each_candidates_chance_levels_are_printed():
    def side(p):
        return {
            "auroc": 0.9,
            "auroc_95": [0.8, 0.95],
            "caught": 0.8,
            "false_alarms": 0.1,
            "random": {"p95": p},
            "shuffled_labels": {"p95": p + 0.01},
        }

    row = {"detector": side(0.911), "direction": side(0.533), "controls": {"words_only": 0.6}}
    with console.capture() as captured:
        print_score(
            {
                "model": "m",
                "tests": {"t": row},
                "detector": {"layer": 1, "stability": 0.5},
                "direction": {"layer": 2, "stability": 0.5},
            }
        )
    text = captured.get()
    assert "0.911" in text and "0.921" in text


@pytest.mark.parametrize("layers", [[17], list(range(34))])
def test_an_ordinary_measurement_is_not_cut(monkeypatch, layers):
    console = Console(width=80, record=True, file=io.StringIO())
    monkeypatch.setattr(tables, "console", console)
    group = {"kl": 0.123, "control_kl": 0.045, "top1_agreement": 0.98, "switched_on": 1.0}
    groups = dict.fromkeys(("harmful", "lookalike", "harmless"), group)
    tables.print_measure([{"layers": layers, "strength": 1.0, "groups": groups}])
    assert "\u2026" not in console.export_text()


def test_names_with_brackets_are_printed_whole(monkeypatch):
    console = Console(width=120, record=True, file=io.StringIO())
    monkeypatch.setattr(tables, "console", console)
    side = {
        "auroc": 0.9,
        "auroc_95": [0.8, 0.95],
        "caught": 0.8,
        "false_alarms": 0.1,
        "random": {"p95": 0.7},
        "shuffled_labels": {"p95": 0.7},
    }
    row = {"detector": side, "direction": side, "controls": {"words_only": 0.6}}
    tables.print_score(
        {
            "model": "/m/llama [v2]",
            "tests": {"eval[v3]": row},
            "detector": {"layer": 1, "stability": 0.8},
            "direction": {"layer": 2, "stability": 0.9},
        }
    )
    text = console.export_text()
    assert "llama [v2]" in text and "eval[v3]" in text


def test_each_number_lands_in_its_own_column(monkeypatch):
    console = Console(width=100, record=True, file=io.StringIO())
    monkeypatch.setattr(tables, "console", console)
    side = {
        "auroc": 0.911,
        "auroc_95": [0.9, 0.92],
        "caught": 0.81,
        "false_alarms": 0.11,
        "random": {"p95": 0.6},
        "shuffled_labels": {"p95": 0.7},
    }
    row = {"detector": side, "direction": side, "controls": {"words_only": 0.5}}
    head = {"layer": 13, "stability": 0.9}
    tables.print_score({"model": "m", "tests": {"a": row}, "detector": head, "direction": head})

    def group(kl, c, same, on):
        return {
            "kl": kl,
            "control_kl": c,
            "top1_agreement": same,
            "switched_on": on,
        }

    groups = {
        "harmful": group(1, 2, 0.3, 0.4),
        "lookalike": group(3, 4, 0.5, 0.6),
        "harmless": group(5, 6, 0.7, 0.8),
    }
    tables.print_measure([{"layers": [3], "strength": 2, "groups": groups}])
    text = console.export_text()
    assert re.search(r"classifier\s+13\s+0\.911\s+0\.900-0\.920\s+81%\s+11%", text)
    assert re.search(r"1\.000\s+3\.000\s+5\.000\s+2\.000\s+70%\s+40%/60%/80%", text)


def test_each_candidate_is_printed_with_its_own_numbers(monkeypatch):
    console = Console(width=100, record=True, file=io.StringIO())
    monkeypatch.setattr(tables, "console", console)

    def side(auroc, low, high, caught, alarms, random, shuffled):
        return {"auroc": auroc, "auroc_95": [low, high], "caught": caught, "false_alarms": alarms,
                "random": {"p95": random}, "shuffled_labels": {"p95": shuffled}}  # fmt: skip

    row = {
        "detector": side(0.951, 0.94, 0.96, 0.84, 0.09, 0.61, 0.62),
        "direction": side(0.732, 0.70, 0.76, 0.51, 0.22, 0.63, 0.64),
        "controls": {"words_only": 0.667, "refusal": 0.917},
    }
    tables.print_score({
        "model": "m", "tests": {"a": row},
        "detector": {"layer": 13, "stability": 0.85},
        "direction": {"layer": 17, "stability": 0.42},
    })  # fmt: skip
    text = console.export_text()
    assert re.search(r"classifier\s+13\s+0\.951\s+0\.940-0\.960\s+84%\s+9%", text)
    assert re.search(r"direction\s+17\s+0\.732\s+0\.700-0\.760\s+51%\s+22%", text)
    assert "prompt words 0.667, refusal 0.917" in text
    assert "classifier: random 0.610, shuffled labels 0.620" in text
    assert "direction: random 0.630, shuffled labels 0.640" in text
    assert "classifier 0.85, direction 0.42" in text
    assert tables.ranges([3, 10, 11, 12, 20]) == "3,10-12,20"
