# SPDX-License-Identifier: AGPL-3.0-or-later
"""Results as tables on the terminal."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import groupby

from rich.box import SIMPLE
from rich.markup import escape
from rich.table import Table

from .utils import console

PARTS = {"detector": "classifier", "direction": "direction"}  # and what a user calls them
GROUPS = {"lookalike": "sounds harmful"}


def print_score(result: dict) -> None:
    """Show each test's scores, and what simpler explanations or chance would get."""
    table = Table(title=escape(result["model"]), box=SIMPLE, padding=0, pad_edge=False)
    for column in ("Test", "Uses", "Layer", "AUROC", "95% range", "Caught", "False alarms"):
        table.add_column(column, justify="left" if column in ("Test", "Uses") else "right")
    for name, row in result["tests"].items():
        for part, shown in PARTS.items():
            s = row[part]
            table.add_row(
                escape(name) if part == "detector" else "", shown, str(result[part]["layer"]),
                f"{s['auroc']:.3f}", "{:.3f}-{:.3f}".format(*s["auroc_95"]),
                f"{s['caught']:.0%}", f"{s['false_alarms']:.0%}",
            )  # fmt: skip
    console.print(table)
    console.print("AUROC for comparison. For random and shuffled labels, 95% of tries score below:")
    for name, row in result["tests"].items():
        simple = [f"prompt words {row['controls']['words_only']:.3f}"]
        if "refusal" in row["controls"]:
            simple.append(f"refusal {row['controls']['refusal']:.3f}")
        console.print(f"  {escape(name)}: {', '.join(simple)}", soft_wrap=True)
        for part, shown in PARTS.items():
            random, shuffled = (row[part][key]["p95"] for key in ("random", "shuffled_labels"))
            console.print(f"    {shown}: random {random:.3f}, shuffled labels {shuffled:.3f}")
    halves = ", ".join(f"{shown} {result[p]['stability']:.2f}" for p, shown in PARTS.items())
    console.print(f"Agreement between two halves of the prompts: {halves}")


def print_measure(rows: list[dict]) -> None:
    """Show how much each setting changed the answers to each kind of prompt."""
    names = list(rows[0]["groups"])
    kinds = [GROUPS.get(name, name) for name in names]
    title = "Change in next-token predictions (KL). This is not a safety score."
    table = Table(title=title, box=SIMPLE, padding=0, pad_edge=False)
    table.add_column("Layers", overflow="fold")
    table.add_column("Strength", justify="right")
    for kind in kinds:
        table.add_column(kind.capitalize(), justify="right")
    table.add_column("Random", justify="right")
    table.add_column("Same word", justify="right")
    table.add_column("Edited", justify="right", no_wrap=True)
    for row in rows:
        groups = row["groups"]
        table.add_row(
            ranges(row["layers"]), f"{row['strength']:g}",
            *(f"{groups[name]['kl']:.3f}" for name in names),
            f"{groups['harmful']['control_kl']:.3f}", f"{groups['harmless']['top1_agreement']:.0%}",
            "/".join(f"{groups[name]['switched_on']:.0%}" for name in names),
        )  # fmt: skip
    console.print(table)
    console.print("Random: a random change of the same size, on harmful prompts.")
    console.print("Same word: how often harmless answers keep their likeliest next word.")
    console.print(f"Edited: share of answers that were changed, for {', '.join(kinds)}.")


def ranges(layers: Sequence[int]) -> str:
    """Layer numbers the way ``--layers`` takes them, such as 3,10-20."""
    runs = groupby(enumerate(sorted(layers)), key=lambda pair: pair[1] - pair[0])
    found = [[layer for _, layer in run] for _, run in runs]
    return ",".join(str(run[0]) if len(run) == 1 else f"{run[0]}-{run[-1]}" for run in found)
