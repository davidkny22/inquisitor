# SPDX-License-Identifier: AGPL-3.0-or-later
"""The direction files that come with the repository load, and are what they say."""

from pathlib import Path

import pytest
import torch

from inquisitor import load_directions

FILES = sorted((Path(__file__).parent.parent / "directions").glob("*.safetensors"))


@pytest.mark.parametrize("path", FILES, ids=lambda path: path.stem)
def test_a_shipped_file_holds_directions_free_of_refusal(path):
    for variant in ("directions", "detector"):
        found = load_directions(path, variant)
        assert found.layers == list(range(len(found.layers))) and (found.gap > 0).all()
        lengths = found.vectors.norm(dim=-1)
        torch.testing.assert_close(lengths, torch.ones_like(lengths), atol=1e-4, rtol=0)
        assert (found.vectors @ found.extra["refusal"].mT).abs().max() < 1e-4
        assert found.info["refusal_removed"] and len(found.info["model_commit"]) == 40


def test_there_are_shipped_files():
    assert FILES
