# SPDX-License-Identifier: AGPL-3.0-or-later
import pytest
import torch
from sklearn.metrics import roc_auc_score

from inquisitor.stats import auroc, auroc_interval, best_threshold, cohens_d


def test_auroc_matches_sklearn_with_ties():
    a, b = torch.randint(0, 6, (40,)).float() + 1, torch.randint(0, 6, (30,)).float()
    expected = roc_auc_score([1] * 40 + [0] * 30, torch.cat([a, b]).numpy())
    assert auroc(a, b) == pytest.approx(expected, abs=1e-6)


def test_interval_contains_the_estimate():
    torch.manual_seed(0)
    a, b = torch.randn(60) + 1, torch.randn(60)
    low, high = auroc_interval(a, b)
    assert low < auroc(a, b) < high and 0.1 < high - low < 0.2  # about 4 standard errors


def test_interval_matches_a_plain_bootstrap():
    """The same quantity, resampled the slow way with other random numbers."""
    torch.manual_seed(0)
    a, b = torch.randn(40).round(decimals=1) + 0.8, torch.randn(30).round(decimals=1)
    draws = []
    for _ in range(4000):
        x, y = a[torch.randint(40, (40,))], b[torch.randint(30, (30,))]
        wins = (x[:, None] > y).float() + 0.5 * (x[:, None] == y).float()
        draws.append(wins.mean())
    expected = torch.stack(draws).quantile(torch.tensor([0.025, 0.975])).tolist()
    assert auroc_interval(a, b) == pytest.approx(expected, abs=0.015)


def test_effect_size_by_hand():
    assert cohens_d(torch.tensor([3.0, 4, 5]), torch.tensor([0.0, 1, 2])) == pytest.approx(3.0)


@pytest.mark.parametrize("a,b,cut", [([3, 4, 5], [0, 1, 2], 2.5), ([1, 4, 5, 6], [0, 2, 3], 3.5)])
def test_threshold_by_hand(a, b, cut):
    a, b = torch.tensor(a).float(), torch.tensor(b).float()
    assert best_threshold(a, b) == cut


def test_threshold_is_the_best_of_every_cut():
    torch.manual_seed(1)
    a, b = torch.randint(0, 9, (50,)).float() + 2, torch.randint(0, 9, (30,)).float()

    def accuracy(cut):
        return ((a > cut).float().mean() + (b <= cut).float().mean()).item()

    best = max(accuracy(cut / 4) for cut in range(-4, 50))
    assert accuracy(best_threshold(a, b)) == pytest.approx(best)
