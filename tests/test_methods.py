# SPDX-License-Identifier: AGPL-3.0-or-later
import pytest
import torch

from inquisitor.methods import check_method, find, main_variation, project_away, whitened_svd
from inquisitor.stats import auroc
from inquisitor.utils import InquisitorError, unit


def planted(n=200, hidden=48, noisy=0, signal=1.5, seed=0):
    """Two classes that differ along axis 5, with huge harmless variation on some axes."""
    torch.manual_seed(seed)
    scale = torch.ones(hidden)
    scale[20 : 20 + noisy] = 30
    good, bad = torch.randn(n, hidden) * scale, torch.randn(n, hidden) * scale
    bad[:, 5] += signal
    return bad, good


@pytest.mark.parametrize("method", ["mean_diff", "probe", "whitened_svd"])
def test_methods_find_a_planted_direction_and_its_sign(method):
    bad, good = planted(n=1000, signal=6)
    d = find(method, bad[:, None], good[:, None])[0, 0]
    assert d[5] > 0.9
    flipped = find(method, good[:, None], bad[:, None])[0, 0]
    assert flipped[5] < -0.9


def test_whitening_ignores_loud_harmless_variation():
    bad, good = planted(signal=6, noisy=4)
    simple = find("mean_diff", bad[:, None], good[:, None])[0, 0]
    white = whitened_svd(bad, good)[0]
    assert abs(white[5]) > abs(simple[5]) and white[5] > 0.8


def test_several_directions_come_back_orthonormal():
    bad, good = planted()
    bad[:100, 9] += 8
    d = whitened_svd(bad, good, k=3)
    torch.testing.assert_close(d @ d.T, torch.eye(3), atol=1e-5, rtol=0)


def test_project_away_clears_the_unwanted_span():
    v, unwanted = unit(torch.randn(3, 2, 16)), unit(torch.randn(3, 2, 16))
    cleaned = project_away(v, unwanted)
    assert (cleaned @ unwanted.mT).abs().max() < 1e-5
    eye = torch.eye(2).expand(3, 2, 2)
    torch.testing.assert_close(cleaned @ cleaned.mT, eye, atol=1e-5, rtol=0)
    with pytest.raises(InquisitorError, match="Nothing is left"):
        project_away(unwanted[:, :1], unwanted)


def test_main_variation_finds_the_loudest_directions():
    x = torch.randn(200, 2, 64)
    x[:, 0, 7] *= 40
    x[:, 1, 9] *= 40
    found = main_variation(x, 2)
    assert found.shape == (2, 2, 64)
    torch.testing.assert_close(found @ found.mT, torch.eye(2).expand(2, 2, 2), atol=1e-4, rtol=0)
    assert found[0, :, 7].norm() > 0.99 and found[1, :, 9].norm() > 0.99
    assert main_variation(x, 500).shape[1] == 8  # never more than an eighth of the space


def test_main_variation_never_makes_up_directions():
    """Ten states that vary in only two ways, however many directions are asked for."""
    torch.manual_seed(0)
    plane = torch.linalg.qr(torch.randn(64, 2)).Q.T
    x = (torch.randn(10, 2) @ plane)[:, None] * 100
    found = main_variation(x, 6)[0]
    assert found.shape == (6, 64)
    assert found.norm(dim=1).tolist() == pytest.approx([1, 1, 0, 0, 0, 0])
    torch.testing.assert_close(found[:2] @ plane.T @ plane, found[:2], atol=1e-5, rtol=0)
    assert main_variation(x, 0).shape == (1, 0, 64)
    with pytest.raises(InquisitorError, match="0 or more"):
        main_variation(x, -1)


def test_project_away_removes_only_the_span_it_was_given():
    axes = torch.eye(8)
    repeated, empty = axes[[0, 0]][None], torch.zeros(1, 2, 8)
    torch.testing.assert_close(project_away(axes[[1]][None], repeated), axes[[1]][None])
    torch.testing.assert_close(project_away(axes[[1]][None], empty), axes[[1]][None])


def test_directions_that_collapse_onto_each_other_are_refused():
    axes = torch.eye(8)
    vectors = torch.stack([axes[0], unit(axes[0] + axes[1])])[None]
    with pytest.raises(InquisitorError, match="Nothing is left"):
        project_away(vectors, axes[1][None, None])


@pytest.mark.parametrize("k", [0, -1, 11])
def test_whitened_svd_refuses_more_directions_than_there_are(k):
    with pytest.raises(InquisitorError):
        whitened_svd(torch.randn(10, 16), torch.randn(12, 16), k=k)


def test_impossible_methods_are_refused_before_any_work():
    check_method("whitened_svd", 3)
    for method, k in (("mean_diff", 2), ("probe", 2), ("whitened_svd", 0), ("nothing", 1)):
        with pytest.raises(InquisitorError):
            check_method(method, k)


def test_identical_harmful_states_give_only_one_direction():
    torch.manual_seed(0)
    harmless = torch.randn(20, 16)
    harmful = (torch.randn(16) + 3).repeat(10, 1)
    with pytest.raises(InquisitorError):
        whitened_svd(harmful, harmless, k=3)


def test_the_probe_reads_ordinary_activations():
    """Activations differ hugely in scale from one dimension to the next."""
    torch.manual_seed(0)
    scale = torch.full((48,), 10.0)
    scale[5] = 0.01

    def answers(count, harm):
        x = torch.randn(count, 48) * scale
        x[:, 5] += harm
        return x

    d = find("probe", answers(200, 0.04)[:, None], answers(200, 0)[:, None])[0, 0]
    assert auroc(answers(500, 0.04) @ d, answers(500, 0) @ d) > 0.9


def test_whitened_directions_are_turned_back():
    """Two dimensions that move together: the harm shows in their difference."""
    torch.manual_seed(0)
    v1, v2 = torch.zeros(16), torch.zeros(16)
    v1[0], v1[1] = 2**-0.5, 2**-0.5
    v2[0], v2[1] = 2**-0.5, -(2**-0.5)

    def answers(count):
        x = torch.randn(count, 16)
        x += (x @ v1)[:, None] * (200**0.5 - 1) * v1
        x += (x @ v2)[:, None] * (0.5**0.5 - 1) * v2
        return x

    harmful = answers(400) + 20 * v1 + 3 * v2
    d = find("whitened_svd", harmful[:, None], answers(400)[:, None])[0, 0]
    assert d @ v2 > 0.99
