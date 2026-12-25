# SPDX-License-Identifier: AGPL-3.0-or-later
import weakref

import pytest
import torch

from inquisitor import utils
from inquisitor.utils import InquisitorError, digest, in_batches, logistic, parse_layers


def test_batches_shrink_until_they_fit():
    sizes = []

    def run(batch):
        sizes.append(len(batch))
        if len(batch) > 3:
            raise torch.OutOfMemoryError
        return list(batch)

    out = list(in_batches(list(range(20)), run))
    assert [x for part in out for x in part] == list(range(20))
    assert sizes[:3] == [8, 4, 2] and max(sizes[2:]) == 2


def test_batches_grow_to_fill_the_gpu_that_holds_the_model(monkeypatch):
    cuda, sizes, gpu = torch.cuda, [], torch.device("cuda:1")

    def only_there(value):
        def read(device=None):
            assert device == gpu
            return value

        return read

    monkeypatch.setattr(utils, "forbid_shared_memory", lambda: None)
    monkeypatch.setattr(cuda, "reset_peak_memory_stats", only_there(None))
    monkeypatch.setattr(cuda, "memory_allocated", only_there(1000))
    monkeypatch.setattr(cuda, "memory_reserved", only_there(1000))
    monkeypatch.setattr(cuda, "mem_get_info", only_there((400, 10_000)))
    monkeypatch.setattr(cuda, "max_memory_allocated", only_there(1000 + 8 * 10))  # 10 per item
    known = {}

    def run(count):
        list(in_batches(range(count), lambda b: sizes.append(len(b)), known=known, device=gpu))

    run(100)
    assert sizes == [8, 34, 34, 24]
    run(50)
    assert sizes[4:] == [34, 16]


def test_running_out_with_one_prompt_is_a_clear_error():
    def run(_batch):
        raise torch.OutOfMemoryError

    with pytest.raises(InquisitorError, match="4bit"):
        list(in_batches([1, 2], run, 2))


def test_an_apple_gpu_running_out_shrinks_the_batch_and_other_errors_do_not():
    def full(batch):
        if len(batch) > 1:
            raise RuntimeError("MPS backend out of memory (MPS allocated: 1 GB)")
        return list(batch)

    assert [x for part in in_batches([1, 2, 3], full) for x in part] == [1, 2, 3]

    def broken(_batch):
        raise RuntimeError("shapes do not match")

    with pytest.raises(RuntimeError, match="shapes"):
        list(in_batches([1, 2, 3], broken))


def test_a_failed_batch_is_released_before_memory_is_freed(monkeypatch):
    class Held:
        pass

    held, alive = [], []

    def run(batch):
        tensors = Held()
        held.append(weakref.ref(tensors))
        if len(batch) > 1:
            raise torch.OutOfMemoryError
        return batch

    monkeypatch.setattr(utils, "free_memory", lambda: alive.append(held[-1]() is not None))
    list(in_batches([1, 2], run, 2))
    assert alive == [False]


def test_a_negative_batch_size_is_refused():
    with pytest.raises(InquisitorError, match="Batch size"):
        list(in_batches([1, 2, 3], list, -1))


def test_freeing_memory_covers_apple_gpus(monkeypatch):
    emptied = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: emptied.append(True))
    utils.free_memory()
    assert emptied


def test_layer_lists():
    layers = range(10)
    assert parse_layers("3", layers, []) == [3]
    assert parse_layers("1,4-6,5", layers, []) == [1, 4, 5, 6]
    assert parse_layers("all", layers, []) == list(range(10))
    assert parse_layers(None, layers, [7]) == [7]
    for wrong in ("12", "x", "5-2", "3,5-2", "0-999999999999999", ""):
        with pytest.raises(InquisitorError):
            parse_layers(wrong, layers, [])


def test_logistic_matches_sklearn():
    from sklearn.linear_model import LogisticRegression

    torch.manual_seed(0)
    x, y = torch.randn(120, 48), torch.cat([torch.ones(60), torch.zeros(60)])
    x[:60, 5] += 2
    weights, intercept = logistic(x, y, ridge=1.0)
    expected = LogisticRegression(max_iter=5000, tol=1e-8).fit(x.numpy(), y.numpy())
    torch.testing.assert_close(
        weights, torch.from_numpy(expected.coef_[0]).float(), atol=2e-3, rtol=1e-2
    )
    assert abs(intercept.item() - expected.intercept_[0]) < 1e-2


def test_digests_depend_on_every_value_and_on_shape():
    x = torch.zeros(2, 3)
    swapped = torch.tensor([[1.0, 0, 0], [0, 0, 0]]), torch.tensor([[0.0, 1, 0], [0, 0, 0]])
    assert len({digest(x), digest(x.reshape(3, 2)), *map(digest, swapped)}) == 4
