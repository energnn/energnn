#
# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
#
from __future__ import annotations

import threading
import time

import jax
import numpy as np
import optax
import pytest
from flax import nnx

from energnn.graph import GraphStructure
from energnn.model.ready_to_use import TinyRecurrentEquivariantGNN
from energnn.problem import PrefetchLoader, ProblemLoader
from energnn.problem.example import LinearSystemProblemLoader
from energnn.trainer import Trainer


class ItemLoader(ProblemLoader):
    """Loader of plain items, which is its own iterator as most loaders are.

    With a seed, each pass draws a new order from the loader's own random generator, as a shuffled loader does. An item
    that is an exception is raised in its turn. Each batch takes ``delay`` seconds to build.
    """

    def __init__(self, items: list, seed: int | None = None, delay: float = 0.0):
        self.items = items
        self.rng = None if seed is None else np.random.default_rng(seed)
        self.delay = delay
        self.order: list[int] = []
        self.position = 0

    def __iter__(self) -> ItemLoader:
        self.order = list(range(len(self.items))) if self.rng is None else self.rng.permutation(len(self.items)).tolist()
        self.position = 0
        return self

    def __next__(self):
        time.sleep(self.delay)
        if self.position == len(self.order):
            raise StopIteration
        item = self.items[self.order[self.position]]
        self.position += 1
        if isinstance(item, Exception):
            raise item
        return item

    def __len__(self) -> int:
        return len(self.items)

    @property
    def context_structure(self) -> GraphStructure:
        raise NotImplementedError

    @property
    def decision_structure(self) -> GraphStructure:
        raise NotImplementedError


def prefetch_threads() -> set[threading.Thread]:
    return {thread for thread in threading.enumerate() if thread.name == "energnn-prefetch"}


def test_each_pass_yields_the_batches_of_one_pass_of_the_loader():
    """Same batches in the same order as the wrapped loader, pass after pass: each pass calls the loader's __iter__ once,
    which here draws a new order."""
    expected = ItemLoader(list(range(20)), seed=0)
    loader = PrefetchLoader(ItemLoader(list(range(20)), seed=0), size=2)

    for _ in range(3):
        assert list(loader) == list(expected)


def test_next_without_iter_starts_a_pass():
    """As with a loader that is its own iterator, next() on a new loader starts a pass, which then ends as usual."""
    loader = PrefetchLoader(ItemLoader([0, 1, 2]), size=2)

    assert [next(loader) for _ in range(3)] == [0, 1, 2]
    with pytest.raises(StopIteration):
        next(loader)


def test_an_error_of_the_loader_is_raised_in_place_of_its_batch():
    loader = PrefetchLoader(ItemLoader([0, 1, 2, ValueError("cannot build batch 3"), 4]), size=2)

    received = []
    with pytest.raises(ValueError, match="cannot build batch 3"):
        for batch in loader:
            received.append(batch)

    assert received == [0, 1, 2]


def test_a_pass_after_an_unfinished_one_yields_every_batch():
    """A new pass waits for the thread of the unfinished one, which may be building a batch, before it resets the
    wrapped loader: otherwise that thread would take a batch of the new pass."""
    loader = PrefetchLoader(ItemLoader(list(range(6)), delay=0.02), size=2)

    assert next(iter(loader)) == 0
    assert list(loader) == list(range(6))


def test_close_ends_the_pass_and_its_thread():
    threads_before = prefetch_threads()
    loader = PrefetchLoader(ItemLoader(list(range(6)), delay=0.02), size=2)
    assert next(iter(loader)) == 0

    loader.close()

    assert not prefetch_threads() - threads_before
    with pytest.raises(StopIteration):
        next(loader)


def test_training_on_prefetched_batches_gives_the_same_model():
    """Prefetching changes when batches are built, not what is learned: training ends in the same state, bit for bit.
    Validation runs during each epoch, while the background thread builds the next training batches."""

    def trained_state(prefetch: bool) -> list[jax.Array]:
        loader = LinearSystemProblemLoader(seed=0, dataset_size=8, batch_size=2)
        val_loader = LinearSystemProblemLoader(seed=1, dataset_size=4, batch_size=2)
        model = TinyRecurrentEquivariantGNN(in_structure=loader.context_structure, out_structure=loader.decision_structure)
        trainer = Trainer(model=model, gradient_transformation=optax.adam(1e-2))
        trainer.train(
            train_loader=PrefetchLoader(loader) if prefetch else loader,
            val_loader=val_loader,
            n_epochs=2,
            eval_period=2,
            progress_bar=False,
        )
        return jax.tree.leaves(nnx.state(model))

    for value, reference in zip(trained_state(prefetch=True), trained_state(prefetch=False), strict=True):
        np.testing.assert_array_equal(value, reference)


@pytest.mark.parametrize("loop", ["train", "eval"])
def test_an_error_in_a_step_stops_the_background_thread(loop: str):
    """The trainer stops the background thread before the error leaves it: otherwise the thread would go on taking
    batches from the wrapped loader, and steal them from the next pass over that loader."""
    source = LinearSystemProblemLoader(dataset_size=20, batch_size=2)
    batches = list(source)
    loader = PrefetchLoader(ItemLoader(batches[:2] + [None] + batches[3:]), size=2)  # no step can use the third batch
    model = TinyRecurrentEquivariantGNN(in_structure=source.context_structure, out_structure=source.decision_structure)
    trainer = Trainer(model=model, gradient_transformation=optax.adam(1e-2))
    threads_before = prefetch_threads()

    with pytest.raises(AttributeError):
        if loop == "train":
            trainer.train(train_loader=loader, n_epochs=1, progress_bar=False)
        else:
            trainer.eval(loader)

    assert not prefetch_threads() - threads_before
