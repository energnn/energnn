# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0

from __future__ import annotations

import queue
import threading
from collections.abc import Iterator

from energnn.graph import GraphStructure
from .batch import ProblemBatch
from .loader import ProblemLoader

_END = object()  # put in the queue after the last batch of a pass


class _Failure:
    """An exception raised by the wrapped loader while building a batch, handed over to the training loop."""

    def __init__(self, error: BaseException):
        self.error = error


class PrefetchLoader(ProblemLoader):
    """Problem loader that builds the next batches of another loader in a background thread.

    In the training loop, each step otherwise also pays for building its batch. With this wrapper, a background thread
    iterates the wrapped loader and keeps its next batches ready, so that building a batch overlaps with the training
    step. Building overlaps where one of the two threads does not need Python's global lock: while the step waits on
    the device, as on GPU, or while the loader runs code that releases the lock, such as NumPy or file reading. A step
    then saves up to the time its batch took to build. A pure-Python loader next to a step that is itself mostly Python
    work, such as a small model on CPU, saves nothing. The batches and their order are those of the wrapped loader, and
    each pass over this loader is one pass over the wrapped loader (one call to its ``__iter__``), so training sees
    exactly the same data.

    .. code-block:: python

        trainer.train(train_loader=PrefetchLoader(train_loader), ...)

    The wrapped loader then runs at the same time as the training step, in another thread:

    - it must not share a random number generator, such as NumPy's global one, with the training loop or with the
      validation loader;
    - JAX settings made with context managers, such as ``jax.default_device``, do not apply in the background thread;
    - batches built ahead stay in memory, on the device if the wrapped loader puts them there: up to ``size + 1``
      besides the batch in use.

    When a step fails, ``Trainer.train`` and ``Trainer.eval`` stop the background thread before raising the error. A
    loop of your own that leaves a pass unfinished should call :meth:`close`.

    :param loader: Problem loader whose batches are built ahead.
    :param size: Number of built batches waiting to be used. The background thread may hold one more while it waits
        for room.
    """

    def __init__(self, loader: ProblemLoader, size: int = 2):
        self._pass: _Pass | None = None  # set first, for __del__ if the check below fails
        if size < 1:
            raise ValueError(f"size must be at least 1, got {size}")
        self.loader = loader
        self.size = size

    def __iter__(self) -> PrefetchLoader:
        """Starts a pass: calls ``__iter__`` on the wrapped loader, then builds its batches in a background thread.

        A pass left unfinished is closed first (see :meth:`close`), so that two threads never use the wrapped loader at
        the same time.

        :returns: This loader.
        """
        self.close()
        self._pass = _Pass(iter(self.loader), self.size)
        return self

    def __next__(self) -> ProblemBatch:
        """Returns the next batch of the current pass, waiting until it is built. Starts a pass if none was started.

        :raises StopIteration: At the end of the pass, or after :meth:`close`.
        :raises Exception: The exception raised by the wrapped loader while building this batch.
        """
        if self._pass is None:
            self._pass = _Pass(iter(self.loader), self.size)
        return self._pass.next()

    def __len__(self) -> int:
        """Number of batches per pass, that of the wrapped loader."""
        return len(self.loader)

    @property
    def context_structure(self) -> GraphStructure:
        """Structure of the context graphs, that of the wrapped loader."""
        return self.loader.context_structure

    @property
    def decision_structure(self) -> GraphStructure:
        """Structure of the decision graphs, that of the wrapped loader."""
        return self.loader.decision_structure

    def close(self) -> None:
        """Stops the current pass, for a training loop that leaves it unfinished.

        Waits until the wrapped loader has finished the batch it may be building, and drops the batches built ahead.
        ``next`` then raises ``StopIteration`` until a new pass starts with ``iter``.
        """
        if self._pass is not None:
            self._pass.close()

    def __del__(self) -> None:
        if self._pass is not None:
            self._pass.stop()


class _Pass:
    """One pass over a loader, whose batches a background thread puts in a bounded queue."""

    def __init__(self, iterator: Iterator[ProblemBatch], size: int):
        self._queue: queue.Queue = queue.Queue(maxsize=size)
        self._stop = threading.Event()
        self._finished = False
        # The thread holds the iterator, the queue and the event, not the loader: dropping the loader stops it.
        self._thread = threading.Thread(
            target=_build_batches, args=(iterator, self._queue, self._stop), name="energnn-prefetch", daemon=True
        )
        self._thread.start()

    def next(self) -> ProblemBatch:
        if self._finished:
            raise StopIteration
        item = self._queue.get()
        if item is _END:
            self._finished = True
            raise StopIteration
        if isinstance(item, _Failure):
            self._finished = True
            raise item.error
        return item

    def stop(self) -> None:
        """Asks the thread to stop, without waiting for it."""
        self._stop.set()

    def close(self) -> None:
        """Stops the thread, waits for it to end, and drops the batches built ahead."""
        self._stop.set()
        self._thread.join()
        self._finished = True
        while not self._queue.empty():
            self._queue.get_nowait()


def _build_batches(iterator: Iterator[ProblemBatch], out: queue.Queue, stop: threading.Event) -> None:
    """Body of the background thread: puts the batches of ``iterator`` in ``out``, then the end marker, until ``stop``.

    It calls ``next`` on the iterator, never ``iter``: a loader is often its own iterator, and ``iter`` would start
    another pass, reshuffling a shuffled loader a second time.
    """

    def put(item: object) -> bool:  # waits for room; False once asked to stop
        while not stop.is_set():
            try:
                out.put(item, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    while not stop.is_set():
        try:
            batch = next(iterator)
        except StopIteration:
            put(_END)
            return
        except BaseException as error:  # raised again in the training loop, in place of this batch
            put(_Failure(error))
            return
        if not put(batch):
            return
        del batch  # not kept alive while the next batch is built
