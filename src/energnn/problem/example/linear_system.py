# Copyright (c) 2025, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0

import copy
from copy import deepcopy

import jax.numpy as jnp
import numpy as np
import pandas as pd
from omegaconf import DictConfig

from energnn.converter import Converter, ElementsConverter
from energnn.graph import Graph, GraphShape, GraphStructure, JaxBackend, NumpyBackend, collate_graphs
from ..batch import ProblemBatch
from ..loader import ProblemLoader
from ..problem import Problem


class _LineElementsConverter(ElementsConverter):
    """Extracts one hyper-edge per line from the strictly upper-triangular part of ``B``."""

    def _get_table(self, *, B: np.ndarray, P: np.ndarray) -> pd.DataFrame:
        rows, cols = np.nonzero(np.triu(B, k=1))
        return pd.DataFrame({"from": rows, "to": cols, "susceptance": -B[rows, cols]})


class _BusElementsConverter(ElementsConverter):
    """Extracts one hyper-edge per bus, with its active power injection."""

    def _get_table(self, *, B: np.ndarray, P: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame({"id": np.arange(P.shape[0]), "active_power_injection": P})


class _OracleBusElementsConverter(ElementsConverter):
    """Extracts one hyper-edge per bus, carrying the solution phase angle."""

    def _get_table(self, *, theta: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame({"phase_angle": theta})


class LinearSystemContextConverter(Converter):
    """Converts a DC linear system ``(B, P)`` into a context :class:`energnn.graph.Graph`."""

    def __init__(self):
        self.elements_converter_dict = {
            "line": _LineElementsConverter(port_list=["from", "to"], feature_list=["susceptance"]),
            "bus": _BusElementsConverter(port_list=["id"], feature_list=["active_power_injection"]),
        }


class LinearSystemOracleConverter(Converter):
    """Converts the solution vector ``theta`` into an oracle :class:`energnn.graph.Graph`.

    Oracles only carry features: their hyper-edges have no ports, hence no address registry.
    """

    def __init__(self):
        self.elements_converter_dict = {
            "bus": _OracleBusElementsConverter(port_list=None, feature_list=["phase_angle"]),
        }


LINEAR_SYSTEM_CONTEXT_STRUCTURE = LinearSystemContextConverter().get_structure()
LINEAR_SYSTEM_DECISION_STRUCTURE = LinearSystemOracleConverter().get_structure()


class LinearSystemProblemBatch(ProblemBatch):
    __test__ = False

    def __init__(self, *, context: Graph, oracle: Graph):
        self.context = context
        self.oracle = oracle

        zero_decision = copy.deepcopy(oracle)
        # Vérifier opération
        zero_decision.feature_flat_array = 0.0 * zero_decision.feature_flat_array
        self.zero_decision = zero_decision

    @property
    def decision_structure(self) -> GraphStructure:
        return LINEAR_SYSTEM_DECISION_STRUCTURE

    @property
    def context_structure(self) -> GraphStructure:
        return LINEAR_SYSTEM_CONTEXT_STRUCTURE

    def get_context(self, step_with_metrics: bool = False, step: int | None = None) -> tuple[Graph, dict]:
        """Returns the context :class:`Graph` :math:`x`."""
        return deepcopy(self.context), {}

    def get_oracle(self, step_with_metrics: bool = False) -> tuple[Graph, dict]:
        r"""Returns the ground truth :class:`Graph` :math:`y^{\star}(x)`."""
        return deepcopy(self.oracle), {}

    def get_zero_decision(self, step_with_metrics: bool = False) -> tuple[Graph, dict]:
        """Returns a decision filled with zeros."""
        return deepcopy(self.zero_decision), {}

    def get_gradient(
        self, decision: Graph, cfg: DictConfig | None = None, step_with_metrics: bool = False, step: int | None = None
    ) -> tuple[Graph, dict]:
        r"""Returns the gradient :class:`Graph` :math:`\nabla_y f(y;x) = y - y^{\star}(x)`."""
        # gradient = decision.to_numpy_graph()
        gradient = deepcopy(decision)
        gradient.feature_flat_array = gradient.feature_flat_array - self.oracle.feature_flat_array
        # jax_gradient = Graph.from_numpy_graph(gradient)
        return gradient, {}

    def get_score(
        self, decision: Graph, cfg: DictConfig | None = None, step_with_metrics: bool = False, step: int | None = None
    ) -> tuple[list[float], dict]:
        """Returns the mean-squared error of the decision :class:`Graph` with regard to the oracle :class:`Graph`."""
        # gradient = decision.to_numpy_graph()
        gradient = deepcopy(decision)
        gradient.feature_flat_array = gradient.feature_flat_array - self.oracle.feature_flat_array
        objective = jnp.nanmean(jnp.square(gradient.feature_flat_array), axis=1)
        return objective.tolist(), {}

    def save(self, *, path: str) -> None:
        pass


class LinearSystemProblem(Problem):
    __test__ = False

    def __init__(self, *, context: Graph, oracle: Graph):
        self.context = context
        self.oracle = oracle

        zero_decision = copy.deepcopy(oracle)
        zero_decision.feature_flat_array = 0.0 * zero_decision.feature_flat_array
        self.zero_decision = zero_decision

    @property
    def decision_structure(self) -> GraphStructure:
        return LINEAR_SYSTEM_DECISION_STRUCTURE

    @property
    def context_structure(self) -> GraphStructure:
        return LINEAR_SYSTEM_CONTEXT_STRUCTURE

    def get_context(self, step_with_metrics: bool = False, step: int | None = None) -> tuple[Graph, dict]:
        """Returns the context :class:`Graph` :math:`x`."""
        return deepcopy(self.context), {}

    def get_oracle(self, step_with_metrics: bool = False) -> tuple[Graph, dict]:
        r"""Returns the ground truth :class:`Graph` :math:`y^{\star}(x)`."""
        return deepcopy(self.oracle), {}

    def get_zero_decision(self, step_with_metrics: bool = False) -> tuple[Graph, dict]:
        """Returns a decision filled with zeros."""
        return deepcopy(self.zero_decision), {}

    def get_gradient(
        self, decision: Graph, cfg: DictConfig | None = None, step_with_metrics: bool = False, step: int | None = None
    ) -> tuple[Graph, dict]:
        r"""Returns the gradient :class:`Graph` :math:`\nabla_y f(y;x) = y - y^{\star}(x)`."""
        # gradient = decision.to_numpy_graph()
        gradient = deepcopy(decision)
        gradient.feature_flat_array = gradient.feature_flat_array - self.oracle.feature_flat_array
        # jax_gradient = Graph.from_numpy_graph(gradient)
        return gradient, {}

    def get_score(
        self, decision: Graph, cfg: DictConfig | None = None, step_with_metrics: bool = False, step: int | None = None
    ) -> tuple[float, dict]:
        """Returns the mean-squared error of the decision :class:`Graph` with regard to the oracle :class:`Graph`."""
        # gradient = decision.to_numpy_graph()
        gradient = deepcopy(decision)
        gradient.feature_flat_array = gradient.feature_flat_array - self.oracle.feature_flat_array
        objective = jnp.nanmean(jnp.square(gradient.feature_flat_array))
        return float(objective), {}

    def save(self, *, path: str) -> None:
        pass


def _max_lines(n: int) -> int:
    """Largest number of lines a generated ``n``-bus system can have.

    A spanning tree (``n - 1`` lines) plus at most ``n - 1`` extra lines, capped by the
    complete graph for very small systems.
    """
    return min(2 * (n - 1), n * (n - 1) // 2)


def _draw_n_lines(n: int, rng=np.random) -> int:
    """Draw the number of lines of an ``n``-bus system, from ``rng`` (numpy's global generator by default).

    ``n - 1`` lines form a spanning tree, so the graph is always connected; the number of
    extra lines follows a ``Binomial(n - 1, 1/2)``, so the mean degree stays around 3 for any
    ``n`` (real power grids sit between 2.7 and 3.2), instead of the previous uniform draw
    up to the complete graph whose density tended to 1/2.
    """
    return min(n - 1 + int(rng.binomial(n - 1, 0.5)), _max_lines(n))


def _generate_sparse_linear_system(n, m, rng=np.random):
    """Generates sparse matrix B and vectors P and theta such that B theta = P for a DC network.

    The graph of ``B`` is always connected: the first ``n - 1`` lines form a random spanning
    path over all buses, the remaining ``m - (n - 1)`` are drawn among the free pairs.
    Random numbers come from ``rng``, numpy's global generator by default.
    """
    # Ensure connectivity by building a spanning tree first
    B = np.zeros((n, n))
    nodes = np.arange(n)
    rng.shuffle(nodes)
    u, v = nodes[:-1], nodes[1:]
    weights = rng.rand(n - 1) + 0.5
    B[u, v] = B[v, u] = -weights

    # Add remaining m - (n-1) edges among the still-free upper-triangular pairs
    iu, ju = np.triu_indices(n, k=1)
    free = np.flatnonzero(B[iu, ju] == 0)
    n_extra = min(m - (n - 1), free.size)
    if n_extra > 0:
        idx = rng.choice(free, n_extra, replace=False)
        weights = rng.rand(n_extra) + 0.5
        B[iu[idx], ju[idx]] = B[ju[idx], iu[idx]] = -weights

    # B is Laplacian matrix-like (off-diagonal < 0, diagonal = -sum(off-diagonal))
    # For a DC network: P = B * theta. B is the susceptance matrix.
    # To have a unique solution, we often fix one node's voltage (slack bus) or add some shunt conductance.
    # Here we'll add a small shunt to ensure invertibility if needed,
    # but the usual DC power flow has sum(P) = 0.
    # Let's make it more generic: B theta = P where B is the susceptance matrix.
    np.fill_diagonal(B, -B.sum(axis=1) + 0.1)  # 0.1 for shunt conductance to ground to ensure invertibility

    theta = rng.randn(n)
    P = B @ theta
    return B, P, theta


class LinearSystemProblemGenerator:
    __test__ = False
    """Generates random sparse, connected DC linear systems.

    Each system has ``n`` buses drawn uniformly in ``[2, n_max]`` and a number of lines drawn by
    :func:`_draw_n_lines`, so that the mean degree is about 3 like real power grids.
    """

    def __init__(self, *, seed: int = 0, n_max: int = 16):

        self.seed = seed
        self.n_max = n_max

        self.context_converter = LinearSystemContextConverter()
        self.oracle_converter = LinearSystemOracleConverter()

        # A generator of its own: numpy's global one is shared with any other code, such as a validation loader that
        # reseeds it, or a training loader building batches in another thread. A RandomState draws the same numbers as
        # the global generator seeded with the same seed.
        self.rng = np.random.RandomState(seed)

    def generate_problem(self, backend: JaxBackend | NumpyBackend | None = None) -> LinearSystemProblem:
        # The converters build graphs on a numpy backend: their shapes vary from one problem to
        # the next, and building them directly in jax would trigger one XLA compilation per new shape.
        if backend is None:
            backend = JaxBackend()
        n = self.rng.randint(2, self.n_max + 1)
        m = _draw_n_lines(n, self.rng)
        B, P, theta = _generate_sparse_linear_system(n, m, self.rng)

        context = self.context_converter(B=B, P=P)
        oracle = self.oracle_converter(theta=theta)

        if isinstance(backend, NumpyBackend):
            return LinearSystemProblem(context=context, oracle=oracle)
        return LinearSystemProblem(context=context.to_backend(backend), oracle=oracle.to_backend(backend))

    def generate_problem_batch(self, batch_size: int = 8) -> LinearSystemProblemBatch:

        context_list, oracle_list = [], []

        numpy_backend = NumpyBackend()
        for _ in range(batch_size):
            problem = self.generate_problem(backend=numpy_backend)
            context = problem.context
            oracle = problem.oracle
            context_list.append(context)
            oracle_list.append(oracle)

        max_context_shape = GraphShape(
            backend=numpy_backend,
            hyper_edge_sets={
                "line": np.array(_max_lines(self.n_max)),
                "bus": np.array(self.n_max),
            },
            addresses=np.array(self.n_max),
        )
        # Oracles carry no ports, hence an empty address registry.
        max_oracle_shape = GraphShape(
            backend=numpy_backend, hyper_edge_sets={"bus": np.array(self.n_max)}, addresses=np.array(0)
        )

        # Padding and collating are done in numpy (variable shapes are free there); the padded
        # batch has a fixed shape, so the final conversion to jax compiles only once.
        for context in context_list:
            context.pad(target_shape=max_context_shape)
        for oracle in oracle_list:
            oracle.pad(target_shape=max_oracle_shape)
        context_batch = collate_graphs(context_list).to_backend(JaxBackend())
        oracle_batch = collate_graphs(oracle_list).to_backend(JaxBackend())

        return LinearSystemProblemBatch(context=context_batch, oracle=oracle_batch)


class LinearSystemProblemLoader(ProblemLoader):
    __test__ = False

    def __init__(
        self,
        seed: int = 0,
        dataset_size: int = 32,
        batch_size: int = 8,
        n_max: int = 16,
        shuffle: bool = False,
    ):
        self.seed = seed
        self.dataset_size = dataset_size
        self.batch_size = batch_size
        self.n_max = n_max
        self.shuffle = shuffle
        self.len = dataset_size
        self.current_step = 0

        self.generator = LinearSystemProblemGenerator(seed=seed, n_max=n_max)
        # The loader resets its RNG at each epoch, so every epoch regenerates the exact same
        # batches: they are generated once and cached.
        self._batch_cache: list[LinearSystemProblemBatch] = []

    @property
    def decision_structure(self) -> GraphStructure:
        return LINEAR_SYSTEM_DECISION_STRUCTURE

    @property
    def context_structure(self) -> GraphStructure:
        return LINEAR_SYSTEM_CONTEXT_STRUCTURE

    def __iter__(self):
        self.current_step = 0
        self.generator.rng.seed(self.seed)
        return self

    def __next__(self) -> LinearSystemProblemBatch:
        if self.current_step >= self.len:
            raise StopIteration
        batch_start = self.current_step
        batch_end = min(self.current_step + self.batch_size, self.len)
        self.current_step = batch_end
        n_batch = batch_end - batch_start
        batch_index = batch_start // self.batch_size
        if batch_index < len(self._batch_cache):
            return self._batch_cache[batch_index]
        batch = self.generator.generate_problem_batch(batch_size=n_batch)
        self._batch_cache.append(batch)
        return batch

    def __len__(self):
        return max(self.dataset_size // self.batch_size, 1)
