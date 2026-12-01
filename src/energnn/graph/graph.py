# Copyright (c) 2025, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0

from __future__ import annotations

import json
import pickle as pkl
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from jax.tree_util import register_pytree_node_class

from energnn.graph.backend import PRESERVE_DTYPE, Backend, NumpyBackend
from energnn.graph.formatting import format_graph
from energnn.graph.hyper_edge_set import (
    HyperEdgeSet,
    collate_hyper_edge_sets,
    concatenate_hyper_edge_sets,
    merge_hyper_edge_sets,
    separate_hyper_edge_sets,
)
from energnn.graph.shape import GraphShape, collate_shapes, merge_shapes, separate_shapes, sum_shapes

HYPER_EDGE_SETS = "hyper_edge_sets"
TRUE_SHAPE = "true_shape"
CURRENT_SHAPE = "current_shape"
NON_FICTITIOUS_ADDRESSES = "non_fictitious_addresses"


def _ensure_int_dict(d: dict, xp, msg_template: str) -> dict:
    """Helper function to ensure dictionary values are integers and warn if not."""
    new_dict = {}
    for k, v in d.items():
        val = xp.array(v)
        if not xp.issubdtype(val.dtype, xp.integer):
            new_val = val.astype(xp.int32)
            if not xp.allclose(val, new_val):
                warnings.warn(
                    f"Non-integer value detected in {msg_template.format(k=k)}. "
                    "Casting to int32 truncated fractional parts.",
                    UserWarning,
                )
            new_dict[k] = new_val
        else:
            new_dict[k] = v
    return new_dict


@register_pytree_node_class
class Graph(dict):
    """
    Hyper Heterogeneous Multi-Graph (H2MG) container.

    Stores hyper-edge sets, shapes, and address masks for single or batched graphs.
    All array operations are delegated to the provided *backend*.

    :param backend: Array backend (:class:`NumpyBackend` or :class:`JaxBackend`).
    :param hyper_edge_sets: Dict of hyper-edge sets.
    :param true_shape: True shape, unaffected by padding.
    :param current_shape: Current shape, consistent with padding.
    :param non_fictitious_addresses: 1 for real addresses, 0 otherwise.
    """

    def __init__(
        self,
        *,
        backend: Backend | None = None,
        hyper_edge_sets: dict[str, HyperEdgeSet],
        true_shape: GraphShape,
        current_shape: GraphShape,
        non_fictitious_addresses,
    ) -> None:
        super().__init__()
        self._backend: Backend = backend if backend is not None else NumpyBackend()
        self[HYPER_EDGE_SETS] = hyper_edge_sets
        self[TRUE_SHAPE] = true_shape
        self[CURRENT_SHAPE] = current_shape
        self[NON_FICTITIOUS_ADDRESSES] = non_fictitious_addresses

    # ------------------------------------------------------------------
    # JAX PyTree protocol
    # ------------------------------------------------------------------

    def tree_flatten(self):
        children = list(self.values())
        aux = (tuple(self.keys()), self._backend)
        return children, aux

    @classmethod
    def tree_unflatten(cls, aux_data: tuple, children) -> Graph:
        keys, backend = aux_data
        d = dict(zip(keys, children))
        return cls(
            backend=backend,
            hyper_edge_sets=d[HYPER_EDGE_SETS],
            true_shape=d[TRUE_SHAPE],
            current_shape=d[CURRENT_SHAPE],
            non_fictitious_addresses=d[NON_FICTITIOUS_ADDRESSES],
        )

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @classmethod
    def from_dict(cls, *, hyper_edge_set_dict: dict[str, HyperEdgeSet], n_addresses, backend: Backend | None = None) -> Graph:
        """
        Build a Graph from a dict of HyperEdgeSet and a number of addresses.

        :param hyper_edge_set_dict: Dict of hyper-edge sets.
        :param n_addresses: Number of unique addresses.
        :param backend: Array backend; defaults to NumpyBackend (or inferred from hyper_edge_sets).
        :return: New Graph.
        """
        if backend is None:
            if hyper_edge_set_dict:
                backend = next(iter(hyper_edge_set_dict.values()))._backend
            else:
                backend = NumpyBackend()
        xp = backend.xp

        non_fictitious_addresses = xp.ones(shape=[int(n_addresses)])
        check_hyper_edge_set_dict_type(hyper_edge_set_dict)
        check_valid_addresses(hyper_edge_set_dict, n_addresses)
        true_shape = GraphShape.from_dict(
            hyper_edge_set_dict=hyper_edge_set_dict, non_fictitious=non_fictitious_addresses, backend=backend
        )
        return cls(
            backend=backend,
            hyper_edge_sets=hyper_edge_set_dict,
            true_shape=true_shape,
            current_shape=true_shape,
            non_fictitious_addresses=non_fictitious_addresses,
        )

    # ------------------------------------------------------------------
    # Backend conversion
    # ------------------------------------------------------------------

    def to_backend(self, new_backend: Backend) -> Graph:
        """Return a copy of this Graph with all arrays converted to ``new_backend``."""
        hyper_edge_sets_b = {k: hes.to_backend(new_backend) for k, hes in self.hyper_edge_sets.items()}
        true_shape_b = self.true_shape.to_backend(new_backend)
        current_shape_b = self.current_shape.to_backend(new_backend)
        nfa_b = new_backend.from_numpy(np.array(self.non_fictitious_addresses))
        return type(self)(
            backend=new_backend,
            hyper_edge_sets=hyper_edge_sets_b,
            true_shape=true_shape_b,
            current_shape=current_shape_b,
            non_fictitious_addresses=nfa_b,
        )

    @classmethod
    def to_jax_backend(cls, graph: Graph, device=None, dtype: str = "float32") -> Graph:
        """Convert a NumPy-backed Graph to a JAX-backed one."""
        from energnn.graph.backend import JaxBackend

        return graph.to_backend(JaxBackend(device=device, dtype=dtype))

    def to_numpy_backend(self) -> Graph:
        """Convert this Graph to a NumPy-backed one."""
        return self.to_backend(NumpyBackend())

    # ------------------------------------------------------------------
    # JSON and NPZ serialization
    # ------------------------------------------------------------------

    def to_file(self, file_path: str | Path) -> None:
        """Save the graph to JSON and NPZ files."""
        path = Path(file_path).with_suffix(".json")
        arrays_path = path.with_suffix(".npz")
        path.parent.mkdir(parents=True, exist_ok=True)

        arrays = {}

        def put(value):
            if value is None:
                return None
            key = f"a{len(arrays)}"
            arrays[key] = np.asarray(value)
            return key

        def put_dict(values):
            return {k: put(v) for k, v in values.items()}

        def put_shape(shape):
            return {
                "hyper_edge_sets": put_dict(shape.hyper_edge_sets),
                "addresses": put(shape.addresses),
            }

        metadata = {
            "version": 1,
            "hyper_edge_sets": {
                name: {
                    "port_dict": put_dict(hes.port_dict),
                    "feature_array": put(hes.feature_array),
                    "feature_names": put_dict(hes.feature_names),
                    "non_fictitious": put(hes.non_fictitious),
                }
                for name, hes in self.hyper_edge_sets.items()
            },
            "true_shape": put_shape(self.true_shape),
            "current_shape": put_shape(self.current_shape),
            "non_fictitious_addresses": put(self.non_fictitious_addresses),
        }

        np.savez_compressed(arrays_path, **arrays)
        path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    @classmethod
    def from_file(cls, file_path: str | Path, backend: Backend | None = None) -> Graph:
        """Load a graph from JSON and NPZ files."""
        path = Path(file_path).with_suffix(".json")
        arrays_path = path.with_suffix(".npz")
        backend = backend or NumpyBackend()

        metadata = json.loads(path.read_text(encoding="utf-8"))

        if metadata.get("version") != 1:
            raise ValueError("Unsupported graph file version.")

        def get(arrays, key, preserve_dtype=False, scalar_int=False):
            if key is None:
                return None
            value = arrays[key]
            if scalar_int and value.ndim == 0:
                return int(value)
            return backend.from_numpy(
                value,
                dtype=PRESERVE_DTYPE if preserve_dtype else None,
            )

        def get_dict(arrays, values, **kwargs):
            return {k: get(arrays, v, **kwargs) for k, v in values.items()}

        def get_shape(arrays, shape):
            return GraphShape(
                backend=backend,
                hyper_edge_sets=get_dict(
                    arrays, shape["hyper_edge_sets"], preserve_dtype=True
                ),
                addresses=get(arrays, shape["addresses"], preserve_dtype=True),
            )

        with np.load(arrays_path, allow_pickle=False) as arrays:
            hyper_edge_sets = {
                name: HyperEdgeSet(
                    backend=backend,
                    port_dict=get_dict(arrays, hes["port_dict"], preserve_dtype=True),
                    feature_array=get(arrays, hes["feature_array"]),
                    feature_names=get_dict(
                        arrays, hes["feature_names"],
                        preserve_dtype=True, scalar_int=True,
                    ),
                    non_fictitious=get(arrays, hes["non_fictitious"]),
                )
                for name, hes in metadata["hyper_edge_sets"].items()
            }

            return cls(
                backend=backend,
                hyper_edge_sets=hyper_edge_sets,
                true_shape=get_shape(arrays, metadata["true_shape"]),
                current_shape=get_shape(arrays, metadata["current_shape"]),
                non_fictitious_addresses=get(
                    arrays, metadata["non_fictitious_addresses"]
                ),
            )

    # ------------------------------------------------------------------
    # Pickle
    # ------------------------------------------------------------------

    def to_pickle(self, file_path: str) -> None:
        """Save this graph to a pickle file."""
        with open(file_path, "wb") as handle:
            pkl.dump(self, handle, protocol=pkl.HIGHEST_PROTOCOL)

    @classmethod
    def from_pickle(cls, *, file_path: str) -> Graph:
        """Load a graph from a pickle file."""
        with open(file_path, "rb") as handle:
            graph = pkl.load(handle)

        if not isinstance(graph, Graph):
            return graph

        # Ensure all addresses and counts are integers (for compatibility with old pickles)
        # 1. HyperEdgeSet port addresses and feature_names indices
        for hes_name, hes in graph.hyper_edge_sets.items():
            if hes.port_dict is not None:
                hes.port_dict = _ensure_int_dict(
                    hes.port_dict, hes._backend.xp, f"port array '{{k}}' of HyperEdgeSet '{hes_name}'"
                )

            if hes.feature_names is not None:
                hes["feature_names"] = _ensure_int_dict(
                    hes.feature_names, hes._backend.xp, f"feature_names index '{{k}}' of HyperEdgeSet '{hes_name}'"
                )

        # 2. GraphShape counts
        for shape_name, shape in [("true_shape", graph.true_shape), ("current_shape", graph.current_shape)]:
            xp = shape._backend.xp
            addr_val = xp.array(shape.addresses)
            if not xp.issubdtype(addr_val.dtype, xp.integer):
                shape["addresses"] = addr_val.astype(xp.int32)
                if not xp.allclose(addr_val, shape["addresses"]):
                    warnings.warn(
                        f"Non-integer value detected in addresses count of '{shape_name}'. "
                        "Casting to int32 truncated fractional parts.",
                        UserWarning,
                    )

            shape["hyper_edge_sets"] = _ensure_int_dict(
                shape.hyper_edge_sets, xp, f"HyperEdgeSet count '{{k}}' of '{shape_name}'"
            )

        return graph

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def true_shape(self) -> GraphShape:
        return self[TRUE_SHAPE]

    @property
    def current_shape(self) -> GraphShape:
        return self[CURRENT_SHAPE]

    @current_shape.setter
    def current_shape(self, value: GraphShape) -> None:
        self[CURRENT_SHAPE] = value

    @property
    def non_fictitious_addresses(self):
        return self[NON_FICTITIOUS_ADDRESSES]

    @non_fictitious_addresses.setter
    def non_fictitious_addresses(self, value) -> None:
        self[NON_FICTITIOUS_ADDRESSES] = value

    @property
    def hyper_edge_sets(self) -> dict[str, HyperEdgeSet]:
        return self[HYPER_EDGE_SETS]

    @hyper_edge_sets.setter
    def hyper_edge_sets(self, hyper_edge_set_dict: dict[str, HyperEdgeSet]) -> None:
        self[HYPER_EDGE_SETS] = hyper_edge_set_dict

    def __str__(self) -> str:
        return format_graph(self)

    def _repr_pretty_(self, p, cycle: bool) -> None:
        """Display the formatted text in IPython/Jupyter instead of the raw dict ``repr``."""
        p.text("..." if cycle else str(self))

    # ------------------------------------------------------------------
    # Merging
    # ------------------------------------------------------------------

    def merge(self, other: Graph, *, suffixes: tuple[str, str] | None = None) -> Graph:
        """
        Join this graph with another one describing the same objects, see :func:`merge_graphs`.

        :param other: Graph describing the same objects, e.g. a decision to attach to its context.
        :param suffixes: Suffixes appended to every feature name of this graph and of ``other``, e.g. ``("", "_pred")``.
        :return: A new Graph; this one is left untouched.
        """
        return merge_graphs(self, other, suffixes=suffixes)

    # ------------------------------------------------------------------
    # Attribute access
    # ------------------------------------------------------------------

    def __getattr__(self, name: str) -> HyperEdgeSet:
        """Access a hyper-edge set by class name: ``graph.bus`` is ``graph.hyper_edge_sets["bus"]``."""
        if name.startswith("_"):
            raise AttributeError(name)
        hyper_edge_sets = self.get(HYPER_EDGE_SETS)
        if hyper_edge_sets and name in hyper_edge_sets:
            return hyper_edge_sets[name]
        raise AttributeError(f"{type(self).__name__} has neither an attribute nor a hyper-edge class named '{name}'.")

    # ------------------------------------------------------------------
    # Batch detection
    # ------------------------------------------------------------------

    @property
    def is_batch(self) -> bool:
        """True if all hyper-edge sets are batched and the address mask is 2-D."""
        for e in self.hyper_edge_sets.values():
            if not e.is_batch:
                return False
        if self.non_fictitious_addresses is not None and len(self.non_fictitious_addresses.shape) != 2:
            return False
        return True

    @property
    def is_single(self) -> bool:
        """True if all hyper-edge sets are single and the address mask is 1-D."""
        for e in self.hyper_edge_sets.values():
            if not e.is_single:
                return False
        if self.non_fictitious_addresses is not None and len(self.non_fictitious_addresses.shape) != 1:
            return False
        return True

    @property
    def n_addresses(self) -> int:
        """Number of addresses, padding included: the length of the address mask."""
        return int(self.non_fictitious_addresses.shape[-1])

    # ------------------------------------------------------------------
    # Feature flat array
    # ------------------------------------------------------------------

    @property
    def feature_flat_array(self):
        """Concatenated flat features of all hyper-edge sets."""
        xp = self._backend.xp
        values_list = []
        if self.hyper_edge_sets is not None:
            for key, hes in sorted(self.hyper_edge_sets.items()):
                if hes.feature_flat_array is not None:
                    values_list.append(hes.feature_flat_array)
        else:
            raise ValueError("This graph does not contain any hyper-edge set, and can't be cast as a flat array.")
        return xp.concatenate(values_list, axis=-1)

    @feature_flat_array.setter
    def feature_flat_array(self, value) -> None:
        if self.feature_flat_array.shape != value.shape:
            raise ValueError("Invalid array shape.")
        i = 0
        if self.hyper_edge_sets is not None:
            for key, hes in sorted(self.hyper_edge_sets.items()):
                if hes.feature_names is not None:
                    length = hes.feature_flat_array.shape[-1]
                    if length > 0:
                        self.hyper_edge_sets[key].feature_flat_array = value[..., i : i + length]
                        i += length
        else:
            raise ValueError("This graph does not contain any hyper-edge set, and can't be cast as a flat array.")

    # ------------------------------------------------------------------
    # Padding / un-padding
    # ------------------------------------------------------------------

    def pad(self, target_shape: GraphShape) -> None:
        """Pad hyper-edge sets and address mask to ``target_shape``."""
        if not self.is_single:
            raise ValueError("This graph is not single and cannot be padded.")
        xp = self._backend.xp
        for key, hes_shape in target_shape.hyper_edge_sets.items():
            self.hyper_edge_sets[key].pad(hes_shape)
        self.non_fictitious_addresses = xp.pad(
            self.non_fictitious_addresses, [0, int(target_shape.addresses) - int(self.current_shape.addresses)]
        )
        self.current_shape = target_shape

    def unpad(self) -> None:
        """Remove padding to restore the true shape."""
        for key, hes_shape in self.true_shape.hyper_edge_sets.items():
            self.hyper_edge_sets[key].unpad(hes_shape)
        self.non_fictitious_addresses = self.non_fictitious_addresses[: int(self.true_shape.addresses)]
        self.current_shape = self.true_shape

    # ------------------------------------------------------------------
    # Graph algorithms
    # ------------------------------------------------------------------

    def count_connected_components(self) -> tuple[int, Any]:
        """
        Count connected components and return per-address component labels.

        :return: ``(num_components, component_labels)``
        :raises ValueError: If the graph is not single.
        """
        backend = self._backend
        xp = backend.xp

        def _max_propagate(*, graph: Graph, h_):
            h_new_ = backend.copy(h_)
            edge_h: dict[str, list[Any]] = {}
            for edge_key, edge in graph.hyper_edge_sets.items():
                edge_h[edge_key] = []
                if edge.port_dict is not None:
                    for _, address_array in edge.port_dict.items():
                        edge_h[edge_key].append(h_new_[address_array])
                    edge_h[edge_key] = xp.stack(edge_h[edge_key], axis=0)
                    edge_h[edge_key] = xp.max(edge_h[edge_key], axis=0)
                    for _, address_array in edge.port_dict.items():
                        new_val = xp.max(
                            xp.stack([edge_h[edge_key], h_new_[address_array]], axis=0),
                            axis=0,
                        )
                        h_new_ = backend.scatter_max(h_new_, address_array, new_val)
            return h_new_

        if not self.is_single:
            raise ValueError("Graph is not single.")

        h = xp.arange(len(self.non_fictitious_addresses))
        converged = False
        while not converged:
            h_new = _max_propagate(graph=self, h_=h)
            converged = bool(xp.all(h_new == h))
            h = h_new

        u, indices = xp.unique(h, return_inverse=True)
        return len(u), indices

    def offset_addresses(self, offset) -> None:
        """Add ``offset`` to all port addresses; used before graph concatenation."""
        for e in self.hyper_edge_sets.values():
            e.offset_addresses(offset=offset)

    def quantiles(self, q_list: list[float] | None = None) -> dict:
        """Compute quantiles of all hyper-edge set features.

        :param q_list: Percentiles to compute.
        :return: Dict mapping ``"edge/feature/q%"`` to values.
        """
        if q_list is None:
            q_list = [0.0, 10.0, 25.0, 50.0, 75.0, 90.0, 100.0]
        xp = self._backend.xp
        metrics = {}
        for object_name, hes in self.hyper_edge_sets.items():
            if hes.feature_dict is not None:
                for feature_name, array in hes.feature_dict.items():
                    if xp.size(array) > 0:
                        for q in q_list:
                            if self.is_single:
                                value = xp.nanpercentile(array, q=q)
                            elif self.is_batch:
                                value = xp.nanpercentile(array, q=q, axis=1)
                            else:
                                raise ValueError("This graph is not single or batch and cannot be quantiled.")
                            metrics[f"{object_name}/{feature_name}/{q}th-percentile"] = value
        return metrics


# ---------------------------------------------------------------------------
# Module-level batch/collate functions
# ---------------------------------------------------------------------------


def collate_graphs(graph_list: list[Graph]) -> Graph:
    """
    Collate a list of Graphs into a single batched Graph (all must share ``current_shape``).

    :param graph_list: Non-empty list of Graph instances.
    :returns: Batched Graph.
    :raises ValueError: If ``graph_list`` is empty.
    :raises AssertionError: If ``current_shape`` differs among inputs.
    """
    if not graph_list:
        raise ValueError("collate_graphs requires at least one Graph.")

    cls = type(graph_list[0])
    backend = graph_list[0]._backend
    xp = backend.xp
    first = graph_list[0]

    current_shape = first.current_shape
    for g in graph_list:
        assert g.current_shape == current_shape
    current_shape_batch = collate_shapes([g.current_shape for g in graph_list])
    true_shape_batch = collate_shapes([g.true_shape for g in graph_list])

    hes_batch = {k: collate_hyper_edge_sets([g.hyper_edge_sets[k] for g in graph_list]) for k in first.hyper_edge_sets}

    nfa_batch = (
        xp.stack([g.non_fictitious_addresses for g in graph_list], axis=0)
        if first.non_fictitious_addresses is not None
        else None
    )

    return cls(
        backend=backend,
        hyper_edge_sets=hes_batch,
        non_fictitious_addresses=nfa_batch,
        true_shape=true_shape_batch,
        current_shape=current_shape_batch,
    )


def separate_graphs(graph_batch: Graph) -> list[Graph]:
    """
    Split a batched Graph into a list of single Graphs (reverses :func:`collate_graphs`).

    :param graph_batch: A batched Graph.
    :returns: List of single Graph instances.
    """
    cls = type(graph_batch)
    backend = graph_batch._backend
    xp = backend.xp

    current_shape_list = separate_shapes(graph_batch.current_shape)
    true_shape_list = separate_shapes(graph_batch.true_shape)
    n_batch = len(current_shape_list)

    hes_list_dict = {k: separate_hyper_edge_sets(graph_batch.hyper_edge_sets[k]) for k in graph_batch.hyper_edge_sets}

    nfa_list = (
        xp.unstack(graph_batch.non_fictitious_addresses, axis=0)
        if graph_batch.non_fictitious_addresses is not None
        else [None] * n_batch
    )

    hes_dict_list = [{k: hes_list_dict[k][i] for k in hes_list_dict} for i in range(n_batch)]

    return [
        cls(backend=backend, hyper_edge_sets=e, non_fictitious_addresses=n, true_shape=t, current_shape=c)
        for e, n, t, c in zip(hes_dict_list, nfa_list, true_shape_list, current_shape_list)
    ]


def concatenate_graphs(graph_list: list[Graph]) -> Graph:
    """
    Concatenate multiple single Graphs into one single Graph (no new batch dim).

    :param graph_list: Non-empty list of single Graph instances.
    :return: A new Graph with combined addresses, hyper-edge sets, and shapes.
    :raises ValueError: If ``graph_list`` is empty.
    """
    if not graph_list:
        raise ValueError("graph_list must contain at least one Graph")

    cls = type(graph_list[0])
    backend = graph_list[0]._backend
    xp = backend.xp

    n_addresses_list = [len(g.non_fictitious_addresses) for g in graph_list]
    offset_list = [sum(n_addresses_list[:i]) for i in range(len(n_addresses_list))]

    non_fictitious_addresses = xp.concatenate([g.non_fictitious_addresses for g in graph_list], axis=0)
    true_shape = sum_shapes([g.true_shape for g in graph_list])
    current_shape = sum_shapes([g.current_shape for g in graph_list])

    for g, offset in zip(graph_list, offset_list):
        g.offset_addresses(offset=offset)
    hes = {k: concatenate_hyper_edge_sets([g.hyper_edge_sets[k] for g in graph_list]) for k in graph_list[0].hyper_edge_sets}
    for g, offset in zip(graph_list, offset_list):
        g.offset_addresses(offset=-offset)

    return cls(
        backend=backend,
        hyper_edge_sets=hes,
        non_fictitious_addresses=non_fictitious_addresses,
        true_shape=true_shape,
        current_shape=current_shape,
    )


def merge_graphs(left: Graph, right: Graph, *, suffixes: tuple[str, str] | None = None) -> Graph:
    """
    Join two graphs describing the same objects: union of classes, ports and features.

    :func:`concatenate_graphs` stacks objects (more objects, more addresses). This works along the other
    axis: same objects, more attributes. Typical uses: attach a GNN decision or a target to its context.

    Rules:

    - classes are the union of both graphs' classes; a class present in one graph only is kept as is;
    - for a class present in both, objects are joined one to one with :func:`merge_hyper_edge_sets`:
      same number of objects, same batch size and same fictitious masks are required; ports are the
      union of both port dicts, and a port present on both sides must be identical; features are the
      union of both feature sets, each side's names carrying its suffix when ``suffixes`` is given;
    - a graph without addresses (a decision) takes the addresses of the other one; when both declare
      addresses, their masks must be identical.

    :param left: Graph whose backend, classes and attributes come first.
    :param right: Graph describing the same objects; converted to ``left``'s backend if needed.
    :param suffixes: Suffixes appended to every feature name of ``left`` and of ``right`` respectively, e.g.
        ``("", "_pred")``. Without them, a feature name present on both sides of a class is an error.
    :return: A new Graph. Shapes and address masks are combined, padding is preserved.
    :raises ValueError: If the graphs are not both single or both batched with the same batch size, if a
        common class does not describe the same objects, if both declare addresses with different masks,
        or on a feature-name collision without suffixes.
    """
    backend = left._backend
    xp = backend.xp
    if type(right._backend) is not type(backend):
        right = right.to_backend(backend)
    if left.is_batch != right.is_batch:
        raise ValueError("Cannot merge a single graph with a batched one.")

    hyper_edge_sets = dict(left.hyper_edge_sets)
    for name, hes in right.hyper_edge_sets.items():
        if name in hyper_edge_sets:
            try:
                hyper_edge_sets[name] = merge_hyper_edge_sets(hyper_edge_sets[name], hes, suffixes=suffixes)
            except ValueError as exc:
                raise ValueError(f"Class '{name}': {exc}") from exc
        else:
            hyper_edge_sets[name] = hes

    left_mask, right_mask = np.asarray(left.non_fictitious_addresses), np.asarray(right.non_fictitious_addresses)
    left_declared, right_declared = left_mask.shape[-1] > 0, right_mask.shape[-1] > 0
    if (
        left_declared
        and right_declared
        and not (left_mask.shape == right_mask.shape and np.array_equal(left_mask, right_mask))
    ):
        raise ValueError("Cannot merge graphs whose address masks differ.")
    addresses_from = right if right_declared and not left_declared else left

    return type(left)(
        backend=backend,
        hyper_edge_sets=hyper_edge_sets,
        true_shape=merge_shapes(left.true_shape, right.true_shape),
        current_shape=merge_shapes(left.current_shape, right.current_shape),
        non_fictitious_addresses=xp.asarray(addresses_from.non_fictitious_addresses),
    )


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def check_hyper_edge_set_dict_type(hyper_edge_set_dict: dict[str, HyperEdgeSet]) -> None:
    """
    Validate that the mapping is a dict of HyperEdgeSet instances.

    :raises TypeError: If not a dict or if any value is not a HyperEdgeSet.
    """
    if not isinstance(hyper_edge_set_dict, dict):
        raise TypeError("Provided 'hyper_edge_set_dict' is not a 'dict', but a {}.".format(type(hyper_edge_set_dict)))
    for key, hes in hyper_edge_set_dict.items():
        if not isinstance(hes, HyperEdgeSet):
            raise TypeError("Item associated with '{}' key is not a 'HyperEdgeSet'.".format(key))


def check_valid_addresses(hyper_edge_set_dict: dict[str, HyperEdgeSet], n_addresses) -> None:
    """
    Ensure all address indices in each HyperEdgeSet are within ``[0, n_addresses)``.

    :raises AssertionError: If any address is out of range.
    """
    for key, hes in hyper_edge_set_dict.items():
        if hes.port_names is not None:
            xp = hes._backend.xp
            assert xp.all(hes.port_array < n_addresses)
