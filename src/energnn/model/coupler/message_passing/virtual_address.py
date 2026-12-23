# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0

from typing import get_args

import jax
import jax.numpy as jnp
from flax import nnx

from energnn.graph import Graph
from energnn.model.utils import MLP
from .message_passing_function import Aggregation, _global_aggregate, _resolve_rngs


class VirtualAddress(nnx.Module):
    r"""
    Virtual address connected to all the addresses of the graph, which can be given to a coupler.

    The virtual address has its own latent coordinates :math:`h_v`, which the coupler appends to the latent
    coordinates of every address before applying the message functions, and which follow:

    .. math::
        \frac{dh_v}{dt} = \phi^v_\theta \left( \rho_{a \in \mathcal{A}_x} h_a, h_v \right),

    with the initial condition :math:`h_v(t=0) = [0, \dots, 0]`, where :math:`\rho` is an aggregation over the
    non-fictitious addresses: the mean by default, the sum, the element-wise maximum or minimum, or with
    ``aggregation="attention"`` a softmax-weighted sum per head, whose scores are given by a linear layer applied
    to each :math:`h_a`. The coupler updates the virtual address and the addresses in parallel.

    Like ``GlobalAggregationMessagePassingFunction``, the virtual address brings information from the whole graph
    to every address. The difference is that :math:`h_v` is a state of the coupler, kept and updated from one step
    to the next, while the global aggregation has no state and is computed again from the current coordinates at
    each step. Both can be used together, by adding the global aggregation to the message functions.

    :param phi: MLP :math:`\phi^v_\theta`. Its output size is the size of :math:`h_v`, and its input size is the
        size of the address coordinates plus the size of :math:`h_v`.
    :param aggregation: Aggregation :math:`\rho` over the addresses, one of ``"mean"``, ``"sum"``, ``"max"``,
        ``"min"`` or ``"attention"``.
    :param n_heads: Number of attention heads, required with ``aggregation="attention"``, which the size of the
        address coordinates must be divisible by; not used by the other aggregations.
    :param eps: Numerical stability term in the mean and softmax denominators.
    :param seed: Seed for RNG streams for the initialization of the attention scores, only used with
        ``aggregation="attention"``.
    :param rngs: RNG streams for the initialization of the attention scores, instead of ``seed``.
    :raises ValueError: If the input size of ``phi`` is not larger than its output size, or if the aggregation
        or ``n_heads`` is not valid.
    """

    def __init__(
        self,
        phi: MLP,
        aggregation: Aggregation = "mean",
        n_heads: int | None = None,
        eps: float = 1e-9,
        seed: int | None = None,
        rngs: nnx.Rngs | None = None,
    ):
        if phi.in_size <= phi.out_size:
            raise ValueError(f"phi.in_size ({phi.in_size}) must be larger than phi.out_size ({phi.out_size}).")
        if aggregation not in get_args(Aggregation):
            raise ValueError(f"Unknown aggregation '{aggregation}'.")
        size = phi.out_size
        address_size = phi.in_size - size
        score: nnx.Linear | None = None
        if aggregation == "attention":
            if not isinstance(n_heads, int) or n_heads < 1:
                raise ValueError(f"n_heads must be a positive integer with aggregation='attention', got {n_heads}.")
            if address_size % n_heads != 0:
                raise ValueError(f"phi.in_size - phi.out_size ({address_size}) must be divisible by n_heads ({n_heads}).")
            # With attention, a linear layer gives one score per head from the coordinates of each address.
            score = nnx.Linear(address_size, n_heads, rngs=_resolve_rngs(seed, rngs))
        self.phi = phi
        self.size = size
        self.address_size = address_size
        self.aggregation = aggregation
        self.n_heads = n_heads
        self.eps = eps
        self.score = score

    def __call__(self, *, graph: Graph, coordinates: jax.Array, virtual_address_coordinates: jax.Array) -> jax.Array:
        """Returns the time derivative of the coordinates of the virtual address.

        :param graph: Input graph.
        :param coordinates: Coordinates of the addresses, of shape (n_addresses, address_size).
        :param virtual_address_coordinates: Coordinates of the virtual address, of shape (size,).
        :return: Time derivative of the coordinates of the virtual address, of shape (size,).
        """
        non_fictitious_mask = jnp.expand_dims(graph.non_fictitious_addresses, -1)
        scores = None if self.score is None else self.score(coordinates)
        aggregated_coordinates = _global_aggregate(
            coordinates, non_fictitious_mask, self.aggregation, scores=scores, eps=self.eps
        )
        return self.phi(jnp.concatenate([aggregated_coordinates, virtual_address_coordinates], axis=-1))

    def initial_coordinates(self) -> jax.Array:
        """Returns the coordinates of the virtual address at :math:`t=0`."""
        return jnp.zeros(self.size)

    def concatenate(self, coordinates: jax.Array, virtual_address_coordinates: jax.Array) -> jax.Array:
        """Appends the coordinates of the virtual address to the coordinates of every address."""
        broadcast_virtual_address_coordinates = jnp.broadcast_to(
            virtual_address_coordinates, (coordinates.shape[0], self.size)
        )
        return jnp.concatenate([coordinates, broadcast_virtual_address_coordinates], axis=-1)

    def check_address_size(self, address_size: int) -> None:
        """Checks that the coordinates of the addresses of the coupler have the size expected by ``phi``.

        :param address_size: Size of the address coordinates of the coupler.
        :raises ValueError: If ``address_size`` does not match the input size of ``phi``.
        """
        if address_size != self.address_size:
            raise ValueError(
                f"virtual_address.phi.in_size must equal the size of the address coordinates ({address_size}) "
                f"plus the size of the virtual address ({self.size}), got {self.phi.in_size}."
            )
