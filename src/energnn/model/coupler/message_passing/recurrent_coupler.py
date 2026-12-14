# Copyright (c) 2025, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0

import logging
from typing import Any, Callable, get_args

import jax
import jax.numpy as jnp
from flax import nnx

from energnn.graph import Graph
from energnn.model.utils import MLP
from .message_passing_function import Aggregation, MessagePassingFunction, _global_aggregate, _resolve_rngs
from ..coupler import Coupler

logger = logging.getLogger(__name__)


class RecurrentCoupler(Coupler):
    r"""
    Simplified version of the Neural Ordinary Differential Equation solver.

    The following recurrent system is used.:

    .. math::
        \forall a \in \mathcal{A}_x, h_a(t+\delta t) = h_a(t+\delta t) +
        \delta t \times \phi_\theta(\psi^1_\theta(h;x)_a, \dots, \psi^n_\theta(h;x)_a),

    with the following initial condition:

    .. math::
        \forall a \in \mathcal{A}_x, h_a(t=0) = [0, \dots, 0].

    :param phi: Outer MLP :math:`\phi_\theta`.
    :param message_functions: List of message functions :math:`(\psi^i_\theta)_i`.
    :param n_steps: Number of message passing steps.
    :param use_scan: If True, iterate with :func:`jax.lax.scan` instead of an unrolled Python loop.
        This keeps the compiled program size independent of ``n_steps``.
    :param use_remat: If True (and ``use_scan``), apply :func:`jax.checkpoint` to each scan step,
        so the backward pass only stores the per-step carries instead of all intermediate activations.
    """

    def __init__(
        self,
        phi: MLP,
        message_functions: list[MessagePassingFunction],
        n_steps: int,
        use_scan: bool = True,
        use_remat: bool = True,
    ):
        super().__init__()
        self.phi = phi
        self.message_functions = nnx.List(message_functions)
        self.n_steps = n_steps
        self.use_scan = use_scan
        self.use_remat = use_remat

        self.dt = 1 / self.n_steps

    def __call__(self, graph: Graph, step_with_metrics: bool = False) -> tuple[jax.Array, dict]:

        h = jnp.zeros([jnp.shape(graph.non_fictitious_addresses)[0], self.phi.out_size])

        dt = 1 / self.n_steps

        def step(carry, _):
            return carry + dt * self._residual(carry, graph), None

        h = self._integrate(step, h)

        return h, {}

    def _residual(self, coordinates: jax.Array, graph: Graph) -> jax.Array:
        """Residual function, which applies the message functions and the outer MLP to the coordinates."""
        messages = []
        for m in self.message_functions:
            message, metrics = m(graph=graph, coordinates=coordinates)
            messages.append(message)
        return self.phi(jnp.concatenate(messages, axis=-1))

    def _integrate(self, step: Callable, carry: Any) -> Any:
        """Applies ``step`` ``n_steps`` times to ``carry``, with :func:`jax.lax.scan` if ``use_scan``."""
        if self.use_scan:
            step_fn = jax.checkpoint(step) if self.use_remat else step
            carry, _ = jax.lax.scan(step_fn, carry, None, length=self.n_steps)
        else:
            for _ in range(self.n_steps):
                carry, _ = step(carry, None)
        return carry

    @staticmethod
    def log_solved():
        """Log a message indicating successful ODE solve."""
        logger.info("ODE solved")


class VirtualAddressRecurrentCoupler(RecurrentCoupler):
    r"""
    Recurrent coupler with an additional virtual address that is connected to all the addresses of the graph.

    The virtual address has its own latent coordinates :math:`h_v`, which are appended to the latent coordinates
    of every address before applying the message functions. The following recurrent system is used:

    .. math::
        \forall a \in \mathcal{A}_x, h_a(t+\delta t) = h_a(t) +
        \delta t \times \phi_\theta(\psi^1_\theta([h, h_v];x)_a, \dots, \psi^n_\theta([h, h_v];x)_a),

    .. math::
        h_v(t+\delta t) = h_v(t) + \delta t \times \phi^v_\theta \left(
        \rho_{a \in \mathcal{A}_x} h_a(t), h_v(t) \right),

    with the following initial condition:

    .. math::
        \forall a \in \mathcal{A}_x, h_a(t=0) = [0, \dots, 0] \text{ and } h_v(t=0) = [0, \dots, 0],

    where :math:`[h, h_v]` denotes the coordinates :math:`h_a` concatenated with :math:`h_v` for every address
    :math:`a`, and :math:`\rho` is an aggregation over the non-fictitious addresses: the mean by default, the sum,
    the element-wise maximum or minimum, or with ``aggregation="attention"`` a softmax-weighted sum per head, whose
    scores are given by a linear layer applied to each :math:`h_a`.

    Like ``GlobalAggregationMessagePassingFunction``, the virtual address brings information from the whole graph
    to every address. The difference is that :math:`h_v` is a state of the recurrent system, kept and updated from
    one step to the next, while the global aggregation has no state and is computed again from the current
    coordinates at each step. Both can be used together, by adding the global aggregation to ``message_functions``.

    By default both updates use the coordinates of the previous step, so information needs two steps to go from an
    address to the virtual address and back to the other addresses, which can be limiting with a small ``n_steps``.
    With ``update_virtual_address_first=True``, the virtual address is updated first and :math:`h_v(t+\delta t)`
    replaces :math:`h_v(t)` in the update of the addresses, so that it takes one step.

    :param phi: Outer MLP :math:`\phi_\theta`.
    :param message_functions: List of message functions :math:`(\psi^i_\theta)_i`. Their input size should be
        the output size of ``phi`` plus ``virtual_address_size``.
    :param n_steps: Number of message passing steps.
    :param virtual_address_size: Size of the latent coordinates :math:`h_v` of the virtual address.
    :param phi_virtual_address: MLP :math:`\phi^v_\theta` of the virtual address. Its input size should be the
        output size of ``phi`` plus ``virtual_address_size``, and its output size ``virtual_address_size``.
    :param use_scan: If True, iterate with :func:`jax.lax.scan` instead of an unrolled Python loop.
        This keeps the compiled program size independent of ``n_steps``.
    :param use_remat: If True (and ``use_scan``), apply :func:`jax.checkpoint` to each scan step,
        so the backward pass only stores the per-step carries instead of all intermediate activations.
    :param aggregation: Aggregation :math:`\rho` over the addresses, one of ``"mean"``, ``"sum"``, ``"max"``,
        ``"min"`` or ``"attention"``.
    :param n_heads: Number of attention heads, required with ``aggregation="attention"``, which the output size
        of ``phi`` must be divisible by; not used by the other aggregations.
    :param update_virtual_address_first: If True, update the virtual address before the addresses.
    :param eps: Numerical stability term in the mean and softmax denominators.
    :param seed: Seed for RNG streams for the initialization of the attention scores, only used with
        ``aggregation="attention"``.
    :param rngs: RNG streams for the initialization of the attention scores, instead of ``seed``.
    :raises ValueError: If the input or output size of ``phi_virtual_address`` does not match, or if the
        aggregation or ``n_heads`` is not valid.
    """

    def __init__(
        self,
        phi: MLP,
        message_functions: list[MessagePassingFunction],
        n_steps: int,
        virtual_address_size: int,
        phi_virtual_address: MLP,
        use_scan: bool = True,
        use_remat: bool = True,
        aggregation: Aggregation = "mean",
        n_heads: int | None = None,
        update_virtual_address_first: bool = False,
        eps: float = 1e-9,
        seed: int | None = None,
        rngs: nnx.Rngs | None = None,
    ):
        super().__init__(phi=phi, message_functions=message_functions, n_steps=n_steps, use_scan=use_scan, use_remat=use_remat)
        if phi_virtual_address.in_size != phi.out_size + virtual_address_size:
            raise ValueError(
                "phi_virtual_address.in_size must equal phi.out_size + virtual_address_size, "
                f"got {phi_virtual_address.in_size} and {phi.out_size + virtual_address_size}"
            )
        if phi_virtual_address.out_size != virtual_address_size:
            raise ValueError(
                "phi_virtual_address.out_size must equal virtual_address_size, "
                f"got {phi_virtual_address.out_size} and {virtual_address_size}"
            )
        if aggregation not in get_args(Aggregation):
            raise ValueError(f"Unknown aggregation '{aggregation}'.")
        score: nnx.Linear | None = None
        if aggregation == "attention":
            if not isinstance(n_heads, int) or n_heads < 1:
                raise ValueError(f"n_heads must be a positive integer with aggregation='attention', got {n_heads}.")
            if phi.out_size % n_heads != 0:
                raise ValueError(f"phi.out_size ({phi.out_size}) must be divisible by n_heads ({n_heads}).")
            # With attention, a linear layer gives one score per head from the coordinates of each address.
            score = nnx.Linear(phi.out_size, n_heads, rngs=_resolve_rngs(seed, rngs))
        self.virtual_address_size = virtual_address_size
        self.phi_virtual_address = phi_virtual_address
        self.aggregation = aggregation
        self.n_heads = n_heads
        self.update_virtual_address_first = update_virtual_address_first
        self.eps = eps
        self.score = score

    def __call__(self, graph: Graph, step_with_metrics: bool = False) -> tuple[jax.Array, dict]:
        n_addresses = jnp.shape(graph.non_fictitious_addresses)[0]
        non_fictitious_mask = jnp.expand_dims(graph.non_fictitious_addresses, -1)

        def F(coordinates, virtual_address_coordinates):
            """Residual function of the addresses, which also see the coordinates of the virtual address."""
            broadcast_virtual_address_coordinates = jnp.broadcast_to(
                virtual_address_coordinates, (n_addresses, self.virtual_address_size)
            )
            return self._residual(jnp.concatenate([coordinates, broadcast_virtual_address_coordinates], axis=-1), graph)

        def F_virtual(coordinates, virtual_address_coordinates):
            """Residual function of the virtual address."""
            scores = None if self.score is None else self.score(coordinates)
            aggregated_coordinates = _global_aggregate(
                coordinates, non_fictitious_mask, self.aggregation, scores=scores, eps=self.eps
            )
            return self.phi_virtual_address(jnp.concatenate([aggregated_coordinates, virtual_address_coordinates], axis=-1))

        def step(carry, _):
            h, h_virtual_address = carry
            h_virtual_address_next = h_virtual_address + dt * F_virtual(h, h_virtual_address)
            # By default the addresses see the virtual address of the previous step, like in RecurrentCoupler
            # where all the coordinates are updated from the previous step.
            h_virtual_address_seen = h_virtual_address_next if self.update_virtual_address_first else h_virtual_address
            h_next = h + dt * F(h, h_virtual_address_seen)
            return (h_next, h_virtual_address_next), None

        h = jnp.zeros([n_addresses, self.phi.out_size])
        h_virtual_address = jnp.zeros(self.virtual_address_size)

        dt = 1 / self.n_steps
        h, _ = self._integrate(step, (h, h_virtual_address))

        return h, {}
