# Copyright (c) 2025, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0

import logging

import jax
import jax.numpy as jnp
from flax import nnx

from energnn.graph import Graph
from energnn.model.utils import MLP
from .message_passing_function import MessagePassingFunction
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

        def F(t, coordinates, graph):
            """Residual function."""
            messages = []
            for m in self.message_functions:
                message, metrics = m(graph=graph, coordinates=coordinates)
                messages.append(message)
            messages = jnp.concatenate(messages, axis=-1)
            return self.phi(messages)

        h = jnp.zeros([jnp.shape(graph.non_fictitious_addresses)[0], self.phi.out_size])

        dt = 1 / self.n_steps
        if self.use_scan:

            def step(carry, _):
                return carry + dt * F(0, carry, graph), None

            step_fn = jax.checkpoint(step) if self.use_remat else step
            h, _ = jax.lax.scan(step_fn, h, None, length=self.n_steps)
        else:
            for _ in range(self.n_steps):
                h = h + dt * F(0, h, graph)

        return h, {}

    @staticmethod
    def log_solved():
        """Log a message indicating successful ODE solve."""
        logger.info("ODE solved")


class VirtualAddressRecurrentCoupler(Coupler):
    r"""
    Recurrent coupler with an additional virtual address that is connected to all the addresses of the graph.

    The virtual address has its own latent coordinates :math:`h_v`, which are appended to the latent coordinates
    of every address before applying the message functions. The following recurrent system is used:

    .. math::
        \forall a \in \mathcal{A}_x, h_a(t+\delta t) = h_a(t) +
        \delta t \times \phi_\theta(\psi^1_\theta([h, h_v];x)_a, \dots, \psi^n_\theta([h, h_v];x)_a),

    .. math::
        h_v(t+\delta t) = h_v(t) + \delta t \times \phi^v_\theta \left(
        \frac{1}{\vert \mathcal{A}_x \vert} \sum_{a \in \mathcal{A}_x} h_a(t), h_v(t) \right),

    with the following initial condition:

    .. math::
        \forall a \in \mathcal{A}_x, h_a(t=0) = [0, \dots, 0] \text{ and } h_v(t=0) = [0, \dots, 0],

    where :math:`[h, h_v]` denotes the coordinates :math:`h_a` concatenated with :math:`h_v` for every address
    :math:`a`.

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
    :raises ValueError: If the input or output size of ``phi_virtual_address`` does not match.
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
    ):
        super().__init__()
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
        self.phi = phi
        self.message_functions = nnx.List(message_functions)
        self.n_steps = n_steps
        self.virtual_address_size = virtual_address_size
        self.phi_virtual_address = phi_virtual_address
        self.use_scan = use_scan
        self.use_remat = use_remat

        self.dt = 1 / self.n_steps

    def __call__(self, graph: Graph, step_with_metrics: bool = False) -> tuple[jax.Array, dict]:

        def F(t, coordinates, graph, virtual_address_coordinates):
            """Residual function of the addresses."""
            n_addresses = coordinates.shape[0]
            broadcast_virtual_address_coordinates = jnp.broadcast_to(
                virtual_address_coordinates, (n_addresses, self.virtual_address_size)
            )
            coordinates = jnp.concatenate([coordinates, broadcast_virtual_address_coordinates], axis=-1)
            messages = []
            for m in self.message_functions:
                message, metrics = m(graph=graph, coordinates=coordinates)
                messages.append(message)
            messages = jnp.concatenate(messages, axis=-1)
            return self.phi(messages)

        def F_virtual(t, coordinates, graph, virtual_address_coordinates):
            """Residual function of the virtual address."""
            non_fictitious_mask = jnp.expand_dims(graph.non_fictitious_addresses, -1)
            n_non_fictitious_addresses = jnp.maximum(jnp.sum(graph.non_fictitious_addresses), 1)
            mean_coordinates = jnp.sum(coordinates * non_fictitious_mask, axis=0) / n_non_fictitious_addresses
            return self.phi_virtual_address(jnp.concatenate([mean_coordinates, virtual_address_coordinates], axis=-1))

        def step(carry, _):
            # Both updates use the coordinates of the previous step.
            h, h_virtual_address = carry
            h_next = h + dt * F(0, h, graph, h_virtual_address)
            h_virtual_address_next = h_virtual_address + dt * F_virtual(0, h, graph, h_virtual_address)
            return (h_next, h_virtual_address_next), None

        h = jnp.zeros([jnp.shape(graph.non_fictitious_addresses)[0], self.phi.out_size])
        h_virtual_address = jnp.zeros(self.virtual_address_size)

        dt = 1 / self.n_steps
        if self.use_scan:
            step_fn = jax.checkpoint(step) if self.use_remat else step
            (h, _), _ = jax.lax.scan(step_fn, (h, h_virtual_address), None, length=self.n_steps)
        else:
            carry = (h, h_virtual_address)
            for _ in range(self.n_steps):
                carry, _ = step(carry, None)
            h, _ = carry

        return h, {}

    @staticmethod
    def log_solved():
        """Log a message indicating successful ODE solve."""
        logger.info("ODE solved")
