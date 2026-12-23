# Copyright (c) 2025, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0

import logging
from typing import Any, Callable

import jax
import jax.numpy as jnp
from flax import nnx

from energnn.graph import Graph
from energnn.model.utils import MLP
from .message_passing_function import MessagePassingFunction
from .virtual_address import VirtualAddress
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

    If a ``virtual_address`` is given, its coordinates :math:`h_v` are appended to the coordinates of every
    address before applying the message functions, and :math:`h_v` is updated in parallel with the addresses:

    .. math::
        h_v(t+\delta t) = h_v(t) + \delta t \times \phi^v_\theta \left( \rho_{a \in \mathcal{A}_x} h_a(t), h_v(t) \right).

    :param phi: Outer MLP :math:`\phi_\theta`.
    :param message_functions: List of message functions :math:`(\psi^i_\theta)_i`. With a ``virtual_address``,
        their input size should be the output size of ``phi`` plus the size of the virtual address.
    :param n_steps: Number of message passing steps.
    :param use_scan: If True, iterate with :func:`jax.lax.scan` instead of an unrolled Python loop.
        This keeps the compiled program size independent of ``n_steps``.
    :param use_remat: If True (and ``use_scan``), apply :func:`jax.checkpoint` to each scan step,
        so the backward pass only stores the per-step carries instead of all intermediate activations.
    :param virtual_address: Optional :class:`VirtualAddress` connected to all the addresses.
    :raises ValueError: If the input size of the ``phi`` of ``virtual_address`` does not match.
    """

    def __init__(
        self,
        phi: MLP,
        message_functions: list[MessagePassingFunction],
        n_steps: int,
        use_scan: bool = True,
        use_remat: bool = True,
        virtual_address: VirtualAddress | None = None,
    ):
        super().__init__()
        if virtual_address is not None:
            virtual_address.check_address_size(phi.out_size)
        self.phi = phi
        self.message_functions = nnx.List(message_functions)
        self.n_steps = n_steps
        self.use_scan = use_scan
        self.use_remat = use_remat
        self.virtual_address = virtual_address

        self.dt = 1 / self.n_steps

    def __call__(self, graph: Graph, step_with_metrics: bool = False) -> tuple[jax.Array, dict]:

        h = jnp.zeros([jnp.shape(graph.non_fictitious_addresses)[0], self.phi.out_size])

        dt = 1 / self.n_steps

        if self.virtual_address is None:

            def step(carry, _):
                return carry + dt * self._residual(carry, graph), None

            h = self._integrate(step, h)

        else:
            virtual_address = self.virtual_address

            def step(carry, _):
                # The addresses and the virtual address are both updated from the coordinates of the previous step.
                h, h_virtual_address = carry
                h_virtual_address_next = h_virtual_address + dt * virtual_address(
                    graph=graph, coordinates=h, virtual_address_coordinates=h_virtual_address
                )
                h_next = h + dt * self._residual(virtual_address.concatenate(h, h_virtual_address), graph)
                return (h_next, h_virtual_address_next), None

            h, _ = self._integrate(step, (h, virtual_address.initial_coordinates()))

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
