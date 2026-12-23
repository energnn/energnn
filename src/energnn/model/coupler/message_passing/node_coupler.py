# Copyright (c) 2025, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0

import logging

import diffrax
import jax
import jax.numpy as jnp
from flax import nnx

from energnn.graph import Graph
from energnn.model.utils import MLP
from .message_passing_function import MessagePassingFunction
from .virtual_address import VirtualAddress
from ..coupler import Coupler

logger = logging.getLogger(__name__)


class NODECoupler(Coupler):
    r"""
    Output coordinates are computed by solving a Neural Ordinary Differential Equation.

    The following ordinary differential equation is integrated between 0 and 1:

    .. math::
        \forall a \in \mathcal{A}_x, \frac{dh_a}{dt} = \phi_\theta(\psi^1_\theta(h;x)_a, \dots, \psi^n_\theta(h;x)_a),

    with the following initial condition:

    .. math::
        \forall a \in \mathcal{A}_x, h_a(t=0) = [0, \dots, 0].

    If a ``virtual_address`` is given, its coordinates :math:`h_v` are appended to the coordinates of every
    address before applying the message functions, and :math:`h_v` is integrated together with the addresses:

    .. math::
        \frac{dh_v}{dt} = \phi^v_\theta \left( \rho_{a \in \mathcal{A}_x} h_a, h_v \right),
        \qquad h_v(t=0) = [0, \dots, 0].

    Implementation relies on Patrick Kidger's `Diffrax <https://docs.kidger.site/diffrax/>`_.

    :param phi: Outer MLP :math:`\phi_\theta`.
    :param message_functions: List of message functions :math:`(\psi^i_\theta)_i`. With a ``virtual_address``,
        their input size should be the output size of ``phi`` plus the size of the virtual address.
    :param latent_dimension: Dimension of address latent coordinates.
    :param dt: Initial step size value.
    :param stepsize_controller: Controller for adaptive step size methods.
    :param adjoint: Method used for backpropagation.
    :param solver: Numerical solver for the ODE.
    :param max_steps: Maximum number of steps allowed for the solving of the ODE.
    :param virtual_address: Optional :class:`VirtualAddress` connected to all the addresses.
    :raises ValueError: If the input size of the ``phi`` of ``virtual_address`` does not match.
    """

    def __init__(
        self,
        phi: MLP,
        message_functions: list[MessagePassingFunction],
        dt: float,
        stepsize_controller: diffrax.AbstractStepSizeController,
        adjoint: diffrax.AbstractAdjoint,
        solver: diffrax.AbstractSolver,
        max_steps: int,
        virtual_address: VirtualAddress | None = None,
    ):
        super().__init__()
        if virtual_address is not None:
            virtual_address.check_address_size(phi.out_size)
        self.phi = phi
        self.message_functions = nnx.List(message_functions)
        self.dt = dt
        self.stepsize_controller = stepsize_controller
        self.solver = solver
        self.adjoint = adjoint
        self.max_steps = max_steps
        self.virtual_address = virtual_address

    def __call__(self, graph: Graph, step_with_metrics: bool = False) -> tuple[jax.Array, dict]:

        virtual_address = self.virtual_address

        def F(t, y, graph):
            """Second member of the Neural ODE."""
            if virtual_address is None:
                return self._residual(y, graph)
            # The addresses and the virtual address are integrated as a single system.
            coordinates, virtual_address_coordinates = y
            return (
                self._residual(virtual_address.concatenate(coordinates, virtual_address_coordinates), graph),
                virtual_address(graph=graph, coordinates=coordinates, virtual_address_coordinates=virtual_address_coordinates),
            )

        h_0 = jnp.zeros([jnp.shape(graph.non_fictitious_addresses)[0], self.phi.out_size])
        y_0 = h_0 if virtual_address is None else (h_0, virtual_address.initial_coordinates())

        solution = diffrax.diffeqsolve(
            terms=diffrax.ODETerm(F),
            solver=self.solver,
            t0=0,
            t1=1,
            dt0=self.dt,
            y0=y_0,
            saveat=diffrax.SaveAt(t1=True),
            args=graph,
            stepsize_controller=self.stepsize_controller,
            adjoint=self.adjoint,
            max_steps=self.max_steps,
        )
        h = solution.ys if virtual_address is None else solution.ys[0]
        return h[-1], {}

    def _residual(self, coordinates: jax.Array, graph: Graph) -> jax.Array:
        """Residual function, which applies the message functions and the outer MLP to the coordinates."""
        messages = []
        for m in self.message_functions:
            message, metrics = m(graph=graph, coordinates=coordinates)
            messages.append(message)
        return self.phi(jnp.concatenate(messages, axis=-1))

    @staticmethod
    def log_solved():
        """Log a message indicating successful ODE solve."""
        logger.info("ODE solved")
