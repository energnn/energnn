# Copyright (c) 2025, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.

import diffrax
from flax import nnx

from energnn.model import (
    GATv2MessagePassingFunction,
    GlobalAggregationMessagePassingFunction,
    LinearAttentionMessagePassingFunction,
    LocalSumMessagePassingFunction,
    MLP,
    MultiHeadQKVMessagePassingFunction,
    NODECoupler,
    RecurrentCoupler,
    VirtualAddress,
)
from energnn.problem.example import LinearSystemProblemLoader


def test_neural_ode_coupler():
    loader = LinearSystemProblemLoader(seed=0).__iter__()
    problem_batch = next(loader)
    context_batch, _ = problem_batch.get_context()

    coupler = NODECoupler(
        phi=MLP(in_size=4, hidden_sizes=[], out_size=4, seed=64, final_activation=nnx.tanh),
        message_functions=[
            LocalSumMessagePassingFunction(
                in_graph_structure=loader.context_structure,
                in_array_size=4,
                out_size=4,
                hidden_sizes=[4],
                activation=nnx.leaky_relu,
                final_activation=nnx.tanh,
                outer_activation=nnx.tanh,
                seed=64,
            )
        ],
        dt=0.25,
        stepsize_controller=diffrax.ConstantStepSize(),
        adjoint=diffrax.RecursiveCheckpointAdjoint(),
        solver=diffrax.Euler(),
        max_steps=10,
    )

    def f(coupler, graph):
        return coupler(graph=graph, step_with_metrics=False)

    coupler_vmap = nnx.jit(nnx.vmap(f, in_axes=(None, 0), out_axes=0))

    coordinates_batch, _ = coupler_vmap(coupler=coupler, graph=context_batch)


def test_recurrent_coupler():
    loader = LinearSystemProblemLoader(seed=0).__iter__()
    problem_batch = next(loader)
    context_batch, _ = problem_batch.get_context()

    coupler = RecurrentCoupler(
        phi=MLP(in_size=4, hidden_sizes=[], out_size=4, seed=64, final_activation=nnx.tanh),
        message_functions=[
            LocalSumMessagePassingFunction(
                in_graph_structure=loader.context_structure,
                in_array_size=4,
                out_size=4,
                hidden_sizes=[4],
                activation=nnx.leaky_relu,
                final_activation=nnx.tanh,
                outer_activation=nnx.tanh,
                seed=64,
            )
        ],
        n_steps=4,
    )

    def f(coupler, graph):
        return coupler(graph=graph, step_with_metrics=False)

    coupler_vmap = nnx.jit(nnx.vmap(f, in_axes=(None, 0), out_axes=0))

    coordinates_batch, _ = coupler_vmap(coupler=coupler, graph=context_batch)


def test_recurrent_coupler_with_gatv2():
    loader = LinearSystemProblemLoader(seed=0).__iter__()
    problem_batch = next(loader)
    context_batch, _ = problem_batch.get_context()

    coupler = RecurrentCoupler(
        phi=MLP(in_size=4, hidden_sizes=[], out_size=4, seed=64, final_activation=nnx.tanh),
        message_functions=[
            GATv2MessagePassingFunction(
                in_graph_structure=loader.context_structure,
                in_array_size=4,
                out_size=4,
                n_heads=2,
                hidden_sizes=[4],
                activation=nnx.leaky_relu,
                final_activation=nnx.tanh,
                outer_activation=nnx.tanh,
                seed=64,
            )
        ],
        n_steps=4,
    )

    def f(coupler, graph):
        return coupler(graph=graph, step_with_metrics=False)

    coupler_vmap = nnx.jit(nnx.vmap(f, in_axes=(None, 0), out_axes=0))

    coordinates_batch, _ = coupler_vmap(coupler=coupler, graph=context_batch)


def test_recurrent_coupler_with_multi_head_qkv():
    loader = LinearSystemProblemLoader(seed=0).__iter__()
    problem_batch = next(loader)
    context_batch, _ = problem_batch.get_context()

    coupler = RecurrentCoupler(
        phi=MLP(in_size=4, hidden_sizes=[], out_size=4, seed=64, final_activation=nnx.tanh),
        message_functions=[
            MultiHeadQKVMessagePassingFunction(
                in_graph_structure=loader.context_structure,
                in_array_size=4,
                out_size=4,
                n_heads=2,
                hidden_sizes=[4],
                activation=nnx.leaky_relu,
                final_activation=nnx.tanh,
                outer_activation=nnx.tanh,
                seed=64,
            )
        ],
        n_steps=4,
    )

    def f(coupler, graph):
        return coupler(graph=graph, step_with_metrics=False)

    coupler_vmap = nnx.jit(nnx.vmap(f, in_axes=(None, 0), out_axes=0))

    coordinates_batch, _ = coupler_vmap(coupler=coupler, graph=context_batch)


def test_recurrent_coupler_with_global_aggregation():
    loader = LinearSystemProblemLoader(seed=0).__iter__()
    problem_batch = next(loader)
    context_batch, _ = problem_batch.get_context()

    coupler = RecurrentCoupler(
        phi=MLP(in_size=8, hidden_sizes=[], out_size=4, seed=64, final_activation=nnx.tanh),
        message_functions=[
            LocalSumMessagePassingFunction(
                in_graph_structure=loader.context_structure,
                in_array_size=4,
                out_size=4,
                hidden_sizes=[4],
                activation=nnx.leaky_relu,
                final_activation=nnx.tanh,
                outer_activation=nnx.tanh,
                seed=64,
            ),
            GlobalAggregationMessagePassingFunction(
                in_array_size=4,
                out_size=4,
                aggregation="attention",
                n_heads=2,
                hidden_sizes=[4],
                activation=nnx.leaky_relu,
                final_activation=nnx.tanh,
                outer_activation=nnx.tanh,
                seed=64,
            ),
        ],
        n_steps=4,
    )

    def f(coupler, graph):
        return coupler(graph=graph, step_with_metrics=False)

    coupler_vmap = nnx.jit(nnx.vmap(f, in_axes=(None, 0), out_axes=0))

    coordinates_batch, _ = coupler_vmap(coupler=coupler, graph=context_batch)


def test_recurrent_coupler_with_linear_attention():
    loader = LinearSystemProblemLoader(seed=0).__iter__()
    problem_batch = next(loader)
    context_batch, _ = problem_batch.get_context()

    coupler = RecurrentCoupler(
        phi=MLP(in_size=8, hidden_sizes=[], out_size=4, seed=64, final_activation=nnx.tanh),
        message_functions=[
            LocalSumMessagePassingFunction(
                in_graph_structure=loader.context_structure,
                in_array_size=4,
                out_size=4,
                hidden_sizes=[4],
                activation=nnx.leaky_relu,
                final_activation=nnx.tanh,
                outer_activation=nnx.tanh,
                seed=64,
            ),
            LinearAttentionMessagePassingFunction(
                in_array_size=4,
                out_size=4,
                n_heads=2,
                hidden_sizes=[4],
                activation=nnx.leaky_relu,
                final_activation=nnx.tanh,
                outer_activation=nnx.tanh,
                seed=64,
            ),
        ],
        n_steps=4,
    )

    def f(coupler, graph):
        return coupler(graph=graph, step_with_metrics=False)

    coupler_vmap = nnx.jit(nnx.vmap(f, in_axes=(None, 0), out_axes=0))

    coordinates_batch, _ = coupler_vmap(coupler=coupler, graph=context_batch)


def test_neural_ode_coupler_with_virtual_address():
    loader = LinearSystemProblemLoader(seed=0).__iter__()
    problem_batch = next(loader)
    context_batch, _ = problem_batch.get_context()

    coupler = NODECoupler(
        phi=MLP(in_size=4, hidden_sizes=[], out_size=4, seed=64, final_activation=nnx.tanh),
        message_functions=[
            LocalSumMessagePassingFunction(
                in_graph_structure=loader.context_structure,
                in_array_size=6,
                out_size=4,
                hidden_sizes=[4],
                activation=nnx.leaky_relu,
                final_activation=nnx.tanh,
                outer_activation=nnx.tanh,
                seed=64,
            )
        ],
        dt=0.25,
        stepsize_controller=diffrax.ConstantStepSize(),
        adjoint=diffrax.RecursiveCheckpointAdjoint(),
        solver=diffrax.Euler(),
        max_steps=10,
        virtual_address=VirtualAddress(
            phi=MLP(in_size=6, hidden_sizes=[], out_size=2, seed=64, final_activation=nnx.tanh),
        ),
    )

    def f(coupler, graph):
        return coupler(graph=graph, step_with_metrics=False)

    coupler_vmap = nnx.jit(nnx.vmap(f, in_axes=(None, 0), out_axes=0))

    coordinates_batch, _ = coupler_vmap(coupler=coupler, graph=context_batch)


def test_recurrent_coupler_with_virtual_address_and_global_aggregation():
    loader = LinearSystemProblemLoader(seed=0).__iter__()
    problem_batch = next(loader)
    context_batch, _ = problem_batch.get_context()

    coupler = RecurrentCoupler(
        phi=MLP(in_size=8, hidden_sizes=[], out_size=4, seed=64, final_activation=nnx.tanh),
        message_functions=[
            LocalSumMessagePassingFunction(
                in_graph_structure=loader.context_structure,
                in_array_size=6,
                out_size=4,
                hidden_sizes=[4],
                activation=nnx.leaky_relu,
                final_activation=nnx.tanh,
                outer_activation=nnx.tanh,
                seed=64,
            ),
            GlobalAggregationMessagePassingFunction(
                in_array_size=6,
                out_size=4,
                aggregation="attention",
                n_heads=2,
                hidden_sizes=[4],
                activation=nnx.leaky_relu,
                final_activation=nnx.tanh,
                outer_activation=nnx.tanh,
                seed=64,
            ),
        ],
        n_steps=4,
        virtual_address=VirtualAddress(
            phi=MLP(in_size=6, hidden_sizes=[], out_size=2, seed=64, final_activation=nnx.tanh),
            aggregation="attention",
            n_heads=2,
            seed=64,
        ),
    )

    def f(coupler, graph):
        return coupler(graph=graph, step_with_metrics=False)

    coupler_vmap = nnx.jit(nnx.vmap(f, in_axes=(None, 0), out_axes=0))

    coordinates_batch, _ = coupler_vmap(coupler=coupler, graph=context_batch)
