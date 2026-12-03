# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from energnn.model import MultiHeadQKVMessagePassingFunction, TransformerCoupler, TransformerLayer
from energnn.model.ready_to_use import ReadyTransformerEquivariantGNN
from energnn.problem.example import LinearSystemProblemLoader

pb_loader = LinearSystemProblemLoader(seed=0, batch_size=4, n_max=10)
pb_batch = next(iter(pb_loader))
context_batch, _ = pb_batch.get_context()
context = jax.tree.map(lambda x: x[0], context_batch)

LATENT = 8


def make_layer(seed: int) -> TransformerLayer:
    rngs = nnx.Rngs(seed)
    return TransformerLayer(
        message_functions=[
            MultiHeadQKVMessagePassingFunction(
                in_graph_structure=pb_loader.context_structure,
                in_array_size=LATENT,
                hidden_sizes=[],
                n_heads=2,
                out_size=LATENT,
                outer_activation=lambda x: x,
                use_softmax=True,
                rngs=rngs,
            )
        ],
        messages_size=LATENT,
        latent_dimension=LATENT,
        ffn_hidden_sizes=[16],
        rngs=rngs,
    )


def test_transformer_coupler_shape_and_masking():
    coupler = TransformerCoupler(layers=[make_layer(0), make_layer(1)], seed=0)
    h, metrics = coupler(graph=context)
    n_addresses = context.non_fictitious_addresses.shape[0]
    assert h.shape == (n_addresses, LATENT)
    assert metrics == {}
    assert np.all(np.isfinite(h))
    fictitious = np.array(context.non_fictitious_addresses) == 0
    np.testing.assert_array_equal(np.array(h)[fictitious], 0.0)
    assert np.any(np.array(h)[~fictitious] != 0.0)


def test_transformer_coupler_layers_do_not_share_weights():
    coupler = TransformerCoupler(layers=[make_layer(0), make_layer(1)], seed=0)
    kernel_0 = coupler.layers[0].projection.kernel[...]
    kernel_1 = coupler.layers[1].projection.kernel[...]
    assert not np.allclose(kernel_0, kernel_1)


def test_transformer_coupler_vmap_jit_matches_single():
    coupler = TransformerCoupler(layers=[make_layer(0), make_layer(1)], seed=0)

    def f(coupler, graph):
        return coupler(graph=graph)[0]

    h_batch = nnx.jit(nnx.vmap(f, in_axes=(None, 0), out_axes=0))(coupler, context_batch)
    h_single, _ = coupler(graph=context)
    np.testing.assert_allclose(h_batch[0], h_single, rtol=1e-4, atol=1e-5)


def test_transformer_coupler_is_permutation_equivariant():
    """Relabelling the addresses permutes the output coordinates accordingly."""
    coupler = TransformerCoupler(layers=[make_layer(0), make_layer(1)], seed=0)
    h, _ = coupler(graph=context)

    n_addresses = context.non_fictitious_addresses.shape[0]
    permutation = np.random.default_rng(0).permutation(n_addresses)  # new address of each old address
    permuted = jax.tree.map(lambda x: x, context)
    for hyper_edge_set in permuted.hyper_edge_sets.values():
        if hyper_edge_set.port_dict is not None:
            hyper_edge_set.port_dict = {
                k: jnp.asarray(permutation)[v.astype(int)].astype(v.dtype) for k, v in hyper_edge_set.port_dict.items()
            }
    mask = np.zeros(n_addresses, dtype=np.array(context.non_fictitious_addresses).dtype)
    mask[permutation] = np.array(context.non_fictitious_addresses)
    permuted.non_fictitious_addresses = jnp.asarray(mask)

    h_permuted, _ = coupler(graph=permuted)
    np.testing.assert_allclose(np.array(h_permuted)[permutation], h, rtol=1e-4, atol=1e-5)


def test_transformer_coupler_rejects_bad_layers():
    with pytest.raises(ValueError):
        TransformerCoupler(layers=[], seed=0)


def test_ready_transformer_gnn_forward_and_gradient():
    model = ReadyTransformerEquivariantGNN(
        in_structure=pb_loader.context_structure,
        out_structure=pb_loader.decision_structure,
        n_breakpoints=10,
        latent_dimension=8,
        hidden_sizes=[8],
        n_layers=2,
        n_heads=2,
        seed=0,
    )
    decision, _ = model.forward_batch(graph=context_batch)
    assert np.all(np.isfinite(decision.feature_flat_array))

    def loss(model):
        out, _ = model.forward_batch(graph=context_batch)
        return jnp.sum(jnp.square(out.feature_flat_array))

    grads = nnx.grad(loss)(model)
    leaves = jax.tree.leaves(grads)
    assert all(np.all(np.isfinite(leaf)) for leaf in leaves)
    assert any(np.any(np.array(leaf) != 0.0) for leaf in leaves)
