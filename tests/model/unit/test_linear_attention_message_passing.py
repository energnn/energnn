#
# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
#
import chex
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from flax.nnx import initializers

from energnn.model.coupler.message_passing.message_passing_function import LinearAttentionMessagePassingFunction
from energnn.problem.example import LinearSystemProblemLoader

np.random.seed(0)

pb_loader = LinearSystemProblemLoader(seed=0, batch_size=4, n_max=10)
pb_batch = next(iter(pb_loader))
jax_context_batch, _ = pb_batch.get_context()
jax_context = jax.tree.map(lambda x: x[0], jax_context_batch)
coordinates = jnp.array(np.random.uniform(size=(10, 7)))
coordinates_batch = jnp.array(np.random.uniform(size=(4, 10, 7)))

AGGREGATIONS = ["mean", "sum"]


def _with_address_mask(non_fictitious_addresses):
    """Returns the test context graph with another mask of non-fictitious addresses."""
    return type(jax_context)(
        backend=jax_context._backend,
        hyper_edge_sets=jax_context.hyper_edge_sets,
        non_fictitious_addresses=non_fictitious_addresses,
        true_shape=jax_context.true_shape,
        current_shape=jax_context.current_shape,
    )


def _make_linear_attention(aggregation="mean", n_heads=1, out_size=8, seed=0, **kwargs):
    return LinearAttentionMessagePassingFunction(
        in_array_size=coordinates.shape[1],
        hidden_sizes=[4],
        aggregation=aggregation,
        n_heads=n_heads,
        out_size=out_size,
        seed=seed,
        **kwargs,
    )


def _naive_reference(mf, aggregation, mask):
    """Sums the values over every pair of non-fictitious addresses, weighted by query-key dot products."""
    key_size, n_heads = mf.key_size, mf.n_heads
    output = np.array(mf.mlp(coordinates), dtype=np.float64)[mask]
    query = output[:, :key_size].reshape(-1, n_heads, key_size // n_heads)
    key = output[:, key_size : 2 * key_size].reshape(-1, n_heads, key_size // n_heads)
    value = output[:, 2 * key_size :].reshape(-1, n_heads, mf.out_size // n_heads)
    # alpha[i, a, b] is the weight of the value of address b in the message of address a, for head i.
    alpha = np.einsum("aid,bid->iab", query, key)
    message = np.einsum("iab,biv->aiv", alpha, value).reshape(-1, mf.out_size)
    if aggregation == "mean":
        message = message / mask.sum()
    expected = np.zeros((mask.size, mf.out_size))
    expected[mask] = message
    return expected


@pytest.mark.parametrize("n_heads, key_size", [(1, None), (2, None), (2, 6)])
def test_mlp_out_size(n_heads, key_size):
    mf = _make_linear_attention(n_heads=n_heads, out_size=8, key_size=key_size)
    # The MLP outputs the queries, the keys and the values.
    expected_key_size = 8 if key_size is None else key_size
    assert mf.key_size == expected_key_size
    assert mf.mlp.sequential.layers[-1].out_features == 2 * expected_key_size + 8


@pytest.mark.parametrize("aggregation, n_heads, key_size", [("mean", 1, None), ("sum", 2, None), ("mean", 2, 4)])
def test_forward_shape_and_finite(aggregation, n_heads, key_size):
    mf = _make_linear_attention(aggregation=aggregation, n_heads=n_heads, out_size=8, key_size=key_size)
    out, info = mf(graph=jax_context, coordinates=coordinates, step_with_metrics=False)
    assert out.shape == (10, 8)
    assert bool(jnp.all(jnp.isfinite(out)))
    assert info == {}
    # The default outer activation is a tanh applied after the aggregation.
    identity_mf = _make_linear_attention(
        aggregation=aggregation, n_heads=n_heads, out_size=8, key_size=key_size, outer_activation=nnx.identity
    )
    pre_activation, _ = identity_mf(graph=jax_context, coordinates=coordinates)
    chex.assert_trees_all_close(out, jnp.tanh(pre_activation), atol=1e-6)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"aggregation": "max"}, "Unknown aggregation"),
        ({"n_heads": 0}, "at least 1"),
        ({"n_heads": 3}, r"out_size \(8\) must be divisible"),
        ({"n_heads": 2, "key_size": 7}, r"key_size \(7\) must be divisible"),
        ({"seed": None}, "Either seed or rngs"),
        ({"rngs": nnx.Rngs(0)}, "Seed must be None"),
    ],
)
def test_invalid_arguments_raise(kwargs, match):
    with pytest.raises(ValueError, match=match):
        _make_linear_attention(**kwargs)


@pytest.mark.parametrize("init", [{"seed": 5}, {"seed": None, "rngs": nnx.Rngs(5)}])
def test_deterministic_with_seed(init):
    out_a, _ = _make_linear_attention(n_heads=2, key_size=6, seed=5)(graph=jax_context, coordinates=coordinates)
    out_b, _ = _make_linear_attention(n_heads=2, key_size=6, **init)(graph=jax_context, coordinates=coordinates)
    chex.assert_trees_all_close(out_a, out_b, atol=1e-6)


@pytest.mark.parametrize("aggregation", AGGREGATIONS)
@pytest.mark.parametrize("n_heads, key_size", [(1, None), (2, None), (2, 6)])
def test_matches_reference(aggregation, n_heads, key_size):
    # Nonzero biases give fictitious addresses nonzero keys and values, which the reference leaves out.
    mf = _make_linear_attention(
        aggregation=aggregation,
        n_heads=n_heads,
        out_size=4,
        key_size=key_size,
        bias_init=initializers.constant(0.1),
        outer_activation=nnx.identity,
        seed=3,
    )
    out, _ = mf(graph=jax_context, coordinates=coordinates)
    mask = np.array(jax_context.non_fictitious_addresses) > 0
    assert 0 < mask.sum() < mask.size
    expected = _naive_reference(mf, aggregation, mask)
    np.testing.assert_allclose(np.array(out), expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("aggregation", AGGREGATIONS)
def test_fictitious_addresses_are_ignored(aggregation):
    # The output on the non-fictitious addresses is the output on the graph without the fictitious ones,
    # whatever their coordinates; nonzero biases make this fail if fictitious keys and values are summed.
    mf = _make_linear_attention(aggregation=aggregation, n_heads=2, out_size=4, bias_init=initializers.constant(0.1), seed=1)
    mask = np.array(jax_context.non_fictitious_addresses) > 0
    fictitious = (1.0 - jax_context.non_fictitious_addresses)[:, None]
    out, _ = mf(graph=jax_context, coordinates=coordinates + 1.0e3 * fictitious)
    out_restricted, _ = mf(graph=_with_address_mask(jnp.ones(int(mask.sum()))), coordinates=coordinates[mask])
    chex.assert_trees_all_close(out[mask], out_restricted, atol=1e-6)
    chex.assert_trees_all_close(out[~mask], jnp.zeros_like(out[~mask]))


@pytest.mark.parametrize("aggregation", AGGREGATIONS)
def test_permutation_equivariance(aggregation):
    mf = _make_linear_attention(aggregation=aggregation, n_heads=2, out_size=4, key_size=6, seed=2)
    out, _ = mf(graph=jax_context, coordinates=coordinates)
    perm = jnp.array(np.random.RandomState(0).permutation(10))
    permuted_graph = _with_address_mask(jax_context.non_fictitious_addresses[perm])
    out_permuted, _ = mf(graph=permuted_graph, coordinates=coordinates[perm])
    chex.assert_trees_all_close(out_permuted, out[perm], atol=1e-5)


@pytest.mark.parametrize("aggregation", AGGREGATIONS)
def test_replication(aggregation):
    # Duplicating every address leaves the mean unchanged and doubles the sum.
    mf = _make_linear_attention(aggregation=aggregation, n_heads=2, out_size=4, outer_activation=nnx.identity, seed=2)
    out, _ = mf(graph=jax_context, coordinates=coordinates)
    non_fictitious_addresses = jnp.concatenate([jax_context.non_fictitious_addresses] * 2)
    out_twice, _ = mf(graph=_with_address_mask(non_fictitious_addresses), coordinates=jnp.concatenate([coordinates] * 2))
    factor = 1.0 if aggregation == "mean" else 2.0
    chex.assert_trees_all_close(out_twice, jnp.concatenate([factor * out] * 2), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("aggregation", AGGREGATIONS)
@pytest.mark.parametrize("case", ["large_coordinates", "all_fictitious", "no_address"])
def test_extreme_inputs_are_finite(aggregation, case):
    # Large coordinates, a graph where every address is fictitious and a graph without addresses
    # give finite outputs and gradients; without non-fictitious address, the output is zero.
    mf = _make_linear_attention(aggregation=aggregation, n_heads=2, out_size=4, outer_activation=nnx.identity, seed=0)
    graph, coords = {
        "large_coordinates": (jax_context, coordinates * 1.0e3),
        "all_fictitious": (_with_address_mask(jnp.zeros_like(jax_context.non_fictitious_addresses)), coordinates),
        "no_address": (_with_address_mask(jnp.zeros((0,))), coordinates[:0]),
    }[case]
    graphdef, params = nnx.split(mf)

    def loss(params, graph, coords):
        return jnp.sum(nnx.merge(graphdef, params)(graph=graph, coordinates=coords)[0] ** 2)

    out, _ = mf(graph=graph, coordinates=coords)
    grads = jax.grad(loss)(params, graph, coords)
    assert out.shape == (coords.shape[0], 4)
    assert bool(jnp.all(jnp.isfinite(out)))
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in jax.tree.leaves(grads))
    if case != "large_coordinates":
        chex.assert_trees_all_close(out, jnp.zeros_like(out))


@pytest.mark.parametrize("aggregation", AGGREGATIONS)
def test_vmap_jit_safety(aggregation):
    mf = _make_linear_attention(aggregation=aggregation, n_heads=2, out_size=8, key_size=4, seed=1)

    def forward(message_function, graph, coords):
        return message_function(graph=graph, coordinates=coords, step_with_metrics=False)[0]

    batched = nnx.jit(nnx.vmap(forward, in_axes=(None, 0, 0), out_axes=0))
    out = batched(mf, jax_context_batch, coordinates_batch)
    assert out.shape == (4, 10, 8)
    # The batched output matches the output of each graph taken alone.
    out_first, _ = mf(graph=jax_context, coordinates=coordinates_batch[0])
    chex.assert_trees_all_close(out[0], out_first, atol=1e-5)
