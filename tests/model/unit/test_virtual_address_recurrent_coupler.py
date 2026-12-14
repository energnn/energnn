#
# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
#
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from energnn.model.coupler.message_passing.recurrent_coupler import VirtualAddressRecurrentCoupler
from energnn.model.utils import MLP
from energnn.problem.example import LinearSystemProblemLoader

np.random.seed(0)

pb_loader = LinearSystemProblemLoader(seed=0, batch_size=4, n_max=10)
pb_batch = next(iter(pb_loader))
jax_context_batch, _ = pb_batch.get_context()
jax_context = jax.tree.map(lambda x: x[0], jax_context_batch)
n_addresses = jax_context.non_fictitious_addresses.shape[0]

latent_size = 3
virtual_address_size = 2
features = jnp.array(np.random.uniform(-1, 1, size=(n_addresses, latent_size + virtual_address_size)))


class IdentityMessage:
    """Message function that returns the coordinates unchanged."""

    def __call__(self, *, graph, coordinates):
        return coordinates, {}


class FeatureMessage:
    """Local message function that adds a fixed feature to the coordinates of each address."""

    def __init__(self, features):
        self.features = features

    def __call__(self, *, graph, coordinates):
        return coordinates + self.features, {}


AGGREGATIONS = [
    {"aggregation": "mean"},
    {"aggregation": "sum"},
    {"aggregation": "max"},
    {"aggregation": "min"},
    {"aggregation": "attention", "n_heads": 3},
]
AGGREGATION_IDS = [kwargs["aggregation"] for kwargs in AGGREGATIONS]


def make_coupler(message_functions, n_steps=5, seed=0, **kwargs):
    """Convenience factory for VirtualAddressRecurrentCoupler."""
    in_size = latent_size + virtual_address_size
    if kwargs.get("aggregation") == "attention":
        kwargs.setdefault("seed", seed + 2)
    return VirtualAddressRecurrentCoupler(
        phi=MLP(
            in_size=len(message_functions) * in_size, hidden_sizes=[8], out_size=latent_size, activation=nnx.tanh, seed=seed
        ),
        message_functions=message_functions,
        n_steps=n_steps,
        virtual_address_size=virtual_address_size,
        phi_virtual_address=MLP(
            in_size=in_size, hidden_sizes=[8], out_size=virtual_address_size, activation=nnx.tanh, seed=seed + 1
        ),
        **kwargs,
    )


def _with_address_mask(non_fictitious_addresses):
    """Returns the test context graph with another mask of non-fictitious addresses."""
    return type(jax_context)(
        backend=jax_context._backend,
        hyper_edge_sets=jax_context.hyper_edge_sets,
        non_fictitious_addresses=non_fictitious_addresses,
        true_shape=jax_context.true_shape,
        current_shape=jax_context.current_shape,
    )


def _aggregate_reference(coupler, h, real):
    """Aggregation of the coordinates of the real addresses, written with numpy."""
    h_real = np.array(h)[real]
    if coupler.aggregation == "attention":
        scores = np.array(coupler.score(h))[real]
        weights = np.exp(scores - scores.max(axis=0))
        weights = weights / weights.sum(axis=0)
        values = h_real.reshape(h_real.shape[0], coupler.n_heads, -1)
        return np.einsum("nh,nhd->hd", weights, values).reshape(-1)
    return {"mean": np.mean, "sum": np.sum, "max": np.max, "min": np.min}[coupler.aggregation](h_real, axis=0)


def _reference(coupler, graph):
    """Explicit Euler loop, with the virtual address updated first if update_virtual_address_first."""
    real = np.array(graph.non_fictitious_addresses) == 1
    n = real.shape[0]
    h = jnp.zeros((n, latent_size))
    h_virtual_address = jnp.zeros(virtual_address_size)
    for _ in range(coupler.n_steps):
        aggregated = jnp.array(_aggregate_reference(coupler, h, real), dtype=jnp.float32)
        h_virtual_address_next = h_virtual_address + coupler.dt * coupler.phi_virtual_address(
            jnp.concatenate([aggregated, h_virtual_address])
        )
        h_virtual_address_seen = h_virtual_address_next if coupler.update_virtual_address_first else h_virtual_address
        coordinates = jnp.concatenate([h, jnp.tile(h_virtual_address_seen, (n, 1))], axis=-1)
        messages = jnp.concatenate([m(graph=graph, coordinates=coordinates)[0] for m in coupler.message_functions], -1)
        h = h + coupler.dt * coupler.phi(messages)
        h_virtual_address = h_virtual_address_next
    return h


def test_forward_shape_and_finite():
    coupler = make_coupler([IdentityMessage(), FeatureMessage(features)])
    out, info = coupler(graph=jax_context, step_with_metrics=False)
    assert out.shape == (n_addresses, latent_size)
    assert np.all(np.isfinite(np.array(out)))
    assert info == {}


@pytest.mark.parametrize("in_size, out_size", [(5, 1), (5, 3), (4, 2), (6, 2)])
def test_invalid_phi_virtual_address_raises(in_size, out_size):
    with pytest.raises(ValueError, match="phi_virtual_address"):
        VirtualAddressRecurrentCoupler(
            phi=MLP(in_size=5, hidden_sizes=[], out_size=3, seed=0),
            message_functions=[IdentityMessage()],
            n_steps=3,
            virtual_address_size=2,
            phi_virtual_address=MLP(in_size=in_size, hidden_sizes=[], out_size=out_size, seed=0),
        )


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"aggregation": "median"}, "Unknown aggregation"),
        ({"aggregation": "attention", "seed": 0}, "n_heads"),
        ({"aggregation": "attention", "n_heads": 0, "seed": 0}, "n_heads"),
        ({"aggregation": "attention", "n_heads": 2, "seed": 0}, "divisible"),
        ({"aggregation": "attention", "n_heads": 3}, "seed or rngs"),
    ],
)
def test_invalid_aggregation_raises(kwargs, match):
    with pytest.raises(ValueError, match=match):
        VirtualAddressRecurrentCoupler(
            phi=MLP(in_size=5, hidden_sizes=[], out_size=3, seed=0),
            message_functions=[IdentityMessage()],
            n_steps=3,
            virtual_address_size=2,
            phi_virtual_address=MLP(in_size=5, hidden_sizes=[], out_size=2, seed=0),
            **kwargs,
        )


def test_score_layer_only_with_attention():
    assert make_coupler([IdentityMessage()]).score is None
    coupler = make_coupler([IdentityMessage()], aggregation="attention", n_heads=3)
    assert coupler.score.in_features == latent_size
    assert coupler.score.out_features == 3


@pytest.mark.parametrize("update_virtual_address_first", [False, True])
@pytest.mark.parametrize("use_scan, use_remat", [(False, False), (True, False), (True, True)])
def test_matches_reference(use_scan, use_remat, update_virtual_address_first):
    coupler = make_coupler(
        [FeatureMessage(features)],
        n_steps=7,
        use_scan=use_scan,
        use_remat=use_remat,
        update_virtual_address_first=update_virtual_address_first,
    )
    out, _ = coupler(graph=jax_context, step_with_metrics=False)
    np.testing.assert_allclose(np.array(out), np.array(_reference(coupler, jax_context)), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("kwargs", AGGREGATIONS, ids=AGGREGATION_IDS)
def test_aggregation_matches_reference(kwargs):
    coupler = make_coupler([FeatureMessage(features)], n_steps=7, **kwargs)
    out, _ = coupler(graph=jax_context, step_with_metrics=False)
    np.testing.assert_allclose(np.array(out), np.array(_reference(coupler, jax_context)), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("kwargs", [{}, {"aggregation": "attention", "n_heads": 3, "update_virtual_address_first": True}])
def test_scan_gradients_match_unrolled(kwargs):
    coupler = make_coupler([FeatureMessage(features)], n_steps=7, **kwargs)

    def loss(c):
        out, _ = c(graph=jax_context, step_with_metrics=False)
        return jnp.sum(out**2)

    coupler.use_scan = False
    grads_unrolled = nnx.grad(loss)(coupler)

    coupler.use_scan = True
    coupler.use_remat = True
    grads_scan = nnx.grad(loss)(coupler)

    leaves_unrolled, leaves_scan = jax.tree.leaves(grads_unrolled), jax.tree.leaves(grads_scan)
    assert len(leaves_unrolled) == len(leaves_scan) > 0
    for g_u, g_s in zip(leaves_unrolled, leaves_scan):
        np.testing.assert_allclose(np.array(g_s), np.array(g_u), rtol=1e-5, atol=1e-6)
    # The virtual address contributes to the output.
    assert any(np.any(np.array(g) != 0) for g in jax.tree.leaves(grads_scan.phi_virtual_address))
    if coupler.score is not None:
        assert any(np.any(np.array(g) != 0) for g in jax.tree.leaves(grads_scan.score))


def test_virtual_address_reaches_all_addresses():
    mask = np.array(jax_context.non_fictitious_addresses)
    a, b = np.flatnonzero(mask)[:2]
    perturbed_features = features.at[b].add(1.0)

    out, _ = make_coupler([FeatureMessage(features)])(graph=jax_context, step_with_metrics=False)
    out_perturbed, _ = make_coupler([FeatureMessage(perturbed_features)])(graph=jax_context, step_with_metrics=False)

    # The message function is local, so address a only sees address b through the virtual address.
    assert not np.allclose(np.array(out[a]), np.array(out_perturbed[a]))


@pytest.mark.parametrize("update_virtual_address_first", [False, True])
def test_update_virtual_address_first_propagates_in_one_step(update_virtual_address_first):
    mask = np.array(jax_context.non_fictitious_addresses)
    a, b = np.flatnonzero(mask)[:2]
    perturbed_features = features.at[b].add(1.0)

    # Since h(0) = 0, address b only has an effect on h(1), so with two steps address a only sees it
    # if the virtual address is updated from h(1) before the second update of the addresses.
    kwargs = {"n_steps": 2, "update_virtual_address_first": update_virtual_address_first}
    out, _ = make_coupler([FeatureMessage(features)], **kwargs)(graph=jax_context, step_with_metrics=False)
    out_perturbed, _ = make_coupler([FeatureMessage(perturbed_features)], **kwargs)(graph=jax_context, step_with_metrics=False)

    assert np.allclose(np.array(out[a]), np.array(out_perturbed[a])) != update_virtual_address_first


@pytest.mark.parametrize("kwargs", AGGREGATIONS, ids=AGGREGATION_IDS)
def test_fictitious_addresses_are_ignored(kwargs):
    mask = jax_context.non_fictitious_addresses
    assert np.any(np.array(mask) == 0)
    perturbed_features = features + 1e3 * (1 - mask)[:, None]

    out, _ = make_coupler([FeatureMessage(features)], **kwargs)(graph=jax_context, step_with_metrics=False)
    out_perturbed, _ = make_coupler([FeatureMessage(perturbed_features)], **kwargs)(graph=jax_context, step_with_metrics=False)

    real = np.array(mask) == 1
    np.testing.assert_allclose(np.array(out_perturbed)[real], np.array(out)[real], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("kwargs", AGGREGATIONS, ids=AGGREGATION_IDS)
def test_permutation_equivariance(kwargs):
    # The message function is local, so only the addresses and the mask need to be permuted.
    permutation = np.random.permutation(n_addresses)
    permuted_graph = _with_address_mask(jax_context.non_fictitious_addresses[permutation])

    out, _ = make_coupler([FeatureMessage(features)], **kwargs)(graph=jax_context, step_with_metrics=False)
    out_permuted, _ = make_coupler([FeatureMessage(features[permutation])], **kwargs)(
        graph=permuted_graph, step_with_metrics=False
    )

    np.testing.assert_allclose(np.array(out_permuted), np.array(out)[permutation], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("kwargs", AGGREGATIONS, ids=AGGREGATION_IDS)
@pytest.mark.parametrize(
    "non_fictitious_addresses", [jnp.zeros(n_addresses), jnp.zeros(0)], ids=["all_fictitious", "no_address"]
)
def test_graph_without_real_addresses_is_finite(non_fictitious_addresses, kwargs):
    graph = _with_address_mask(non_fictitious_addresses)
    out, _ = make_coupler([IdentityMessage()], **kwargs)(graph=graph, step_with_metrics=False)
    assert out.shape == (non_fictitious_addresses.shape[0], latent_size)
    assert np.all(np.isfinite(np.array(out)))


def test_deterministic_with_seed():
    out_1, _ = make_coupler([FeatureMessage(features)], seed=7)(graph=jax_context, step_with_metrics=False)
    out_2, _ = make_coupler([FeatureMessage(features)], seed=7)(graph=jax_context, step_with_metrics=False)
    out_3, _ = make_coupler([FeatureMessage(features)], seed=8)(graph=jax_context, step_with_metrics=False)
    np.testing.assert_array_equal(np.array(out_1), np.array(out_2))
    assert not np.allclose(np.array(out_1), np.array(out_3))


def test_vmap_jit_safety():
    coupler = make_coupler([IdentityMessage()])

    def f(coupler, graph):
        return coupler(graph=graph, step_with_metrics=False)

    out_batch, _ = nnx.jit(nnx.vmap(f, in_axes=(None, 0), out_axes=0))(coupler, jax_context_batch)
    for i in range(out_batch.shape[0]):
        out, _ = coupler(graph=jax.tree.map(lambda x: x[i], jax_context_batch), step_with_metrics=False)
        np.testing.assert_allclose(np.array(out_batch[i]), np.array(out), rtol=1e-5, atol=1e-6)
