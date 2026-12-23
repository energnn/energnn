#
# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
#
import diffrax
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from energnn.model.coupler.message_passing.node_coupler import NODECoupler
from energnn.model.coupler.message_passing.recurrent_coupler import RecurrentCoupler
from energnn.model.coupler.message_passing.virtual_address import VirtualAddress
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
COUPLERS = ["recurrent", "node"]


def make_virtual_address(seed=0, **kwargs):
    """Convenience factory for VirtualAddress."""
    if kwargs.get("aggregation") == "attention":
        kwargs.setdefault("seed", seed + 2)
    phi = MLP(
        in_size=latent_size + virtual_address_size,
        hidden_sizes=[8],
        out_size=virtual_address_size,
        activation=nnx.tanh,
        seed=seed + 1,
    )
    return VirtualAddress(phi=phi, **kwargs)


def make_coupler(coupler, message_functions, n_steps=4, seed=0, use_scan=True, use_remat=True, **kwargs):
    """Convenience factory for a RecurrentCoupler or a NODECoupler with an explicit Euler solver."""
    phi = MLP(
        in_size=len(message_functions) * (latent_size + virtual_address_size),
        hidden_sizes=[8],
        out_size=latent_size,
        activation=nnx.tanh,
        seed=seed,
    )
    virtual_address = make_virtual_address(seed=seed, **kwargs)
    if coupler == "recurrent":
        return RecurrentCoupler(
            phi=phi,
            message_functions=message_functions,
            n_steps=n_steps,
            use_scan=use_scan,
            use_remat=use_remat,
            virtual_address=virtual_address,
        )
    return NODECoupler(
        phi=phi,
        message_functions=message_functions,
        dt=1 / n_steps,
        stepsize_controller=diffrax.ConstantStepSize(),
        adjoint=diffrax.RecursiveCheckpointAdjoint(),
        solver=diffrax.Euler(),
        max_steps=2 * n_steps,
        virtual_address=virtual_address,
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


def _aggregate_reference(virtual_address, h, real):
    """Aggregation of the coordinates of the real addresses, written with numpy."""
    h_real = np.array(h)[real]
    if virtual_address.aggregation == "attention":
        scores = np.array(virtual_address.score(h))[real]
        weights = np.exp(scores - scores.max(axis=0))
        weights = weights / weights.sum(axis=0)
        values = h_real.reshape(h_real.shape[0], virtual_address.n_heads, -1)
        return np.einsum("nh,nhd->hd", weights, values).reshape(-1)
    return {"mean": np.mean, "sum": np.sum, "max": np.max, "min": np.min}[virtual_address.aggregation](h_real, axis=0)


def _reference(coupler, graph, n_steps):
    """Explicit Euler loop, with the addresses and the virtual address updated from the previous step."""
    virtual_address = coupler.virtual_address
    real = np.array(graph.non_fictitious_addresses) == 1
    n = real.shape[0]
    dt = 1 / n_steps
    h = jnp.zeros((n, latent_size))
    h_virtual_address = jnp.zeros(virtual_address_size)
    for _ in range(n_steps):
        aggregated = jnp.array(_aggregate_reference(virtual_address, h, real), dtype=jnp.float32)
        h_virtual_address_next = h_virtual_address + dt * virtual_address.phi(jnp.concatenate([aggregated, h_virtual_address]))
        coordinates = jnp.concatenate([h, jnp.tile(h_virtual_address, (n, 1))], axis=-1)
        messages = jnp.concatenate([m(graph=graph, coordinates=coordinates)[0] for m in coupler.message_functions], -1)
        h = h + dt * coupler.phi(messages)
        h_virtual_address = h_virtual_address_next
    return h


@pytest.mark.parametrize("coupler", COUPLERS)
def test_forward_shape_and_finite(coupler):
    out, info = make_coupler(coupler, [IdentityMessage(), FeatureMessage(features)])(
        graph=jax_context, step_with_metrics=False
    )
    assert out.shape == (n_addresses, latent_size)
    assert np.all(np.isfinite(np.array(out)))
    assert info == {}


def test_virtual_address_is_none_by_default():
    phi = MLP(in_size=latent_size, hidden_sizes=[], out_size=latent_size, seed=0)
    assert RecurrentCoupler(phi=phi, message_functions=[IdentityMessage()], n_steps=3).virtual_address is None
    node = NODECoupler(
        phi=phi,
        message_functions=[IdentityMessage()],
        dt=0.5,
        stepsize_controller=diffrax.ConstantStepSize(),
        adjoint=diffrax.RecursiveCheckpointAdjoint(),
        solver=diffrax.Euler(),
        max_steps=2,
    )
    assert node.virtual_address is None


def test_sizes():
    virtual_address = make_virtual_address()
    assert virtual_address.size == virtual_address_size
    assert virtual_address.address_size == latent_size
    np.testing.assert_array_equal(np.array(virtual_address.initial_coordinates()), np.zeros(virtual_address_size))
    h = jnp.arange(2 * latent_size, dtype=jnp.float32).reshape(2, latent_size)
    h_virtual_address = jnp.array([10.0, 20.0])
    np.testing.assert_array_equal(
        np.array(virtual_address.concatenate(h, h_virtual_address)),
        np.array([[0, 1, 2, 10, 20], [3, 4, 5, 10, 20]], dtype=np.float32),
    )


@pytest.mark.parametrize("in_size", [1, 2])
def test_invalid_phi_raises(in_size):
    with pytest.raises(ValueError, match="phi.in_size"):
        VirtualAddress(phi=MLP(in_size=in_size, hidden_sizes=[], out_size=2, seed=0))


@pytest.mark.parametrize("coupler", COUPLERS)
@pytest.mark.parametrize("in_size", [4, 6])
def test_address_size_mismatch_raises(coupler, in_size):
    virtual_address = VirtualAddress(phi=MLP(in_size=in_size, hidden_sizes=[], out_size=2, seed=0))
    phi = MLP(in_size=5, hidden_sizes=[], out_size=3, seed=0)
    with pytest.raises(ValueError, match="virtual_address.phi.in_size"):
        if coupler == "recurrent":
            RecurrentCoupler(phi=phi, message_functions=[IdentityMessage()], n_steps=3, virtual_address=virtual_address)
        else:
            NODECoupler(
                phi=phi,
                message_functions=[IdentityMessage()],
                dt=0.5,
                stepsize_controller=diffrax.ConstantStepSize(),
                adjoint=diffrax.RecursiveCheckpointAdjoint(),
                solver=diffrax.Euler(),
                max_steps=2,
                virtual_address=virtual_address,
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
        VirtualAddress(phi=MLP(in_size=5, hidden_sizes=[], out_size=2, seed=0), **kwargs)


def test_score_layer_only_with_attention():
    assert make_virtual_address().score is None
    virtual_address = make_virtual_address(aggregation="attention", n_heads=3)
    assert virtual_address.score.in_features == latent_size
    assert virtual_address.score.out_features == 3


@pytest.mark.parametrize("use_scan, use_remat", [(False, False), (True, False), (True, True)])
def test_recurrent_matches_reference(use_scan, use_remat):
    coupler = make_coupler("recurrent", [FeatureMessage(features)], n_steps=7, use_scan=use_scan, use_remat=use_remat)
    out, _ = coupler(graph=jax_context, step_with_metrics=False)
    np.testing.assert_allclose(np.array(out), np.array(_reference(coupler, jax_context, 7)), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("coupler", COUPLERS)
@pytest.mark.parametrize("kwargs", AGGREGATIONS, ids=AGGREGATION_IDS)
def test_aggregation_matches_reference(coupler, kwargs):
    # With the Euler solver and a constant step size, the NODECoupler follows the same recurrence.
    coupler = make_coupler(coupler, [FeatureMessage(features)], n_steps=4, **kwargs)
    out, _ = coupler(graph=jax_context, step_with_metrics=False)
    np.testing.assert_allclose(np.array(out), np.array(_reference(coupler, jax_context, 4)), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("kwargs", [{}, {"aggregation": "attention", "n_heads": 3}])
def test_scan_gradients_match_unrolled(kwargs):
    coupler = make_coupler("recurrent", [FeatureMessage(features)], n_steps=7, **kwargs)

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


@pytest.mark.parametrize("coupler", COUPLERS)
@pytest.mark.parametrize("kwargs", [{}, {"aggregation": "attention", "n_heads": 3}])
def test_gradients_reach_virtual_address(coupler, kwargs):
    coupler = make_coupler(coupler, [FeatureMessage(features)], **kwargs)

    def loss(c):
        out, _ = c(graph=jax_context, step_with_metrics=False)
        return jnp.sum(out**2)

    grads = nnx.grad(loss)(coupler)
    assert all(np.all(np.isfinite(np.array(g))) for g in jax.tree.leaves(grads))
    assert any(np.any(np.array(g) != 0) for g in jax.tree.leaves(grads.virtual_address.phi))
    if coupler.virtual_address.score is not None:
        assert any(np.any(np.array(g) != 0) for g in jax.tree.leaves(grads.virtual_address.score))


@pytest.mark.parametrize("coupler", COUPLERS)
def test_virtual_address_reaches_all_addresses(coupler):
    mask = np.array(jax_context.non_fictitious_addresses)
    a, b = np.flatnonzero(mask)[:2]
    perturbed_features = features.at[b].add(1.0)

    out, _ = make_coupler(coupler, [FeatureMessage(features)])(graph=jax_context, step_with_metrics=False)
    out_perturbed, _ = make_coupler(coupler, [FeatureMessage(perturbed_features)])(graph=jax_context, step_with_metrics=False)

    # The message function is local, so address a only sees address b through the virtual address.
    assert not np.allclose(np.array(out[a]), np.array(out_perturbed[a]))


@pytest.mark.parametrize("coupler", COUPLERS)
def test_parallel_update_takes_two_steps(coupler):
    mask = np.array(jax_context.non_fictitious_addresses)
    a, b = np.flatnonzero(mask)[:2]
    perturbed_features = features.at[b].add(1.0)

    # Since h(0) = 0, address b only has an effect on h(1), which reaches the virtual address at the second
    # step and the other addresses at the third one.
    for n_steps, sees_b in [(2, False), (3, True)]:
        out, _ = make_coupler(coupler, [FeatureMessage(features)], n_steps=n_steps)(graph=jax_context)
        out_perturbed, _ = make_coupler(coupler, [FeatureMessage(perturbed_features)], n_steps=n_steps)(graph=jax_context)
        assert np.allclose(np.array(out[a]), np.array(out_perturbed[a])) != sees_b


@pytest.mark.parametrize("coupler", COUPLERS)
@pytest.mark.parametrize("kwargs", AGGREGATIONS, ids=AGGREGATION_IDS)
def test_fictitious_addresses_are_ignored(coupler, kwargs):
    mask = jax_context.non_fictitious_addresses
    assert np.any(np.array(mask) == 0)
    perturbed_features = features + 1e3 * (1 - mask)[:, None]

    out, _ = make_coupler(coupler, [FeatureMessage(features)], **kwargs)(graph=jax_context, step_with_metrics=False)
    out_perturbed, _ = make_coupler(coupler, [FeatureMessage(perturbed_features)], **kwargs)(
        graph=jax_context, step_with_metrics=False
    )

    real = np.array(mask) == 1
    np.testing.assert_allclose(np.array(out_perturbed)[real], np.array(out)[real], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("coupler", COUPLERS)
@pytest.mark.parametrize("kwargs", AGGREGATIONS, ids=AGGREGATION_IDS)
def test_permutation_equivariance(coupler, kwargs):
    # The message function is local, so only the addresses and the mask need to be permuted.
    permutation = np.random.permutation(n_addresses)
    permuted_graph = _with_address_mask(jax_context.non_fictitious_addresses[permutation])

    out, _ = make_coupler(coupler, [FeatureMessage(features)], **kwargs)(graph=jax_context, step_with_metrics=False)
    out_permuted, _ = make_coupler(coupler, [FeatureMessage(features[permutation])], **kwargs)(
        graph=permuted_graph, step_with_metrics=False
    )

    np.testing.assert_allclose(np.array(out_permuted), np.array(out)[permutation], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("coupler", COUPLERS)
@pytest.mark.parametrize("kwargs", AGGREGATIONS, ids=AGGREGATION_IDS)
@pytest.mark.parametrize(
    "non_fictitious_addresses", [jnp.zeros(n_addresses), jnp.zeros(0)], ids=["all_fictitious", "no_address"]
)
def test_graph_without_real_addresses_is_finite(non_fictitious_addresses, kwargs, coupler):
    graph = _with_address_mask(non_fictitious_addresses)
    out, _ = make_coupler(coupler, [IdentityMessage()], **kwargs)(graph=graph, step_with_metrics=False)
    assert out.shape == (non_fictitious_addresses.shape[0], latent_size)
    assert np.all(np.isfinite(np.array(out)))


@pytest.mark.parametrize("coupler", COUPLERS)
def test_deterministic_with_seed(coupler):
    out_1, _ = make_coupler(coupler, [FeatureMessage(features)], seed=7)(graph=jax_context, step_with_metrics=False)
    out_2, _ = make_coupler(coupler, [FeatureMessage(features)], seed=7)(graph=jax_context, step_with_metrics=False)
    out_3, _ = make_coupler(coupler, [FeatureMessage(features)], seed=8)(graph=jax_context, step_with_metrics=False)
    np.testing.assert_array_equal(np.array(out_1), np.array(out_2))
    assert not np.allclose(np.array(out_1), np.array(out_3))


@pytest.mark.parametrize("coupler", COUPLERS)
def test_vmap_jit_safety(coupler):
    coupler = make_coupler(coupler, [IdentityMessage()])

    def f(coupler, graph):
        return coupler(graph=graph, step_with_metrics=False)

    out_batch, _ = nnx.jit(nnx.vmap(f, in_axes=(None, 0), out_axes=0))(coupler, jax_context_batch)
    for i in range(out_batch.shape[0]):
        out, _ = coupler(graph=jax.tree.map(lambda x: x[i], jax_context_batch), step_with_metrics=False)
        np.testing.assert_allclose(np.array(out_batch[i]), np.array(out), rtol=1e-5, atol=1e-6)
