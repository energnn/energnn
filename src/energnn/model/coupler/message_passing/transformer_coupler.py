# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0

import jax
import jax.numpy as jnp
from flax import nnx

from energnn.graph import Graph
from energnn.model.utils import MLP, Activation
from .message_passing_function import MessagePassingFunction
from ..coupler import Coupler


class TransformerLayer(nnx.Module):
    r"""
    One layer of a :class:`TransformerCoupler`: a message passing sub-layer followed by a feed-forward sub-layer.

    .. math::
        h' &= h + W \left[\psi^1_\theta(\operatorname{norm}(h); x), \dots, \psi^n_\theta(\operatorname{norm}(h); x)\right], \\
        h'' &= h' + \operatorname{FFN}(\operatorname{norm}(h')),

    where :math:`(\psi^i_\theta)_i` are message functions (typically attention-based),
    :math:`W` is a linear projection of the concatenated messages onto the latent dimension,
    and :math:`\operatorname{norm}` is a layer normalization.

    :param message_functions: List of message functions :math:`(\psi^i_\theta)_i`, which should take
        coordinates of size ``latent_dimension`` as input.
    :param messages_size: Total size of the concatenated outputs of the message functions.
    :param latent_dimension: Dimension of address latent coordinates.
    :param ffn_hidden_sizes: Hidden sizes of the feed-forward network.
    :param activation: Activation of the feed-forward network.
    :param rngs: ``nnx.Rngs`` used to initialize sub-layers.
    :param seed: Optional seed for RNG streams used to initialize sub-layers.
    """

    def __init__(
        self,
        *,
        message_functions: list[MessagePassingFunction],
        messages_size: int,
        latent_dimension: int,
        ffn_hidden_sizes: list[int],
        activation: Activation = nnx.silu,
        rngs: nnx.Rngs | None = None,
        seed: int | None = None,
    ):
        if seed is not None:
            rngs = nnx.Rngs(seed)
        elif rngs is None:
            raise ValueError("Either 'rngs' or 'seed' must be provided to initialize TransformerLayer.")
        self.latent_dimension = latent_dimension
        self.message_functions = nnx.List(message_functions)
        self.message_norm = nnx.LayerNorm(latent_dimension, rngs=rngs)
        self.projection = nnx.Linear(in_features=messages_size, out_features=latent_dimension, use_bias=False, rngs=rngs)
        self.ffn_norm = nnx.LayerNorm(latent_dimension, rngs=rngs)
        self.ffn = MLP(
            in_size=latent_dimension,
            hidden_sizes=ffn_hidden_sizes,
            activation=activation,
            out_size=latent_dimension,
            rngs=rngs,
        )

    def __call__(self, *, graph: Graph, coordinates: jax.Array) -> jax.Array:
        normalized = self.message_norm(coordinates)
        messages = [m(graph=graph, coordinates=normalized)[0] for m in self.message_functions]
        coordinates = coordinates + self.projection(jnp.concatenate(messages, axis=-1))
        return coordinates + self.ffn(self.ffn_norm(coordinates))


class TransformerCoupler(Coupler):
    r"""
    Output coordinates are computed by a stack of layers that do not share their weights.

    Starting from :math:`h_a = [0, \dots, 0]` for every address :math:`a \in \mathcal{A}_x`,
    each :class:`TransformerLayer` updates the latent coordinates with a message passing sub-layer
    and a feed-forward sub-layer. Unlike :class:`RecurrentCoupler`, which iterates a single residual
    function, every layer has its own parameters.

    With attention-based message functions, each address attends to its incident hyper-edges of
    all classes, which makes this coupler a sparse graph transformer whose attention pattern is
    the structure of the input graph. Long-range interactions can be introduced by adding
    hyper-edge classes to the graph, without changing the coupler.

    A layer normalization is applied to the output coordinates.

    :param layers: List of layers, applied in order.
    :param rngs: ``nnx.Rngs`` used to initialize the final normalization.
    :param seed: Optional seed for RNG streams used to initialize the final normalization.
    """

    def __init__(self, *, layers: list[TransformerLayer], rngs: nnx.Rngs | None = None, seed: int | None = None):
        super().__init__()
        if len(layers) == 0:
            raise ValueError("TransformerCoupler requires at least one layer.")
        latent_dimensions = {layer.latent_dimension for layer in layers}
        if len(latent_dimensions) > 1:
            raise ValueError(f"All layers must share the same latent dimension, got {sorted(latent_dimensions)}.")
        self.latent_dimension = layers[0].latent_dimension
        self.layers = nnx.List(layers)
        self.final_norm = nnx.LayerNorm(self.latent_dimension, rngs=rngs if rngs is not None else nnx.Rngs(seed or 0))

    def __call__(self, graph: Graph, step_with_metrics: bool = False) -> tuple[jax.Array, dict]:
        address_mask = jnp.expand_dims(graph.non_fictitious_addresses, -1)
        h = jnp.zeros([jnp.shape(graph.non_fictitious_addresses)[0], self.latent_dimension])
        for layer in self.layers:
            h = layer(graph=graph, coordinates=h) * address_mask
        return self.final_norm(h) * address_mask, {}
