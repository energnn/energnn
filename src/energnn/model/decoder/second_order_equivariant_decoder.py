# Copyright (c) 2025, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0

from abc import ABC

import jax
import jax.numpy as jnp
from flax import nnx
from flax.nnx import initializers
from flax.typing import Dtype, Initializer
from jax import lax

from energnn.graph import Graph, GraphStructure, HyperEdgeSet
from energnn.model.utils import Activation, MLP, gather
from .decoder import Decoder

GRAPH_STRUCTURES = "graph_structures"


class SecondOrderGraphStructure(dict):
    """This type of output structure defines a pair of classes per output features.

    Instead of displaying a simple class -> feature hierarchy like the `energnn.graph.GraphStructure` objects,
    it displays a class 0 -> class 1 -> feature hierarchy. It can also be seen as a supplementary hierarchy defined
    on top the classical `energnn.graph.GraphStructure`.
    """

    def __init__(self, graph_structures: dict[str, GraphStructure]):
        super().__init__()
        self[GRAPH_STRUCTURES] = graph_structures

    @classmethod
    def from_dict(cls, *, graph_structure_dict: dict[str, GraphStructure]) -> "SecondOrderGraphStructure":
        return cls(graph_structure_dict)

    @property
    def graph_structures(self) -> dict[str, GraphStructure]:
        return self[GRAPH_STRUCTURES]

    def __str__(self):
        return "\n\n".join(f"[{k}]\n{v}" for k, v in self.graph_structures.items())

    def _repr_pretty_(self, p, cycle: bool) -> None:
        """Display the formatted text in IPython/Jupyter instead of the raw dict ``repr``."""
        p.text("..." if cycle else str(self))


class SecondOrderEquivariantDecoder(Decoder, ABC):
    """Abstract base class for second-order equivariant decoders that produce outputs per pairs of hyper-edges.

    Equivariant decoders preserve the structure of the input graph and produce
    predictions for each pair of hyper-edge in a permutation-equivariant manner.
    """

    def __init__(self, *, out_structure: SecondOrderGraphStructure):
        super().__init__()
        self.out_structure = out_structure


class MLPSecondOrderEquivariantDecoder(SecondOrderEquivariantDecoder):
    r"""Second-order equivariant decoder that applies class-specific MLPs over hyper-edge features and latent coordinates.

    .. math::
        \forall c \in \mathcal{C}, c' \in \mathcal{C}', \forall e \in \mathcal{E}^c_x, \forall e' \in \mathcal{E}^{c'}_x,
        \hat{y}_{e,e'} = \phi_\theta^{c, c'}(x_e, x_{e'}, h_e, h_{e'}),

    where :math:`\phi_\theta^{c,c'}` is an MLP specific to the pair $(c, c')$.

    Materializing the MLP input and activations of all the :math:`n_c \times n_{c'}` pairs at once is intractable
    for large graphs, so the computation relies on two exact rewritings of the MLP:

    - The first layer is linear, so it is applied separately to the two hyper-edges of a pair, and the
      per-pair concatenated input is never built.
    - If ``block_size`` is set, pairs are processed by blocks of ``block_size`` hyper-edges of the first class.
      Each block is wrapped in :func:`jax.checkpoint`, so that its activations are recomputed during the
      backward pass instead of being stored : the peak memory of both the forward and the backward passes is
      one block of activations, at the cost of one additional forward pass of the decoder when differentiating.

    :param in_graph_structure: Input graph structure.
    :param in_array_size: Size of the input coordinate arrays.
    :param hidden_sizes: Hidden sizes of the MLPs :math:`\phi_\theta^{c,c'}`.
    :param activation: Activation of the MLP :math:`\phi_\theta^{c,c'}`.
    :param out_structure: Second order graph structure of the output.
    :param use_bias: Whether to use bias in the MLPs :math:`\phi_\theta^{c,c'}`.
    :param kernel_init: Kernel initializer for the MLPs :math:`\phi_\theta^{c,c'}`.
    :param bias_init: Bias initializer for the MLPs :math:`\phi_\theta^{c,c'}`.
    :param final_activation: Activation of the final layer of the MLPs :math:`\phi_\theta^{c,c'}`.
    :param encoded_feature_size: None if the input data has not been encoded, otherwise the size of the encoded features.
    :param block_size: Number of hyper-edges of the first class that are processed at once. The memory used by
        activations is proportional to ``block_size * n_{c'} * hidden_size`` (times the batch size under
        ``jax.vmap``). None (default) processes all the pairs in a single block.
    :param dtype: Computation dtype of the decoding (e.g. ``jnp.bfloat16`` for mixed precision):
        coordinates and features are cast to this dtype before being gathered and fed to the MLPs.
        MLP parameters are stored in float32 regardless, and the output is cast back to the
        coordinates dtype. None (default) keeps the computation in the input dtype, i.e. full float32.
    :param seed: Seed for RNG streams for weight initialization.
    """

    def __init__(
        self,
        *,
        in_graph_structure: GraphStructure,
        in_array_size: int,
        hidden_sizes: list[int],
        activation: Activation,
        out_structure: SecondOrderGraphStructure,
        use_bias: bool = True,
        kernel_init: Initializer = initializers.lecun_normal(),
        bias_init: Initializer = initializers.zeros_init(),
        final_activation: Activation | None = None,
        encoded_feature_size: int | None = None,
        block_size: int | None = None,
        dtype: Dtype | None = None,
        seed: int | None = None,
        rngs: nnx.Rngs | None = None,
    ):
        super().__init__(out_structure=out_structure)

        if in_array_size <= 0:
            raise ValueError(f"in_array_size must be positive, got {in_array_size}")
        if any(h <= 0 for h in hidden_sizes):
            raise ValueError(f"All hidden sizes must be positive, got {hidden_sizes}")
        if encoded_feature_size is not None and encoded_feature_size <= 0:
            raise ValueError(f"encoded_feature_size must be positive or None, got {encoded_feature_size}")
        if block_size is not None and block_size <= 0:
            raise ValueError(f"block_size must be positive or None, got {block_size}")

        self.in_graph_structure = in_graph_structure
        self.in_array_size = in_array_size
        self.hidden_sizes = hidden_sizes
        self.activation = activation
        self.out_structure = out_structure
        self.use_bias = use_bias
        self.kernel_init = kernel_init
        self.bias_init = bias_init
        self.final_activation = final_activation
        self.encoded_feature_size = encoded_feature_size
        self.block_size = block_size
        self.dtype = dtype

        self.mlp_dict = self._build_mlp_dict(seed=seed, rngs=rngs)
        self.feature_names_dict = nnx.data(
            {
                k: {
                    kk: {kkk: jnp.array([i]) for i, kkk in enumerate(vk.feature_list)}
                    for kk, vk in v.hyper_edge_sets.items()
                    if vk.feature_list is not None
                }
                for k, v in self.out_structure.graph_structures.items()
            }
        )

    def _edge_in_size(self, edge_class: str) -> int:
        """Size of the per-hyper-edge decoder input (gathered coordinates of each port + features) of a class."""
        assert edge_class in self.in_graph_structure.hyper_edge_sets.keys()
        in_structure = self.in_graph_structure.hyper_edge_sets[edge_class]
        assert in_structure.port_list is not None
        assert len(in_structure.port_list) > 0
        in_size = self.in_array_size * len(in_structure.port_list)
        if in_structure.feature_list is not None and len(in_structure.feature_list) > 0:
            if self.encoded_feature_size is not None:
                in_size += self.encoded_feature_size
            else:
                in_size += len(in_structure.feature_list)
        return in_size

    def _build_mlp_dict(self, seed: int | None, rngs: nnx.Rngs | None = None) -> dict[str, dict[str, MLP]]:
        if rngs is None:
            rngs = nnx.Rngs(seed)
        elif seed is not None:
            raise ValueError("Seed must be None when rngs are provided.")
        mlp_dict = {}

        for axis_0_class, graph_structure in self.out_structure.graph_structures.items():
            axis_0_in_size = self._edge_in_size(axis_0_class)
            mlp_dict[axis_0_class] = {}

            for axis_1_class, out_hyper_edge_set_structure in graph_structure.hyper_edge_sets.items():
                axis_1_in_size = self._edge_in_size(axis_1_class)

                assert out_hyper_edge_set_structure.feature_list is not None
                assert len(out_hyper_edge_set_structure.feature_list) > 0
                mlp_dict[axis_0_class][axis_1_class] = MLP(
                    in_size=axis_0_in_size + axis_1_in_size,
                    hidden_sizes=self.hidden_sizes,
                    activation=self.activation,
                    out_size=len(out_hyper_edge_set_structure.feature_list),
                    use_bias=self.use_bias,
                    kernel_init=self.kernel_init,
                    bias_init=self.bias_init,
                    final_activation=self.final_activation,
                    dtype=self.dtype,
                    rngs=rngs,
                )
        return nnx.data(mlp_dict)

    def _apply_mlp_over_pairs(self, mlp: MLP, input_0: jax.Array, input_1: jax.Array) -> jax.Array:
        """Applies the MLP to the concatenated inputs of all pairs, without materializing them.

        Returns an array of shape (n_0, n_1, out_size).
        """
        first_layer, *other_layers = mlp.sequential.layers
        n_0, in_size_0 = input_0.shape

        # The first layer is linear, so it can be applied separately to both sides of the pairs :
        # W [x_0 ; x_1] + b = (W_0 x_0 + b) + W_1 x_1.
        kernel = first_layer.kernel[...]
        if self.dtype is not None:
            kernel = kernel.astype(self.dtype)
        projection_0 = input_0 @ kernel[:in_size_0]
        projection_1 = input_1 @ kernel[in_size_0:]
        if first_layer.bias is not None:
            projection_0 = projection_0 + first_layer.bias[...].astype(projection_0.dtype)

        def apply_over_block(block_projection_0: jax.Array) -> jax.Array:
            h = block_projection_0[:, None, :] + projection_1[None, :, :]
            for layer in other_layers:
                h = layer(h)
            return h

        if self.block_size is None or self.block_size >= n_0:
            return apply_over_block(projection_0)

        # Blocks are processed sequentially. Thanks to `jax.checkpoint`, only the inputs of each block are stored
        # for the backward pass, and its activations are recomputed when the block is differentiated.
        n_blocks = -(-n_0 // self.block_size)
        padding = n_blocks * self.block_size - n_0
        blocks = jnp.pad(projection_0, ((0, padding), (0, 0))).reshape(n_blocks, self.block_size, -1)
        output = lax.map(jax.checkpoint(apply_over_block), blocks)
        return output.reshape(n_blocks * self.block_size, *output.shape[2:])[:n_0]

    def __call__(
        self, *, graph: Graph, coordinates: jax.Array, step_with_metrics: bool = False
    ) -> tuple[dict[str, dict[str, HyperEdgeSet]], dict]:
        """Decode latent coordinates into one output per pair of hyper-edges.

        :param graph: Encoded graph providing context for decoding.
        :param coordinates: Latent coordinates array.
        :param step_with_metrics: Whether this step collects metrics.
        :return: Tuple of decoded output and metrics dictionary. The decoded output is a
            ``{axis 0 class: {axis 1 class: HyperEdgeSet}}`` dictionary, where each hyper-edge set has a
            ``feature_array`` of shape ``(n_0, n_1, n_features)`` and a ``non_fictitious`` mask of shape
            ``(n_0, n_1)``, set to 1 only for pairs of real hyper-edges.
        :raises KeyError: If a hyper-edge set class of the output structure is not present in the graph.
        """

        out_dtype = coordinates.dtype
        compute_coordinates = coordinates if self.dtype is None else coordinates.astype(self.dtype)

        def get_edge_input(hyper_edge_set: HyperEdgeSet) -> jax.Array:
            """Per-hyper-edge input of shape (n, in_size) : gathered coordinates of each port, and features."""
            edge_input = []
            for _, address_array in hyper_edge_set.port_dict.items():
                edge_input.append(gather(coordinates=compute_coordinates, addresses=address_array))
            if hyper_edge_set.feature_array is not None:
                feature_array = hyper_edge_set.feature_array
                edge_input.append(feature_array if self.dtype is None else feature_array.astype(self.dtype))
            return jnp.concatenate(edge_input, axis=-1)

        def apply_over_edge_pairs(axis_0_class: str, axis_1_class: str) -> HyperEdgeSet:
            hyper_edge_set_0 = graph.hyper_edge_sets[axis_0_class]
            hyper_edge_set_1 = graph.hyper_edge_sets[axis_1_class]
            decoder_output = self._apply_mlp_over_pairs(
                self.mlp_dict[axis_0_class][axis_1_class], edge_input_dict[axis_0_class], edge_input_dict[axis_1_class]
            ).astype(out_dtype)

            # A pair is real only if both of its hyper-edges are real.
            non_fictitious = hyper_edge_set_0.non_fictitious[:, None] * hyper_edge_set_1.non_fictitious[None, :]
            decoder_output = decoder_output * jnp.expand_dims(non_fictitious, -1)
            return HyperEdgeSet(
                backend=hyper_edge_set_0._backend,
                feature_array=decoder_output,
                feature_names=self.feature_names_dict[axis_0_class][axis_1_class],
                non_fictitious=non_fictitious,
                port_dict=None,
            )

        # The per-hyper-edge inputs are computed once per class, and shared by all the pairs that involve it.
        edge_classes = set(self.mlp_dict.keys()) | {kk for v in self.mlp_dict.values() for kk in v.keys()}
        edge_input_dict = {k: get_edge_input(graph.hyper_edge_sets[k]) for k in sorted(edge_classes)}

        output = {
            axis_0_class: {axis_1_class: apply_over_edge_pairs(axis_0_class, axis_1_class) for axis_1_class in mlps}
            for axis_0_class, mlps in self.mlp_dict.items()
        }

        return output, {}
