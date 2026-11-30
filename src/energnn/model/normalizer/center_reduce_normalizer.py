# Copyright (c) 2025, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0

import logging

import jax
import jax.numpy as jnp
from flax import nnx

from energnn.graph import Graph, GraphStructure, HyperEdgeSet
from .normalizer import Normalizer


class HyperEdgeSetCenterReduceNormalizer(nnx.Module):
    r"""
    HyperEdgeSetCenterReduceNormalizer normalizes HyperEdgeSet data using a feature-wise running mean and variance.

    .. math::
        x' = \frac{x - \mu}{\sqrt{\sigma^2} + \epsilon}

    The first update sets :math:`\mu` and :math:`\sigma^2` to the empirical mean and variance of the batch.
    Each later update, until `update_limit` is reached, applies an exponential moving average with decay rate
    `beta_1` (mean) or `beta_2` (variance). Since the averages start from the first batch instead of zero,
    no bias correction is applied. Before the first update, :math:`\mu = 0` and :math:`\sigma^2 = 1`.
    """

    def __init__(
        self,
        n_features: int,
        update_limit: int,
        beta_1: float = 0.9,
        beta_2: float = 0.9,
        epsilon: float = 1e-6,
        use_running_average: bool = False,
        saturation_strategy: str | None = None,
        clip_min: float | None = None,
        clip_max: float | None = None,
    ):
        """
        Initializes the instance with the necessary configurations and state variables for
        adaptive moment estimation and related operations.

        :param n_features: Specifies the number of features to be handled by the class.
        :param update_limit: Indicates the maximum number of updates allowed for this instance.
        :param beta_1: The exponential decay rate for the first moment estimation. Defaults to 0.9.
        :param beta_2: The exponential decay rate for the second moment estimation. Defaults to 0.999.
        :param epsilon: A small value added to prevent division by zero during calculations. Defaults to 1e-6.
        :param use_running_average: Determines whether to use a running average for parameter updates. Defaults to False.
            Automatically set to True in `eval` mode and to `False` in `train` mode.
        :param saturation_strategy: Strategy for saturation, either "hard" (clipping to [clip_min, clip_max]),
            "soft" (applying tanh function), or None (no saturation). Defaults to None.
        :param clip_min: Minimum value for hard saturation. Required if saturation_strategy is "hard".
        :param clip_max: Maximum value for hard saturation. Required if saturation_strategy is "hard".
        """
        if saturation_strategy not in [None, "hard", "soft"]:
            raise ValueError(f"saturation_strategy must be None, 'hard' or 'soft', got {saturation_strategy}")
        if saturation_strategy == "hard":
            if clip_min is None or clip_max is None:
                raise ValueError("clip_min and clip_max must be provided when saturation_strategy is 'hard'")
            if clip_min >= clip_max:
                raise ValueError(f"clip_min must be strictly less than clip_max, got {clip_min} >= {clip_max}")

        self.n_features = n_features
        self.update_limit = nnx.Variable(jnp.array([update_limit]))
        self.use_running_average = use_running_average
        self.epsilon = epsilon
        self.beta_1 = beta_1
        self.beta_2 = beta_2
        self.saturation_strategy = saturation_strategy
        self.clip_min = clip_min
        self.clip_max = clip_max
        self.updates = nnx.Variable(jnp.array([0]))

        self.mean = nnx.Variable(jnp.zeros(n_features))
        self.var = nnx.Variable(jnp.ones(n_features))

    def __call__(self, x: jax.Array, mask: jax.Array):

        # Check input.
        if x.ndim == 2:
            is_batched = False
        elif x.ndim == 3:
            is_batched = True
        else:
            raise ValueError("Input x must be shape (n_items,F) or (B,n_items,F)")
        assert x.shape[-1] == self.n_features

        # If rolling mean and variance should be updated.
        is_training = not self.use_running_average
        # We use jnp.where to handle the updates even if jitted, to avoid TracerBoolConversionError.
        # However, the assignment itself must happen.

        self._update_stats(x, mask, is_batched, is_training)

        out = (x - self.mean[...]) / (jnp.sqrt(self.var[...]) + self.epsilon)

        if self.saturation_strategy is not None:
            out = self._apply_saturation(out)

        return out * mask

    def _update_stats(self, x: jax.Array, mask: jax.Array, is_batched: bool, is_training: bool):
        if is_batched:
            current_mean = x.mean(axis=(0, 1), where=jnp.isclose(mask, 1.0))
            current_var = x.var(axis=(0, 1), where=jnp.isclose(mask, 1.0))
        else:
            current_mean = x.mean(axis=0, where=jnp.isclose(mask, 1.0))
            current_var = x.var(axis=0, where=jnp.isclose(mask, 1.0))

        if self.mean._can_update or self.var._can_update:
            stop_gradient = jax.lax.stop_gradient
        else:

            def stop_gradient(_x):
                return _x

        should_update = is_training & (self.updates[...] < self.update_limit[...])[0]

        new_mean = jnp.where(
            self.updates[...] == 0,
            current_mean,
            self.beta_1 * self.mean[...] + (1 - self.beta_1) * current_mean,
        )
        new_var = jnp.where(
            self.updates[...] == 0,
            current_var,
            self.beta_2 * self.var[...] + (1 - self.beta_2) * current_var,
        )

        self.mean[...] = stop_gradient(jnp.where(should_update, new_mean, self.mean[...]))
        self.var[...] = stop_gradient(jnp.where(should_update, new_var, self.var[...]))
        self.updates[...] = jnp.where(should_update, self.updates[...] + 1, self.updates[...])

    def _apply_saturation(self, out: jax.Array) -> jax.Array:
        if self.saturation_strategy == "hard":
            assert self.clip_min is not None and self.clip_max is not None

            # Warning mechanism only for hard clipping
            def log_clipping(has_clipped):
                if has_clipped:
                    logging.warning(
                        f"Normalization saturation occurred: some values were outside [{self.clip_min}, {self.clip_max}]"
                    )

            has_clipped = jnp.any((out < self.clip_min) | (out > self.clip_max))
            jax.debug.callback(log_clipping, has_clipped)
            out = jnp.clip(out, self.clip_min, self.clip_max)
        elif self.saturation_strategy == "soft":
            out = jnp.tanh(out)
        else:
            raise ValueError(f"Unknown saturation_strategy: {self.saturation_strategy}")
        return out


class CenterReduceNormalizer(Normalizer):
    r"""
    Graph-level wrapper that maintains an HyperEdgeSetCenterReduceNormalizer for each hyper-edge set key.

    For a given feature of a given hyper-edge set class, the output is defined as follows.

    .. math::
        x' = \frac{x - \mu}{\sqrt{\sigma^2} + \epsilon}

    where :math:`\mu` (resp. :math:`\sigma^2`) is the exponential moving average of the empirical mean (resp. variance)
    with decay rate `beta_1` (resp. `beta_2`).

    :param in_structure: GraphStructure of the input graph.
    :param update_limit: Threshold for the maximum updates to be performed.
    :param beta_1: Exponential decay rate for the first moment estimates. Defaults to 0.9.
    :param beta_2: Exponential decay rate for the second moment estimates. Defaults to 0.999.
    :param epsilon: Small constant added to improve numerical stability. Defaults to 1e-6.
    :param use_running_average: Flag that indicates whether to use a running average or not. Defaults to False.
        Automatically set to True in `eval` mode and to `False` in `train` mode.
    :param saturation_strategy: Strategy for saturation, either "hard" (clipping to [clip_min, clip_max]),
        "soft" (applying tanh function), or None (no saturation). Defaults to None.
    :param clip_min: Minimum value for hard saturation. Required if saturation_strategy is "hard".
    :param clip_max: Maximum value for hard saturation. Required if saturation_strategy is "hard".
    :param return_metrics: If True, feature quantiles of the input and output graphs are returned as metrics
        on steps where metrics are collected (`step_with_metrics=True`). Defaults to False.
    """

    def __init__(
        self,
        in_structure: GraphStructure,
        update_limit: int,
        beta_1: float = 0.9,
        beta_2: float = 0.9,
        epsilon: float = 1e-6,
        use_running_average: bool = False,
        saturation_strategy: str | None = None,
        clip_min: float | None = None,
        clip_max: float | None = None,
        return_metrics: bool = False,
    ):
        if saturation_strategy not in [None, "hard", "soft"]:
            raise ValueError(f"saturation_strategy must be None, 'hard' or 'soft', got {saturation_strategy}")
        if saturation_strategy == "hard":
            if clip_min is None or clip_max is None:
                raise ValueError("clip_min and clip_max must be provided when saturation_strategy is 'hard'")
            if clip_min >= clip_max:
                raise ValueError(f"clip_min must be strictly less than clip_max, got {clip_min} >= {clip_max}")

        self.in_structure = in_structure
        self.update_limit = update_limit
        self.use_running_average = use_running_average
        self.epsilon = epsilon
        self.beta_1 = beta_1
        self.beta_2 = beta_2
        self.saturation_strategy = saturation_strategy
        self.clip_min = clip_min
        self.clip_max = clip_max
        self.return_metrics = return_metrics

        self.module_dict = self._build_module_dict()

    def _build_module_dict(self) -> dict[str, HyperEdgeSetCenterReduceNormalizer | None]:
        """Creates a Center Reduce Normalizer module for each edge key in the graph structure."""
        module_dict: dict[str, HyperEdgeSetCenterReduceNormalizer | None] = {}
        for key, hyper_edge_set_structure in self.in_structure.hyper_edge_sets.items():
            if hyper_edge_set_structure.feature_list is not None and len(hyper_edge_set_structure.feature_list) > 0:
                in_size = len(hyper_edge_set_structure.feature_list)
                module_dict[key] = HyperEdgeSetCenterReduceNormalizer(
                    in_size,
                    update_limit=self.update_limit,
                    beta_1=self.beta_1,
                    beta_2=self.beta_2,
                    epsilon=self.epsilon,
                    use_running_average=self.use_running_average,
                    saturation_strategy=self.saturation_strategy,
                    clip_min=self.clip_min,
                    clip_max=self.clip_max,
                )
            else:
                module_dict[key] = None
        return nnx.data(module_dict)

    def __call__(self, *, graph: Graph, step_with_metrics: bool = False) -> tuple[Graph, dict]:
        """
        Apply normalization to hyper-edge sets within a Graph context using HyperEdgeSetCenterReduceNormalizer.
        This method normalizes the hyper-edge sets' feature arrays and updates the associated context graph accordingly.

        :param graph: Graph representing the graph structure containing hyper-edge sets with feature arrays to be
                      normalized.
        :param step_with_metrics: Whether metrics are collected on this step. Quantiles of the input and output graphs
                                 are returned only if `return_metrics` was set at construction.
        :return: A tuple containing the normalized Graph and an optional dictionary holding quantile information
                 about the input and output graphs.
        """

        hyper_edge_set_norm_dict = {
            k: (hyper_edge_set, self.module_dict[k])
            for k, hyper_edge_set in graph.hyper_edge_sets.items()
            if k in self.module_dict.keys()
        }

        def apply_norm(edge_norm: tuple[HyperEdgeSet, HyperEdgeSetCenterReduceNormalizer]) -> HyperEdgeSet:
            hyper_edge_set, normalizer = edge_norm
            array = hyper_edge_set.feature_array
            if hyper_edge_set.feature_array is not None:
                if hyper_edge_set.feature_array.shape[-2] > 0:
                    array = normalizer(array, jnp.expand_dims(hyper_edge_set.non_fictitious, -1))
            return HyperEdgeSet(
                backend=hyper_edge_set._backend,
                feature_array=array,
                feature_names=hyper_edge_set.feature_names,
                non_fictitious=hyper_edge_set.non_fictitious,
                port_dict=hyper_edge_set.port_dict,
            )

        normalized_hyper_edge_sets = jax.tree.map(
            apply_norm, hyper_edge_set_norm_dict, is_leaf=(lambda x: isinstance(x, tuple))
        )

        normalized_context = Graph(
            backend=graph._backend,
            hyper_edge_sets=normalized_hyper_edge_sets,
            non_fictitious_addresses=graph.non_fictitious_addresses,
            true_shape=graph.true_shape,
            current_shape=graph.current_shape,
        )

        if self.return_metrics and step_with_metrics:
            metrics = {"input_graph": graph.quantiles(), "output_graph": normalized_context.quantiles()}
        else:
            metrics = {}

        return normalized_context, metrics
