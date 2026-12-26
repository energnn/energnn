# Copyright (c) 2025, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0

from __future__ import annotations

import functools
import logging
import math
import sys
import time
from typing import Any, Callable, Literal

import flatdict
import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
from flax import nnx
from optax import GradientTransformation
from orbax.checkpoint import CheckpointManager
from tqdm import tqdm

from energnn.graph import Graph
from energnn.model import GNN
from energnn.problem import ProblemBatch, ProblemLoader
from energnn.tracker import Tracker
from .utils import TaskLogger, get_series_statistics

# Types
GraphBatch = Graph

logger = logging.getLogger(__name__)


def _cast_cotangent_to_primal_dtype(cotangent_pytree, primal_pytree):
    """
    Cast each leaf in `cotangent_pytree` to the dtype of the corresponding leaf in `primal_pytree`.
    Leaves that don't appear to have a .dtype are returned unchanged.
    """

    def _cast_leaf(c, p):
        try:
            target_dtype = p.dtype
        except Exception:
            # Keep the original cotangent leaf if we cannot read dtype
            return c
        return jnp.asarray(c, dtype=target_dtype)

    return jax.tree.map(_cast_leaf, cotangent_pytree, primal_pytree)


def _gradient_norms(gradient_pytree) -> dict[str, jax.Array]:
    r"""Global :math:`\ell_1`, :math:`\ell_2` and :math:`\ell_\infty` norms of a gradient pytree.

    All leaves are treated as a single flat vector and accumulated in float32, so the result does not depend
    on how the parameters are split into arrays nor on their (possibly low-precision) dtype.
    """
    zero = jnp.zeros((), dtype=jnp.float32)
    abs_leaves = [jnp.abs(jnp.asarray(leaf, dtype=jnp.float32)) for leaf in jax.tree.leaves(gradient_pytree)]
    return {
        "grad_norm_1": sum((jnp.sum(leaf) for leaf in abs_leaves), start=zero),
        "grad_norm_2": jnp.sqrt(sum((jnp.sum(jnp.square(leaf)) for leaf in abs_leaves), start=zero)),
        "grad_norm_inf": jnp.max(jnp.stack([zero] + [jnp.max(leaf) for leaf in abs_leaves])),
    }


def _variables(state: nnx.State) -> list[nnx.Variable]:
    """``Variable`` objects of a state, leaving out its plain arrays (constants of the graph)."""
    return [leaf for leaf in nnx.to_flat_state(state).leaves if isinstance(leaf, nnx.Variable)]


def _raw_values(states: tuple[nnx.State, ...]) -> list[list[jax.Array]]:
    """Values of the ``Variable`` objects of each state."""
    return [[variable.get_raw_value() for variable in _variables(state)] for state in states]


def _write_back(targets: list[list[nnx.Variable]], values: list[list[jax.Array]]) -> None:
    """Write the values returned by a compiled call into the live ``Variable`` objects, as ``nnx.jit`` does: no hooks."""
    for variables, state_values in zip(targets, values, strict=True):
        for variable, value in zip(variables, state_values, strict=True):
            variable.set_raw_value(value)


def _progress_bar(iterable, **kwargs) -> tqdm:
    """A ``tqdm`` bar written to stdout.

    tqdm defaults to stderr, which Jupyter and nbsphinx render on a red "error" background, unreadable
    in dark themes. On stdout the bar is rendered like any other output.
    """
    return tqdm(iterable, file=sys.stdout, **kwargs)


def _setup_ckpt_mngr(checkpoint_manager: CheckpointManager, optim_mode: Literal["minimize", "maximize"]):
    checkpoint_manager._options.best_fn = lambda x: x["score"]
    if optim_mode == "minimize":
        checkpoint_manager._options.best_mode = "min"
    elif optim_mode == "maximize":
        checkpoint_manager._options.best_mode = "max"


class Trainer:
    r"""
    Trainer implementation.

    This basic trainer relies on the training of a permutation-equivariant
    Graph Neural Network :math:`\hat{y}_\theta` over a dataset of problem instances.
    For a fixed problem instance with objective function :math:`f`
    and context :math:`x`, the parameter :math:`\theta` is updated according to the following gradient descent step,

    .. math::
        \theta \gets \theta - \alpha . J_\theta[\hat{y}_\theta](x)^\top .
        \nabla_y f (\hat{y}_\theta(x);x),

    where :math:`J_\theta[\hat{y}_\theta]` is the Jacobian matrix of the GNN
    :math:`\hat{y}_\theta`, and :math:`\nabla_y f` is the gradient of the
    objective function :math:`f` *w.r.t* the decision :math:`y`.
    For the sake of readability, a basic gradient descent is used --
    with a learning rate :math:`\alpha` --
    but more complex optimizers are possible.

    After every training epoch, the current trainer is checkpointed.

    :param model: Core Graph Neural Network model.
    :type model: GNN
    :param gradient_transformation: Optax gradient transformation.
    :type gradient_transformation: optax.GradientTransformation
    :param profile: If true, synchronize the device after each stage of the training step and log
        per-stage timings. Synchronizations prevent asynchronous dispatch, so this slows training
        down and should only be enabled to investigate performance.
    :type profile: bool
    """

    def __init__(
        self,
        *,
        model: GNN,
        gradient_transformation: GradientTransformation,
        profile: bool = False,
    ):
        self.model: GNN = model
        self.optimizer = nnx.Optimizer(self.model, gradient_transformation, wrt=nnx.Param)
        self.train_step: int = 0
        self.best_score: float = float("nan")
        self.profile = profile

        # Built at the first training step, see `_build_training_step`.
        self._training_step_fns: tuple[Callable[..., Any], Callable[..., Any]] | None = None
        # True until the first training step and after each evaluation: the next training step sets train mode.
        self._needs_train_mode = True
        self._jit_eval_forward = nnx.jit(self._eval_forward)

    @staticmethod
    def _forward_vjp(graphdef, params, rest, jax_context, step_with_metrics):
        """Forward pass + VJP setup, designed to be JIT-compiled once and reused.

        The returned ``vjp_fn`` is a pytree (residual arrays + a stable treedef), so it can be
        passed to the compiled `_backward_update` without triggering a re-trace.
        """

        def f_forward(p, r):
            model = nnx.merge(graphdef, p, r)
            decision, _ = model.forward_batch(graph=jax_context, step_with_metrics=step_with_metrics)
            _, _, r_updated = nnx.split(model, nnx.Param, ...)
            return decision, r_updated

        (jax_decision, rest_updated), vjp_fn = jax.vjp(f_forward, params, rest)
        return jax_decision, rest_updated, vjp_fn

    @staticmethod
    def _backward_update(
        optimizer: nnx.Optimizer,
        model: GNN,
        vjp_fn,
        jax_cotangent,
        jax_decision,
        rest_updated,
        step_with_metrics: bool,
    ) -> dict[str, jax.Array]:
        r"""Backward pass, optimizer update and non-param state update in a single compiled call.

        Calling ``vjp_fn`` here instead of eagerly lets XLA compile and fuse the whole backward.
        The zero cotangent on ``rest_updated`` is a compile-time constant, and the cotangent
        w.r.t. the non-param state is discarded: XLA prunes the corresponding computations.

        On steps with metrics, returns the global :math:`\ell_1`, :math:`\ell_2` and :math:`\ell_\infty`
        norms of the backpropagated parameter gradient (before the optimizer transformation);
        otherwise returns an empty dict so that the norms are not even computed.
        """
        cotangent = _cast_cotangent_to_primal_dtype(jax_cotangent, jax_decision)
        (grads_params, _) = vjp_fn((cotangent, jax.tree.map(jnp.zeros_like, rest_updated)))
        metrics = _gradient_norms(grads_params) if step_with_metrics else {}
        optimizer.update(model, grads_params)
        nnx.update(model, rest_updated)
        return metrics

    def _build_training_step(self) -> tuple[Callable[..., Any], Callable[..., Any]]:
        """Split the model and optimizer once, and compile the two halves of the training step over their states.

        Passing the model and optimizer to ``nnx.jit`` traverses their graphs at every call, and so does ``nnx.split``:
        with sub-modules for every hyper-edge class, these traversals kept the GPU idle for a large share of each step.
        The split states hold the live ``Variable`` objects, so each step reads their current values (also after
        ``load_checkpoint``, which updates them in place), and the new values are written back into them, which keeps
        the model and optimizer current for evaluation and checkpointing. Call it in train mode: the compiled step
        keeps the structure of the model at this point.

        :return: The forward with its VJP, and the backward with the optimizer update, of the training step.
        """
        forward, backward = self._forward_vjp, self._backward_update  # not through `self`: no reference cycle
        graphdef, params, rest = nnx.split(self.model, nnx.Param, ...)  # type: ignore
        opt_graphdef, opt_state = nnx.split(self.optimizer)
        model_variables = [_variables(state) for state in (params, rest)]
        all_variables = model_variables + [_variables(opt_state)]

        # `step_with_metrics` is static because downstream code branches on its concrete value.
        @functools.partial(jax.jit, static_argnames=("step_with_metrics",))
        def jit_forward_vjp(params, rest, jax_context, step_with_metrics):
            # The model state is returned first and written back, as `nnx.jit` does with its graph-node arguments. With
            # the outputs alone, XLA placed the buffers differently and the same scatter kernels ran up to 40% slower on
            # GPU; discarding the returned state instead of writing it back caused illegal memory accesses on GPU.
            return _raw_values((params, rest)), forward(graphdef, params, rest, jax_context, step_with_metrics)

        # The vjp residuals are not donated: XLA can only alias a donated input to an output of
        # the same shape, and most residuals (context arrays, masks) match none, which triggers a
        # "Some donated buffers were not usable" warning at compile time for no measurable gain.
        @functools.partial(jax.jit, static_argnames=("step_with_metrics",))
        def jit_backward_update(params, opt_state, vjp_fn, jax_cotangent, jax_decision, rest_updated, step_with_metrics):
            model = nnx.merge(graphdef, params, rest_updated)
            optimizer = nnx.merge(opt_graphdef, opt_state)
            metrics = backward(optimizer, model, vjp_fn, jax_cotangent, jax_decision, rest_updated, step_with_metrics)
            _, new_params, new_rest = nnx.split(model, nnx.Param, ...)
            return _raw_values((new_params, new_rest, nnx.state(optimizer))), metrics

        def forward_vjp(jax_context, step_with_metrics):
            values, outputs = jit_forward_vjp(params, rest, jax_context, step_with_metrics=step_with_metrics)
            _write_back(model_variables, values)
            return outputs

        def backward_update(vjp_fn, jax_cotangent, jax_decision, rest_updated, step_with_metrics):
            values, metrics = jit_backward_update(
                params, opt_state, vjp_fn, jax_cotangent, jax_decision, rest_updated, step_with_metrics=step_with_metrics
            )
            _write_back(all_variables, values)
            return values, metrics

        return forward_vjp, backward_update

    def _log_stage(self, name: str, value, t_start: float) -> None:
        """In profile mode, wait for `value` and log the elapsed time of a training-step stage."""
        if self.profile:
            jax.block_until_ready(value)
            logger.info(f"[training_step {self.train_step}] {name}: {(time.perf_counter() - t_start) * 1000:.3f} ms")

    @staticmethod
    def _elapsed_seconds(t_start: float) -> float:
        return time.perf_counter() - t_start

    @staticmethod
    def _send_tracker_metrics(tracker: Tracker, *, metrics: dict, step: int, metric_prefix: str) -> None:
        t_start = time.perf_counter()
        tracker.run_append(metrics=metrics, step=step)
        tracker.run_append(
            metrics={metric_prefix: {"stats": {"tracker_send_time_s": time.perf_counter() - t_start}}},
            step=step,
        )

    @staticmethod
    def _eval_forward(model, context):
        """Forward pass for evaluation, designed to be JIT-compiled once and reused."""
        decision, metrics = model.forward_batch(graph=context, step_with_metrics=True)
        _, _, r_updated = nnx.split(model, nnx.Param, ...)
        return decision, metrics, r_updated

    def train(
        self,
        *,
        train_loader: ProblemLoader,
        val_loader: ProblemLoader | None = None,
        checkpoint_manager: CheckpointManager | None = None,
        checkpoint_metadata: dict | None = None,
        n_epochs: int,
        tracker: Tracker | None = None,
        log_period: int | None = None,
        eval_period: int | None = None,
        eval_before_training: bool = False,
        eval_after_epoch: bool = True,
        progress_bar: bool = True,
        optim_mode: Literal["minimize", "maximize"] = "minimize",
    ) -> float:
        r"""
        Trains the model over the train loader, periodically validates the model, tracks metrics, and checkpoints the model.

        :param train_loader: Problem loader used for training.
        :param val_loader: Problem loader used for validation.
        :param checkpoint_manager: Checkpoint manager for saving checkpoints.
        :param checkpoint_metadata: JSON-serializable dictionary stored with every checkpoint, e.g. the problem
            settings the model is trained with. :meth:`load_checkpoint` returns it.
        :param n_epochs: Number of training epochs to perform.
        :param tracker: Experiment tracker.
        :param log_period: Number of training iterations between two logs, None for no logs. Logged steps are run
            with `step_with_metrics=True`, so components built with `return_metrics=True` report their metrics.
        :param eval_period: Number of training epochs between two evaluations, None for no evaluations.
        :param eval_before_training: If true, evaluate metrics over the full validation loader before training.
        :param eval_after_epoch: If true, evaluate metrics over the full validation loader after each epoch.
        :param progress_bar: If true, display a progress bar during training.
        :param optim_mode: Optimization mode, either "minimize" or "maximize". Overrides the checkpoint manager's `best_mode`.
        :return: Best average score obtained on the validation loader.
        """
        if checkpoint_manager is not None:
            _setup_ckpt_mngr(checkpoint_manager, optim_mode=optim_mode)

        # Evaluation over the full validation loader before training.
        if eval_before_training and (val_loader is not None) and (self.train_step == 0):
            _ = self.run_evaluation(
                val_loader=val_loader,
                progress_bar=progress_bar,
                tracker=tracker,
                checkpoint_manager=checkpoint_manager,
                checkpoint_metadata=checkpoint_metadata,
                optim_mode=optim_mode,
                position=0,
            )

        for epoch in range(1, n_epochs + 1):

            pbar = _progress_bar(
                train_loader, desc=f"Epoch {epoch}/{n_epochs}", leave=True, unit="batch", disable=not progress_bar, position=0
            )
            for problem_batch in pbar:

                # Perform one training step
                if (log_period is not None) and (self.train_step % log_period == 0) and (tracker is not None):
                    metrics = self.training_step(problem_batch, step_with_metrics=True)
                    self._send_tracker_metrics(
                        tracker,
                        metrics={"train": metrics},
                        step=self.train_step,
                        metric_prefix="train",
                    )
                else:
                    _ = self.training_step(problem_batch, step_with_metrics=False)

                # If True, run evaluation
                if (
                    (eval_period is not None)
                    and (self.train_step % eval_period == 0)
                    and (val_loader is not None)
                    and (self.train_step > 0)
                ):
                    _ = self.run_evaluation(
                        val_loader=val_loader,
                        progress_bar=progress_bar,
                        tracker=tracker,
                        checkpoint_manager=checkpoint_manager,
                        checkpoint_metadata=checkpoint_metadata,
                        optim_mode=optim_mode,
                        position=0,
                    )

                self.train_step += 1

            # At the end of each epoch, save latest model and perform an evaluation, unless evaluation was just run.
            if (eval_period is not None) and (self.train_step % eval_period == 0):
                continue
            elif eval_after_epoch and (val_loader is not None):
                _ = self.run_evaluation(
                    val_loader=val_loader,
                    progress_bar=progress_bar,
                    tracker=tracker,
                    checkpoint_manager=checkpoint_manager,
                    checkpoint_metadata=checkpoint_metadata,
                    optim_mode=optim_mode,
                    position=0,
                )

        if checkpoint_manager is not None:
            checkpoint_manager.wait_until_finished()
        return self.best_score

    def run_evaluation(
        self,
        *,
        val_loader,
        progress_bar: bool = True,
        tracker: Tracker | None = None,
        checkpoint_manager: CheckpointManager | None = None,
        checkpoint_metadata: dict | None = None,
        optim_mode: Literal["minimize", "maximize"] = "minimize",
        position: int = 0,
    ) -> float:
        """
        Runs an evaluation and checkpoints.

        :param val_loader: Validation data loader.
        :param progress_bar: If true, display a progress bar during evaluation.
        :param tracker: Experiment tracker.
        :param checkpoint_manager: Checkpoint manager for saving checkpoints.
        :param checkpoint_metadata: JSON-serializable dictionary stored with the checkpoint.
        :param position: Position of the progress bar if shown.
        :return: Average score obtained on the validation set.
        """
        self.model.eval()  # Set model to eval mode
        self._needs_train_mode = True

        mean_score, metrics = self.eval(val_loader, progress_bar=progress_bar, position=position)
        if math.isnan(self.best_score):
            self.best_score = mean_score
        else:
            if (optim_mode == "minimize") and (mean_score < self.best_score):
                self.best_score = mean_score
            elif (optim_mode == "maximize") and (mean_score > self.best_score):
                self.best_score = mean_score

        if tracker is not None:
            self._send_tracker_metrics(
                tracker,
                metrics={"eval": metrics},
                step=self.train_step,
                metric_prefix="eval",
            )

        if checkpoint_manager is not None:
            self.save_checkpoint(checkpoint_manager=checkpoint_manager, score=mean_score, metadata=checkpoint_metadata)

        return mean_score

    def save_checkpoint(
        self, *, checkpoint_manager: CheckpointManager, score: float, metadata: dict | None = None
    ) -> None:
        """Saves the current model and optimizer state as a checkpoint.

        :param checkpoint_manager: Checkpoint manager to use for saving the checkpoint.
        :param score: Mean score obtained on the validation set.
        :param metadata: JSON-serializable dictionary stored with the checkpoint, in its own directory
            (orbax's ``custom_metadata``). :meth:`load_checkpoint` returns it.

        Returns:
            str | None: Local path to the saved checkpoint directory,
             or None if the checkpoint manager did not save the checkpoint.
        """
        _, model_state = nnx.split(self.model)
        _, opt_state = nnx.split(self.optimizer)
        checkpoint_data = {
            "model": model_state,
            "optimizer": opt_state,
            "step": self.train_step,
            "score": score,
        }
        save_kwargs = {} if metadata is None else {"custom_metadata": dict(metadata)}
        # The score is also passed as a metric: it is what the manager's `best_fn` reads to find the best step.
        checkpoint_manager.save(self.train_step, args=ocp.args.StandardSave(checkpoint_data),
                                metrics={"score": float(score)}, **save_kwargs)

    def load_checkpoint(self, checkpoint_manager: CheckpointManager, step: int | None = None, best: bool = False) -> dict:
        """Loads a checkpoint from the checkpoint manager.

        :param checkpoint_manager: Checkpoint manager to use for loading the checkpoint.
        :param step: Step of the checkpoint to load. If None, load the latest checkpoint.
        :param best: If true, load the best checkpoint.
        :return: The metadata stored with the checkpoint (see :meth:`save_checkpoint`), empty if there is none.
        """
        if best:
            step = checkpoint_manager.best_step()
        elif step is None:
            step = checkpoint_manager.latest_step()

        _, model_state = nnx.split(self.model)
        _, opt_state = nnx.split(self.optimizer)
        abstract_checkpoint_data = {"model": model_state, "optimizer": opt_state, "step": self.train_step, "score": 0.0}
        restored = checkpoint_manager.restore(step, args=ocp.args.StandardRestore(abstract_checkpoint_data))
        nnx.update(self.model, restored["model"])
        nnx.update(self.optimizer, restored["optimizer"])
        self.train_step = restored["step"]
        return dict(checkpoint_manager.metadata(step).custom_metadata or {})

    def eval(self, loader: ProblemLoader, progress_bar: bool = False, position: int = 0) -> tuple[float, dict]:
        """
        Evaluates the amortizer over a problem loader by averaging the score scalar.

        :param loader: Problem loader over which the amortizer is evaluated.
        :param progress_bar: If true, display a progress bar during evaluation.
        :param position: Position of the progress bar if shown.
        :return: Average score obtained over the problem loader.
        """
        score_list, metrics_list = [], []
        pbar = _progress_bar(loader, desc="Validation", unit="batch", leave=True, disable=not progress_bar, position=position)
        for step, problem_batch in enumerate(pbar):
            score_batch, metrics_batch = self.eval_step(step, problem_batch)
            score_list.append(score_batch)
            metrics_list.append(metrics_batch)
            if progress_bar:
                pbar.set_postfix(score=f"{np.nanmean(np.concatenate(score_list)):.4e}")

        mean_score = np.nanmean(np.concatenate(score_list)).astype(float)

        # Concatenate all metrics together.
        keys = set.union(*[set(metrics_batch.keys()) for metrics_batch in metrics_list])
        metrics: dict[str, Any] = {}
        for k in keys:
            vals = [metrics.get(k, np.array([])) for metrics in metrics_list]
            if any(np.ndim(v) == 0 for v in vals):
                metrics[k] = np.stack(vals)
            else:
                metrics[k] = np.concatenate(vals)
        if "stats/run_time_s" in metrics:
            metrics |= {f"stats/run_time_s/{k}": v for k, v in get_series_statistics(metrics.pop("stats/run_time_s")).items()}
        metrics["score"] = mean_score

        return mean_score, metrics

    def training_step(self, problem_batch: ProblemBatch, step_with_metrics: bool) -> dict:
        r"""
        Performs a training step to update model parameters.

        The step is compiled at its first call, in train mode, for the model and optimizer as they are then: later
        changes to their static attributes (such as the mode set by ``model.eval()``), or new objects assigned to
        ``model`` or ``optimizer``, are not seen (create a new Trainer). Plain arrays held by modules are treated as
        constants. The model itself is switched to train mode at the first step and at the first step after
        ``run_evaluation``.

        :param problem_batch: A batch of problems for training.
        :param step_with_metrics: Whether this step collects metrics. Components only return metrics on such steps,
            and only if they were built with `return_metrics=True`.
        :return: A flat dictionary of metrics about the training step (empty entries when not collected).
            On steps with metrics, it always contains the global :math:`\ell_1`, :math:`\ell_2` and
            :math:`\ell_\infty` norms of the backpropagated parameter gradient, under the keys
            ``4_update/grad_norm_1``, ``4_update/grad_norm_2`` and ``4_update/grad_norm_inf``.
        """
        t_step_start = time.perf_counter()
        with TaskLogger(logger, f"Training step {self.train_step}"):

            if self._needs_train_mode:
                self.model.train()  # Set model to train mode
                self._needs_train_mode = False
            if self._training_step_fns is None:
                self._training_step_fns = self._build_training_step()
            forward_vjp, backward_update = self._training_step_fns

            metrics = {}
            t_start = time.perf_counter()
            jax_context, metrics["1_context"] = problem_batch.get_context(
                step_with_metrics=step_with_metrics, step=self.train_step
            )
            self._log_stage("get_context", jax_context, t_start)

            t_start = time.perf_counter()
            jax_decision, rest_updated, vjp_fn = forward_vjp(jax_context, step_with_metrics)
            self._log_stage("forward", jax_decision, t_start)

            t_start = time.perf_counter()
            jax_gradient, metrics["3_gradient"] = problem_batch.get_gradient(
                decision=jax_decision, step_with_metrics=step_with_metrics, step=self.train_step
            )
            self._log_stage("get_gradient", jax_gradient, t_start)

            t_start = time.perf_counter()
            new_values, metrics["4_update"] = backward_update(
                vjp_fn, jax_gradient, jax_decision, rest_updated, step_with_metrics
            )
            self._log_stage("backward_update", new_values, t_start)

        # Flatten and numpify metrics
        flattened_metrics = flatdict.FlatDict(metrics, delimiter="/")
        result_metrics = {k: np.array(v) for k, v in flattened_metrics.items()}
        if step_with_metrics:
            result_metrics["stats/run_time_s"] = np.array(self._elapsed_seconds(t_step_start))

        return result_metrics

    def eval_step(self, eval_step: int, problem_batch: ProblemBatch) -> tuple[list[float], dict]:
        """Evaluates the current gnn over a batch of problems.

        :param eval_step: Index of the current evaluation step.
        :param problem_batch: A problem batch.
        :return: A batch of scores and a dictionary of batched metrics.
        """
        t_step_start = time.perf_counter()
        with TaskLogger(logger, f"Eval step {eval_step}"):
            metrics = {}

            jax_context, metrics["1_context"] = problem_batch.get_context(step_with_metrics=True, step=self.train_step)

            jax_decision, metrics["2_forward"], rest_updated = self._jit_eval_forward(model=self.model, context=jax_context)

            score, metrics["3_score"] = problem_batch.get_score(
                decision=jax_decision, step_with_metrics=True, step=self.train_step
            )

        # Flatten and numpify metrics
        flattened_metrics = flatdict.FlatDict(metrics, delimiter="/")
        result_metrics = {k: np.array(v) for k, v in flattened_metrics.items()}
        result_metrics["stats/run_time_s"] = np.array(self._elapsed_seconds(t_step_start))

        return score, result_metrics
