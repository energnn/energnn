#
# Copyright (c) 2025, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
#
import math
import warnings
from unittest import mock
from unittest.mock import MagicMock

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import nnx

from energnn.graph import Graph, HyperEdgeSet, JaxBackend
from energnn.model import GNN, IdentityEncoder
from energnn.problem import ProblemBatch
from energnn.problem.example import LinearSystemProblemLoader
from energnn.trainer import Trainer
from energnn.trainer.trainer import _cast_cotangent_to_primal_dtype, _gradient_norms


class IdentityNormalizer(nnx.Module):
    def __call__(self, graph, step_with_metrics=False):
        return graph, {}


def create_tiny_model(context_structure):
    class SimpleDecoder(nnx.Module):
        def __call__(self, coordinates, graph, step_with_metrics=False):
            # No params here, just pass through
            decision = Graph(
                backend=JaxBackend(),
                hyper_edge_sets={
                    "bus": HyperEdgeSet(
                        backend=JaxBackend(),
                        port_dict=None,
                        feature_array=coordinates,
                        feature_names={"phase_angle": jnp.array(0)},
                        non_fictitious=jnp.ones(coordinates.shape[0]),
                    )
                },
                non_fictitious_addresses=jnp.ones(coordinates.shape[0]),
                true_shape=graph.true_shape,
                current_shape=graph.current_shape,
            )
            return decision, {}

    class SimpleCoupler(nnx.Module):
        def __init__(self):
            # One param to update
            self.linear = nnx.Linear(1, 1, rngs=nnx.Rngs(1))

        def __call__(self, graph, step_with_metrics=False):
            x = graph.hyper_edge_sets["bus"].feature_array
            return self.linear(x), {}

    return GNN(
        normalizer=IdentityNormalizer(),
        encoder=IdentityEncoder(),
        coupler=SimpleCoupler(),
        decoder=SimpleDecoder(),
    )


def test_cast_cotangent_to_primal_dtype():
    primal = {"a": jnp.array([1.0], dtype=jnp.float32), "b": jnp.array([1], dtype=jnp.int32), "c": "not-an-array"}
    cotangent = {"a": jnp.array([2.0], dtype=jnp.float32), "b": jnp.array([2.0], dtype=jnp.float32), "c": "not-an-array"}

    casted = _cast_cotangent_to_primal_dtype(cotangent, primal)

    assert casted["a"].dtype == jnp.float32
    assert casted["b"].dtype == jnp.int32
    assert casted["c"] == "not-an-array"


def test_trainer_init():
    loader = LinearSystemProblemLoader()
    model = create_tiny_model(loader.context_structure)
    optimizer = optax.sgd(1e-3)
    trainer = Trainer(model=model, gradient_transformation=optimizer)

    assert trainer.model is model
    assert isinstance(trainer.optimizer, nnx.Optimizer)
    assert trainer.train_step == 0
    assert math.isnan(trainer.best_score)


def test_training_step_basic():
    loader = LinearSystemProblemLoader(dataset_size=4, batch_size=4)
    model = create_tiny_model(loader.context_structure)
    # Using SGD with huge learning rate to be absolutely sure we see a change
    optimizer = optax.sgd(100.0)
    trainer = Trainer(model=model, gradient_transformation=optimizer)

    batch = next(iter(loader))

    # Get initial parameter values
    params = nnx.state(model, nnx.Param)
    leaves_before = jax.tree.leaves(params)

    # Perform one training step
    infos = trainer.training_step(batch, step_with_metrics=True)

    assert isinstance(infos, dict)
    assert any(k.startswith("1_context") for k in infos.keys())
    assert any(k.startswith("3_gradient") for k in infos.keys())
    assert {"4_update/grad_norm_1", "4_update/grad_norm_2", "4_update/grad_norm_inf"} <= set(infos)
    assert "stats/run_time_s" in infos
    assert infos["stats/run_time_s"] >= 0

    # Get updated parameter values
    params_after = nnx.state(model, nnx.Param)
    leaves_after = jax.tree.leaves(params_after)

    # Check if any parameter has changed
    changed = False
    for b, a in zip(leaves_before, leaves_after):
        if not jnp.allclose(b, a, atol=1e-7):
            changed = True
            break

    assert changed, "Parameters did not change after training step"


def test_training_step_gradient_norms():
    """The tracked norms are the global l1, l2 and linf norms of the parameter gradient, in float32."""
    loader = LinearSystemProblemLoader(dataset_size=4, batch_size=4)
    model = create_tiny_model(loader.context_structure)
    trainer = Trainer(model=model, gradient_transformation=optax.sgd(1e-3))
    batch = next(iter(loader))

    # Recompute the gradient of the pre-update parameters by hand, through the same vjp as the trainer.
    jax_context, _ = batch.get_context(step_with_metrics=True, step=0)
    graphdef, params, rest = nnx.split(model, nnx.Param, ...)
    decision, rest_updated, vjp_fn = Trainer._forward_vjp(graphdef, params, rest, jax_context, True)
    cotangent, _ = batch.get_gradient(decision=decision, step_with_metrics=True, step=0)
    cotangent = _cast_cotangent_to_primal_dtype(cotangent, decision)
    grads, _ = vjp_fn((cotangent, jax.tree.map(jnp.zeros_like, rest_updated)))
    flat = jnp.concatenate([jnp.ravel(leaf).astype(jnp.float32) for leaf in jax.tree.leaves(grads)])
    assert flat.size > 0

    infos = trainer.training_step(batch, step_with_metrics=True)

    for key, order in [("grad_norm_1", 1), ("grad_norm_2", 2), ("grad_norm_inf", jnp.inf)]:
        value = infos[f"4_update/{key}"]
        assert value.shape == () and value.dtype == np.float32
        assert np.isfinite(value) and value > 0
        np.testing.assert_allclose(value, jnp.linalg.norm(flat, ord=order), rtol=1e-5)
    assert infos["4_update/grad_norm_inf"] <= infos["4_update/grad_norm_2"] <= infos["4_update/grad_norm_1"]


def test_training_step_without_metrics_skips_gradient_norms():
    loader = LinearSystemProblemLoader(dataset_size=4, batch_size=4)
    model = create_tiny_model(loader.context_structure)
    trainer = Trainer(model=model, gradient_transformation=optax.sgd(1e-3))
    batch = next(iter(loader))

    infos = trainer.training_step(batch, step_with_metrics=False)

    assert not [k for k in infos if k.startswith("4_update/")]


def test_gradient_norms_empty_pytree():
    norms = _gradient_norms({})
    assert set(norms) == {"grad_norm_1", "grad_norm_2", "grad_norm_inf"}
    assert all(float(v) == 0.0 for v in norms.values())


def test_eval_step():
    loader = LinearSystemProblemLoader(dataset_size=4, batch_size=4)
    model = create_tiny_model(loader.context_structure)
    trainer = Trainer(model=model, gradient_transformation=optax.sgd(1e-3))

    batch = next(iter(loader))
    score, infos = trainer.eval_step(0, batch)

    assert isinstance(score, list)
    assert len(score) == 4
    assert isinstance(infos, dict)
    assert any(k.startswith("1_context") for k in infos.keys())
    assert any(k.startswith("2_forward") for k in infos.keys())
    assert any(k.startswith("3_score") for k in infos.keys())
    assert "stats/run_time_s" in infos
    assert infos["stats/run_time_s"] >= 0


def test_eval():
    loader = LinearSystemProblemLoader(dataset_size=8, batch_size=4)
    model = create_tiny_model(loader.context_structure)
    trainer = Trainer(model=model, gradient_transformation=optax.sgd(1e-3))

    score, infos = trainer.eval(loader)

    assert isinstance(score, float)
    assert isinstance(infos, dict)
    assert "score" in infos
    assert "stats/run_time_s/mean" in infos
    assert "stats/run_time_s/max" in infos
    assert infos["score"] == score


def test_run_evaluation_updates_best_score():
    loader = LinearSystemProblemLoader(dataset_size=4, batch_size=4)
    model = create_tiny_model(loader.context_structure)
    trainer = Trainer(model=model, gradient_transformation=optax.sgd(1e-3))

    trainer.eval = MagicMock(return_value=(0.5, {"some": "info"}))

    res = trainer.run_evaluation(val_loader=loader)
    assert res == 0.5
    assert trainer.best_score == 0.5

    # Second call with worse score
    trainer.eval = MagicMock(return_value=(0.8, {"some": "info"}))
    res = trainer.run_evaluation(val_loader=loader)
    assert res == 0.8
    assert trainer.best_score == 0.5  # Kept previous best


def test_save_load_checkpoint(tmp_path):
    from orbax.checkpoint import CheckpointManager

    loader = LinearSystemProblemLoader()
    model = create_tiny_model(loader.context_structure)
    trainer = Trainer(model=model, gradient_transformation=optax.sgd(1e-3))
    trainer.train_step = 42

    m_cp = MagicMock(spec=CheckpointManager)
    m_cp.directory = tmp_path
    m_cp.save.return_value = True

    trainer.save_checkpoint(checkpoint_manager=m_cp, score=0.123)
    m_cp.save.assert_called_once()

    # Load checkpoint
    m_cp.latest_step.return_value = 42
    _, model_state = nnx.split(model)
    _, opt_state = nnx.split(trainer.optimizer)
    restored_data = {"model": model_state, "optimizer": opt_state, "step": 42, "score": 0.123}
    m_cp.restore.return_value = restored_data

    trainer.train_step = 0  # reset
    trainer.load_checkpoint(checkpoint_manager=m_cp)
    assert trainer.train_step == 42


def test_train_loop_basic():
    # Small loaders
    train_loader = LinearSystemProblemLoader(dataset_size=4, batch_size=2)
    val_loader = LinearSystemProblemLoader(dataset_size=2, batch_size=2)

    model = create_tiny_model(train_loader.context_structure)
    trainer = Trainer(model=model, gradient_transformation=optax.sgd(1e-3))

    # Mock run_evaluation to avoid real eval overhead and just track calls
    trainer.run_evaluation = MagicMock(return_value=0.1)

    n_epochs = 2
    res = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        n_epochs=n_epochs,
        eval_period=1,  # Eval every step
        log_period=1,
        progress_bar=False,
        eval_before_training=True,
    )

    # 2 epochs, 2 batches per epoch -> 4 training steps
    assert trainer.train_step == 4
    # Expected calls to run_evaluation: 1 (before) + 3 (during each step, except at the first step) = 4
    assert trainer.run_evaluation.call_count == 4


def test_train_with_tracker_and_storage():
    train_loader = LinearSystemProblemLoader(dataset_size=2, batch_size=2)
    val_loader = LinearSystemProblemLoader(dataset_size=2, batch_size=2)
    model = create_tiny_model(train_loader.context_structure)
    trainer = Trainer(model=model, gradient_transformation=optax.sgd(1e-3))

    from energnn.tracker import Tracker
    from orbax.checkpoint import CheckpointManager, CheckpointManagerOptions

    m_tracker = MagicMock(spec=Tracker)
    m_cp = MagicMock(spec=CheckpointManager)
    m_cp._options = MagicMock(spec=CheckpointManagerOptions)
    m_cp._options.best_mode = "max"
    m_cp.save.return_value = True
    m_cp.directory = MagicMock()
    m_cp.directory.__truediv__.return_value = "path/to/ckpt"

    trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        n_epochs=1,
        tracker=m_tracker,
        checkpoint_manager=m_cp,
        log_period=1,
        progress_bar=False,
    )

    # run_evaluation called (at least after epoch)
    # run_evaluation calls save_checkpoint which calls m_cp.save
    assert m_cp.save.called
    # m_cp.wait_until_finished should be called at the end of train
    assert m_cp.wait_until_finished.called
    assert m_cp._options.best_mode == "min"
    assert any(
        call.kwargs["metrics"].get("train", {}).get("stats", {}).get("tracker_send_time_s") is not None
        for call in m_tracker.run_append.call_args_list
    )
    assert any(
        call.kwargs["metrics"].get("eval", {}).get("stats", {}).get("tracker_send_time_s") is not None
        for call in m_tracker.run_append.call_args_list
    )


class TestJitCaching:
    """Tests for Trainer's JIT-cached training and evaluation pathways."""

    @pytest.fixture(scope="class")
    def loader(self) -> LinearSystemProblemLoader:
        return LinearSystemProblemLoader(dataset_size=4, batch_size=4)

    @pytest.fixture(scope="class")
    def batch(self, loader: LinearSystemProblemLoader) -> ProblemBatch:
        return next(iter(loader))

    @pytest.fixture
    def model(self, loader: LinearSystemProblemLoader) -> GNN:
        return create_tiny_model(loader.context_structure)

    def test_training_step_emits_no_buffer_donation_warning(self, model: GNN, batch: ProblemBatch) -> None:
        """Compiling the training step must not warn about unusable donated buffers (issue #123)."""
        trainer = Trainer(model=model, gradient_transformation=optax.sgd(1e-3))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            trainer.training_step(problem_batch=batch, step_with_metrics=False)
        assert not [w for w in caught if "donated buffers" in str(w.message)]

    @pytest.mark.parametrize("step_with_metrics", [True, False])
    def test_forward_vjp_roundtrip(self, model: GNN, batch: ProblemBatch, step_with_metrics: bool) -> None:
        """_forward_vjp returns a vjp_fn whose gradient tree matches params, for both step_with_metrics branches."""
        jax_context, _ = batch.get_context(step_with_metrics=step_with_metrics, step=0)
        graphdef, params, rest = nnx.split(model, nnx.Param, ...)

        decision, rest_updated, vjp_fn = Trainer._forward_vjp(graphdef, params, rest, jax_context, step_with_metrics)
        (grads, _) = vjp_fn((jax.tree.map(jnp.zeros_like, decision), jax.tree.map(jnp.zeros_like, rest_updated)))
        assert jax.tree.structure(grads) == jax.tree.structure(params)

    def test_params_change_and_stay_finite_across_steps(self, model: GNN, batch: ProblemBatch) -> None:
        """Repeated training_step calls mutate params and keep values finite."""
        trainer = Trainer(model=model, gradient_transformation=optax.sgd(1e-1))
        before = [jnp.array(x) for x in jax.tree.leaves(nnx.state(model, nnx.Param))]

        for _ in range(5):
            trainer.training_step(batch, step_with_metrics=False)

        after = jax.tree.leaves(nnx.state(model, nnx.Param))
        assert all(jnp.all(jnp.isfinite(x)) for x in after)
        assert any(not jnp.allclose(b, a) for b, a in zip(before, after))

    def test_forward_and_backward_traced_once_across_steps(self, model: GNN, batch: ProblemBatch) -> None:
        """The Python bodies of _forward and _backward_update each run exactly once over repeated steps."""
        counts = {"forward": 0, "backward": 0}
        original_forward = Trainer._forward_vjp
        original_backward = Trainer._backward_update

        def counting_forward(*args, **kwargs):
            counts["forward"] += 1
            return original_forward(*args, **kwargs)

        def counting_backward(*args, **kwargs):
            counts["backward"] += 1
            return original_backward(*args, **kwargs)

        with (
            mock.patch.object(Trainer, "_forward_vjp", staticmethod(counting_forward)),
            mock.patch.object(Trainer, "_backward_update", staticmethod(counting_backward)),
        ):
            trainer = Trainer(model=model, gradient_transformation=optax.sgd(1e-3))
            for _ in range(5):
                trainer.training_step(batch, step_with_metrics=False)

        assert counts == {"forward": 1, "backward": 1}

    def test_ready_model_traced_once_across_steps(self, loader: LinearSystemProblemLoader, batch: ProblemBatch) -> None:
        """The full ready-to-use model must not re-trace across steps."""
        from energnn.model.ready_to_use import ReadyRecurrentEquivariantGNN

        model = ReadyRecurrentEquivariantGNN(
            in_structure=loader.context_structure,
            out_structure=loader.decision_structure,
            n_breakpoints=4,
            latent_dimension=4,
            hidden_sizes=[4],
            n_steps=2,
        )
        counts = {"forward": 0, "backward": 0}
        original_forward = Trainer._forward_vjp
        original_backward = Trainer._backward_update

        def counting_forward(*args, **kwargs):
            counts["forward"] += 1
            return original_forward(*args, **kwargs)

        def counting_backward(*args, **kwargs):
            counts["backward"] += 1
            return original_backward(*args, **kwargs)

        with (
            mock.patch.object(Trainer, "_forward_vjp", staticmethod(counting_forward)),
            mock.patch.object(Trainer, "_backward_update", staticmethod(counting_backward)),
        ):
            trainer = Trainer(model=model, gradient_transformation=optax.sgd(1e-3))
            for _ in range(3):
                trainer.training_step(batch, step_with_metrics=False)

        assert counts == {"forward": 1, "backward": 1}

    def test_normalizer_updated_exactly_once_per_training_step(self, loader: LinearSystemProblemLoader) -> None:
        """The forward and the backward recomputation must not both commit normalizer state updates."""
        from energnn.model.ready_to_use import ReadyRecurrentEquivariantGNN

        model = ReadyRecurrentEquivariantGNN(
            in_structure=loader.context_structure,
            out_structure=loader.decision_structure,
            n_breakpoints=4,
            latent_dimension=4,
            hidden_sizes=[4],
            n_steps=2,
        )
        trainer = Trainer(model=model, gradient_transformation=optax.sgd(1e-3))
        batch = next(iter(loader))
        for _ in range(3):
            trainer.training_step(batch, step_with_metrics=False)

        checked = 0
        for _, module in nnx.iter_graph(model):
            if hasattr(module, "train_steps") and hasattr(module, "updates"):
                assert int(module.train_steps[...][0]) == 3
                assert int(module.updates[...][0]) == 3
                checked += 1
        assert checked > 0


def _params(model) -> dict:
    return nnx.to_pure_dict(nnx.state(model, nnx.Param))


def test_ema_rejects_invalid_decay():
    model = create_tiny_model(LinearSystemProblemLoader().context_structure)
    with pytest.raises(ValueError):
        Trainer(model=model, gradient_transformation=optax.sgd(1e-3), ema_decay=1.0)


def test_ema_disabled_by_default():
    model = create_tiny_model(LinearSystemProblemLoader().context_structure)
    trainer = Trainer(model=model, gradient_transformation=optax.sgd(1e-3))
    assert trainer.ema_params is None
    before = _params(model)
    with trainer.ema_weights():
        pass
    assert jax.tree.all(jax.tree.map(lambda a, b: bool(jnp.all(a == b)), before, _params(model)))


def test_ema_tracks_parameters():
    loader = LinearSystemProblemLoader(seed=0)
    model = create_tiny_model(loader.context_structure)
    decay = 0.5
    trainer = Trainer(model=model, gradient_transformation=optax.sgd(1e-1), ema_decay=decay)
    initial = _params(model)
    expected = initial
    for problem_batch in list(iter(loader))[:3]:
        trainer.training_step(problem_batch, step_with_metrics=False)
        expected = jax.tree.map(lambda e, p: decay * e + (1 - decay) * p, expected, _params(model))

    raw = _params(model)
    # The parameters moved, and the average lags behind them.
    assert not jax.tree.all(jax.tree.map(lambda a, b: bool(jnp.allclose(a, b)), initial, raw))
    assert not jax.tree.all(jax.tree.map(lambda a, b: bool(jnp.allclose(a, b)), trainer.ema_params, raw))
    jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-5), trainer.ema_params, expected)

    # The averaged parameters are in the model inside the context, the raw ones are back after it.
    with trainer.ema_weights():
        jax.tree.map(lambda a, b: np.testing.assert_array_equal(a, b), _params(model), trainer.ema_params)
    jax.tree.map(lambda a, b: np.testing.assert_array_equal(a, b), _params(model), raw)


def test_ema_evaluation_uses_averaged_parameters_and_restores_raw_ones():
    loader = LinearSystemProblemLoader(seed=0)
    val_loader = LinearSystemProblemLoader(seed=1)
    model = create_tiny_model(loader.context_structure)
    trainer = Trainer(model=model, gradient_transformation=optax.sgd(1e-1), ema_decay=0.9)
    for problem_batch in list(iter(loader))[:3]:
        trainer.training_step(problem_batch, step_with_metrics=False)
    raw = _params(model)

    score_ema, _ = trainer.eval(val_loader)
    jax.tree.map(lambda a, b: np.testing.assert_array_equal(a, b), _params(model), raw)

    trainer.ema_params = raw  # an average equal to the raw parameters gives the raw score
    score_raw, _ = trainer.eval(val_loader)
    assert score_ema != score_raw


def test_ema_checkpoint_round_trip(tmp_path):
    import orbax.checkpoint as ocp

    loader = LinearSystemProblemLoader(seed=0)
    model = create_tiny_model(loader.context_structure)
    trainer = Trainer(model=model, gradient_transformation=optax.sgd(1e-1), ema_decay=0.9)
    for problem_batch in list(iter(loader))[:2]:
        trainer.training_step(problem_batch, step_with_metrics=False)
        trainer.train_step += 1
    saved_ema = trainer.ema_params

    manager = ocp.CheckpointManager(directory=tmp_path / "ema")
    trainer.save_checkpoint(checkpoint_manager=manager, score=0.0)
    manager.wait_until_finished()

    for problem_batch in list(iter(loader))[2:4]:
        trainer.training_step(problem_batch, step_with_metrics=False)
    assert not jax.tree.all(jax.tree.map(lambda a, b: bool(jnp.allclose(a, b)), trainer.ema_params, saved_ema))

    trainer.load_checkpoint(manager)
    jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b), trainer.ema_params, saved_ema)
