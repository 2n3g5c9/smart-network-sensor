import inspect
from dataclasses import FrozenInstanceError
from typing import Any, cast

import numpy as np
import pytest
import torch
from numpy.typing import NDArray
from torch import nn

from smart_network_sensor.model import (
    LSTMForecaster,
    TrainingConfig,
    TrainingResult,
    compute_rmse,
    predict_forecaster,
    train_forecaster,
)


def _synthetic_sequence(
    n_samples: int = 40,
    n_features: int = 3,
    seq_len: int = 1,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    t = np.linspace(0.0, 4.0 * np.pi, n_samples + seq_len, dtype=np.float64)
    series = np.column_stack([0.5 + 0.5 * np.sin(t + i) for i in range(n_features)])
    windows = np.stack([series[i : i + seq_len] for i in range(n_samples)], axis=0)
    targets = series[seq_len:]
    return np.ascontiguousarray(windows, dtype=np.float64), np.ascontiguousarray(
        targets, dtype=np.float64
    )


def test_lstm_forecaster_forward_shapes_single_and_multi_timestep() -> None:
    model = LSTMForecaster(n_features=3)
    assert model.lstm.input_size == 3
    assert model.lstm.hidden_size == 50
    assert model.head.out_features == 3

    out_single = model(torch.zeros((4, 1, 3), dtype=torch.float32))
    assert out_single.shape == (4, 3)

    custom = LSTMForecaster(n_features=4, neurons=12)
    assert custom.lstm.hidden_size == 12
    out_multi = custom(torch.zeros((5, 7, 4), dtype=torch.float32))
    assert out_multi.shape == (5, 4)


@pytest.mark.parametrize("bad_n_features", [0, -1, -10, False, True])
def test_lstm_forecaster_validates_n_features(bad_n_features: int) -> None:
    with pytest.raises(ValueError, match="n_features"):
        LSTMForecaster(n_features=bad_n_features)


@pytest.mark.parametrize("bad_neurons", [0, -1, -10, False, True])
def test_lstm_forecaster_validates_neurons(bad_neurons: int) -> None:
    with pytest.raises(ValueError, match="neurons"):
        LSTMForecaster(n_features=3, neurons=bad_neurons)


def test_training_config_defaults_and_immutability() -> None:
    cfg = TrainingConfig()

    assert cfg.max_epochs == 2000
    assert cfg.neurons == 50
    assert cfg.batch_size == 72
    assert cfg.learning_rate == 1e-3
    assert cfg.patience == 100
    assert cfg.min_delta == 1e-5
    assert cfg.seed == 42
    assert cfg.device is None

    # min_delta == 0.0 and zero/negative integer seeds are valid
    zero_delta = TrainingConfig(min_delta=0.0, seed=0, device="cpu")
    assert zero_delta.min_delta == 0.0
    assert zero_delta.seed == 0

    with pytest.raises(FrozenInstanceError):
        cast(Any, cfg).max_epochs = 10


@pytest.mark.parametrize(
    ("kwargs", "pattern"),
    [
        ({"max_epochs": 0}, "max_epochs"),
        ({"max_epochs": -5}, "max_epochs"),
        ({"max_epochs": False}, "max_epochs"),
        ({"max_epochs": True}, "max_epochs"),
        ({"neurons": 0}, "neurons"),
        ({"neurons": -1}, "neurons"),
        ({"neurons": False}, "neurons"),
        ({"neurons": True}, "neurons"),
        ({"batch_size": 0}, "batch_size"),
        ({"batch_size": -10}, "batch_size"),
        ({"batch_size": False}, "batch_size"),
        ({"batch_size": True}, "batch_size"),
        ({"learning_rate": 0.0}, "learning_rate"),
        ({"learning_rate": -1e-3}, "learning_rate"),
        ({"learning_rate": float("nan")}, "learning_rate"),
        ({"learning_rate": float("inf")}, "learning_rate"),
        ({"learning_rate": float("-inf")}, "learning_rate"),
        ({"learning_rate": False}, "learning_rate"),
        ({"learning_rate": True}, "learning_rate"),
        ({"patience": 0}, "patience"),
        ({"patience": -3}, "patience"),
        ({"patience": False}, "patience"),
        ({"patience": True}, "patience"),
        ({"min_delta": -1e-5}, "min_delta"),
        ({"min_delta": float("nan")}, "min_delta"),
        ({"min_delta": float("inf")}, "min_delta"),
        ({"min_delta": float("-inf")}, "min_delta"),
        ({"min_delta": False}, "min_delta"),
        ({"min_delta": True}, "min_delta"),
        ({"seed": False}, "seed"),
        ({"seed": True}, "seed"),
        ({"seed": -(2**63) - 1}, "seed"),
        ({"seed": 2**64}, "seed"),
        ({"device": ""}, "device"),
        ({"device": "   "}, "device"),
        ({"device": "bogus"}, "device"),
    ],
)
def test_training_config_validates_hyperparameters(
    kwargs: dict[str, Any],
    pattern: str,
) -> None:
    with pytest.raises(ValueError, match=pattern):
        TrainingConfig(**kwargs)


def test_train_forecaster_reduces_loss_is_deterministic_and_preserves_rng() -> None:
    train_x, train_y = _synthetic_sequence(n_samples=40, n_features=3)
    cfg = TrainingConfig(max_epochs=60, neurons=16, batch_size=16, patience=60, seed=123)

    torch.manual_seed(999)
    rng_before = torch.get_rng_state().clone()

    res1 = train_forecaster(train_x, train_y, config=cfg)
    assert torch.equal(torch.get_rng_state(), rng_before)

    res2 = train_forecaster(train_x, train_y, config=cfg)

    assert isinstance(res1, TrainingResult)
    assert not res1.model.training
    assert res1.epochs_run == 60
    assert len(res1.train_losses) == 60
    assert res1.val_losses == []
    assert res1.train_losses[-1] < res1.train_losses[0]
    assert res1.train_losses == pytest.approx(res2.train_losses, rel=1e-6, abs=1e-6)
    assert res1.best_loss == pytest.approx(res2.best_loss, rel=1e-6, abs=1e-6)

    preds1 = predict_forecaster(res1.model, train_x)
    preds2 = predict_forecaster(res2.model, train_x)
    np.testing.assert_allclose(preds1, preds2, rtol=1e-6, atol=1e-6)

    # Restored weights match best_loss on the monitored training set
    evaluated_mae = float(np.mean(np.abs(preds1 - train_y)))
    assert evaluated_mae == pytest.approx(res1.best_loss, rel=1e-5, abs=1e-6)

    # A different seed changes model initialization and early predictions
    res_other = train_forecaster(
        train_x,
        train_y,
        config=TrainingConfig(max_epochs=1, neurons=16, batch_size=16, patience=1, seed=456),
    )
    res_same = train_forecaster(
        train_x,
        train_y,
        config=TrainingConfig(max_epochs=1, neurons=16, batch_size=16, patience=1, seed=123),
    )
    assert not np.allclose(
        predict_forecaster(res_other.model, train_x),
        predict_forecaster(res_same.model, train_x),
    )

    assert inspect.signature(train_forecaster).parameters["config"].default == TrainingConfig()


def test_train_forecaster_early_stops_on_training_loss_without_validation() -> None:
    train_x, train_y = _synthetic_sequence(n_samples=20, n_features=2)
    cfg = TrainingConfig(
        max_epochs=200,
        neurons=8,
        batch_size=16,
        patience=3,
        min_delta=1.0,
        seed=9,
    )
    result = train_forecaster(train_x, train_y, config=cfg)

    assert result.val_losses == []
    assert result.epochs_run == cfg.patience + 1
    assert result.epochs_run < cfg.max_epochs
    preds = predict_forecaster(result.model, train_x)
    assert float(np.mean(np.abs(preds - train_y))) == pytest.approx(
        result.best_loss, rel=1e-5, abs=1e-6
    )


def test_train_forecaster_supports_validation_early_stopping_and_restores_best_weights() -> None:
    x, y = _synthetic_sequence(n_samples=30, n_features=2)
    cfg = TrainingConfig(
        max_epochs=500,
        neurons=8,
        batch_size=16,
        patience=5,
        min_delta=1.0,  # Forces early stopping after patience + 1 epochs
        seed=7,
    )

    result = train_forecaster(x[:20], y[:20], val_x=x[20:], val_y=y[20:], config=cfg)

    assert result.epochs_run == cfg.patience + 1
    assert result.epochs_run < cfg.max_epochs
    assert len(result.train_losses) == result.epochs_run
    assert len(result.val_losses) == result.epochs_run

    val_preds = predict_forecaster(result.model, x[20:])
    assert val_preds.shape == y[20:].shape
    assert compute_rmse(y[20:], val_preds) >= 0.0

    # Verify restored model's exact MAE on validation matches best_loss
    with torch.no_grad():
        val_x_t = torch.as_tensor(x[20:], dtype=torch.float32)
        val_y_t = torch.as_tensor(y[20:], dtype=torch.float32)
        torch_mae = float(nn.L1Loss()(result.model(val_x_t), val_y_t).item())
    assert torch_mae == pytest.approx(result.best_loss, rel=1e-6, abs=1e-7)
    assert float(np.mean(np.abs(val_preds - y[20:]))) == pytest.approx(
        result.best_loss, rel=1e-5, abs=1e-6
    )


def test_train_forecaster_restores_strictly_better_earlier_checkpoint() -> None:
    # Train on positive targets and validate on inverted targets so validation loss
    # worsens as training progresses; restored weights must match the earlier best epoch,
    # not the worse final epoch.
    train_x, train_y = _synthetic_sequence(n_samples=24, n_features=2)
    val_x = train_x[:8].copy()
    val_y = 1.0 - train_y[:8]

    cfg = TrainingConfig(
        max_epochs=80,
        neurons=16,
        batch_size=8,
        learning_rate=5e-2,
        patience=10,
        min_delta=0.0,
        seed=11,
    )
    result = train_forecaster(train_x, train_y, val_x=val_x, val_y=val_y, config=cfg)

    assert result.epochs_run < cfg.max_epochs
    assert result.best_loss == pytest.approx(min(result.val_losses), rel=1e-7, abs=1e-7)
    assert result.best_loss < result.val_losses[-1]

    val_preds = predict_forecaster(result.model, val_x)
    evaluated_mae = float(np.mean(np.abs(val_preds - val_y)))
    assert evaluated_mae == pytest.approx(result.best_loss, rel=1e-5, abs=1e-6)
    assert evaluated_mae < result.val_losses[-1]


def test_train_forecaster_handles_multistep_and_non_contiguous_inputs() -> None:
    x, y = _synthetic_sequence(n_samples=24, n_features=2, seq_len=3)
    # Strided slices are non-C-contiguous
    non_contig_x = x[::2]
    non_contig_y = y[::2]
    assert not non_contig_x.flags.c_contiguous

    cfg = TrainingConfig(max_epochs=10, neurons=8, batch_size=4, patience=10, seed=5)
    result = train_forecaster(non_contig_x, non_contig_y, config=cfg)

    preds = predict_forecaster(result.model, non_contig_x)
    assert preds.shape == non_contig_y.shape
    assert preds.dtype == np.float64
    assert preds.flags.c_contiguous


def test_train_forecaster_validates_input_shapes_and_finiteness() -> None:
    x, y = _synthetic_sequence(n_samples=10, n_features=2)

    with pytest.raises(ValueError, match="3D"):
        train_forecaster(x.reshape(10, 2), y)
    with pytest.raises(ValueError, match="2D"):
        train_forecaster(x, y.reshape(10, 1, 2))
    with pytest.raises(ValueError, match="non-zero"):
        train_forecaster(np.empty((0, 1, 2), dtype=np.float64), np.empty((0, 2), dtype=np.float64))
    with pytest.raises(ValueError, match="non-zero"):
        train_forecaster(np.empty((5, 0, 2), dtype=np.float64), np.zeros((5, 2), dtype=np.float64))
    with pytest.raises(ValueError, match="non-zero"):
        train_forecaster(np.empty((5, 1, 0), dtype=np.float64), np.empty((5, 0), dtype=np.float64))
    with pytest.raises(ValueError, match="Sample count mismatch"):
        train_forecaster(x, y[:-1])
    with pytest.raises(ValueError, match="Feature mismatch"):
        train_forecaster(x, y[:, :1])

    x_nan = x.copy()
    x_nan[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        train_forecaster(x_nan, y)

    y_inf = y.copy()
    y_inf[0, 0] = np.inf
    with pytest.raises(ValueError, match="finite"):
        train_forecaster(x, y_inf)

    # Validation pairing and shape/timestep/feature/finiteness checks
    with pytest.raises(ValueError, match="val_x and val_y"):
        train_forecaster(x, y, val_x=x)
    with pytest.raises(ValueError, match="val_x and val_y"):
        train_forecaster(x, y, val_y=y)
    with pytest.raises(ValueError, match="val_x"):
        train_forecaster(x, y, val_x=x.reshape(10, 2), val_y=y)
    with pytest.raises(ValueError, match="val_y"):
        train_forecaster(x, y, val_x=x, val_y=y.reshape(10, 1, 2))
    with pytest.raises(ValueError, match="non-zero"):
        train_forecaster(
            x,
            y,
            val_x=np.empty((0, 1, 2), dtype=np.float64),
            val_y=np.empty((0, 2), dtype=np.float64),
        )
    with pytest.raises(ValueError, match="sample count"):
        train_forecaster(x, y, val_x=x[:5], val_y=y[:4])
    x_multi, _ = _synthetic_sequence(n_samples=5, n_features=2, seq_len=3)
    with pytest.raises(ValueError, match="timesteps"):
        train_forecaster(x, y, val_x=x_multi, val_y=y[:5])
    with pytest.raises(ValueError, match="feature"):
        train_forecaster(x, y, val_x=x[:, :, :1], val_y=y[:, :1])
    with pytest.raises(ValueError, match="feature"):
        train_forecaster(x, y, val_x=x, val_y=y[:, :1])

    val_x_inf = x.copy()
    val_x_inf[0, 0, 0] = -np.inf
    with pytest.raises(ValueError, match="finite"):
        train_forecaster(x, y, val_x=val_x_inf, val_y=y)

    val_y_nan = y.copy()
    val_y_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        train_forecaster(x, y, val_x=x, val_y=val_y_nan)

    x_overflow = x.copy()
    x_overflow[0, 0, 0] = 1e308
    with pytest.raises(ValueError, match="float32"):
        train_forecaster(x_overflow, y)


def test_predict_forecaster_output_contract_and_preserves_model_state() -> None:
    model = LSTMForecaster(n_features=3, neurons=8)
    model.train()
    x, _ = _synthetic_sequence(n_samples=12, n_features=3, seq_len=2)
    non_contig = np.asfortranarray(x)
    assert not non_contig.flags.c_contiguous

    preds = predict_forecaster(model, non_contig, device="cpu")

    assert preds.shape == (12, 3)
    assert preds.dtype == np.float64
    assert preds.flags.c_contiguous
    assert np.isfinite(preds).all()
    assert model.training  # Caller's train mode preserved
    assert next(model.parameters()).device == torch.device("cpu")


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS device unavailable")
def test_predict_forecaster_cross_device_does_not_mutate_model_device() -> None:
    model = LSTMForecaster(n_features=2, neurons=8)
    x, _ = _synthetic_sequence(n_samples=6, n_features=2)

    preds_cpu = predict_forecaster(model, x, device="cpu")
    preds_mps = predict_forecaster(model, x, device="mps")

    assert next(model.parameters()).device == torch.device("cpu")
    assert preds_mps.dtype == np.float64
    assert preds_mps.flags.c_contiguous
    np.testing.assert_allclose(preds_mps, preds_cpu, rtol=1e-4, atol=1e-5)


def test_predict_forecaster_validates_inputs() -> None:
    model = LSTMForecaster(n_features=2, neurons=8)
    x, _ = _synthetic_sequence(n_samples=5, n_features=2)

    with pytest.raises(ValueError, match="3D"):
        predict_forecaster(model, x.reshape(5, 2))
    with pytest.raises(ValueError, match="non-zero"):
        predict_forecaster(model, np.empty((0, 1, 2), dtype=np.float64))
    with pytest.raises(ValueError, match="non-zero"):
        predict_forecaster(model, np.empty((5, 0, 2), dtype=np.float64))
    with pytest.raises(ValueError, match="non-zero"):
        predict_forecaster(model, np.empty((5, 1, 0), dtype=np.float64))
    with pytest.raises(ValueError, match="Feature mismatch"):
        predict_forecaster(model, np.zeros((5, 1, 3), dtype=np.float64))

    x_bad = x.copy()
    x_bad[0, 0, 1] = np.nan
    with pytest.raises(ValueError, match="finite"):
        predict_forecaster(model, x_bad)

    x_inf = x.copy()
    x_inf[0, 0, 1] = np.inf
    with pytest.raises(ValueError, match="finite"):
        predict_forecaster(model, x_inf)

    x_overflow = x.copy()
    x_overflow[0, 0, 0] = 1e308
    with pytest.raises(ValueError, match="float32"):
        predict_forecaster(model, x_overflow)

    with pytest.raises(ValueError, match="device"):
        predict_forecaster(model, x, device="  ")
    with pytest.raises(ValueError, match="device"):
        predict_forecaster(model, x, device="bogus")


def test_compute_rmse_known_value_and_1d_support() -> None:
    y_true = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
    y_pred = np.array([[2.0, 2.0], [3.0, 3.0]], dtype=np.float64)

    rmse = compute_rmse(y_true, y_pred)
    assert isinstance(rmse, float)
    assert rmse == pytest.approx(np.sqrt(0.5))
    assert compute_rmse(y_true, y_true) == pytest.approx(0.0)

    # 1D arrays also supported cleanly
    rmse_1d = compute_rmse(
        np.array([1.0, 3.0], dtype=np.float64),
        np.array([2.0, 3.0], dtype=np.float64),
    )
    assert rmse_1d == pytest.approx(np.sqrt(0.5))


def test_compute_rmse_validates_shapes_emptiness_and_finiteness() -> None:
    y = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)

    with pytest.raises(ValueError, match="Shape mismatch"):
        compute_rmse(y, y[:, :1])
    with pytest.raises(ValueError, match="Shape mismatch"):
        compute_rmse(np.array([[1.0], [2.0]]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="1D or 2D"):
        compute_rmse(np.array(1.0), np.array(1.0))
    with pytest.raises(ValueError, match="1D or 2D"):
        compute_rmse(np.zeros((2, 1, 2)), np.zeros((2, 1, 2)))
    with pytest.raises(ValueError, match="empty"):
        compute_rmse(np.empty((0, 2)), np.empty((0, 2)))
    with pytest.raises(ValueError, match="empty"):
        compute_rmse(np.empty((2, 0)), np.empty((2, 0)))
    with pytest.raises(ValueError, match="finite"):
        compute_rmse(np.array([[np.nan, 2.0]]), np.array([[1.0, 2.0]]))
    with pytest.raises(ValueError, match="finite"):
        compute_rmse(np.array([[1.0, 2.0]]), np.array([[1.0, np.inf]]))
