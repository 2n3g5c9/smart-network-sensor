import copy
from typing import Any

import numpy as np
import pytest
import torch
from numpy.typing import NDArray
from torch import nn

from smart_network_sensor import model as model_module
from smart_network_sensor.model import (
    LSTMForecaster,
    QuantileForecast,
    QuantileForecaster,
    QuantileTrainingConfig,
    TrainingConfig,
    TrainingResult,
    compute_rmse,
    predict_forecaster,
    predict_quantile_forecaster,
    train_forecaster,
    train_quantile_forecaster,
)
from smart_network_sensor.timeseries import ArcsinhScaler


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


def test_training_config_defaults() -> None:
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
        ({"device": "meta"}, "meta"),
        ({"device": "meta:0"}, "meta"),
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


def test_train_forecaster_handles_multistep_non_contiguous_negative_stride_and_readonly() -> None:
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

    # Negative-stride and read-only views must convert cleanly under -W error
    neg_x = x[::-1]
    neg_y = y[::-1]
    readonly_x = x.copy()
    readonly_y = y.copy()
    readonly_x.flags.writeable = False
    readonly_y.flags.writeable = False

    neg_result = train_forecaster(neg_x, neg_y, config=cfg)
    ro_result = train_forecaster(readonly_x, readonly_y, config=cfg)
    neg_preds = predict_forecaster(neg_result.model, neg_x)
    ro_preds = predict_forecaster(ro_result.model, readonly_x)
    assert neg_preds.shape == neg_y.shape
    assert ro_preds.shape == readonly_y.shape
    assert neg_preds.flags.c_contiguous
    assert ro_preds.flags.c_contiguous


def test_train_forecaster_raises_on_initial_epoch_non_finite_divergence() -> None:
    train_x = np.ones((8, 1, 2), dtype=np.float64)
    train_y = np.ones((8, 2), dtype=np.float64)
    cfg = TrainingConfig(max_epochs=10, neurons=16, batch_size=8, learning_rate=3e37, seed=0)

    with pytest.raises(ValueError, match="diverged with non-finite loss"):
        train_forecaster(train_x, train_y, config=cfg)


def test_train_forecaster_stops_immediately_and_restores_best_state_on_later_divergence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    train_x, train_y = _synthetic_sequence(n_samples=16, n_features=2)
    real_l1 = nn.L1Loss()
    eval_calls = 0

    class _DivergingL1Loss(nn.Module):
        def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
            nonlocal eval_calls
            if not torch.is_grad_enabled():
                eval_calls += 1
                if eval_calls >= 2:
                    return torch.tensor(float("nan"), device=pred.device)
            return real_l1(pred, target)

    monkeypatch.setattr(model_module.nn, "L1Loss", _DivergingL1Loss)
    cfg = TrainingConfig(max_epochs=100, neurons=8, batch_size=16, patience=50, seed=3)
    result = train_forecaster(train_x, train_y, config=cfg)

    assert result.epochs_run == 1
    assert eval_calls == 2
    assert np.isfinite(result.best_loss)
    assert all(np.isfinite(loss) for loss in result.train_losses)

    preds = predict_forecaster(result.model, train_x)
    assert np.isfinite(preds).all()
    assert float(np.mean(np.abs(preds - train_y))) == pytest.approx(
        result.best_loss, rel=1e-5, abs=1e-6
    )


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
def test_predict_forecaster_cross_device_does_not_mutate_model_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = LSTMForecaster(n_features=2, neurons=8)
    x, _ = _synthetic_sequence(n_samples=6, n_features=2)

    preds_cpu = predict_forecaster(model, x, device="cpu")
    preds_mps = predict_forecaster(model, x, device="mps")

    assert next(model.parameters()).device == torch.device("cpu")
    assert preds_mps.dtype == np.float64
    assert preds_mps.flags.c_contiguous
    np.testing.assert_allclose(preds_mps, preds_cpu, rtol=1e-4, atol=1e-5)

    # Canonicalized device comparison: device="mps" on an mps:0 model must not deepcopy
    mps_model = copy.deepcopy(model).to(torch.device("mps"))

    def _fail_deepcopy(_obj: Any, _memo: Any = None) -> Any:
        raise AssertionError("copy.deepcopy should not be called when already on target device")

    monkeypatch.setattr(model_module.copy, "deepcopy", _fail_deepcopy)
    preds_same_mps = predict_forecaster(mps_model, x, device="mps")
    np.testing.assert_allclose(preds_same_mps, preds_mps, rtol=1e-6, atol=1e-6)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS device unavailable")
def test_train_forecaster_mps_is_deterministic_and_preserves_rng() -> None:
    train_x, train_y = _synthetic_sequence(n_samples=20, n_features=2)
    cfg = TrainingConfig(
        max_epochs=8,
        neurons=8,
        batch_size=10,
        patience=8,
        seed=21,
        device="mps",
    )

    torch.default_generator.manual_seed(777)
    torch.mps.manual_seed(888)
    cpu_before = torch.get_rng_state().clone()
    mps_before = torch.mps.get_rng_state().clone()

    res1 = train_forecaster(train_x, train_y, config=cfg)
    assert torch.equal(torch.get_rng_state(), cpu_before)
    assert torch.equal(torch.mps.get_rng_state(), mps_before)
    assert next(res1.model.parameters()).device.type == "mps"

    res2 = train_forecaster(train_x, train_y, config=cfg)
    assert res1.train_losses == pytest.approx(res2.train_losses, rel=1e-5, abs=1e-6)
    np.testing.assert_allclose(
        predict_forecaster(res1.model, train_x),
        predict_forecaster(res2.model, train_x),
        rtol=1e-5,
        atol=1e-6,
    )


def test_predict_forecaster_validates_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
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

    def _fail_deepcopy(_obj: Any, _memo: Any = None) -> Any:
        raise AssertionError("copy.deepcopy must not run before input validation")

    monkeypatch.setattr(model_module.copy, "deepcopy", _fail_deepcopy)
    with pytest.raises(ValueError, match="float32"):
        predict_forecaster(model, x_overflow, device="cuda")

    with pytest.raises(ValueError, match="device"):
        predict_forecaster(model, x, device="  ")
    with pytest.raises(ValueError, match="device"):
        predict_forecaster(model, x, device="bogus")
    with pytest.raises(ValueError, match="meta"):
        predict_forecaster(model, x, device="meta")
    with pytest.raises(ValueError, match="meta"):
        predict_forecaster(model, x, device="meta:0")


def test_compute_rmse_known_value_and_1d_support() -> None:
    y_true = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
    y_pred = np.array([[2.0, 2.0], [3.0, 3.0]], dtype=np.float64)

    rmse = compute_rmse(y_true, y_pred)
    assert isinstance(rmse, float)
    assert rmse == pytest.approx(np.sqrt(0.5))
    assert compute_rmse(y_true, y_true) == pytest.approx(0.0)

    # Asymmetric 2D errors lock in sklearn's multioutput="uniform_average"
    # (mean of per-column RMSEs: 0.5 * (sqrt(2) + 0.0) = sqrt(2)/2, vs global RMSE = 1.0)
    y_pred_asym = np.array([[3.0, 2.0], [3.0, 4.0]], dtype=np.float64)
    assert compute_rmse(y_true, y_pred_asym) == pytest.approx(np.sqrt(2.0) / 2.0)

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


def test_quantile_forecaster_channel_independence_non_crossing_and_validation() -> None:
    qf = QuantileForecaster(seq_len=8, quantiles=(0.5, 0.9, 0.99))
    # Shared across any number of variates with minimal parameters (8 * 3 + 3 = 27)
    assert sum(p.numel() for p in qf.parameters()) == 27

    qf.eval()
    # Works on 3 features or 50 features without retraining
    out_3 = qf(torch.randn((4, 8, 3), dtype=torch.float32))
    out_50 = qf(torch.randn((2, 8, 50), dtype=torch.float32))
    assert out_3.shape == (4, 3, 3)
    assert out_50.shape == (2, 50, 3)
    # Non-crossing guarantee in eval mode: q50 <= q90 <= q99 everywhere
    diffs = np.diff(out_50.detach().numpy(), axis=-1)
    assert (diffs >= -1e-7).all()

    with pytest.raises(ValueError, match="seq_len"):
        QuantileForecaster(seq_len=0)
    with pytest.raises(ValueError, match="quantiles"):
        QuantileForecaster(seq_len=4, quantiles=())
    with pytest.raises(ValueError, match="quantiles"):
        QuantileForecaster(seq_len=4, quantiles=(0.9, 0.5))
    with pytest.raises(ValueError, match=r"0\.5"):
        QuantileForecaster(seq_len=4, quantiles=(0.1, 0.9))


def test_train_and_predict_quantile_forecaster_deterministic_and_beats_1lag_lstm_on_counts() -> (
    None
):
    rng = np.random.default_rng(7)
    n_steps = 120
    n_sids = 12
    t = np.arange(n_steps, dtype=np.float64)[:, None]
    # Zero-inflated diurnal count process with occasional bursts
    rate = np.maximum(0.0, 6.0 * np.sin(2.0 * np.pi * t / 12.0 + np.arange(n_sids) * 0.3))
    counts = rng.poisson(rate).astype(np.float64)
    counts[95, 0] = 120.0  # Test-period burst

    lookback = 12
    split_t = 70
    scaler = ArcsinhScaler(min_scale=1.0, clip_non_negative=True).fit(counts[:split_t])
    z = scaler.transform(counts)

    windows = np.stack([z[i - lookback : i] for i in range(lookback, n_steps)], axis=0)
    targets = z[lookback:]
    tr_end = split_t - lookback
    val_end = tr_end + 15

    cfg = QuantileTrainingConfig(
        quantiles=(0.5, 0.9, 0.99),
        max_epochs=300,
        batch_size=32,
        learning_rate=1e-2,
        patience=40,
        seed=42,
    )
    res1 = train_quantile_forecaster(
        windows[:tr_end],
        targets[:tr_end],
        val_x=windows[tr_end:val_end],
        val_y=targets[tr_end:val_end],
        config=cfg,
    )
    res2 = train_quantile_forecaster(
        windows[:tr_end],
        targets[:tr_end],
        val_x=windows[tr_end:val_end],
        val_y=targets[tr_end:val_end],
        config=cfg,
    )
    assert res1.model_name == "Quantile Forecaster"
    assert res1.loss_name == "Huber Pinball Loss"
    assert res1.train_losses == pytest.approx(res2.train_losses, rel=1e-6, abs=1e-6)
    assert len(res1.val_losses) == res1.epochs_run

    q_scaled = predict_quantile_forecaster(res1.model, windows[val_end:])
    assert isinstance(q_scaled, QuantileForecast)
    q_raw = q_scaled.inverse_transform(scaler)
    assert q_raw.median.shape == counts[val_end + lookback :].shape
    assert q_raw.quantiles.shape == (*counts[val_end + lookback :].shape, 3)
    assert (q_raw.level(0.5) <= q_raw.level(0.9) + 1e-9).all()
    assert (q_raw.level(0.9) <= q_raw.level(0.99) + 1e-9).all()
    assert (q_raw.median >= 0.0).all()

    # Compare against leak-free 1-lag LSTM on the identical test slice
    from sklearn.preprocessing import MinMaxScaler

    mm = MinMaxScaler().fit(counts[:split_t])
    mm_scaled = mm.transform(counts)
    lstm_x = mm_scaled[:-1].reshape(-1, 1, n_sids)
    lstm_y = mm_scaled[1:]
    lstm_res = train_forecaster(
        lstm_x[: split_t - 1],
        lstm_y[: split_t - 1],
        config=TrainingConfig(max_epochs=300, neurons=32, patience=40, seed=42),
    )
    lstm_pred = mm.inverse_transform(
        predict_forecaster(lstm_res.model, lstm_x[val_end + lookback - 1 :])
    )
    true_test = counts[val_end + lookback :]
    assert compute_rmse(true_test, q_raw.median) < compute_rmse(true_test, lstm_pred)


def test_train_quantile_forecaster_sample_weights_and_calibrate_quantile_aci() -> None:
    from smart_network_sensor.model import calibrate_quantile_aci

    rng = np.random.default_rng(19)
    n_train, n_val, n_test, seq_len, n_feat = 60, 40, 80, 6, 4
    # Active level around 10, but first 30 training samples are a synthetic zero blackout
    base = rng.poisson(10.0, size=(n_train + n_val + n_test + seq_len, n_feat)).astype(np.float64)
    base[:30] = 0.0
    scaler = ArcsinhScaler(min_scale=1.0).fit(base[30 : n_train + seq_len])
    z = scaler.transform(base)

    xs = np.stack([z[i : i + seq_len] for i in range(n_train + n_val + n_test)], axis=0)
    ys = z[seq_len:]
    tr_x, tr_y = xs[:n_train], ys[:n_train]
    va_x, va_y = xs[n_train : n_train + n_val], ys[n_train : n_train + n_val]
    te_x, te_y = xs[n_train + n_val :], ys[n_train + n_val :]

    weights = np.ones(n_train, dtype=np.float64)
    weights[: 30 - seq_len] = 0.0
    res_w = train_quantile_forecaster(
        tr_x,
        tr_y,
        val_x=va_x,
        val_y=va_y,
        sample_weights=weights,
        config=QuantileTrainingConfig(max_epochs=80, patience=20, seed=42),
    )
    assert res_w.epochs_run >= 1

    # Deliberately under-covering raw forecast -> ACI-CQR must restore nominal coverage online
    val_true = scaler.inverse_transform(va_y)
    test_true = scaler.inverse_transform(te_y)
    q_val_raw = predict_quantile_forecaster(res_w.model, va_x).inverse_transform(scaler)
    q_test_raw = predict_quantile_forecaster(res_w.model, te_x).inverse_transform(scaler)
    # Shift raw predictions down to simulate strong under-coverage distribution shift
    shifted_val = QuantileForecast(
        median=q_val_raw.median * 0.4,
        quantiles=q_val_raw.quantiles * 0.4,
        levels=q_val_raw.levels,
    )
    shifted_test = QuantileForecast(
        median=q_test_raw.median * 0.4,
        quantiles=q_test_raw.quantiles * 0.4,
        levels=q_test_raw.levels,
    )
    raw_cov99 = float(np.mean(test_true <= shifted_test.level(0.99) + 1e-9))
    cal_test = calibrate_quantile_aci(
        val_true,
        shifted_val,
        test_true,
        shifted_test,
        scaler=scaler,
        gamma=0.02,
    )
    cal_cov99 = float(np.mean(test_true <= cal_test.level(0.99) + 1e-9))
    assert cal_cov99 > raw_cov99 + 0.10
    assert cal_cov99 >= 0.94
    assert (np.diff(cal_test.quantiles, axis=-1) >= -1e-9).all()

    with pytest.raises(ValueError, match="sample_weights"):
        train_quantile_forecaster(tr_x, tr_y, sample_weights=np.zeros(n_train))
    with pytest.raises(ValueError, match="sample_weights"):
        train_quantile_forecaster(tr_x, tr_y, sample_weights=np.ones(n_train - 1))

    # Ultra-tail quantile level (0.9999, alpha_target=0.0001 < 0.0005) must not clamp alpha_t up
    val_y_ultra = np.zeros((20, 2), dtype=np.float64)
    val_y_ultra[-1, 0] = 5.0
    test_y_ultra = np.full((15, 2), 6.0, dtype=np.float64)
    val_qf_ultra = QuantileForecast(
        median=np.zeros((20, 2)),
        quantiles=np.stack([np.zeros((20, 2)), np.zeros((20, 2))], axis=-1),
        levels=(0.5, 0.9999),
    )
    test_qf_ultra = QuantileForecast(
        median=np.zeros((15, 2)),
        quantiles=np.stack([np.zeros((15, 2)), np.zeros((15, 2))], axis=-1),
        levels=(0.5, 0.9999),
    )
    cal_ultra = calibrate_quantile_aci(
        val_y_ultra, val_qf_ultra, test_y_ultra, test_qf_ultra, gamma=0.05
    )
    assert float(cal_ultra.level(0.9999)[-1, 0]) >= 5.0
