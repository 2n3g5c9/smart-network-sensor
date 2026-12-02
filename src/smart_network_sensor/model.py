"""PyTorch forecasters (LSTM and channel-independent Huber-quantile) for NIDS alert series."""

import copy
import itertools
import math
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Final, Protocol

import numpy as np
import torch
from numpy.typing import NDArray
from sklearn.metrics import root_mean_squared_error
from torch import nn

_MIN_TORCH_SEED: Final[int] = -(2**63)
_MAX_TORCH_SEED: Final[int] = 2**64 - 1
_FLOAT32_MAX: Final[float] = float(np.finfo(np.float32).max)


class _InverseTransformable(Protocol):
    def inverse_transform(self, values: Any) -> Any: ...


def _validate_positive_int(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        msg = f"{name} must be an integer >= 1, got {value!r}"
        raise ValueError(msg)


def _validate_positive_float(value: float, name: str) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(value)
        or value <= 0.0
    ):
        msg = f"{name} must be a finite number > 0, got {value!r}"
        raise ValueError(msg)


def _validate_non_negative_float(value: float, name: str) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(value)
        or value < 0.0
    ):
        msg = f"{name} must be a finite number >= 0, got {value!r}"
        raise ValueError(msg)


def _validate_seed(seed: int) -> None:
    if (
        isinstance(seed, bool)
        or not isinstance(seed, int)
        or not _MIN_TORCH_SEED <= seed <= _MAX_TORCH_SEED
    ):
        msg = f"seed must be an integer in [{_MIN_TORCH_SEED}, {_MAX_TORCH_SEED}], got {seed!r}"
        raise ValueError(msg)


def _validate_device(device: str | None) -> None:
    if device is None:
        return
    if not isinstance(device, str) or not device.strip():
        msg = f"device must be a non-empty device string or None, got {device!r}"
        raise ValueError(msg)
    try:
        parsed = torch.device(device)
    except (RuntimeError, ValueError) as exc:
        msg = f"Invalid device {device!r}: {exc}"
        raise ValueError(msg) from exc
    if parsed.type == "meta":
        msg = f"Unsupported device {device!r}: 'meta' tensors carry no data"
        raise ValueError(msg)


def _validate_quantiles(quantiles: Sequence[float]) -> tuple[tuple[float, ...], int]:
    if isinstance(quantiles, str | bytes) or len(quantiles) == 0:
        msg = "quantiles must be a non-empty sequence of probabilities in (0, 1)"
        raise ValueError(msg)

    parsed: list[float] = []
    for raw_q in quantiles:
        if (
            isinstance(raw_q, bool)
            or not isinstance(raw_q, int | float)
            or not math.isfinite(raw_q)
            or not 0.0 < float(raw_q) < 1.0
        ):
            msg = f"quantiles values must lie strictly in (0, 1), got {raw_q!r}"
            raise ValueError(msg)
        parsed.append(float(raw_q))

    for prev, curr in itertools.pairwise(parsed):
        if curr <= prev:
            msg = f"quantiles must be strictly increasing, got {tuple(parsed)!r}"
            raise ValueError(msg)

    median_indices = [idx for idx, val in enumerate(parsed) if abs(val - 0.5) < 1e-9]
    if not median_indices:
        msg = f"quantiles must include 0.5 for median point forecasting, got {tuple(parsed)!r}"
        raise ValueError(msg)

    return tuple(parsed), median_indices[0]


class LSTMForecaster(nn.Module):
    """Single-layer LSTM followed by a linear projection across all SIDs."""

    def __init__(self, n_features: int, neurons: int = 50) -> None:
        super().__init__()
        _validate_positive_int(n_features, "n_features")
        _validate_positive_int(neurons, "neurons")
        self.lstm = nn.LSTM(input_size=n_features, hidden_size=neurons, batch_first=True)
        self.head = nn.Linear(neurons, n_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sequence_out, _ = self.lstm(x)
        return self.head(sequence_out[:, -1, :])


class QuantileForecaster(nn.Module):
    """Channel-independent local-mean-anchored multi-quantile linear forecaster.

    Shares temporal projection weights across all SID channels to prevent cross-SID
    overfitting on short NIDS histories, centers each window by its causal mean
    (RevIN location shift), and sorts predicted quantiles during inference to prevent
    quantile crossing.
    """

    def __init__(
        self,
        seq_len: int,
        quantiles: Sequence[float] = (0.5, 0.9, 0.99),
    ) -> None:
        super().__init__()
        _validate_positive_int(seq_len, "seq_len")
        validated_q, median_idx = _validate_quantiles(quantiles)
        self.seq_len = seq_len
        self.quantiles: tuple[float, ...] = validated_q
        self.median_index = median_idx
        self.proj = nn.Linear(seq_len, len(validated_q))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xt = x.transpose(1, 2)
        anchor = xt.mean(dim=-1, keepdim=True)
        out = self.proj(xt - anchor) + anchor
        if not self.training:
            out = torch.sort(out, dim=-1).values
        return out


@dataclass(frozen=True)
class TrainingConfig:
    """Hyperparameters and reproducibility controls for LSTM training."""

    max_epochs: int = 2000
    neurons: int = 50
    batch_size: int = 72
    learning_rate: float = 1e-3
    patience: int = 100
    min_delta: float = 1e-5
    seed: int = 42
    device: str | None = None

    def __post_init__(self) -> None:
        _validate_positive_int(self.max_epochs, "max_epochs")
        _validate_positive_int(self.neurons, "neurons")
        _validate_positive_int(self.batch_size, "batch_size")
        _validate_positive_float(self.learning_rate, "learning_rate")
        _validate_positive_int(self.patience, "patience")
        _validate_non_negative_float(self.min_delta, "min_delta")
        _validate_seed(self.seed)
        _validate_device(self.device)


@dataclass(frozen=True)
class QuantileTrainingConfig:
    """Hyperparameters for Huberized multi-quantile forecaster training."""

    quantiles: tuple[float, ...] = (0.5, 0.9, 0.99)
    max_epochs: int = 400
    batch_size: int = 64
    learning_rate: float = 5e-3
    weight_decay: float = 1e-2
    huber_delta: float = 0.05
    patience: int = 50
    min_delta: float = 1e-5
    seed: int = 42
    device: str | None = None

    def __post_init__(self) -> None:
        validated_q, _ = _validate_quantiles(self.quantiles)
        object.__setattr__(self, "quantiles", validated_q)
        _validate_positive_int(self.max_epochs, "max_epochs")
        _validate_positive_int(self.batch_size, "batch_size")
        _validate_positive_float(self.learning_rate, "learning_rate")
        _validate_non_negative_float(self.weight_decay, "weight_decay")
        _validate_positive_float(self.huber_delta, "huber_delta")
        _validate_positive_int(self.patience, "patience")
        _validate_non_negative_float(self.min_delta, "min_delta")
        _validate_seed(self.seed)
        _validate_device(self.device)


_DEFAULT_TRAINING_CONFIG: Final[TrainingConfig] = TrainingConfig()
_DEFAULT_QUANTILE_CONFIG: Final[QuantileTrainingConfig] = QuantileTrainingConfig()


@dataclass(frozen=True)
class TrainingResult[M: nn.Module = LSTMForecaster]:
    """Trained model and epoch-level loss curves."""

    model: M
    train_losses: list[float]
    val_losses: list[float]
    epochs_run: int
    best_loss: float
    model_name: str = "LSTM"
    loss_name: str = "MAE Loss"


@dataclass(frozen=True)
class QuantileForecast:
    """Calibrated multi-quantile forecast bundle across samples and SIDs."""

    median: NDArray[np.float64]
    quantiles: NDArray[np.float64]
    levels: tuple[float, ...]

    def level(self, q: float) -> NDArray[np.float64]:
        """Extract the 2D ``(samples, features)`` slice for quantile level ``q``."""
        for idx, candidate in enumerate(self.levels):
            if abs(candidate - q) < 1e-9:
                return self.quantiles[:, :, idx]
        msg = f"Quantile {q!r} not found in forecast levels {self.levels!r}"
        raise KeyError(msg)

    def inverse_transform(self, scaler: _InverseTransformable) -> QuantileForecast:
        """Map scaled quantile predictions back to raw count units without crossing."""
        slices = [
            np.asarray(scaler.inverse_transform(self.quantiles[:, :, idx]), dtype=np.float64)
            for idx in range(len(self.levels))
        ]
        stacked = np.sort(np.stack(slices, axis=-1), axis=-1)
        median_idx = next(i for i, q in enumerate(self.levels) if abs(q - 0.5) < 1e-9)
        return QuantileForecast(
            median=np.ascontiguousarray(stacked[:, :, median_idx], dtype=np.float64),
            quantiles=np.ascontiguousarray(stacked, dtype=np.float64),
            levels=self.levels,
        )


def _validate_3d_array(values: NDArray[np.float64], name: str) -> NDArray[np.float64]:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 3:
        msg = f"{name} must be a 3D array (samples, timesteps, features), got shape {array.shape}"
        raise ValueError(msg)
    if array.shape[0] == 0 or array.shape[1] == 0 or array.shape[2] == 0:
        msg = f"{name} must have non-zero samples, timesteps, and features, got shape {array.shape}"
        raise ValueError(msg)
    if not np.isfinite(array).all():
        msg = f"{name} must contain only finite values"
        raise ValueError(msg)
    return array


def _validate_2d_array(values: NDArray[np.float64], name: str) -> NDArray[np.float64]:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2:
        msg = f"{name} must be a 2D array (samples, features), got shape {array.shape}"
        raise ValueError(msg)
    if array.shape[0] == 0 or array.shape[1] == 0:
        msg = f"{name} must have non-zero samples and features, got shape {array.shape}"
        raise ValueError(msg)
    if not np.isfinite(array).all():
        msg = f"{name} must contain only finite values"
        raise ValueError(msg)
    return array


def _validate_training_arrays(
    train_x: NDArray[np.float64],
    train_y: NDArray[np.float64],
    val_x: NDArray[np.float64] | None,
    val_y: NDArray[np.float64] | None,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64] | None,
    NDArray[np.float64] | None,
]:
    tx = _validate_3d_array(train_x, "train_x")
    ty = _validate_2d_array(train_y, "train_y")
    if tx.shape[0] != ty.shape[0]:
        msg = f"Sample count mismatch between train_x {tx.shape} and train_y {ty.shape}"
        raise ValueError(msg)
    if tx.shape[2] != ty.shape[1]:
        msg = f"Feature mismatch between train_x {tx.shape} and train_y {ty.shape}"
        raise ValueError(msg)
    if (val_x is None) != (val_y is None):
        msg = "val_x and val_y must either both be provided or both be None"
        raise ValueError(msg)

    if val_x is not None and val_y is not None:
        vx = _validate_3d_array(val_x, "val_x")
        vy = _validate_2d_array(val_y, "val_y")
        if vx.shape[0] != vy.shape[0]:
            msg = f"Validation sample count mismatch: val_x={vx.shape}, val_y={vy.shape}"
            raise ValueError(msg)
        if vx.shape[1] != tx.shape[1]:
            msg = f"Validation timesteps mismatch: val_x={vx.shape}, train_x={tx.shape}"
            raise ValueError(msg)
        if vx.shape[2] != tx.shape[2] or vy.shape[1] != tx.shape[2]:
            msg = (
                f"Validation feature mismatch: val_x={vx.shape}, val_y={vy.shape}, "
                f"expected {tx.shape[2]}"
            )
            raise ValueError(msg)
        return tx, ty, vx, vy

    return tx, ty, None, None


def _to_float32_tensor(
    array: NDArray[np.float64],
    *,
    name: str,
    device: torch.device,
) -> torch.Tensor:
    if float(np.max(np.abs(array))) > _FLOAT32_MAX:
        msg = f"{name} contains values outside finite float32 range"
        raise ValueError(msg)
    contig = np.ascontiguousarray(array, dtype=np.float32)
    return torch.as_tensor(contig, dtype=torch.float32, device=device)


def _clone_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}


@contextmanager
def _seeded_rng(seed: int, device: torch.device) -> Generator[None]:
    if device.type == "cpu":
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            yield
    elif device.type == "cuda":
        with torch.random.fork_rng(devices=[device], device_type="cuda"):
            torch.default_generator.manual_seed(seed)
            with torch.cuda.device(device):
                torch.cuda.manual_seed(seed)
            yield
    elif device.type == "mps":
        with torch.random.fork_rng(devices=[device], device_type="mps"):
            torch.default_generator.manual_seed(seed)
            torch.mps.manual_seed(seed)
            yield
    else:
        with torch.random.fork_rng(devices=[device], device_type=device.type):
            torch.default_generator.manual_seed(seed)
            torch.get_device_module(device.type).manual_seed(seed)
            yield


def _huber_pinball_loss(
    preds: torch.Tensor,
    target: torch.Tensor,
    taus: torch.Tensor,
    delta: float,
) -> torch.Tensor:
    err = target.unsqueeze(-1) - preds
    abs_err = err.abs()
    huber = torch.where(abs_err <= delta, 0.5 * err.pow(2) / delta, abs_err - 0.5 * delta)
    return torch.where(err >= 0.0, taus * huber, (1.0 - taus) * huber).mean()


def train_forecaster(
    train_x: NDArray[np.float64],
    train_y: NDArray[np.float64],
    *,
    val_x: NDArray[np.float64] | None = None,
    val_y: NDArray[np.float64] | None = None,
    config: TrainingConfig = _DEFAULT_TRAINING_CONFIG,
) -> TrainingResult[LSTMForecaster]:
    """Train an LSTMForecaster with L1 (MAE) loss, Adam, and early stopping."""
    tx, ty, vx, vy = _validate_training_arrays(train_x, train_y, val_x, val_y)
    device = torch.device("cpu" if config.device is None else config.device)

    n_samples, _, n_features = tx.shape
    x_train_t = _to_float32_tensor(tx, name="train_x", device=device)
    y_train_t = _to_float32_tensor(ty, name="train_y", device=device)
    x_val_t = _to_float32_tensor(vx, name="val_x", device=device) if vx is not None else None
    y_val_t = _to_float32_tensor(vy, name="val_y", device=device) if vy is not None else None
    target_device = x_train_t.device

    with _seeded_rng(config.seed, target_device):
        model = LSTMForecaster(n_features=n_features, neurons=config.neurons).to(target_device)
        criterion = nn.L1Loss()
        optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

        train_losses: list[float] = []
        val_losses: list[float] = []
        best_loss = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        stale_epochs = 0

        for _ in range(config.max_epochs):
            model.train()
            for start in range(0, n_samples, config.batch_size):
                end = start + config.batch_size
                optimizer.zero_grad()
                preds = model(x_train_t[start:end])
                loss = criterion(preds, y_train_t[start:end])
                loss.backward()
                optimizer.step()

            model.eval()
            with torch.no_grad():
                epoch_train_loss = float(criterion(model(x_train_t), y_train_t).item())

                if x_val_t is not None and y_val_t is not None:
                    epoch_val_loss: float | None = float(criterion(model(x_val_t), y_val_t).item())
                    monitored = epoch_val_loss
                else:
                    epoch_val_loss = None
                    monitored = epoch_train_loss

            if not math.isfinite(epoch_train_loss) or not math.isfinite(monitored):
                if best_state is None:
                    msg = "Training diverged with non-finite loss"
                    raise ValueError(msg)
                break

            train_losses.append(epoch_train_loss)
            if epoch_val_loss is not None:
                val_losses.append(epoch_val_loss)

            if best_loss - monitored > config.min_delta:
                best_loss = monitored
                best_state = _clone_state_dict(model)
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs >= config.patience:
                    break

        if best_state is None:
            msg = "Training diverged with non-finite loss"
            raise ValueError(msg)
        model.load_state_dict(best_state)
        model.eval()

    return TrainingResult(
        model=model,
        train_losses=train_losses,
        val_losses=val_losses,
        epochs_run=len(train_losses),
        best_loss=best_loss,
        model_name="LSTM",
        loss_name="MAE Loss",
    )


def train_quantile_forecaster(
    train_x: NDArray[np.float64],
    train_y: NDArray[np.float64],
    *,
    val_x: NDArray[np.float64] | None = None,
    val_y: NDArray[np.float64] | None = None,
    config: QuantileTrainingConfig = _DEFAULT_QUANTILE_CONFIG,
) -> TrainingResult[QuantileForecaster]:
    """Train a channel-independent ``QuantileForecaster`` with Huberized pinball loss."""
    tx, ty, vx, vy = _validate_training_arrays(train_x, train_y, val_x, val_y)
    device = torch.device("cpu" if config.device is None else config.device)

    n_samples, seq_len, _ = tx.shape
    x_train_t = _to_float32_tensor(tx, name="train_x", device=device)
    y_train_t = _to_float32_tensor(ty, name="train_y", device=device)
    x_val_t = _to_float32_tensor(vx, name="val_x", device=device) if vx is not None else None
    y_val_t = _to_float32_tensor(vy, name="val_y", device=device) if vy is not None else None
    target_device = x_train_t.device

    with _seeded_rng(config.seed, target_device):
        model = QuantileForecaster(seq_len=seq_len, quantiles=config.quantiles).to(target_device)
        taus = torch.tensor(config.quantiles, dtype=torch.float32, device=target_device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )

        train_losses: list[float] = []
        val_losses: list[float] = []
        best_loss = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        stale_epochs = 0

        for _ in range(config.max_epochs):
            model.train()
            for start in range(0, n_samples, config.batch_size):
                end = start + config.batch_size
                optimizer.zero_grad()
                preds = model(x_train_t[start:end])
                loss = _huber_pinball_loss(
                    preds,
                    y_train_t[start:end],
                    taus,
                    config.huber_delta,
                )
                loss.backward()
                optimizer.step()

            model.eval()
            with torch.no_grad():
                epoch_train_loss = float(
                    _huber_pinball_loss(
                        model(x_train_t), y_train_t, taus, config.huber_delta
                    ).item()
                )
                if x_val_t is not None and y_val_t is not None:
                    epoch_val_loss: float | None = float(
                        _huber_pinball_loss(
                            model(x_val_t), y_val_t, taus, config.huber_delta
                        ).item()
                    )
                    monitored = epoch_val_loss
                else:
                    epoch_val_loss = None
                    monitored = epoch_train_loss

            if not math.isfinite(epoch_train_loss) or not math.isfinite(monitored):
                if best_state is None:
                    msg = "Training diverged with non-finite loss"
                    raise ValueError(msg)
                break

            train_losses.append(epoch_train_loss)
            if epoch_val_loss is not None:
                val_losses.append(epoch_val_loss)

            if best_loss - monitored > config.min_delta:
                best_loss = monitored
                best_state = _clone_state_dict(model)
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs >= config.patience:
                    break

        if best_state is None:
            msg = "Training diverged with non-finite loss"
            raise ValueError(msg)
        model.load_state_dict(best_state)
        model.eval()

    return TrainingResult(
        model=model,
        train_losses=train_losses,
        val_losses=val_losses,
        epochs_run=len(train_losses),
        best_loss=best_loss,
        model_name="Quantile Forecaster",
        loss_name="Huber Pinball Loss",
    )


def predict_forecaster(
    model: LSTMForecaster,
    test_x: NDArray[np.float64],
    *,
    device: str | None = None,
) -> NDArray[np.float64]:
    """Run inference on 3D test sequences and return C-contiguous float64 predictions."""
    _validate_device(device)
    test_arr = _validate_3d_array(test_x, "test_x")
    expected_features = model.lstm.input_size
    if test_arr.shape[2] != expected_features:
        msg = (
            f"Feature mismatch: test_x has {test_arr.shape[2]} features, "
            f"expected {expected_features}"
        )
        raise ValueError(msg)

    model_device = next(model.parameters()).device
    target_device = torch.device(device) if device is not None else model_device
    inputs = _to_float32_tensor(test_arr, name="test_x", device=target_device)

    if inputs.device == model_device:
        eval_model = model
        was_training = model.training
    else:
        eval_model = copy.deepcopy(model).to(inputs.device)
        was_training = False

    try:
        eval_model.eval()
        with torch.no_grad():
            preds = eval_model(inputs).detach().cpu().numpy()
    finally:
        if eval_model is model:
            model.train(was_training)

    return np.ascontiguousarray(preds, dtype=np.float64)


def predict_quantile_forecaster(
    model: QuantileForecaster,
    test_x: NDArray[np.float64],
    *,
    device: str | None = None,
) -> QuantileForecast:
    """Predict sorted multi-quantile distributions on 3D test sequences."""
    _validate_device(device)
    test_arr = _validate_3d_array(test_x, "test_x")
    if test_arr.shape[1] != model.seq_len:
        msg = (
            f"Lookback mismatch: test_x has {test_arr.shape[1]} timesteps, expected {model.seq_len}"
        )
        raise ValueError(msg)

    model_device = next(model.parameters()).device
    target_device = torch.device(device) if device is not None else model_device
    inputs = _to_float32_tensor(test_arr, name="test_x", device=target_device)

    if inputs.device == model_device:
        eval_model = model
        was_training = model.training
    else:
        eval_model = copy.deepcopy(model).to(inputs.device)
        was_training = False

    try:
        eval_model.eval()
        with torch.no_grad():
            q_preds = eval_model(inputs).detach().cpu().numpy()
    finally:
        if eval_model is model:
            model.train(was_training)

    quantiles_arr = np.ascontiguousarray(q_preds, dtype=np.float64)
    median_arr = np.ascontiguousarray(quantiles_arr[:, :, model.median_index], dtype=np.float64)
    return QuantileForecast(
        median=median_arr,
        quantiles=quantiles_arr,
        levels=model.quantiles,
    )


def compute_rmse(y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
    """Compute root mean squared error via ``sklearn.metrics.root_mean_squared_error``.

    For 2D multi-output inputs this uses scikit-learn's default
    ``multioutput="uniform_average"`` behavior (the arithmetic mean of per-output
    RMSEs rather than a single flattened global RMSE).
    """
    true_arr = np.asarray(y_true, dtype=np.float64)
    pred_arr = np.asarray(y_pred, dtype=np.float64)

    if true_arr.shape != pred_arr.shape:
        msg = f"Shape mismatch between y_true {true_arr.shape} and y_pred {pred_arr.shape}"
        raise ValueError(msg)
    if true_arr.ndim not in (1, 2):
        msg = f"y_true and y_pred must be 1D or 2D arrays, got {true_arr.ndim}D"
        raise ValueError(msg)
    if true_arr.size == 0:
        msg = f"y_true and y_pred must not be empty, got shape {true_arr.shape}"
        raise ValueError(msg)
    if not np.isfinite(true_arr).all():
        msg = "y_true must contain only finite values"
        raise ValueError(msg)
    if not np.isfinite(pred_arr).all():
        msg = "y_pred must contain only finite values"
        raise ValueError(msg)

    return float(root_mean_squared_error(true_arr, pred_arr))
