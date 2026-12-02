"""Matplotlib 3.11 visualization helpers for NIDS alert analysis."""

import math
from collections.abc import Mapping, Sequence
from datetime import tzinfo
from typing import Any, Final

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from numpy.typing import NDArray

from smart_network_sensor.anomalies import AnomalyWindow
from smart_network_sensor.conformal import ConformalResult
from smart_network_sensor.model import TrainingResult

PLOT_STYLE: Final[str] = "seaborn-v0_8-colorblind"


def apply_plot_style() -> None:
    """Apply the colorblind-friendly Matplotlib theme."""
    plt.style.use(PLOT_STYLE)


def _validate_figsize(figsize: tuple[float, float]) -> tuple[float, float]:
    if not isinstance(figsize, tuple) or len(figsize) != 2:
        msg = f"figsize must be a 2-tuple of (width, height), got {figsize!r}"
        raise ValueError(msg)
    width, height = figsize
    for dim in (width, height):
        if (
            isinstance(dim, bool)
            or not isinstance(dim, int | float)
            or not math.isfinite(dim)
            or dim <= 0.0
        ):
            msg = f"figsize dimensions must be finite numbers > 0, got {figsize!r}"
            raise ValueError(msg)
    return (float(width), float(height))


def _validate_non_empty_frame(frame: pd.DataFrame, name: str) -> NDArray[np.float64]:
    if isinstance(frame.index, pd.MultiIndex):
        msg = f"{name} must not have a MultiIndex"
        raise TypeError(msg)
    if frame.empty:
        msg = f"{name} must not be empty"
        raise ValueError(msg)
    for dtype in frame.dtypes:
        if (
            pd.api.types.is_complex_dtype(dtype)
            or pd.api.types.is_datetime64_any_dtype(dtype)
            or pd.api.types.is_timedelta64_dtype(dtype)
        ):
            msg = f"{name} must contain real numeric values, got dtype {dtype}"
            raise ValueError(msg)
    try:
        return frame.to_numpy(dtype=np.float64, na_value=np.nan)
    except (TypeError, ValueError) as exc:
        msg = f"{name} must contain numeric values"
        raise ValueError(msg) from exc


def _validate_prediction_frames(
    actual: pd.DataFrame,
    predicted: pd.DataFrame,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    actual_values = _validate_non_empty_frame(actual, "actual")
    predicted_values = _validate_non_empty_frame(predicted, "predicted")
    if actual.shape != predicted.shape:
        msg = f"Shape mismatch between actual {actual.shape} and predicted {predicted.shape}"
        raise ValueError(msg)
    if not actual.columns.equals(predicted.columns):
        msg = (
            f"Column mismatch between actual {list(actual.columns)!r} "
            f"and predicted {list(predicted.columns)!r}"
        )
        raise ValueError(msg)
    if not actual.index.equals(predicted.index):
        msg = "Index mismatch between actual and predicted"
        raise ValueError(msg)
    return actual_values, predicted_values


def _validate_anomaly_spans(
    anomalies: Mapping[str, Sequence[AnomalyWindow]],
    *,
    index_tz: tzinfo | None,
) -> list[tuple[float, float]]:
    index_is_aware = index_tz is not None
    spans: list[tuple[float, float]] = []
    for windows in anomalies.values():
        for window in windows:
            if pd.isna(window.start) or pd.isna(window.end):
                msg = f"AnomalyWindow timestamps must not be NaT, got {window!r}"
                raise ValueError(msg)
            if (window.start.tzinfo is not None) != index_is_aware or (
                window.end.tzinfo is not None
            ) != index_is_aware:
                msg = (
                    "AnomalyWindow timezone awareness must match actual.index, "
                    f"got {window!r} for index tz={index_tz!r}"
                )
                raise ValueError(msg)
            if window.end <= window.start:
                msg = f"AnomalyWindow end must be after start, got {window!r}"
                raise ValueError(msg)
            spans.append(
                (
                    float(mdates.date2num(window.start)),
                    float(mdates.date2num(window.end)),
                )
            )
    return spans


def _plot_indexed_series(
    ax: Axes,
    index: pd.Index,
    values: NDArray[np.float64],
    *,
    title: str,
) -> None:
    if isinstance(index, pd.DatetimeIndex) and index.tz is not None:
        valid = np.asarray(index.notna(), dtype=bool)
        x_values = np.full(len(index), np.nan, dtype=np.float64)
        if bool(valid.any()):
            x_values[valid] = np.asarray(mdates.date2num(index[valid]), dtype=np.float64)
        ax.xaxis_date(index.tz)
        ax.plot(x_values, values)
    else:
        ax.plot(index, values)
    ax.set_title(title)
    if index.name is not None and str(index.name):
        ax.set_xlabel(str(index.name))


def plot_sid_timeseries(
    df: pd.DataFrame,
    *,
    title: str,
    log_scale: bool = True,
    figsize: tuple[float, float] = (16.0, 4.0),
) -> Figure:
    """Plot alert count time series per SID."""
    validated_figsize = _validate_figsize(figsize)
    values = _validate_non_empty_frame(df, "df")
    if log_scale:
        valid_rows = np.asarray(df.index.notna(), dtype=bool)
        if pd.api.types.is_numeric_dtype(df.index) and not pd.api.types.is_complex_dtype(df.index):
            valid_rows = valid_rows & np.isfinite(
                df.index.to_numpy(dtype=np.float64, na_value=np.nan)
            )
        plotted = values[valid_rows]
        if not bool(np.any(np.isfinite(plotted) & (plotted > 0.0))):
            msg = "Cannot apply log scale when data has no positive values"
            raise ValueError(msg)

    fig, ax = plt.subplots(figsize=validated_figsize)
    try:
        _plot_indexed_series(ax, df.index, values, title=title)
        if log_scale:
            ax.set_yscale("log")
    except Exception:
        plt.close(fig)
        raise
    return fig


def plot_training_history(
    result: TrainingResult[Any],
    *,
    figsize: tuple[float, float] = (16.0, 4.0),
) -> Figure:
    """Plot model training (and optional validation) loss curves."""
    validated_figsize = _validate_figsize(figsize)
    if len(result.train_losses) == 0:
        msg = "result.train_losses must not be empty"
        raise ValueError(msg)

    train_losses = np.asarray(result.train_losses, dtype=np.float64)
    if not np.isfinite(train_losses).all():
        msg = "result.train_losses must contain only finite values"
        raise ValueError(msg)

    val_losses: NDArray[np.float64] | None = None
    if len(result.val_losses) > 0:
        val_losses = np.asarray(result.val_losses, dtype=np.float64)
        if not np.isfinite(val_losses).all():
            msg = "result.val_losses must contain only finite values"
            raise ValueError(msg)
        if len(val_losses) != len(train_losses):
            msg = (
                f"Length mismatch between train_losses ({len(train_losses)}) "
                f"and val_losses ({len(val_losses)})"
            )
            raise ValueError(msg)

    fig, ax = plt.subplots(figsize=validated_figsize)
    try:
        ax.plot(train_losses, label="train")
        if val_losses is not None:
            ax.plot(val_losses, label="val")
        ax.set_title(f"{result.model_name} Training Loss (stopped at epoch {result.epochs_run})")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(result.loss_name)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend()
    except Exception:
        plt.close(fig)
        raise
    return fig


def plot_prediction_error(
    actual: pd.DataFrame,
    predicted: pd.DataFrame,
    *,
    figsize: tuple[float, float] = (16.0, 4.0),
) -> Figure:
    """Plot absolute per-SID prediction error over the test horizon."""
    validated_figsize = _validate_figsize(figsize)
    actual_values, predicted_values = _validate_prediction_frames(actual, predicted)
    with np.errstate(invalid="ignore"):
        errors = np.abs(actual_values - predicted_values)

    fig, ax = plt.subplots(figsize=validated_figsize)
    try:
        _plot_indexed_series(ax, actual.index, errors, title="Prediction Error")
    except Exception:
        plt.close(fig)
        raise
    return fig


def plot_anomalies(
    actual: pd.DataFrame,
    anomalies: Mapping[str, Sequence[AnomalyWindow]],
    *,
    figsize: tuple[float, float] = (16.0, 4.0),
) -> Figure:
    """Plot test-period alert series overlaid with shaded anomaly windows."""
    validated_figsize = _validate_figsize(figsize)
    values = _validate_non_empty_frame(actual, "actual")
    if not isinstance(actual.index, pd.DatetimeIndex):
        msg = f"actual must have a DatetimeIndex, got {type(actual.index).__name__}"
        raise TypeError(msg)
    spans = _validate_anomaly_spans(anomalies, index_tz=actual.index.tz)

    fig, ax = plt.subplots(figsize=validated_figsize)
    try:
        _plot_indexed_series(
            ax,
            actual.index,
            values,
            title="Anomaly detection on NIDS alerts",
        )
        for xmin, xmax in spans:
            ax.axvspan(xmin, xmax, color="red", alpha=0.1)
    except Exception:
        plt.close(fig)
        raise
    return fig


def plot_conformal_pvalues(
    result: ConformalResult,
    *,
    alpha: float = 0.02,
    figsize: tuple[float, float] = (16.0, 4.0),
) -> Figure:
    """Plot sensor-wide calibrated conformal p-values on a log scale with threshold alpha."""
    validated_figsize = _validate_figsize(figsize)
    if (
        isinstance(alpha, bool)
        or not isinstance(alpha, int | float)
        or not math.isfinite(alpha)
        or not 0.0 < float(alpha) < 1.0
    ):
        msg = f"alpha must be strictly between 0 and 1, got {alpha!r}"
        raise ValueError(msg)
    if result.global_p_values.empty:
        msg = "result.global_p_values must not be empty"
        raise ValueError(msg)

    pvals = np.clip(result.global_p_values.to_numpy(dtype=np.float64), 1e-12, 1.0)
    fig, ax = plt.subplots(figsize=validated_figsize)
    try:
        _plot_indexed_series(
            ax,
            result.global_p_values.index,
            pvals,
            title="Calibrated Conformal Sensor p-values",
        )
        ax.axhline(
            float(alpha), color="crimson", linestyle="--", linewidth=1.2, label=f"alpha={alpha:g}"
        )
        ax.set_yscale("log")
        ax.set_ylabel("Conformal p-value")
        ax.legend()
    except Exception:
        plt.close(fig)
        raise
    return fig
