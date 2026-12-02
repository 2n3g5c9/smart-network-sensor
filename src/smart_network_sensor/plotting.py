"""Matplotlib 3.11 visualization helpers for NIDS alert analysis."""

import math
from collections.abc import Mapping, Sequence
from datetime import tzinfo
from typing import Any, Final
from zoneinfo import ZoneInfo

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from numpy.typing import NDArray

from smart_network_sensor.anomalies import AnomalyWindow, _is_missing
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


def _extract_non_empty_frame(
    frame: pl.DataFrame,
    name: str,
) -> tuple[pl.Series | None, list[str], NDArray[np.float64]]:
    has_date = "Date" in frame.columns
    value_cols = (
        [col for col in frame.columns if col != "Date"] if has_date else list(frame.columns)
    )
    if frame.is_empty() or not value_cols:
        msg = f"{name} must not be empty"
        raise ValueError(msg)

    for col in value_cols:
        dtype = frame.schema[col]
        if not dtype.is_numeric():
            msg = f"{name} must contain real numeric values, got dtype {dtype}"
            raise ValueError(msg)

    values = np.asarray(
        frame.select(pl.col(value_cols).cast(pl.Float64)).to_numpy(order="c"),
        dtype=np.float64,
    )
    x_series = frame["Date"] if has_date else None
    return x_series, value_cols, values


def _validate_prediction_frames(
    actual: pl.DataFrame,
    predicted: pl.DataFrame,
) -> tuple[pl.Series | None, NDArray[np.float64], NDArray[np.float64]]:
    actual_x, actual_cols, actual_values = _extract_non_empty_frame(actual, "actual")
    pred_x, pred_cols, predicted_values = _extract_non_empty_frame(predicted, "predicted")
    if actual.shape != predicted.shape:
        msg = f"Shape mismatch between actual {actual.shape} and predicted {predicted.shape}"
        raise ValueError(msg)
    if actual.columns != predicted.columns or actual_cols != pred_cols:
        msg = (
            f"Column mismatch between actual {actual.columns!r} and predicted {predicted.columns!r}"
        )
        raise ValueError(msg)
    if actual_x is not None and pred_x is not None and not actual_x.equals(pred_x):
        msg = "Date mismatch between actual and predicted"
        raise ValueError(msg)
    return actual_x, actual_values, predicted_values


def _validate_anomaly_spans(
    anomalies: Mapping[str, Sequence[AnomalyWindow]],
    *,
    index_tz: tzinfo | None,
) -> list[tuple[float, float]]:
    index_is_aware = index_tz is not None
    spans: list[tuple[float, float]] = []
    for windows in anomalies.values():
        for window in windows:
            if _is_missing(window.start) or _is_missing(window.end):
                msg = f"AnomalyWindow timestamps must not be null/NaT, got {window!r}"
                raise ValueError(msg)
            if (window.start.tzinfo is not None) != index_is_aware or (
                window.end.tzinfo is not None
            ) != index_is_aware:
                msg = (
                    "AnomalyWindow timezone awareness must match actual 'Date', "
                    f"got {window!r} for tz={index_tz!r}"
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


def _series_tzinfo(series: pl.Series) -> tzinfo | None:
    dtype = series.dtype
    if isinstance(dtype, pl.Datetime) and dtype.time_zone is not None:
        return ZoneInfo(dtype.time_zone)
    return None


def _plot_indexed_series(
    ax: Axes,
    x_series: pl.Series | None,
    values: NDArray[np.float64],
    *,
    title: str,
) -> None:
    if x_series is None:
        ax.plot(np.arange(values.shape[0]), values)
    elif isinstance(x_series.dtype, pl.Datetime):
        tz = _series_tzinfo(x_series)
        if tz is not None or x_series.null_count() > 0:
            raw_dates = x_series.to_list()
            x_values = np.full(len(raw_dates), np.nan, dtype=np.float64)
            valid_idx = [i for i, val in enumerate(raw_dates) if val is not None]
            if valid_idx:
                x_values[valid_idx] = np.asarray(
                    mdates.date2num([raw_dates[i] for i in valid_idx]),
                    dtype=np.float64,
                )
            ax.xaxis_date(tz)
            ax.plot(x_values, values)
        else:
            ax.plot(x_series.to_list(), values)
    else:
        ax.plot(x_series.to_numpy(), values)

    ax.set_title(title)
    if x_series is not None and x_series.name:
        ax.set_xlabel(x_series.name)


def plot_sid_timeseries(
    df: pl.DataFrame,
    *,
    title: str,
    log_scale: bool = True,
    figsize: tuple[float, float] = (16.0, 4.0),
) -> Figure:
    """Plot alert count time series per SID."""
    validated_figsize = _validate_figsize(figsize)
    x_series, _, values = _extract_non_empty_frame(df, "df")
    if log_scale:
        if x_series is not None:
            valid_mask = x_series.is_not_null()
            if x_series.dtype.is_numeric():
                valid_mask = valid_mask & x_series.cast(pl.Float64).is_finite()
            valid_rows = np.asarray(valid_mask.to_numpy(), dtype=bool)
        else:
            valid_rows = np.ones(values.shape[0], dtype=bool)
        plotted = values[valid_rows]
        if not bool(np.any(np.isfinite(plotted) & (plotted > 0.0))):
            msg = "Cannot apply log scale when data has no positive values"
            raise ValueError(msg)

    fig, ax = plt.subplots(figsize=validated_figsize)
    try:
        _plot_indexed_series(ax, x_series, values, title=title)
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
    actual: pl.DataFrame,
    predicted: pl.DataFrame,
    *,
    figsize: tuple[float, float] = (16.0, 4.0),
) -> Figure:
    """Plot absolute per-SID prediction error over the test horizon."""
    validated_figsize = _validate_figsize(figsize)
    x_series, actual_values, predicted_values = _validate_prediction_frames(actual, predicted)
    with np.errstate(invalid="ignore"):
        errors = np.abs(actual_values - predicted_values)

    fig, ax = plt.subplots(figsize=validated_figsize)
    try:
        _plot_indexed_series(ax, x_series, errors, title="Prediction Error")
    except Exception:
        plt.close(fig)
        raise
    return fig


def plot_anomalies(
    actual: pl.DataFrame,
    anomalies: Mapping[str, Sequence[AnomalyWindow]],
    *,
    figsize: tuple[float, float] = (16.0, 4.0),
) -> Figure:
    """Plot test-period alert series overlaid with shaded anomaly windows."""
    validated_figsize = _validate_figsize(figsize)
    x_series, _, values = _extract_non_empty_frame(actual, "actual")
    if x_series is None or not isinstance(x_series.dtype, pl.Datetime):
        actual_dtype = "missing" if x_series is None else x_series.dtype
        msg = f"actual must contain a Datetime 'Date' column, got {actual_dtype}"
        raise TypeError(msg)
    spans = _validate_anomaly_spans(anomalies, index_tz=_series_tzinfo(x_series))

    fig, ax = plt.subplots(figsize=validated_figsize)
    try:
        _plot_indexed_series(
            ax,
            x_series,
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
    if result.global_p_values.is_empty():
        msg = "result.global_p_values must not be empty"
        raise ValueError(msg)
    if "Date" not in result.sid_p_values.columns or len(result.sid_p_values) != len(
        result.global_p_values
    ):
        msg = "result.sid_p_values must contain a 'Date' column aligned with global_p_values"
        raise ValueError(msg)

    pvals = np.clip(
        np.asarray(result.global_p_values.cast(pl.Float64).to_numpy(), dtype=np.float64),
        1e-12,
        1.0,
    )
    fig, ax = plt.subplots(figsize=validated_figsize)
    try:
        _plot_indexed_series(
            ax,
            result.sid_p_values["Date"],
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
