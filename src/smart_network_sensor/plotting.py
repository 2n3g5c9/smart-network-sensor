"""Matplotlib 3.11 visualization helpers for NIDS alert analysis."""

import math
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, tzinfo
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

from smart_network_sensor.anomalies import AnomalyWindow, _is_missing, _validate_positive_int
from smart_network_sensor.conformal import ConformalResult
from smart_network_sensor.model import QuantileForecast, TrainingResult
from smart_network_sensor.timeseries import Frequency

PLOT_STYLE: Final[str] = "seaborn-v0_8-colorblind"
_PRIORITY_COLORS: Final[dict[str, str]] = {
    "1": "#d55e00",
    "2": "#e69f00",
    "3": "#0072b2",
    "4": "#7f7f7f",
}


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
) -> tuple[pl.Series | None, list[str], NDArray[np.float64], NDArray[np.float64]]:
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
    return actual_x, actual_cols, actual_values, predicted_values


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


def _prepare_x_axis(ax: Axes, x_series: pl.Series | None, n_rows: int) -> Any:
    if x_series is None:
        return np.arange(n_rows)
    if isinstance(x_series.dtype, pl.Datetime):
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
            return x_values
        return x_series.to_list()
    return x_series.to_numpy()


def _plot_indexed_series(
    ax: Axes,
    x_series: pl.Series | None,
    values: NDArray[np.float64],
    *,
    title: str,
    value_cols: Sequence[str] | None = None,
    highlight_top: int | None = None,
    sid_labels: Mapping[str, str] | None = None,
    ylabel: str | None = None,
) -> None:
    x_vals = _prepare_x_axis(ax, x_series, values.shape[0])

    if highlight_top is not None and value_cols is not None and values.ndim == 2:
        _validate_positive_int(highlight_top, "highlight_top")
        totals = np.nansum(np.where(np.isfinite(values), values, 0.0), axis=0)
        order = np.argsort(-totals, kind="mergesort")
        top_n = min(highlight_top, values.shape[1])
        top_indices = [int(i) for i in order[:top_n]]
        top_set = set(top_indices)

        for col_idx in range(values.shape[1]):
            if col_idx not in top_set:
                ax.plot(
                    x_vals,
                    values[:, col_idx],
                    color="0.72",
                    alpha=0.28,
                    linewidth=0.8,
                    zorder=1,
                )
        for col_idx in top_indices:
            sid = value_cols[col_idx]
            label = sid_labels.get(sid, f"SID {sid}") if sid_labels else f"SID {sid}"
            ax.plot(
                x_vals,
                values[:, col_idx],
                linewidth=1.6,
                zorder=3,
                label=label,
            )
        ax.legend(
            bbox_to_anchor=(1.01, 1.0),
            loc="upper left",
            fontsize="small",
            framealpha=0.92,
        )
    else:
        ax.plot(x_vals, values)

    ax.set_title(title)
    if x_series is not None and x_series.name:
        ax.set_xlabel(x_series.name)
    if ylabel is not None:
        ax.set_ylabel(ylabel)


def _overlay_splits_and_outages(
    ax: Axes,
    *,
    split_dates: Sequence[tuple[str, datetime]] | None,
    outage_spans: Sequence[tuple[datetime, datetime, str]] | None,
) -> None:
    if outage_spans:
        for start_ts, end_ts, caption in outage_spans:
            x0 = float(mdates.date2num(start_ts))
            x1 = float(mdates.date2num(end_ts))
            ax.axvspan(
                x0,
                x1,
                facecolor="0.82",
                alpha=0.35,
                hatch="///",
                edgecolor="0.60",
                linewidth=0.6,
                zorder=0,
            )
            ax.text(
                0.5 * (x0 + x1),
                0.5,
                caption,
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="center",
                fontsize="small",
                color="0.25",
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.85},
            )

    if split_dates:
        for name, ts in split_dates:
            x_pos = float(mdates.date2num(ts))
            ax.axvline(x_pos, color="0.22", linestyle="--", linewidth=1.1, zorder=4)
            ax.text(
                x_pos,
                0.96,
                f" {name} →",
                transform=ax.get_xaxis_transform(),
                ha="left",
                va="top",
                fontsize="small",
                fontweight="bold",
                color="0.20",
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "alpha": 0.85},
            )


def _format_concise_dates(ax: Axes) -> None:
    locator = mdates.AutoDateLocator()
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))


def plot_sid_timeseries(
    df: pl.DataFrame,
    *,
    title: str,
    log_scale: bool = True,
    figsize: tuple[float, float] = (16.0, 4.0),
    ylabel: str | None = None,
    highlight_top: int | None = None,
    sid_labels: Mapping[str, str] | None = None,
    split_dates: Sequence[tuple[str, datetime]] | None = None,
    outage_spans: Sequence[tuple[datetime, datetime, str]] | None = None,
) -> Figure:
    """Plot alert count time series per SID with optional top-SID highlights and split markers."""
    validated_figsize = _validate_figsize(figsize)
    x_series, value_cols, values = _extract_non_empty_frame(df, "df")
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
        _plot_indexed_series(
            ax,
            x_series,
            values,
            title=title,
            value_cols=value_cols,
            highlight_top=highlight_top,
            sid_labels=sid_labels,
            ylabel=ylabel,
        )
        if log_scale:
            ax.set_yscale("log")
        _overlay_splits_and_outages(ax, split_dates=split_dates, outage_spans=outage_spans)
        if highlight_top is not None:
            fig.tight_layout()
    except Exception:
        plt.close(fig)
        raise
    return fig


def plot_training_history(
    result: TrainingResult[Any],
    *,
    figsize: tuple[float, float] = (16.0, 4.0),
    mark_best: bool = False,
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
        if mark_best:
            monitored = val_losses if val_losses is not None else train_losses
            best_idx = int(np.argmin(monitored))
            best_val = float(monitored[best_idx])
            series_name = "val" if val_losses is not None else "train"
            ax.axvline(
                best_idx,
                color="crimson",
                linestyle=":",
                linewidth=1.3,
                label=f"best {series_name} (epoch {best_idx + 1}, loss={best_val:.4f})",
            )
            ax.scatter([best_idx], [best_val], color="crimson", s=36, zorder=5)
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
    ylabel: str | None = None,
    log_scale: bool = False,
    highlight_top: int | None = None,
    sid_labels: Mapping[str, str] | None = None,
) -> Figure:
    """Plot absolute per-SID prediction error over the test horizon."""
    validated_figsize = _validate_figsize(figsize)
    x_series, value_cols, actual_values, predicted_values = _validate_prediction_frames(
        actual, predicted
    )
    with np.errstate(invalid="ignore"):
        errors = np.abs(actual_values - predicted_values)

    fig, ax = plt.subplots(figsize=validated_figsize)
    try:
        _plot_indexed_series(
            ax,
            x_series,
            errors,
            title="Prediction Error",
            value_cols=value_cols,
            highlight_top=highlight_top,
            sid_labels=sid_labels,
            ylabel=ylabel,
        )
        if log_scale:
            ax.set_yscale("symlog", linthresh=1.0)
    except Exception:
        plt.close(fig)
        raise
    return fig


def plot_quantile_fan(
    actual: pl.DataFrame,
    forecast: QuantileForecast,
    *,
    sids: Sequence[str] | None = None,
    top_k: int = 4,
    sid_labels: Mapping[str, str] | None = None,
    anomalies: Mapping[str, Sequence[AnomalyWindow]] | None = None,
    ylabel: str | None = None,
    figsize: tuple[float, float] = (16.0, 6.8),
) -> Figure:
    """Plot multi-quantile forecast intervals (q50/q90/q99) vs. actuals for key SIDs."""
    validated_figsize = _validate_figsize(figsize)
    _validate_positive_int(top_k, "top_k")
    x_series, value_cols, actual_values = _extract_non_empty_frame(actual, "actual")
    if forecast.median.shape != actual_values.shape:
        msg = (
            f"Shape mismatch between actual {actual_values.shape} "
            f"and QuantileForecast {forecast.median.shape}"
        )
        raise ValueError(msg)

    col_to_idx = {col: idx for idx, col in enumerate(value_cols)}
    if sids is not None:
        selected_sids = [sid for sid in sids if sid in col_to_idx]
        if not selected_sids:
            msg = "None of the requested sids are present in actual"
            raise ValueError(msg)
    else:
        q_top = forecast.quantiles[:, :, -1]
        with np.errstate(invalid="ignore"):
            exceed_mass = np.nansum(np.maximum(0.0, actual_values - q_top), axis=0)
            peak_vals = np.nanmax(np.where(np.isfinite(actual_values), actual_values, 0.0), axis=0)
        ranked = sorted(
            range(len(value_cols)),
            key=lambda i: (float(exceed_mass[i]), float(peak_vals[i])),
            reverse=True,
        )
        selected_sids = [value_cols[i] for i in ranked[: min(top_k, len(value_cols))]]

    n_panels = len(selected_sids)
    ncols = 1 if n_panels == 1 else 2
    nrows = math.ceil(n_panels / ncols)
    fig, axes_raw = plt.subplots(nrows, ncols, figsize=validated_figsize, squeeze=False)
    axes_flat = axes_raw.ravel()

    upper_indices = [idx for idx, level in enumerate(forecast.levels) if level > 0.5]
    q_mid_idx = upper_indices[0] if upper_indices else -1
    q_top_idx = len(forecast.levels) - 1
    q_mid_lvl = round(forecast.levels[q_mid_idx] * 100)
    q_top_lvl = round(forecast.levels[q_top_idx] * 100)

    try:
        for panel_idx, sid in enumerate(selected_sids):
            ax = axes_flat[panel_idx]
            col_idx = col_to_idx[sid]
            x_vals = _prepare_x_axis(ax, x_series, actual_values.shape[0])

            y_act = actual_values[:, col_idx]
            q50 = forecast.median[:, col_idx]
            q_mid = forecast.quantiles[:, col_idx, q_mid_idx]
            q_top = forecast.quantiles[:, col_idx, q_top_idx]

            ax.fill_between(
                x_vals,
                q50,
                q_mid,
                color="#56b4e9",
                alpha=0.25,
                label=f"q50-q{q_mid_lvl}",
            )
            if q_top_idx != q_mid_idx:
                ax.fill_between(
                    x_vals,
                    q_mid,
                    q_top,
                    color="#0072b2",
                    alpha=0.14,
                    label=f"q{q_mid_lvl}-q{q_top_lvl}",
                )
            ax.plot(
                x_vals,
                q50,
                color="#0072b2",
                linestyle="--",
                linewidth=1.3,
                label="q50 forecast",
            )
            ax.plot(x_vals, y_act, color="0.15", linewidth=1.4, label="actual")

            exceed = np.isfinite(y_act) & np.isfinite(q_top) & (y_act > q_top)
            if bool(exceed.any()):
                x_arr = np.asarray(x_vals, dtype=object)
                ax.scatter(
                    x_arr[exceed],
                    y_act[exceed],
                    color="#d55e00",
                    s=24,
                    zorder=5,
                    label=f"actual > q{q_top_lvl}",
                )

            if anomalies and sid in anomalies:
                for win in anomalies[sid]:
                    ax.axvspan(
                        float(mdates.date2num(win.start)),
                        float(mdates.date2num(win.end)),
                        color="#d55e00",
                        alpha=0.12,
                        zorder=0,
                    )

            panel_title = sid_labels.get(sid, f"SID {sid}") if sid_labels else f"SID {sid}"
            ax.set_title(panel_title, fontsize="medium")
            act_max = float(np.nanmax(y_act)) if np.isfinite(y_act).any() else 0.0
            top_max = float(np.nanmax(q_top)) if np.isfinite(q_top).any() else 0.0
            if top_max > max(act_max * 4.0, 20.0):
                ax.set_yscale("symlog", linthresh=1.0)
            if ylabel is not None:
                ax.set_ylabel(ylabel)
            if x_series is not None and isinstance(x_series.dtype, pl.Datetime):
                _format_concise_dates(ax)
            if panel_idx == 0:
                ax.legend(loc="upper right", fontsize="x-small", framealpha=0.9)

        for unused_idx in range(n_panels, len(axes_flat)):
            axes_flat[unused_idx].set_visible(False)

        fig.suptitle(
            "Probabilistic Quantile Forecasts vs. Actual Counts (Top Exceedance SIDs)",
            fontsize="large",
        )
        fig.tight_layout()
    except Exception:
        plt.close(fig)
        raise
    return fig


def _global_anomaly_spans(
    dates: pl.Series,
    global_p_values: pl.Series,
    alpha: float,
    freq: Frequency,
) -> list[tuple[float, float]]:
    if len(dates) != len(global_p_values):
        msg = (
            f"Length mismatch between actual dates ({len(dates)}) "
            f"and global_p_values ({len(global_p_values)})"
        )
        raise ValueError(msg)
    step = timedelta(hours=1) if freq == "h" else timedelta(days=1)
    ts_list: list[datetime] = dates.to_list()
    p_arr = np.asarray(global_p_values.cast(pl.Float64).to_numpy(), dtype=np.float64)
    spans: list[tuple[float, float]] = []
    pos = 0
    n = len(ts_list)
    while pos < n:
        if math.isfinite(float(p_arr[pos])) and float(p_arr[pos]) <= alpha:
            start_ts = ts_list[pos]
            end_pos = pos
            while (
                end_pos + 1 < n
                and math.isfinite(float(p_arr[end_pos + 1]))
                and float(p_arr[end_pos + 1]) <= alpha
            ):
                end_pos += 1
            end_ts = ts_list[end_pos] + step
            spans.append((float(mdates.date2num(start_ts)), float(mdates.date2num(end_ts))))
            pos = end_pos + 1
        else:
            pos += 1
    return spans


def plot_anomalies(
    actual: pl.DataFrame,
    anomalies: Mapping[str, Sequence[AnomalyWindow]],
    *,
    figsize: tuple[float, float] = (16.0, 4.0),
    global_p_values: pl.Series | None = None,
    alpha: float = 0.02,
    freq: Frequency | None = None,
    log_scale: bool = False,
    highlight_top: int | None = None,
    sid_labels: Mapping[str, str] | None = None,
    ylabel: str | None = None,
) -> Figure:
    """Plot test-period alert series overlaid with shaded anomaly windows."""
    validated_figsize = _validate_figsize(figsize)
    x_series, value_cols, values = _extract_non_empty_frame(actual, "actual")
    if x_series is None or not isinstance(x_series.dtype, pl.Datetime):
        actual_dtype = "missing" if x_series is None else x_series.dtype
        msg = f"actual must contain a Datetime 'Date' column, got {actual_dtype}"
        raise TypeError(msg)
    spans = _validate_anomaly_spans(anomalies, index_tz=_series_tzinfo(x_series))
    if global_p_values is not None and freq is None:
        msg = "freq must be provided when global_p_values is supplied"
        raise ValueError(msg)

    fig, ax = plt.subplots(figsize=validated_figsize)
    try:
        _plot_indexed_series(
            ax,
            x_series,
            values,
            title="Anomaly detection on NIDS alerts",
            value_cols=value_cols,
            highlight_top=highlight_top,
            sid_labels=sid_labels,
            ylabel=ylabel,
        )
        if log_scale:
            ax.set_yscale("symlog", linthresh=1.0)

        if global_p_values is not None and freq is not None:
            g_spans = _global_anomaly_spans(x_series, global_p_values, alpha, freq)
            for idx, (xmin, xmax) in enumerate(g_spans):
                ax.axvspan(
                    xmin,
                    xmax,
                    color="crimson",
                    alpha=0.18,
                    zorder=0,
                    label=f"Sensor-wide p <= {alpha:g}" if idx == 0 else None,
                )
            if g_spans and highlight_top is not None:
                ax.legend(
                    bbox_to_anchor=(1.01, 1.0),
                    loc="upper left",
                    fontsize="small",
                    framealpha=0.92,
                )
        else:
            for xmin, xmax in spans:
                ax.axvspan(xmin, xmax, color="red", alpha=0.1)
        if highlight_top is not None:
            fig.tight_layout()
    except Exception:
        plt.close(fig)
        raise
    return fig


def plot_conformal_pvalues(
    result: ConformalResult,
    *,
    alpha: float = 0.02,
    figsize: tuple[float, float] = (16.0, 4.0),
    annotate_top: int = 0,
    sid_labels: Mapping[str, str] | None = None,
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
    if isinstance(annotate_top, bool) or not isinstance(annotate_top, int) or annotate_top < 0:
        msg = f"annotate_top must be an integer >= 0, got {annotate_top!r}"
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
        dates_s = result.sid_p_values["Date"]
        _plot_indexed_series(
            ax,
            dates_s,
            pvals,
            title="Calibrated Conformal Sensor p-values",
        )
        ax.axhline(
            float(alpha), color="crimson", linestyle="--", linewidth=1.2, label=f"alpha={alpha:g}"
        )
        ax.set_yscale("log")
        ax.set_ylabel("Conformal p-value")

        if annotate_top > 0:
            sid_cols = [col for col in result.sid_p_values.columns if col != "Date"]
            if sid_cols:
                p_mat = result.sid_p_values.select(sid_cols).to_numpy()
                s_mat = result.nonconformity_scores.select(sid_cols).to_numpy()
                dates_list = dates_s.to_list()
                min_sep = max(1, len(pvals) // 12)
                candidate_idx = [int(i) for i in np.argsort(pvals) if pvals[i] <= alpha]
                chosen: list[int] = []
                for idx in candidate_idx:
                    if all(abs(idx - prev) >= min_sep for prev in chosen):
                        chosen.append(idx)
                        if len(chosen) >= annotate_top:
                            break
                chosen.sort()
                offsets = [(8, 18), (8, 34), (-110, 22)]
                for rank, idx in enumerate(chosen):
                    row_p = np.where(s_mat[idx] > 0.0, p_mat[idx], 1.0)
                    best_col = int(np.argmin(row_p))
                    sid = sid_cols[best_col]
                    desc = sid_labels.get(sid, f"SID {sid}") if sid_labels else f"SID {sid}"
                    if len(desc) > 34:
                        desc = f"{desc[:33].rstrip()}…"
                    dx, dy = offsets[rank % len(offsets)]
                    ax.scatter([dates_list[idx]], [pvals[idx]], color="crimson", s=28, zorder=5)
                    ax.annotate(
                        desc,
                        xy=(dates_list[idx], float(pvals[idx])),
                        xytext=(dx, dy),
                        textcoords="offset points",
                        fontsize="x-small",
                        bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "alpha": 0.88},
                        arrowprops={"arrowstyle": "->", "color": "0.35", "lw": 0.9},
                    )

        ax.legend(loc="lower left")
    except Exception:
        plt.close(fig)
        raise
    return fig


def plot_episodes_overview(
    episodes: pl.DataFrame,
    *,
    risk_threshold: float = 0.52,
    escalation_breakdown: pl.DataFrame | None = None,
    figsize: tuple[float, float] = (16.0, 4.5),
) -> Figure:
    """Plot correlated episode timeline vs. risk alongside optional escalation breakdown."""
    validated_figsize = _validate_figsize(figsize)
    has_breakdown = escalation_breakdown is not None and not escalation_breakdown.is_empty()

    if has_breakdown:
        fig, (ax_ep, ax_bar) = plt.subplots(
            1,
            2,
            figsize=validated_figsize,
            gridspec_kw={"width_ratios": [2.2, 1.0]},
        )
    else:
        fig, ax_ep = plt.subplots(figsize=validated_figsize)
        ax_bar = None

    try:
        ax_ep.set_title("Correlated Attack Episodes (Timeline, Risk, & Size)")
        ax_ep.set_xlabel("Episode Start")
        ax_ep.set_ylabel("Max Alert Risk")
        ax_ep.axhline(
            risk_threshold,
            color="0.35",
            linestyle="--",
            linewidth=1.0,
            label=f"risk threshold ({risk_threshold:.2f})",
        )

        if episodes.is_empty():
            ax_ep.text(
                0.5,
                0.5,
                "No correlated episodes in test horizon",
                transform=ax_ep.transAxes,
                ha="center",
                va="center",
            )
            ax_ep.set_ylim(0.0, 1.05)
        else:
            prios = episodes["min_priority"].cast(pl.String).fill_null("4")
            for prio in ("1", "2", "3", "4"):
                sub = episodes.filter(prios == prio)
                if sub.is_empty():
                    continue
                counts = sub["alert_count"].cast(pl.Float64).to_numpy()
                sizes = 28.0 + 36.0 * np.log1p(counts)
                ax_ep.scatter(
                    sub["start_time"].to_list(),
                    sub["max_risk"].to_numpy(),
                    s=sizes,
                    color=_PRIORITY_COLORS[prio],
                    alpha=0.72,
                    edgecolors="white",
                    linewidths=0.6,
                    label=f"Min Priority {prio} ({len(sub)})",
                    zorder=4 if prio == "1" else 3,
                )

            # Annotate top 2 highest-risk episodes inside plot bounds
            x_min, x_max = ax_ep.get_xlim()
            x_span = max(1e-9, x_max - x_min)
            for idx, row in enumerate(episodes.head(2).iter_rows(named=True)):
                descs = row.get("descriptions") or []
                snippet = str(descs[0]) if descs else "Episode"
                if len(snippet) > 30:
                    snippet = f"{snippet[:29].rstrip()}…"
                cnt_val = int(row["alert_count"])
                unit = "alert" if cnt_val == 1 else "alerts"
                label = f"{snippet} ({cnt_val:,} {unit})"
                ep_x = float(mdates.date2num(row["start_time"]))
                rel_x = (ep_x - x_min) / x_span
                on_right = rel_x > 0.55
                dx = -10 if on_right else 10
                ha = "right" if on_right else "left"
                dy = 14 if idx == 0 else -22
                ax_ep.annotate(
                    label,
                    xy=(row["start_time"], float(row["max_risk"])),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    ha=ha,
                    fontsize="x-small",
                    zorder=6,
                    bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "alpha": 0.92},
                    arrowprops={"arrowstyle": "->", "color": "0.35", "lw": 0.8},
                )

            ax_ep.set_ylim(0.0, 1.15)
            _format_concise_dates(ax_ep)
        ax_ep.legend(loc="lower left", fontsize="x-small", framealpha=0.9)

        if ax_bar is not None and escalation_breakdown is not None:
            triggers = escalation_breakdown["Trigger"].to_list()
            counts_bar = escalation_breakdown["Alerts"].to_numpy()
            shares = escalation_breakdown["Share of Test (%)"].to_numpy()
            y_pos = np.arange(len(triggers))
            colors = [
                "#d55e00"
                if "union" in t.lower()
                else ("0.68" if "suppressed" in t.lower() else "#0072b2")
                for t in triggers
            ]
            ax_bar.barh(y_pos, counts_bar, color=colors, alpha=0.85)
            ax_bar.set_yticks(y_pos, labels=triggers, fontsize="small")
            ax_bar.invert_yaxis()
            ax_bar.set_xlabel("Test Alerts")
            ax_bar.set_title("Escalation Breakdown")
            max_bar = float(np.max(counts_bar)) if counts_bar.size > 0 else 1.0
            ax_bar.set_xlim(0.0, max(1.0, max_bar * 1.38))
            for idx, (cnt, pct) in enumerate(zip(counts_bar, shares, strict=True)):
                ax_bar.text(
                    float(cnt) + max_bar * 0.02,
                    idx,
                    f"{int(cnt):,} ({float(pct):.1f}%)",
                    va="center",
                    fontsize="x-small",
                )

        fig.tight_layout()
    except Exception:
        plt.close(fig)
        raise
    return fig
