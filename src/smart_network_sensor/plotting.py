"""Matplotlib 3.11 editorial visualization helpers for NIDS alert analysis."""

import math
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, tzinfo
from typing import Any, Final
from zoneinfo import ZoneInfo

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from cycler import cycler
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator, PercentFormatter
from numpy.typing import NDArray

from smart_network_sensor.anomalies import AnomalyWindow, _is_missing, _validate_positive_int
from smart_network_sensor.conformal import ConformalResult
from smart_network_sensor.model import QuantileForecast, TrainingResult
from smart_network_sensor.timeseries import Frequency

PLOT_STYLE: Final[str] = "editorial"

THEME_COLORS: Final[dict[str, str]] = {
    "canvas": "#FFFFFF",
    "surface": "#F8FAFC",
    "track": "#F1F5F9",
    "grid": "#EEF2F6",
    "spine": "#CBD5E1",
    "muted": "#64748B",
    "slate": "#334155",
    "ink": "#0F172A",
    "primary": "#1D4ED8",
    "primary_mid": "#93C5FD",
    "primary_soft": "#DBEAFE",
    "teal": "#0F766E",
    "teal_soft": "#CCFBF1",
    "amber": "#B45309",
    "amber_soft": "#FEF3C7",
    "danger": "#DC2626",
    "danger_soft": "#FEE2E2",
    "danger_tint": "#FEF2F2",
    "indigo": "#4F46E5",
    "rose": "#BE123C",
    "neutral": "#94A3B8",
    "neutral_soft": "#CBD5E1",
}

SERIES_PALETTE: Final[tuple[str, ...]] = (
    THEME_COLORS["primary"],
    THEME_COLORS["teal"],
    THEME_COLORS["amber"],
    THEME_COLORS["indigo"],
    THEME_COLORS["rose"],
    "#0284C7",
    "#7C3AED",
    "#475569",
)

_PRIORITY_COLORS: Final[dict[str, str]] = {
    "1": THEME_COLORS["danger"],
    "2": THEME_COLORS["amber"],
    "3": THEME_COLORS["primary"],
    "4": THEME_COLORS["neutral"],
}

_NOISY_RULE_PREFIXES: Final[tuple[str, ...]] = (
    "BLEEDING-EDGE ",
    "ET CURRENT_EVENTS ",
    "ET TROJAN ",
    "ET MALWARE ",
    "ET EXPLOIT ",
    "ET POLICY ",
    "ET SCAN ",
    "ET DNS ",
    "(http_inspect) ",
    "GPL ",
)


def _shorten_rule_label(label: str, *, max_len: int) -> str:
    """Shorten a rule or SID label cleanly, stripping noisy vendor prefixes only if needed."""
    if len(label) <= max_len:
        return label

    prefix = ""
    body = label
    if label.startswith("SID ") and ": " in label:
        sid_part, body = label.split(": ", 1)
        prefix = f"{sid_part}: "

    for vendor_prefix in _NOISY_RULE_PREFIXES:
        if body.startswith(vendor_prefix):
            body = body.removeprefix(vendor_prefix)
            break

    candidate = f"{prefix}{body}"
    if len(candidate) <= max_len:
        return candidate
    if max_len <= 1:
        return candidate[:max_len]
    trimmed = candidate[: max_len - 1].rstrip(" .,:;-\u2013\u2014")
    if not trimmed:
        trimmed = candidate[: max_len - 1].rstrip()
    return f"{trimmed}…"


EDITORIAL_RC: Final[dict[str, Any]] = {
    "figure.facecolor": THEME_COLORS["canvas"],
    "axes.facecolor": THEME_COLORS["canvas"],
    "figure.dpi": 200,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.22,
    "figure.figsize": (11.2, 4.5),
    "font.family": ["sans-serif"],
    "font.sans-serif": [
        "SF Pro Text",
        "Inter",
        "IBM Plex Sans",
        "Helvetica Neue",
        "Arial",
        "DejaVu Sans",
    ],
    "text.color": THEME_COLORS["ink"],
    "axes.labelcolor": THEME_COLORS["slate"],
    "axes.titlecolor": THEME_COLORS["ink"],
    "axes.titlesize": 10.2,
    "axes.titleweight": "semibold",
    "axes.titlepad": 10,
    "axes.labelsize": 9.3,
    "axes.labelweight": "medium",
    "axes.labelpad": 8,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "xtick.color": THEME_COLORS["slate"],
    "ytick.color": THEME_COLORS["slate"],
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "xtick.minor.size": 0,
    "ytick.minor.size": 0,
    "xtick.major.pad": 6,
    "ytick.major.pad": 6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": THEME_COLORS["spine"],
    "axes.linewidth": 0.75,
    "axes.axisbelow": True,
    "axes.prop_cycle": cycler(color=list(SERIES_PALETTE)),
    "grid.color": THEME_COLORS["grid"],
    "grid.linewidth": 0.7,
    "grid.alpha": 1.0,
    "legend.frameon": False,
    "legend.fontsize": 8.6,
    "legend.title_fontsize": 8.6,
}


def apply_plot_style() -> None:
    """Apply the crisp modern editorial, colorblind-friendly Matplotlib theme."""
    plt.style.use(EDITORIAL_RC)


def style_ax(
    ax: Axes,
    *,
    grid_axis: str | None = "y",
    hide_left: bool = False,
    hide_bottom: bool = False,
) -> Axes:
    """Apply crisp editorial spine, canvas, tick, and whisper-light grid styling to an Axes."""
    ax.set_facecolor(THEME_COLORS["canvas"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(not hide_left)
    ax.spines["bottom"].set_visible(not hide_bottom)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(THEME_COLORS["spine"])
        ax.spines[side].set_linewidth(0.75)
    ax.tick_params(
        axis="both",
        which="both",
        length=0,
        colors=THEME_COLORS["slate"],
        labelsize=8.8,
        pad=6,
    )
    ax.xaxis.label.set_color(THEME_COLORS["slate"])
    ax.yaxis.label.set_color(THEME_COLORS["slate"])
    ax.set_axisbelow(True)
    ax.grid(False, which="both")
    if grid_axis in ("x", "y", "both"):
        ax.grid(
            axis=grid_axis,
            which="major",
            color=THEME_COLORS["grid"],
            linewidth=0.75,
            alpha=1.0,
        )
    return ax


def add_figure_header(
    fig: Figure,
    title: str,
    subtitle: str | None = None,
    *,
    legend_handles: Sequence[Artist] | None = None,
    legend_ncol: int | None = None,
    left: float = 0.012,
    extra_top_in: float = 0.0,
) -> None:
    """Reserve a uniform inch-scaled editorial header band (title, subtitle, optional legend)."""
    fig.patch.set_facecolor(THEME_COLORS["canvas"])
    _, fig_h = fig.get_size_inches()
    has_sub = bool(subtitle)
    handles = list(legend_handles) if legend_handles else []
    has_leg = bool(handles)
    resolved_ncol = legend_ncol if legend_ncol is not None else max(1, len(handles))
    legend_rows = math.ceil(len(handles) / resolved_ncol) if has_leg else 0

    header_in = (
        0.40
        + (0.26 if has_sub else 0.0)
        + (0.08 + 0.23 * legend_rows if has_leg else 0.0)
        + extra_top_in
    )
    body_top = max(0.50, 1.0 - header_in / fig_h)

    engine = fig.get_layout_engine()
    if isinstance(engine, ConstrainedLayoutEngine):
        engine.set(rect=(0.0, 0.0, 1.0, body_top))

    title_y = 1.0 - 0.04 / fig_h
    fig.text(
        left,
        title_y,
        title,
        ha="left",
        va="top",
        fontsize=13.0,
        fontweight="bold",
        color=THEME_COLORS["ink"],
    )

    cursor_y = title_y - 0.29 / fig_h
    if subtitle:
        fig.text(
            left,
            cursor_y,
            subtitle,
            ha="left",
            va="top",
            fontsize=9.2,
            fontweight="normal",
            color=THEME_COLORS["muted"],
        )
        cursor_y -= 0.24 / fig_h

    if has_leg:
        fig.legend(
            handles=handles,
            loc="upper left",
            bbox_to_anchor=(left - 0.004, cursor_y),
            ncol=resolved_ncol,
            frameon=False,
            handlelength=1.4,
            handletextpad=0.5,
            columnspacing=1.5,
            labelspacing=0.42,
            borderaxespad=0.0,
            fontsize=8.5,
        )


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


def _format_concise_dates(ax: Axes, *, tz: tzinfo | None = None) -> None:
    locator = mdates.AutoDateLocator(tz=tz, minticks=4, maxticks=8)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator, tz=tz))


def _format_count_tick(val: float, _pos: int) -> str:
    if not math.isfinite(val):
        return ""
    if val == 0.0:
        return "0"
    abs_val = abs(val)
    if abs_val >= 1.0 and abs(val - round(val)) < 1e-6:
        return f"{round(val):,}"
    if abs_val >= 10.0:
        return f"{val:,.0f}"
    if abs_val >= 1.0:
        return f"{val:g}"
    return f"{val:.2g}"


def _format_count_axis(ax: Axes) -> None:
    ax.yaxis.set_major_formatter(FuncFormatter(_format_count_tick))


def _plot_indexed_series(
    ax: Axes,
    x_series: pl.Series | None,
    values: NDArray[np.float64],
    *,
    value_cols: Sequence[str] | None = None,
    highlight_top: int | None = None,
    sid_labels: Mapping[str, str] | None = None,
    ylabel: str | None = None,
    series_color: str | None = None,
) -> list[Artist]:
    x_vals = _prepare_x_axis(ax, x_series, values.shape[0])
    legend_handles: list[Artist] = []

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
                    color=THEME_COLORS["spine"],
                    alpha=0.35,
                    linewidth=0.75,
                    zorder=1,
                )
        for rank, col_idx in enumerate(top_indices):
            sid = value_cols[col_idx]
            label = sid_labels.get(sid, f"SID {sid}") if sid_labels else f"SID {sid}"
            color = SERIES_PALETTE[rank % len(SERIES_PALETTE)]
            ax.plot(
                x_vals,
                values[:, col_idx],
                color=color,
                linewidth=1.7,
                alpha=0.95,
                zorder=3,
            )
            legend_handles.append(
                Line2D([0], [0], color=color, linewidth=2.0, label=label),
            )
    elif values.ndim == 1:
        ax.plot(
            x_vals,
            values,
            color=series_color or THEME_COLORS["primary"],
            linewidth=1.7,
            zorder=3,
        )
    else:
        for col_idx in range(values.shape[1]):
            color = series_color or SERIES_PALETTE[col_idx % len(SERIES_PALETTE)]
            ax.plot(
                x_vals,
                values[:, col_idx],
                color=color,
                linewidth=1.5,
                alpha=0.9,
                zorder=3,
            )

    if x_series is not None and isinstance(x_series.dtype, pl.Datetime):
        if x_series.drop_nulls().n_unique() >= 2:
            _format_concise_dates(ax, tz=_series_tzinfo(x_series))
    elif x_series is not None and x_series.name:
        ax.set_xlabel(x_series.name)

    if ylabel is not None:
        ax.set_ylabel(ylabel)

    return legend_handles


def _overlay_splits_and_outages(
    ax: Axes,
    *,
    split_dates: Sequence[tuple[str, datetime]] | None,
    outage_spans: Sequence[tuple[datetime, datetime, str]] | None,
    is_log: bool = False,
) -> None:
    if split_dates:
        y_lo, y_hi = ax.get_ylim()
        if is_log and y_hi > 0.0:
            ax.set_ylim(y_lo, y_hi * 3.0)
        elif y_hi > y_lo:
            ax.set_ylim(y_lo, y_lo + (y_hi - y_lo) * 1.15)

    if outage_spans:
        for start_ts, end_ts, caption in outage_spans:
            x0 = float(mdates.date2num(start_ts))
            x1 = float(mdates.date2num(end_ts))
            ax.axvspan(
                x0,
                x1,
                facecolor=THEME_COLORS["track"],
                alpha=0.92,
                edgecolor="none",
                zorder=0,
            )
            for boundary in (x0, x1):
                ax.axvline(
                    boundary,
                    color=THEME_COLORS["spine"],
                    linestyle=":",
                    linewidth=0.9,
                    zorder=1,
                )
            ax.text(
                0.5 * (x0 + x1),
                0.50,
                caption,
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="center",
                fontsize=8.4,
                fontweight="medium",
                style="italic",
                color=THEME_COLORS["muted"],
                zorder=4,
            )

    if split_dates:
        for name, ts in split_dates:
            x_pos = float(mdates.date2num(ts))
            ax.axvline(
                x_pos,
                color=THEME_COLORS["slate"],
                linestyle=(0, (4, 3)),
                linewidth=1.05,
                alpha=0.75,
                zorder=4,
            )
            ax.annotate(
                f"{name} →",
                xy=(x_pos, 0.97),
                xycoords=ax.get_xaxis_transform(),
                xytext=(5, 0),
                textcoords="offset points",
                ha="left",
                va="top",
                fontsize=8.4,
                fontweight="semibold",
                color=THEME_COLORS["slate"],
                zorder=5,
                bbox={
                    "boxstyle": "round,pad=0.14",
                    "facecolor": THEME_COLORS["canvas"],
                    "edgecolor": "none",
                    "alpha": 0.85,
                },
            )


def plot_sid_timeseries(
    df: pl.DataFrame,
    *,
    title: str,
    subtitle: str | None = None,
    log_scale: bool = True,
    figsize: tuple[float, float] = (11.6, 4.9),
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

    fig, ax = plt.subplots(figsize=validated_figsize, constrained_layout=True)
    try:
        handles = _plot_indexed_series(
            ax,
            x_series,
            values,
            value_cols=value_cols,
            highlight_top=highlight_top,
            sid_labels=sid_labels,
            ylabel=ylabel,
        )
        if log_scale:
            ax.set_yscale("log")
        _format_count_axis(ax)
        _overlay_splits_and_outages(
            ax,
            split_dates=split_dates,
            outage_spans=outage_spans,
            is_log=log_scale,
        )
        style_ax(ax, grid_axis="y", hide_left=True)

        resolved_subtitle = subtitle
        if resolved_subtitle is None:
            scale_txt = "Log scale" if log_scale else "Linear scale"
            if highlight_top is not None and values.ndim == 2:
                shown = min(highlight_top, values.shape[1])
                other = values.shape[1] - shown
                if other > 0:
                    resolved_subtitle = (
                        f"Top {shown} highest-volume signatures highlighted against "
                        f"{other} background SIDs · {scale_txt}"
                    )
                else:
                    resolved_subtitle = f"Top {shown} monitored signatures · {scale_txt}"
            else:
                n_cols = values.shape[1] if values.ndim == 2 else 1
                unit = "signature" if n_cols == 1 else "signatures"
                resolved_subtitle = f"{n_cols} monitored {unit} · {scale_txt}"

        legend_ncol = 2 if len(handles) >= 3 else max(1, len(handles))
        add_figure_header(
            fig,
            title,
            resolved_subtitle,
            legend_handles=handles or None,
            legend_ncol=legend_ncol,
        )
    except Exception:
        plt.close(fig)
        raise
    return fig


def plot_training_history(
    result: TrainingResult[Any],
    *,
    figsize: tuple[float, float] = (11.2, 4.4),
    mark_best: bool = False,
) -> Figure:
    """Plot model training (and optional validation) loss curves with best-epoch callout."""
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

    epochs = np.arange(1, len(train_losses) + 1, dtype=np.int64)

    fig, ax = plt.subplots(figsize=validated_figsize, constrained_layout=True)
    try:
        ax.plot(
            epochs,
            train_losses,
            color=THEME_COLORS["primary"],
            linewidth=2.0,
            zorder=3,
        )
        handles: list[Artist] = [
            Line2D([0], [0], color=THEME_COLORS["primary"], linewidth=2.2, label="Train loss"),
        ]
        if val_losses is not None:
            ax.plot(
                epochs,
                val_losses,
                color=THEME_COLORS["teal"],
                linewidth=2.2,
                zorder=4,
            )
            handles.append(
                Line2D(
                    [0], [0], color=THEME_COLORS["teal"], linewidth=2.2, label="Validation loss"
                ),
            )

        subtitle = f"Stopped at epoch {result.epochs_run} · Objective: {result.loss_name}"
        if mark_best:
            monitored = val_losses if val_losses is not None else train_losses
            best_idx = int(np.argmin(monitored))
            best_epoch = best_idx + 1
            best_val = float(monitored[best_idx])
            series_name = "val" if val_losses is not None else "train"
            subtitle = (
                f"Stopped at epoch {result.epochs_run} · "
                f"Best {series_name} checkpoint at epoch {best_epoch} "
                f"({result.loss_name} = {best_val:.4f})"
            )

            ax.axvline(
                best_epoch,
                color=THEME_COLORS["danger"],
                linestyle=(0, (4, 3)),
                linewidth=1.1,
                alpha=0.82,
                zorder=2,
            )
            ax.scatter(
                [best_epoch],
                [best_val],
                color=THEME_COLORS["danger"],
                s=64,
                edgecolors=THEME_COLORS["canvas"],
                linewidths=1.4,
                zorder=6,
            )

            y_lo, y_hi = ax.get_ylim()
            y_span = max(1e-9, y_hi - y_lo)
            ax.set_ylim(y_lo - 0.04 * y_span, y_hi + 0.12 * y_span)
            rel_x = (best_epoch - 1) / max(1, len(epochs) - 1)
            rel_y = (best_val - y_lo) / y_span
            dx = -14 if rel_x > 0.62 else 14
            ha = "right" if rel_x > 0.62 else "left"
            dy = -18 if rel_y > 0.72 else 16
            va = "top" if rel_y > 0.72 else "bottom"
            if val_losses is not None and dy > 0:
                other_val = float(train_losses[best_idx])
                if best_val < other_val <= best_val + 0.30 * y_span:
                    dy = 36
            ax.annotate(
                f"Best {series_name} · epoch {best_epoch}\n{best_val:.4f}",
                xy=(best_epoch, best_val),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                va=va,
                fontsize=8.3,
                fontweight="semibold",
                color=THEME_COLORS["danger"],
                zorder=7,
                bbox={
                    "boxstyle": "round,pad=0.14",
                    "facecolor": THEME_COLORS["canvas"],
                    "edgecolor": "none",
                    "alpha": 0.88,
                },
                arrowprops={
                    "arrowstyle": "-",
                    "color": THEME_COLORS["danger"],
                    "lw": 0.9,
                    "alpha": 0.75,
                },
            )

        ax.set_xlabel("Epoch")
        ax.set_ylabel(result.loss_name)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        style_ax(ax, grid_axis="y", hide_left=True)

        add_figure_header(
            fig,
            f"{result.model_name} Training Loss",
            subtitle,
            legend_handles=handles,
        )
    except Exception:
        plt.close(fig)
        raise
    return fig


def plot_prediction_error(
    actual: pl.DataFrame,
    predicted: pl.DataFrame,
    *,
    figsize: tuple[float, float] = (11.6, 4.6),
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

    fig, ax = plt.subplots(figsize=validated_figsize, constrained_layout=True)
    try:
        handles = _plot_indexed_series(
            ax,
            x_series,
            errors,
            value_cols=value_cols,
            highlight_top=highlight_top,
            sid_labels=sid_labels,
            ylabel=ylabel or "Absolute error",
        )
        if log_scale:
            ax.set_yscale("symlog", linthresh=1.0)
        _format_count_axis(ax)
        style_ax(ax, grid_axis="y", hide_left=True)

        scale_txt = "Symlog scale" if log_scale else "Linear scale"
        subtitle = f"Absolute forecast residuals |actual \u2212 predicted| · {scale_txt}"
        legend_ncol = 2 if len(handles) >= 3 else max(1, len(handles))
        add_figure_header(
            fig,
            "Prediction Error",
            subtitle,
            legend_handles=handles or None,
            legend_ncol=legend_ncol,
        )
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
    figsize: tuple[float, float] = (12.0, 6.8),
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
    fig, axes_raw = plt.subplots(
        nrows,
        ncols,
        figsize=validated_figsize,
        squeeze=False,
        constrained_layout=True,
    )
    engine = fig.get_layout_engine()
    if isinstance(engine, ConstrainedLayoutEngine):
        engine.set(h_pad=0.14, w_pad=0.10)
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
                color=THEME_COLORS["primary_mid"],
                alpha=0.38,
                linewidth=0,
                zorder=1,
            )
            if q_top_idx != q_mid_idx:
                ax.fill_between(
                    x_vals,
                    q_mid,
                    q_top,
                    color=THEME_COLORS["primary_soft"],
                    alpha=0.72,
                    linewidth=0,
                    zorder=1,
                )
            ax.plot(
                x_vals,
                q_top,
                color=THEME_COLORS["primary_mid"],
                linewidth=0.75,
                alpha=0.75,
                zorder=2,
            )
            ax.plot(
                x_vals,
                q50,
                color=THEME_COLORS["primary"],
                linestyle=(0, (4, 3)),
                linewidth=1.35,
                zorder=3,
            )
            ax.plot(
                x_vals,
                y_act,
                color=THEME_COLORS["ink"],
                linewidth=1.35,
                zorder=4,
            )

            exceed = np.isfinite(y_act) & np.isfinite(q_top) & (y_act > q_top)
            n_exceed = int(exceed.sum())
            if n_exceed > 0:
                x_arr = np.asarray(x_vals, dtype=object)
                ax.scatter(
                    x_arr[exceed],
                    y_act[exceed],
                    color=THEME_COLORS["danger"],
                    s=24,
                    edgecolors=THEME_COLORS["canvas"],
                    linewidths=0.75,
                    zorder=5,
                )

            if anomalies and sid in anomalies:
                for win in anomalies[sid]:
                    ax.axvspan(
                        float(mdates.date2num(win.start)),
                        float(mdates.date2num(win.end)),
                        color=THEME_COLORS["danger"],
                        alpha=0.11,
                        linewidth=0,
                        zorder=0,
                    )

            panel_title = sid_labels.get(sid, f"SID {sid}") if sid_labels else f"SID {sid}"
            panel_title = _shorten_rule_label(panel_title, max_len=46)
            ax.set_title(
                panel_title,
                loc="left",
                fontsize=9.5,
                fontweight="semibold",
                color=THEME_COLORS["slate"],
                pad=8,
            )

            finite_act = y_act[np.isfinite(y_act)]
            finite_top = q_top[np.isfinite(q_top)]
            act_max = float(np.max(finite_act)) if finite_act.size > 0 else 0.0
            top_max = float(np.max(finite_top)) if finite_top.size > 0 else 0.0
            top_p90 = float(np.percentile(finite_top, 90)) if finite_top.size > 0 else 0.0
            use_symlog = (top_max > max(act_max * 4.0, 20.0)) or (
                act_max >= 50.0 and act_max > max(top_p90 * 6.0, 25.0)
            )
            if use_symlog:
                ax.set_yscale("symlog", linthresh=1.0)
            _format_count_axis(ax)

            if n_exceed > 0:
                right_label = (
                    f"{n_exceed} > q{q_top_lvl} · symlog"
                    if use_symlog
                    else f"{n_exceed} > q{q_top_lvl}"
                )
                ax.set_title(
                    right_label,
                    loc="right",
                    fontsize=8.3,
                    fontweight="semibold",
                    color=THEME_COLORS["danger"],
                    pad=8,
                )
            elif use_symlog:
                ax.set_title(
                    "symlog",
                    loc="right",
                    fontsize=8.1,
                    fontweight="medium",
                    color=THEME_COLORS["muted"],
                    pad=8,
                )

            if ylabel is not None and panel_idx % ncols == 0:
                ax.set_ylabel(ylabel)
            if (
                x_series is not None
                and isinstance(x_series.dtype, pl.Datetime)
                and x_series.drop_nulls().n_unique() >= 2
            ):
                _format_concise_dates(ax, tz=_series_tzinfo(x_series))
            style_ax(ax, grid_axis="y", hide_left=True)

        for unused_idx in range(n_panels, len(axes_flat)):
            axes_flat[unused_idx].set_visible(False)

        handles: list[Artist] = [
            Line2D([0], [0], color=THEME_COLORS["ink"], linewidth=1.6, label="Actual count"),
            Line2D(
                [0],
                [0],
                color=THEME_COLORS["primary"],
                linestyle=(0, (4, 3)),
                linewidth=1.5,
                label="q50 forecast",
            ),
            Patch(
                facecolor=THEME_COLORS["primary_mid"],
                alpha=0.45,
                label=f"q50\u2013q{q_mid_lvl} band",
            ),
        ]
        if q_top_idx != q_mid_idx:
            handles.append(
                Patch(
                    facecolor=THEME_COLORS["primary_soft"],
                    edgecolor=THEME_COLORS["primary_mid"],
                    linewidth=0.7,
                    label=f"q{q_mid_lvl}\u2013q{q_top_lvl} band",
                )
            )
        handles.append(
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="None",
                markersize=5.6,
                markerfacecolor=THEME_COLORS["danger"],
                markeredgecolor=THEME_COLORS["canvas"],
                markeredgewidth=0.9,
                label=f"Actual > q{q_top_lvl}",
            )
        )

        unit = "signature" if n_panels == 1 else "signatures"
        add_figure_header(
            fig,
            "Probabilistic Quantile Forecasts vs. Actual Counts",
            f"Top {n_panels} exceedance {unit} · Shaded prediction intervals over test horizon",
            legend_handles=handles,
        )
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
    figsize: tuple[float, float] = (11.6, 4.9),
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

    fig, ax = plt.subplots(figsize=validated_figsize, constrained_layout=True)
    try:
        handles = _plot_indexed_series(
            ax,
            x_series,
            values,
            value_cols=value_cols,
            highlight_top=highlight_top,
            sid_labels=sid_labels,
            ylabel=ylabel,
        )
        if log_scale:
            ax.set_yscale("symlog", linthresh=1.0)
        _format_count_axis(ax)

        if global_p_values is not None and freq is not None:
            g_spans = _global_anomaly_spans(x_series, global_p_values, alpha, freq)
            for xmin, xmax in g_spans:
                ax.axvspan(
                    xmin,
                    xmax,
                    color=THEME_COLORS["danger"],
                    alpha=0.13,
                    linewidth=0,
                    zorder=0,
                )
                ax.axvspan(
                    xmin,
                    xmax,
                    ymin=0.968,
                    ymax=1.0,
                    color=THEME_COLORS["danger"],
                    alpha=0.78,
                    linewidth=0,
                    zorder=5,
                )
            handles.append(
                Patch(
                    facecolor=THEME_COLORS["danger_soft"],
                    edgecolor=THEME_COLORS["danger"],
                    linewidth=0.7,
                    label=f"Sensor-wide p ≤ {alpha:g}",
                )
            )
            win_unit = "window" if len(g_spans) == 1 else "windows"
            subtitle = (
                f"Shaded bands mark sensor-wide anomalies (p ≤ {alpha:g}) · "
                f"{len(g_spans)} {win_unit} detected"
            )
        else:
            for xmin, xmax in spans:
                ax.axvspan(
                    xmin,
                    xmax,
                    color=THEME_COLORS["danger"],
                    alpha=0.12,
                    linewidth=0,
                    zorder=0,
                )
            win_unit = "window" if len(spans) == 1 else "windows"
            subtitle = f"Shaded bands mark per-SID anomaly windows · {len(spans)} {win_unit}"

        style_ax(ax, grid_axis="y", hide_left=True)
        legend_ncol = 2 if len(handles) >= 3 else max(1, len(handles))
        add_figure_header(
            fig,
            "Anomaly Detection on NIDS Alerts",
            subtitle,
            legend_handles=handles or None,
            legend_ncol=legend_ncol,
        )
    except Exception:
        plt.close(fig)
        raise
    return fig


def plot_conformal_pvalues(
    result: ConformalResult,
    *,
    alpha: float = 0.02,
    figsize: tuple[float, float] = (11.4, 4.5),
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

    alpha_f = float(alpha)
    pvals = np.clip(
        np.asarray(result.global_p_values.cast(pl.Float64).to_numpy(), dtype=np.float64),
        1e-12,
        1.0,
    )
    n_flagged = int(np.sum(np.isfinite(pvals) & (pvals <= alpha_f)))

    fig, ax = plt.subplots(figsize=validated_figsize, constrained_layout=True)
    try:
        dates_s = result.sid_p_values["Date"]
        _plot_indexed_series(
            ax,
            dates_s,
            pvals,
            ylabel="Conformal p-value",
            series_color=THEME_COLORS["primary"],
        )
        ax.set_yscale("log")

        finite_p = pvals[np.isfinite(pvals)]
        min_p = float(np.min(finite_p)) if finite_p.size > 0 else alpha_f
        y_bottom = max(1e-13, min(min_p * 0.25, alpha_f * 0.05))
        y_top = 2.6
        ax.set_ylim(y_bottom, y_top)

        ax.axhspan(
            y_bottom,
            alpha_f,
            color=THEME_COLORS["danger_tint"],
            alpha=0.95,
            linewidth=0,
            zorder=0,
        )
        ax.axhline(
            alpha_f,
            color=THEME_COLORS["danger"],
            linestyle=(0, (4, 3)),
            linewidth=1.2,
            alpha=0.9,
            zorder=2,
        )
        ax.text(
            0.992,
            alpha_f * 1.45,
            f"\u03b1 = {alpha_f:g} threshold",
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="bottom",
            fontsize=8.3,
            fontweight="semibold",
            color=THEME_COLORS["danger"],
            zorder=5,
            bbox={
                "boxstyle": "round,pad=0.12",
                "facecolor": THEME_COLORS["canvas"],
                "edgecolor": "none",
                "alpha": 0.85,
            },
        )

        if annotate_top > 0:
            sid_cols = [col for col in result.sid_p_values.columns if col != "Date"]
            if sid_cols:
                p_mat = result.sid_p_values.select(sid_cols).to_numpy()
                s_mat = result.nonconformity_scores.select(sid_cols).to_numpy()
                dates_list = dates_s.to_list()
                min_sep = max(1, len(pvals) // 12)
                candidate_idx = [int(i) for i in np.argsort(pvals) if pvals[i] <= alpha_f]
                chosen: list[int] = []
                for idx in candidate_idx:
                    if all(abs(idx - prev) >= min_sep for prev in chosen):
                        chosen.append(idx)
                        if len(chosen) >= annotate_top:
                            break
                chosen.sort()

                x_lo, x_hi = ax.get_xlim()
                x_span = max(1e-9, x_hi - x_lo)
                log_lo = math.log10(y_bottom)
                log_alpha = math.log10(alpha_f)
                log_span = max(1e-9, log_alpha - log_lo)

                prev_rel_x: float | None = None
                for rank, idx in enumerate(chosen):
                    row_p = np.where(s_mat[idx] > 0.0, p_mat[idx], 1.0)
                    best_col = int(np.argmin(row_p))
                    sid = sid_cols[best_col]
                    desc = sid_labels.get(sid, f"SID {sid}") if sid_labels else f"SID {sid}"
                    desc = _shorten_rule_label(desc, max_len=38)

                    pt_x = float(mdates.date2num(dates_list[idx]))
                    pt_y = float(pvals[idx])
                    rel_x = (pt_x - x_lo) / x_span
                    rel_y = (math.log10(pt_y) - log_lo) / log_span

                    on_right = rel_x > 0.58
                    dx = -14 if on_right else 14
                    ha = "right" if on_right else "left"
                    # Stay cleanly inside the shaded rejection zone below alpha and stagger tiers
                    up_tiers = (16, 54, 24)
                    down_tiers = (-22, -52, -28)
                    if rel_y > 0.65:
                        dy = down_tiers[rank % len(down_tiers)]
                        va = "top"
                    else:
                        dy = up_tiers[rank % len(up_tiers)]
                        if prev_rel_x is not None and abs(rel_x - prev_rel_x) < 0.25 and rank == 2:
                            dy = 22
                        va = "bottom"
                    prev_rel_x = rel_x

                    ax.scatter(
                        [dates_list[idx]],
                        [pt_y],
                        color=THEME_COLORS["danger"],
                        s=46,
                        edgecolors=THEME_COLORS["canvas"],
                        linewidths=1.3,
                        zorder=6,
                    )
                    ax.annotate(
                        desc,
                        xy=(dates_list[idx], pt_y),
                        xytext=(dx, dy),
                        textcoords="offset points",
                        ha=ha,
                        va=va,
                        fontsize=8.0,
                        fontweight="medium",
                        color=THEME_COLORS["ink"],
                        zorder=7,
                        bbox={
                            "boxstyle": "round,pad=0.26",
                            "facecolor": THEME_COLORS["canvas"],
                            "edgecolor": THEME_COLORS["spine"],
                            "linewidth": 0.65,
                            "alpha": 0.94,
                        },
                        arrowprops={
                            "arrowstyle": "-",
                            "color": THEME_COLORS["muted"],
                            "lw": 0.85,
                        },
                    )

        style_ax(ax, grid_axis="y", hide_left=True)
        bucket_unit = "bucket" if len(pvals) == 1 else "buckets"
        add_figure_header(
            fig,
            "Calibrated Conformal Sensor p-Values",
            (
                f"Shaded rejection zone marks sensor-wide anomalies (p ≤ {alpha_f:g}) · "
                f"{n_flagged} of {len(pvals)} test {bucket_unit} flagged"
            ),
        )
    except Exception:
        plt.close(fig)
        raise
    return fig


def plot_episodes_overview(
    episodes: pl.DataFrame,
    *,
    risk_threshold: float = 0.52,
    escalation_breakdown: pl.DataFrame | None = None,
    test_window: tuple[datetime, datetime] | None = None,
    figsize: tuple[float, float] = (12.4, 4.9),
) -> Figure:
    """Plot correlated episode timeline vs. risk alongside optional escalation breakdown."""
    validated_figsize = _validate_figsize(figsize)
    if test_window is not None and test_window[1] <= test_window[0]:
        msg = f"test_window end must be after start, got {test_window!r}"
        raise ValueError(msg)
    has_breakdown = escalation_breakdown is not None and not escalation_breakdown.is_empty()

    if has_breakdown:
        fig, (ax_ep, ax_bar) = plt.subplots(
            1,
            2,
            figsize=validated_figsize,
            gridspec_kw={"width_ratios": [1.85, 1.0]},
            constrained_layout=True,
        )
        engine = fig.get_layout_engine()
        if isinstance(engine, ConstrainedLayoutEngine):
            engine.set(w_pad=0.14)
    else:
        fig, ax_ep = plt.subplots(figsize=validated_figsize, constrained_layout=True)
        ax_bar = None

    try:
        ax_ep.set_title(
            "Episode Timeline & Peak Risk",
            loc="left",
            fontsize=10.0,
            fontweight="semibold",
            color=THEME_COLORS["slate"],
            pad=8,
        )
        ax_ep.set_ylabel("Max alert risk")
        ax_ep.axhline(
            risk_threshold,
            color=THEME_COLORS["muted"],
            linestyle=(0, (4, 3)),
            linewidth=1.05,
            alpha=0.85,
            zorder=2,
        )

        legend_handles: list[Artist] = []
        if episodes.is_empty():
            ax_ep.text(
                0.5,
                0.5,
                "No correlated episodes in test horizon",
                transform=ax_ep.transAxes,
                ha="center",
                va="center",
                fontsize=9.3,
                color=THEME_COLORS["muted"],
            )
            ax_ep.set_ylim(0.0, 1.08)
            ax_ep.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
            subtitle = (
                f"No correlated episodes triggered in test horizon · "
                f"Risk threshold = {risk_threshold:.2f}"
            )
        else:
            n_eps = len(episodes)
            is_dense = n_eps > 300
            point_alpha = 0.22 if is_dense else (0.66 if n_eps > 80 else 0.86)
            edge_lw = 0.25 if is_dense else 0.85
            size_base = 10.0 if is_dense else 28.0
            size_scale = 12.0 if is_dense else 36.0

            prios = episodes["min_priority"].cast(pl.String).fill_null("4")
            if n_eps <= 60 and "end_time" in episodes.columns:
                for row in episodes.iter_rows(named=True):
                    st = row["start_time"]
                    et = row["end_time"]
                    if isinstance(st, datetime) and isinstance(et, datetime) and et > st:
                        p_key = str(row["min_priority"]) if row["min_priority"] is not None else "4"
                        ax_ep.plot(
                            [st, et],
                            [float(row["max_risk"]), float(row["max_risk"])],
                            color=_PRIORITY_COLORS.get(p_key, THEME_COLORS["neutral"]),
                            linewidth=3.4,
                            solid_capstyle="round",
                            alpha=0.35,
                            zorder=2,
                        )

            for prio in ("4", "3", "2", "1"):
                sub = episodes.filter(prios == prio)
                if sub.is_empty():
                    continue
                counts = sub["alert_count"].cast(pl.Float64).to_numpy()
                sizes = size_base + size_scale * np.log1p(counts)
                ax_ep.scatter(
                    sub["start_time"].to_list(),
                    sub["max_risk"].to_numpy(),
                    s=sizes,
                    color=_PRIORITY_COLORS[prio],
                    alpha=point_alpha,
                    edgecolors=THEME_COLORS["canvas"],
                    linewidths=edge_lw,
                    zorder=5 if prio == "1" else (4 if prio == "2" else 3),
                )

            if is_dense:
                top_eps = episodes.head(10)
                top_prios = top_eps["min_priority"].cast(pl.String).fill_null("4").to_list()
                top_counts = top_eps["alert_count"].cast(pl.Float64).to_numpy()
                top_sizes = 34.0 + 26.0 * np.log1p(top_counts)
                top_colors = [_PRIORITY_COLORS.get(p, THEME_COLORS["danger"]) for p in top_prios]
                ax_ep.scatter(
                    top_eps["start_time"].to_list(),
                    top_eps["max_risk"].to_numpy(),
                    s=top_sizes,
                    c=top_colors,
                    alpha=0.92,
                    edgecolors=THEME_COLORS["canvas"],
                    linewidths=1.1,
                    zorder=6,
                )

            for prio in ("1", "2", "3", "4"):
                cnt_p = int((prios == prio).sum())
                if cnt_p > 0:
                    legend_handles.append(
                        Line2D(
                            [0],
                            [0],
                            marker="o",
                            linestyle="None",
                            markersize=6.8,
                            markerfacecolor=_PRIORITY_COLORS[prio],
                            markeredgecolor=THEME_COLORS["canvas"],
                            markeredgewidth=1.0,
                            label=f"Min Priority {prio} ({cnt_p:,})",
                        )
                    )

            ax_ep.set_ylim(0.0, 1.24)
            ax_ep.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
            if test_window is not None:
                win_lo = float(mdates.date2num(test_window[0]))
                win_hi = float(mdates.date2num(test_window[1]))
                cur_lo, cur_hi = ax_ep.get_xlim()
                lo = min(cur_lo, win_lo)
                hi = max(cur_hi, win_hi)
                pad = max(1e-6, (hi - lo) * 0.03)
                ax_ep.set_xlim(lo - pad, hi + pad)
                _format_concise_dates(ax_ep, tz=_series_tzinfo(episodes["start_time"]))
            elif episodes["start_time"].drop_nulls().n_unique() >= 2:
                _format_concise_dates(ax_ep, tz=_series_tzinfo(episodes["start_time"]))

            # Direct threshold label neatly positioned near left edge with a subtle halo
            ax_ep.text(
                0.012,
                risk_threshold - 0.025,
                f"Risk threshold = {risk_threshold:.2f}",
                transform=ax_ep.get_yaxis_transform(),
                ha="left",
                va="top",
                fontsize=8.0,
                fontweight="medium",
                color=THEME_COLORS["muted"],
                zorder=6,
                bbox={
                    "boxstyle": "round,pad=0.14",
                    "facecolor": THEME_COLORS["canvas"],
                    "edgecolor": "none",
                    "alpha": 0.88,
                },
            )

            # Annotate top 2 highest-risk episodes in clean headroom without obscuring bubbles
            x_min, x_max = ax_ep.get_xlim()
            x_span = max(1e-9, x_max - x_min)
            headroom_ys = (1.16, 1.04)
            for idx, row in enumerate(episodes.head(2).iter_rows(named=True)):
                descs = row.get("descriptions") or []
                snippet = _shorten_rule_label(str(descs[0]) if descs else "Episode", max_len=34)
                cnt_val = int(row["alert_count"])
                unit = "alert" if cnt_val == 1 else "alerts"
                label = f"{snippet} ({cnt_val:,} {unit})"
                ep_x = float(mdates.date2num(row["start_time"]))
                ep_y = float(row["max_risk"])
                rel_x = (ep_x - x_min) / x_span
                on_right = rel_x > 0.52

                if ep_y >= 0.65:
                    target_y = headroom_ys[idx]
                    target_x = ep_x - 0.04 * x_span if on_right else ep_x + 0.04 * x_span
                    target_x = min(max(target_x, x_min + 0.02 * x_span), x_max - 0.02 * x_span)
                    ax_ep.annotate(
                        label,
                        xy=(ep_x, ep_y),
                        xytext=(target_x, target_y),
                        textcoords="data",
                        ha="right" if on_right else "left",
                        va="center",
                        fontsize=7.9,
                        fontweight="medium",
                        color=THEME_COLORS["ink"],
                        zorder=7,
                        bbox={
                            "boxstyle": "round,pad=0.24",
                            "facecolor": THEME_COLORS["canvas"],
                            "edgecolor": THEME_COLORS["spine"],
                            "linewidth": 0.65,
                            "alpha": 0.94,
                        },
                        arrowprops={
                            "arrowstyle": "-",
                            "color": THEME_COLORS["muted"],
                            "lw": 0.85,
                        },
                    )
                else:
                    dx = -12 if on_right else 12
                    dy = 16 if ep_y < 0.4 else -18
                    ax_ep.annotate(
                        label,
                        xy=(row["start_time"], ep_y),
                        xytext=(dx, dy),
                        textcoords="offset points",
                        ha="right" if on_right else "left",
                        va="bottom" if dy > 0 else "top",
                        fontsize=7.9,
                        fontweight="medium",
                        color=THEME_COLORS["ink"],
                        zorder=7,
                        bbox={
                            "boxstyle": "round,pad=0.24",
                            "facecolor": THEME_COLORS["canvas"],
                            "edgecolor": THEME_COLORS["spine"],
                            "linewidth": 0.65,
                            "alpha": 0.94,
                        },
                        arrowprops={
                            "arrowstyle": "-",
                            "color": THEME_COLORS["muted"],
                            "lw": 0.85,
                        },
                    )

            ep_unit = "episode" if n_eps == 1 else "episodes"
            subtitle = (
                f"{n_eps:,} correlated {ep_unit} · Bubble size scales with log(alert count) · "
                f"Dashed line marks risk threshold ({risk_threshold:.2f})"
            )

        style_ax(ax_ep, grid_axis="y", hide_left=True)

        if ax_bar is not None and escalation_breakdown is not None:
            triggers = escalation_breakdown["Trigger"].to_list()
            counts_bar = escalation_breakdown["Alerts"].to_numpy()
            shares = escalation_breakdown["Share of Test (%)"].to_numpy() / 100.0

            # Visually separate overlapping component triggers from the Escalated/Suppressed total
            y_positions: list[float] = []
            sep_y: float | None = None
            cursor = 0.0
            for idx, trig in enumerate(triggers):
                lower = trig.lower()
                if (
                    sep_y is None
                    and idx > 0
                    and ("union" in lower or "suppressed" in lower)
                    and not any(
                        "union" in prev.lower() or "suppressed" in prev.lower()
                        for prev in triggers[:idx]
                    )
                ):
                    sep_y = cursor - 0.15
                    cursor += 0.42
                y_positions.append(cursor)
                cursor += 1.0
            y_arr = np.asarray(y_positions, dtype=np.float64)

            colors = [
                THEME_COLORS["danger"]
                if "union" in t.lower()
                else (
                    THEME_COLORS["neutral"]
                    if "suppressed" in t.lower()
                    else THEME_COLORS["primary"]
                )
                for t in triggers
            ]
            bar_h = 0.56
            ax_bar.barh(
                y_arr,
                np.ones_like(shares),
                height=bar_h,
                color=THEME_COLORS["track"],
                linewidth=0,
                zorder=1,
            )
            ax_bar.barh(
                y_arr,
                np.clip(shares, 0.0, 1.0),
                height=bar_h,
                color=colors,
                linewidth=0,
                zorder=2,
            )
            if sep_y is not None:
                ax_bar.axhline(
                    sep_y,
                    color=THEME_COLORS["spine"],
                    linestyle=":",
                    linewidth=0.85,
                    zorder=2,
                )

            for y_val, cnt, share, trig in zip(y_arr, counts_bar, shares, triggers, strict=True):
                label_txt = f"{int(cnt):,} ({share * 100.0:.1f}%)"
                is_total = "union" in trig.lower()
                if share >= 0.56:
                    ax_bar.text(
                        min(float(share), 1.0) - 0.025,
                        float(y_val),
                        label_txt,
                        ha="right",
                        va="center",
                        fontsize=8.1,
                        fontweight="semibold",
                        color=THEME_COLORS["canvas"],
                        zorder=4,
                    )
                else:
                    ax_bar.text(
                        float(share) + 0.025,
                        float(y_val),
                        label_txt,
                        ha="left",
                        va="center",
                        fontsize=8.1,
                        fontweight="semibold" if is_total else "medium",
                        color=THEME_COLORS["danger"] if is_total else THEME_COLORS["slate"],
                        zorder=4,
                    )

            ax_bar.set_yticks(y_arr)
            ax_bar.set_yticklabels(triggers, color=THEME_COLORS["ink"])
            ax_bar.set_ylim(float(y_arr[-1]) + 0.55, -0.55)
            ax_bar.set_xlim(0.0, 1.02)
            ax_bar.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
            ax_bar.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
            ax_bar.set_xlabel("Share of test alerts")
            ax_bar.set_title(
                "Escalation Breakdown",
                loc="left",
                fontsize=10.0,
                fontweight="semibold",
                color=THEME_COLORS["slate"],
                pad=8,
            )
            style_ax(ax_bar, grid_axis="x", hide_left=True, hide_bottom=True)

        header_title = (
            "Correlated Attack Episodes & Escalation Breakdown"
            if has_breakdown
            else "Correlated Attack Episodes"
        )
        add_figure_header(
            fig,
            header_title,
            subtitle,
            legend_handles=legend_handles or None,
        )
    except Exception:
        plt.close(fig)
        raise
    return fig


def plot_forecast_benchmark(
    forecast_bench: pl.DataFrame,
    *,
    figsize: tuple[float, float] = (12.0, 4.7),
) -> Figure:
    """Plot cross-capture leak-free test RMSE benchmark comparing models and baselines."""
    validated_figsize = _validate_figsize(figsize)
    required = {
        "Capture",
        "Freq",
        "Quantile RMSE",
        "Persistence RMSE",
        "Train Median RMSE",
        "LSTM RMSE",
    }
    missing = required - set(forecast_bench.columns)
    if forecast_bench.is_empty() or missing:
        msg = (
            f"forecast_bench must be non-empty with columns {sorted(required)}, "
            f"missing {sorted(missing)}"
        )
        raise ValueError(msg)

    n_captures = len(forecast_bench)
    fig, axes_raw = plt.subplots(
        1,
        n_captures,
        figsize=validated_figsize,
        squeeze=False,
        constrained_layout=True,
    )
    engine = fig.get_layout_engine()
    if isinstance(engine, ConstrainedLayoutEngine):
        engine.set(w_pad=0.12)
    axes_flat = axes_raw.ravel()

    model_cols = ["Quantile RMSE", "Persistence RMSE", "Train Median RMSE", "LSTM RMSE"]
    short_labels = [
        "Quantile\n(v0.3)",
        "Persistence\ny(t\u22121)",
        "Train\nMedian",
        "LSTM\n(legacy)",
    ]
    bar_colors = [
        THEME_COLORS["teal"],
        THEME_COLORS["neutral"],
        THEME_COLORS["neutral_soft"],
        THEME_COLORS["amber"],
    ]
    freq_names = {"h": "Hourly", "D": "Daily", "d": "Daily"}

    try:
        x_pos = np.arange(len(model_cols), dtype=np.float64)
        for idx, (ax, row) in enumerate(
            zip(axes_flat, forecast_bench.iter_rows(named=True), strict=True)
        ):
            vals = [float(row[col]) for col in model_cols]
            q_rmse, pers_rmse = vals[0], vals[1]
            skill_pct = 100.0 * (1.0 - q_rmse / pers_rmse) if pers_rmse > 0.0 else 0.0

            ax.bar(
                x_pos,
                vals,
                width=0.56,
                color=bar_colors,
                linewidth=0,
                zorder=3,
            )

            top_y = max(max(vals) * 1.20, 1e-6)
            ax.set_ylim(0.0, top_y)
            for bar_i, val in enumerate(vals):
                is_winner = bar_i == 0
                ax.text(
                    float(x_pos[bar_i]),
                    val + top_y * 0.025,
                    f"{val:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=8.6,
                    fontweight="bold" if is_winner else "medium",
                    color=THEME_COLORS["teal"] if is_winner else THEME_COLORS["slate"],
                    zorder=5,
                )

            freq_str = freq_names.get(str(row["Freq"]), str(row["Freq"]))
            ax.set_title(
                f"{row['Capture']} · {freq_str}",
                loc="left",
                fontsize=9.8,
                fontweight="semibold",
                color=THEME_COLORS["slate"],
                pad=8,
            )
            ax.set_title(
                f"{skill_pct:+.1f}% vs. y(t\u22121)",
                loc="right",
                fontsize=8.3,
                fontweight="semibold",
                color=THEME_COLORS["teal"] if skill_pct >= 0.0 else THEME_COLORS["amber"],
                pad=8,
            )
            ax.set_xticks(x_pos)
            ax.set_xticklabels(short_labels)
            if idx == 0:
                ax.set_ylabel("Test RMSE (per-SID avg)")
            style_ax(ax, grid_axis="y", hide_left=True)

        handles: list[Artist] = [
            Patch(facecolor=THEME_COLORS["teal"], label="QuantileForecaster (v0.3)"),
            Patch(facecolor=THEME_COLORS["neutral"], label="Persistence y(t\u22121)"),
            Patch(facecolor=THEME_COLORS["neutral_soft"], label="Train Median"),
            Patch(facecolor=THEME_COLORS["amber"], label="LSTMForecaster (legacy)"),
        ]
        add_figure_header(
            fig,
            "Huber-Quantile Forecaster Outperforms Baselines & Legacy LSTM",
            "Leak-free test RMSE across public NIDS captures (lower is better)",
            legend_handles=handles,
        )
    except Exception:
        plt.close(fig)
        raise
    return fig
