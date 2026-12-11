"""Shared axis, formatting, validation, and series-rendering primitives for plotting."""

import math
from collections.abc import Mapping, Sequence
from datetime import datetime, tzinfo
from typing import Any, Final
from zoneinfo import ZoneInfo

import matplotlib.dates as mdates
import matplotlib.patheffects as pe
import numpy as np
import polars as pl
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from numpy.typing import NDArray

from smart_network_sensor._validation import (
    is_missing,
    truncate_text,
    validate_positive_int,
)
from smart_network_sensor.anomalies import AnomalyWindow
from smart_network_sensor.plotting._theme import _pill_bbox, theme_colors, theme_palette

_NOISY_RULE_PREFIXES: Final[tuple[str, ...]] = (
    "BLEEDING-EDGE ",
    "COMMUNITY ",
    "ET CURRENT_EVENTS ",
    "ET TROJAN ",
    "ET MALWARE ",
    "ET EXPLOIT ",
    "ET POLICY ",
    "ET SCAN ",
    "ET DNS ",
    "ET WEB-MISC ",
    "ET ",
    "(http_inspect) ",
    "GPL ",
)


def _shorten_rule_label(label: str, *, max_len: int) -> str:
    """Shorten a rule or SID label, stripping vendor prefixes only when needed."""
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

    return truncate_text(f"{prefix}{body}", max_len)


def _format_date_span(start: datetime | None, end: datetime | None) -> str | None:
    """Format a compact human-readable horizon string for editorial footers."""
    if start is None or end is None:
        return None
    if start == end:
        return f"{start:%b %d, %Y %H:%M}"
    span_hours = (end - start).total_seconds() / 3600.0
    if span_hours <= 120.0:
        if start.date() == end.date():
            return f"{start:%b %d, %Y} · {start:%H:%M} \u2013 {end:%H:%M}"
        if start.year == end.year:
            return f"{start:%b %d, %H:%M} \u2013 {end:%b %d, %H:%M, %Y}"
        return f"{start:%b %d, %Y %H:%M} \u2013 {end:%b %d, %Y %H:%M}"
    if start.year == end.year:
        return f"{start:%b %d} \u2013 {end:%b %d, %Y}"
    return f"{start:%b %d, %Y} \u2013 {end:%b %d, %Y}"


def _series_date_span(x_series: pl.Series | None) -> str | None:
    if x_series is None or not isinstance(x_series.dtype, pl.Datetime):
        return None
    valid = x_series.drop_nulls()
    if valid.is_empty():
        return None
    lo = valid.min()
    hi = valid.max()
    if isinstance(lo, datetime) and isinstance(hi, datetime):
        return _format_date_span(lo, hi)
    return None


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


def _validate_anomaly_spans(
    anomalies: Mapping[str, Sequence[AnomalyWindow]],
    *,
    index_tz: tzinfo | None,
) -> list[tuple[float, float]]:
    index_is_aware = index_tz is not None
    spans: list[tuple[float, float]] = []
    for windows in anomalies.values():
        for window in windows:
            if is_missing(window.start) or is_missing(window.end):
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
    locator = mdates.AutoDateLocator(tz=tz, minticks=4, maxticks=9)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator, tz=tz, show_offset=False))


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


def _format_pvalue_tick(val: float, _pos: int) -> str:
    if not math.isfinite(val) or val <= 0.0:
        return ""
    if val >= 0.999999:
        return "1" if abs(val - 1.0) < 1e-6 else f"{val:g}"
    if val >= 1e-4:
        return f"{val:.6f}".rstrip("0").rstrip(".")
    exp = round(math.log10(val))
    return f"1e{exp}"


def _isolated_positive_mask(series: NDArray[np.float64]) -> NDArray[np.bool_]:
    """Identify positive samples whose immediate neighbors are non-positive or non-finite."""
    pos = np.isfinite(series) & (series > 0.0)
    if series.size == 0:
        return pos
    left_pos = np.concatenate(([False], pos[:-1]))
    right_pos = np.concatenate((pos[1:], [False]))
    return pos & ~left_pos & ~right_pos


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
    mask_non_positive: bool = False,
    shorten_legend_len: int = 40,
) -> list[Artist]:
    c = theme_colors()
    pal = theme_palette()
    x_vals = _prepare_x_axis(ax, x_series, values.shape[0])
    legend_handles: list[Artist] = []
    casing = [pe.Stroke(linewidth=2.5, foreground=c["canvas"], alpha=0.72), pe.Normal()]

    def _clean_y(arr: NDArray[np.float64]) -> NDArray[np.float64]:
        if not mask_non_positive:
            return arr
        return np.where(np.isfinite(arr) & (arr > 0.0), arr, np.nan)

    def _plot_isolated_stems(arr: NDArray[np.float64], color: str, zorder: int) -> None:
        if not mask_non_positive:
            return
        iso = _isolated_positive_mask(arr)
        if not bool(np.any(iso)):
            return
        x_arr = np.asarray(x_vals, dtype=object)
        iso_x = x_arr[iso]
        iso_y = arr[iso]
        ax.vlines(iso_x, 0.72, iso_y, color=color, linewidth=0.95, alpha=0.38, zorder=zorder - 0.3)
        ax.scatter(
            iso_x,
            iso_y,
            color=color,
            s=14,
            edgecolors=c["canvas"],
            linewidths=0.55,
            alpha=0.92,
            zorder=zorder + 0.2,
        )

    if highlight_top is not None and value_cols is not None and values.ndim == 2:
        validate_positive_int(highlight_top, "highlight_top")
        totals = np.nansum(np.where(np.isfinite(values), values, 0.0), axis=0)
        order = np.argsort(-totals, kind="mergesort")
        top_n = min(highlight_top, values.shape[1])
        top_indices = [int(i) for i in order[:top_n]]
        top_set = set(top_indices)
        fg_lw = 1.45 if values.shape[0] > 180 else 1.7

        for col_idx in range(values.shape[1]):
            if col_idx not in top_set:
                ax.plot(
                    x_vals,
                    _clean_y(values[:, col_idx]),
                    color=c["spine"],
                    alpha=0.24,
                    linewidth=0.60,
                    zorder=1,
                )
        for rank, col_idx in enumerate(top_indices):
            sid = value_cols[col_idx]
            raw_label = sid_labels.get(sid, f"SID {sid}") if sid_labels else f"SID {sid}"
            label = _shorten_rule_label(raw_label, max_len=shorten_legend_len)
            color = pal[rank % len(pal)]
            col_vals = values[:, col_idx]
            ax.plot(
                x_vals,
                _clean_y(col_vals),
                color=color,
                linewidth=fg_lw,
                alpha=0.92,
                solid_joinstyle="round",
                solid_capstyle="round",
                path_effects=casing,
                zorder=3 + rank * 0.05,
            )
            _plot_isolated_stems(col_vals, color, zorder=3)
            legend_handles.append(Line2D([0], [0], color=color, linewidth=2.1, label=label))
    elif values.ndim == 1:
        ax.plot(
            x_vals,
            _clean_y(values),
            color=series_color or c["primary"],
            linewidth=1.7,
            solid_joinstyle="round",
            solid_capstyle="round",
            zorder=3,
        )
        _plot_isolated_stems(values, series_color or c["primary"], zorder=3)
    else:
        for col_idx in range(values.shape[1]):
            color = series_color or pal[col_idx % len(pal)]
            col_vals = values[:, col_idx]
            ax.plot(
                x_vals,
                _clean_y(col_vals),
                color=color,
                linewidth=1.5,
                alpha=0.9,
                solid_joinstyle="round",
                solid_capstyle="round",
                zorder=3,
            )
            _plot_isolated_stems(col_vals, color, zorder=3)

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
    c = theme_colors()
    if split_dates:
        y_lo, y_hi = ax.get_ylim()
        if is_log and y_hi > 0.0:
            ax.set_ylim(max(y_lo, 0.72), y_hi * 2.15)
        elif y_hi > y_lo:
            ax.set_ylim(y_lo, y_lo + (y_hi - y_lo) * 1.14)

    if outage_spans:
        for start_ts, end_ts, caption in outage_spans:
            x0 = float(mdates.date2num(start_ts))
            x1 = float(mdates.date2num(end_ts))
            ax.axvspan(x0, x1, facecolor=c["track"], alpha=0.88, edgecolor="none", zorder=0)
            ax.axvspan(
                x0,
                x1,
                facecolor="none",
                edgecolor=c["spine"],
                hatch="////",
                linewidth=0.0,
                alpha=0.22,
                zorder=0.5,
            )
            for boundary in (x0, x1):
                ax.axvline(boundary, color=c["spine"], linestyle=":", linewidth=0.85, zorder=1)
            ax.text(
                0.5 * (x0 + x1),
                0.50,
                caption,
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="center",
                fontsize=8.1,
                fontweight="normal",
                style="italic",
                color=c["muted"],
                bbox=_pill_bbox(c, facecolor=c["canvas"], edgecolor=c["grid"]),
                zorder=4,
            )

    if split_dates:
        x_lo, x_hi = ax.get_xlim()
        ordered_splits = sorted(
            ((name, float(mdates.date2num(ts))) for name, ts in split_dates),
            key=lambda item: item[1],
        )
        # Whisper-quiet wash over the final held-out test horizon
        last_name, last_x = ordered_splits[-1]
        if "test" in last_name.lower() and last_x < x_hi:
            ax.axvspan(last_x, x_hi, facecolor=c["surface"], alpha=0.72, edgecolor="none", zorder=0)

        # Label the initial Train segment cleanly if room permits
        first_x = ordered_splits[0][1]
        if (first_x - x_lo) / max(1e-9, x_hi - x_lo) >= 0.14:
            ax.annotate(
                "Train",
                xy=(x_lo, 0.968),
                xycoords=ax.get_xaxis_transform(),
                xytext=(6, 0),
                textcoords="offset points",
                ha="left",
                va="top",
                fontsize=7.9,
                fontweight="bold",
                color=c["muted"],
                bbox=_pill_bbox(c, facecolor=c["surface"], edgecolor=c["grid"]),
                zorder=5,
            )

        for name, x_pos in ordered_splits:
            is_test = "test" in name.lower()
            line_color = c["ink"] if is_test else c["muted"]
            ax.axvline(
                x_pos,
                color=line_color,
                linestyle=(0, (3.5, 2.5)),
                linewidth=0.95,
                alpha=0.70 if is_test else 0.55,
                zorder=4,
            )
            ax.annotate(
                f"{name} →",
                xy=(x_pos, 0.968),
                xycoords=ax.get_xaxis_transform(),
                xytext=(5, 0),
                textcoords="offset points",
                ha="left",
                va="top",
                fontsize=7.9,
                fontweight="bold",
                color=c["ink"] if is_test else c["slate"],
                zorder=5,
                bbox=_pill_bbox(
                    c,
                    facecolor=c["canvas"] if is_test else c["surface"],
                    edgecolor=c["spine"] if is_test else c["grid"],
                ),
            )
