"""Matplotlib visualization helpers for NIDS alert analysis."""

import math
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime, timedelta, tzinfo
from typing import Any, Final, Literal, cast
from zoneinfo import ZoneInfo

import matplotlib.dates as mdates
import matplotlib.font_manager as fm
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from cycler import cycler
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FuncFormatter, MaxNLocator, PercentFormatter
from numpy.typing import NDArray

from smart_network_sensor._validation import (
    Frequency,
    is_missing,
    truncate_text,
    validate_non_negative_int,
    validate_positive_int,
    validate_probability,
)
from smart_network_sensor.anomalies import AnomalyWindow
from smart_network_sensor.conformal import ConformalResult
from smart_network_sensor.model import QuantileForecast, TrainingResult

type ThemeName = Literal["light", "dark"]

THEME_COLORS: Final[dict[str, str]] = {
    "canvas": "#FFFFFF",
    "surface": "#F8F7F4",
    "track": "#F1EFEA",
    "grid": "#EAE7E0",
    "spine": "#CBC6BC",
    "muted": "#6E6A63",
    "slate": "#3D3A35",
    "ink": "#151513",
    "primary": "#1D5FD6",
    "primary_mid": "#8BB5F8",
    "primary_soft": "#E4EEFD",
    "teal": "#0E8A72",
    "highlight": "#EBF8F4",
    "amber": "#E07A16",
    "amber_soft": "#FEF3C7",
    "danger": "#D63E23",
    "danger_soft": "#FCE4DF",
    "danger_tint": "#FEF5F3",
    "indigo": "#38A3D9",
    "rose": "#B83280",
    "neutral": "#918C84",
    "neutral_soft": "#D4CFC7",
}

DARK_THEME_COLORS: Final[dict[str, str]] = {
    "canvas": "#0D1117",
    "surface": "#151A22",
    "track": "#1C222B",
    "grid": "#222933",
    "spine": "#3A424E",
    "muted": "#939AA4",
    "slate": "#C8CFD8",
    "ink": "#F2F0EB",
    "primary": "#58A6FF",
    "primary_mid": "#3B82F6",
    "primary_soft": "#1B2E4B",
    "teal": "#2DD4BF",
    "highlight": "#122B28",
    "amber": "#F59E0B",
    "amber_soft": "#3B280D",
    "danger": "#F06246",
    "danger_soft": "#3D1D18",
    "danger_tint": "#221414",
    "indigo": "#38BDF8",
    "rose": "#F472B6",
    "neutral": "#76808D",
    "neutral_soft": "#3A424E",
}

# CVD-verified qualitative palette (vermilion danger reserved strictly for anomalies/P1).
SERIES_PALETTE: Final[tuple[str, ...]] = (
    THEME_COLORS["primary"],
    THEME_COLORS["teal"],
    THEME_COLORS["amber"],
    THEME_COLORS["indigo"],
    THEME_COLORS["slate"],
    "#7C3AED",
    THEME_COLORS["rose"],
    "#78716C",
)

_DARK_SERIES_PALETTE: Final[tuple[str, ...]] = (
    DARK_THEME_COLORS["primary"],
    DARK_THEME_COLORS["teal"],
    DARK_THEME_COLORS["amber"],
    DARK_THEME_COLORS["indigo"],
    "#D6D3CD",
    "#A78BFA",
    DARK_THEME_COLORS["rose"],
    "#94A3B8",
)

_PRIORITY_SHAPES: Final[dict[str, tuple[str, float]]] = {
    "1": ("o", 1.00),
    "2": ("D", 0.72),
    "3": ("s", 0.78),
    "4": ("o", 0.85),
}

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

_PREFERRED_SANS_FONTS: Final[tuple[str, ...]] = (
    "Inter",
    "IBM Plex Sans",
    "Helvetica Neue",
    "Arial",
    "Liberation Sans",
    "DejaVu Sans",
)

_ACTIVE_THEME: ThemeName = "light"


def _resolve_font_stack() -> list[str]:
    """Build an installed sans-serif fallback stack with zero missing-glyph warnings."""
    installed = {font.name for font in fm.fontManager.ttflist}
    stack = [name for name in _PREFERRED_SANS_FONTS if name in installed]
    if "DejaVu Sans" not in stack:
        stack.append("DejaVu Sans")
    return stack


_FONT_STACK: Final[list[str]] = _resolve_font_stack()


def _colors(theme: ThemeName | None = None) -> dict[str, str]:
    resolved = _ACTIVE_THEME if theme is None else theme
    return DARK_THEME_COLORS if resolved == "dark" else THEME_COLORS


def _palette(theme: ThemeName | None = None) -> tuple[str, ...]:
    resolved = _ACTIVE_THEME if theme is None else theme
    return _DARK_SERIES_PALETTE if resolved == "dark" else SERIES_PALETTE


def _priority_color(prio: str, colors: Mapping[str, str]) -> str:
    mapping = {
        "1": colors["danger"],
        "2": colors["amber"],
        "3": colors["primary"],
        "4": colors["neutral"],
    }
    return mapping.get(prio, colors["neutral"])


def _halo_bbox(colors: Mapping[str, str]) -> dict[str, Any]:
    return {
        "boxstyle": "round,pad=0.16",
        "facecolor": colors["canvas"],
        "edgecolor": "none",
        "alpha": 0.90,
    }


def _callout_bbox(
    colors: Mapping[str, str],
    *,
    edge_color: str | None = None,
) -> dict[str, Any]:
    return {
        "boxstyle": "round,pad=0.28",
        "facecolor": colors["canvas"],
        "edgecolor": edge_color or colors["spine"],
        "linewidth": 0.75,
        "alpha": 0.96,
    }


def _pill_bbox(
    colors: Mapping[str, str],
    *,
    facecolor: str | None = None,
    edgecolor: str | None = None,
) -> dict[str, Any]:
    return {
        "boxstyle": "round,pad=0.22",
        "facecolor": facecolor or colors["surface"],
        "edgecolor": edgecolor or colors["grid"],
        "linewidth": 0.65,
        "alpha": 0.96,
    }


def _build_plot_rc(theme: ThemeName = "light") -> dict[str, Any]:
    c = _colors(theme)
    pal = _palette(theme)
    return {
        "figure.facecolor": c["canvas"],
        "axes.facecolor": c["canvas"],
        "figure.dpi": 240,
        "savefig.dpi": 240,
        "savefig.facecolor": c["canvas"],
        "savefig.edgecolor": c["canvas"],
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.22,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "figure.figsize": (11.2, 4.5),
        "font.family": list(_FONT_STACK),
        "font.sans-serif": list(_FONT_STACK),
        "mathtext.fontset": "dejavusans",
        "mathtext.default": "regular",
        "text.color": c["ink"],
        "axes.labelcolor": c["slate"],
        "axes.titlecolor": c["ink"],
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.titlepad": 9,
        "axes.labelsize": 8.9,
        "axes.labelweight": "normal",
        "axes.labelpad": 8,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "xtick.color": c["slate"],
        "ytick.color": c["slate"],
        "xtick.major.size": 3.5,
        "xtick.major.width": 0.65,
        "ytick.major.size": 0,
        "xtick.minor.size": 0,
        "ytick.minor.size": 0,
        "xtick.major.pad": 5,
        "ytick.major.pad": 6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": c["spine"],
        "axes.linewidth": 0.72,
        "axes.axisbelow": True,
        "axes.prop_cycle": cycler(color=list(pal)),
        "grid.color": c["grid"],
        "grid.linewidth": 0.65,
        "grid.alpha": 1.0,
        "legend.frameon": False,
        "legend.fontsize": 8.3,
        "legend.title_fontsize": 8.3,
    }


PLOT_RC: Final[dict[str, Any]] = _build_plot_rc("light")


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


def apply_plot_style(theme: ThemeName = "light") -> None:
    """Apply the project Matplotlib style configuration for ``'light'`` or ``'dark'``."""
    global _ACTIVE_THEME
    if theme not in ("light", "dark"):
        msg = f"theme must be 'light' or 'dark', got {theme!r}"
        raise ValueError(msg)
    _ACTIVE_THEME = theme
    plt.style.use(_build_plot_rc(theme))


@contextmanager
def plot_theme(theme: ThemeName) -> Generator[None]:
    """Temporarily render figures using the specified ``'light'`` or ``'dark'`` theme."""
    global _ACTIVE_THEME
    if theme not in ("light", "dark"):
        msg = f"theme must be 'light' or 'dark', got {theme!r}"
        raise ValueError(msg)
    previous = _ACTIVE_THEME
    _ACTIVE_THEME = theme
    try:
        with plt.rc_context(cast(Any, _build_plot_rc(theme))):
            yield
    finally:
        _ACTIVE_THEME = previous


def style_ax(
    ax: Axes,
    *,
    grid_axis: str | None = "y",
    hide_left: bool = False,
    hide_bottom: bool = False,
) -> Axes:
    """Apply modern technical spine, micro-tick, and hairline grid styling to an Axes."""
    c = _colors()
    ax.set_facecolor(c["canvas"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(not hide_left)
    ax.spines["bottom"].set_visible(not hide_bottom)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(c["spine"])
        ax.spines[side].set_linewidth(0.72)
    ax.tick_params(
        axis="x",
        which="major",
        length=0 if hide_bottom else 3.5,
        width=0.65,
        color=c["spine"],
        labelcolor=c["slate"],
        labelsize=8.4,
        pad=5,
    )
    ax.tick_params(
        axis="y",
        which="major",
        length=0,
        labelcolor=c["slate"],
        labelsize=8.4,
        pad=6,
    )
    ax.tick_params(axis="both", which="minor", length=0)
    ax.xaxis.label.set_color(c["muted"])
    ax.yaxis.label.set_color(c["muted"])
    ax.xaxis.label.set_fontsize(8.6)
    ax.yaxis.label.set_fontsize(8.6)
    ax.set_axisbelow(True)
    ax.grid(False, which="both")
    if grid_axis in ("x", "y", "both"):
        ax.grid(
            axis=grid_axis,
            which="major",
            color=c["grid"],
            linewidth=0.65,
            alpha=1.0,
        )
    return ax


def add_figure_header(
    fig: Figure,
    title: str,
    subtitle: str | None = None,
    *,
    kicker: str | None = None,
    legend_handles: Sequence[Artist] | None = None,
    legend_ncol: int | None = None,
    footer: str | None = None,
    left: float = 0.012,
    extra_top_in: float = 0.0,
) -> None:
    """Reserve a uniform inch-scaled header band with optional kicker, legend, and footer."""
    c = _colors()
    fig.patch.set_facecolor(c["canvas"])
    fig_w, fig_h = fig.get_size_inches()
    handles = list(legend_handles) if legend_handles else []
    has_leg = bool(handles)
    resolved_ncol = legend_ncol if legend_ncol is not None else max(1, len(handles))
    legend_rows = math.ceil(len(handles) / resolved_ncol) if has_leg else 0

    kicker_in = 0.22 if kicker else 0.0
    header_in = (
        0.52
        + kicker_in
        + (0.26 if subtitle else 0.0)
        + (0.12 + 0.24 * legend_rows if has_leg else 0.0)
        + extra_top_in
    )
    footer_in = 0.24 if footer else 0.0
    body_bottom = min(0.18, footer_in / fig_h)
    body_top = max(0.50, 1.0 - header_in / fig_h)

    engine = fig.get_layout_engine()
    if isinstance(engine, ConstrainedLayoutEngine):
        engine.set(rect=(0.0, body_bottom, 1.0, body_top))

    cursor_y = 1.0 - 0.035 / fig_h

    if kicker:
        # Crisp vermilion micro-bar echoing the project banner, paired with tracked uppercase kicker
        bar_w = 0.16 / fig_w
        bar_h = 0.022 / fig_h
        fig.patches.append(
            Rectangle(
                (left, cursor_y - 0.078 / fig_h),
                bar_w,
                bar_h,
                transform=fig.transFigure,
                facecolor=c["danger"],
                edgecolor="none",
                zorder=5,
            )
        )
        fig.text(
            left + bar_w + 0.065 / fig_w,
            cursor_y,
            kicker.upper(),
            ha="left",
            va="top",
            fontsize=7.3,
            fontweight="bold",
            color=c["muted"],
        )
        cursor_y -= kicker_in / fig_h

    fig.text(
        left,
        cursor_y,
        title,
        ha="left",
        va="top",
        fontsize=12.8,
        fontweight="bold",
        color=c["ink"],
    )
    cursor_y -= 0.285 / fig_h

    if subtitle:
        fig.text(
            left,
            cursor_y,
            subtitle,
            ha="left",
            va="top",
            fontsize=8.9,
            fontweight="normal",
            color=c["muted"],
        )
        cursor_y -= 0.23 / fig_h

    if has_leg:
        fig.legend(
            handles=handles,
            loc="upper left",
            bbox_to_anchor=(left - 0.004, cursor_y),
            ncol=resolved_ncol,
            frameon=False,
            handlelength=1.45,
            handletextpad=0.5,
            columnspacing=1.55,
            labelspacing=0.42,
            borderaxespad=0.0,
            fontsize=8.3,
            labelcolor=c["slate"],
        )

    if footer:
        fig.text(
            left,
            0.014,
            footer,
            ha="left",
            va="bottom",
            fontsize=7.6,
            color=c["muted"],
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
    c = _colors()
    pal = _palette()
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
    c = _colors()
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


def plot_sid_timeseries(
    df: pl.DataFrame,
    *,
    title: str,
    subtitle: str | None = None,
    log_scale: bool = True,
    figsize: tuple[float, float] = (11.6, 5.0),
    ylabel: str | None = None,
    highlight_top: int | None = None,
    sid_labels: Mapping[str, str] | None = None,
    split_dates: Sequence[tuple[str, datetime]] | None = None,
    outage_spans: Sequence[tuple[datetime, datetime, str]] | None = None,
    footer: str | None = None,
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
            mask_non_positive=log_scale,
        )
        if log_scale:
            ax.set_yscale("log")
            y_lo, y_hi = ax.get_ylim()
            ax.set_ylim(max(min(y_lo, 0.72), 0.72), max(y_hi * 1.15, 1.5))
        _format_count_axis(ax)
        _overlay_splits_and_outages(
            ax, split_dates=split_dates, outage_spans=outage_spans, is_log=log_scale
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

        span_str = _series_date_span(x_series)
        resolved_footer = (
            footer if footer is not None else (f"Span: {span_str}" if span_str else None)
        )
        legend_ncol = 2 if len(handles) >= 3 else max(1, len(handles))
        add_figure_header(
            fig,
            title,
            resolved_subtitle,
            kicker="Telemetry",
            legend_handles=handles or None,
            legend_ncol=legend_ncol,
            footer=resolved_footer,
        )
    except Exception:
        plt.close(fig)
        raise
    return fig


def plot_training_history(
    result: TrainingResult[Any],
    *,
    figsize: tuple[float, float] = (11.2, 4.5),
    mark_best: bool = False,
) -> Figure:
    """Plot model training (and optional validation) loss curves with best-epoch callout."""
    c = _colors()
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
            color=c["primary"],
            linewidth=1.9,
            solid_joinstyle="round",
            solid_capstyle="round",
            zorder=3,
        )
        handles: list[Artist] = [
            Line2D([0], [0], color=c["primary"], linewidth=2.1, label="Train loss"),
        ]
        if val_losses is not None:
            ax.fill_between(
                epochs,
                train_losses,
                val_losses,
                color=c["teal"],
                alpha=0.055,
                linewidth=0.0,
                zorder=1,
            )
            ax.plot(
                epochs,
                val_losses,
                color=c["teal"],
                linewidth=2.15,
                solid_joinstyle="round",
                solid_capstyle="round",
                zorder=4,
            )
            handles.append(
                Line2D([0], [0], color=c["teal"], linewidth=2.15, label="Validation loss")
            )

        y_lo, y_hi = ax.get_ylim()
        y_span = max(1e-9, y_hi - y_lo)
        ax.set_ylim(y_lo - 0.05 * y_span, y_hi + 0.14 * y_span)
        y_lo_adj, y_hi_adj = ax.get_ylim()
        y_span_adj = max(1e-9, y_hi_adj - y_lo_adj)

        # Direct endpoint readouts on the right margin for instant quantitative scanning
        n_ep = len(epochs)
        if n_ep >= 2:
            x_pad = max(1.0, n_ep * 0.085)
            ax.set_xlim(1.0 - max(0.5, n_ep * 0.015), n_ep + x_pad)
            end_train = float(train_losses[-1])
            ax.scatter([n_ep], [end_train], color=c["primary"], s=18, zorder=5)
            train_dy = 0.0
            val_dy = 0.0
            if val_losses is not None:
                end_val = float(val_losses[-1])
                ax.scatter([n_ep], [end_val], color=c["teal"], s=20, zorder=5)
                if abs(end_train - end_val) / y_span_adj < 0.065:
                    if end_train >= end_val:
                        train_dy, val_dy = 5.5, -5.5
                    else:
                        train_dy, val_dy = -5.5, 5.5
                ax.annotate(
                    f"{end_val:.4f}",
                    xy=(n_ep, end_val),
                    xytext=(6, val_dy),
                    textcoords="offset points",
                    ha="left",
                    va="center",
                    fontsize=8.0,
                    fontweight="bold",
                    color=c["teal"],
                    zorder=5,
                )
            ax.annotate(
                f"{end_train:.4f}",
                xy=(n_ep, end_train),
                xytext=(6, train_dy),
                textcoords="offset points",
                ha="left",
                va="center",
                fontsize=8.0,
                fontweight="normal",
                color=c["primary"],
                zorder=5,
            )

        subtitle = f"Stopped at epoch {result.epochs_run} · Objective: {result.loss_name}"
        if mark_best:
            monitored = val_losses if val_losses is not None else train_losses
            best_idx = int(np.argmin(monitored))
            best_epoch = best_idx + 1
            best_val = float(monitored[best_idx])
            series_name = "val" if val_losses is not None else "train"
            best_color = c["teal"] if val_losses is not None else c["primary"]
            patience_ran = n_ep - best_epoch
            subtitle = (
                f"Stopped at epoch {result.epochs_run} · "
                f"Best {series_name} checkpoint at epoch {best_epoch} "
                f"({result.loss_name} = {best_val:.4f})"
            )

            if patience_ran > 0:
                ax.axvspan(
                    best_epoch,
                    n_ep,
                    facecolor=c["track"],
                    alpha=0.65,
                    edgecolor="none",
                    zorder=0,
                )

            ax.axvline(
                best_epoch,
                color=best_color,
                linestyle=(0, (3.5, 2.5)),
                linewidth=1.05,
                alpha=0.75,
                zorder=2,
            )
            ax.scatter(
                [best_epoch],
                [best_val],
                color=best_color,
                s=64,
                edgecolors=c["canvas"],
                linewidths=1.6,
                zorder=6,
            )

            rel_x = (best_epoch - 1) / max(1, n_ep - 1)
            rel_y = (best_val - y_lo_adj) / y_span_adj
            dx = -16 if rel_x > 0.58 else 16
            ha = "right" if rel_x > 0.58 else "left"
            dy = -22 if rel_y > 0.72 else 18
            va = "top" if rel_y > 0.72 else "bottom"
            if val_losses is not None and dy > 0:
                other_val = float(train_losses[best_idx])
                if best_val < other_val <= best_val + 0.30 * y_span_adj:
                    dy = 40
            ax.annotate(
                f"Best {series_name} · epoch {best_epoch}\n{best_val:.4f}",
                xy=(best_epoch, best_val),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                va=va,
                fontsize=8.1,
                fontweight="bold",
                color=best_color,
                zorder=7,
                bbox=_callout_bbox(c, edge_color=best_color),
                arrowprops={
                    "arrowstyle": "-",
                    "color": best_color,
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
            kicker="Training Convergence",
            legend_handles=handles,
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
    ylabel: str | None = None,
    figsize: tuple[float, float] = (12.0, 6.9),
) -> Figure:
    """Plot multi-quantile forecast intervals (q50/q90/q99) vs. actuals for key SIDs."""
    c = _colors()
    validated_figsize = _validate_figsize(figsize)
    validate_positive_int(top_k, "top_k")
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
        nrows, ncols, figsize=validated_figsize, squeeze=False, constrained_layout=True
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
    use_steps = actual_values.shape[0] <= 48

    try:
        for panel_idx, sid in enumerate(selected_sids):
            ax = axes_flat[panel_idx]
            col_idx = col_to_idx[sid]
            x_vals = _prepare_x_axis(ax, x_series, actual_values.shape[0])

            y_act = actual_values[:, col_idx]
            q50 = forecast.median[:, col_idx]
            q_mid = forecast.quantiles[:, col_idx, q_mid_idx]
            q_top = forecast.quantiles[:, col_idx, q_top_idx]

            step_kw: dict[str, Any] = {"step": "mid"} if use_steps else {}
            plot_step_kw: dict[str, Any] = {"drawstyle": "steps-mid"} if use_steps else {}

            ax.fill_between(
                x_vals,
                q50,
                q_mid,
                color=c["primary_mid"],
                alpha=0.34,
                lw=0,
                zorder=1,
                **step_kw,
            )
            if q_top_idx != q_mid_idx:
                ax.fill_between(
                    x_vals,
                    q_mid,
                    q_top,
                    color=c["primary_soft"],
                    alpha=0.68,
                    lw=0,
                    zorder=1,
                    **step_kw,
                )
            ax.plot(
                x_vals,
                q_top,
                color=c["primary_mid"],
                lw=0.75,
                alpha=0.80,
                zorder=2,
                **plot_step_kw,
            )
            ax.plot(
                x_vals,
                q50,
                color=c["primary"],
                linestyle=(0, (3.5, 2.5)),
                lw=1.25,
                alpha=0.90,
                zorder=3,
                **plot_step_kw,
            )
            ax.plot(
                x_vals,
                y_act,
                color=c["ink"],
                lw=1.35,
                solid_joinstyle="round",
                zorder=4,
                **plot_step_kw,
            )

            exceed = np.isfinite(y_act) & np.isfinite(q_top) & (y_act > q_top)
            n_exceed = int(exceed.sum())
            if n_exceed > 0:
                x_arr = np.asarray(x_vals, dtype=object)
                ex_x = x_arr[exceed]
                ex_y = y_act[exceed]
                ex_q = q_top[exceed]
                ax.vlines(
                    ex_x,
                    ex_q,
                    ex_y,
                    color=c["danger"],
                    linewidth=1.1,
                    alpha=0.62,
                    zorder=4.5,
                )
                ax.scatter(
                    ex_x,
                    ex_y,
                    color=c["danger"],
                    s=26,
                    edgecolors=c["canvas"],
                    linewidths=0.85,
                    zorder=5,
                )

            panel_title = sid_labels.get(sid, f"SID {sid}") if sid_labels else f"SID {sid}"
            ax.set_title(
                _shorten_rule_label(panel_title, max_len=44),
                loc="left",
                fontsize=9.3,
                fontweight="bold",
                color=c["ink"],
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
                ax.set_yscale("symlog", linthresh=1.0, linscale=0.42)
                ax.axhline(
                    1.0,
                    color=c["spine"],
                    linestyle=":",
                    linewidth=0.75,
                    alpha=0.65,
                    zorder=1.5,
                )
            _format_count_axis(ax)

            # Give breathing room above the peak and annotate the single highest exceedance
            y_lo, y_hi = ax.get_ylim()
            if use_symlog and y_hi > 0.0:
                ax.set_ylim(min(y_lo, -0.04), y_hi * 1.65)
            elif y_hi > y_lo:
                ax.set_ylim(min(y_lo, 0.0), y_lo + (y_hi - y_lo) * 1.12)

            if n_exceed > 0:
                x_arr = np.asarray(x_vals, dtype=object)
                ex_indices = np.flatnonzero(exceed)
                peak_local = int(ex_indices[int(np.argmax(y_act[ex_indices]))])
                peak_val = float(y_act[peak_local])
                peak_x = x_arr[peak_local]
                rel_pos = peak_local / max(1, len(y_act) - 1)
                ax.annotate(
                    f"{round(peak_val):,}" if peak_val >= 10 else f"{peak_val:g}",
                    xy=(peak_x, peak_val),
                    xytext=(-6 if rel_pos > 0.78 else 6, 4),
                    textcoords="offset points",
                    ha="right" if rel_pos > 0.78 else "left",
                    va="bottom",
                    fontsize=7.6,
                    fontweight="bold",
                    color=c["danger"],
                    bbox=_halo_bbox(c),
                    zorder=6,
                )

            if n_exceed > 0:
                right_label = (
                    f"{n_exceed} > q{q_top_lvl} · symlog"
                    if use_symlog
                    else f"{n_exceed} > q{q_top_lvl}"
                )
                ax.set_title(
                    right_label,
                    loc="right",
                    fontsize=8.1,
                    fontweight="bold",
                    color=c["danger"],
                    pad=8,
                )
            elif use_symlog:
                ax.set_title(
                    "symlog",
                    loc="right",
                    fontsize=7.9,
                    fontweight="normal",
                    color=c["muted"],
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

            # Hide redundant x-tick labels on upper rows when another panel sits directly below
            if panel_idx + ncols < n_panels:
                ax.tick_params(axis="x", labelbottom=False)

        for unused_idx in range(n_panels, len(axes_flat)):
            axes_flat[unused_idx].set_visible(False)

        handles: list[Artist] = [
            Line2D([0], [0], color=c["ink"], lw=1.6, label="Actual count"),
            Line2D(
                [0],
                [0],
                color=c["primary"],
                linestyle=(0, (3.5, 2.5)),
                lw=1.45,
                label="q50 forecast",
            ),
            Patch(
                facecolor=c["primary_mid"],
                alpha=0.45,
                label=f"q50\u2013q{q_mid_lvl} band",
            ),
        ]
        if q_top_idx != q_mid_idx:
            handles.append(
                Patch(
                    facecolor=c["primary_soft"],
                    edgecolor=c["primary_mid"],
                    lw=0.7,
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
                markerfacecolor=c["danger"],
                markeredgecolor=c["canvas"],
                markeredgewidth=0.9,
                label=f"Actual > q{q_top_lvl}",
            )
        )

        unit = "signature" if n_panels == 1 else "signatures"
        span_str = _series_date_span(x_series)
        footer_parts = [f"Test horizon: {span_str}"] if span_str else []
        if any(axes_flat[i].get_yscale() == "symlog" for i in range(n_panels)):
            footer_parts.append(
                "Dotted line at y = 1 marks linear / log transition on symlog panels"
            )
        add_figure_header(
            fig,
            "Probabilistic Quantile Forecasts vs. Actual Counts",
            f"Top {n_panels} exceedance {unit} · Shaded prediction intervals over test horizon",
            kicker="Probabilistic Forecast",
            legend_handles=handles,
            footer=" · ".join(footer_parts) if footer_parts else None,
            extra_top_in=0.06,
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
) -> list[tuple[float, float, float, datetime]]:
    if len(dates) != len(global_p_values):
        msg = (
            f"Length mismatch between actual dates ({len(dates)}) "
            f"and global_p_values ({len(global_p_values)})"
        )
        raise ValueError(msg)
    step = timedelta(hours=1) if freq == "h" else timedelta(days=1)
    ts_list: list[datetime] = dates.to_list()
    p_arr = np.asarray(global_p_values.cast(pl.Float64).to_numpy(), dtype=np.float64)
    spans: list[tuple[float, float, float, datetime]] = []
    pos = 0
    n = len(ts_list)
    while pos < n:
        if math.isfinite(float(p_arr[pos])) and float(p_arr[pos]) <= alpha:
            start_ts = ts_list[pos]
            min_p = float(p_arr[pos])
            min_ts = ts_list[pos]
            end_pos = pos
            while (
                end_pos + 1 < n
                and math.isfinite(float(p_arr[end_pos + 1]))
                and float(p_arr[end_pos + 1]) <= alpha
            ):
                end_pos += 1
                if float(p_arr[end_pos]) < min_p:
                    min_p = float(p_arr[end_pos])
                    min_ts = ts_list[end_pos]
            end_ts = ts_list[end_pos] + step
            spans.append(
                (
                    float(mdates.date2num(start_ts)),
                    float(mdates.date2num(end_ts)),
                    min_p,
                    min_ts,
                )
            )
            pos = end_pos + 1
        else:
            pos += 1
    return spans


def plot_anomalies(
    actual: pl.DataFrame,
    anomalies: Mapping[str, Sequence[AnomalyWindow]],
    *,
    figsize: tuple[float, float] = (11.6, 5.0),
    global_p_values: pl.Series | None = None,
    alpha: float = 0.02,
    freq: Frequency | None = None,
    log_scale: bool = False,
    highlight_top: int | None = None,
    sid_labels: Mapping[str, str] | None = None,
    ylabel: str | None = None,
) -> Figure:
    """Plot test-period alert series overlaid with shaded anomaly windows."""
    c = _colors()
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
            ax.set_yscale("symlog", linthresh=1.0, linscale=0.35)
        _format_count_axis(ax)

        if global_p_values is not None and freq is not None:
            g_spans = _global_anomaly_spans(x_series, global_p_values, alpha, freq)
            if g_spans:
                y_lo, y_hi = ax.get_ylim()
                if log_scale and y_hi > 0.0:
                    ax.set_ylim(min(y_lo, -0.05), y_hi * 2.2)
                elif y_hi > y_lo:
                    ax.set_ylim(y_lo, y_lo + (y_hi - y_lo) * 1.18)

                for xmin, xmax, _, _ in g_spans:
                    ax.axvspan(xmin, xmax, color=c["danger"], alpha=0.14, lw=0, zorder=0)
                    ax.axvline(
                        0.5 * (xmin + xmax),
                        color=c["danger"],
                        linestyle=(0, (2.5, 2.5)),
                        linewidth=0.95,
                        alpha=0.58,
                        zorder=2,
                    )
                    ax.axvspan(
                        xmin,
                        xmax,
                        ymin=0.965,
                        ymax=1.0,
                        color=c["danger"],
                        alpha=0.88,
                        lw=0,
                        zorder=5,
                    )

                # Pin and callout up to 3 top sensor-wide windows so 1-bucket hits pop immediately
                x_lo, x_hi = ax.get_xlim()
                x_span = max(1e-9, x_hi - x_lo)
                ranked_spans = sorted(g_spans, key=lambda item: item[2])
                chosen_spans: list[tuple[float, float, float, datetime]] = []
                for item in ranked_spans:
                    mid = 0.5 * (item[0] + item[1])
                    if all(
                        abs(mid - 0.5 * (prev[0] + prev[1])) >= 0.14 * x_span
                        for prev in chosen_spans
                    ):
                        chosen_spans.append(item)
                        if len(chosen_spans) >= 3:
                            break
                for xmin, xmax, min_p, min_ts in sorted(chosen_spans, key=lambda item: item[0]):
                    mid_x = 0.5 * (xmin + xmax)
                    rel_x = (mid_x - x_lo) / x_span
                    ax.scatter(
                        [mid_x],
                        [0.955],
                        transform=ax.get_xaxis_transform(),
                        marker="v",
                        s=32,
                        color=c["danger"],
                        edgecolors=c["canvas"],
                        linewidths=0.7,
                        zorder=6,
                    )
                    ts_txt = f"{min_ts:%b %d %H:%M}" if freq == "h" else f"{min_ts:%b %d}"
                    ax.annotate(
                        f"{ts_txt} · p = {min_p:.3f}",
                        xy=(mid_x, 0.955),
                        xycoords=ax.get_xaxis_transform(),
                        xytext=(-9 if rel_x > 0.65 else 9, -2),
                        textcoords="offset points",
                        ha="right" if rel_x > 0.65 else "left",
                        va="top",
                        fontsize=7.9,
                        fontweight="bold",
                        color=c["danger"],
                        bbox=_callout_bbox(c, edge_color=c["danger"]),
                        zorder=7,
                    )

                handles.append(
                    Patch(
                        facecolor=c["danger_soft"],
                        edgecolor=c["danger"],
                        lw=0.75,
                        label=f"Sensor-wide p ≤ {alpha:g}",
                    )
                )
            else:
                y_lo, y_hi = ax.get_ylim()
                if log_scale and y_hi > 0.0:
                    ax.set_ylim(min(y_lo, -0.05), y_hi * 1.55)
                elif y_hi > y_lo:
                    ax.set_ylim(y_lo, y_lo + (y_hi - y_lo) * 1.14)
                ax.text(
                    0.992,
                    0.97,
                    f"No sensor-wide rejections (\u03b1 = {alpha:g})",
                    transform=ax.transAxes,
                    ha="right",
                    va="top",
                    fontsize=8.0,
                    color=c["muted"],
                    bbox=_pill_bbox(c),
                    zorder=5,
                )

            win_unit = "window" if len(g_spans) == 1 else "windows"
            subtitle = (
                f"Shaded bands mark sensor-wide anomalies (p ≤ {alpha:g}) · "
                f"{len(g_spans)} {win_unit} detected"
            )
        else:
            for xmin, xmax in spans:
                ax.axvspan(xmin, xmax, color=c["danger"], alpha=0.12, lw=0, zorder=0)
            win_unit = "window" if len(spans) == 1 else "windows"
            subtitle = f"Shaded bands mark per-SID anomaly windows · {len(spans)} {win_unit}"

        style_ax(ax, grid_axis="y", hide_left=True)
        span_str = _series_date_span(x_series)
        legend_ncol = 2 if len(handles) >= 3 else max(1, len(handles))
        add_figure_header(
            fig,
            "Anomaly Detection on NIDS Alerts",
            subtitle,
            kicker="Anomaly Detection",
            legend_handles=handles or None,
            legend_ncol=legend_ncol,
            footer=f"Test horizon: {span_str}" if span_str else None,
        )
    except Exception:
        plt.close(fig)
        raise
    return fig


def plot_conformal_pvalues(
    result: ConformalResult,
    *,
    alpha: float = 0.02,
    figsize: tuple[float, float] = (11.4, 4.6),
    annotate_top: int = 0,
    sid_labels: Mapping[str, str] | None = None,
    show_cusum: bool = True,
) -> Figure:
    """Plot sensor-wide conformal p-values and optional Conformal CUSUM e-detector on log scale."""
    c = _colors()
    validated_figsize = _validate_figsize(figsize)
    validate_probability(alpha, "alpha")
    validate_non_negative_int(annotate_top, "annotate_top")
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

    has_cusum = (
        show_cusum
        and not result.cusum_e_values.is_empty()
        and len(result.cusum_e_values) == len(pvals)
    )
    cusum_p: NDArray[np.float64] | None = None
    n_cusum_flagged = 0
    if has_cusum:
        cusum_arr = np.asarray(result.cusum_e_values.cast(pl.Float64).to_numpy(), dtype=np.float64)
        cusum_p = np.clip(1.0 / np.maximum(cusum_arr, 1e-12), 1e-12, 1.0)
        n_cusum_flagged = int(np.sum(np.isfinite(cusum_p) & (cusum_p <= alpha_f)))

    fig, ax = plt.subplots(figsize=validated_figsize, constrained_layout=True)
    try:
        dates_s = result.sid_p_values["Date"]
        _plot_indexed_series(
            ax,
            dates_s,
            pvals,
            ylabel="Conformal p-value / $1/M_t$",
            series_color=c["primary"],
        )
        x_vals = _prepare_x_axis(ax, dates_s, len(pvals))

        handles: list[Artist] = [
            Line2D(
                [0],
                [0],
                color=c["primary"],
                lw=1.8,
                label="Sensor-wide p-value (per bucket)",
            )
        ]
        if cusum_p is not None:
            ax.plot(
                x_vals,
                cusum_p,
                color=c["teal"],
                linestyle=(0, (4, 2.5)),
                linewidth=1.65,
                alpha=0.92,
                zorder=4,
            )
            handles.append(
                Line2D(
                    [0],
                    [0],
                    color=c["teal"],
                    linestyle=(0, (4, 2.5)),
                    lw=1.7,
                    label="Conformal CUSUM $1/M_t$ (sequential)",
                )
            )

        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(_format_pvalue_tick))

        all_finite = [pvals[np.isfinite(pvals)]]
        if cusum_p is not None:
            all_finite.append(cusum_p[np.isfinite(cusum_p)])
        merged_finite = np.concatenate(all_finite)
        min_p = float(np.min(merged_finite)) if merged_finite.size > 0 else alpha_f
        y_bottom = max(1e-13, min(min_p * 0.22, alpha_f * 0.045))
        ax.set_ylim(y_bottom, 2.2)

        ax.axhspan(y_bottom, alpha_f, color=c["danger_tint"], alpha=0.95, lw=0, zorder=0)
        # Subtle fill under threshold breaches so anomalies pop visually
        ax.fill_between(
            x_vals,
            pvals,
            alpha_f,
            where=np.isfinite(pvals) & (pvals <= alpha_f),
            interpolate=True,
            color=c["danger"],
            alpha=0.22,
            lw=0,
            zorder=1.5,
        )
        if cusum_p is not None:
            ax.fill_between(
                x_vals,
                cusum_p,
                alpha_f,
                where=np.isfinite(cusum_p) & (cusum_p <= alpha_f),
                interpolate=True,
                color=c["teal"],
                alpha=0.18,
                lw=0,
                zorder=1.5,
            )

        ax.axhline(
            alpha_f,
            color=c["danger"],
            linestyle=(0, (4, 3)),
            lw=1.15,
            alpha=0.9,
            zorder=2,
        )
        ax.text(
            0.992,
            alpha_f * 1.42,
            f"\u03b1 = {alpha_f:g} threshold",
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="bottom",
            fontsize=8.1,
            fontweight="bold",
            color=c["danger"],
            zorder=5,
            bbox=_halo_bbox(c),
        )

        if annotate_top > 0:
            sid_cols = [col for col in result.sid_p_values.columns if col != "Date"]
            dates_list = dates_s.to_list()
            min_sep = max(1, len(pvals) // 11)
            x_lo, x_hi = ax.get_xlim()
            x_span = max(1e-9, x_hi - x_lo)

            annotations: list[tuple[int, float, str, str]] = []
            p_mat = result.sid_p_values.select(sid_cols).to_numpy() if sid_cols else None
            s_mat = result.nonconformity_scores.select(sid_cols).to_numpy() if sid_cols else None

            def _sid_caption(idx: int) -> str:
                if not sid_cols or p_mat is None or s_mat is None:
                    return f"p = {pvals[idx]:.3f}"
                row_p = np.where(s_mat[idx] > 0.0, p_mat[idx], 1.0)
                sid = sid_cols[int(np.argmin(row_p))]
                desc = sid_labels.get(sid, f"SID {sid}") if sid_labels else f"SID {sid}"
                return _shorten_rule_label(desc, max_len=36)

            # 1. Instantaneous sensor-wide rejections (vermilion)
            inst_candidates = [int(i) for i in np.argsort(pvals) if pvals[i] <= alpha_f]
            chosen_indices: list[int] = []
            for idx in inst_candidates:
                if all(abs(idx - prev) >= min_sep for prev in chosen_indices):
                    chosen_indices.append(idx)
                    annotations.append((idx, float(pvals[idx]), _sid_caption(idx), c["danger"]))
                    if len(annotations) >= annotate_top:
                        break

            # 2. Also surface the sharpest sequential CUSUM crossing if spaced apart (teal)
            if cusum_p is not None and len(annotations) < annotate_top:
                cusum_candidates = [int(i) for i in np.argsort(cusum_p) if cusum_p[i] <= alpha_f]
                for idx in cusum_candidates:
                    if all(abs(idx - prev) >= min_sep for prev in chosen_indices):
                        chosen_indices.append(idx)
                        c_val = float(cusum_p[idx])
                        annotations.append(
                            (idx, c_val, f"CUSUM wave · 1/M = {c_val:.3f}", c["teal"])
                        )
                        if len(annotations) >= annotate_top:
                            break

            # 3. When zero buckets cross alpha, annotate the closest observed dip for context
            if not annotations and len(pvals) > 0:
                best_idx = int(np.argmin(pvals))
                best_p = float(pvals[best_idx])
                if best_p < 0.95:
                    ts = dates_list[best_idx]
                    ts_lbl = f"{ts:%b %d}" if isinstance(ts, datetime) else str(best_idx)
                    annotations.append(
                        (best_idx, best_p, f"Min p = {best_p:.3f} ({ts_lbl})", c["slate"])
                    )

            annotations.sort(key=lambda item: item[0])
            log_lo = math.log10(y_bottom)
            log_hi = math.log10(2.2)
            log_span = max(1e-9, log_hi - log_lo)

            rel_xs = [
                (float(mdates.date2num(dates_list[a[0]])) - x_lo) / x_span for a in annotations
            ]
            for rank, (idx, pt_y, label_txt, accent) in enumerate(annotations):
                rel_x = rel_xs[rank]
                rel_y = (math.log10(max(pt_y, 1e-13)) - log_lo) / log_span

                if len(annotations) == 2 and (rel_xs[1] - rel_xs[0]) < 0.28:
                    # Push nearby pair outward in opposite directions so boxes never touch
                    on_right = rank == 0 and rel_x > 0.22
                else:
                    on_right = rel_x > 0.56
                dx = -16 if on_right else 16
                ha = "right" if on_right else "left"
                # Stagger vertical offsets cleanly to prevent neighbor box overlap
                if rel_y < 0.35:
                    dy = (-18, -32, -18)[rank % 3] if rel_y > 0.16 else (18, 32, 18)[rank % 3]
                    va = "top" if dy < 0 else "bottom"
                else:
                    dy = (-20, -34, -20)[rank % 3]
                    va = "top"

                ax.scatter(
                    [dates_list[idx]],
                    [pt_y],
                    color=accent,
                    s=44,
                    edgecolors=c["canvas"],
                    linewidths=1.35,
                    zorder=6,
                )
                ax.annotate(
                    label_txt,
                    xy=(dates_list[idx], pt_y),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    ha=ha,
                    va=va,
                    fontsize=7.9,
                    fontweight="bold" if accent != c["slate"] else "normal",
                    color=c["ink"],
                    zorder=7,
                    bbox=_callout_bbox(
                        c, edge_color=accent if accent != c["slate"] else c["spine"]
                    ),
                    arrowprops={
                        "arrowstyle": "-",
                        "color": accent,
                        "lw": 0.9,
                        "alpha": 0.80,
                    },
                )

        style_ax(ax, grid_axis="y", hide_left=True)
        bucket_unit = "bucket" if len(pvals) == 1 else "buckets"
        cusum_note = f" · CUSUM: {n_cusum_flagged} flagged" if cusum_p is not None else ""
        span_str = _series_date_span(dates_s)
        add_figure_header(
            fig,
            "Calibrated Conformal Sensor p-Values & Sequential CUSUM",
            (
                f"Shaded rejection zone marks anomalies (≤ {alpha_f:g}) · "
                f"{n_flagged} of {len(pvals)} test {bucket_unit} flagged{cusum_note}"
            ),
            kicker="Conformal Diagnostics",
            legend_handles=handles if cusum_p is not None else None,
            footer=f"Test horizon: {span_str}" if span_str else None,
        )
    except Exception:
        plt.close(fig)
        raise
    return fig


def _clean_escalation_label(trigger: str) -> str:
    label = trigger.replace(">=", "≥").replace("<=", "≤")
    if label == "Priority-1 floor (≥ 0.00)":
        return "Priority-1 safety floor"
    return label


def _plot_escalation_bars(ax_bar: Axes, escalation_breakdown: pl.DataFrame) -> None:
    c = _colors()
    raw_triggers = escalation_breakdown["Trigger"].to_list()
    triggers = [_clean_escalation_label(t) for t in raw_triggers]
    counts_bar = escalation_breakdown["Alerts"].to_numpy()
    shares = escalation_breakdown["Share of Test (%)"].to_numpy() / 100.0

    y_positions: list[float] = []
    sep_y: float | None = None
    outcome_header_y: float | None = None
    cursor = 0.0
    for idx, trig in enumerate(raw_triggers):
        lower = trig.lower()
        if sep_y is None and idx > 0 and ("union" in lower or "suppressed" in lower):
            sep_y = cursor - 0.16
            outcome_header_y = cursor + 0.16
            cursor += 0.72
        y_positions.append(cursor)
        cursor += 1.0
    y_arr = np.asarray(y_positions, dtype=np.float64)

    colors = [
        c["danger"]
        if "union" in t.lower()
        else (c["neutral"] if "suppressed" in t.lower() else c["primary"])
        for t in raw_triggers
    ]
    bar_h = 0.54
    ax_bar.barh(y_arr, np.ones_like(shares), height=bar_h, color=c["track"], lw=0, zorder=1)
    ax_bar.barh(y_arr, np.clip(shares, 0.0, 1.0), height=bar_h, color=colors, lw=0, zorder=2)

    if sep_y is not None:
        ax_bar.axhline(sep_y, color=c["spine"], linestyle=":", lw=0.85, zorder=2)
        ax_bar.text(
            0.0,
            -0.66,
            "TRIGGER SOURCES (OVERLAPPING)",
            ha="left",
            va="bottom",
            fontsize=6.9,
            fontweight="bold",
            color=c["muted"],
            zorder=4,
        )
        if outcome_header_y is not None:
            ax_bar.text(
                0.0,
                outcome_header_y,
                "FINAL TRIAGE (100% OF TEST ALERTS)",
                ha="left",
                va="bottom",
                fontsize=6.9,
                fontweight="bold",
                color=c["muted"],
                zorder=4,
            )

    for y_val, cnt, share, trig in zip(y_arr, counts_bar, shares, raw_triggers, strict=True):
        label_txt = f"{int(cnt):,} ({share * 100.0:.1f}%)"
        is_total = "union" in trig.lower()
        if share >= 0.54:
            ax_bar.text(
                min(float(share), 1.0) - 0.025,
                float(y_val),
                label_txt,
                ha="right",
                va="center",
                fontsize=8.0,
                fontweight="bold",
                color=c["canvas"],
                zorder=4,
            )
        else:
            ax_bar.text(
                float(share) + 0.025,
                float(y_val),
                label_txt,
                ha="left",
                va="center",
                fontsize=8.0,
                fontweight="bold" if is_total else "normal",
                color=c["danger"] if is_total else c["slate"],
                zorder=4,
            )

    ax_bar.set_yticks(y_arr)
    ax_bar.set_yticklabels(triggers, color=c["ink"], fontsize=8.4)
    ax_bar.set_ylim(float(y_arr[-1]) + 0.52, -0.92 if sep_y is not None else -0.55)
    ax_bar.set_xlim(0.0, 1.0)
    ax_bar.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax_bar.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax_bar.set_xlabel("Share of test alerts")
    ax_bar.set_title(
        "Escalation Breakdown",
        loc="left",
        fontsize=9.8,
        fontweight="bold",
        color=c["ink"],
        pad=9,
    )
    style_ax(ax_bar, grid_axis="x", hide_left=True, hide_bottom=True)


def _select_callout_episodes(episodes: pl.DataFrame, max_items: int = 2) -> list[dict[str, Any]]:
    """Select top episodes for annotation, preferring distinct signatures when available."""
    rows = list(episodes.head(min(len(episodes), 8)).iter_rows(named=True))
    if len(rows) <= max_items:
        return rows

    chosen: list[dict[str, Any]] = [rows[0]]
    seen_snippets = {
        _shorten_rule_label(str((rows[0].get("descriptions") or ["Episode"])[0]), max_len=30)
    }
    for row in rows[1:]:
        snip = _shorten_rule_label(str((row.get("descriptions") or ["Episode"])[0]), max_len=30)
        if snip not in seen_snippets:
            chosen.append(row)
            seen_snippets.add(snip)
            if len(chosen) >= max_items:
                return chosen
    # Fall back to next highest-ranked rows if all top candidates share the same description
    for row in rows[1:]:
        if row not in chosen:
            chosen.append(row)
            if len(chosen) >= max_items:
                break
    return chosen


def plot_episodes_overview(
    episodes: pl.DataFrame,
    *,
    risk_threshold: float = 0.52,
    escalation_breakdown: pl.DataFrame | None = None,
    test_window: tuple[datetime, datetime] | None = None,
    figsize: tuple[float, float] = (12.4, 5.1),
    footer: str | None = None,
) -> Figure:
    """Plot correlated episode timeline vs. risk alongside optional escalation breakdown."""
    c = _colors()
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
            gridspec_kw={"width_ratios": [1.82, 1.0]},
            constrained_layout=True,
        )
        engine = fig.get_layout_engine()
        if isinstance(engine, ConstrainedLayoutEngine):
            engine.set(w_pad=0.16)
    else:
        fig, ax_ep = plt.subplots(figsize=validated_figsize, constrained_layout=True)
        ax_bar = None

    try:
        ax_ep.set_title(
            "Episode Timeline & Peak Risk",
            loc="left",
            fontsize=9.8,
            fontweight="bold",
            color=c["ink"],
            pad=9,
        )
        ax_ep.set_ylabel("Max alert risk")
        ax_ep.axhspan(0.0, risk_threshold, color=c["surface"], alpha=0.62, lw=0, zorder=0)
        ax_ep.axhline(
            risk_threshold,
            color=c["muted"],
            linestyle=(0, (3.5, 2.5)),
            lw=1.0,
            alpha=0.82,
            zorder=2,
        )

        legend_handles: list[Artist] = []
        span_str: str | None = None
        if test_window is not None:
            span_str = _format_date_span(test_window[0], test_window[1])

        if episodes.is_empty():
            ax_ep.text(
                0.5,
                0.5,
                "No correlated episodes in test horizon",
                transform=ax_ep.transAxes,
                ha="center",
                va="center",
                fontsize=9.2,
                color=c["muted"],
            )
            ax_ep.set_ylim(0.0, 1.08)
            ax_ep.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
            subtitle = (
                f"No correlated episodes triggered in test horizon · "
                f"Risk threshold = {risk_threshold:.2f}"
            )
        else:
            if span_str is None:
                span_str = _series_date_span(episodes["start_time"])

            n_eps = len(episodes)
            is_dense = n_eps > 300
            point_alpha = 0.20 if is_dense else (0.72 if n_eps > 80 else 0.88)
            edge_lw = 0.25 if is_dense else 0.90
            size_base = 10.0 if is_dense else 26.0
            size_scale = 12.0 if is_dense else 34.0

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
                            color=_priority_color(p_key, c),
                            lw=3.2,
                            solid_capstyle="round",
                            alpha=0.35,
                            zorder=2,
                        )

            for prio in ("4", "3", "2", "1"):
                sub = episodes.filter(prios == prio)
                if sub.is_empty():
                    continue
                marker, shape_scale = _PRIORITY_SHAPES[prio]
                counts = sub["alert_count"].cast(pl.Float64).to_numpy()
                sizes = (size_base + size_scale * np.log1p(counts)) * shape_scale
                ax_ep.scatter(
                    sub["start_time"].to_list(),
                    sub["max_risk"].to_numpy(),
                    s=sizes,
                    marker=marker,
                    color=_priority_color(prio, c),
                    alpha=point_alpha,
                    edgecolors=c["canvas"],
                    linewidths=edge_lw,
                    zorder=5 if prio == "1" else (4 if prio == "2" else 3),
                )

            if is_dense:
                # Subtle binned density strip along y=[0, 0.14] reveals episode-volume surges
                all_x = np.asarray(
                    mdates.date2num(episodes["start_time"].to_list()), dtype=np.float64
                )
                hist_counts, hist_edges = np.histogram(all_x, bins=36)
                max_h = max(1, int(hist_counts.max()))
                bar_widths = np.diff(hist_edges) * 0.86
                ax_ep.bar(
                    hist_edges[:-1] + np.diff(hist_edges) * 0.5,
                    0.14 * (hist_counts / max_h),
                    width=bar_widths,
                    bottom=0.0,
                    color=c["spine"],
                    alpha=0.32,
                    edgecolor="none",
                    zorder=1,
                )

                top_eps = episodes.head(10)
                top_prios = top_eps["min_priority"].cast(pl.String).fill_null("4").to_list()
                top_counts = top_eps["alert_count"].cast(pl.Float64).to_numpy()
                top_colors = [_priority_color(p, c) for p in top_prios]
                ax_ep.scatter(
                    top_eps["start_time"].to_list(),
                    top_eps["max_risk"].to_numpy(),
                    s=36.0 + 26.0 * np.log1p(top_counts),
                    c=top_colors,
                    alpha=0.94,
                    edgecolors=c["canvas"],
                    linewidths=1.2,
                    zorder=6,
                )

            for prio in ("1", "2", "3", "4"):
                cnt_p = int((prios == prio).sum())
                if cnt_p > 0:
                    marker, shape_scale = _PRIORITY_SHAPES[prio]
                    legend_handles.append(
                        Line2D(
                            [0],
                            [0],
                            marker=marker,
                            linestyle="None",
                            markersize=6.4 * math.sqrt(shape_scale),
                            markerfacecolor=_priority_color(prio, c),
                            markeredgecolor=c["canvas"],
                            markeredgewidth=0.9,
                            label=f"Min Priority {prio} ({cnt_p:,})",
                        )
                    )

            # Compact inline bubble-size key right inside the top legend row (zero data overlap!)
            size_preview = (3.8, 6.0, 8.4) if is_dense else (4.4, 6.8, 9.2)
            for ref_ms, ref_lbl in zip(size_preview, ("10", "100", "1k alerts"), strict=True):
                legend_handles.append(
                    Line2D(
                        [0],
                        [0],
                        marker="o",
                        linestyle="None",
                        markersize=ref_ms,
                        markerfacecolor="none",
                        markeredgecolor=c["muted"],
                        markeredgewidth=1.0,
                        label=ref_lbl,
                    )
                )

            ax_ep.set_ylim(0.0, 1.24)
            ax_ep.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
            if test_window is not None:
                win_lo = float(mdates.date2num(test_window[0]))
                win_hi = float(mdates.date2num(test_window[1]))
                cur_lo, cur_hi = ax_ep.get_xlim()
                lo, hi = min(cur_lo, win_lo), max(cur_hi, win_hi)
                pad = max(1e-6, (hi - lo) * 0.03)
                ax_ep.set_xlim(lo - pad, hi + pad)
                _format_concise_dates(ax_ep, tz=_series_tzinfo(episodes["start_time"]))
            elif episodes["start_time"].drop_nulls().n_unique() >= 2:
                _format_concise_dates(ax_ep, tz=_series_tzinfo(episodes["start_time"]))

            has_sub_threshold = bool((episodes["max_risk"] < risk_threshold).any())
            thresh_caption = (
                f"Risk threshold = {risk_threshold:.2f}  ·  ↓ P1 floor / conformal"
                if has_sub_threshold
                else f"Risk threshold = {risk_threshold:.2f}"
            )
            ax_ep.text(
                0.012,
                risk_threshold - 0.022,
                thresh_caption,
                transform=ax_ep.get_yaxis_transform(),
                ha="left",
                va="top",
                fontsize=7.7,
                fontweight="normal",
                color=c["muted"],
                zorder=6,
                bbox={
                    "boxstyle": "round,pad=0.14",
                    "facecolor": c["surface"],
                    "edgecolor": "none",
                    "alpha": 0.90,
                },
            )

            # Collision-free horizontal-lane callouts in the headroom rail (sorted left-to-right)
            x_min, x_max = ax_ep.get_xlim()
            x_span = max(1e-9, x_max - x_min)
            chosen_rows = _select_callout_episodes(episodes, max_items=2)
            chosen_rows.sort(key=lambda r: float(mdates.date2num(r["start_time"])))

            raw_snippets = [
                _shorten_rule_label(
                    str((r.get("descriptions") or ["Episode"])[0]),
                    max_len=28,
                )
                for r in chosen_rows
            ]
            has_dup_snip = len(raw_snippets) > len(set(raw_snippets))

            n_chosen = len(chosen_rows)
            for idx, (row, snippet) in enumerate(zip(chosen_rows, raw_snippets, strict=True)):
                cnt_val = int(row["alert_count"])
                unit = "alert" if cnt_val == 1 else "alerts"
                if has_dup_snip and isinstance(row["start_time"], datetime):
                    label = f"{snippet} ({row['start_time']:%H:%M} · {cnt_val:,} {unit})"
                else:
                    label = f"{snippet} ({cnt_val:,} {unit})"
                ep_x = float(mdates.date2num(row["start_time"]))
                ep_y = float(row["max_risk"])
                p_key = str(row["min_priority"]) if row["min_priority"] is not None else "4"
                accent = _priority_color(p_key, c)

                # Crisp highlight ring on annotated target bubbles
                marker, shape_scale = _PRIORITY_SHAPES.get(p_key, ("o", 1.0))
                if is_dense:
                    ring_s = (36.0 + 26.0 * math.log1p(cnt_val)) * 1.20
                    ring_marker = "o"
                else:
                    ring_s = (size_base + size_scale * math.log1p(cnt_val)) * shape_scale * 1.24
                    ring_marker = marker
                ax_ep.scatter(
                    [ep_x],
                    [ep_y],
                    s=ring_s,
                    marker=ring_marker,
                    facecolors="none",
                    edgecolors=c["ink"],
                    linewidths=1.2,
                    zorder=6.5,
                )

                # Assign cleanly separated non-crossing anchor slots in the headroom band
                if n_chosen == 1:
                    rel_x = (ep_x - x_min) / x_span
                    ha = "right" if rel_x > 0.55 else "left"
                    target_x = ep_x - 0.04 * x_span if ha == "right" else ep_x + 0.04 * x_span
                    target_x = min(max(target_x, x_min + 0.03 * x_span), x_max - 0.03 * x_span)
                    target_y = 1.13
                elif idx == 0:
                    # Left-hand episode anchors cleanly left of center with generous gutter
                    ha = "right"
                    target_x = min(ep_x - 0.03 * x_span, x_min + 0.45 * x_span)
                    target_x = max(target_x, x_min + 0.36 * x_span)
                    if target_x > ep_x + 0.02 * x_span:
                        ha = "left"
                        target_x = max(x_min + 0.02 * x_span, ep_x - 0.14 * x_span)
                    target_y = 1.13
                else:
                    # Right-hand episode anchors cleanly to the right half
                    ha = "left"
                    target_x = max(ep_x + 0.03 * x_span, x_min + 0.52 * x_span)
                    target_x = min(target_x, x_max - 0.36 * x_span)
                    if target_x < ep_x - 0.02 * x_span:
                        ha = "right"
                        target_x = min(x_max - 0.02 * x_span, ep_x + 0.08 * x_span)
                    target_y = 1.13

                rad = 0.14 if (target_x < ep_x) else -0.14
                ax_ep.annotate(
                    label,
                    xy=(ep_x, ep_y),
                    xytext=(target_x, target_y),
                    textcoords="data",
                    ha=ha,
                    va="center",
                    fontsize=7.7,
                    fontweight="normal",
                    color=c["ink"],
                    zorder=7,
                    bbox=_callout_bbox(c, edge_color=c["spine"]),
                    arrowprops={
                        "arrowstyle": "-",
                        "color": accent,
                        "lw": 0.95,
                        "alpha": 0.78,
                        "connectionstyle": f"arc3,rad={rad}",
                    },
                )

            ep_unit = "episode" if n_eps == 1 else "episodes"
            subtitle = (
                f"{n_eps:,} correlated {ep_unit} · Bubble size scales with log(alert count) · "
                f"Dashed line marks risk threshold ({risk_threshold:.2f})"
            )

        style_ax(ax_ep, grid_axis="y", hide_left=True)

        if ax_bar is not None and escalation_breakdown is not None:
            _plot_escalation_bars(ax_bar, escalation_breakdown)

        header_title = (
            "Correlated Attack Episodes & Escalation Breakdown"
            if has_breakdown
            else "Correlated Attack Episodes"
        )
        resolved_footer = (
            footer if footer is not None else (f"Test horizon: {span_str}" if span_str else None)
        )
        add_figure_header(
            fig,
            header_title,
            subtitle,
            kicker="Incident Triage",
            legend_handles=legend_handles or None,
            footer=resolved_footer,
            extra_top_in=0.10,
        )
    except Exception:
        plt.close(fig)
        raise
    return fig


def plot_forecast_benchmark(
    forecast_bench: pl.DataFrame,
    *,
    figsize: tuple[float, float] = (12.0, 4.3),
    footer: str | None = None,
) -> Figure:
    """Plot cross-capture leak-free test RMSE benchmark comparing models and baselines."""
    c = _colors()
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
        1, n_captures, figsize=validated_figsize, squeeze=False, constrained_layout=True
    )
    engine = fig.get_layout_engine()
    if isinstance(engine, ConstrainedLayoutEngine):
        engine.set(w_pad=0.14)
    axes_flat = axes_raw.ravel()

    model_cols = ["Quantile RMSE", "Persistence RMSE", "Train Median RMSE", "LSTM RMSE"]
    row_labels = ["QuantileForecaster", "Persistence y(t\u22121)", "Train Median", "LSTMForecaster"]
    bar_colors = [
        c["teal"],
        c["neutral"],
        c["neutral_soft"],
        c["slate"],
    ]
    freq_names = {"h": "Hourly", "D": "Daily", "d": "Daily"}

    try:
        y_pos = np.arange(len(model_cols), dtype=np.float64)
        for idx, (ax, row) in enumerate(
            zip(axes_flat, forecast_bench.iter_rows(named=True), strict=True)
        ):
            vals = [float(row[col]) for col in model_cols]
            q_rmse, pers_rmse = vals[0], vals[1]
            skill_pct = 100.0 * (1.0 - q_rmse / pers_rmse) if pers_rmse > 0.0 else 0.0

            ax.barh(y_pos, vals, height=0.54, color=bar_colors, lw=0, zorder=3)
            # Vertical dotted hairline at naive persistence baseline highlights RMSE drop
            if pers_rmse > 0.0:
                ax.axvline(
                    pers_rmse,
                    color=c["muted"],
                    linestyle=(0, (3, 2.5)),
                    linewidth=0.95,
                    alpha=0.72,
                    zorder=2,
                )

            max_x = max(max(vals) * 1.24, 1e-6)
            ax.set_xlim(0.0, max_x)
            val_halo: dict[str, Any] = {
                "boxstyle": "square,pad=0.08",
                "facecolor": c["canvas"],
                "edgecolor": "none",
                "alpha": 0.90,
            }
            for bar_i, val in enumerate(vals):
                is_winner = bar_i == 0
                ax.text(
                    val + max_x * 0.025,
                    float(y_pos[bar_i]),
                    f"{val:.2f}",
                    ha="left",
                    va="center",
                    fontsize=8.5,
                    fontweight="bold" if is_winner else "normal",
                    color=c["teal"] if is_winner else c["slate"],
                    bbox=val_halo,
                    zorder=5,
                )

            freq_str = freq_names.get(str(row["Freq"]), str(row["Freq"]))
            ax.set_title(
                f"{row['Capture']} · {freq_str}",
                loc="left",
                fontsize=9.6,
                fontweight="bold",
                color=c["ink"],
                pad=9,
            )
            ax.set_title(
                f"{skill_pct:+.1f}% vs. y(t\u22121)",
                loc="right",
                fontsize=8.2,
                fontweight="bold",
                color=c["teal"] if skill_pct >= 0.0 else c["amber"],
                pad=9,
            )
            ax.set_yticks(y_pos)
            if idx == 0:
                ax.set_yticklabels(row_labels)
                for lbl_i, tick_lbl in enumerate(ax.get_yticklabels()):
                    if lbl_i == 0:
                        tick_lbl.set_fontweight("bold")
                        tick_lbl.set_color(c["ink"])
            else:
                ax.set_yticklabels([])
            ax.set_ylim(float(y_pos[-1]) + 0.55, -0.55)
            ax.set_xlabel("Test RMSE (per-SID avg)")
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
            style_ax(ax, grid_axis="x", hide_left=True, hide_bottom=False)

        resolved_footer = (
            footer
            if footer is not None
            else (
                "Dotted vertical reference marks naive persistence y(t\u22121) RMSE"
                " · Lower is better"
            )
        )
        add_figure_header(
            fig,
            "Huber-Quantile Forecaster vs. Baselines & LSTM",
            "Leak-free test RMSE across public NIDS captures (proposed model highlighted in teal)",
            kicker="Model Benchmark",
            footer=resolved_footer,
            extra_top_in=0.14,
        )
    except Exception:
        plt.close(fig)
        raise
    return fig
