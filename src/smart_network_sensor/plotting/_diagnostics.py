"""Anomaly overlay, conformal p-value/CUSUM diagnostics, and benchmark charts."""

import math
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from typing import Any

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.artist import Artist
from matplotlib.figure import Figure
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator
from numpy.typing import NDArray

from smart_network_sensor._validation import (
    Frequency,
    validate_non_negative_int,
    validate_probability,
)
from smart_network_sensor.anomalies import AnomalyWindow
from smart_network_sensor.conformal import ConformalResult
from smart_network_sensor.plotting._common import (
    _extract_non_empty_frame,
    _format_count_axis,
    _format_pvalue_tick,
    _plot_indexed_series,
    _prepare_x_axis,
    _series_date_span,
    _series_tzinfo,
    _shorten_rule_label,
    _validate_anomaly_spans,
    _validate_figsize,
)
from smart_network_sensor.plotting._theme import (
    _callout_bbox,
    _halo_bbox,
    _pill_bbox,
    add_figure_header,
    style_ax,
    theme_colors,
)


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
    c = theme_colors()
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
                    ax.set_ylim(min(y_lo, -0.05), y_hi * 2.15)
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
    c = theme_colors()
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


def plot_forecast_benchmark(
    forecast_bench: pl.DataFrame,
    *,
    figsize: tuple[float, float] = (12.0, 4.3),
    footer: str | None = None,
) -> Figure:
    """Plot cross-capture leak-free test RMSE benchmark comparing models and baselines."""
    c = theme_colors()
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
