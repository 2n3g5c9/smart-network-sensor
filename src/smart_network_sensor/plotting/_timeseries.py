"""Time-series, training-curve, and quantile-fan visualization functions."""

import math
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.artist import Artist
from matplotlib.figure import Figure
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from numpy.typing import NDArray

from smart_network_sensor._validation import validate_positive_int
from smart_network_sensor.model import QuantileForecast, TrainingResult
from smart_network_sensor.plotting._common import (
    _extract_non_empty_frame,
    _format_concise_dates,
    _format_count_axis,
    _overlay_splits_and_outages,
    _plot_indexed_series,
    _prepare_x_axis,
    _series_date_span,
    _series_tzinfo,
    _shorten_rule_label,
    _validate_figsize,
)
from smart_network_sensor.plotting._theme import (
    _callout_bbox,
    _halo_bbox,
    add_figure_header,
    style_ax,
    theme_colors,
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
    c = theme_colors()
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
    c = theme_colors()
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
