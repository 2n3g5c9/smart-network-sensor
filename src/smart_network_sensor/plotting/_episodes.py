"""Correlated attack episode timeline and escalation breakdown visualizations."""

import math
from datetime import datetime
from typing import Any, Final

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from smart_network_sensor.plotting._common import (
    _format_concise_dates,
    _format_date_span,
    _series_date_span,
    _series_tzinfo,
    _shorten_rule_label,
    _validate_figsize,
)
from smart_network_sensor.plotting._theme import (
    _callout_bbox,
    _priority_color,
    add_figure_header,
    style_ax,
    theme_colors,
)

_PRIORITY_SHAPES: Final[dict[str, tuple[str, float]]] = {
    "1": ("o", 1.00),
    "2": ("D", 0.72),
    "3": ("s", 0.78),
    "4": ("o", 0.85),
}


def _clean_escalation_label(trigger: str) -> str:
    label = trigger.replace(">=", "≥").replace("<=", "≤")
    if label == "Priority-1 floor (≥ 0.00)":
        return "Priority-1 safety floor"
    return label


def _plot_escalation_bars(ax_bar: Axes, escalation_breakdown: pl.DataFrame) -> None:
    c = theme_colors()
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
    c = theme_colors()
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

            present_prios = {str(p) for p in prios.unique().to_list()}
            extra_prios = sorted(present_prios - {"1", "2", "3", "4"})
            draw_order = (*reversed(extra_prios), "4", "3", "2", "1")
            for prio in draw_order:
                sub = episodes.filter(prios == prio)
                if sub.is_empty():
                    continue
                marker, shape_scale = _PRIORITY_SHAPES.get(prio, ("o", 0.85))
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

            legend_order = ("1", "2", "3", "4", *extra_prios)
            for prio in legend_order:
                cnt_p = int((prios == prio).sum())
                if cnt_p > 0:
                    marker, shape_scale = _PRIORITY_SHAPES.get(prio, ("o", 0.85))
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
