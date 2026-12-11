"""Diagnostic tables, forecast evaluation, and SOC reporting helpers for notebooks."""

import html
import math
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from typing import Any, Final, Literal

import numpy as np
import polars as pl
from numpy.typing import NDArray
from sklearn.metrics import average_precision_score, roc_auc_score

from smart_network_sensor._theme import (
    DARK_THEME_COLORS,
    THEME_COLORS,
    ThemeName,
    get_active_theme,
    theme_colors,
    validate_theme,
)
from smart_network_sensor._validation import (
    Frequency,
    normalize_signature_keys,
    truncate_text,
    validate_non_negative_float,
    validate_positive_int,
    with_date_column,
)
from smart_network_sensor.anomalies import AnomalyWindow
from smart_network_sensor.conformal import ConformalConfig, ConformalResult
from smart_network_sensor.correlation import (
    RiskWeights,
    _compute_escalation_masks,
    detect_infrastructure_hubs,
    score_alert_risk,
)
from smart_network_sensor.model import (
    QuantileForecast,
    QuantileForecaster,
    calibrate_quantile_aci,
    compute_rmse,
    predict_quantile_forecaster,
)
from smart_network_sensor.timeseries import ArcsinhScaler, SupervisedSplit

type TableAlign = Literal["left", "right", "center"]

_TABLE_FONT_STACK: Final[str] = (
    "-apple-system,BlinkMacSystemFont,'SF Pro Text','Inter','Segoe UI',Helvetica,Arial,sans-serif"
)

PRIORITY_BADGE_STYLES: Final[dict[str, tuple[str, str]]] = {
    "1": (THEME_COLORS["danger_soft"], THEME_COLORS["danger"]),
    "2": (THEME_COLORS["amber_soft"], THEME_COLORS["amber"]),
    "3": (THEME_COLORS["primary_soft"], THEME_COLORS["primary"]),
    "4": (THEME_COLORS["track"], THEME_COLORS["slate"]),
}

_DARK_PRIORITY_BADGE_STYLES: Final[dict[str, tuple[str, str]]] = {
    "1": (DARK_THEME_COLORS["danger_soft"], DARK_THEME_COLORS["danger"]),
    "2": (DARK_THEME_COLORS["amber_soft"], DARK_THEME_COLORS["amber"]),
    "3": (DARK_THEME_COLORS["primary_soft"], DARK_THEME_COLORS["primary"]),
    "4": (DARK_THEME_COLORS["track"], DARK_THEME_COLORS["slate"]),
}


def priority_badge_styles(theme: ThemeName | None = None) -> dict[str, tuple[str, str]]:
    """Return ``(background, foreground)`` badge color pairs for priorities ``'1'``..``'4'``."""
    resolved = get_active_theme() if theme is None else validate_theme(theme)
    return dict(_DARK_PRIORITY_BADGE_STYLES if resolved == "dark" else PRIORITY_BADGE_STYLES)


def format_priority_badge(value: Any) -> str:
    """Format a priority identifier as ``'P1'``..``'P4'``."""
    text = str(value).strip()
    if text in {"1", "2", "3", "4"}:
        return f"P{text}"
    return text or "-"


def _format_cell_value(
    value: Any,
    dtype: pl.DataType,
    formatter: str | Callable[[Any], str] | None,
) -> tuple[str, bool]:
    """Return ``(formatted_text, is_missing)`` for a single table cell."""
    if value is None:
        return ("-", True)
    if isinstance(value, float) and not math.isfinite(value):
        return ("-", True)
    if formatter is not None:
        if callable(formatter):
            return (str(formatter(value)), False)
        return (formatter.format(value), False)
    if isinstance(value, bool):
        return ("Yes" if value else "No", False)
    if isinstance(value, datetime):
        return (f"{value:%Y-%m-%d %H:%M:%S}", False)
    if dtype.is_integer():
        return (f"{int(value):,}", False)
    if dtype.is_float():
        return (f"{float(value):,.2f}", False)
    return (str(value), False)


@dataclass(frozen=True)
class HtmlTable:
    """Polars DataFrame wrapper that renders as an inline-styled HTML table in notebooks."""

    frame: pl.DataFrame
    title: str | None = None
    subtitle: str | None = None
    column_labels: Mapping[str, str] = field(default_factory=dict)
    formats: Mapping[str, str | Callable[[Any], str]] = field(default_factory=dict)
    align: Mapping[str, TableAlign] = field(default_factory=dict)
    highlight_rows: tuple[int, ...] = ()
    badge_columns: Mapping[str, Mapping[str, tuple[str, str]]] = field(default_factory=dict)
    wrap_columns: frozenset[str] = frozenset()
    key_column: str | None = None
    theme: ThemeName | None = None

    def _column_alignment(self, col: str) -> TableAlign:
        if col in self.align:
            return self.align[col]
        if col in self.badge_columns:
            return "center"
        if self.frame.schema[col].is_numeric():
            return "right"
        return "left"

    def to_html(self) -> str:
        """Render the table as inline-styled HTML compatible with JupyterLab and GitHub."""
        resolved_theme = get_active_theme() if self.theme is None else validate_theme(self.theme)
        c = theme_colors(resolved_theme)

        header_parts: list[str] = []
        if self.title:
            header_parts.append(
                f"<div style='font-size:14px;font-weight:700;color:{c['ink']};"
                f"line-height:1.3;margin-bottom:2px'>{html.escape(self.title)}</div>"
            )
        if self.subtitle:
            header_parts.append(
                f"<div style='font-size:12px;color:{c['muted']};"
                f"line-height:1.35;margin-bottom:8px'>{html.escape(self.subtitle)}</div>"
            )

        cols = self.frame.columns
        alignments = {col: self._column_alignment(col) for col in cols}
        thead_cells = [
            f"<th align='{alignments[col]}' style='text-align:{alignments[col]};"
            f"padding:7px 12px;font-size:11.5px;font-weight:600;color:{c['slate']};"
            f"white-space:nowrap'>{html.escape(self.column_labels.get(col, col))}</th>"
            for col in cols
        ]
        thead_html = (
            f"<thead><tr style='background:{c['surface']};"
            f"border-bottom:2px solid {c['spine']}'>"
            f"{''.join(thead_cells)}</tr></thead>"
        )

        highlight_set = set(self.highlight_rows)
        body_rows: list[str] = []
        if self.frame.is_empty():
            colspan = max(1, len(cols))
            body_rows.append(
                f"<tr><td colspan='{colspan}' style='padding:10px 12px;"
                f"color:{c['muted']};font-style:italic'>No records to display.</td></tr>"
            )
        else:
            for row_idx, row_vals in enumerate(self.frame.iter_rows()):
                is_hl = row_idx in highlight_set
                if is_hl:
                    row_bg = c["highlight"]
                elif row_idx % 2 == 1:
                    row_bg = c["surface"]
                else:
                    row_bg = c["canvas"]
                row_weight = "600" if is_hl else "400"
                row_cells: list[str] = []
                for col, val in zip(cols, row_vals, strict=True):
                    col_align = alignments[col]
                    text, is_missing = _format_cell_value(
                        val,
                        self.frame.schema[col],
                        self.formats.get(col),
                    )
                    is_key = self.key_column is not None and col == self.key_column
                    is_wrap = col in self.wrap_columns
                    ws_style = (
                        "white-space:normal;min-width:220px;max-width:560px;word-break:break-word"
                        if is_wrap
                        else "white-space:nowrap"
                    )
                    text_color = c["muted"] if is_missing else (c["slate"] if is_key else c["ink"])
                    cell_weight = "600" if (is_key or is_hl) else row_weight

                    raw_key = "" if val is None else str(val).strip()
                    badge_map = self.badge_columns.get(col)
                    if (
                        badge_map is not None
                        and resolved_theme == "dark"
                        and badge_map == PRIORITY_BADGE_STYLES
                    ):
                        badge_map = _DARK_PRIORITY_BADGE_STYLES
                    if badge_map is not None and raw_key in badge_map:
                        bg_color, fg_color = badge_map[raw_key]
                        inner_html = (
                            f"<span style='display:inline-block;padding:1px 8px;"
                            f"border-radius:999px;font-size:11.5px;font-weight:600;"
                            f"background:{bg_color};color:{fg_color}'>"
                            f"{html.escape(text)}</span>"
                        )
                    else:
                        inner_html = html.escape(text)

                    tag = "th" if is_key else "td"
                    row_cells.append(
                        f"<{tag} align='{col_align}' style='text-align:{col_align};"
                        f"padding:7px 12px;font-weight:{cell_weight};color:{text_color};"
                        f"{ws_style}'>{inner_html}</{tag}>"
                    )
                grid_color = c["grid"]
                body_rows.append(
                    f"<tr style='background:{row_bg};border-bottom:1px solid {grid_color}'>"
                    f"{''.join(row_cells)}</tr>"
                )

        min_width = "100%" if len(cols) >= 7 else "480px"
        return (
            f"<div style='margin:8px 0 14px 0;padding:12px 14px;border-radius:8px;"
            f"background:{c['canvas']};border:1px solid {c['grid']};"
            f"font-family:{_TABLE_FONT_STACK};color:{c['ink']};"
            f"max-width:100%;overflow-x:auto'>"
            f"{''.join(header_parts)}"
            f"<table style='border-collapse:collapse;min-width:{min_width};"
            f"font-size:12.5px;line-height:1.45;font-variant-numeric:tabular-nums'>"
            f"{thead_html}<tbody>{''.join(body_rows)}</tbody></table></div>"
        )

    def _repr_html_(self) -> str:
        return self.to_html()

    def __repr__(self) -> str:
        prefix = f"{self.title}\n" if self.title else ""
        return f"{prefix}{self.frame!r}"


def render_table(
    frame: pl.DataFrame,
    *,
    title: str | None = None,
    subtitle: str | None = None,
    column_labels: Mapping[str, str] | None = None,
    formats: Mapping[str, str | Callable[[Any], str]] | None = None,
    align: Mapping[str, TableAlign] | None = None,
    highlight_rows: Sequence[int] | None = None,
    badge_columns: Mapping[str, Mapping[str, tuple[str, str]]] | None = None,
    wrap_columns: Collection[str] | None = None,
    key_column: str | None = None,
    theme: ThemeName | None = None,
) -> HtmlTable:
    """Wrap a Polars DataFrame as an HTML table for notebook display."""
    if theme is not None:
        validate_theme(theme)
    return HtmlTable(
        frame=frame,
        title=title,
        subtitle=subtitle,
        column_labels=dict(column_labels) if column_labels else {},
        formats=dict(formats) if formats else {},
        align=dict(align) if align else {},
        highlight_rows=tuple(highlight_rows) if highlight_rows else (),
        badge_columns={k: dict(v) for k, v in badge_columns.items()} if badge_columns else {},
        wrap_columns=frozenset(wrap_columns) if wrap_columns else frozenset(),
        key_column=key_column,
        theme=theme,
    )


@dataclass(frozen=True)
class QuantileSplitEvaluation:
    """Inverse-transformed split frames, baseline benchmark, and quantile calibration."""

    val_actual: pl.DataFrame | None
    test_actual: pl.DataFrame
    test_median: pl.DataFrame
    val_forecast: QuantileForecast | None
    test_forecast: QuantileForecast
    baselines: pl.DataFrame
    quantile_calibration: pl.DataFrame
    calibrated_forecast: QuantileForecast | None = None


def _format_duration(delta: timedelta) -> str:
    total_seconds = max(0, int(delta.total_seconds()))
    days, rem = divmod(total_seconds, 86_400)
    hours, rem = divmod(rem, 3_600)
    minutes, seconds = divmod(rem, 60)
    if days > 0:
        return f"{days}d {hours}h"
    if hours > 0:
        return f"{hours}h {minutes:02d}m"
    if minutes > 0:
        return f"{minutes}m {seconds:02d}s"
    return f"{seconds}s"


def build_sid_labels(alerts: pl.DataFrame, *, max_len: int = 42) -> dict[str, str]:
    """Map each canonical signature key to ``'SID <key>: <description>'``."""
    validate_positive_int(max_len, "max_len")
    if alerts.is_empty() or "SID" not in alerts.columns:
        return {}
    sig_keys = normalize_signature_keys(alerts)
    if "Description" not in alerts.columns:
        return {str(sid): f"SID {sid}" for sid in sig_keys.drop_nulls().unique().to_list()}

    ranked = (
        pl.DataFrame(
            {
                "SID": sig_keys,
                "Description": alerts["Description"].cast(pl.String),
            }
        )
        .lazy()
        .filter(pl.col("SID").is_not_null())
        .group_by("SID", "Description")
        .agg(pl.len().alias("_n"))
        .sort(["SID", "_n", "Description"], descending=[False, True, False])
        .group_by("SID", maintain_order=True)
        .first()
        .collect()
    )
    labels: dict[str, str] = {}
    for sid, desc, _ in ranked.iter_rows():
        if desc:
            labels[str(sid)] = f"SID {sid}: {truncate_text(str(desc), max_len)}"
        else:
            labels[str(sid)] = f"SID {sid}"
    return labels


def _longest_zero_run(is_zero: NDArray[np.bool_]) -> tuple[int, int, int]:
    """Return ``(length, start_idx, end_idx)`` of the longest consecutive True run."""
    best_len = 0
    best_start = -1
    best_end = -1
    cur_start = -1
    for idx, flag in enumerate(is_zero):
        if bool(flag):
            if cur_start < 0:
                cur_start = idx
            run_len = idx - cur_start + 1
            if run_len > best_len:
                best_len = run_len
                best_start = cur_start
                best_end = idx
        else:
            cur_start = -1
    return best_len, best_start, best_end


def summarize_capture(
    alerts: pl.DataFrame,
    grouped_df: pl.DataFrame,
    freq: Frequency,
) -> pl.DataFrame:
    """Produce an EDA profile table for a parsed NIDS capture."""
    if alerts.is_empty():
        return pl.DataFrame([("Raw alerts", "0")], schema=["Metric", "Value"], orient="row")

    min_ts = alerts["Date"].min()
    max_ts = alerts["Date"].max()
    if isinstance(min_ts, datetime) and isinstance(max_ts, datetime):
        span_text = f"{min_ts:%Y-%m-%d %H:%M} → {max_ts:%Y-%m-%d %H:%M}"
        duration_text = _format_duration(max_ts - min_ts)
    else:
        span_text = "-"
        duration_text = "-"

    n_alerts = len(alerts)
    n_sids = int(normalize_signature_keys(alerts).drop_nulls().n_unique())

    sid_cols = [col for col in grouped_df.columns if col != "Date"]
    n_buckets = len(grouped_df)
    if n_buckets > 0 and sid_cols:
        totals = grouped_df.select(sid_cols).to_numpy().sum(axis=1)
        is_empty = totals <= 0.0
        empty_count = int(is_empty.sum())
        empty_pct = 100.0 * empty_count / n_buckets
        longest_len, start_i, end_i = _longest_zero_run(is_empty)
        unit = "h" if freq == "h" else "d"
        if longest_len > 0 and "Date" in grouped_df.columns:
            gap_start = grouped_df["Date"][start_i]
            gap_end = grouped_df["Date"][end_i]
            gap_text = (
                f"{longest_len}{unit} ({gap_start:%Y-%m-%d %H:%M} → {gap_end:%Y-%m-%d %H:%M})"
                if isinstance(gap_start, datetime) and isinstance(gap_end, datetime)
                else f"{longest_len}{unit}"
            )
        else:
            gap_text = "None"
    else:
        empty_count = 0
        empty_pct = 0.0
        gap_text = "None"

    prio_parts: list[str] = []
    if "Priority" in alerts.columns:
        prio_counts = (
            alerts.group_by(pl.col("Priority").cast(pl.String).fill_null("unknown"))
            .agg(pl.len().alias("n"))
            .sort("Priority")
        )
        for prio, cnt in prio_counts.iter_rows():
            prio_parts.append(f"P{prio}: {cnt:,} ({100.0 * cnt / n_alerts:.1f}%)")
    prio_text = " | ".join(prio_parts) if prio_parts else "-"

    src_n = (
        int(alerts["IPsrc"].cast(pl.String).drop_nulls().n_unique())
        if "IPsrc" in alerts.columns
        else 0
    )
    dst_n = (
        int(alerts["IPdst"].cast(pl.String).drop_nulls().n_unique())
        if "IPdst" in alerts.columns
        else 0
    )
    all_hosts = (
        int(
            pl.concat(
                [
                    alerts["IPsrc"].cast(pl.String).drop_nulls(),
                    alerts["IPdst"].cast(pl.String).drop_nulls(),
                ]
            ).n_unique()
        )
        if "IPsrc" in alerts.columns and "IPdst" in alerts.columns
        else 0
    )
    all_ports = (
        int(
            pl.concat(
                [
                    alerts["Psrc"].cast(pl.String).drop_nulls(),
                    alerts["Pdst"].cast(pl.String).drop_nulls(),
                ]
            ).n_unique()
        )
        if "Psrc" in alerts.columns and "Pdst" in alerts.columns
        else 0
    )

    freq_label = "Hourly (1h)" if freq == "h" else "Daily (1d)"
    rows = [
        ("Capture span", f"{span_text} ({duration_text})"),
        ("Raw alerts", f"{n_alerts:,}"),
        ("Unique signatures (SIDs)", f"{n_sids:,}"),
        ("Aggregation grid", f"{freq_label}, {n_buckets:,} regular buckets"),
        ("Empty / silent buckets", f"{empty_count:,} / {n_buckets:,} ({empty_pct:.1f}%)"),
        ("Longest silent gap", gap_text),
        ("Priority breakdown", prio_text),
        ("Unique hosts (src / dst / total)", f"{src_n:,} / {dst_n:,} / {all_hosts:,}"),
        ("Unique ports", f"{all_ports:,}"),
    ]
    return pl.DataFrame(rows, schema=["Metric", "Value"], orient="row")


def top_sids_table(
    alerts: pl.DataFrame,
    *,
    top_n: int = 10,
    selection_end: datetime | None = None,
) -> pl.DataFrame:
    """Return top-N signatures with descriptions, priorities, and traffic share."""
    validate_positive_int(top_n, "top_n")
    schema: dict[str, pl.DataType] = {
        "SID": pl.String(),
        "Priority": pl.String(),
        "Description": pl.String(),
        "Alerts": pl.Int64(),
        "Share (%)": pl.Float64(),
        "Unique Sources": pl.Int64(),
        "Unique Targets": pl.Int64(),
    }
    if alerts.is_empty():
        return pl.DataFrame(schema=schema)

    subset = alerts.filter(pl.col("Date") <= selection_end) if selection_end is not None else alerts
    if subset.is_empty():
        return pl.DataFrame(schema=schema)

    total = float(len(subset))
    sig_keys = normalize_signature_keys(subset)
    return (
        subset.with_columns(sig_keys.alias("SID"))
        .lazy()
        .with_columns(
            pl.col("Priority").cast(pl.String).alias("Priority"),
            pl.col("Description").cast(pl.String).alias("Description"),
        )
        .group_by("SID")
        .agg(
            pl.col("Priority").drop_nulls().min().fill_null("-").alias("Priority"),
            pl.col("Description").drop_nulls().first().fill_null("-").alias("Description"),
            pl.len().cast(pl.Int64).alias("Alerts"),
            (100.0 * pl.len() / total).round(2).alias("Share (%)"),
            pl.col("IPsrc").drop_nulls().n_unique().cast(pl.Int64).alias("Unique Sources"),
            pl.col("IPdst").drop_nulls().n_unique().cast(pl.Int64).alias("Unique Targets"),
        )
        .sort(["Alerts", "SID"], descending=[True, False])
        .head(top_n)
        .collect()
    )


def _pinball_loss(
    y_true: NDArray[np.float64],
    y_pred: NDArray[np.float64],
    tau: float,
) -> float:
    err = y_true - y_pred
    return float(np.mean(np.where(err >= 0.0, tau * err, (tau - 1.0) * err)))


def evaluate_quantile_split(
    model: QuantileForecaster,
    split: SupervisedSplit,
    scaler: ArcsinhScaler,
    sids: Sequence[str],
    *,
    extra_predictions: Mapping[str, NDArray[np.float64]] | None = None,
) -> QuantileSplitEvaluation:
    """Inverse-transform forecasts into Polars frames and compute baseline/quantile metrics."""
    sid_list = list(sids)
    q_test = predict_quantile_forecaster(model, split.test_x).inverse_transform(scaler)
    y_true = scaler.inverse_transform(split.test_y)
    train_true = scaler.inverse_transform(split.train_y)
    pers_pred = scaler.inverse_transform(split.test_x[:, -1, :])

    val_forecast: QuantileForecast | None = None
    val_actual: pl.DataFrame | None = None
    calibrated_forecast: QuantileForecast | None = None
    if split.val_x is not None and split.val_y is not None and split.val_index is not None:
        val_forecast = predict_quantile_forecaster(model, split.val_x).inverse_transform(scaler)
        val_true = scaler.inverse_transform(split.val_y)
        val_actual = with_date_column(split.val_index, val_true, sid_list)
        calibrated_forecast = calibrate_quantile_aci(
            val_true,
            val_forecast,
            y_true,
            q_test,
            scaler=scaler,
        )

    test_actual = with_date_column(split.test_index, y_true, sid_list)
    test_median = with_date_column(split.test_index, q_test.median, sid_list)

    mean_pred = np.broadcast_to(train_true.mean(axis=0, keepdims=True), y_true.shape)
    median_pred = np.broadcast_to(np.median(train_true, axis=0, keepdims=True), y_true.shape)
    zero_pred = np.zeros_like(y_true)

    pers_rmse = compute_rmse(y_true, pers_pred)
    candidates: list[tuple[str, NDArray[np.float64]]] = [
        ("QuantileForecaster (q50)", q_test.median),
        ("Persistence y(t-1)", pers_pred),
        ("Train Mean", mean_pred),
        ("Train Median", median_pred),
        ("All-Zero", zero_pred),
    ]
    if extra_predictions:
        for label, preds in extra_predictions.items():
            candidates.append((label, np.asarray(preds, dtype=np.float64)))

    baseline_rows: list[dict[str, Any]] = []
    for label, pred_arr in candidates:
        rmse_val = compute_rmse(y_true, pred_arr)
        mae_val = float(np.mean(np.abs(y_true - pred_arr)))
        skill = 100.0 * (1.0 - rmse_val / pers_rmse) if pers_rmse > 0.0 else 0.0
        baseline_rows.append(
            {
                "Model": label,
                "RMSE": round(rmse_val, 3),
                "MAE": round(mae_val, 3),
                "Skill vs. Persistence (%)": round(skill, 1),
            }
        )
    baselines = pl.DataFrame(baseline_rows)

    nz_mask = y_true > 0.0
    has_nz = bool(nz_mask.any())
    cal_rows: list[dict[str, Any]] = []
    for level in q_test.levels:
        q_pred = q_test.level(level)
        emp_cov = 100.0 * float(np.mean(y_true <= q_pred + 1e-9))
        nz_cov = (
            100.0 * float(np.mean(y_true[nz_mask] <= q_pred[nz_mask] + 1e-9)) if has_nz else emp_cov
        )
        nom_cov = 100.0 * level
        row_dict: dict[str, Any] = {
            "Quantile": f"q{round(level * 100):02d}",
            "Nominal (%)": round(nom_cov, 1),
            "Empirical (%)": round(emp_cov, 2),
            "Non-Zero (%)": round(nz_cov, 2),
            "Gap (pp)": round(emp_cov - nom_cov, 2),
            "Pinball Loss": round(_pinball_loss(y_true, q_pred, level), 4),
        }
        if calibrated_forecast is not None:
            q_cal = calibrated_forecast.level(level)
            cal_cov = 100.0 * float(np.mean(y_true <= q_cal + 1e-9))
            row_dict["ACI-CQR (%)"] = round(cal_cov, 2)
        cal_rows.append(row_dict)
    quantile_calibration = pl.DataFrame(cal_rows)

    return QuantileSplitEvaluation(
        val_actual=val_actual,
        test_actual=test_actual,
        test_median=test_median,
        val_forecast=val_forecast,
        test_forecast=q_test,
        baselines=baselines,
        quantile_calibration=quantile_calibration,
        calibrated_forecast=calibrated_forecast,
    )


def summarize_conformal(
    result: ConformalResult,
    *,
    config: ConformalConfig,
    freq: Frequency,
    cal_dates: pl.Series | None = None,
    alerts: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Summarize conformal calibration health, regime occupancy, and anomaly rates."""
    sid_cols = [col for col in result.sid_p_values.columns if col != "Date"]
    n_test = len(result.sid_p_values)
    n_sids = len(sid_cols)
    n_cal = len(cal_dates) if cal_dates is not None else 0

    rows: list[tuple[str, str]] = [
        (
            "Settings",
            f"mode={config.calibration_mode}, alpha={config.alpha:g}, "
            f"combination={config.combination}, fdr_control={config.fdr_control}, "
            f"decay={config.decay:g}",
        ),
        ("Validation calibration buckets", f"{n_cal:,}"),
    ]

    eff_m = float(n_cal)
    if config.regime_aware and freq == "h" and cal_dates is not None and n_cal > 0:
        hours = cal_dates.dt.hour()
        active_n = int(((hours >= 8) & (hours < 20)).sum())
        quiet_n = n_cal - active_n
        active_ok = active_n >= config.min_regime_samples
        quiet_ok = quiet_n >= config.min_regime_samples
        status = (
            "active in both regimes"
            if active_ok and quiet_ok
            else f"partial/pooled fallback (< min_regime_samples={config.min_regime_samples})"
        )
        rows.append(
            (
                "Diurnal regime calibration",
                f"active(08-19h)={active_n}, quiet(20-07h)={quiet_n} -> {status}",
            )
        )
        if active_ok and quiet_ok:
            eff_m = float(min(active_n, quiet_n))
    else:
        mode = "disabled (pooled)" if not config.regime_aware else f"pooled (freq={freq!r})"
        rows.append(("Diurnal regime calibration", mode))

    resolved_eff_m = (
        result.min_effective_calibration if result.min_effective_calibration > 0.0 else eff_m
    )
    if resolved_eff_m > 0.0:
        min_rank_p = 1.0 / (resolved_eff_m + 1.0)
        bh_target = (
            config.alpha / float(max(1, n_sids)) if config.fdr_control == "bh" else config.alpha
        )
        if config.calibration_mode == "pooled":
            tail_note = (
                f"exact finite-sample ranks (m_eff={resolved_eff_m:,.0f}; no tail extrapolation)"
                if min_rank_p <= bh_target
                else (
                    f"exact finite-sample ranks (m_eff={resolved_eff_m:,.0f}; "
                    f"requires >= {math.ceil(1.0 / config.alpha)} cal buckets/regime for BH rank-1)"
                )
            )
        else:
            tail_note = (
                "discrete rank + tail"
                if min_rank_p <= bh_target
                else "tail extrapolation needed for p <= target"
            )
        rows.append(
            (
                "Initial rank p-value floor 1/(m+1)",
                f"{min_rank_p:.5f} vs target={bh_target:.5f} ({tail_note})",
            )
        )

    flagged_sids = len(result.anomalies)
    total_windows = sum(len(ws) for ws in result.anomalies.values())
    win_unit = "window" if total_windows == 1 else "windows"
    rows.append(
        (
            "Flagged SIDs / anomaly windows",
            f"{flagged_sids} / {n_sids} ({total_windows} {win_unit})",
        )
    )

    if n_test > 0 and n_sids > 0:
        dates = result.sid_p_values["Date"].to_list()
        any_flagged = np.zeros(n_test, dtype=bool)
        total_flagged_cells = 0
        sid_bucket_counts: list[tuple[int, str]] = []
        for sid, windows in result.anomalies.items():
            sid_hits = 0
            for idx, ts in enumerate(dates):
                if any(w.start <= ts < w.end for w in windows):
                    any_flagged[idx] = True
                    sid_hits += 1
            total_flagged_cells += sid_hits
            sid_bucket_counts.append((sid_hits, sid))

        any_count = int(any_flagged.sum())
        global_count = int((result.global_p_values <= config.alpha).sum())
        e_thresh = 1.0 / config.alpha
        global_e_hits = int((result.global_e_values >= e_thresh).sum())
        cusum_hits = int((result.cusum_e_values >= e_thresh).sum())
        max_e_raw = result.global_e_values.max() if not result.global_e_values.is_empty() else None
        max_e = float(max_e_raw) if isinstance(max_e_raw, int | float) else 1.0
        max_c_raw = result.cusum_e_values.max() if not result.cusum_e_values.is_empty() else None
        max_cusum = float(max_c_raw) if isinstance(max_c_raw, int | float) else 1.0

        rows.append(
            (
                "Extrapolated flags (ad-hoc tail)",
                f"{result.extrapolated_flag_count:,} / {total_flagged_cells:,} flagged cells",
            )
        )
        rows.append(
            (
                "Test buckets with >=1 SID anomaly",
                f"{any_count:,} / {n_test:,} ({100.0 * any_count / n_test:.1f}%)",
            )
        )
        rows.append(
            (
                f"Sensor-wide {config.combination} p <= alpha",
                f"{global_count:,} / {n_test:,} ({100.0 * global_count / n_test:.1f}%)",
            )
        )
        rows.append(
            (
                f"Direct conformal E-value >= {e_thresh:g}",
                f"{global_e_hits:,} / {n_test:,} (peak E = {max_e:.2f})",
            )
        )
        rows.append(
            (
                f"Conformal CUSUM e-detector >= {e_thresh:g}",
                f"{cusum_hits:,} / {n_test:,} (peak M = {max_cusum:,.2f})",
            )
        )

        if sid_bucket_counts:
            sid_bucket_counts.sort(key=lambda item: (-item[0], item[1]))
            labels = build_sid_labels(alerts, max_len=34) if alerts is not None else {}
            top_text = "; ".join(
                f"{labels.get(sid, f'SID {sid}')} ({cnt})" for cnt, sid in sid_bucket_counts[:3]
            )
            rows.append(("Most frequently anomalous SIDs", top_text))

    return pl.DataFrame(rows, schema=["Metric", "Value"], orient="row")


def summarize_escalation(
    alerts: pl.DataFrame,
    *,
    risk_scores: pl.Series,
    anomalies: Mapping[str, Sequence[AnomalyWindow]] | None = None,
    test_start: datetime | None = None,
    risk_threshold: float = 0.52,
    priority1_floor: float = 0.0,
) -> pl.DataFrame:
    """Break down test-horizon alert escalations by trigger source."""
    validate_non_negative_float(risk_threshold, "risk_threshold")
    validate_non_negative_float(priority1_floor, "priority1_floor")
    if len(risk_scores) != len(alerts):
        msg = f"Length mismatch between alerts ({len(alerts)}) and risk_scores ({len(risk_scores)})"
        raise ValueError(msg)
    empty_schema: dict[str, pl.DataType] = {
        "Trigger": pl.String(),
        "Alerts": pl.Int64(),
        "Share of Test (%)": pl.Float64(),
    }
    if alerts.is_empty():
        return pl.DataFrame(schema=empty_schema)

    work = alerts.with_columns(risk_scores.cast(pl.Float64).alias("_risk"))
    if test_start is not None:
        work = work.filter(pl.col("Date") >= test_start)
    work = work.sort("Date", maintain_order=True)
    n_test = len(work)
    if n_test == 0:
        return pl.DataFrame(schema=empty_schema)

    by_risk, by_conformal, by_p1 = _compute_escalation_masks(
        work,
        anomalies=anomalies,
        risk_threshold=risk_threshold,
        priority1_floor=priority1_floor,
    )
    union_mask = by_risk | by_conformal | by_p1
    suppressed = n_test - int(union_mask.sum())

    rows = [
        (f"Risk >= {risk_threshold:.2f}", int(by_risk.sum())),
        ("Conformal SID window", int(by_conformal.sum())),
        (f"Priority-1 floor (>= {priority1_floor:.2f})", int(by_p1.sum())),
        ("Escalated (union)", int(union_mask.sum())),
        ("Suppressed background", suppressed),
    ]
    return pl.DataFrame(
        [
            {
                "Trigger": label,
                "Alerts": count,
                "Share of Test (%)": round(100.0 * count / n_test, 2),
            }
            for label, count in rows
        ]
    )


def summarize_split(
    top_df: pl.DataFrame,
    split: SupervisedSplit,
    alerts: pl.DataFrame,
    *,
    lookback: int,
) -> pl.DataFrame:
    """Summarize chronological Train / Validation / Test spans, bucket counts, and alert shares."""
    validate_positive_int(lookback, "lookback")
    schema: dict[str, pl.DataType] = {
        "Split": pl.String(),
        "Date Span": pl.String(),
        "Buckets": pl.Int64(),
        "Supervised Windows": pl.Int64(),
        "Raw Alerts": pl.Int64(),
        "Alert Share (%)": pl.Float64(),
    }
    if top_df.is_empty() or split.test_index.is_empty():
        return pl.DataFrame(schema=schema)

    test_start = split.test_index[0]
    val_start = split.val_index[0] if split.val_index is not None else test_start
    total_alerts = float(len(alerts)) if not alerts.is_empty() else 0.0

    def _span_str(dates: pl.Series) -> str:
        if dates.is_empty():
            return "-"
        start_dt = dates[0]
        end_dt = dates[-1]
        if isinstance(start_dt, datetime) and isinstance(end_dt, datetime):
            return f"{start_dt:%Y-%m-%d %H:%M} → {end_dt:%Y-%m-%d %H:%M}"
        return f"{start_dt} → {end_dt}"

    train_dates = top_df.filter(pl.col("Date") < val_start)["Date"]
    train_alerts = alerts.filter(pl.col("Date") < val_start).height if not alerts.is_empty() else 0
    rows: list[dict[str, Any]] = [
        {
            "Split": f"Train (+{lookback} warmup)",
            "Date Span": _span_str(train_dates),
            "Buckets": len(train_dates),
            "Supervised Windows": int(split.train_y.shape[0]),
            "Raw Alerts": train_alerts,
            "Alert Share (%)": round(100.0 * train_alerts / total_alerts, 1)
            if total_alerts > 0.0
            else 0.0,
        }
    ]
    if split.val_index is not None and split.val_y is not None:
        val_alerts = (
            alerts.filter((pl.col("Date") >= val_start) & (pl.col("Date") < test_start)).height
            if not alerts.is_empty()
            else 0
        )
        rows.append(
            {
                "Split": "Validation",
                "Date Span": _span_str(split.val_index),
                "Buckets": len(split.val_index),
                "Supervised Windows": int(split.val_y.shape[0]),
                "Raw Alerts": val_alerts,
                "Alert Share (%)": round(100.0 * val_alerts / total_alerts, 1)
                if total_alerts > 0.0
                else 0.0,
            }
        )

    test_alerts = alerts.filter(pl.col("Date") >= test_start).height if not alerts.is_empty() else 0
    rows.append(
        {
            "Split": "Test",
            "Date Span": _span_str(split.test_index),
            "Buckets": len(split.test_index),
            "Supervised Windows": int(split.test_y.shape[0]),
            "Raw Alerts": test_alerts,
            "Alert Share (%)": round(100.0 * test_alerts / total_alerts, 1)
            if total_alerts > 0.0
            else 0.0,
        }
    )
    return pl.DataFrame(rows, schema=schema)


def summarize_risk_quality(
    alerts: pl.DataFrame,
    *,
    risk_scores: pl.Series,
    behavioral_scores: pl.Series | None = None,
    sid_p_values: pl.DataFrame | None = None,
    freq: Frequency = "h",
    test_start: datetime | None = None,
    risk_threshold: float = 0.52,
    weights: RiskWeights | None = None,
) -> pl.DataFrame:
    """Evaluate bypass-free RBA prioritization quality (AUROC, AUPRC, behavioral lift, hubs).

    Audits continuous risk ranking strictly without the deterministic Priority-1 floor
    bypass (Arp et al., USENIX Security 2022; Uetz et al., CATS 2026) and reports causal
    infrastructure hubs automatically excluded from episode bridging.
    """
    validate_non_negative_float(risk_threshold, "risk_threshold")
    if len(risk_scores) != len(alerts):
        msg = f"Length mismatch between alerts ({len(alerts)}) and risk_scores ({len(risk_scores)})"
        raise ValueError(msg)
    if behavioral_scores is not None and len(behavioral_scores) != len(alerts):
        msg = (
            f"Length mismatch between alerts ({len(alerts)}) "
            f"and behavioral_scores ({len(behavioral_scores)})"
        )
        raise ValueError(msg)
    if alerts.is_empty():
        return pl.DataFrame(schema={"Metric": pl.String(), "Value": pl.String()})

    resolved_weights = RiskWeights() if weights is None else weights
    behav_weight_sum = (
        resolved_weights.variety_1h
        + resolved_weights.peer_fan_1h
        + resolved_weights.accumulation_1m
        + resolved_weights.rarity_1d
        + resolved_weights.conformal_surprise
    )
    resolved_behav: pl.Series | None = behavioral_scores
    if resolved_behav is None and behav_weight_sum > 0.0:
        resolved_behav = score_alert_risk(
            alerts,
            sid_p_values=sid_p_values,
            freq=freq,
            weights=replace(resolved_weights, rule_level=0.0),
        )

    work_cols: list[pl.Expr | pl.Series] = [risk_scores.cast(pl.Float64).alias("_risk")]
    if resolved_behav is not None:
        work_cols.append(resolved_behav.cast(pl.Float64).alias("_behav"))
    work = alerts.with_columns(work_cols)
    if test_start is not None:
        work = work.filter(pl.col("Date") >= test_start)
    if work.is_empty():
        return pl.DataFrame(schema={"Metric": pl.String(), "Value": pl.String()})

    p1_mask = np.asarray(
        (work["Priority"].cast(pl.String) == "1").fill_null(False).to_numpy(), dtype=bool
    )
    r_vals = np.asarray(work["_risk"].to_numpy(), dtype=np.float64)

    n_total = len(p1_mask)
    n_p1 = int(p1_mask.sum())
    n_non_p1 = n_total - n_p1
    rows: list[tuple[str, str]] = [
        ("Test Priority-1 prevalence", f"{n_p1:,} / {n_total:,} ({100.0 * n_p1 / n_total:.1f}%)"),
    ]

    if n_p1 > 0 and n_non_p1 > 0:
        full_auroc = float(roc_auc_score(p1_mask, r_vals))
        full_auprc = float(average_precision_score(p1_mask, r_vals))
        if resolved_behav is not None:
            b_vals = np.asarray(work["_behav"].to_numpy(), dtype=np.float64)
            behav_txt = f"{float(roc_auc_score(p1_mask, b_vals)):.4f}"
        else:
            behav_txt = "N/A (rule_level=100%)"
        p1_risk_only = 100.0 * float((r_vals[p1_mask] >= risk_threshold).mean())
        non_p1_esc = 100.0 * float((r_vals[~p1_mask] >= risk_threshold).mean())

        k20 = max(1, round(0.20 * n_total))
        top20_idx = np.argsort(-r_vals, kind="mergesort")[:k20]
        top20_rec = 100.0 * float(p1_mask[top20_idx].sum()) / float(n_p1)
        top20_prec = 100.0 * float(p1_mask[top20_idx].mean())

        rows.extend(
            [
                ("Full RBA AUROC / AUPRC (bypass-free)", f"{full_auroc:.4f} / {full_auprc:.4f}"),
                ("Behavioral-only AUROC (rule_level=0)", behav_txt),
                (
                    f"Risk-only escalation (risk >= {risk_threshold:.2f})",
                    f"{p1_risk_only:.1f}% P1 recall vs. {non_p1_esc:.1f}% non-P1 escalation",
                ),
                (
                    "Top-20% risk queue (threshold-free)",
                    f"{top20_rec:.1f}% P1 recall · {top20_prec:.1f}% P1 precision",
                ),
            ]
        )
    else:
        rows.append(("Full RBA AUROC / AUPRC (bypass-free)", "N/A (single priority class in test)"))

    hubs = sorted(detect_infrastructure_hubs(alerts, before=test_start))
    if hubs:
        preview = ", ".join(hubs[:5])
        suffix = f" (+{len(hubs) - 5} more)" if len(hubs) > 5 else ""
        hub_txt = f"{len(hubs)} auto-excluded ({preview}{suffix})"
    else:
        hub_txt = "0 (multicast/broadcast IPs still excluded)"
    rows.append(("Causal infrastructure hubs", hub_txt))

    return pl.DataFrame(rows, schema=["Metric", "Value"], orient="row")


def format_episodes_table(
    episodes: pl.DataFrame,
    *,
    top_n: int = 10,
    max_descriptions: int = 2,
) -> pl.DataFrame:
    """Format top correlated attack episodes as a concise SOC triage table."""
    validate_positive_int(top_n, "top_n")
    validate_positive_int(max_descriptions, "max_descriptions")
    schema: dict[str, pl.DataType] = {
        "Start Time": pl.String(),
        "Duration": pl.String(),
        "Alerts": pl.Int64(),
        "P1 Alerts": pl.Int64(),
        "Max Risk": pl.Float64(),
        "Min Priority": pl.String(),
        "Hosts": pl.Int64(),
        "SIDs": pl.Int64(),
        "Kill Chain": pl.String(),
        "Top Descriptions": pl.String(),
    }
    if episodes.is_empty():
        return pl.DataFrame(schema=schema)

    short_tactic: dict[str, str] = {
        "Reconnaissance": "Recon",
        "Initial Access": "Init Access",
        "Execution": "Execution",
        "Privilege Escalation": "Priv Esc",
        "Lateral Movement": "Lateral",
        "Command & Control": "C2",
        "Exfiltration / Impact": "Exfil/Impact",
    }

    rows: list[dict[str, Any]] = []
    for row in episodes.head(top_n).iter_rows(named=True):
        start_ts = row["start_time"]
        end_ts = row["end_time"]
        start_str = f"{start_ts:%Y-%m-%d %H:%M:%S}" if isinstance(start_ts, datetime) else "-"
        dur_str = (
            _format_duration(end_ts - start_ts)
            if isinstance(start_ts, datetime) and isinstance(end_ts, datetime)
            else "-"
        )
        descs = row.get("descriptions") or []
        desc_text = " | ".join(str(d) for d in descs[:max_descriptions])
        if len(descs) > max_descriptions:
            desc_text = f"{desc_text} (+{len(descs) - max_descriptions} more)"

        tactics = row.get("tactics") or []
        if tactics:
            seen_t: list[str] = []
            for t in tactics:
                short = short_tactic.get(str(t), str(t))
                if not seen_t or seen_t[-1] != short:
                    seen_t.append(short)
            kc_text = " → ".join(seen_t[:3])
            if len(seen_t) > 3:
                kc_text = f"{kc_text} (+{len(seen_t) - 3})"
        else:
            kc_text = "-"

        if "host_count" in row and row["host_count"] is not None:
            hosts_n = int(row["host_count"])
        else:
            hosts_n = len(set(row.get("IPsrc") or []) | set(row.get("IPdst") or []))

        rows.append(
            {
                "Start Time": start_str,
                "Duration": dur_str,
                "Alerts": int(row["alert_count"]),
                "P1 Alerts": int(row["priority1_count"]),
                "Max Risk": round(float(row["max_risk"]), 3),
                "Min Priority": str(row["min_priority"]),
                "Hosts": hosts_n,
                "SIDs": len(set(row.get("sid_sequence") or [])),
                "Kill Chain": kc_text,
                "Top Descriptions": desc_text or "-",
            }
        )
    return pl.DataFrame(rows, schema=schema)
