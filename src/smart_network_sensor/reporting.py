"""Diagnostic tables, forecast benchmarks, and SOC reporting helpers for NIDS notebooks."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from smart_network_sensor.anomalies import AnomalyWindow, _is_missing, _validate_positive_int
from smart_network_sensor.conformal import ConformalConfig, ConformalResult
from smart_network_sensor.model import (
    QuantileForecast,
    QuantileForecaster,
    compute_rmse,
    predict_quantile_forecaster,
)
from smart_network_sensor.timeseries import ArcsinhScaler, Frequency, SupervisedSplit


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
    test_rmse: float
    test_mae: float


def configure_notebook_display(
    *,
    max_cols: int = -1,
    width: int = 140,
    max_str_len: int = 72,
    max_rows: int = 12,
) -> None:
    """Configure Polars table formatting so security columns stay visible in notebooks."""
    pl.Config.set_tbl_cols(max_cols)
    pl.Config.set_tbl_width_chars(width)
    pl.Config.set_fmt_str_lengths(max_str_len)
    pl.Config.set_tbl_rows(max_rows)


def _truncate_text(text: str, max_len: int) -> str:
    if len(text) <= max_len:
        return text
    if max_len <= 1:
        return text[:max_len]
    return f"{text[: max_len - 1].rstrip()}…"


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
    """Map each SID to a concise human-readable label ``'SID <id>: <description>'``."""
    _validate_positive_int(max_len, "max_len")
    if alerts.is_empty() or "SID" not in alerts.columns:
        return {}
    if "Description" not in alerts.columns:
        return {
            str(sid): f"SID {sid}"
            for sid in alerts["SID"].cast(pl.String).drop_nulls().unique().to_list()
        }

    ranked = (
        alerts.lazy()
        .select(
            pl.col("SID").cast(pl.String).alias("SID"),
            pl.col("Description").cast(pl.String).alias("Description"),
        )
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
            labels[str(sid)] = f"SID {sid}: {_truncate_text(str(desc), max_len)}"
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
    """Produce a domain-focused EDA profile table for a parsed NIDS capture."""
    if alerts.is_empty():
        return pl.DataFrame([("Raw alerts", "0")], schema=["Metric", "Value"], orient="row")

    min_ts = alerts["Date"].min()
    max_ts = alerts["Date"].max()
    if isinstance(min_ts, datetime) and isinstance(max_ts, datetime):
        span_text = f"{min_ts:%Y-%m-%d %H:%M} → {max_ts:%Y-%m-%d %H:%M}"
        duration_text = _format_duration(max_ts - min_ts)
    else:
        span_text = "—"
        duration_text = "—"

    n_alerts = len(alerts)
    n_sids = int(alerts["SID"].cast(pl.String).drop_nulls().n_unique())

    # Grid completeness & longest consecutive outage/empty run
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

    # Priority distribution
    prio_parts: list[str] = []
    if "Priority" in alerts.columns:
        prio_counts = (
            alerts.group_by(pl.col("Priority").cast(pl.String).fill_null("unknown"))
            .agg(pl.len().alias("n"))
            .sort("Priority")
        )
        for prio, cnt in prio_counts.iter_rows():
            prio_parts.append(f"P{prio}: {cnt:,} ({100.0 * cnt / n_alerts:.1f}%)")
    prio_text = " | ".join(prio_parts) if prio_parts else "—"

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
    _validate_positive_int(top_n, "top_n")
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
    return (
        subset.lazy()
        .with_columns(
            pl.col("SID").cast(pl.String).alias("SID"),
            pl.col("Priority").cast(pl.String).fill_null("—").alias("Priority"),
            pl.col("Description").cast(pl.String).fill_null("—").alias("Description"),
        )
        .group_by("SID")
        .agg(
            pl.col("Priority").min().alias("Priority"),
            pl.col("Description").drop_nulls().first().alias("Description"),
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
    if split.val_x is not None and split.val_y is not None and split.val_index is not None:
        val_forecast = predict_quantile_forecaster(model, split.val_x).inverse_transform(scaler)
        val_true = scaler.inverse_transform(split.val_y)
        val_actual = pl.concat(
            [split.val_index.alias("Date").to_frame(), pl.from_numpy(val_true, schema=sid_list)],
            how="horizontal",
        )

    test_actual = pl.concat(
        [split.test_index.alias("Date").to_frame(), pl.from_numpy(y_true, schema=sid_list)],
        how="horizontal",
    )
    test_median = pl.concat(
        [split.test_index.alias("Date").to_frame(), pl.from_numpy(q_test.median, schema=sid_list)],
        how="horizontal",
    )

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

    cal_rows: list[dict[str, Any]] = []
    for level in q_test.levels:
        q_pred = q_test.level(level)
        emp_cov = 100.0 * float(np.mean(y_true <= q_pred + 1e-9))
        nom_cov = 100.0 * level
        cal_rows.append(
            {
                "Quantile": f"q{round(level * 100):02d}",
                "Nominal (%)": round(nom_cov, 1),
                "Empirical (%)": round(emp_cov, 2),
                "Gap (pp)": round(emp_cov - nom_cov, 2),
                "Pinball Loss": round(_pinball_loss(y_true, q_pred, level), 4),
            }
        )
    quantile_calibration = pl.DataFrame(cal_rows)

    return QuantileSplitEvaluation(
        val_actual=val_actual,
        test_actual=test_actual,
        test_median=test_median,
        val_forecast=val_forecast,
        test_forecast=q_test,
        baselines=baselines,
        quantile_calibration=quantile_calibration,
        test_rmse=compute_rmse(y_true, q_test.median),
        test_mae=float(np.mean(np.abs(y_true - q_test.median))),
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
            f"alpha={config.alpha:g}, combination={config.combination}, "
            f"fdr_control={config.fdr_control}, decay={config.decay:g}",
        ),
        ("Validation calibration buckets", f"{n_cal:,}"),
    ]

    eff_m = n_cal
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
            eff_m = min(active_n, quiet_n)
    else:
        mode = "disabled (pooled)" if not config.regime_aware else f"pooled (freq={freq!r})"
        rows.append(("Diurnal regime calibration", mode))

    if eff_m > 0:
        min_rank_p = 1.0 / (eff_m + 1.0)
        tail_note = (
            "discrete rank + tail"
            if min_rank_p <= config.alpha
            else "tail extrapolation needed for p <= alpha"
        )
        rows.append(
            (
                "Initial rank p-value floor 1/(m+1)",
                f"{min_rank_p:.4f} vs alpha={config.alpha:g} ({tail_note})",
            )
        )

    flagged_sids = len(result.anomalies)
    total_windows = sum(len(ws) for ws in result.anomalies.values())
    rows.append(
        ("Flagged SIDs / anomaly windows", f"{flagged_sids} / {n_sids} ({total_windows} windows)")
    )

    if n_test > 0 and n_sids > 0:
        dates = result.sid_p_values["Date"].to_list()
        any_flagged = np.zeros(n_test, dtype=bool)
        sid_bucket_counts: list[tuple[int, str]] = []
        for sid, windows in result.anomalies.items():
            sid_hits = 0
            for idx, ts in enumerate(dates):
                if any(w.start <= ts < w.end for w in windows):
                    any_flagged[idx] = True
                    sid_hits += 1
            sid_bucket_counts.append((sid_hits, sid))

        any_count = int(any_flagged.sum())
        global_count = int((result.global_p_values <= config.alpha).sum())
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
    if alerts.is_empty():
        return pl.DataFrame(
            schema={"Trigger": pl.String(), "Alerts": pl.Int64(), "Share of Test (%)": pl.Float64()}
        )

    work = alerts.with_columns(risk_scores.cast(pl.Float64).alias("_risk"))
    if test_start is not None:
        work = work.filter(pl.col("Date") >= test_start)
    work = work.sort("Date", maintain_order=True)
    n_test = len(work)
    if n_test == 0:
        return pl.DataFrame(
            schema={"Trigger": pl.String(), "Alerts": pl.Int64(), "Share of Test (%)": pl.Float64()}
        )

    by_risk = (work["_risk"] >= risk_threshold).fill_null(False).to_numpy()
    by_p1 = (
        ((work["Priority"].cast(pl.String) == "1").fill_null(False))
        & ((work["_risk"] >= priority1_floor).fill_null(False))
    ).to_numpy()

    by_conformal = np.zeros(n_test, dtype=bool)
    if anomalies:
        dates_s = work["Date"]
        work_sids = work["SID"].cast(pl.String)
        has_no_nulls = dates_s.null_count() == 0
        for anom_sid, windows in anomalies.items():
            sid_str = str(anom_sid)
            for win in windows:
                if _is_missing(win.start) or _is_missing(win.end) or win.end <= win.start:
                    continue
                if has_no_nulls:
                    lo = int(dates_s.search_sorted(win.start, side="left"))
                    hi = int(dates_s.search_sorted(win.end, side="left"))
                    if lo < hi:
                        by_conformal[lo:hi] |= (
                            work_sids.slice(lo, hi - lo).eq(sid_str).fill_null(False).to_numpy()
                        )
                else:
                    by_conformal |= (
                        ((dates_s >= win.start) & (dates_s < win.end) & (work_sids == sid_str))
                        .fill_null(False)
                        .to_numpy()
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


def format_episodes_table(
    episodes: pl.DataFrame,
    *,
    top_n: int = 10,
    max_descriptions: int = 2,
) -> pl.DataFrame:
    """Format top correlated attack episodes as a concise SOC triage table."""
    _validate_positive_int(top_n, "top_n")
    _validate_positive_int(max_descriptions, "max_descriptions")
    schema: dict[str, pl.DataType] = {
        "start_time": pl.String(),
        "duration": pl.String(),
        "alerts": pl.Int64(),
        "p1_alerts": pl.Int64(),
        "max_risk": pl.Float64(),
        "min_prio": pl.String(),
        "srcs": pl.Int64(),
        "dsts": pl.Int64(),
        "sids": pl.Int64(),
        "top_descriptions": pl.String(),
    }
    if episodes.is_empty():
        return pl.DataFrame(schema=schema)

    rows: list[dict[str, Any]] = []
    for row in episodes.head(top_n).iter_rows(named=True):
        start_ts = row["start_time"]
        end_ts = row["end_time"]
        start_str = f"{start_ts:%Y-%m-%d %H:%M:%S}" if isinstance(start_ts, datetime) else "—"
        dur_str = (
            _format_duration(end_ts - start_ts)
            if isinstance(start_ts, datetime) and isinstance(end_ts, datetime)
            else "—"
        )
        descs = row.get("descriptions") or []
        desc_text = " | ".join(str(d) for d in descs[:max_descriptions])
        if len(descs) > max_descriptions:
            desc_text = f"{desc_text} (+{len(descs) - max_descriptions} more)"
        rows.append(
            {
                "start_time": start_str,
                "duration": dur_str,
                "alerts": int(row["alert_count"]),
                "p1_alerts": int(row["priority1_count"]),
                "max_risk": round(float(row["max_risk"]), 3),
                "min_prio": str(row["min_priority"]),
                "srcs": len(row.get("IPsrc") or []),
                "dsts": len(row.get("IPdst") or []),
                "sids": len(set(row.get("sid_sequence") or [])),
                "top_descriptions": desc_text or "—",
            }
        )
    return pl.DataFrame(rows, schema=schema)
