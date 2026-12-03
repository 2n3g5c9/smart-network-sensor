"""Anomaly window detection and meta-alert aggregation for NIDS alerts."""

import html
import math
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Final

import numpy as np
import polars as pl

from smart_network_sensor.timeseries import Frequency

META_ALERT_COLUMNS: Final[tuple[str, ...]] = (
    "Description",
    "Priority",
    "Date",
    "IPsrc",
    "Psrc",
    "IPdst",
    "Pdst",
)
_REQUIRED_ALERT_COLUMNS: Final[tuple[str, ...]] = (
    "Date",
    "Description",
    "Priority",
    "IPsrc",
    "Psrc",
    "IPdst",
    "Pdst",
)
_STRING_ALERT_COLUMNS: Final[tuple[str, ...]] = (
    "Description",
    "Priority",
    "IPsrc",
    "Psrc",
    "IPdst",
    "Pdst",
)
_SUMMARY_COLUMNS: Final[tuple[str, ...]] = ("IPsrc", "Psrc", "IPdst", "Pdst")
_VALID_FREQUENCIES: Final[tuple[Frequency, ...]] = ("D", "h")


@dataclass(frozen=True)
class AnomalyWindow:
    """Time interval where prediction residuals exceed the anomaly threshold."""

    start: datetime
    end: datetime


_SUMMARY_FONT_STACK: Final[str] = (
    "-apple-system,BlinkMacSystemFont,'SF Pro Text','Inter','Segoe UI',Helvetica,Arial,sans-serif"
)


def _render_kv_summary_html(
    frame: pl.DataFrame,
    *,
    title: str,
    subtitle: str | None = None,
) -> str:
    """Render a two-column Metric/Value Polars frame as a crisp editorial HTML table."""
    title_html = (
        f"<div style='font-size:14px;font-weight:700;color:#0F172A;line-height:1.3;"
        f"margin-bottom:2px'>{html.escape(title)}</div>"
    )
    subtitle_html = (
        f"<div style='font-size:12px;color:#64748B;line-height:1.35;margin-bottom:8px'>"
        f"{html.escape(subtitle)}</div>"
        if subtitle
        else ""
    )
    rows_html: list[str] = []
    for idx, (metric, value) in enumerate(frame.iter_rows()):
        row_bg = "#F8FAFC" if idx % 2 == 1 else "#FFFFFF"
        rows_html.append(
            f"<tr style='background:{row_bg};border-bottom:1px solid #EEF2F6'>"
            f"<th align='left' style='text-align:left;padding:7px 14px 7px 10px;"
            f"font-weight:600;color:#334155;white-space:nowrap'>"
            f"{html.escape(str(metric))}</th>"
            f"<td align='left' style='text-align:left;padding:7px 10px;color:#0F172A;"
            f"white-space:normal;word-break:break-word'>"
            f"{html.escape(str(value))}</td></tr>"
        )
    return (
        f"<div style='margin:8px 0 14px 0;font-family:{_SUMMARY_FONT_STACK};"
        f"color:#0F172A;max-width:100%;overflow-x:auto'>"
        f"{title_html}{subtitle_html}"
        "<table style='border-collapse:collapse;min-width:460px;font-size:12.5px;"
        "line-height:1.45;font-variant-numeric:tabular-nums'>"
        "<thead><tr style='background:#F8FAFC;border-bottom:2px solid #CBD5E1'>"
        "<th align='left' style='text-align:left;padding:7px 14px 7px 10px;"
        "font-size:11.5px;font-weight:600;color:#475569'>Metric</th>"
        "<th align='left' style='text-align:left;padding:7px 10px;"
        "font-size:11.5px;font-weight:600;color:#475569'>Value</th>"
        f"</tr></thead><tbody>{''.join(rows_html)}</tbody></table></div>"
    )


@dataclass(frozen=True)
class AlertSummary:
    """High-level compression and host statistics derived from meta-alerts."""

    raw_test_alerts: int
    meta_alert_count: int
    compression_ratio: float
    spotted_machines: int
    spotted_ports: int
    most_aggressive_machines: list[str]
    most_targeted_machines: list[str]

    def to_frame(self) -> pl.DataFrame:
        """Convert meta-alert summary metrics into a two-column Polars DataFrame."""
        rows = [
            ("Test-horizon raw alerts", f"{self.raw_test_alerts:,}"),
            ("Meta-alerts", f"{self.meta_alert_count:,}"),
            ("Compression ratio", f"{self.compression_ratio:.2f}%"),
            ("Spotted machines", f"{self.spotted_machines:,}"),
            ("Spotted ports", f"{self.spotted_ports:,}"),
            (
                "Most aggressive machines",
                ", ".join(self.most_aggressive_machines) or "—",
            ),
            (
                "Most targeted machines",
                ", ".join(self.most_targeted_machines) or "—",
            ),
        ]
        return pl.DataFrame(rows, schema=["Metric", "Value"], orient="row")

    def _repr_html_(self) -> str:
        return _render_kv_summary_html(
            self.to_frame(),
            title="Meta-Alert Summary",
            subtitle="Test-horizon alert compression and top involved hosts",
        )


def _validate_frequency(freq: Frequency) -> None:
    if freq not in _VALID_FREQUENCIES:
        msg = f"freq must be one of {_VALID_FREQUENCIES}, got {freq!r}"
        raise ValueError(msg)


def _validate_positive_float(value: float, name: str) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(value)
        or value <= 0.0
    ):
        msg = f"{name} must be a finite number > 0, got {value!r}"
        raise ValueError(msg)


def _validate_positive_int(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        msg = f"{name} must be an integer >= 1, got {value!r}"
        raise ValueError(msg)


def _validate_forecast_frames(actual: pl.DataFrame, predicted: pl.DataFrame) -> None:
    if "Date" not in actual.columns or not isinstance(actual.schema["Date"], pl.Datetime):
        actual_dtype = actual.schema.get("Date", "missing")
        msg = f"actual must contain a Datetime 'Date' column, got {actual_dtype}"
        raise TypeError(msg)
    if "Date" not in predicted.columns or not isinstance(predicted.schema["Date"], pl.Datetime):
        pred_dtype = predicted.schema.get("Date", "missing")
        msg = f"predicted must contain a Datetime 'Date' column, got {pred_dtype}"
        raise TypeError(msg)
    if actual.shape != predicted.shape:
        msg = f"Shape mismatch between actual {actual.shape} and predicted {predicted.shape}"
        raise ValueError(msg)
    if actual.columns != predicted.columns:
        msg = (
            f"Column mismatch between actual {actual.columns!r} and predicted {predicted.columns!r}"
        )
        raise ValueError(msg)
    if not actual["Date"].equals(predicted["Date"]):
        msg = "Date mismatch between actual and predicted"
        raise ValueError(msg)
    dates = actual["Date"]
    if dates.null_count() > 0 or not dates.is_sorted() or dates.n_unique() != len(dates):
        msg = (
            "actual 'Date' column must be strictly increasing without duplicate or null timestamps"
        )
        raise ValueError(msg)


def _validate_alerts_frame(alerts: pl.DataFrame) -> None:
    missing = [col for col in _REQUIRED_ALERT_COLUMNS if col not in alerts.columns]
    if missing:
        msg = f"alerts is missing required columns: {', '.join(missing)}"
        raise ValueError(msg)
    if not alerts.is_empty() and not isinstance(alerts.schema["Date"], pl.Datetime):
        msg = f"alerts['Date'] must have a datetime dtype, got {alerts.schema['Date']}"
        raise ValueError(msg)


def _is_missing(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, float | np.floating):
        return math.isnan(float(value))
    if isinstance(value, np.datetime64 | np.timedelta64):
        return bool(np.isnat(value))
    return False


def detect_anomalies(
    actual: pl.DataFrame,
    predicted: pl.DataFrame,
    freq: Frequency,
    *,
    sigma: float = 3.0,
) -> dict[str, list[AnomalyWindow]]:
    """Detect per-SID anomaly windows where residual error exceeds mean + sigma * std."""
    _validate_frequency(freq)
    _validate_positive_float(sigma, "sigma")
    _validate_forecast_frames(actual, predicted)

    anomalies: dict[str, list[AnomalyWindow]] = {}
    sid_cols = [col for col in actual.columns if col != "Date"]
    if actual.is_empty() or not sid_cols:
        return anomalies

    min_window = timedelta(hours=1) if freq == "h" else timedelta(days=1)
    timestamps: list[datetime] = actual["Date"].to_list()
    act_matrix = np.asarray(
        actual.select(pl.col(sid_cols).cast(pl.Float64)).to_numpy(order="c"),
        dtype=np.float64,
    )
    pred_matrix = np.asarray(
        predicted.select(pl.col(sid_cols).cast(pl.Float64)).to_numpy(order="c"),
        dtype=np.float64,
    )
    with np.errstate(invalid="ignore"):
        residual_matrix = act_matrix - pred_matrix

    for col_idx, sid in enumerate(sid_cols):
        values = residual_matrix[:, col_idx]
        if np.isinf(values).any():
            continue

        finite_values = values[~np.isnan(values)]
        if finite_values.size < 2 or float(finite_values.min()) == float(finite_values.max()):
            continue

        std_val = float(finite_values.std(ddof=1))
        threshold = float(finite_values.mean()) + sigma * std_val
        if not math.isfinite(std_val) or std_val == 0.0 or not math.isfinite(threshold):
            continue

        sid_windows: list[AnomalyWindow] = []
        for pos, idx in enumerate(timestamps):
            if sid_windows and sid_windows[-1].end >= idx:
                continue
            if not (float(values[pos]) > threshold):
                continue

            end_ts = idx + min_window
            for next_pos in range(pos + 1, len(timestamps)):
                if abs(float(values[next_pos])) > threshold:
                    end_ts = max(end_ts, timestamps[next_pos])
                else:
                    break
            sid_windows.append(AnomalyWindow(start=idx, end=end_ts))

        if sid_windows:
            anomalies[sid] = sid_windows

    return anomalies


def _meta_alert_schema(date_dtype: pl.DataType | None = None) -> dict[str, pl.DataType]:
    resolved_date = date_dtype if isinstance(date_dtype, pl.Datetime) else pl.Datetime("us")
    return {
        "Description": pl.String(),
        "Priority": pl.String(),
        "Date": pl.List(resolved_date),
        "IPsrc": pl.List(pl.String()),
        "Psrc": pl.List(pl.String()),
        "IPdst": pl.List(pl.String()),
        "Pdst": pl.List(pl.String()),
    }


def _empty_meta_alerts(date_dtype: pl.DataType | None = None) -> pl.DataFrame:
    return pl.DataFrame(schema=_meta_alert_schema(date_dtype))


def _normalize_alerts_strings(alerts: pl.DataFrame) -> pl.DataFrame:
    exprs: list[pl.Expr | pl.Series] = [pl.col("Date")]
    for col in _STRING_ALERT_COLUMNS:
        dtype = alerts.schema[col]
        if dtype == pl.Object:
            exprs.append(
                pl.Series(
                    col,
                    [None if _is_missing(v) else str(v) for v in alerts[col].to_list()],
                    dtype=pl.String,
                )
            )
        elif dtype.is_float():
            exprs.append(pl.col(col).fill_nan(None).cast(pl.String))
        else:
            exprs.append(pl.col(col).cast(pl.String))
    return alerts.select(exprs)


def _aggregate_window_slice(subset: pl.DataFrame) -> pl.DataFrame:
    return (
        subset.lazy()
        .filter(pl.col("Description").is_not_null() & pl.col("Priority").is_not_null())
        .group_by("Description", "Priority")
        .agg(
            pl.col("Date").drop_nulls().unique().sort(),
            pl.col("IPsrc", "Psrc", "IPdst", "Pdst").drop_nulls().unique().sort(),
        )
        .collect()
    )


def aggregate_meta_alerts(
    alerts: pl.DataFrame,
    anomalies: Mapping[str, Sequence[AnomalyWindow]],
) -> pl.DataFrame:
    """Aggregate raw alerts falling inside detected anomaly windows into meta-alerts."""
    _validate_alerts_frame(alerts)
    date_dtype = alerts.schema["Date"]
    if alerts.is_empty() or not anomalies:
        return _empty_meta_alerts(date_dtype)

    alerts_req = _normalize_alerts_strings(alerts)
    dates = alerts_req["Date"]
    is_sorted = dates.null_count() == 0 and dates.is_sorted()

    seen_windows: set[AnomalyWindow] = set()
    window_frames: list[pl.DataFrame] = []

    for windows in anomalies.values():
        for window in windows:
            if (
                _is_missing(window.start)
                or _is_missing(window.end)
                or window.end <= window.start
                or window in seen_windows
            ):
                continue
            seen_windows.add(window)

            if is_sorted:
                lo = int(dates.search_sorted(window.start, side="right"))
                hi = int(dates.search_sorted(window.end, side="left"))
                if lo >= hi:
                    continue
                subset = alerts_req.slice(lo, hi - lo)
            else:
                subset = alerts_req.filter(
                    (pl.col("Date") > window.start) & (pl.col("Date") < window.end)
                )
                if subset.is_empty():
                    continue

            agg_frame = _aggregate_window_slice(subset)
            if not agg_frame.is_empty():
                window_frames.append(agg_frame)

    if not window_frames:
        return _empty_meta_alerts(date_dtype)

    return (
        pl.concat(window_frames, how="vertical")
        .unique(maintain_order=True)
        .sort(["Description", "Priority"], maintain_order=True)
        .select(list(META_ALERT_COLUMNS))
    )


def _iter_non_null_strings(column: Iterable[object]) -> Iterator[str]:
    for entry in column:
        if isinstance(entry, str | bytes) or not isinstance(entry, Iterable):
            if not _is_missing(entry):
                yield str(entry)
            continue
        for item in entry:
            if not _is_missing(item):
                yield str(item)


def _explode_non_null_strings(series: pl.Series) -> pl.Series:
    if isinstance(series.dtype, pl.List):
        exploded = series.explode()
        if exploded.dtype.is_float():
            exploded = exploded.fill_nan(None)
        elif exploded.dtype == pl.Object:
            return pl.Series(
                series.name,
                list(_iter_non_null_strings(exploded.to_list())),
                dtype=pl.String,
            )
        return exploded.drop_nulls().cast(pl.String).alias(series.name)
    if series.dtype == pl.Object:
        return pl.Series(
            series.name,
            list(_iter_non_null_strings(series.to_list())),
            dtype=pl.String,
        )
    if series.dtype.is_float():
        series = series.fill_nan(None)
    return series.drop_nulls().cast(pl.String).alias(series.name)


def _top_k_strings(series: pl.Series, top_k: int) -> list[str]:
    if series.is_empty():
        return []
    col_name = series.name
    return (
        series.value_counts(name="count")
        .sort(["count", col_name], descending=[True, False])
        .head(top_k)[col_name]
        .to_list()
    )


def _summarize_hosts_and_ports(
    frame: pl.DataFrame,
    top_k: int,
) -> tuple[int, int, list[str], list[str]]:
    ip_src = _explode_non_null_strings(frame["IPsrc"])
    ip_dst = _explode_non_null_strings(frame["IPdst"])
    p_src = _explode_non_null_strings(frame["Psrc"])
    p_dst = _explode_non_null_strings(frame["Pdst"])

    spotted_machines = int(pl.concat([ip_src, ip_dst]).n_unique())
    spotted_ports = int(pl.concat([p_src, p_dst]).n_unique())
    most_aggressive = _top_k_strings(ip_src, top_k)
    most_targeted = _top_k_strings(ip_dst, top_k)
    return spotted_machines, spotted_ports, most_aggressive, most_targeted


def summarize_meta_alerts(
    raw_alerts: pl.DataFrame,
    meta_alerts: pl.DataFrame,
    *,
    top_k: int = 5,
    test_start: datetime | None = None,
) -> AlertSummary:
    """Compute alert compression ratio, unique spotted hosts/ports, and top IPs."""
    _validate_positive_int(top_k, "top_k")

    if test_start is None:
        raw_test_alerts = len(raw_alerts) // 2
    elif raw_alerts.is_empty():
        raw_test_alerts = 0
    else:
        if "Date" not in raw_alerts.columns:
            msg = "raw_alerts must contain a 'Date' column when test_start is provided"
            raise ValueError(msg)
        if not isinstance(raw_alerts.schema["Date"], pl.Datetime):
            msg = f"raw_alerts['Date'] must have a datetime dtype, got {raw_alerts.schema['Date']}"
            raise ValueError(msg)
        raw_test_alerts = int((raw_alerts["Date"] >= test_start).sum())

    meta_alert_count = len(meta_alerts)
    compression_ratio = (
        max(0.0, 100.0 * (1.0 - meta_alert_count / raw_test_alerts)) if raw_test_alerts > 0 else 0.0
    )

    if meta_alert_count == 0:
        return AlertSummary(
            raw_test_alerts=raw_test_alerts,
            meta_alert_count=0,
            compression_ratio=compression_ratio,
            spotted_machines=0,
            spotted_ports=0,
            most_aggressive_machines=[],
            most_targeted_machines=[],
        )

    missing = [col for col in _SUMMARY_COLUMNS if col not in meta_alerts.columns]
    if missing:
        msg = f"meta_alerts is missing required columns: {', '.join(missing)}"
        raise ValueError(msg)

    spotted_machines, spotted_ports, most_aggressive, most_targeted = _summarize_hosts_and_ports(
        meta_alerts,
        top_k,
    )

    return AlertSummary(
        raw_test_alerts=raw_test_alerts,
        meta_alert_count=meta_alert_count,
        compression_ratio=compression_ratio,
        spotted_machines=spotted_machines,
        spotted_ports=spotted_ports,
        most_aggressive_machines=most_aggressive,
        most_targeted_machines=most_targeted,
    )
