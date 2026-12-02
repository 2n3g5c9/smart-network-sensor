"""Anomaly window detection and meta-alert aggregation for NIDS alerts."""

import math
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Final

import numpy as np
import pandas as pd

from smart_network_sensor.timeseries import Frequency

META_ALERT_COLUMNS: Final[tuple[str, ...]] = ("Date", "IPsrc", "Psrc", "IPdst", "Pdst")
_META_INDEX_COLUMNS: Final[tuple[str, str]] = ("Description", "Priority")
_REQUIRED_ALERT_COLUMNS: Final[tuple[str, ...]] = (
    "Date",
    *_META_INDEX_COLUMNS,
    "IPsrc",
    "Psrc",
    "IPdst",
    "Pdst",
)
_SUMMARY_COLUMNS: Final[tuple[str, ...]] = ("IPsrc", "Psrc", "IPdst", "Pdst")
_VALID_FREQUENCIES: Final[tuple[Frequency, ...]] = ("D", "h")

type _MetaAlertRecord = tuple[
    object,
    object,
    frozenset[object],
    frozenset[object],
    frozenset[object],
    frozenset[object],
    frozenset[object],
]


@dataclass(frozen=True)
class AnomalyWindow:
    """Time interval where prediction residuals exceed the anomaly threshold."""

    start: pd.Timestamp
    end: pd.Timestamp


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


def _validate_forecast_frames(actual: pd.DataFrame, predicted: pd.DataFrame) -> None:
    if not isinstance(actual.index, pd.DatetimeIndex):
        msg = f"actual must have a DatetimeIndex, got {type(actual.index).__name__}"
        raise TypeError(msg)
    if not isinstance(predicted.index, pd.DatetimeIndex):
        msg = f"predicted must have a DatetimeIndex, got {type(predicted.index).__name__}"
        raise TypeError(msg)
    if actual.shape != predicted.shape:
        msg = f"Shape mismatch between actual {actual.shape} and predicted {predicted.shape}"
        raise ValueError(msg)
    if not actual.columns.equals(predicted.columns):
        msg = (
            f"Column mismatch between actual {list(actual.columns)!r} "
            f"and predicted {list(predicted.columns)!r}"
        )
        raise ValueError(msg)
    if not actual.index.equals(predicted.index):
        msg = "Index mismatch between actual and predicted"
        raise ValueError(msg)
    if (
        actual.index.isna().any()
        or not actual.index.is_monotonic_increasing
        or actual.index.has_duplicates
    ):
        msg = "actual index must be strictly increasing without duplicate or NaT timestamps"
        raise ValueError(msg)
    if actual.columns.has_duplicates or len({str(col) for col in actual.columns}) != len(
        actual.columns
    ):
        msg = "actual and predicted columns must be unique"
        raise ValueError(msg)


def _validate_alerts_frame(alerts: pd.DataFrame) -> None:
    if alerts.columns.has_duplicates:
        msg = "alerts columns must be unique"
        raise ValueError(msg)
    missing = [col for col in _REQUIRED_ALERT_COLUMNS if col not in alerts.columns]
    if missing:
        msg = f"alerts is missing required columns: {', '.join(missing)}"
        raise ValueError(msg)
    if not alerts.empty and not pd.api.types.is_datetime64_any_dtype(alerts["Date"]):
        msg = f"alerts['Date'] must have a datetime dtype, got {alerts['Date'].dtype}"
        raise ValueError(msg)


def _is_missing(value: object) -> bool:
    if value is None or value is pd.NA or value is pd.NaT:
        return True
    if isinstance(value, float | np.floating):
        return math.isnan(float(value))
    if isinstance(value, np.datetime64 | np.timedelta64):
        return bool(np.isnat(value))
    return False


def detect_anomalies(
    actual: pd.DataFrame,
    predicted: pd.DataFrame,
    freq: Frequency,
    *,
    sigma: float = 3.0,
) -> dict[str, list[AnomalyWindow]]:
    """Detect per-SID anomaly windows where residual error exceeds mean + sigma * std."""
    _validate_frequency(freq)
    _validate_positive_float(sigma, "sigma")
    _validate_forecast_frames(actual, predicted)

    anomalies: dict[str, list[AnomalyWindow]] = {}
    if actual.empty:
        return anomalies

    errors = actual.astype(np.float64).subtract(predicted.astype(np.float64))
    min_window = timedelta(hours=1) if freq == "h" else timedelta(days=1)

    timestamps: list[pd.Timestamp] = errors.index.tolist()
    for sid in errors.columns:
        sid_str = str(sid)
        values = errors[sid].to_numpy(dtype=np.float64, na_value=np.nan)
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
            anomalies[sid_str] = sid_windows

    return anomalies


def _empty_meta_alerts() -> pd.DataFrame:
    empty_index = pd.MultiIndex.from_tuples([], names=list(_META_INDEX_COLUMNS))
    return pd.DataFrame(columns=list(META_ALERT_COLUMNS), index=empty_index)


def _aggregate_window_slice(subset: pd.DataFrame) -> Iterator[_MetaAlertRecord]:
    grouped: dict[
        tuple[object, object],
        tuple[set[object], set[object], set[object], set[object], set[object]],
    ] = {}

    for date, desc, prio, ip_src, p_src, ip_dst, p_dst in zip(
        subset["Date"],
        subset["Description"],
        subset["Priority"],
        subset["IPsrc"],
        subset["Psrc"],
        subset["IPdst"],
        subset["Pdst"],
        strict=True,
    ):
        if _is_missing(desc) or _is_missing(prio):
            continue
        key = (desc, prio)
        buckets = grouped.get(key)
        if buckets is None:
            buckets = (set(), set(), set(), set(), set())
            grouped[key] = buckets
        if not _is_missing(date):
            buckets[0].add(date)
        if not _is_missing(ip_src):
            buckets[1].add(ip_src)
        if not _is_missing(p_src):
            buckets[2].add(p_src)
        if not _is_missing(ip_dst):
            buckets[3].add(ip_dst)
        if not _is_missing(p_dst):
            buckets[4].add(p_dst)

    for (desc, prio), (dates, ip_srcs, p_srcs, ip_dsts, p_dsts) in grouped.items():
        yield (
            desc,
            prio,
            frozenset(dates),
            frozenset(ip_srcs),
            frozenset(p_srcs),
            frozenset(ip_dsts),
            frozenset(p_dsts),
        )


def aggregate_meta_alerts(
    alerts: pd.DataFrame,
    anomalies: Mapping[str, Sequence[AnomalyWindow]],
) -> pd.DataFrame:
    """Aggregate raw alerts falling inside detected anomaly windows into meta-alerts."""
    _validate_alerts_frame(alerts)
    if alerts.empty or not anomalies:
        return _empty_meta_alerts()

    alerts_req = alerts.loc[:, list(_REQUIRED_ALERT_COLUMNS)]
    dates = alerts_req["Date"]
    is_sorted = bool(dates.is_monotonic_increasing)

    seen_windows: set[AnomalyWindow] = set()
    seen_records: set[_MetaAlertRecord] = set()
    records: list[_MetaAlertRecord] = []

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
                lo = int(dates.searchsorted(window.start, side="right"))
                hi = int(dates.searchsorted(window.end, side="left"))
                if lo >= hi:
                    continue
                subset = alerts_req.iloc[lo:hi]
            else:
                mask = (dates > window.start) & (dates < window.end)
                if not bool(mask.any()):
                    continue
                subset = alerts_req.loc[mask]

            for record in _aggregate_window_slice(subset):
                if record not in seen_records:
                    seen_records.add(record)
                    records.append(record)

    if not records:
        return _empty_meta_alerts()

    index = pd.MultiIndex.from_tuples(
        [(record[0], record[1]) for record in records],
        names=list(_META_INDEX_COLUMNS),
    )
    data = {
        col: [record[idx] for record in records]
        for idx, col in enumerate(META_ALERT_COLUMNS, start=2)
    }
    return pd.DataFrame(data, index=index).sort_index()


def _iter_non_null_strings(column: Iterable[object]) -> Iterator[str]:
    for entry in column:
        if isinstance(entry, str | bytes) or not isinstance(entry, Iterable):
            if not _is_missing(entry):
                yield str(entry)
            continue
        for item in entry:
            if not _is_missing(item):
                yield str(item)


def _top_k_by_frequency(counts: Counter[str], top_k: int) -> list[str]:
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return [value for value, _ in ranked[:top_k]]


def summarize_meta_alerts(
    raw_alerts: pd.DataFrame,
    meta_alerts: pd.DataFrame,
    *,
    top_k: int = 5,
    test_start: pd.Timestamp | datetime | None = None,
) -> AlertSummary:
    """Compute alert compression ratio, unique spotted hosts/ports, and top IPs."""
    _validate_positive_int(top_k, "top_k")

    if test_start is None:
        raw_test_alerts = len(raw_alerts) // 2
    elif raw_alerts.empty:
        raw_test_alerts = 0
    else:
        if "Date" not in raw_alerts.columns:
            msg = "raw_alerts must contain a 'Date' column when test_start is provided"
            raise ValueError(msg)
        if not pd.api.types.is_datetime64_any_dtype(raw_alerts["Date"]):
            msg = f"raw_alerts['Date'] must have a datetime dtype, got {raw_alerts['Date'].dtype}"
            raise ValueError(msg)
        raw_test_alerts = int((raw_alerts["Date"] >= pd.Timestamp(test_start)).sum())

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

    if meta_alerts.columns.has_duplicates:
        msg = "meta_alerts columns must be unique"
        raise ValueError(msg)
    missing = [col for col in _SUMMARY_COLUMNS if col not in meta_alerts.columns]
    if missing:
        msg = f"meta_alerts is missing required columns: {', '.join(missing)}"
        raise ValueError(msg)

    ip_src_counts = Counter(_iter_non_null_strings(meta_alerts["IPsrc"]))
    ip_dst_counts = Counter(_iter_non_null_strings(meta_alerts["IPdst"]))

    spotted_machines = len(ip_src_counts.keys() | ip_dst_counts.keys())
    spotted_ports = len(
        {
            *_iter_non_null_strings(meta_alerts["Psrc"]),
            *_iter_non_null_strings(meta_alerts["Pdst"]),
        }
    )
    most_aggressive = _top_k_by_frequency(ip_src_counts, top_k)
    most_targeted = _top_k_by_frequency(ip_dst_counts, top_k)

    return AlertSummary(
        raw_test_alerts=raw_test_alerts,
        meta_alert_count=meta_alert_count,
        compression_ratio=compression_ratio,
        spotted_machines=spotted_machines,
        spotted_ports=spotted_ports,
        most_aggressive_machines=most_aggressive,
        most_targeted_machines=most_targeted,
    )
