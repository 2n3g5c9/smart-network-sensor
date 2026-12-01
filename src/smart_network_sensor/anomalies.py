"""Anomaly window detection and meta-alert aggregation for NIDS alerts."""

import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import timedelta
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


def _non_null_frozenset(values: Iterable[object]) -> frozenset[object]:
    return frozenset(value for value in values if not _is_missing(value))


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

    timestamps = [pd.Timestamp(ts) for ts in errors.index]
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

        for pos, idx in enumerate(timestamps):
            existing = anomalies.get(sid_str)
            if existing and existing[-1].end >= idx:
                continue
            if not (float(values[pos]) > threshold):
                continue

            end_ts = idx + min_window
            for next_pos in range(pos + 1, len(timestamps)):
                if abs(float(values[next_pos])) > threshold:
                    end_ts = max(end_ts, timestamps[next_pos])
                else:
                    break
            anomalies.setdefault(sid_str, []).append(AnomalyWindow(start=idx, end=end_ts))

    return anomalies


def _empty_meta_alerts() -> pd.DataFrame:
    empty_index = pd.MultiIndex.from_tuples([], names=list(_META_INDEX_COLUMNS))
    return pd.DataFrame(columns=list(META_ALERT_COLUMNS), index=empty_index)


def aggregate_meta_alerts(
    alerts: pd.DataFrame,
    anomalies: Mapping[str, Sequence[AnomalyWindow]],
) -> pd.DataFrame:
    """Aggregate raw alerts falling inside detected anomaly windows into meta-alerts."""
    _validate_alerts_frame(alerts)
    if alerts.empty or not anomalies:
        return _empty_meta_alerts()

    alert_frames: list[pd.DataFrame] = []
    seen_windows: set[AnomalyWindow] = set()
    required_cols = list(_REQUIRED_ALERT_COLUMNS)
    index_cols = list(_META_INDEX_COLUMNS)

    for windows in anomalies.values():
        for window in windows:
            if window in seen_windows:
                continue
            seen_windows.add(window)

            mask = (alerts["Date"] > window.start) & (alerts["Date"] < window.end)
            subset = alerts.loc[mask]
            if subset.empty:
                continue

            deduped = subset.loc[:, required_cols].drop_duplicates()
            if deduped.empty:
                continue

            grouped = deduped.groupby(index_cols, sort=False, observed=True)
            aggregated = pd.DataFrame(
                {col: grouped[col].agg(_non_null_frozenset) for col in META_ALERT_COLUMNS}
            )
            if not aggregated.empty:
                alert_frames.append(aggregated)

    if not alert_frames:
        return _empty_meta_alerts()

    combined = pd.concat(alert_frames)
    return combined.reset_index().drop_duplicates().set_index(index_cols).sort_index()


def _collect_non_null_strings(column: Iterable[object]) -> list[str]:
    values: list[str] = []
    for entry in column:
        if isinstance(entry, str | bytes) or not isinstance(entry, Iterable):
            if not _is_missing(entry):
                values.append(str(entry))
            continue
        values.extend(str(item) for item in entry if not _is_missing(item))
    return values


def _top_k_by_frequency(values: Sequence[str], top_k: int) -> list[str]:
    counts = Counter(values)
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return [value for value, _ in ranked[:top_k]]


def summarize_meta_alerts(
    raw_alerts: pd.DataFrame,
    meta_alerts: pd.DataFrame,
    *,
    top_k: int = 5,
) -> AlertSummary:
    """Compute alert compression ratio, unique spotted hosts/ports, and top IPs."""
    _validate_positive_int(top_k, "top_k")

    raw_test_alerts = len(raw_alerts) // 2
    meta_alert_count = len(meta_alerts)
    compression_ratio = (
        100.0 * (1.0 - meta_alert_count / raw_test_alerts) if raw_test_alerts > 0 else 0.0
    )

    if meta_alerts.empty:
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

    ip_src_list = _collect_non_null_strings(meta_alerts["IPsrc"])
    ip_dst_list = _collect_non_null_strings(meta_alerts["IPdst"])
    p_src_list = _collect_non_null_strings(meta_alerts["Psrc"])
    p_dst_list = _collect_non_null_strings(meta_alerts["Pdst"])

    spotted_machines = len(set(ip_src_list) | set(ip_dst_list))
    spotted_ports = len(set(p_src_list) | set(p_dst_list))
    most_aggressive = _top_k_by_frequency(ip_src_list, top_k)
    most_targeted = _top_k_by_frequency(ip_dst_list, top_k)

    return AlertSummary(
        raw_test_alerts=raw_test_alerts,
        meta_alert_count=meta_alert_count,
        compression_ratio=compression_ratio,
        spotted_machines=spotted_machines,
        spotted_ports=spotted_ports,
        most_aggressive_machines=most_aggressive,
        most_targeted_machines=most_targeted,
    )
