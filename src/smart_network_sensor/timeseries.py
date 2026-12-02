"""Time-series aggregation, causal scaling, and supervised framing for NIDS alerts."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal, Self

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.preprocessing import MinMaxScaler

type Frequency = Literal["D", "h"]

_VALID_FREQUENCIES: Final[tuple[Frequency, ...]] = ("D", "h")
_SINH_CLIP: Final[float] = 80.0


@dataclass(frozen=True)
class SupervisedSplit:
    """Chronological train/(optional val)/test arrays shaped for sequence forecasting."""

    train_x: NDArray[np.float64]
    train_y: NDArray[np.float64]
    test_x: NDArray[np.float64]
    test_y: NDArray[np.float64]
    test_index: pd.DatetimeIndex
    val_x: NDArray[np.float64] | None = None
    val_y: NDArray[np.float64] | None = None
    val_index: pd.DatetimeIndex | None = None


class ArcsinhScaler:
    """Causal mean-anchored ``arcsinh`` scaler for sparse, heavy-tailed count series.

    Preserves linear resolution near zero while compressing multi-order-of-magnitude
    alert bursts logarithmically without saturating bounded activation ranges. All-zero
    training series safely receive ``min_scale`` instead of dividing by zero.
    """

    def __init__(self, *, min_scale: float = 1.0, clip_non_negative: bool = True) -> None:
        if (
            isinstance(min_scale, bool)
            or not isinstance(min_scale, int | float)
            or not math.isfinite(min_scale)
            or min_scale <= 0.0
        ):
            msg = f"min_scale must be a finite number > 0, got {min_scale!r}"
            raise ValueError(msg)
        if not isinstance(clip_non_negative, bool):
            msg = f"clip_non_negative must be a bool, got {clip_non_negative!r}"
            raise ValueError(msg)
        self.min_scale = float(min_scale)
        self.clip_non_negative = clip_non_negative
        self.scales_: NDArray[np.float64] = np.empty(0, dtype=np.float64)

    def fit(self, values: pd.DataFrame | NDArray[np.float64]) -> Self:
        """Estimate per-feature scales from training observations."""
        array = _validate_2d_scale_input(values)
        col_means = np.nanmean(np.abs(array), axis=0)
        self.scales_ = np.ascontiguousarray(
            np.maximum(col_means, self.min_scale),
            dtype=np.float64,
        )
        return self

    def transform(self, values: pd.DataFrame | NDArray[np.float64]) -> NDArray[np.float64]:
        """Apply ``arcsinh(x / scale)`` elementwise."""
        if self.scales_.size == 0:
            msg = "ArcsinhScaler must be fitted before calling transform"
            raise ValueError(msg)
        array = np.asarray(values, dtype=np.float64)
        if array.ndim != 2 or array.shape[1] != self.scales_.shape[0]:
            msg = (
                f"Expected 2D array with {self.scales_.shape[0]} features, got shape {array.shape}"
            )
            raise ValueError(msg)
        return np.ascontiguousarray(np.arcsinh(array / self.scales_), dtype=np.float64)

    def fit_transform(self, values: pd.DataFrame | NDArray[np.float64]) -> NDArray[np.float64]:
        """Fit scales on ``values`` and return ``arcsinh``-scaled array."""
        return self.fit(values).transform(values)

    def inverse_transform(self, values: pd.DataFrame | NDArray[np.float64]) -> NDArray[np.float64]:
        """Invert ``arcsinh`` scaling back to raw count units."""
        if self.scales_.size == 0:
            msg = "ArcsinhScaler must be fitted before calling inverse_transform"
            raise ValueError(msg)
        array = np.asarray(values, dtype=np.float64)
        if array.ndim != 2 or array.shape[1] != self.scales_.shape[0]:
            msg = (
                f"Expected 2D array with {self.scales_.shape[0]} features, got shape {array.shape}"
            )
            raise ValueError(msg)
        clamped = np.clip(array, -_SINH_CLIP, _SINH_CLIP)
        inv = self.scales_ * np.sinh(clamped)
        if self.clip_non_negative:
            inv = np.where(inv < 0.0, 0.0, inv)
        return np.ascontiguousarray(inv, dtype=np.float64)


def _validate_positive_int(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        msg = f"{name} must be >= 1, got {value}"
        raise ValueError(msg)


def _validate_alerts(alerts: pd.DataFrame) -> None:
    if alerts.empty:
        msg = "alerts must not be empty"
        raise ValueError(msg)
    missing = [col for col in ("Date", "SID") if col not in alerts.columns]
    if missing:
        msg = f"alerts is missing required columns: {', '.join(missing)}"
        raise ValueError(msg)
    if not pd.api.types.is_datetime64_any_dtype(alerts["Date"]):
        msg = f"alerts['Date'] must have a datetime dtype, got {alerts['Date'].dtype}"
        raise ValueError(msg)


def _validate_frequency(freq: Frequency) -> None:
    if freq not in _VALID_FREQUENCIES:
        msg = f"freq must be one of {_VALID_FREQUENCIES}, got {freq!r}"
        raise ValueError(msg)


def _validate_train_ratio(train_ratio: float) -> None:
    if isinstance(train_ratio, bool) or not 0.0 < train_ratio < 1.0:
        msg = f"train_ratio must be strictly between 0 and 1, got {train_ratio}"
        raise ValueError(msg)


def _validate_val_ratio(val_ratio: float, train_ratio: float) -> None:
    if (
        isinstance(val_ratio, bool)
        or not isinstance(val_ratio, int | float)
        or not math.isfinite(val_ratio)
        or val_ratio < 0.0
        or val_ratio >= 1.0
    ):
        msg = f"val_ratio must be in [0, 1), got {val_ratio}"
        raise ValueError(msg)
    if train_ratio + val_ratio >= 1.0:
        msg = f"train_ratio + val_ratio must be < 1.0, got {train_ratio + val_ratio}"
        raise ValueError(msg)


def _validate_sids_sequence(sids: Sequence[str], name: str) -> list[str]:
    if isinstance(sids, str | bytes):
        msg = f"{name} must be a sequence of SID strings, not a bare {type(sids).__name__}"
        raise TypeError(msg)
    return list(sids)


def _validate_2d_scale_input(values: pd.DataFrame | NDArray[np.float64]) -> NDArray[np.float64]:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
        msg = f"values must be a non-empty 2D array, got shape {array.shape}"
        raise ValueError(msg)
    if np.isnan(array).all(axis=0).any():
        msg = "values must not contain all-NaN feature columns"
        raise ValueError(msg)
    return array


def _compute_split_index(n_rows: int, train_ratio: float, *, subject: str) -> int:
    _validate_train_ratio(train_ratio)
    if n_rows < 2:
        msg = f"{subject} must contain at least 2 rows, got {n_rows}"
        raise ValueError(msg)
    split_idx = int(train_ratio * n_rows) + 1
    return min(max(split_idx, 1), n_rows - 1)


def _group_counts(
    dates: pd.Series,
    sids: pd.Series,
    freq: Frequency,
    *,
    bounds: tuple[pd.Timestamp, pd.Timestamp] | None = None,
) -> pd.DataFrame:
    buckets = dates.dt.floor(freq)
    grouped = pd.crosstab(buckets, sids).astype(np.float64)
    if grouped.empty:
        msg = "alerts contains no valid Date/SID rows"
        raise ValueError(msg)

    dt_index = pd.DatetimeIndex(grouped.index)
    start_ts = dt_index.min() if bounds is None else bounds[0]
    end_ts = dt_index.max() if bounds is None else bounds[1]
    regular_index = pd.date_range(
        start=start_ts,
        end=end_ts,
        freq=freq,
        tz=dt_index.tz,
        name=dt_index.name or "Date",
    )
    return grouped.reindex(regular_index, fill_value=0.0)


def aggregate_by_sid(
    alerts: pd.DataFrame,
    *,
    min_periods: int = 100,
) -> tuple[pd.DataFrame, Frequency]:
    """Aggregate alert counts per SID onto a complete daily or hourly grid."""
    _validate_alerts(alerts)
    _validate_positive_int(min_periods, "min_periods")

    normalized_sids = alerts["SID"].astype("string")
    freq: Frequency = "D"
    grouped = _group_counts(alerts["Date"], normalized_sids, freq)
    if len(grouped) < min_periods:
        freq = "h"
        grouped = _group_counts(alerts["Date"], normalized_sids, freq)
    return grouped, freq


def select_top_sids(
    alerts: pd.DataFrame,
    freq: Frequency,
    n_sids: int,
) -> tuple[pd.DataFrame, list[str]]:
    """Aggregate counts for the top-N most frequent SIDs on a complete regular grid."""
    _validate_alerts(alerts)
    _validate_frequency(freq)
    _validate_positive_int(n_sids, "n_sids")

    normalized_sids = alerts["SID"].astype("string")
    valid_mask = alerts["Date"].notna() & normalized_sids.notna()
    if not bool(valid_mask.any()):
        msg = "alerts contains no valid Date/SID rows"
        raise ValueError(msg)

    counts = normalized_sids[valid_mask].value_counts()
    counts = counts[counts > 0]
    top_sids = [str(sid) for sid in counts.head(n_sids).index.tolist()]
    if not top_sids:
        msg = "alerts contains no valid Date/SID rows"
        raise ValueError(msg)

    valid_floored = alerts.loc[valid_mask, "Date"].dt.floor(freq)
    bounds = (valid_floored.min(), valid_floored.max())
    mask = valid_mask & normalized_sids.isin(top_sids)
    grouped = _group_counts(alerts.loc[mask, "Date"], normalized_sids[mask], freq, bounds=bounds)
    top_df = grouped.reindex(columns=pd.Index(top_sids, name="SID"), fill_value=0.0)
    return top_df, top_sids


def split_train_test(
    frame: pd.DataFrame,
    *,
    train_ratio: float = 0.5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a chronological DataFrame into train and test slices using .iloc."""
    split_idx = _compute_split_index(len(frame), train_ratio, subject="frame")
    return frame.iloc[:split_idx].copy(), frame.iloc[split_idx:].copy()


def scale_series(
    values: pd.DataFrame | NDArray[np.float64],
) -> tuple[MinMaxScaler, NDArray[np.float64]]:
    """Scale a 2D feature matrix to [0, 1] using MinMaxScaler."""
    array = _validate_2d_scale_input(values)

    # Fit on a NumPy array so inverse_transform on ndarray predictions emits no
    # scikit-learn feature-name warnings.
    scaler = MinMaxScaler(feature_range=(0.0, 1.0))
    scaled = np.asarray(scaler.fit_transform(array), dtype=np.float64)
    return scaler, scaled


def series_to_supervised(
    data: NDArray[np.float64],
    sids: Sequence[str],
    *,
    n_in: int = 1,
    n_out: int = 1,
    dropnan: bool = True,
) -> pd.DataFrame:
    """Frame a multivariate time series as lagged (X, y) supervised columns."""
    _validate_positive_int(n_in, "n_in")
    _validate_positive_int(n_out, "n_out")
    sid_list = _validate_sids_sequence(sids, "sids")

    array = np.asarray(data, dtype=np.float64)
    if array.ndim not in (1, 2):
        msg = f"data must be a 1D or 2D array, got {array.ndim}D"
        raise ValueError(msg)

    n_vars = 1 if array.ndim == 1 else array.shape[1]
    if n_vars < 1:
        msg = "data must contain at least 1 feature column"
        raise ValueError(msg)
    if len(sid_list) != n_vars:
        msg = f"Length of sids ({len(sid_list)}) must match feature count ({n_vars})"
        raise ValueError(msg)

    base_frame = pd.DataFrame(array)
    cols: list[pd.DataFrame] = []
    names: list[str] = []

    for lag in range(n_in, 0, -1):
        cols.append(base_frame.shift(lag))
        names.extend(f"{sid}(t-{lag})" for sid in sid_list)

    for step in range(n_out):
        cols.append(base_frame.shift(-step))
        suffix = "(t)" if step == 0 else f"(t+{step})"
        names.extend(f"{sid}{suffix}" for sid in sid_list)

    reframed = pd.concat(cols, axis=1)
    reframed.columns = pd.Index(names)
    if dropnan:
        reframed = reframed.dropna()
    return reframed


def _validate_top_frame(
    top_df: pd.DataFrame,
    top_sids: Sequence[str],
    *,
    min_rows: int,
) -> tuple[NDArray[np.float64], list[str], pd.DatetimeIndex]:
    expected_sids = _validate_sids_sequence(top_sids, "top_sids")
    if not expected_sids:
        msg = "top_sids must not be empty"
        raise ValueError(msg)

    actual_columns = list(top_df.columns)
    if actual_columns != expected_sids:
        msg = (
            "top_df columns must match top_sids in length and order: "
            f"got {actual_columns!r}, expected {expected_sids!r}"
        )
        raise ValueError(msg)

    if not isinstance(top_df.index, pd.DatetimeIndex):
        msg = f"top_df must have a DatetimeIndex, got {type(top_df.index).__name__}"
        raise TypeError(msg)

    dt_index = top_df.index
    if dt_index.isna().any() or not dt_index.is_monotonic_increasing or dt_index.has_duplicates:
        msg = "top_df index must be strictly increasing without duplicate timestamps"
        raise ValueError(msg)

    if len(top_df) < min_rows:
        msg = (
            f"top_df must contain at least {min_rows} rows to yield valid "
            f"supervised samples, got {len(top_df)}"
        )
        raise ValueError(msg)

    raw_array = _validate_2d_scale_input(top_df)
    return raw_array, expected_sids, dt_index


def prepare_lstm_split(
    top_df: pd.DataFrame,
    top_sids: Sequence[str],
    *,
    train_ratio: float = 0.5,
    n_in: int = 1,
) -> tuple[MinMaxScaler, SupervisedSplit]:
    """Split chronologically, fit MinMaxScaler on train only, and shape 3D sequences."""
    _validate_train_ratio(train_ratio)
    _validate_positive_int(n_in, "n_in")
    raw_array, expected_sids, dt_index = _validate_top_frame(top_df, top_sids, min_rows=n_in + 2)

    raw_reframed = series_to_supervised(raw_array, expected_sids, n_in=n_in, n_out=1, dropnan=True)
    split_idx = _compute_split_index(len(raw_reframed), train_ratio, subject="supervised samples")
    positions = raw_reframed.index.to_numpy(dtype=np.intp)
    last_train_row = int(positions[split_idx - 1])

    scaler, _ = scale_series(raw_array[: last_train_row + 1])
    scaled = np.asarray(scaler.transform(raw_array), dtype=np.float64)
    reframed = series_to_supervised(scaled, expected_sids, n_in=n_in, n_out=1, dropnan=True)
    values = reframed.to_numpy(dtype=np.float64)

    train, test = values[:split_idx], values[split_idx:]
    n_features = len(expected_sids)

    train_x = np.ascontiguousarray(
        train[:, :-n_features].reshape((train.shape[0], n_in, n_features)),
        dtype=np.float64,
    )
    train_y = np.ascontiguousarray(train[:, -n_features:], dtype=np.float64)
    test_x = np.ascontiguousarray(
        test[:, :-n_features].reshape((test.shape[0], n_in, n_features)),
        dtype=np.float64,
    )
    test_y = np.ascontiguousarray(test[:, -n_features:], dtype=np.float64)

    test_positions = positions[split_idx:]
    test_index = dt_index.take(test_positions)
    return scaler, SupervisedSplit(
        train_x=train_x,
        train_y=train_y,
        test_x=test_x,
        test_y=test_y,
        test_index=test_index,
    )


def prepare_forecast_split(
    top_df: pd.DataFrame,
    top_sids: Sequence[str],
    *,
    lookback: int = 24,
    train_ratio: float = 0.5,
    val_ratio: float = 0.15,
) -> tuple[ArcsinhScaler, SupervisedSplit]:
    """Create a leak-free train/(optional val)/test split with causal ``ArcsinhScaler``."""
    _validate_train_ratio(train_ratio)
    _validate_val_ratio(val_ratio, train_ratio)
    _validate_positive_int(lookback, "lookback")
    min_samples = 3 if val_ratio > 0.0 else 2
    raw_array, expected_sids, dt_index = _validate_top_frame(
        top_df,
        top_sids,
        min_rows=lookback + min_samples,
    )

    raw_reframed = series_to_supervised(
        raw_array,
        expected_sids,
        n_in=lookback,
        n_out=1,
        dropnan=True,
    )
    n_samples = len(raw_reframed)
    if n_samples < min_samples:
        msg = f"supervised samples must contain at least {min_samples} rows, got {n_samples}"
        raise ValueError(msg)

    positions = raw_reframed.index.to_numpy(dtype=np.intp)
    if val_ratio > 0.0:
        train_end_idx = max(1, min(round(train_ratio * n_samples), n_samples - 2))
        val_count = max(1, round(val_ratio * n_samples))
        val_end_idx = min(train_end_idx + val_count, n_samples - 1)
    else:
        train_end_idx = _compute_split_index(n_samples, train_ratio, subject="supervised samples")
        val_end_idx = train_end_idx

    last_train_row = int(positions[train_end_idx - 1])
    scaler = ArcsinhScaler(min_scale=1.0, clip_non_negative=True).fit(
        raw_array[: last_train_row + 1]
    )
    scaled = scaler.transform(raw_array)
    reframed = series_to_supervised(scaled, expected_sids, n_in=lookback, n_out=1, dropnan=True)
    values = reframed.to_numpy(dtype=np.float64)
    n_features = len(expected_sids)

    def _slice_xy(chunk: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        x_arr = np.ascontiguousarray(
            chunk[:, :-n_features].reshape((chunk.shape[0], lookback, n_features)),
            dtype=np.float64,
        )
        y_arr = np.ascontiguousarray(chunk[:, -n_features:], dtype=np.float64)
        return x_arr, y_arr

    train_x, train_y = _slice_xy(values[:train_end_idx])
    test_x, test_y = _slice_xy(values[val_end_idx:])
    test_index = dt_index.take(positions[val_end_idx:])

    if val_end_idx > train_end_idx:
        val_x, val_y = _slice_xy(values[train_end_idx:val_end_idx])
        val_index: pd.DatetimeIndex | None = dt_index.take(positions[train_end_idx:val_end_idx])
    else:
        val_x = None
        val_y = None
        val_index = None

    return scaler, SupervisedSplit(
        train_x=train_x,
        train_y=train_y,
        test_x=test_x,
        test_y=test_y,
        test_index=test_index,
        val_x=val_x,
        val_y=val_y,
        val_index=val_index,
    )
