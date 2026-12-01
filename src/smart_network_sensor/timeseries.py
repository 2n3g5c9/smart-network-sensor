"""Time-series aggregation, scaling, and supervised framing for NIDS alerts."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.preprocessing import MinMaxScaler

type Frequency = Literal["D", "h"]

_VALID_FREQUENCIES: Final[tuple[Frequency, ...]] = ("D", "h")


@dataclass(frozen=True)
class SupervisedSplit:
    """Train/test arrays shaped for single-step LSTM sequence forecasting."""

    train_x: NDArray[np.float64]
    train_y: NDArray[np.float64]
    test_x: NDArray[np.float64]
    test_y: NDArray[np.float64]
    test_index: pd.DatetimeIndex


def _validate_positive_int(value: int, name: str) -> None:
    if isinstance(value, bool) or value < 1:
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


def _validate_sids_sequence(sids: Sequence[str], name: str) -> list[str]:
    if isinstance(sids, str | bytes):
        msg = f"{name} must be a sequence of SID strings, not a bare {type(sids).__name__}"
        raise TypeError(msg)
    return list(sids)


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
) -> pd.DataFrame:
    buckets = dates.dt.floor(freq)
    grouped = pd.crosstab(buckets, sids).astype(np.float64)
    if grouped.empty:
        msg = "alerts contains no valid Date/SID rows"
        raise ValueError(msg)
    return grouped


def aggregate_by_sid(
    alerts: pd.DataFrame,
    *,
    min_periods: int = 100,
) -> tuple[pd.DataFrame, Frequency]:
    """Aggregate alert counts per SID daily, falling back to hourly if sparse."""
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
    """Aggregate counts for the top-N most frequent SIDs with aligned column order."""
    _validate_alerts(alerts)
    _validate_frequency(freq)
    _validate_positive_int(n_sids, "n_sids")

    normalized_sids = alerts["SID"].astype("string")
    counts = normalized_sids[alerts["Date"].notna()].value_counts()
    counts = counts[counts > 0]
    top_sids = [str(sid) for sid in counts.head(n_sids).index.tolist()]
    if not top_sids:
        msg = "alerts contains no valid Date/SID rows"
        raise ValueError(msg)

    mask = normalized_sids.isin(top_sids)
    grouped = _group_counts(alerts.loc[mask, "Date"], normalized_sids[mask], freq)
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
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
        msg = f"values must be a non-empty 2D array, got shape {array.shape}"
        raise ValueError(msg)
    if np.isnan(array).all(axis=0).any():
        msg = "values must not contain all-NaN feature columns"
        raise ValueError(msg)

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


def prepare_lstm_split(
    top_df: pd.DataFrame,
    top_sids: Sequence[str],
    *,
    train_ratio: float = 0.5,
) -> tuple[MinMaxScaler, SupervisedSplit]:
    """Scale, reframe, split, and reshape a top-SID DataFrame for LSTM modeling."""
    _validate_train_ratio(train_ratio)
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

    if not top_df.index.is_monotonic_increasing or top_df.index.has_duplicates:
        msg = "top_df index must be strictly increasing without duplicate timestamps"
        raise ValueError(msg)

    if len(top_df) < 3:
        msg = (
            "top_df must contain at least 3 rows to yield at least 1 train and 1 test "
            f"supervised sample, got {len(top_df)}"
        )
        raise ValueError(msg)

    scaler, scaled = scale_series(top_df)
    reframed = series_to_supervised(scaled, expected_sids, n_in=1, n_out=1, dropnan=True)
    values = reframed.to_numpy(dtype=np.float64)
    split_idx = _compute_split_index(len(values), train_ratio, subject="supervised samples")

    train, test = values[:split_idx], values[split_idx:]
    n_features = len(expected_sids)

    train_x = np.ascontiguousarray(
        train[:, :-n_features].reshape((train.shape[0], 1, n_features)),
        dtype=np.float64,
    )
    train_y = np.ascontiguousarray(train[:, -n_features:], dtype=np.float64)
    test_x = np.ascontiguousarray(
        test[:, :-n_features].reshape((test.shape[0], 1, n_features)),
        dtype=np.float64,
    )
    test_y = np.ascontiguousarray(test[:, -n_features:], dtype=np.float64)

    test_positions = reframed.index[split_idx:].to_numpy(dtype=np.intp)
    test_index = top_df.index.take(test_positions)
    return scaler, SupervisedSplit(
        train_x=train_x,
        train_y=train_y,
        test_x=test_x,
        test_y=test_y,
        test_index=test_index,
    )
