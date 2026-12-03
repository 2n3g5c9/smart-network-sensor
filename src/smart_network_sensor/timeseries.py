"""Time-series aggregation, causal scaling, and supervised framing for NIDS alerts."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Final, Literal, Self

import numpy as np
import polars as pl
from numpy.typing import NDArray
from sklearn.preprocessing import MinMaxScaler

type Frequency = Literal["D", "h"]

_VALID_FREQUENCIES: Final[tuple[Frequency, ...]] = ("D", "h")
_POLARS_FREQ: Final[dict[Frequency, str]] = {"D": "1d", "h": "1h"}
_SINH_CLIP: Final[float] = 80.0


@dataclass(frozen=True)
class SupervisedSplit:
    """Chronological train/(optional val)/test arrays shaped for sequence forecasting."""

    train_x: NDArray[np.float64]
    train_y: NDArray[np.float64]
    test_x: NDArray[np.float64]
    test_y: NDArray[np.float64]
    test_index: pl.Series
    val_x: NDArray[np.float64] | None = None
    val_y: NDArray[np.float64] | None = None
    val_index: pl.Series | None = None


def _to_float64_array(values: pl.DataFrame | NDArray[np.float64]) -> NDArray[np.float64]:
    if isinstance(values, pl.DataFrame):
        if values.height == 0 or values.width == 0:
            return np.empty(values.shape, dtype=np.float64)
        for col, dtype in values.schema.items():
            if not dtype.is_numeric():
                msg = f"values column {col!r} must be numeric, got dtype {dtype}"
                raise ValueError(msg)
        return np.asarray(
            values.select(pl.all().cast(pl.Float64)).to_numpy(order="c"),
            dtype=np.float64,
        )
    return np.asarray(values, dtype=np.float64)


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

    def fit(self, values: pl.DataFrame | NDArray[np.float64]) -> Self:
        """Estimate per-feature scales from training observations."""
        array = _validate_2d_scale_input(values)
        col_means = np.nanmean(np.abs(array), axis=0)
        self.scales_ = np.ascontiguousarray(
            np.maximum(col_means, self.min_scale),
            dtype=np.float64,
        )
        return self

    def transform(self, values: pl.DataFrame | NDArray[np.float64]) -> NDArray[np.float64]:
        """Apply ``arcsinh(x / scale)`` elementwise."""
        if self.scales_.size == 0:
            msg = "ArcsinhScaler must be fitted before calling transform"
            raise ValueError(msg)
        array = _to_float64_array(values)
        if array.ndim != 2 or array.shape[1] != self.scales_.shape[0]:
            msg = (
                f"Expected 2D array with {self.scales_.shape[0]} features, got shape {array.shape}"
            )
            raise ValueError(msg)
        return np.ascontiguousarray(np.arcsinh(array / self.scales_), dtype=np.float64)

    def fit_transform(self, values: pl.DataFrame | NDArray[np.float64]) -> NDArray[np.float64]:
        """Fit scales on ``values`` and return ``arcsinh``-scaled array."""
        return self.fit(values).transform(values)

    def inverse_transform(self, values: pl.DataFrame | NDArray[np.float64]) -> NDArray[np.float64]:
        """Invert ``arcsinh`` scaling back to raw count units."""
        if self.scales_.size == 0:
            msg = "ArcsinhScaler must be fitted before calling inverse_transform"
            raise ValueError(msg)
        array = _to_float64_array(values)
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


def _validate_alerts(alerts: pl.DataFrame) -> None:
    if alerts.is_empty():
        msg = "alerts must not be empty"
        raise ValueError(msg)
    missing = [col for col in ("Date", "SID") if col not in alerts.columns]
    if missing:
        msg = f"alerts is missing required columns: {', '.join(missing)}"
        raise ValueError(msg)
    if not isinstance(alerts.schema["Date"], pl.Datetime):
        msg = f"alerts['Date'] must have a datetime dtype, got {alerts.schema['Date']}"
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


def _validate_2d_scale_input(values: pl.DataFrame | NDArray[np.float64]) -> NDArray[np.float64]:
    array = _to_float64_array(values)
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


def _normalize_sids(sids: pl.Series) -> pl.Series:
    if sids.dtype == pl.Object:
        return pl.Series(
            "SID",
            [None if v is None else str(v) for v in sids.to_list()],
            dtype=pl.String,
        )
    return sids.cast(pl.String).alias("SID")


def _group_counts(
    dates: pl.Series,
    sids: pl.Series,
    freq: Frequency,
    *,
    bounds: tuple[datetime, datetime] | None = None,
) -> pl.DataFrame:
    pl_freq = _POLARS_FREQ[freq]
    dt_dtype = dates.dtype
    if not isinstance(dt_dtype, pl.Datetime):
        msg = f"dates must have a datetime dtype, got {dt_dtype}"
        raise ValueError(msg)

    long_counts = (
        pl.DataFrame({"Date": dates, "SID": sids})
        .lazy()
        .filter(pl.col("Date").is_not_null() & pl.col("SID").is_not_null())
        .with_columns(pl.col("Date").dt.truncate(pl_freq))
        .group_by("Date", "SID")
        .agg(pl.len().cast(pl.Float64).alias("count"))
        .collect()
    )
    if long_counts.is_empty():
        msg = "alerts contains no valid Date/SID rows"
        raise ValueError(msg)

    grouped = long_counts.pivot("SID", index="Date", values="count", sort_columns=True)

    if bounds is None:
        raw_start = grouped["Date"].min()
        raw_end = grouped["Date"].max()
        if not isinstance(raw_start, datetime) or not isinstance(raw_end, datetime):
            msg = "alerts contains no valid Date/SID rows"
            raise ValueError(msg)
        start_ts, end_ts = raw_start, raw_end
    else:
        start_ts, end_ts = bounds

    regular_dates = pl.datetime_range(
        start=start_ts,
        end=end_ts,
        interval=pl_freq,
        time_unit=dt_dtype.time_unit,
        time_zone=dt_dtype.time_zone,
        eager=True,
    ).alias("Date")

    return (
        pl.DataFrame({"Date": regular_dates})
        .lazy()
        .join(grouped.lazy(), on="Date", how="left", maintain_order="left")
        .with_columns(pl.exclude("Date").fill_null(0.0).cast(pl.Float64))
        .collect()
    )


def aggregate_by_sid(
    alerts: pl.DataFrame,
    *,
    min_periods: int = 100,
) -> tuple[pl.DataFrame, Frequency]:
    """Aggregate alert counts per SID onto a complete daily or hourly grid."""
    _validate_alerts(alerts)
    _validate_positive_int(min_periods, "min_periods")

    normalized_sids = _normalize_sids(alerts["SID"])
    freq: Frequency = "D"
    grouped = _group_counts(alerts["Date"], normalized_sids, freq)
    if len(grouped) < min_periods:
        freq = "h"
        grouped = _group_counts(alerts["Date"], normalized_sids, freq)
    return grouped, freq


def _validate_non_negative_int(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        msg = f"{name} must be >= 0, got {value}"
        raise ValueError(msg)


def _compute_train_val_indices(
    n_samples: int,
    train_ratio: float,
    val_ratio: float,
) -> tuple[int, int]:
    if val_ratio > 0.0:
        train_end_idx = max(1, min(round(train_ratio * n_samples), n_samples - 2))
        val_count = max(1, round(val_ratio * n_samples))
        val_end_idx = min(train_end_idx + val_count, n_samples - 1)
    else:
        train_end_idx = _compute_split_index(n_samples, train_ratio, subject="supervised samples")
        val_end_idx = train_end_idx
    return train_end_idx, val_end_idx


def select_top_sids(
    alerts: pl.DataFrame,
    freq: Frequency,
    n_sids: int,
    *,
    selection_end: datetime | None = None,
    train_ratio: float | None = None,
    val_ratio: float = 0.0,
    lookback: int = 0,
) -> tuple[pl.DataFrame, list[str]]:
    """Aggregate counts for the top-N most frequent SIDs on a complete regular grid.

    When ``selection_end`` or ``train_ratio`` is supplied, SIDs are ranked strictly from
    alerts within the training horizon to prevent test-period selection leakage while
    still emitting counts across the full regular capture grid.
    """
    _validate_alerts(alerts)
    _validate_frequency(freq)
    _validate_positive_int(n_sids, "n_sids")
    _validate_non_negative_int(lookback, "lookback")

    if selection_end is not None and train_ratio is not None:
        msg = "Specify at most one of selection_end or train_ratio"
        raise ValueError(msg)
    if train_ratio is not None:
        _validate_train_ratio(train_ratio)
        _validate_val_ratio(val_ratio, train_ratio)
    elif val_ratio != 0.0:
        msg = "val_ratio may only be non-zero when train_ratio is provided"
        raise ValueError(msg)

    normalized_sids = _normalize_sids(alerts["SID"])
    valid = (
        pl.DataFrame({"Date": alerts["Date"], "SID": normalized_sids})
        .lazy()
        .filter(pl.col("Date").is_not_null() & pl.col("SID").is_not_null())
        .collect()
    )
    if valid.is_empty():
        msg = "alerts contains no valid Date/SID rows"
        raise ValueError(msg)

    pl_freq = _POLARS_FREQ[freq]
    dt_dtype = valid.schema["Date"]
    if not isinstance(dt_dtype, pl.Datetime):
        msg = f"alerts['Date'] must have a datetime dtype, got {dt_dtype}"
        raise ValueError(msg)

    bounds_df = valid.select(
        pl.col("Date").dt.truncate(pl_freq).min().alias("start"),
        pl.col("Date").dt.truncate(pl_freq).max().alias("end"),
    )
    start_ts = bounds_df["start"][0]
    end_ts = bounds_df["end"][0]
    if not isinstance(start_ts, datetime) or not isinstance(end_ts, datetime):
        msg = "alerts contains no valid Date/SID rows"
        raise ValueError(msg)

    if selection_end is not None:
        ranking_pool = valid.filter(pl.col("Date") <= selection_end)
    elif train_ratio is not None:
        regular_dates = pl.datetime_range(
            start=start_ts,
            end=end_ts,
            interval=pl_freq,
            time_unit=dt_dtype.time_unit,
            time_zone=dt_dtype.time_zone,
            eager=True,
        )
        min_samples = 3 if val_ratio > 0.0 else 2
        n_samples = len(regular_dates) - lookback
        if n_samples < min_samples:
            msg = (
                f"regular grid ({len(regular_dates)} buckets) with lookback={lookback} "
                f"must yield at least {min_samples} supervised samples"
            )
            raise ValueError(msg)
        train_end_idx, _ = _compute_train_val_indices(n_samples, train_ratio, val_ratio)
        cutoff_bucket = regular_dates[lookback + train_end_idx - 1]
        ranking_pool = valid.filter(pl.col("Date").dt.truncate(pl_freq) <= cutoff_bucket)
    else:
        ranking_pool = valid

    if ranking_pool.is_empty():
        msg = "No alerts fall within the SID selection horizon"
        raise ValueError(msg)

    top_sids = (
        ranking_pool.lazy()
        .group_by("SID")
        .agg(pl.len().alias("count"))
        .sort(["count", "SID"], descending=[True, False])
        .head(n_sids)
        .collect()["SID"]
        .to_list()
    )
    if not top_sids:
        msg = "alerts contains no valid Date/SID rows"
        raise ValueError(msg)

    filtered = valid.filter(pl.col("SID").is_in(top_sids))
    grouped = _group_counts(
        filtered["Date"],
        filtered["SID"],
        freq,
        bounds=(start_ts, end_ts),
    )
    available = set(grouped.columns)
    top_df = grouped.select(
        "Date",
        *(
            pl.col(sid) if sid in available else pl.lit(0.0, dtype=pl.Float64).alias(sid)
            for sid in top_sids
        ),
    )
    return top_df, top_sids


def split_train_test(
    frame: pl.DataFrame,
    *,
    train_ratio: float = 0.5,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Split a chronological DataFrame into train and test slices."""
    split_idx = _compute_split_index(len(frame), train_ratio, subject="frame")
    return frame.slice(0, split_idx), frame.slice(split_idx)


def scale_series(
    values: pl.DataFrame | NDArray[np.float64],
) -> tuple[MinMaxScaler, NDArray[np.float64]]:
    """Scale a 2D feature matrix to [0, 1] using MinMaxScaler."""
    array = _validate_2d_scale_input(values)

    # Fit on a NumPy array so inverse_transform on ndarray predictions emits no
    # scikit-learn feature-name warnings.
    scaler = MinMaxScaler(feature_range=(0.0, 1.0))
    scaled = np.asarray(scaler.fit_transform(array), dtype=np.float64)
    return scaler, scaled


def _build_supervised_frame(
    data: NDArray[np.float64],
    sids: Sequence[str],
    *,
    n_in: int,
    n_out: int,
    dropnan: bool,
    include_row_index: bool = False,
) -> pl.DataFrame:
    _validate_positive_int(n_in, "n_in")
    _validate_positive_int(n_out, "n_out")
    sid_list = _validate_sids_sequence(sids, "sids")

    array = np.asarray(data, dtype=np.float64)
    if array.ndim not in (1, 2):
        msg = f"data must be a 1D or 2D array, got {array.ndim}D"
        raise ValueError(msg)

    if array.ndim == 1:
        array = array[:, None]

    n_vars = array.shape[1]
    if n_vars < 1:
        msg = "data must contain at least 1 feature column"
        raise ValueError(msg)
    if len(sid_list) != n_vars:
        msg = f"Length of sids ({len(sid_list)}) must match feature count ({n_vars})"
        raise ValueError(msg)

    base_cols = [f"_c{i}" for i in range(n_vars)]
    lf = pl.from_numpy(array, schema=base_cols).lazy()

    exprs: list[pl.Expr] = []
    if include_row_index:
        lf = lf.with_row_index("_row_pos")
        exprs.append(pl.col("_row_pos"))

    for lag in range(n_in, 0, -1):
        for col_name, sid in zip(base_cols, sid_list, strict=True):
            exprs.append(pl.col(col_name).shift(lag).alias(f"{sid}(t-{lag})"))

    for step in range(n_out):
        suffix = "(t)" if step == 0 else f"(t+{step})"
        for col_name, sid in zip(base_cols, sid_list, strict=True):
            exprs.append(pl.col(col_name).shift(-step).alias(f"{sid}{suffix}"))

    lf = lf.select(exprs)
    if dropnan:
        target = pl.exclude("_row_pos") if include_row_index else pl.all()
        lf = lf.filter(pl.all_horizontal(target.is_not_null() & target.is_not_nan()))
    return lf.collect()


def series_to_supervised(
    data: NDArray[np.float64],
    sids: Sequence[str],
    *,
    n_in: int = 1,
    n_out: int = 1,
    dropnan: bool = True,
) -> pl.DataFrame:
    """Frame a multivariate time series as lagged (X, y) supervised columns."""
    return _build_supervised_frame(
        data,
        sids,
        n_in=n_in,
        n_out=n_out,
        dropnan=dropnan,
        include_row_index=False,
    )


def _validate_top_frame(
    top_df: pl.DataFrame,
    top_sids: Sequence[str],
    *,
    min_rows: int,
) -> tuple[NDArray[np.float64], list[str], pl.Series]:
    expected_sids = _validate_sids_sequence(top_sids, "top_sids")
    if not expected_sids:
        msg = "top_sids must not be empty"
        raise ValueError(msg)

    if "Date" not in top_df.columns or not isinstance(top_df.schema["Date"], pl.Datetime):
        actual_dtype = top_df.schema.get("Date", "missing")
        msg = f"top_df must contain a Datetime 'Date' column, got {actual_dtype}"
        raise TypeError(msg)

    actual_columns = [col for col in top_df.columns if col != "Date"]
    if actual_columns != expected_sids:
        msg = (
            "top_df columns must match top_sids in length and order: "
            f"got {actual_columns!r}, expected {expected_sids!r}"
        )
        raise ValueError(msg)

    dt_series = top_df["Date"]
    if (
        dt_series.null_count() > 0
        or not dt_series.is_sorted()
        or dt_series.n_unique() != len(dt_series)
    ):
        msg = "top_df 'Date' column must be strictly increasing without duplicate timestamps"
        raise ValueError(msg)

    if len(top_df) < min_rows:
        msg = (
            f"top_df must contain at least {min_rows} rows to yield valid "
            f"supervised samples, got {len(top_df)}"
        )
        raise ValueError(msg)

    raw_array = _validate_2d_scale_input(top_df.select(expected_sids))
    return raw_array, expected_sids, dt_series


def prepare_lstm_split(
    top_df: pl.DataFrame,
    top_sids: Sequence[str],
    *,
    train_ratio: float = 0.5,
    n_in: int = 1,
) -> tuple[MinMaxScaler, SupervisedSplit]:
    """Split chronologically, fit MinMaxScaler on train only, and shape 3D sequences."""
    _validate_train_ratio(train_ratio)
    _validate_positive_int(n_in, "n_in")
    raw_array, expected_sids, dt_series = _validate_top_frame(top_df, top_sids, min_rows=n_in + 2)

    raw_reframed = _build_supervised_frame(
        raw_array,
        expected_sids,
        n_in=n_in,
        n_out=1,
        dropnan=True,
        include_row_index=True,
    )
    split_idx = _compute_split_index(len(raw_reframed), train_ratio, subject="supervised samples")
    row_pos = raw_reframed["_row_pos"]
    last_train_row = int(row_pos[split_idx - 1])

    scaler, _ = scale_series(raw_array[: last_train_row + 1])
    scaled = np.asarray(scaler.transform(raw_array), dtype=np.float64)
    reframed = series_to_supervised(scaled, expected_sids, n_in=n_in, n_out=1, dropnan=True)
    values = np.asarray(reframed.to_numpy(order="c"), dtype=np.float64)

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

    test_index = dt_series.gather(row_pos.slice(split_idx))
    return scaler, SupervisedSplit(
        train_x=train_x,
        train_y=train_y,
        test_x=test_x,
        test_y=test_y,
        test_index=test_index,
    )


def prepare_forecast_split(
    top_df: pl.DataFrame,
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
    raw_array, expected_sids, dt_series = _validate_top_frame(
        top_df,
        top_sids,
        min_rows=lookback + min_samples,
    )

    raw_reframed = _build_supervised_frame(
        raw_array,
        expected_sids,
        n_in=lookback,
        n_out=1,
        dropnan=True,
        include_row_index=True,
    )
    n_samples = len(raw_reframed)
    if n_samples < min_samples:
        msg = f"supervised samples must contain at least {min_samples} rows, got {n_samples}"
        raise ValueError(msg)

    row_pos = raw_reframed["_row_pos"]
    train_end_idx, val_end_idx = _compute_train_val_indices(n_samples, train_ratio, val_ratio)

    last_train_row = int(row_pos[train_end_idx - 1])
    scaler = ArcsinhScaler(min_scale=1.0, clip_non_negative=True).fit(
        raw_array[: last_train_row + 1]
    )
    scaled = scaler.transform(raw_array)
    reframed = series_to_supervised(scaled, expected_sids, n_in=lookback, n_out=1, dropnan=True)
    values = np.asarray(reframed.to_numpy(order="c"), dtype=np.float64)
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
    test_index = dt_series.gather(row_pos.slice(val_end_idx))

    if val_end_idx > train_end_idx:
        val_x, val_y = _slice_xy(values[train_end_idx:val_end_idx])
        val_index: pl.Series | None = dt_series.gather(
            row_pos.slice(train_end_idx, val_end_idx - train_end_idx)
        )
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
