"""Time-series aggregation, causal scaling, and supervised framing for NIDS alerts."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Final, Self

import numpy as np
import polars as pl
from numpy.typing import NDArray
from sklearn.preprocessing import MinMaxScaler

from smart_network_sensor._validation import (
    POLARS_FREQ,
    Frequency,
    normalize_signature_keys,
    validate_alerts_frame,
    validate_datetime_column,
    validate_frequency,
    validate_non_negative_int,
    validate_positive_float,
    validate_positive_int,
)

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
    train_weights: NDArray[np.float64] | None = None
    outage_bucket_count: int = 0


def detect_outage_mask(
    values: pl.DataFrame | NDArray[np.float64],
    *,
    min_run: int = 24,
) -> NDArray[np.bool_]:
    """Detect prolonged sensor-wide all-zero silence runs (>= ``min_run`` buckets).

    Each bucket is marked True iff it belongs to a contiguous run of at least ``min_run``
    buckets where the sum of all positive monitored counts is zero. Setting ``min_run=24``
    on hourly captures cleanly separates genuine multi-day sensor blackouts from normal
    overnight lulls.
    """
    validate_positive_int(min_run, "min_run")
    if isinstance(values, pl.DataFrame):
        value_cols = [col for col in values.columns if col != "Date"]
        if values.is_empty() or not value_cols:
            return np.zeros(len(values), dtype=bool)
        array = _to_float64_array(values.select(value_cols))
    else:
        array = _to_float64_array(values)
        if array.ndim == 1:
            array = array[:, None]
        if array.ndim != 2:
            msg = f"values must be a 1D or 2D array, got {array.ndim}D"
            raise ValueError(msg)
        if array.shape[0] == 0 or array.shape[1] == 0:
            return np.zeros(array.shape[0], dtype=bool)

    finite_vals = np.where(np.isfinite(array), array, 0.0)
    is_zero = np.maximum(finite_vals, 0.0).sum(axis=1) <= 0.0
    outage = np.zeros(len(is_zero), dtype=bool)

    run_start = -1
    for idx, silent in enumerate(is_zero):
        if bool(silent):
            if run_start < 0:
                run_start = idx
        else:
            if run_start >= 0 and (idx - run_start) >= min_run:
                outage[run_start:idx] = True
            run_start = -1
    if run_start >= 0 and (len(is_zero) - run_start) >= min_run:
        outage[run_start:] = True
    return outage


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
    alert bursts logarithmically. All-zero training series receive ``min_scale``
    instead of dividing by zero.
    """

    def __init__(self, *, min_scale: float = 1.0, clip_non_negative: bool = True) -> None:
        validate_positive_float(min_scale, "min_scale")
        if not isinstance(clip_non_negative, bool):
            msg = f"clip_non_negative must be a bool, got {clip_non_negative!r}"
            raise ValueError(msg)
        self.min_scale = float(min_scale)
        self.clip_non_negative = clip_non_negative
        self.scales_: NDArray[np.float64] = np.empty(0, dtype=np.float64)

    def _prepare_input(
        self, values: pl.DataFrame | NDArray[np.float64], method: str
    ) -> NDArray[np.float64]:
        if self.scales_.size == 0:
            msg = f"ArcsinhScaler must be fitted before calling {method}"
            raise ValueError(msg)
        array = _to_float64_array(values)
        if array.ndim != 2 or array.shape[1] != self.scales_.shape[0]:
            msg = (
                f"Expected 2D array with {self.scales_.shape[0]} features, got shape {array.shape}"
            )
            raise ValueError(msg)
        return array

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
        array = self._prepare_input(values, "transform")
        return np.ascontiguousarray(np.arcsinh(array / self.scales_), dtype=np.float64)

    def fit_transform(self, values: pl.DataFrame | NDArray[np.float64]) -> NDArray[np.float64]:
        """Fit scales on ``values`` and return ``arcsinh``-scaled array."""
        return self.fit(values).transform(values)

    def inverse_transform(self, values: pl.DataFrame | NDArray[np.float64]) -> NDArray[np.float64]:
        """Invert ``arcsinh`` scaling back to raw count units."""
        array = self._prepare_input(values, "inverse_transform")
        clamped = np.clip(array, -_SINH_CLIP, _SINH_CLIP)
        inv = self.scales_ * np.sinh(clamped)
        if self.clip_non_negative:
            inv = np.where(inv < 0.0, 0.0, inv)
        return np.ascontiguousarray(inv, dtype=np.float64)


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
    if np.isinf(array).any():
        msg = "values must not contain infinite values"
        raise ValueError(msg)
    if np.isnan(array).all(axis=0).any():
        msg = "values must not contain all-NaN feature columns"
        raise ValueError(msg)
    return array


def _group_counts(
    dates: pl.Series,
    sids: pl.Series,
    freq: Frequency,
    *,
    bounds: tuple[datetime, datetime] | None = None,
) -> pl.DataFrame:
    pl_freq = POLARS_FREQ[freq]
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
    validate_alerts_frame(alerts, ("Date", "SID"), require_non_empty=True)
    validate_positive_int(min_periods, "min_periods")

    normalized_sids = normalize_signature_keys(alerts)
    freq: Frequency = "D"
    grouped = _group_counts(alerts["Date"], normalized_sids, freq)
    if len(grouped) < min_periods:
        freq = "h"
        grouped = _group_counts(alerts["Date"], normalized_sids, freq)
    return grouped, freq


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
        split_idx = int(train_ratio * n_samples) + 1
        train_end_idx = min(max(split_idx, 1), n_samples - 1)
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
    validate_alerts_frame(alerts, ("Date", "SID"), require_non_empty=True)
    validate_frequency(freq)
    validate_positive_int(n_sids, "n_sids")
    validate_non_negative_int(lookback, "lookback")

    if selection_end is not None and train_ratio is not None:
        msg = "Specify at most one of selection_end or train_ratio"
        raise ValueError(msg)
    if train_ratio is not None:
        _validate_train_ratio(train_ratio)
        _validate_val_ratio(val_ratio, train_ratio)
    elif val_ratio != 0.0:
        msg = "val_ratio may only be non-zero when train_ratio is provided"
        raise ValueError(msg)

    normalized_sids = normalize_signature_keys(alerts)
    valid = (
        pl.DataFrame({"Date": alerts["Date"], "SID": normalized_sids})
        .lazy()
        .filter(pl.col("Date").is_not_null() & pl.col("SID").is_not_null())
        .collect()
    )
    if valid.is_empty():
        msg = "alerts contains no valid Date/SID rows"
        raise ValueError(msg)

    pl_freq = POLARS_FREQ[freq]
    dt_dtype = valid.schema["Date"]
    assert isinstance(dt_dtype, pl.Datetime)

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

    top_sids: list[str] = (
        ranking_pool.lazy()
        .group_by("SID")
        .agg(pl.len().alias("count"))
        .sort(["count", "SID"], descending=[True, False])
        .head(n_sids)
        .collect()["SID"]
        .to_list()
    )

    filtered = valid.filter(pl.col("SID").is_in(top_sids))
    grouped = _group_counts(
        filtered["Date"],
        filtered["SID"],
        freq,
        bounds=(start_ts, end_ts),
    )
    return grouped.select("Date", *top_sids), top_sids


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
    validate_positive_int(n_in, "n_in")
    validate_positive_int(n_out, "n_out")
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

    dt_series = validate_datetime_column(top_df, "top_df", strict_monotonic=True)

    actual_columns = [col for col in top_df.columns if col != "Date"]
    if actual_columns != expected_sids:
        msg = (
            "top_df columns must match top_sids in length and order: "
            f"got {actual_columns!r}, expected {expected_sids!r}"
        )
        raise ValueError(msg)

    if len(top_df) < min_rows:
        msg = (
            f"top_df must contain at least {min_rows} rows to yield valid "
            f"supervised samples, got {len(top_df)}"
        )
        raise ValueError(msg)

    raw_array = _validate_2d_scale_input(top_df.select(expected_sids))
    return raw_array, expected_sids, dt_series


def prepare_forecast_split(
    top_df: pl.DataFrame,
    top_sids: Sequence[str],
    *,
    lookback: int = 24,
    train_ratio: float = 0.5,
    val_ratio: float = 0.15,
    mask_outages: bool = True,
    min_outage_buckets: int = 24,
) -> tuple[ArcsinhScaler, SupervisedSplit]:
    """Create a leak-free train/(optional val)/test split with causal ``ArcsinhScaler``.

    When ``mask_outages=True``, prolonged all-zero sensor blackout runs (>= ``min_outage_buckets``
    consecutive silent buckets) are detected strictly within the training horizon so the scaler
    fits on active sensor observations only and ``SupervisedSplit.train_weights`` zeros out
    blackout targets during forecaster training.
    """
    _validate_train_ratio(train_ratio)
    _validate_val_ratio(val_ratio, train_ratio)
    validate_positive_int(lookback, "lookback")
    if not isinstance(mask_outages, bool):
        msg = f"mask_outages must be a bool, got {mask_outages!r}"
        raise ValueError(msg)
    validate_positive_int(min_outage_buckets, "min_outage_buckets")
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
    train_raw_slice = raw_array[: last_train_row + 1]
    train_weights: NDArray[np.float64] | None = None
    outage_bucket_count = 0

    if mask_outages:
        outage_mask = detect_outage_mask(train_raw_slice, min_run=min_outage_buckets)
        outage_bucket_count = int(outage_mask.sum())
        active_train = train_raw_slice[~outage_mask]
        if outage_bucket_count > 0 and active_train.shape[0] > 0:
            scaler_input = active_train
            train_row_positions = row_pos.slice(0, train_end_idx).to_numpy()
            # Mask any training sample whose target OR lookback input window overlaps a blackout
            outage_prefix = np.concatenate(([0], np.cumsum(outage_mask, dtype=np.int64)))
            win_starts = np.maximum(0, train_row_positions - lookback)
            window_has_outage = (
                outage_prefix[train_row_positions + 1] - outage_prefix[win_starts]
            ) > 0
            if not bool(window_has_outage.all()):
                train_weights = np.ascontiguousarray(
                    np.where(window_has_outage, 0.0, 1.0),
                    dtype=np.float64,
                )
            else:
                target_is_outage = outage_mask[train_row_positions]
                if not bool(target_is_outage.all()):
                    train_weights = np.ascontiguousarray(
                        np.where(target_is_outage, 0.0, 1.0),
                        dtype=np.float64,
                    )
        else:
            scaler_input = train_raw_slice
    else:
        scaler_input = train_raw_slice

    scaler = ArcsinhScaler(min_scale=1.0, clip_non_negative=True).fit(scaler_input)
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
        train_weights=train_weights,
        outage_bucket_count=outage_bucket_count,
    )
