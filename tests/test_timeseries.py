import warnings
from datetime import datetime, timedelta
from typing import Any, cast

import numpy as np
import polars as pl
import pytest

from smart_network_sensor.timeseries import (
    ArcsinhScaler,
    aggregate_by_sid,
    prepare_forecast_split,
    scale_series,
    select_top_sids,
    series_to_supervised,
)


def _date_range(
    start: datetime, periods: int, *, step: timedelta = timedelta(hours=1)
) -> pl.Series:
    if periods == 0:
        return pl.Series("Date", [], dtype=pl.Datetime("us"))
    return pl.Series("Date", [start + i * step for i in range(periods)], dtype=pl.Datetime("us"))


def _make_alerts(
    n_hours: int = 12,
    start: datetime = datetime(2020, 1, 1),
) -> pl.DataFrame:
    rows: list[dict[str, datetime | str]] = []
    for hour in range(n_hours):
        ts = start + timedelta(hours=hour)
        # SID "200" occurs 3x per hour, SID "100" occurs 2x, SID "300" occurs 1x
        # Frequency order ["200", "100", "300"] differs from lexicographical order.
        for sid, count in (("200", 3), ("100", 2), ("300", 1)):
            rows.extend({"Date": ts, "SID": sid} for _ in range(count))
    return pl.DataFrame(rows)


def test_aggregate_by_sid_falls_back_to_hourly_when_below_min_periods() -> None:
    alerts = _make_alerts(n_hours=48)
    grouped, freq = aggregate_by_sid(alerts, min_periods=100)

    assert freq == "h"
    assert isinstance(grouped.schema["Date"], pl.Datetime)
    assert len(grouped) == 48
    assert grouped["200"][0] == 3.0
    assert grouped["100"][0] == 2.0
    assert grouped["300"][0] == 1.0
    assert all(grouped.schema[col] == pl.Float64 for col in grouped.columns if col != "Date")


@pytest.mark.parametrize("n_days", [100, 120])
def test_aggregate_by_sid_keeps_daily_when_meeting_min_periods(n_days: int) -> None:
    start = datetime(2020, 1, 1)
    alerts = pl.DataFrame(
        [{"Date": start + timedelta(days=day), "SID": "100"} for day in range(n_days)]
    )
    grouped, freq = aggregate_by_sid(alerts, min_periods=100)

    assert freq == "D"
    assert isinstance(grouped.schema["Date"], pl.Datetime)
    assert len(grouped) == n_days
    assert float(grouped["100"].sum()) == float(n_days)


def test_aggregate_by_sid_fills_missing_sid_counts_with_zero() -> None:
    start = datetime(2020, 1, 1)
    alerts = pl.DataFrame(
        [
            {"Date": start, "SID": "200"},
            {"Date": start + timedelta(hours=1), "SID": "100"},
        ]
    )
    grouped, freq = aggregate_by_sid(alerts, min_periods=10)

    assert freq == "h"
    row0 = grouped.filter(pl.col("Date") == start).row(0, named=True)
    row1 = grouped.filter(pl.col("Date") == start + timedelta(hours=1)).row(0, named=True)
    assert row0["200"] == 1.0
    assert row0["100"] == 0.0
    assert row1["200"] == 0.0
    assert row1["100"] == 1.0


@pytest.mark.parametrize("invalid_min_periods", [0, -1, -100, False, True])
def test_aggregate_by_sid_validates_min_periods(invalid_min_periods: int) -> None:
    alerts = _make_alerts(n_hours=4)
    with pytest.raises(ValueError, match="min_periods"):
        aggregate_by_sid(alerts, min_periods=invalid_min_periods)


@pytest.mark.parametrize(
    "empty_alerts",
    [
        pl.DataFrame(),
        pl.DataFrame(schema={"Date": pl.Datetime("us"), "SID": pl.String}),
    ],
)
def test_aggregate_by_sid_rejects_empty_alerts(empty_alerts: pl.DataFrame) -> None:
    with pytest.raises(ValueError, match="empty"):
        aggregate_by_sid(empty_alerts)


def test_aggregate_by_sid_rejects_missing_required_columns() -> None:
    alerts = pl.DataFrame({"Date": [datetime(2020, 1, 1)]})
    with pytest.raises(ValueError, match="SID"):
        aggregate_by_sid(alerts)


def test_aggregate_and_select_reject_non_datetime_and_all_null_rows() -> None:
    bad_date = pl.DataFrame({"Date": ["2020-01-01"], "SID": ["100"]})
    with pytest.raises(ValueError, match="datetime"):
        aggregate_by_sid(bad_date)
    with pytest.raises(ValueError, match="datetime"):
        select_top_sids(bad_date, freq="h", n_sids=1)

    all_null_dt = pl.DataFrame({"Date": pl.Series([None], dtype=pl.Datetime("us")), "SID": ["100"]})
    with pytest.raises(ValueError, match="valid Date/SID"):
        aggregate_by_sid(all_null_dt)
    with pytest.raises(ValueError, match="valid Date/SID"):
        select_top_sids(all_null_dt, freq="h", n_sids=1)

    all_null_sid = pl.DataFrame(
        {"Date": [datetime(2020, 1, 1)], "SID": pl.Series([None], dtype=pl.String)}
    )
    with pytest.raises(ValueError, match="valid Date/SID"):
        aggregate_by_sid(all_null_sid)
    with pytest.raises(ValueError, match="valid Date/SID"):
        select_top_sids(all_null_sid, freq="h", n_sids=1)


def test_select_top_sids_aligns_columns_and_clamps_n_sids() -> None:
    alerts = _make_alerts(n_hours=10)
    top_df, top_sids = select_top_sids(alerts, freq="h", n_sids=2)

    assert top_sids == ["200", "100"]
    assert top_df.columns == ["Date", "200", "100"]
    assert isinstance(top_df.schema["Date"], pl.Datetime)
    assert float(top_df["200"].sum()) == 30.0
    assert float(top_df["100"].sum()) == 20.0

    # Clamping when requested n_sids exceeds available unique SIDs
    all_df, all_sids = select_top_sids(alerts, freq="h", n_sids=50)
    assert all_sids == ["200", "100", "300"]
    assert all_df.columns == ["Date", "200", "100", "300"]


def test_select_top_sids_supports_daily_frequency() -> None:
    alerts = _make_alerts(n_hours=48)
    top_df, top_sids = select_top_sids(alerts, freq="D", n_sids=2)

    assert top_sids == ["200", "100"]
    assert top_df.columns == ["Date", "200", "100"]
    assert len(top_df) == 2
    assert float(top_df["200"][0]) == 72.0
    assert float(top_df["100"][0]) == 48.0


@pytest.mark.parametrize("invalid_n_sids", [0, -1, -10, False, True])
def test_select_top_sids_validates_n_sids(invalid_n_sids: int) -> None:
    alerts = _make_alerts(n_hours=4)
    with pytest.raises(ValueError, match="n_sids"):
        select_top_sids(alerts, freq="h", n_sids=invalid_n_sids)


def test_select_top_sids_validates_alerts_and_freq() -> None:
    with pytest.raises(ValueError, match="empty"):
        select_top_sids(pl.DataFrame(), freq="h", n_sids=2)

    alerts = _make_alerts(n_hours=4)
    with pytest.raises(ValueError, match="freq"):
        select_top_sids(alerts, freq=cast(Any, "H"), n_sids=2)


def test_select_top_sids_excludes_unused_enum_categories() -> None:
    t0 = datetime(2020, 1, 1)
    t1 = t0 + timedelta(hours=1)
    sid_enum = pl.Enum(["100", "200", "unused"])
    alerts = pl.DataFrame(
        {
            "Date": [t0, t0, t1],
            "SID": pl.Series(["200", "200", "100"], dtype=sid_enum),
        }
    )

    top_df, top_sids = select_top_sids(alerts, freq="h", n_sids=10)

    assert top_sids == ["200", "100"]
    assert top_df.columns == ["Date", "200", "100"]
    assert "unused" not in top_df.columns
    assert float(top_df["200"].sum()) == 2.0
    assert float(top_df["100"].sum()) == 1.0


def test_select_top_sids_normalizes_mixed_int_str_sids_and_excludes_null_rows() -> None:
    t0 = datetime(2020, 1, 1)
    t1 = t0 + timedelta(hours=1)
    # SID 100 and "100" unify to count=2 (highest valid count).
    # SID "999" appears 3x ONLY on null-Date rows and must be excluded from ranking and columns.
    alerts = pl.DataFrame(
        {
            "Date": pl.Series([t0, t0, t1, t1, None, None, None], dtype=pl.Datetime("us")),
            "SID": pl.Series([100, "100", 200, None, "999", "999", "999"], dtype=pl.Object),
        }
    )

    top_df, top_sids = select_top_sids(alerts, freq="h", n_sids=5)

    assert top_sids == ["100", "200"]
    assert top_df.columns == ["Date", "100", "200"]
    assert all(top_df.schema[col] == pl.Float64 for col in ("100", "200"))
    row0 = top_df.filter(pl.col("Date") == t0).row(0, named=True)
    row1 = top_df.filter(pl.col("Date") == t1).row(0, named=True)
    assert row0["100"] == 2.0
    assert row0["200"] == 0.0
    assert row1["100"] == 0.0
    assert row1["200"] == 1.0


def test_scale_series_round_trip_for_ndarray_and_dataframe() -> None:
    raw_array = np.array([[0.0, 10.0], [5.0, 20.0], [10.0, 30.0]], dtype=np.float64)
    scaler_arr, scaled_arr = scale_series(raw_array)

    assert scaled_arr.dtype == np.float64
    assert scaled_arr.min() == pytest.approx(0.0)
    assert scaled_arr.max() == pytest.approx(1.0)
    np.testing.assert_allclose(scaler_arr.inverse_transform(scaled_arr), raw_array)

    raw_df = pl.from_numpy(raw_array, schema=["sidA", "sidB"])
    scaler_df, scaled_df = scale_series(raw_df)

    assert scaled_df.dtype == np.float64
    assert not hasattr(scaler_df, "feature_names_in_")
    np.testing.assert_allclose(scaled_df, scaled_arr)
    # Must round-trip plain ndarray without scikit-learn feature-name warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        inv_df = scaler_df.inverse_transform(scaled_df)
    np.testing.assert_allclose(inv_df, raw_array)


def test_scale_series_handles_constant_and_partial_nan_and_rejects_invalid_inputs() -> None:
    constant = np.array([[3.0, 0.0], [3.0, 5.0], [3.0, 10.0]], dtype=np.float64)
    scaler, scaled = scale_series(constant)

    np.testing.assert_allclose(scaled[:, 0], np.zeros(3))
    np.testing.assert_allclose(scaler.inverse_transform(scaled), constant)

    partial_nan = np.array([[np.nan, 0.0], [2.0, 5.0], [4.0, 10.0]], dtype=np.float64)
    scaler_partial, scaled_partial = scale_series(partial_nan)
    assert np.isnan(scaled_partial[0, 0])
    np.testing.assert_allclose(scaler_partial.inverse_transform(scaled_partial), partial_nan)

    all_nan_col = np.array([[np.nan, 0.0], [np.nan, 5.0]], dtype=np.float64)
    with pytest.raises(ValueError, match="all-NaN"):
        scale_series(all_nan_col)

    with pytest.raises(ValueError, match="2D"):
        scale_series(np.array([1.0, 2.0, 3.0], dtype=np.float64))
    with pytest.raises(ValueError, match="2D"):
        scale_series(pl.DataFrame())


def test_series_to_supervised_exact_column_names_and_lags() -> None:
    data = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]], dtype=np.float64)
    reframed = series_to_supervised(data, ["sidA", "sidB"], n_in=1, n_out=1)

    assert reframed.columns == ["sidA(t-1)", "sidB(t-1)", "sidA(t)", "sidB(t)"]
    assert len(reframed) == 2
    row0 = reframed.row(0, named=True)
    assert row0["sidA(t-1)"] == 1.0
    assert row0["sidB(t-1)"] == 10.0
    assert row0["sidA(t)"] == 2.0
    assert row0["sidB(t)"] == 20.0
    row1 = reframed.row(1, named=True)
    assert row1["sidA(t-1)"] == 2.0
    assert row1["sidB(t-1)"] == 20.0
    assert row1["sidA(t)"] == 3.0
    assert row1["sidB(t)"] == 30.0


def test_series_to_supervised_multistep_and_dropnan_false() -> None:
    data = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0]], dtype=np.float64)
    reframed = series_to_supervised(data, ["sidA", "sidB"], n_in=2, n_out=2, dropnan=True)

    assert reframed.columns == [
        "sidA(t-2)",
        "sidB(t-2)",
        "sidA(t-1)",
        "sidB(t-1)",
        "sidA(t)",
        "sidB(t)",
        "sidA(t+1)",
        "sidB(t+1)",
    ]
    assert len(reframed) == 1
    assert list(reframed.row(0)) == [1.0, 10.0, 2.0, 20.0, 3.0, 30.0, 4.0, 40.0]

    with_nulls = series_to_supervised(data, ["sidA", "sidB"], n_in=2, n_out=2, dropnan=False)
    assert len(with_nulls) == 4
    assert with_nulls["sidA(t-2)"][0] is None
    assert with_nulls["sidA(t+1)"][3] is None
    assert with_nulls["sidA(t)"][0] == 1.0


def test_series_to_supervised_supports_1d_input_and_validates_args() -> None:
    data_1d = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    reframed = series_to_supervised(data_1d, ["sidA"], n_in=1, n_out=1)
    assert reframed.columns == ["sidA(t-1)", "sidA(t)"]
    assert len(reframed) == 2

    data_2d = np.array([[1.0, 10.0], [2.0, 20.0]], dtype=np.float64)
    with pytest.raises(ValueError, match="sids"):
        series_to_supervised(data_2d, ["only_one"])
    with pytest.raises(ValueError, match="n_in"):
        series_to_supervised(data_2d, ["a", "b"], n_in=0)
    with pytest.raises(ValueError, match="n_in"):
        series_to_supervised(data_2d, ["a", "b"], n_in=True)
    with pytest.raises(ValueError, match="n_out"):
        series_to_supervised(data_2d, ["a", "b"], n_out=0)
    with pytest.raises(ValueError, match="n_out"):
        series_to_supervised(data_2d, ["a", "b"], n_out=False)
    with pytest.raises(ValueError, match="1D or 2D"):
        series_to_supervised(np.zeros((2, 2, 2), dtype=np.float64), ["a", "b"])
    with pytest.raises(ValueError, match="at least 1 feature"):
        series_to_supervised(np.empty((3, 0), dtype=np.float64), [])
    with pytest.raises(TypeError, match="sequence of SID strings"):
        series_to_supervised(data_2d, "ab")
    with pytest.raises(TypeError, match="sequence of SID strings"):
        series_to_supervised(data_2d, cast(Any, b"ab"))


def test_prepare_forecast_split_validation() -> None:
    dates = _date_range(datetime(2020, 1, 1), 6)
    top_df = pl.DataFrame(
        {
            "Date": dates,
            "200": np.arange(6, dtype=np.float64),
            "100": np.arange(6, dtype=np.float64),
        }
    )

    with pytest.raises(ValueError, match="top_sids"):
        prepare_forecast_split(top_df, ["100", "200"], lookback=1)
    with pytest.raises(ValueError, match="top_sids"):
        prepare_forecast_split(pl.DataFrame({"Date": dates}), [], lookback=1)
    with pytest.raises(ValueError, match="train_ratio"):
        prepare_forecast_split(top_df, ["200", "100"], lookback=1, train_ratio=1.0)
    with pytest.raises(TypeError, match="Date"):
        prepare_forecast_split(
            pl.DataFrame({"200": np.arange(6, dtype=np.float64)}),
            ["200"],
            lookback=1,
        )
    with pytest.raises(TypeError, match="sequence of SID strings"):
        prepare_forecast_split(top_df, "ab", lookback=1)
    with pytest.raises(ValueError, match="at least"):
        prepare_forecast_split(top_df.slice(0, 2), ["200", "100"], lookback=2)

    unsorted = pl.Series(
        "Date",
        [
            datetime(2020, 1, 1, 0),
            datetime(2020, 1, 1, 2),
            datetime(2020, 1, 1, 1),
            datetime(2020, 1, 1, 3),
        ],
        dtype=pl.Datetime("us"),
    )
    with pytest.raises(ValueError, match="strictly increasing"):
        prepare_forecast_split(
            pl.DataFrame({"Date": unsorted, "200": np.arange(4, dtype=np.float64)}),
            ["200"],
            lookback=1,
            val_ratio=0.0,
        )


def test_aggregate_and_select_top_sids_reindex_complete_regular_grid() -> None:
    t0 = datetime(2020, 1, 1, 0, 0, 0)
    alerts = pl.DataFrame(
        [
            {"Date": t0, "SID": "100"},
            {"Date": t0, "SID": "100"},
            {"Date": t0 + timedelta(hours=3), "SID": "200"},
            {"Date": t0 + timedelta(hours=3), "SID": "200"},
            # Non-top SID defines the final capture timestamp at t0 + 5h
            {"Date": t0 + timedelta(hours=5), "SID": "300"},
        ]
    )

    grouped, freq = aggregate_by_sid(alerts, min_periods=10)
    top_df, top_sids = select_top_sids(alerts, freq, n_sids=2)

    expected_dates = _date_range(t0, 6)
    assert freq == "h"
    assert grouped["Date"].equals(expected_dates)
    assert top_df["Date"].equals(expected_dates)
    assert top_sids == ["100", "200"]
    assert top_df["100"].to_list() == [2.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    assert top_df["200"].to_list() == [0.0, 0.0, 0.0, 2.0, 0.0, 0.0]


def test_arcsinh_scaler_handles_all_zero_columns_spikes_and_roundtrip() -> None:
    train = np.array([[0.0, 0.0], [0.0, 10.0], [0.0, 20.0]], dtype=np.float64)
    scaler = ArcsinhScaler(min_scale=1.0, clip_non_negative=True)
    scaled_train = scaler.fit_transform(train)

    assert scaler.scales_.shape == (2,)
    assert scaler.scales_[0] == pytest.approx(1.0)
    assert scaler.scales_[1] == pytest.approx(10.0)
    assert scaled_train[0, 0] == pytest.approx(0.0)
    np.testing.assert_allclose(scaler.inverse_transform(scaled_train), train)

    test = np.array([[5.0, 5000.0]], dtype=np.float64)
    scaled_test = scaler.transform(test)
    assert np.isfinite(scaled_test).all()
    np.testing.assert_allclose(scaler.inverse_transform(scaled_test), test)

    # Negative predictions clamp cleanly to 0.0 when clip_non_negative=True
    neg = scaler.inverse_transform(np.array([[-2.0, -1.0]], dtype=np.float64))
    np.testing.assert_allclose(neg, [[0.0, 0.0]])


def test_prepare_forecast_split_creates_leak_free_train_val_test_windows() -> None:
    dates = _date_range(datetime(2020, 1, 1), 30)
    col_200 = np.zeros(30, dtype=np.float64)
    col_200[-1] = 500.0  # All-zero in train, spikes only in test
    df = pl.DataFrame(
        {
            "Date": dates,
            "100": np.linspace(0.0, 29.0, 30),
            "200": col_200,
        }
    )

    scaler, split = prepare_forecast_split(
        df,
        ["100", "200"],
        lookback=4,
        train_ratio=0.5,
        val_ratio=0.2,
    )

    assert isinstance(scaler, ArcsinhScaler)
    assert scaler.scales_[1] == pytest.approx(1.0)  # Zero test leakage from the 500.0 tail spike
    assert split.train_x.shape[1:] == (4, 2)
    assert split.val_x is not None
    assert split.val_y is not None
    assert split.val_index is not None
    assert split.val_x.shape[1:] == (4, 2)
    assert split.test_x.shape[1:] == (4, 2)
    assert len(split.val_index) == split.val_y.shape[0]
    assert len(split.test_index) == split.test_y.shape[0]
    assert split.val_index[-1] < split.test_index[0]

    expected_test = (
        df.filter(pl.col("Date").is_in(split.test_index)).select(["100", "200"]).to_numpy()
    )
    np.testing.assert_allclose(
        scaler.inverse_transform(split.test_y),
        expected_test,
    )
