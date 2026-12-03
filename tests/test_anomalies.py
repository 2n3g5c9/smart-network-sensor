from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta
from typing import Any

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from smart_network_sensor.anomalies import (
    META_ALERT_COLUMNS,
    AlertSummary,
    AnomalyWindow,
    aggregate_meta_alerts,
    detect_anomalies,
    summarize_meta_alerts,
)
from smart_network_sensor.timeseries import Frequency

_ALERT_SCHEMA: dict[str, pl.DataType] = {
    "Date": pl.Datetime("us"),
    "GID": pl.String(),
    "SID": pl.String(),
    "Rev": pl.String(),
    "Description": pl.String(),
    "Classification": pl.String(),
    "Priority": pl.String(),
    "IPsrc": pl.String(),
    "Psrc": pl.String(),
    "IPdst": pl.String(),
    "Pdst": pl.String(),
}


def _date_range(start: datetime, periods: int, *, freq: Frequency = "h") -> pl.Series:
    step = timedelta(hours=1) if freq == "h" else timedelta(days=1)
    if periods == 0:
        return pl.Series("Date", [], dtype=pl.Datetime("us"))
    return pl.Series("Date", [start + i * step for i in range(periods)], dtype=pl.Datetime("us"))


def _make_alert_row(
    date: datetime | None,
    *,
    gid: str = "1",
    sid: str = "100",
    rev: str = "1",
    description: str | None = "Port Scan",
    classification: str | None = "Attempted Recon",
    priority: str | None = "2",
    ip_src: str = "10.0.0.1",
    p_src: str | None = "12345",
    ip_dst: str = "10.0.0.2",
    p_dst: str | None = "80",
) -> dict[str, Any]:
    return {
        "Date": date,
        "GID": gid,
        "SID": sid,
        "Rev": rev,
        "Description": description,
        "Classification": classification,
        "Priority": priority,
        "IPsrc": ip_src,
        "Psrc": p_src,
        "IPdst": ip_dst,
        "Pdst": p_dst,
    }


def _make_alerts_df(rows: list[dict[str, Any]]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=_ALERT_SCHEMA)


def test_meta_alert_columns_and_frozen_dataclasses() -> None:
    assert META_ALERT_COLUMNS == (
        "Description",
        "Priority",
        "Date",
        "IPsrc",
        "Psrc",
        "IPdst",
        "Pdst",
    )

    start = datetime(2020, 1, 1, 10, 0, 0)
    end = datetime(2020, 1, 1, 11, 0, 0)
    window = AnomalyWindow(start=start, end=end)
    assert window.start == start
    assert window.end == end
    assert window == AnomalyWindow(start=start, end=end)
    assert hash(window) == hash(AnomalyWindow(start=start, end=end))

    window_field = "start"
    with pytest.raises(FrozenInstanceError):
        setattr(window, window_field, end)

    summary = AlertSummary(
        raw_test_alerts=100,
        meta_alert_count=2,
        compression_ratio=98.0,
        spotted_machines=4,
        spotted_ports=3,
        most_aggressive_machines=["10.0.0.1"],
        most_targeted_machines=["10.0.0.2"],
    )
    assert summary.raw_test_alerts == 100
    assert summary.meta_alert_count == 2
    assert summary.compression_ratio == pytest.approx(98.0)
    assert summary.spotted_machines == 4
    assert summary.spotted_ports == 3
    assert summary.most_aggressive_machines == ["10.0.0.1"]
    assert summary.most_targeted_machines == ["10.0.0.2"]

    summary_field = "meta_alert_count"
    with pytest.raises(FrozenInstanceError):
        setattr(summary, summary_field, 5)


@pytest.mark.parametrize(
    ("freq", "expected_delta"),
    [
        ("h", timedelta(hours=1)),
        ("D", timedelta(days=1)),
    ],
)
def test_detect_anomalies_single_point_spike_uses_minimum_window(
    freq: Frequency,
    expected_delta: timedelta,
) -> None:
    dates = _date_range(datetime(2020, 1, 1), 30, freq=freq)
    predicted = pl.DataFrame({"Date": dates, "100": [1.0] * 30})
    actual_vals = [1.0] * 30
    actual_vals[10] = 50.0
    actual = pl.DataFrame({"Date": dates, "100": actual_vals})

    anomalies = detect_anomalies(actual, predicted, freq=freq, sigma=3.0)

    assert list(anomalies.keys()) == ["100"]
    assert anomalies["100"] == [
        AnomalyWindow(start=dates[10], end=dates[10] + expected_delta),
    ]

    # Spike on final timestamp dates[-1] still opens a full minimum-width window
    tail_vals = [1.0] * 30
    tail_vals[-1] = 50.0
    tail_anomalies = detect_anomalies(
        pl.DataFrame({"Date": dates, "100": tail_vals}),
        predicted,
        freq=freq,
        sigma=3.0,
    )
    assert tail_anomalies == {
        "100": [AnomalyWindow(start=dates[-1], end=dates[-1] + expected_delta)],
    }


def test_detect_anomalies_extends_two_and_three_contiguous_hourly_spikes() -> None:
    dates = _date_range(datetime(2020, 1, 1), 30, freq="h")
    predicted = pl.DataFrame({"Date": dates, "100": [1.0] * 30})

    # Two contiguous hourly spikes -> window ends at dates[11], dates[11] not reopened
    actual_two = [1.0] * 30
    actual_two[10] = 50.0
    actual_two[11] = 45.0
    anomalies_two = detect_anomalies(
        pl.DataFrame({"Date": dates, "100": actual_two}),
        predicted,
        freq="h",
        sigma=3.0,
    )
    assert anomalies_two == {"100": [AnomalyWindow(start=dates[10], end=dates[11])]}

    # Three contiguous hourly spikes -> window extends to dates_40[12]
    actual_three = [1.0] * 40
    dates_40 = _date_range(datetime(2020, 1, 1), 40, freq="h")
    actual_three[10] = 50.0
    actual_three[11] = 45.0
    actual_three[12] = 40.0
    anomalies_three = detect_anomalies(
        pl.DataFrame({"Date": dates_40, "100": actual_three}),
        pl.DataFrame({"Date": dates_40, "100": [1.0] * 40}),
        freq="h",
        sigma=3.0,
    )
    assert anomalies_three == {"100": [AnomalyWindow(start=dates_40[10], end=dates_40[12])]}


def test_detect_anomalies_extends_on_abs_error_but_requires_positive_to_open() -> None:
    dates = _date_range(datetime(2020, 1, 1), 40, freq="h")
    predicted = pl.DataFrame({"Date": dates, "100": [10.0] * 40, "200": [10.0] * 40})

    # SID "100": positive opening spike followed by large negative residuals extends window
    vals_100 = [10.0] * 40
    vals_100[10] = 80.0
    vals_100[11] = -60.0
    vals_100[12] = -55.0

    # SID "200": standalone negative error never opens a window
    vals_200 = [10.0] * 40
    vals_200[15] = -80.0

    actual = pl.DataFrame({"Date": dates, "100": vals_100, "200": vals_200})
    anomalies = detect_anomalies(actual, predicted, freq="h", sigma=3.0)

    assert anomalies == {"100": [AnomalyWindow(start=dates[10], end=dates[12])]}


def test_detect_anomalies_sub_period_spacing_preserves_min_window_and_skips_overlap() -> None:
    dates = _date_range(datetime(2020, 1, 1), 60, freq="h")
    predicted = pl.DataFrame({"Date": dates, "100": [0.0] * 60})
    actual_vals = [0.0] * 60
    actual_vals[5] = 100.0
    actual_vals[6] = 90.0
    actual_vals[12] = 100.0
    actual_vals[40] = 100.0
    actual = pl.DataFrame({"Date": dates, "100": actual_vals})

    anomalies = detect_anomalies(actual, predicted, freq="D", sigma=2.5)

    assert anomalies == {
        "100": [
            AnomalyWindow(start=dates[5], end=dates[5] + timedelta(days=1)),
            AnomalyWindow(start=dates[40], end=dates[40] + timedelta(days=1)),
        ]
    }


def test_detect_anomalies_multiple_sids_and_sigma_sensitivity() -> None:
    dates = _date_range(datetime(2020, 1, 1), 30, freq="h")
    predicted = pl.DataFrame(
        {"Date": dates, "100": [0.0] * 30, "200": [0.0] * 30, "300": [0.0] * 30}
    )
    vals_100 = [0.0] * 30
    vals_100[5] = 50.0
    vals_100[20] = 50.0

    # Moderate spike (~3.1 sigma) in SID "300" when background fluctuates slightly
    vals_300 = [0.0, 1.0] * 15
    vals_300[10] = 2.5

    actual = pl.DataFrame({"Date": dates, "100": vals_100, "200": [0.0] * 30, "300": vals_300})

    strict = detect_anomalies(actual, predicted, freq="h", sigma=3.5)
    assert strict == {
        "100": [
            AnomalyWindow(start=dates[5], end=dates[6]),
            AnomalyWindow(start=dates[20], end=dates[21]),
        ]
    }
    assert "200" not in strict
    assert "300" not in strict

    relaxed = detect_anomalies(actual, predicted, freq="h", sigma=2.0)
    assert "100" in relaxed
    assert "200" not in relaxed
    assert relaxed["300"] == [AnomalyWindow(start=dates[10], end=dates[11])]


def test_detect_anomalies_handles_constant_error_and_nan_std_safely() -> None:
    dates = _date_range(datetime(2020, 1, 1), 30, freq="h")

    # Constant zero error, constant 0.7 float error (prone to rounding), inf, and all-NaN columns
    actual = pl.DataFrame(
        {
            "Date": dates,
            "const_zero": [5.0] * 30,
            "const_float": [1.7] * 30,
            "all_nan": [float("nan")] * 30,
            "single_valid": [2.0] + [float("nan")] * 29,
            "has_inf": [1.0] * 29 + [float("inf")],
        }
    )
    predicted = pl.DataFrame(
        {
            "Date": dates,
            "const_zero": [5.0] * 30,
            "const_float": [1.0] * 30,
            "all_nan": [0.0] * 30,
            "single_valid": [1.0] * 30,
            "has_inf": [1.0] * 30,
        }
    )

    assert detect_anomalies(actual, predicted, freq="h", sigma=3.0) == {}
    # Even very small sigma must not fire on floating-point rounding noise in constant errors
    assert detect_anomalies(actual, predicted, freq="h", sigma=0.01) == {}

    # 1-row DataFrame (std is NaN)
    one_row_dt = _date_range(datetime(2020, 1, 1), 1, freq="h")
    assert (
        detect_anomalies(
            pl.DataFrame({"Date": one_row_dt, "100": [5.0]}),
            pl.DataFrame({"Date": one_row_dt, "100": [1.0]}),
            freq="h",
        )
        == {}
    )

    # Empty rows and empty SID columns
    empty_rows = pl.DataFrame(schema={"Date": pl.Datetime("us"), "100": pl.Float64})
    assert detect_anomalies(empty_rows, empty_rows.clone(), freq="h") == {}

    empty_cols = pl.DataFrame({"Date": dates})
    assert detect_anomalies(empty_cols, empty_cols.clone(), freq="h") == {}

    # Isolated NaN values must never trigger false anomalies, while real spikes still detect;
    # inf and all-NaN sibling columns are skipped cleanly without hiding valid SID spikes
    mixed_actual = [0.0] * 30
    mixed_actual[5] = float("nan")
    mixed_actual[15] = 50.0
    mixed_res = detect_anomalies(
        pl.DataFrame(
            {
                "Date": dates,
                "has_inf": [1.0] * 29 + [float("inf")],
                "all_nan": [float("nan")] * 30,
                "100": mixed_actual,
            }
        ),
        pl.DataFrame(
            {
                "Date": dates,
                "has_inf": [1.0] * 30,
                "all_nan": [0.0] * 30,
                "100": [0.0] * 30,
            }
        ),
        freq="h",
    )
    assert mixed_res == {"100": [AnomalyWindow(start=dates[15], end=dates[16])]}


@pytest.mark.parametrize("bad_freq", ["H", "d", "W", "", 1, None])
def test_detect_anomalies_validates_freq(bad_freq: Any) -> None:
    dates = _date_range(datetime(2020, 1, 1), 5, freq="h")
    df = pl.DataFrame({"Date": dates, "100": [1.0] * 5})
    with pytest.raises(ValueError, match="freq"):
        detect_anomalies(df, df, freq=bad_freq)


@pytest.mark.parametrize(
    "bad_sigma",
    [0.0, -1.0, -0.001, float("nan"), float("inf"), float("-inf"), False, True, "3.0"],
)
def test_detect_anomalies_validates_sigma(bad_sigma: Any) -> None:
    dates = _date_range(datetime(2020, 1, 1), 5, freq="h")
    df = pl.DataFrame({"Date": dates, "100": [1.0] * 5})
    with pytest.raises(ValueError, match="sigma"):
        detect_anomalies(df, df, freq="h", sigma=bad_sigma)


def test_detect_anomalies_validates_dates_shapes_and_columns() -> None:
    dates = _date_range(datetime(2020, 1, 1), 5, freq="h")
    df = pl.DataFrame({"Date": dates, "100": [1.0] * 5, "200": [2.0] * 5})

    # Missing Datetime 'Date' column
    non_dt = pl.DataFrame({"100": [1.0] * 5, "200": [2.0] * 5})
    with pytest.raises(TypeError, match="Date"):
        detect_anomalies(non_dt, df, freq="h")
    with pytest.raises(TypeError, match="Date"):
        detect_anomalies(df, non_dt, freq="h")

    # Shape mismatch
    with pytest.raises(ValueError, match="Shape"):
        detect_anomalies(df, df.slice(0, 4), freq="h")
    with pytest.raises(ValueError, match="Shape"):
        detect_anomalies(df, df.select("Date", "100"), freq="h")

    # Column name / order mismatch
    reordered = df.select("Date", "200", "100")
    with pytest.raises(ValueError, match="Column"):
        detect_anomalies(df, reordered, freq="h")

    renamed = df.rename({"200": "999"})
    with pytest.raises(ValueError, match="Column"):
        detect_anomalies(df, renamed, freq="h")

    # Date timestamp mismatch
    shifted = pl.DataFrame(
        {
            "Date": _date_range(datetime(2020, 1, 2), 5, freq="h"),
            "100": [1.0] * 5,
            "200": [2.0] * 5,
        }
    )
    with pytest.raises(ValueError, match="Date"):
        detect_anomalies(df, shifted, freq="h")

    # Non-monotonic / duplicate / null Date column
    unsorted_dt = pl.Series(
        "Date",
        [dates[0], dates[2], dates[1], dates[3], dates[4]],
        dtype=pl.Datetime("us"),
    )
    unsorted = pl.DataFrame({"Date": unsorted_dt, "100": [1.0] * 5})
    with pytest.raises(ValueError, match="strictly increasing"):
        detect_anomalies(unsorted, unsorted.clone(), freq="h")

    dup_dt = pl.Series(
        "Date",
        [dates[0], dates[1], dates[1], dates[2], dates[3]],
        dtype=pl.Datetime("us"),
    )
    dup_df = pl.DataFrame({"Date": dup_dt, "100": [1.0] * 5})
    with pytest.raises(ValueError, match="strictly increasing"):
        detect_anomalies(dup_df, dup_df.clone(), freq="h")

    null_dt = pl.Series("Date", [dates[0], None, dates[2]], dtype=pl.Datetime("us"))
    null_df = pl.DataFrame({"Date": null_dt, "100": [1.0, 2.0, 3.0]})
    with pytest.raises(ValueError, match="strictly increasing"):
        detect_anomalies(null_df, null_df.clone(), freq="h")


def test_aggregate_meta_alerts_returns_typed_empty_dataframe() -> None:
    start = datetime(2020, 1, 1, 10, 0, 0)
    alerts = _make_alerts_df(
        [
            _make_alert_row(start),  # Exactly on window.start -> excluded
            _make_alert_row(start + timedelta(hours=1)),  # Exactly on window.end -> excluded
        ]
    )

    # Empty anomaly dict
    empty_from_map = aggregate_meta_alerts(alerts, {})
    assert empty_from_map.is_empty()
    assert tuple(empty_from_map.columns) == META_ALERT_COLUMNS

    # Window boundaries are strictly open: (start, end)
    window = AnomalyWindow(start=start, end=start + timedelta(hours=1))
    empty_from_boundaries = aggregate_meta_alerts(alerts, {"100": [window]})
    assert empty_from_boundaries.is_empty()
    assert tuple(empty_from_boundaries.columns) == META_ALERT_COLUMNS

    # Empty alerts DataFrame with required columns
    empty_alerts = pl.DataFrame(schema=_ALERT_SCHEMA)
    empty_from_alerts = aggregate_meta_alerts(empty_alerts, {"100": [window]})
    assert empty_from_alerts.is_empty()
    assert tuple(empty_from_alerts.columns) == META_ALERT_COLUMNS

    # Alerts with null Description inside window yield typed empty DataFrame
    null_desc_alerts = _make_alerts_df(
        [_make_alert_row(start + timedelta(minutes=10), description=None)]
    )
    empty_from_null_keys = aggregate_meta_alerts(null_desc_alerts, {"100": [window]})
    assert empty_from_null_keys.is_empty()
    assert tuple(empty_from_null_keys.columns) == META_ALERT_COLUMNS

    # Null, zero-width, and reversed windows are skipped safely
    valid_alert = _make_alerts_df([_make_alert_row(start + timedelta(minutes=10))])
    none_ts: Any = None
    invalid_windows = [
        AnomalyWindow(start=none_ts, end=start + timedelta(hours=1)),
        AnomalyWindow(start=start, end=none_ts),
        AnomalyWindow(start=none_ts, end=none_ts),
        AnomalyWindow(start=start + timedelta(hours=1), end=start),
        AnomalyWindow(start=start, end=start),
    ]
    empty_from_invalid_windows = aggregate_meta_alerts(valid_alert, {"100": invalid_windows})
    assert empty_from_invalid_windows.is_empty()
    assert tuple(empty_from_invalid_windows.columns) == META_ALERT_COLUMNS


def test_aggregate_meta_alerts_deduplication_and_null_stripping() -> None:
    start = datetime(2020, 1, 1, 10, 0, 0)
    t1 = start + timedelta(minutes=15)
    t2 = start + timedelta(minutes=30)
    t3 = start + timedelta(minutes=45)

    alerts = _make_alerts_df(
        [
            _make_alert_row(
                t1,
                sid="100",
                rev="1",
                classification="Recon",
                p_src="12345",
                p_dst="80",
            ),
            # Duplicate of row 0 differing only in GID/SID/Rev/Classification
            _make_alert_row(
                t1,
                gid="2",
                sid="200",
                rev="9",
                classification="Other",
                p_src="12345",
                p_dst="80",
            ),
            # Same (Description, Priority) with missing Psrc
            _make_alert_row(t2, ip_dst="10.0.0.3", p_src=None, p_dst="443"),
            # ICMP alert with both ports missing -> empty lists
            _make_alert_row(
                t3,
                description="ICMP Ping",
                priority="3",
                ip_src="10.0.0.9",
                p_src=None,
                ip_dst="10.0.0.10",
                p_dst=None,
            ),
        ]
    )

    window = AnomalyWindow(start=start, end=start + timedelta(hours=1))
    meta = aggregate_meta_alerts(alerts, {"100": [window]})

    assert tuple(meta.columns) == META_ALERT_COLUMNS
    assert list(zip(meta["Description"].to_list(), meta["Priority"].to_list(), strict=True)) == [
        ("ICMP Ping", "3"),
        ("Port Scan", "2"),
    ]

    icmp = meta.row(0, named=True)
    assert icmp["Date"] == [t3]
    assert icmp["IPsrc"] == ["10.0.0.9"]
    assert icmp["Psrc"] == []
    assert icmp["IPdst"] == ["10.0.0.10"]
    assert icmp["Pdst"] == []

    scan = meta.row(1, named=True)
    assert scan["Date"] == [t1, t2]
    assert scan["IPsrc"] == ["10.0.0.1"]
    assert scan["Psrc"] == ["12345"]
    assert scan["IPdst"] == ["10.0.0.2", "10.0.0.3"]
    assert scan["Pdst"] == ["443", "80"]

    # Also works when optional Snort metadata columns are absent
    minimal_alerts = alerts.select(list(META_ALERT_COLUMNS))
    minimal_meta = aggregate_meta_alerts(minimal_alerts, {"100": [window]})
    assert_frame_equal(minimal_meta, meta)

    # Unsorted alerts (including a null Date row) fall back to filter masking with identical output
    unsorted_rows = [
        _make_alert_row(
            t3,
            description="ICMP Ping",
            priority="3",
            ip_src="10.0.0.9",
            p_src=None,
            ip_dst="10.0.0.10",
            p_dst=None,
        ),
        _make_alert_row(None, description="Should Be Ignored", priority="1"),
        _make_alert_row(t2, ip_dst="10.0.0.3", p_src=None, p_dst="443"),
        _make_alert_row(t1, p_src="12345", p_dst="80"),
    ]
    unsorted_alerts = _make_alerts_df(unsorted_rows)
    assert not unsorted_alerts["Date"].is_sorted()
    unsorted_meta = aggregate_meta_alerts(unsorted_alerts, {"100": [window]})
    assert_frame_equal(unsorted_meta, meta)


def test_aggregate_meta_alerts_deduplicates_overlapping_windows_and_preserves_distinct_alerts() -> (
    None
):
    start = datetime(2020, 1, 1, 10, 0, 0)
    t_inside = start + timedelta(minutes=20)
    t_later = start + timedelta(hours=3, minutes=10)

    alerts = _make_alerts_df(
        [
            # Two DIFFERENT alert types firing on the exact same packet (must both be kept!)
            _make_alert_row(
                t_inside,
                description="Zeta Alert",
                priority="2",
                p_src=None,
                p_dst="80",
            ),
            _make_alert_row(
                t_inside,
                description="Alpha Alert",
                priority="1",
                p_src=None,
                p_dst="80",
            ),
            # Another alert in a separate later window
            _make_alert_row(
                t_later,
                description="Alpha Alert",
                priority="1",
                ip_src="10.0.0.5",
                p_src="5555",
                ip_dst="10.0.0.6",
                p_dst="22",
            ),
        ]
    )

    # Identical and differently-sized overlapping windows across different SIDs
    w_exact = AnomalyWindow(start=start, end=start + timedelta(hours=1))
    w_wider_same_alerts = AnomalyWindow(start=start, end=start + timedelta(hours=2))
    w_later = AnomalyWindow(
        start=start + timedelta(hours=3),
        end=start + timedelta(hours=4),
    )

    meta = aggregate_meta_alerts(
        alerts,
        {
            "100": [w_exact, w_later],
            "200": [w_exact, w_wider_same_alerts],
        },
    )

    # Sorted by ("Description", "Priority"), duplicate windows collapsed, distinct alert types kept
    assert list(zip(meta["Description"].to_list(), meta["Priority"].to_list(), strict=True)) == [
        ("Alpha Alert", "1"),
        ("Alpha Alert", "1"),
        ("Zeta Alert", "2"),
    ]
    alpha_dates = {tuple(meta["Date"][0]), tuple(meta["Date"][1])}
    assert alpha_dates == {(t_inside,), (t_later,)}
    zeta_row = meta.row(2, named=True)
    assert zeta_row["Date"] == [t_inside]
    assert zeta_row["Psrc"] == []

    # Distinct float("nan") instances in object columns still deduplicate deterministically
    nan_a = float("nan")
    nan_b = float("nan")
    assert nan_a is not nan_b
    nan_alerts = pl.DataFrame(
        {
            "Date": [t_inside, t_inside],
            "Description": ["ICMP Flood", "ICMP Flood"],
            "Priority": ["2", "2"],
            "IPsrc": ["10.0.0.1", "10.0.0.1"],
            "Psrc": pl.Series([nan_a, nan_b], dtype=pl.Float64),
            "IPdst": ["10.0.0.2", "10.0.0.2"],
            "Pdst": pl.Series([nan_a, nan_b], dtype=pl.Float64),
        }
    )
    deduped_nans = aggregate_meta_alerts(
        nan_alerts,
        {"100": [w_exact], "200": [w_wider_same_alerts]},
    )
    assert len(deduped_nans) == 1
    assert deduped_nans["Psrc"][0].to_list() == []
    assert deduped_nans["Pdst"][0].to_list() == []


def test_aggregate_meta_alerts_validates_required_columns_and_date_dtype() -> None:
    start = datetime(2020, 1, 1, 10, 0, 0)
    full_alerts = _make_alerts_df([_make_alert_row(start + timedelta(minutes=5))])

    for col in ("Date", "Description", "Priority", "IPsrc", "Psrc", "IPdst", "Pdst"):
        missing_df = full_alerts.drop(col)
        with pytest.raises(ValueError, match=col):
            aggregate_meta_alerts(missing_df, {})

    bad_date = full_alerts.with_columns(pl.lit("2020-01-01 10:05:00").alias("Date"))
    with pytest.raises(ValueError, match="datetime"):
        aggregate_meta_alerts(bad_date, {})


def test_summarize_meta_alerts_metrics_null_filtering_and_deterministic_ties() -> None:
    # 201 raw alerts -> raw_test_alerts = 201 // 2 = 100
    raw = pl.DataFrame({"SID": ["1"] * 201})
    meta = pl.DataFrame(
        {
            "Description": ["Alert A", "Alert B"],
            "Priority": ["1", "2"],
            "Date": [[datetime(2020, 1, 1)], [datetime(2020, 1, 2)]],
            # "1.1.1.1" appears 2x; "2.2.2.2" and "3.3.3.3" tie at 1x -> deterministic order
            "IPsrc": [
                ["1.1.1.1", "3.3.3.3", None],
                ["1.1.1.1", "2.2.2.2"],
            ],
            "Psrc": [
                ["1000", None],
                ["2000", None],
            ],
            # "9.9.9.9" appears 2x; "7.7.7.7" and "8.8.8.8" tie at 1x
            "IPdst": [
                ["9.9.9.9", "8.8.8.8"],
                ["9.9.9.9", "7.7.7.7", None],
            ],
            "Pdst": [
                ["80", None],
                ["443", "80"],
            ],
        }
    )

    summary = summarize_meta_alerts(raw, meta, top_k=2)

    assert summary == AlertSummary(
        raw_test_alerts=100,
        meta_alert_count=2,
        compression_ratio=98.0,
        spotted_machines=6,  # 1.1.1.1, 2.2.2.2, 3.3.3.3, 7.7.7.7, 8.8.8.8, 9.9.9.9
        spotted_ports=4,  # 1000, 2000, 80, 443 (excludes None)
        most_aggressive_machines=["1.1.1.1", "2.2.2.2"],
        most_targeted_machines=["9.9.9.9", "7.7.7.7"],
    )

    # Overlapping hosts/ports between src and dst are counted once in spotted_*
    overlap_meta = pl.DataFrame(
        {
            "Description": ["Overlap"],
            "Priority": ["1"],
            "Date": [[datetime(2020, 1, 1)]],
            "IPsrc": [["10.0.0.1", "10.0.0.2"]],
            "Psrc": [["80", "443"]],
            "IPdst": [["10.0.0.2", "10.0.0.3"]],
            "Pdst": [["443", "8080"]],
        }
    )
    overlap_summary = summarize_meta_alerts(raw, overlap_meta, top_k=5)
    assert overlap_summary.spotted_machines == 3
    assert overlap_summary.spotted_ports == 3
    assert overlap_summary.most_aggressive_machines == ["10.0.0.1", "10.0.0.2"]
    assert overlap_summary.most_targeted_machines == ["10.0.0.2", "10.0.0.3"]

    # When test_start is provided, raw_test_alerts counts exact alerts at or after test_start
    skewed_raw = pl.DataFrame(
        {
            "Date": [
                datetime(2020, 1, 1, 0, 0, 0),
                datetime(2020, 1, 1, 1, 0, 0),
                datetime(2020, 1, 1, 2, 0, 0),
                datetime(2020, 1, 2, 0, 0, 0),
            ],
            "SID": ["1", "1", "1", "1"],
        }
    )
    exact_summary = summarize_meta_alerts(
        skewed_raw,
        overlap_meta,
        test_start=datetime(2020, 1, 2, 0, 0, 0),
    )
    assert exact_summary.raw_test_alerts == 1
    assert exact_summary.compression_ratio == pytest.approx(0.0)


def test_summarize_meta_alerts_handles_empty_inputs() -> None:
    empty_meta = aggregate_meta_alerts(pl.DataFrame(schema=_ALERT_SCHEMA), {})
    raw_200 = pl.DataFrame({"SID": ["1"] * 200})

    # Empty meta_alerts with non-empty raw_alerts
    summary_no_meta = summarize_meta_alerts(raw_200, empty_meta)
    assert summary_no_meta == AlertSummary(
        raw_test_alerts=100,
        meta_alert_count=0,
        compression_ratio=100.0,
        spotted_machines=0,
        spotted_ports=0,
        most_aggressive_machines=[],
        most_targeted_machines=[],
    )

    # Bare empty DataFrame for meta_alerts and empty raw_alerts (0 and 1 rows -> raw_test_alerts=0)
    for raw_small in (pl.DataFrame(), pl.DataFrame({"SID": ["1"]})):
        summary_zero_raw = summarize_meta_alerts(raw_small, pl.DataFrame())
        assert summary_zero_raw == AlertSummary(
            raw_test_alerts=0,
            meta_alert_count=0,
            compression_ratio=0.0,
            spotted_machines=0,
            spotted_ports=0,
            most_aggressive_machines=[],
            most_targeted_machines=[],
        )

    # Non-empty meta_alerts with zero raw_test_alerts -> compression_ratio = 0.0 (no ZeroDivision)
    non_empty_meta = pl.DataFrame(
        {
            "Description": ["Alert"],
            "Priority": ["1"],
            "Date": [[datetime(2020, 1, 1)]],
            "IPsrc": [["10.0.0.1"]],
            "Psrc": [["1234"]],
            "IPdst": [["10.0.0.2"]],
            "Pdst": [["80"]],
        }
    )
    summary_no_raw = summarize_meta_alerts(pl.DataFrame(), non_empty_meta)
    assert summary_no_raw.raw_test_alerts == 0
    assert summary_no_raw.meta_alert_count == 1
    assert summary_no_raw.compression_ratio == 0.0
    assert summary_no_raw.spotted_machines == 2
    assert summary_no_raw.spotted_ports == 2


@pytest.mark.parametrize("bad_top_k", [0, -1, -10, False, True, 1.5])
def test_summarize_meta_alerts_validates_top_k(bad_top_k: Any) -> None:
    with pytest.raises(ValueError, match="top_k"):
        summarize_meta_alerts(pl.DataFrame(), pl.DataFrame(), top_k=bad_top_k)


def test_summarize_meta_alerts_validates_non_empty_meta_columns() -> None:
    raw = pl.DataFrame({"SID": ["1"] * 10})
    bad_meta = pl.DataFrame({"IPsrc": [["1.1.1.1"]]})
    with pytest.raises(ValueError, match="missing required columns"):
        summarize_meta_alerts(raw, bad_meta)


def test_detect_aggregate_summarize_end_to_end() -> None:
    dates = _date_range(datetime(2020, 1, 1), 30, freq="h")
    predicted = pl.DataFrame({"Date": dates, "100": [1.0] * 30})
    actual_vals = [1.0] * 30
    actual_vals[10] = 40.0
    actual = pl.DataFrame({"Date": dates, "100": actual_vals})

    anomalies = detect_anomalies(actual, predicted, freq="h", sigma=3.0)
    assert anomalies == {"100": [AnomalyWindow(start=dates[10], end=dates[11])]}

    spike_start = dates[10]
    raw_rows = [
        _make_alert_row(
            dates[0] + timedelta(minutes=i),
            description="Background Noise",
            priority="3",
            ip_src="192.168.1.1",
            p_src=str(3000 + i),
            ip_dst="192.168.1.2",
            p_dst="80",
        )
        for i in range(18)
    ]
    raw_rows.extend(
        [
            _make_alert_row(
                spike_start + timedelta(minutes=10),
                description="SYN Flood",
                priority="1",
                ip_src="10.1.1.1",
                p_src="40000",
                ip_dst="10.2.2.2",
                p_dst="443",
            ),
            _make_alert_row(
                spike_start + timedelta(minutes=25),
                description="SYN Flood",
                priority="1",
                ip_src="10.1.1.1",
                p_src=None,
                ip_dst="10.2.2.2",
                p_dst="443",
            ),
        ]
    )
    raw_alerts = _make_alerts_df(raw_rows)

    meta = aggregate_meta_alerts(raw_alerts, anomalies)
    summary = summarize_meta_alerts(raw_alerts, meta, top_k=5)

    assert len(meta) == 1
    assert summary == AlertSummary(
        raw_test_alerts=10,
        meta_alert_count=1,
        compression_ratio=90.0,
        spotted_machines=2,
        spotted_ports=2,
        most_aggressive_machines=["10.1.1.1"],
        most_targeted_machines=["10.2.2.2"],
    )
    summary_df = summary.to_frame()
    assert summary_df.columns == ["Metric", "Value"]
    assert "<table" in summary._repr_html_()
