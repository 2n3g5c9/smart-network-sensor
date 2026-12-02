from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
import pytest

from smart_network_sensor.anomalies import (
    META_ALERT_COLUMNS,
    AlertSummary,
    AnomalyWindow,
    aggregate_meta_alerts,
    detect_anomalies,
    summarize_meta_alerts,
)
from smart_network_sensor.timeseries import Frequency


def _make_alert_row(
    date: Any,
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


def test_meta_alert_columns_and_frozen_dataclasses() -> None:
    assert META_ALERT_COLUMNS == ("Date", "IPsrc", "Psrc", "IPdst", "Pdst")

    start = pd.Timestamp("2020-01-01 10:00:00")
    end = pd.Timestamp("2020-01-01 11:00:00")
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
    index = pd.date_range("2020-01-01", periods=30, freq=freq)
    predicted = pd.DataFrame({"100": [1.0] * 30}, index=index)
    actual_vals = [1.0] * 30
    actual_vals[10] = 50.0
    actual = pd.DataFrame({"100": actual_vals}, index=index)

    anomalies = detect_anomalies(actual, predicted, freq=freq, sigma=3.0)

    assert list(anomalies.keys()) == ["100"]
    assert anomalies["100"] == [
        AnomalyWindow(start=index[10], end=index[10] + expected_delta),
    ]

    # Spike on final timestamp index[-1] still opens a full minimum-width window
    tail_vals = [1.0] * 30
    tail_vals[-1] = 50.0
    tail_anomalies = detect_anomalies(
        pd.DataFrame({"100": tail_vals}, index=index),
        predicted,
        freq=freq,
        sigma=3.0,
    )
    assert tail_anomalies == {
        "100": [AnomalyWindow(start=index[-1], end=index[-1] + expected_delta)],
    }


def test_detect_anomalies_extends_two_and_three_contiguous_hourly_spikes() -> None:
    index = pd.date_range("2020-01-01", periods=30, freq="h")
    predicted = pd.DataFrame({"100": [1.0] * 30}, index=index)

    # Two contiguous hourly spikes -> window ends at index[11], index[11] not reopened
    actual_two = [1.0] * 30
    actual_two[10] = 50.0
    actual_two[11] = 45.0
    anomalies_two = detect_anomalies(
        pd.DataFrame({"100": actual_two}, index=index),
        predicted,
        freq="h",
        sigma=3.0,
    )
    assert anomalies_two == {"100": [AnomalyWindow(start=index[10], end=index[11])]}

    # Three contiguous hourly spikes -> window extends to index[12]
    actual_three = [1.0] * 40
    index_40 = pd.date_range("2020-01-01", periods=40, freq="h")
    actual_three[10] = 50.0
    actual_three[11] = 45.0
    actual_three[12] = 40.0
    anomalies_three = detect_anomalies(
        pd.DataFrame({"100": actual_three}, index=index_40),
        pd.DataFrame({"100": [1.0] * 40}, index=index_40),
        freq="h",
        sigma=3.0,
    )
    assert anomalies_three == {"100": [AnomalyWindow(start=index_40[10], end=index_40[12])]}


def test_detect_anomalies_extends_on_abs_error_but_requires_positive_to_open() -> None:
    index = pd.date_range("2020-01-01", periods=40, freq="h")
    predicted = pd.DataFrame({"100": [10.0] * 40, "200": [10.0] * 40}, index=index)

    # SID "100": positive opening spike followed by large negative residuals extends window
    vals_100 = [10.0] * 40
    vals_100[10] = 80.0
    vals_100[11] = -60.0
    vals_100[12] = -55.0

    # SID "200": standalone negative error never opens a window
    vals_200 = [10.0] * 40
    vals_200[15] = -80.0

    actual = pd.DataFrame({"100": vals_100, "200": vals_200}, index=index)
    anomalies = detect_anomalies(actual, predicted, freq="h", sigma=3.0)

    assert anomalies == {"100": [AnomalyWindow(start=index[10], end=index[12])]}


def test_detect_anomalies_sub_period_spacing_preserves_min_window_and_skips_overlap() -> None:
    # Daily minimum window (24h) applied to hourly timestamps:
    # - contiguous spike at index[5], index[6] must NOT shrink end below index[5] + 1 day
    # - later spike at index[12] (inside [index[5], index[5] + 1 day]) must be skipped
    # - spike at index[40] (after index[5] + 1 day) opens a second window
    index = pd.date_range("2020-01-01", periods=60, freq="h")
    predicted = pd.DataFrame({"100": [0.0] * 60}, index=index)
    actual_vals = [0.0] * 60
    actual_vals[5] = 100.0
    actual_vals[6] = 90.0
    actual_vals[12] = 100.0
    actual_vals[40] = 100.0
    actual = pd.DataFrame({"100": actual_vals}, index=index)

    anomalies = detect_anomalies(actual, predicted, freq="D", sigma=2.5)

    assert anomalies == {
        "100": [
            AnomalyWindow(start=index[5], end=index[5] + timedelta(days=1)),
            AnomalyWindow(start=index[40], end=index[40] + timedelta(days=1)),
        ]
    }


def test_detect_anomalies_multiple_sids_and_sigma_sensitivity() -> None:
    index = pd.date_range("2020-01-01", periods=30, freq="h")
    predicted = pd.DataFrame(
        {"100": [0.0] * 30, "200": [0.0] * 30, "300": [0.0] * 30},
        index=index,
    )
    vals_100 = [0.0] * 30
    vals_100[5] = 50.0
    vals_100[20] = 50.0

    # Moderate spike (~3.1 sigma) in SID "300" when background fluctuates slightly
    vals_300 = [0.0, 1.0] * 15
    vals_300[10] = 2.5

    actual = pd.DataFrame(
        {"100": vals_100, "200": [0.0] * 30, "300": vals_300},
        index=index,
    )

    strict = detect_anomalies(actual, predicted, freq="h", sigma=3.5)
    assert strict == {
        "100": [
            AnomalyWindow(start=index[5], end=index[6]),
            AnomalyWindow(start=index[20], end=index[21]),
        ]
    }
    assert "200" not in strict
    assert "300" not in strict

    relaxed = detect_anomalies(actual, predicted, freq="h", sigma=2.0)
    assert "100" in relaxed
    assert "200" not in relaxed
    assert relaxed["300"] == [AnomalyWindow(start=index[10], end=index[11])]


def test_detect_anomalies_handles_constant_error_and_nan_std_safely() -> None:
    index = pd.date_range("2020-01-01", periods=30, freq="h")

    # Constant zero error, constant 0.7 float error (prone to rounding), inf, and all-NaN columns
    actual = pd.DataFrame(
        {
            "const_zero": [5.0] * 30,
            "const_float": [1.7] * 30,
            "all_nan": [np.nan] * 30,
            "single_valid": [2.0] + [np.nan] * 29,
            "has_inf": [1.0] * 29 + [float("inf")],
        },
        index=index,
    )
    predicted = pd.DataFrame(
        {
            "const_zero": [5.0] * 30,
            "const_float": [1.0] * 30,
            "all_nan": [0.0] * 30,
            "single_valid": [1.0] * 30,
            "has_inf": [1.0] * 30,
        },
        index=index,
    )

    assert detect_anomalies(actual, predicted, freq="h", sigma=3.0) == {}
    # Even very small sigma must not fire on floating-point rounding noise in constant errors
    assert detect_anomalies(actual, predicted, freq="h", sigma=0.01) == {}

    # 1-row DataFrame (std is NaN)
    one_row_idx = pd.date_range("2020-01-01", periods=1, freq="h")
    assert (
        detect_anomalies(
            pd.DataFrame({"100": [5.0]}, index=one_row_idx),
            pd.DataFrame({"100": [1.0]}, index=one_row_idx),
            freq="h",
        )
        == {}
    )

    # Empty rows and empty columns
    empty_rows = pd.DataFrame({"100": pd.Series(dtype=np.float64)}, index=pd.DatetimeIndex([]))
    assert detect_anomalies(empty_rows, empty_rows.copy(), freq="h") == {}

    empty_cols = pd.DataFrame(index=index)
    assert detect_anomalies(empty_cols, empty_cols.copy(), freq="h") == {}

    # Isolated NaN values must never trigger false anomalies, while real spikes still detect;
    # inf and all-NaN sibling columns are skipped cleanly without hiding valid SID spikes
    mixed_actual = [0.0] * 30
    mixed_actual[5] = float("nan")
    mixed_actual[15] = 50.0
    mixed_res = detect_anomalies(
        pd.DataFrame(
            {
                "has_inf": [1.0] * 29 + [float("inf")],
                "all_nan": [np.nan] * 30,
                "100": mixed_actual,
            },
            index=index,
        ),
        pd.DataFrame(
            {
                "has_inf": [1.0] * 30,
                "all_nan": [0.0] * 30,
                "100": [0.0] * 30,
            },
            index=index,
        ),
        freq="h",
    )
    assert mixed_res == {"100": [AnomalyWindow(start=index[15], end=index[16])]}


@pytest.mark.parametrize("bad_freq", ["H", "d", "W", "", 1, None])
def test_detect_anomalies_validates_freq(bad_freq: Any) -> None:
    index = pd.date_range("2020-01-01", periods=5, freq="h")
    df = pd.DataFrame({"100": [1.0] * 5}, index=index)
    with pytest.raises(ValueError, match="freq"):
        detect_anomalies(df, df, freq=bad_freq)


@pytest.mark.parametrize(
    "bad_sigma",
    [0.0, -1.0, -0.001, float("nan"), float("inf"), float("-inf"), False, True, "3.0"],
)
def test_detect_anomalies_validates_sigma(bad_sigma: Any) -> None:
    index = pd.date_range("2020-01-01", periods=5, freq="h")
    df = pd.DataFrame({"100": [1.0] * 5}, index=index)
    with pytest.raises(ValueError, match="sigma"):
        detect_anomalies(df, df, freq="h", sigma=bad_sigma)


def test_detect_anomalies_validates_index_shapes_and_columns() -> None:
    index = pd.date_range("2020-01-01", periods=5, freq="h")
    df = pd.DataFrame({"100": [1.0] * 5, "200": [2.0] * 5}, index=index)

    # Non-DatetimeIndex
    non_dt = pd.DataFrame({"100": [1.0] * 5, "200": [2.0] * 5})
    with pytest.raises(TypeError, match="DatetimeIndex"):
        detect_anomalies(non_dt, df, freq="h")
    with pytest.raises(TypeError, match="DatetimeIndex"):
        detect_anomalies(df, non_dt, freq="h")

    # Shape mismatch
    with pytest.raises(ValueError, match="Shape"):
        detect_anomalies(df, df.iloc[:4], freq="h")
    with pytest.raises(ValueError, match="Shape"):
        detect_anomalies(df, df[["100"]], freq="h")

    # Column name / order mismatch
    reordered = df[["200", "100"]]
    with pytest.raises(ValueError, match="Column"):
        detect_anomalies(df, reordered, freq="h")

    renamed = df.rename(columns={"200": "999"})
    with pytest.raises(ValueError, match="Column"):
        detect_anomalies(df, renamed, freq="h")

    # Index timestamp mismatch
    shifted = pd.DataFrame(
        {"100": [1.0] * 5, "200": [2.0] * 5},
        index=pd.date_range("2020-01-02", periods=5, freq="h"),
    )
    with pytest.raises(ValueError, match="Index"):
        detect_anomalies(df, shifted, freq="h")

    # Non-monotonic / duplicate / NaT index
    unsorted_idx = pd.DatetimeIndex([index[0], index[2], index[1], index[3], index[4]])
    unsorted = pd.DataFrame({"100": [1.0] * 5}, index=unsorted_idx)
    with pytest.raises(ValueError, match="strictly increasing"):
        detect_anomalies(unsorted, unsorted.copy(), freq="h")

    dup_idx = pd.DatetimeIndex([index[0], index[1], index[1], index[2], index[3]])
    dup_df = pd.DataFrame({"100": [1.0] * 5}, index=dup_idx)
    with pytest.raises(ValueError, match="strictly increasing"):
        detect_anomalies(dup_df, dup_df.copy(), freq="h")

    nat_idx = pd.DatetimeIndex([index[0], pd.NaT, index[2]])
    nat_df = pd.DataFrame({"100": [1.0, 2.0, 3.0]}, index=nat_idx)
    with pytest.raises(ValueError, match="strictly increasing"):
        detect_anomalies(nat_df, nat_df.copy(), freq="h")

    # Duplicate columns or string-colliding column names
    dup_cols = pd.DataFrame([[1.0, 2.0]] * 5, index=index, columns=["100", "100"])
    with pytest.raises(ValueError, match="unique"):
        detect_anomalies(dup_cols, dup_cols.copy(), freq="h")

    colliding_cols = pd.DataFrame([[1.0, 2.0]] * 5, index=index, columns=[100, "100"])
    with pytest.raises(ValueError, match="unique"):
        detect_anomalies(colliding_cols, colliding_cols.copy(), freq="h")


def test_aggregate_meta_alerts_returns_typed_empty_dataframe() -> None:
    start = datetime(2020, 1, 1, 10, 0, 0)
    alerts = pd.DataFrame(
        [
            _make_alert_row(start),  # Exactly on window.start -> excluded
            _make_alert_row(start + timedelta(hours=1)),  # Exactly on window.end -> excluded
        ]
    )

    # Empty anomaly dict
    empty_from_map = aggregate_meta_alerts(alerts, {})
    assert empty_from_map.empty
    assert isinstance(empty_from_map.index, pd.MultiIndex)
    assert list(empty_from_map.index.names) == ["Description", "Priority"]
    assert list(empty_from_map.columns) == list(META_ALERT_COLUMNS)

    # Window boundaries are strictly open: (start, end)
    window = AnomalyWindow(
        start=pd.Timestamp(start),
        end=pd.Timestamp(start + timedelta(hours=1)),
    )
    empty_from_boundaries = aggregate_meta_alerts(alerts, {"100": [window]})
    assert empty_from_boundaries.empty
    assert isinstance(empty_from_boundaries.index, pd.MultiIndex)
    assert list(empty_from_boundaries.index.names) == ["Description", "Priority"]
    assert list(empty_from_boundaries.columns) == list(META_ALERT_COLUMNS)

    # Empty alerts DataFrame with required columns
    empty_alerts = pd.DataFrame(columns=["Description", "Priority", *META_ALERT_COLUMNS])
    empty_from_alerts = aggregate_meta_alerts(empty_alerts, {"100": [window]})
    assert empty_from_alerts.empty
    assert list(empty_from_alerts.index.names) == ["Description", "Priority"]
    assert list(empty_from_alerts.columns) == list(META_ALERT_COLUMNS)

    # Alerts with null Description inside window yield typed empty DataFrame
    null_desc_alerts = pd.DataFrame(
        [_make_alert_row(start + timedelta(minutes=10), description=None)]
    )
    empty_from_null_keys = aggregate_meta_alerts(null_desc_alerts, {"100": [window]})
    assert empty_from_null_keys.empty
    assert isinstance(empty_from_null_keys.index, pd.MultiIndex)
    assert list(empty_from_null_keys.index.names) == ["Description", "Priority"]
    assert list(empty_from_null_keys.columns) == list(META_ALERT_COLUMNS)

    # NaT, zero-width, and reversed windows are skipped safely
    valid_alert = pd.DataFrame([_make_alert_row(start + timedelta(minutes=10))])
    nat: Any = pd.NaT
    invalid_windows = [
        AnomalyWindow(start=nat, end=pd.Timestamp(start + timedelta(hours=1))),
        AnomalyWindow(start=pd.Timestamp(start), end=nat),
        AnomalyWindow(start=nat, end=nat),
        AnomalyWindow(
            start=pd.Timestamp(start + timedelta(hours=1)),
            end=pd.Timestamp(start),
        ),
        AnomalyWindow(start=pd.Timestamp(start), end=pd.Timestamp(start)),
    ]
    empty_from_invalid_windows = aggregate_meta_alerts(valid_alert, {"100": invalid_windows})
    assert empty_from_invalid_windows.empty
    assert isinstance(empty_from_invalid_windows.index, pd.MultiIndex)
    assert list(empty_from_invalid_windows.index.names) == ["Description", "Priority"]
    assert list(empty_from_invalid_windows.columns) == list(META_ALERT_COLUMNS)


def test_aggregate_meta_alerts_frozensets_deduplication_and_null_stripping() -> None:
    start = datetime(2020, 1, 1, 10, 0, 0)
    t1 = start + timedelta(minutes=15)
    t2 = start + timedelta(minutes=30)
    t3 = start + timedelta(minutes=45)

    alerts = pd.DataFrame(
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
            # Same (Description, Priority) with missing Psrc (NaN under pandas 3.1 StringDtype)
            _make_alert_row(t2, ip_dst="10.0.0.3", p_src=None, p_dst="443"),
            # ICMP alert with both ports missing -> empty frozensets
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

    window = AnomalyWindow(
        start=pd.Timestamp(start),
        end=pd.Timestamp(start + timedelta(hours=1)),
    )
    meta = aggregate_meta_alerts(alerts, {"100": [window]})

    assert list(meta.index) == [("ICMP Ping", "3"), ("Port Scan", "2")]
    assert list(meta.columns) == list(META_ALERT_COLUMNS)

    icmp = meta.iloc[0]
    assert icmp["Date"] == frozenset({pd.Timestamp(t3)})
    assert icmp["IPsrc"] == frozenset({"10.0.0.9"})
    assert icmp["Psrc"] == frozenset()
    assert icmp["IPdst"] == frozenset({"10.0.0.10"})
    assert icmp["Pdst"] == frozenset()

    scan = meta.iloc[1]
    assert scan["Date"] == frozenset({pd.Timestamp(t1), pd.Timestamp(t2)})
    assert scan["IPsrc"] == frozenset({"10.0.0.1"})
    assert scan["Psrc"] == frozenset({"12345"})
    assert scan["IPdst"] == frozenset({"10.0.0.2", "10.0.0.3"})
    assert scan["Pdst"] == frozenset({"80", "443"})

    # Also works when optional Snort metadata columns are absent
    minimal_alerts = alerts[["Description", "Priority", *META_ALERT_COLUMNS]]
    minimal_meta = aggregate_meta_alerts(minimal_alerts, {"100": [window]})
    pd.testing.assert_frame_equal(minimal_meta, meta)

    # Unsorted alerts (including a NaT row) fall back to boolean masking with identical output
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
        _make_alert_row(pd.NaT, description="Should Be Ignored", priority="1"),
        _make_alert_row(t2, ip_dst="10.0.0.3", p_src=None, p_dst="443"),
        _make_alert_row(t1, p_src="12345", p_dst="80"),
    ]
    unsorted_alerts = pd.DataFrame(unsorted_rows)
    assert not unsorted_alerts["Date"].is_monotonic_increasing
    unsorted_meta = aggregate_meta_alerts(unsorted_alerts, {"100": [window]})
    pd.testing.assert_frame_equal(unsorted_meta, meta)


def test_aggregate_meta_alerts_deduplicates_overlapping_windows_and_preserves_distinct_alerts() -> (
    None
):
    start = datetime(2020, 1, 1, 10, 0, 0)
    t_inside = start + timedelta(minutes=20)
    t_later = start + timedelta(hours=3, minutes=10)

    alerts = pd.DataFrame(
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
    w_exact = AnomalyWindow(
        start=pd.Timestamp(start),
        end=pd.Timestamp(start + timedelta(hours=1)),
    )
    w_wider_same_alerts = AnomalyWindow(
        start=pd.Timestamp(start),
        end=pd.Timestamp(start + timedelta(hours=2)),
    )
    w_later = AnomalyWindow(
        start=pd.Timestamp(start + timedelta(hours=3)),
        end=pd.Timestamp(start + timedelta(hours=4)),
    )

    meta = aggregate_meta_alerts(
        alerts,
        {
            "100": [w_exact, w_later],
            "200": [w_exact, w_wider_same_alerts],
        },
    )

    # Sorted by ("Description", "Priority"), duplicate windows collapsed, distinct alert types kept
    assert list(meta.index) == [
        ("Alpha Alert", "1"),
        ("Alpha Alert", "1"),
        ("Zeta Alert", "2"),
    ]
    alpha_dates = {meta.iloc[0]["Date"], meta.iloc[1]["Date"]}
    assert alpha_dates == {
        frozenset({pd.Timestamp(t_inside)}),
        frozenset({pd.Timestamp(t_later)}),
    }
    zeta_row = meta.iloc[2]
    assert zeta_row["Date"] == frozenset({pd.Timestamp(t_inside)})
    assert zeta_row["Psrc"] == frozenset()

    # Distinct float("nan") instances in object columns still deduplicate deterministically
    nan_a = float("nan")
    nan_b = float("nan")
    assert nan_a is not nan_b
    nan_alerts = pd.DataFrame(
        {
            "Date": [t_inside, t_inside],
            "Description": ["ICMP Flood", "ICMP Flood"],
            "Priority": ["2", "2"],
            "IPsrc": ["10.0.0.1", "10.0.0.1"],
            "Psrc": pd.Series([nan_a, nan_b], dtype=object),
            "IPdst": ["10.0.0.2", "10.0.0.2"],
            "Pdst": pd.Series([nan_a, nan_b], dtype=object),
        }
    )
    deduped_nans = aggregate_meta_alerts(
        nan_alerts,
        {"100": [w_exact], "200": [w_wider_same_alerts]},
    )
    assert len(deduped_nans) == 1
    assert deduped_nans.iloc[0]["Psrc"] == frozenset()
    assert deduped_nans.iloc[0]["Pdst"] == frozenset()


def test_aggregate_meta_alerts_validates_required_columns_and_date_dtype() -> None:
    start = datetime(2020, 1, 1, 10, 0, 0)
    full_alerts = pd.DataFrame([_make_alert_row(start + timedelta(minutes=5))])

    for col in ("Date", "Description", "Priority", "IPsrc", "Psrc", "IPdst", "Pdst"):
        missing_df = full_alerts.drop(columns=[col])
        with pytest.raises(ValueError, match=col):
            aggregate_meta_alerts(missing_df, {})

    bad_date = full_alerts.assign(Date=["2020-01-01 10:05:00"])
    with pytest.raises(ValueError, match="datetime"):
        aggregate_meta_alerts(bad_date, {})

    dup_cols = pd.concat([full_alerts, full_alerts[["Date"]]], axis=1)
    with pytest.raises(ValueError, match="unique"):
        aggregate_meta_alerts(dup_cols, {})


def test_summarize_meta_alerts_metrics_null_filtering_and_deterministic_ties() -> None:
    # 201 raw alerts -> raw_test_alerts = 201 // 2 = 100
    raw = pd.DataFrame({"SID": ["1"] * 201})
    meta = pd.DataFrame(
        {
            "Date": [
                frozenset({pd.Timestamp("2020-01-01")}),
                frozenset({pd.Timestamp("2020-01-02")}),
            ],
            # "1.1.1.1" appears 2x; "2.2.2.2" and "3.3.3.3" tie at 1x -> deterministic order
            "IPsrc": [
                frozenset({"1.1.1.1", "3.3.3.3", None, float("nan")}),
                frozenset({"1.1.1.1", "2.2.2.2", np.nan}),
            ],
            "Psrc": [
                frozenset({"1000", None, float("nan")}),
                frozenset({"2000", pd.NA}),
            ],
            # "9.9.9.9" appears 2x; "7.7.7.7" and "8.8.8.8" tie at 1x
            "IPdst": [
                frozenset({"9.9.9.9", "8.8.8.8"}),
                frozenset({"9.9.9.9", "7.7.7.7", None}),
            ],
            "Pdst": [
                frozenset({"80", np.nan}),
                frozenset({"443", "80"}),
            ],
        },
        index=pd.MultiIndex.from_tuples(
            [("Alert A", "1"), ("Alert B", "2")],
            names=["Description", "Priority"],
        ),
    )

    summary = summarize_meta_alerts(raw, meta, top_k=2)

    assert summary == AlertSummary(
        raw_test_alerts=100,
        meta_alert_count=2,
        compression_ratio=98.0,
        spotted_machines=6,  # 1.1.1.1, 2.2.2.2, 3.3.3.3, 7.7.7.7, 8.8.8.8, 9.9.9.9
        spotted_ports=4,  # 1000, 2000, 80, 443 (excludes None, nan, pd.NA)
        most_aggressive_machines=["1.1.1.1", "2.2.2.2"],
        most_targeted_machines=["9.9.9.9", "7.7.7.7"],
    )

    # Overlapping hosts/ports between src and dst are counted once in spotted_*
    overlap_meta = pd.DataFrame(
        {
            "Date": [frozenset({pd.Timestamp("2020-01-01")})],
            "IPsrc": [frozenset({"10.0.0.1", "10.0.0.2"})],
            "Psrc": [frozenset({"80", "443"})],
            "IPdst": [frozenset({"10.0.0.2", "10.0.0.3"})],
            "Pdst": [frozenset({"443", "8080"})],
        },
        index=pd.MultiIndex.from_tuples([("Overlap", "1")], names=["Description", "Priority"]),
    )
    overlap_summary = summarize_meta_alerts(raw, overlap_meta, top_k=5)
    assert overlap_summary.spotted_machines == 3
    assert overlap_summary.spotted_ports == 3
    assert overlap_summary.most_aggressive_machines == ["10.0.0.1", "10.0.0.2"]
    assert overlap_summary.most_targeted_machines == ["10.0.0.2", "10.0.0.3"]

    # When test_start is provided, raw_test_alerts counts exact alerts at or after test_start
    skewed_raw = pd.DataFrame(
        {
            "Date": [
                pd.Timestamp("2020-01-01 00:00:00"),
                pd.Timestamp("2020-01-01 01:00:00"),
                pd.Timestamp("2020-01-01 02:00:00"),
                pd.Timestamp("2020-01-02 00:00:00"),
            ],
            "SID": ["1", "1", "1", "1"],
        }
    )
    exact_summary = summarize_meta_alerts(
        skewed_raw,
        overlap_meta,
        test_start=pd.Timestamp("2020-01-02 00:00:00"),
    )
    assert exact_summary.raw_test_alerts == 1
    assert exact_summary.compression_ratio == pytest.approx(0.0)


def test_summarize_meta_alerts_handles_empty_inputs() -> None:
    empty_meta = aggregate_meta_alerts(
        pd.DataFrame(columns=["Description", "Priority", *META_ALERT_COLUMNS]),
        {},
    )
    raw_200 = pd.DataFrame({"SID": ["1"] * 200})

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
    for raw_small in (pd.DataFrame(), pd.DataFrame({"SID": ["1"]})):
        summary_zero_raw = summarize_meta_alerts(raw_small, pd.DataFrame())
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
    non_empty_meta = pd.DataFrame(
        {
            "Date": [frozenset({pd.Timestamp("2020-01-01")})],
            "IPsrc": [frozenset({"10.0.0.1"})],
            "Psrc": [frozenset({"1234"})],
            "IPdst": [frozenset({"10.0.0.2"})],
            "Pdst": [frozenset({"80"})],
        },
        index=pd.MultiIndex.from_tuples([("Alert", "1")], names=["Description", "Priority"]),
    )
    summary_no_raw = summarize_meta_alerts(pd.DataFrame(), non_empty_meta)
    assert summary_no_raw.raw_test_alerts == 0
    assert summary_no_raw.meta_alert_count == 1
    assert summary_no_raw.compression_ratio == 0.0
    assert summary_no_raw.spotted_machines == 2
    assert summary_no_raw.spotted_ports == 2


@pytest.mark.parametrize("bad_top_k", [0, -1, -10, False, True, 1.5])
def test_summarize_meta_alerts_validates_top_k(bad_top_k: Any) -> None:
    with pytest.raises(ValueError, match="top_k"):
        summarize_meta_alerts(pd.DataFrame(), pd.DataFrame(), top_k=bad_top_k)


def test_summarize_meta_alerts_validates_non_empty_meta_columns() -> None:
    raw = pd.DataFrame({"SID": ["1"] * 10})
    bad_meta = pd.DataFrame({"IPsrc": [frozenset({"1.1.1.1"})]})
    with pytest.raises(ValueError, match="missing required columns"):
        summarize_meta_alerts(raw, bad_meta)

    # Rows with 0 columns has .empty == True but len == 5 -> must fail column validation
    zero_col_meta = pd.DataFrame(index=range(5))
    assert zero_col_meta.empty
    assert len(zero_col_meta) == 5
    with pytest.raises(ValueError, match="missing required columns"):
        summarize_meta_alerts(raw, zero_col_meta)

    dup_meta = pd.DataFrame(
        [[frozenset({"1.1.1.1"}), frozenset({"1.1.1.1"}), frozenset(), frozenset(), frozenset()]],
        columns=["IPsrc", "IPsrc", "Psrc", "IPdst", "Pdst"],
    )
    with pytest.raises(ValueError, match="unique"):
        summarize_meta_alerts(raw, dup_meta)


def test_detect_aggregate_summarize_end_to_end() -> None:
    index = pd.date_range("2020-01-01", periods=30, freq="h")
    predicted = pd.DataFrame({"100": [1.0] * 30}, index=index)
    actual_vals = [1.0] * 30
    actual_vals[10] = 40.0
    actual = pd.DataFrame({"100": actual_vals}, index=index)

    anomalies = detect_anomalies(actual, predicted, freq="h", sigma=3.0)
    assert anomalies == {"100": [AnomalyWindow(start=index[10], end=index[11])]}

    spike_start = index[10].to_pydatetime()
    raw_rows = [
        _make_alert_row(
            index[0].to_pydatetime() + timedelta(minutes=i),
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
    raw_alerts = pd.DataFrame(raw_rows)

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
