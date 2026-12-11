from datetime import datetime, timedelta
from typing import Any

import numpy as np
import polars as pl
import pytest
from matplotlib.figure import Figure

from smart_network_sensor.anomalies import AnomalyWindow
from smart_network_sensor.conformal import (
    ConformalConfig,
    ConformalResult,
    detect_conformal_anomalies,
)
from smart_network_sensor.model import QuantileForecast
from smart_network_sensor.plotting import plot_conformal_pvalues


def _date_range(
    start: datetime, periods: int, *, step: timedelta = timedelta(hours=1)
) -> pl.Series:
    if periods == 0:
        return pl.Series("Date", [], dtype=pl.Datetime("us"))
    return pl.Series("Date", [start + i * step for i in range(periods)], dtype=pl.Datetime("us"))


def _make_quantile_forecast(
    q50: np.ndarray,
    q90: np.ndarray,
    q99: np.ndarray,
) -> QuantileForecast:
    stacked = np.stack([q50, q90, q99], axis=-1).astype(np.float64)
    return QuantileForecast(
        median=np.ascontiguousarray(q50, dtype=np.float64),
        quantiles=np.ascontiguousarray(stacked, dtype=np.float64),
        levels=(0.5, 0.9, 0.99),
    )


def test_detect_conformal_anomalies_prevents_masking_and_ignores_negative_drops() -> None:
    cal_idx = _date_range(datetime(2026, 1, 1), 48)
    test_idx = _date_range(datetime(2026, 1, 3), 24)

    cal_actual = pl.DataFrame({"Date": cal_idx, "100": np.ones(48), "200": np.zeros(48)})
    cal_q = _make_quantile_forecast(
        np.column_stack([np.ones(48), np.zeros(48)]),
        np.column_stack([np.full(48, 2.0), np.full(48, 0.5)]),
        np.column_stack([np.full(48, 3.0), np.full(48, 1.0)]),
    )

    # In test: SID "100" has a moderate attack (count=25) at hour 4 AND a huge scan (count=5000)
    # at hour 15, followed by a post-spike drop where actual=0 while predicted=80 at hour 16.
    test_100 = np.ones(24)
    test_100[4] = 25.0
    test_100[15] = 5000.0
    test_100[16] = 0.0
    test_actual = pl.DataFrame({"Date": test_idx, "100": test_100, "200": np.zeros(24)})

    q50_te = np.column_stack([np.ones(24), np.zeros(24)])
    q90_te = np.column_stack([np.full(24, 2.0), np.full(24, 0.5)])
    q99_te = np.column_stack([np.full(24, 3.0), np.full(24, 1.0)])
    # Predicted spike at hour 16 while actual dropped to 0 -> negative residual must NOT extend
    q50_te[16, 0], q90_te[16, 0], q99_te[16, 0] = 80.0, 90.0, 100.0
    test_q = _make_quantile_forecast(q50_te, q90_te, q99_te)

    result = detect_conformal_anomalies(
        test_actual,
        test_q,
        freq="h",
        cal_actual=cal_actual,
        cal_predicted=cal_q,
        config=ConformalConfig(alpha=0.02, regime_aware=True, combination="harmonic"),
    )

    assert isinstance(result, ConformalResult)
    assert "200" not in result.anomalies
    assert result.sid_p_values["200"].min() == pytest.approx(1.0)
    assert result.anomalies["100"] == [
        AnomalyWindow(start=test_idx[4], end=test_idx[4] + timedelta(hours=1)),
        AnomalyWindow(start=test_idx[15], end=test_idx[15] + timedelta(hours=1)),
    ]
    assert float(result.global_p_values[4]) < 0.05
    assert float(result.global_p_values[15]) < 0.01
    assert float(result.sid_p_values["100"][16]) == pytest.approx(1.0)


def test_detect_conformal_anomalies_regime_awareness_and_fisher_combination() -> None:
    # Daytime (08:00-19:00) has noisy residuals up to 15; nighttime (20:00-07:00) is quiet (0..1).
    # A count of 8 at 02:00 (nighttime) should be flagged under regime_aware=True!
    cal_idx = _date_range(datetime(2026, 1, 1, 0, 0, 0), 72)
    cal_hours = cal_idx.dt.hour().to_numpy()
    is_day_cal = (cal_hours >= 8) & (cal_hours < 20)
    cal_vals = np.where(is_day_cal, 12.0, 0.0)
    cal_actual = pl.DataFrame({"Date": cal_idx, "100": cal_vals})
    cal_pred = pl.DataFrame({"Date": cal_idx, "100": np.zeros(72)})

    test_idx = _date_range(datetime(2026, 1, 4, 0, 0, 0), 12)
    test_vals = np.zeros(12)
    test_vals[2] = 8.0  # 02:00 AM nighttime burst (smaller than daytime normal=12, huge for night!)
    test_actual = pl.DataFrame({"Date": test_idx, "100": test_vals})
    test_pred = pl.DataFrame({"Date": test_idx, "100": np.zeros(12)})

    regime_res = detect_conformal_anomalies(
        test_actual,
        test_pred,
        freq="h",
        cal_actual=cal_actual,
        cal_predicted=cal_pred,
        config=ConformalConfig(alpha=0.05, regime_aware=True, combination="fisher"),
    )
    pooled_res = detect_conformal_anomalies(
        test_actual,
        test_pred,
        freq="h",
        cal_actual=cal_actual,
        cal_predicted=cal_pred,
        config=ConformalConfig(alpha=0.05, regime_aware=False, combination="fisher"),
    )

    assert "100" in regime_res.anomalies
    assert regime_res.anomalies["100"] == [
        AnomalyWindow(start=test_idx[2], end=test_idx[2] + timedelta(hours=1))
    ]
    assert "100" not in pooled_res.anomalies


def test_detect_conformal_anomalies_contiguous_burst_spans_full_end_bucket_and_plots() -> None:
    cal_idx = _date_range(datetime(2026, 1, 1), 24)
    test_idx = _date_range(datetime(2026, 1, 2), 10)
    cal_df = pl.DataFrame({"Date": cal_idx, "100": np.zeros(24)})

    # Sustained 3-hour attack across hours 3, 4, 5: anomaly freezing prevents hour 3 from
    # poisoning hours 4 and 5, and the half-open window spans [test_idx[3], test_idx[5] + 1h).
    vals = np.zeros(10)
    vals[3:6] = [40.0, 35.0, 30.0]
    test_actual = pl.DataFrame({"Date": test_idx, "100": vals})
    test_pred = pl.DataFrame({"Date": test_idx, "100": np.zeros(10)})

    res = detect_conformal_anomalies(
        test_actual,
        test_pred,
        freq="h",
        cal_actual=cal_df,
        cal_predicted=cal_df,
        config=ConformalConfig(alpha=0.02),
    )
    assert res.anomalies == {
        "100": [AnomalyWindow(start=test_idx[3], end=test_idx[5] + timedelta(hours=1))]
    }

    import matplotlib
    import matplotlib.pyplot as plt

    matplotlib.use("Agg")
    fig = plot_conformal_pvalues(res, alpha=0.02)
    try:
        assert isinstance(fig, Figure)
        fig.canvas.draw()
    finally:
        plt.close(fig)


def test_conformal_config_and_input_validation() -> None:
    with pytest.raises(ValueError, match="alpha"):
        ConformalConfig(alpha=0.0)
    with pytest.raises(ValueError, match="alpha"):
        ConformalConfig(alpha=1.0)
    with pytest.raises(ValueError, match="freeze_alpha"):
        ConformalConfig(freeze_alpha=1.5)
    with pytest.raises(ValueError, match="decay"):
        ConformalConfig(decay=0.0)
    with pytest.raises(ValueError, match="min_regime_samples"):
        ConformalConfig(min_regime_samples=0)
    with pytest.raises(ValueError, match="max_history"):
        ConformalConfig(max_history=0)
    bad_combo: Any = "invalid"
    with pytest.raises(ValueError, match="combination"):
        ConformalConfig(combination=bad_combo)

    idx = _date_range(datetime(2026, 1, 1), 4)
    df = pl.DataFrame({"Date": idx, "100": [0.0, 1.0, 0.0, 1.0]})

    bad_freq: Any = "W"
    with pytest.raises(ValueError, match="freq"):
        detect_conformal_anomalies(df, df, freq=bad_freq)
    with pytest.raises(ValueError, match="both be provided"):
        detect_conformal_anomalies(df, df, freq="h", cal_actual=df)
    with pytest.raises(TypeError, match="Date"):
        detect_conformal_anomalies(df.drop("Date"), df, freq="h")
    with pytest.raises(ValueError, match="Column mismatch"):
        detect_conformal_anomalies(
            df,
            df,
            freq="h",
            cal_actual=pl.DataFrame({"Date": idx, "999": [0.0, 0.0, 0.0, 0.0]}),
            cal_predicted=pl.DataFrame({"Date": idx, "999": [0.0, 0.0, 0.0, 0.0]}),
        )


def test_detect_conformal_anomalies_handles_empty_frames() -> None:
    empty_df = pl.DataFrame(schema={"Date": pl.Datetime("us"), "100": pl.Float64})
    res = detect_conformal_anomalies(empty_df, empty_df, freq="D")
    assert res.anomalies == {}
    assert res.sid_p_values.is_empty()
    assert res.global_p_values.is_empty()


def test_conformal_symmetric_quantile_levels_and_sparse_100_sid_fisher() -> None:
    cal_idx = _date_range(datetime(2026, 1, 1), 24)
    test_idx = _date_range(datetime(2026, 1, 2), 6)
    cols = [str(1000 + i) for i in range(100)]

    cal_actual = pl.concat(
        [cal_idx.to_frame(), pl.from_numpy(np.zeros((24, 100)), schema=cols)],
        how="horizontal",
    )
    test_arr = np.zeros((6, 100))
    test_arr[2, 0] = 50.0  # Single-SID spike across 100 sparse channels
    test_arr[0, 1] = 3.0  # Normal count=3 (above median=1, below q90=5) must NOT trigger an anomaly
    test_actual = pl.concat(
        [test_idx.to_frame(), pl.from_numpy(test_arr, schema=cols)],
        how="horizontal",
    )

    # Levels=(0.1, 0.5, 0.9): upper quantile must pick 0.9 (index 2), NOT 0.5 (index -2)!
    cal_q = QuantileForecast(
        median=np.full((24, 100), 1.0),
        quantiles=np.stack(
            [np.zeros((24, 100)), np.full((24, 100), 1.0), np.full((24, 100), 5.0)],
            axis=-1,
        ),
        levels=(0.1, 0.5, 0.9),
    )
    test_q = QuantileForecast(
        median=np.full((6, 100), 1.0),
        quantiles=np.stack(
            [np.zeros((6, 100)), np.full((6, 100), 1.0), np.full((6, 100), 5.0)],
            axis=-1,
        ),
        levels=(0.1, 0.5, 0.9),
    )

    res_fisher = detect_conformal_anomalies(
        test_actual,
        test_q,
        freq="h",
        cal_actual=cal_actual,
        cal_predicted=cal_q,
        config=ConformalConfig(alpha=0.02, combination="fisher"),
    )
    assert "1001" not in res_fisher.anomalies
    assert "1000" in res_fisher.anomalies
    # Exact df=2*K (200) Fisher does NOT inflate Type-I error on 1 active channel among 100
    assert float(res_fisher.global_p_values[2]) > 0.5

    # Sparse-sensitive harmonic/e_value combinations detect the single-SID surge cleanly
    res_hmp = detect_conformal_anomalies(
        test_actual,
        test_q,
        freq="h",
        cal_actual=cal_actual,
        cal_predicted=cal_q,
        config=ConformalConfig(alpha=0.02, combination="harmonic"),
    )
    assert float(res_hmp.global_p_values[2]) < 0.01

    # Verify Fisher exact full-df multiplicity control directly (1 channel p=0.02 among 50)
    from smart_network_sensor.conformal import _combine_global_pvalues

    p_one = np.ones((1, 50), dtype=np.float64)
    p_one[0, 0] = 0.02
    assert float(_combine_global_pvalues(p_one, np.ones(1), "fisher")[0]) > 0.99


def test_conformal_fdr_control_bh_suppresses_borderline_noise_and_keeps_true_spike() -> None:
    cal_idx = _date_range(datetime(2026, 1, 1), 60)
    test_idx = _date_range(datetime(2026, 1, 3, 12), 4)
    cols = [str(2000 + i) for i in range(50)]

    # Calibration residuals are zero except one tiny bump of 2.0 on every channel
    cal_arr = np.zeros((60, 50), dtype=np.float64)
    cal_arr[0, :] = 2.0
    cal_actual = pl.concat(
        [cal_idx.to_frame(), pl.from_numpy(cal_arr, schema=cols)],
        how="horizontal",
    )
    cal_pred = pl.concat(
        [cal_idx.to_frame(), pl.from_numpy(np.zeros((60, 50)), schema=cols)],
        how="horizontal",
    )

    test_arr = np.zeros((4, 50), dtype=np.float64)
    # Row 1: SID "2000" has a borderline rank p-value ~ 1/61 = 0.016 <= 0.02 (above cal max 2.0).
    # Unadjusted alpha=0.02 flags it across 50 channels, whereas BH requires <= 0.02/50 = 0.0004.
    test_arr[1, 0] = 2.1
    # Row 2: SID "2001" has a massive true spike (100.0) -> tail p-value << 0.0004, passes BH!
    test_arr[2, 1] = 100.0
    test_actual = pl.concat(
        [test_idx.to_frame(), pl.from_numpy(test_arr, schema=cols)],
        how="horizontal",
    )
    test_pred = pl.concat(
        [test_idx.to_frame(), pl.from_numpy(np.zeros((4, 50)), schema=cols)],
        how="horizontal",
    )

    unadjusted = detect_conformal_anomalies(
        test_actual,
        test_pred,
        freq="h",
        cal_actual=cal_actual,
        cal_predicted=cal_pred,
        config=ConformalConfig(alpha=0.02, regime_aware=False, fdr_control="none"),
    )
    bh_res = detect_conformal_anomalies(
        test_actual,
        test_pred,
        freq="h",
        cal_actual=cal_actual,
        cal_predicted=cal_pred,
        config=ConformalConfig(alpha=0.02, regime_aware=False, fdr_control="bh"),
    )

    assert "2000" in unadjusted.anomalies
    assert "2000" not in bh_res.anomalies
    assert "2001" in bh_res.anomalies

    bad_fdr: Any = "bonferroni"
    with pytest.raises(ValueError, match="fdr_control"):
        ConformalConfig(fdr_control=bad_fdr)
    bad_mode: Any = "invalid_mode"
    with pytest.raises(ValueError, match="calibration_mode"):
        ConformalConfig(calibration_mode=bad_mode)


def test_pooled_conformal_exact_ranks_direct_evalues_ebh_cusum_and_wilson_hmp() -> None:
    # 80 calibration buckets x 50 SIDs (m_eff ~ 2,750 > K/alpha = 2,500) -> exact BH & e-BH
    cal_idx = _date_range(datetime(2026, 1, 1), 80)
    test_idx = _date_range(datetime(2026, 1, 4, 8), 8)
    cols = [str(3000 + i) for i in range(50)]

    cal_arr = np.zeros((80, 50), dtype=np.float64)
    cal_arr[0, :5] = 1.5
    cal_actual = pl.concat(
        [cal_idx.to_frame(), pl.from_numpy(cal_arr, schema=cols)], how="horizontal"
    )
    cal_pred = pl.concat(
        [cal_idx.to_frame(), pl.from_numpy(np.zeros((80, 50)), schema=cols)], how="horizontal"
    )

    test_arr = np.zeros((8, 50), dtype=np.float64)
    # Sustained 3-hour multi-channel attack across rows 3, 4, 5
    test_arr[3, 0] = 60.0
    test_arr[4, 0] = 80.0
    test_arr[4, 1] = 75.0
    test_arr[5, 0] = 70.0
    test_actual = pl.concat(
        [test_idx.to_frame(), pl.from_numpy(test_arr, schema=cols)], how="horizontal"
    )
    test_pred = pl.concat(
        [test_idx.to_frame(), pl.from_numpy(np.zeros((8, 50)), schema=cols)], how="horizontal"
    )

    pooled_bh = detect_conformal_anomalies(
        test_actual,
        test_pred,
        freq="h",
        cal_actual=cal_actual,
        cal_predicted=cal_pred,
        config=ConformalConfig(
            alpha=0.02,
            regime_aware=False,
            calibration_mode="pooled",
            combination="e_value",
            fdr_control="bh",
        ),
    )
    # 100% exact finite-sample ranks -> ZERO ad-hoc tail extrapolation
    assert pooled_bh.extrapolated_flag_count == 0
    assert pooled_bh.min_effective_calibration > 2000.0
    assert "3000" in pooled_bh.anomalies
    assert "3001" in pooled_bh.anomalies
    assert float(pooled_bh.global_e_values[4]) >= 50.0
    assert float(pooled_bh.global_p_values[4]) <= 0.02
    # Conformal CUSUM accumulates sequential evidence across hours 3 -> 4 -> 5
    assert float(pooled_bh.cusum_e_values[5]) > float(pooled_bh.global_e_values[5])
    assert float(pooled_bh.cusum_e_values[5]) >= 50.0

    # e-BH guarantees FDR <= alpha under arbitrary cross-SID dependence
    pooled_ebh = detect_conformal_anomalies(
        test_actual,
        test_pred,
        freq="h",
        cal_actual=cal_actual,
        cal_predicted=cal_pred,
        config=ConformalConfig(
            alpha=0.02,
            regime_aware=False,
            calibration_mode="pooled",
            combination="wilson_harmonic",
            fdr_control="ebh",
        ),
    )
    assert pooled_ebh.extrapolated_flag_count == 0
    assert "3000" in pooled_ebh.anomalies
    # Wilson calibrated HMP is strictly more conservative than raw uncalibrated HMP
    raw_hmp = detect_conformal_anomalies(
        test_actual,
        test_pred,
        freq="h",
        cal_actual=cal_actual,
        cal_predicted=cal_pred,
        config=ConformalConfig(
            alpha=0.02,
            regime_aware=False,
            calibration_mode="pooled",
            combination="harmonic",
            fdr_control="bh",
        ),
    )
    assert (
        pooled_ebh.global_p_values.to_numpy() >= raw_hmp.global_p_values.to_numpy() - 1e-12
    ).all()
