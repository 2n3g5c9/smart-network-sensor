from datetime import datetime, timedelta

import numpy as np
import polars as pl

from smart_network_sensor import (
    ConformalConfig,
    QuantileTrainingConfig,
    aggregate_by_sid,
    build_sid_labels,
    configure_notebook_display,
    correlate_episodes,
    detect_conformal_anomalies,
    evaluate_quantile_split,
    format_episodes_table,
    prepare_forecast_split,
    score_alert_risk,
    select_top_sids,
    summarize_capture,
    summarize_conformal,
    summarize_escalation,
    top_sids_table,
    train_quantile_forecaster,
)


def _make_synthetic_alerts(total_hours: int = 48, burst_hour: int = 40) -> pl.DataFrame:
    start = datetime(2026, 4, 1, 0, 0, 0)
    rows: list[dict[str, object]] = []
    for hour in range(total_hours):
        # Leave a 4-hour silent gap between hours 10..13 to test outage detection
        if 10 <= hour <= 13:
            continue
        ts = start + timedelta(hours=hour)
        specs = [
            ("1001", "SCAN SYN FIN", "Recon", "2", 35 if hour == burst_hour else 2),
            ("1002", "WEB-MISC robots.txt access", "Web", "3", 3),
            (
                "1003",
                "EXPLOIT Remote Command Execution",
                "Admin",
                "1",
                6 if hour == burst_hour else 1,
            ),
        ]
        for sid, desc, cls, prio, count in specs:
            rows.extend(
                {
                    "Date": ts + timedelta(minutes=i % 55),
                    "GID": "1",
                    "SID": sid,
                    "Rev": "1",
                    "Description": desc,
                    "Classification": cls,
                    "Priority": prio,
                    "IPsrc": f"10.0.0.{(i % 3) + 1}",
                    "Psrc": str(40000 + i),
                    "IPdst": f"192.168.1.{(i % 2) + 10}",
                    "Pdst": "443" if sid != "1002" else "80",
                }
                for i in range(count)
            )
    return pl.DataFrame(rows).sort("Date")


def test_capture_eda_and_sid_labels() -> None:
    configure_notebook_display()
    alerts = _make_synthetic_alerts()
    grouped, freq = aggregate_by_sid(alerts)
    assert freq == "h"

    profile = summarize_capture(alerts, grouped, freq)
    assert profile.columns == ["Metric", "Value"]
    metric_map = dict(profile.iter_rows())
    assert "4h (" in metric_map["Longest silent gap"]
    assert "P1:" in metric_map["Priority breakdown"]

    top_tbl = top_sids_table(alerts, top_n=2)
    assert len(top_tbl) == 2
    assert top_tbl.columns == [
        "SID",
        "Priority",
        "Description",
        "Alerts",
        "Share (%)",
        "Unique Sources",
        "Unique Targets",
    ]
    assert top_tbl["Alerts"][0] >= top_tbl["Alerts"][1]

    labels = build_sid_labels(alerts, max_len=20)
    assert labels["1001"] == "SID 1001: SCAN SYN FIN"
    assert labels["1003"].startswith("SID 1003: ")
    assert labels["1003"].endswith("…")


def test_evaluate_quantile_split_conformal_and_episode_reporting() -> None:
    alerts = _make_synthetic_alerts(total_hours=60, burst_hour=52)
    _, freq = aggregate_by_sid(alerts)
    top_df, top_sids = select_top_sids(
        alerts,
        freq,
        n_sids=3,
        train_ratio=0.5,
        val_ratio=0.2,
        lookback=6,
    )
    scaler, split = prepare_forecast_split(
        top_df,
        top_sids,
        lookback=6,
        train_ratio=0.5,
        val_ratio=0.2,
    )
    res = train_quantile_forecaster(
        split.train_x,
        split.train_y,
        val_x=split.val_x,
        val_y=split.val_y,
        config=QuantileTrainingConfig(max_epochs=60, patience=15, seed=42),
    )

    dummy_extra = np.zeros_like(scaler.inverse_transform(split.test_y))
    ev = evaluate_quantile_split(
        res.model,
        split,
        scaler,
        top_sids,
        extra_predictions={"Custom Zero": dummy_extra},
    )
    assert ev.val_actual is not None
    assert ev.val_forecast is not None
    assert ev.test_actual.columns == ["Date", *top_sids]
    assert ev.test_median.columns == ["Date", *top_sids]
    assert "QuantileForecaster (q50)" in ev.baselines["Model"].to_list()
    assert "Persistence y(t-1)" in ev.baselines["Model"].to_list()
    assert "Custom Zero" in ev.baselines["Model"].to_list()
    assert ev.quantile_calibration["Quantile"].to_list() == ["q50", "q90", "q99"]

    c_cfg = ConformalConfig(alpha=0.05, regime_aware=True, combination="harmonic")
    conf = detect_conformal_anomalies(
        ev.test_actual,
        ev.test_forecast,
        freq,
        cal_actual=ev.val_actual,
        cal_predicted=ev.val_forecast,
        config=c_cfg,
    )
    conf_diag = summarize_conformal(
        conf,
        config=c_cfg,
        freq=freq,
        cal_dates=split.val_index,
        alerts=alerts,
    )
    assert conf_diag.columns == ["Metric", "Value"]
    diag_map = dict(conf_diag.iter_rows())
    assert "Diurnal regime calibration" in diag_map
    assert "Sensor-wide harmonic p <= alpha" in diag_map

    risk = score_alert_risk(alerts, sid_p_values=conf.sid_p_values, freq=freq)
    test_start = split.test_index[0]
    esc_tbl = summarize_escalation(
        alerts,
        risk_scores=risk,
        anomalies=conf.anomalies,
        test_start=test_start,
        risk_threshold=0.52,
    )
    assert len(esc_tbl) == 5
    assert esc_tbl["Trigger"][3] == "Escalated (union)"

    episodes = correlate_episodes(
        alerts,
        risk_scores=risk,
        anomalies=conf.anomalies,
        test_start=test_start,
    )
    ep_table = format_episodes_table(episodes, top_n=5, max_descriptions=2)
    assert not ep_table.is_empty()
    assert ep_table.columns == [
        "start_time",
        "duration",
        "alerts",
        "p1_alerts",
        "max_risk",
        "min_prio",
        "srcs",
        "dsts",
        "sids",
        "top_descriptions",
    ]
    assert int(ep_table["alerts"][0]) == int(episodes["alert_count"][0])


def test_reporting_handles_empty_frames() -> None:
    empty_alerts = pl.DataFrame(
        schema={
            "Date": pl.Datetime("us"),
            "SID": pl.String(),
            "Description": pl.String(),
            "Priority": pl.String(),
            "IPsrc": pl.String(),
            "Psrc": pl.String(),
            "IPdst": pl.String(),
            "Pdst": pl.String(),
        }
    )
    empty_grouped = pl.DataFrame(schema={"Date": pl.Datetime("us")})
    assert build_sid_labels(empty_alerts) == {}
    assert summarize_capture(empty_alerts, empty_grouped, "h")["Value"][0] == "0"
    assert top_sids_table(empty_alerts).is_empty()
    empty_risk = pl.Series("risk", [], dtype=pl.Float64)
    assert summarize_escalation(empty_alerts, risk_scores=empty_risk).is_empty()
    empty_eps = correlate_episodes(empty_alerts)
    assert format_episodes_table(empty_eps).is_empty()
