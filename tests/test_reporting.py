from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from smart_network_sensor import (
    CAPTURE_PRESETS,
    DEFAULT_CAPTURES,
    CaptureSpec,
    ConformalConfig,
    HtmlTable,
    QuantileTrainingConfig,
    TrainingConfig,
    aggregate_by_sid,
    build_sid_labels,
    capture_presets_table,
    correlate_episodes,
    detect_conformal_anomalies,
    evaluate_correlation_ablation,
    evaluate_quantile_split,
    fit_capture_runs,
    format_episodes_table,
    format_priority_badge,
    prepare_forecast_split,
    render_table,
    score_alert_risk,
    select_top_sids,
    summarize_capture,
    summarize_capture_config,
    summarize_conformal,
    summarize_escalation,
    summarize_forecast_benchmark,
    summarize_split,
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
        "Start Time",
        "Duration",
        "Alerts",
        "P1 Alerts",
        "Max Risk",
        "Min Priority",
        "Hosts",
        "SIDs",
        "Kill Chain",
        "Top Descriptions",
    ]
    assert int(ep_table["Alerts"][0]) == int(episodes["alert_count"][0])

    from smart_network_sensor import summarize_risk_quality

    rq_tbl = summarize_risk_quality(
        alerts,
        risk_scores=risk,
        sid_p_values=conf.sid_p_values,
        freq=freq,
        test_start=test_start,
        risk_threshold=0.52,
    )
    assert rq_tbl.columns == ["Metric", "Value"]
    rq_map = dict(rq_tbl.iter_rows())
    assert "Full RBA AUROC / AUPRC (bypass-free)" in rq_map
    assert "Behavioral-only AUROC (rule_level=0)" in rq_map
    assert "Causal infrastructure hubs" in rq_map
    assert "Non-Zero (%)" in ev.quantile_calibration.columns
    assert "ACI-CQR (%)" in ev.quantile_calibration.columns
    assert ev.calibrated_forecast is not None

    split_tbl = summarize_split(top_df, split, alerts, lookback=6)
    assert split_tbl.columns == [
        "Split",
        "Date Span",
        "Buckets",
        "Supervised Windows",
        "Raw Alerts",
        "Alert Share (%)",
    ]
    assert len(split_tbl) == 3
    assert int(split_tbl["Buckets"].sum()) == len(top_df)
    assert int(split_tbl["Raw Alerts"].sum()) == len(alerts)


def test_html_table_rendering_and_truncation() -> None:
    frame = pl.DataFrame(
        {
            "Priority": ["1", "2", "3", "4", "-"],
            "Description": [
                "ET TROJAN Win32.Zbot.chas/Unruy. <script>",
                "Routine probe",
                "Ping",
                "Info",
                None,
            ],
            "Alerts": [2302, 65, 10, 1, 0],
            "Score": [0.901, 0.75, float("nan"), 0.1, 0.0],
        }
    )
    tbl = render_table(
        frame,
        title="Incident Summary",
        subtitle="HTML rendering check",
        highlight_rows=[0],
        badge_columns={"Priority": {"1": ("#FEE2E2", "#DC2626")}},
        formats={"Priority": format_priority_badge, "Score": "{:.3f}"},
        wrap_columns={"Description"},
        key_column="Priority",
    )
    assert isinstance(tbl, HtmlTable)
    html_out = tbl._repr_html_()
    assert "Incident Summary" in html_out
    assert "HTML rendering check" in html_out
    assert "2,302" in html_out
    assert "0.901" in html_out
    assert "0.750" in html_out
    assert "&lt;script&gt;" in html_out
    assert ">P1</span>" in html_out
    assert ">-</td>" in html_out
    assert "shape:" not in html_out
    assert "Incident Summary" in repr(tbl)

    empty_tbl = render_table(frame.head(0), title="Empty")
    assert "No records to display." in empty_tbl.to_html()

    # Truncation strips trailing punctuation so we never emit four dots ("....")
    dotted = pl.DataFrame(
        {
            "SID": ["999"],
            "Description": ["ET TROJAN Win32.Zbot.chas/Unruy. extra"],
        }
    )
    labels = build_sid_labels(dotted, max_len=33)
    assert labels["999"].endswith("Unruy…")
    assert ".…" not in labels["999"]


def test_capture_presets_and_benchmark_helpers(tmp_path: Path) -> None:
    assert set(CAPTURE_PRESETS) == {"sotm34", "threatglass", "usma_cdx"}
    assert len(DEFAULT_CAPTURES) == 3

    cfg_tbl = summarize_capture_config(CAPTURE_PRESETS["sotm34"])
    assert cfg_tbl.columns == ["Parameter", "Setting"]
    assert "Tuning rationale" in cfg_tbl["Parameter"].to_list()

    presets_tbl = capture_presets_table()
    assert len(presets_tbl) == 3
    assert presets_tbl["Capture"].to_list() == ["SotM34", "Threatglass", "USMA CDX"]

    # Smoke-test benchmark runner on a tiny synthetic capture spec
    synth_alerts = _make_synthetic_alerts(total_hours=48, burst_hour=40)
    synth_path = tmp_path / "synth.log"
    synth_path.write_text("placeholder", encoding="utf-8")

    tiny_spec = CaptureSpec(
        name="Tiny",
        parser=lambda _p: synth_alerts,
        data_rel=str(synth_path),
        n_sids=3,
        lookback=4,
        train_ratio=0.50,
        val_ratio=0.20,
        regime_aware=False,
        max_epochs=25,
        patience=10,
        risk_threshold=0.52,
        time_threshold=timedelta(minutes=15),
        theta_seconds=1350.0,
    )
    runs = fit_capture_runs(
        [tiny_spec],
        lstm_config=TrainingConfig(max_epochs=15, neurons=4, batch_size=8, patience=8, seed=42),
    )
    assert len(runs) == 1
    f_bench = summarize_forecast_benchmark(runs)
    assert len(f_bench) == 1
    assert f_bench["Capture"][0] == "Tiny"
    assert "Quantile RMSE" in f_bench.columns

    c_bench = evaluate_correlation_ablation(runs)
    assert len(c_bench) == 3
    assert set(c_bench["Capture"].to_list()) == {"Tiny"}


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


def test_top_sids_table_null_priority_and_html_table_dark_theme() -> None:
    import pytest

    from smart_network_sensor import (
        RiskWeights,
        plot_theme,
        priority_badge_styles,
        summarize_risk_quality,
    )
    from smart_network_sensor._theme import DARK_THEME_COLORS

    # Null Priority/Description must not beat "1" or real text during aggregation
    df_nulls = pl.DataFrame(
        {
            "Date": [datetime(2026, 1, 1), datetime(2026, 1, 2)],
            "GID": ["1", "1"],
            "SID": ["100", "100"],
            "Priority": [None, "1"],
            "Description": [None, "Real Exploit"],
            "IPsrc": ["1.1.1.1", "1.1.1.2"],
            "IPdst": ["2.2.2.2", "2.2.2.2"],
        }
    )
    top_tbl = top_sids_table(df_nulls)
    assert top_tbl["Priority"][0] == "1"
    assert top_tbl["Description"][0] == "Real Exploit"

    # HtmlTable card background and dark-mode styling via explicit theme and plot_theme()
    html_light = render_table(
        top_tbl,
        title="Light Table",
        badge_columns={"Priority": priority_badge_styles("light")},
    ).to_html()
    assert "background:#FFFFFF" in html_light

    with plot_theme("dark"):
        html_dark = render_table(
            top_tbl,
            title="Dark Table",
            badge_columns={"Priority": priority_badge_styles("light")},
        ).to_html()
    assert f"background:{DARK_THEME_COLORS['canvas']}" in html_dark
    assert f"background:{DARK_THEME_COLORS['danger_soft']}" in html_dark

    # summarize_risk_quality handles rule_level-only weights and validates score length
    alerts = _make_synthetic_alerts(total_hours=12, burst_hour=10)
    rule_only = RiskWeights(
        variety_1h=0.0,
        peer_fan_1h=0.0,
        accumulation_1m=0.0,
        rule_level=1.0,
        rarity_1d=0.0,
        conformal_surprise=0.0,
    )
    scores = score_alert_risk(alerts, weights=rule_only)
    rq = summarize_risk_quality(alerts, risk_scores=scores, weights=rule_only)
    rq_map = dict(rq.iter_rows())
    assert rq_map["Behavioral-only AUROC (rule_level=0)"] == "N/A (rule_level=100%)"

    with pytest.raises(ValueError, match="Length mismatch"):
        summarize_escalation(alerts, risk_scores=scores.head(1))
    with pytest.raises(ValueError, match="Length mismatch"):
        summarize_risk_quality(alerts, risk_scores=scores.head(1))
