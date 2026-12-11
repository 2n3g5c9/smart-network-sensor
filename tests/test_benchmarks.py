from datetime import datetime, timedelta
from pathlib import Path

import polars as pl

from smart_network_sensor.benchmarks import (
    CAPTURE_PRESETS,
    DEFAULT_CAPTURES,
    CaptureSpec,
    capture_presets_table,
    evaluate_correlation_ablation,
    fit_capture_runs,
    summarize_capture_config,
    summarize_forecast_benchmark,
)
from smart_network_sensor.model import TrainingConfig


def _make_alerts(total_hours: int = 40, *, int_priority: bool = False) -> pl.DataFrame:
    start = datetime(2026, 4, 1, 0, 0, 0)
    rows: list[dict[str, object]] = []
    for hour in range(total_hours):
        ts = start + timedelta(hours=hour)
        burst = hour == total_hours - 5
        specs = [
            ("1001", "SCAN SYN FIN", "Recon", 2 if int_priority else "2", 25 if burst else 2),
            ("1002", "WEB-MISC access", "Web", 3 if int_priority else "3", 2),
            ("1003", "EXPLOIT RCE", "Admin", 1 if int_priority else "1", 5 if burst else 1),
        ]
        for sid, desc, cls, prio, count in specs:
            rows.extend(
                {
                    "Date": ts + timedelta(minutes=i % 50),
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


def test_benchmark_summaries_handle_empty_runs() -> None:
    empty_forecast = summarize_forecast_benchmark([])
    assert empty_forecast.is_empty()
    assert "Quantile RMSE" in empty_forecast.columns
    assert "ACI-CQR q99 (%)" in empty_forecast.columns

    empty_corr = evaluate_correlation_ablation([])
    assert empty_corr.is_empty()
    assert "Pipeline" in empty_corr.columns
    assert "Priority-1 Recall (%)" in empty_corr.columns


def test_fit_capture_runs_supports_zero_val_ratio_and_integer_priority(tmp_path: Path) -> None:
    alerts = _make_alerts(total_hours=36, int_priority=True)
    placeholder = tmp_path / "synth.log"
    placeholder.write_text("ok", encoding="utf-8")

    spec = CaptureSpec(
        name="ZeroValIntPrio",
        parser=lambda _p: alerts,
        data_rel=str(placeholder),
        n_sids=3,
        lookback=4,
        train_ratio=0.70,
        val_ratio=0.0,
        regime_aware=False,
        max_epochs=10,
        patience=5,
        risk_threshold=0.52,
        time_threshold=timedelta(minutes=15),
        theta_seconds=1350.0,
    )
    runs = fit_capture_runs(
        [spec],
        lstm_config=TrainingConfig(max_epochs=8, neurons=4, batch_size=8, patience=4, seed=42),
    )
    assert len(runs) == 1
    assert runs[0].split.val_x is None
    assert runs[0].eval_res.calibrated_forecast is None

    f_bench = summarize_forecast_benchmark(runs)
    assert len(f_bench) == 1
    assert f_bench["Capture"][0] == "ZeroValIntPrio"

    c_bench = evaluate_correlation_ablation(runs)
    assert len(c_bench) == 3
    assert set(c_bench["Capture"].to_list()) == {"ZeroValIntPrio"}


def test_presets_metadata_tables_cover_all_default_captures() -> None:
    assert len(DEFAULT_CAPTURES) == 3
    assert set(CAPTURE_PRESETS) == {"sotm34", "threatglass", "usma_cdx"}
    presets_df = capture_presets_table()
    assert len(presets_df) == 3
    for spec in DEFAULT_CAPTURES:
        cfg_df = summarize_capture_config(spec)
        assert cfg_df.columns == ["Parameter", "Setting"]
        assert not cfg_df.is_empty()
