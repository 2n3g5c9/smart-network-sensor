# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: ipynb,py:percent
#     notebook_metadata_filter: -jupytext.text_representation.jupytext_version
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Cross-Capture Benchmark & Modern NIDS Formats
#
# This synthesis notebook benchmarks the full `smart-network-sensor` public API side-by-side across all three bundled captures (`SotM34`, `Threatglass`, `USMA CDX`) and demonstrates modern JSON-Lines sensor ingestion:
# 1. **Forecaster ablation:** `QuantileForecaster` (`ArcsinhScaler` + RevIN local-mean anchor) vs. `LSTMForecaster` (`MinMaxScaler`) vs. zero-parameter baselines (`Persistence`, `Train Mean`, `Train Median`).
# 2. **Detection & correlation ablation:** Legacy v0.2 (`detect_anomalies` + `aggregate_meta_alerts`) vs. v0.3 unadjusted conformal vs. v0.3 BH-FDR conformal + Time-Cosine episodes.
# 3. **Modern sensor ingestion:** End-to-end `parse_suricata_eve` and `parse_snort3_json` parsing, risk scoring, and episode correlation.

# %%
import json
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from smart_network_sensor import (
    ConformalConfig,
    QuantileTrainingConfig,
    TrainingConfig,
    aggregate_by_sid,
    aggregate_meta_alerts,
    apply_plot_style,
    configure_notebook_display,
    correlate_episodes,
    detect_anomalies,
    detect_conformal_anomalies,
    evaluate_quantile_split,
    format_episodes_table,
    parse_snort3_json,
    parse_sotm34,
    parse_suricata_eve,
    parse_threatglass,
    parse_usma_cdx,
    predict_forecaster,
    prepare_forecast_split,
    resolve_data_path,
    scale_series,
    score_alert_risk,
    select_top_sids,
    series_to_supervised,
    summarize_episodes,
    summarize_meta_alerts,
    train_forecaster,
    train_quantile_forecaster,
)

# Tip: run "%matplotlib widget" in a notebook cell for interactive pan/zoom via ipympl.
configure_notebook_display()
apply_plot_style()


# %%
@dataclass(frozen=True)
class CaptureSpec:
    name: str
    parser: Callable[[Path], pl.DataFrame]
    data_rel: str
    n_sids: int
    lookback: int
    train_ratio: float
    val_ratio: float
    regime_aware: bool
    max_epochs: int
    patience: int
    risk_threshold: float
    time_threshold: timedelta
    theta_seconds: float


CAPTURES: tuple[CaptureSpec, ...] = (
    CaptureSpec(
        name="SotM34",
        parser=parse_sotm34,
        data_rel="data/sotm34",
        n_sids=50,
        lookback=24,
        train_ratio=0.50,
        val_ratio=0.15,
        regime_aware=True,
        max_epochs=600,
        patience=60,
        risk_threshold=0.65,
        time_threshold=timedelta(minutes=15),
        theta_seconds=1350.0,
    ),
    CaptureSpec(
        name="Threatglass",
        parser=parse_threatglass,
        data_rel="data/threatglass_samples",
        n_sids=100,
        lookback=14,
        train_ratio=0.50,
        val_ratio=0.15,
        regime_aware=False,
        max_epochs=600,
        patience=60,
        risk_threshold=0.70,
        time_threshold=timedelta(hours=6),
        theta_seconds=32400.0,
    ),
    CaptureSpec(
        name="USMA CDX",
        parser=parse_usma_cdx,
        data_rel="data/data_capture_from_NSA",
        n_sids=100,
        lookback=12,
        train_ratio=0.45,
        val_ratio=0.25,
        regime_aware=True,
        max_epochs=1000,
        patience=80,
        risk_threshold=0.52,
        time_threshold=timedelta(minutes=15),
        theta_seconds=1350.0,
    ),
)

LSTM_CONFIG = TrainingConfig(max_epochs=250, neurons=50, batch_size=72, patience=35, seed=42)

# %% [markdown]
# ## 1. Cross-capture forecasting benchmark (`QuantileForecaster` vs. `LSTMForecaster` vs. baselines)
# Evaluate all models on the **exact same leak-free causal top-SID grids and test horizons**.
# The legacy `LSTMForecaster` uses a train-only `MinMaxScaler` with 1-step lag (`n_in=1`) evaluated on the identical test slice for a fair apples-to-apples comparison.

# %%
forecast_rows: list[dict[str, object]] = []
correlation_rows: list[dict[str, object]] = []

for spec in CAPTURES:
    alerts = spec.parser(resolve_data_path(spec.data_rel))
    _, freq = aggregate_by_sid(alerts)
    top_df, top_sids = select_top_sids(
        alerts,
        freq,
        spec.n_sids,
        train_ratio=spec.train_ratio,
        val_ratio=spec.val_ratio,
        lookback=spec.lookback,
    )
    scaler, split = prepare_forecast_split(
        top_df,
        top_sids,
        lookback=spec.lookback,
        train_ratio=spec.train_ratio,
        val_ratio=spec.val_ratio,
    )

    # 1) v0.3 Huber-Quantile Forecaster
    q_cfg = QuantileTrainingConfig(
        max_epochs=spec.max_epochs,
        patience=spec.patience,
        seed=42,
    )
    q_res = train_quantile_forecaster(
        split.train_x,
        split.train_y,
        val_x=split.val_x,
        val_y=split.val_y,
        config=q_cfg,
    )

    # 2) Legacy LSTMForecaster trained strictly on the same training horizon and scored on test_index
    raw_matrix = top_df.select(top_sids).to_numpy()
    test_start = split.test_index[0]
    train_end_pos = len(split.train_y) + spec.lookback
    mm_scaler, _ = scale_series(raw_matrix[:train_end_pos])
    mm_scaled = np.asarray(mm_scaler.transform(raw_matrix), dtype=np.float64)
    mm_sup = series_to_supervised(mm_scaled, top_sids, n_in=1, n_out=1, dropnan=True).to_numpy()
    n_feat = len(top_sids)
    # Row k in mm_sup predicts top_df row k + 1
    sup_dates = top_df["Date"].slice(1)
    val_start = split.val_index[0] if split.val_index is not None else test_start
    train_mask = (sup_dates < val_start).to_numpy()
    val_mask = ((sup_dates >= val_start) & (sup_dates < test_start)).to_numpy()
    test_mask = (sup_dates >= test_start).to_numpy()

    lstm_train_x = np.ascontiguousarray(mm_sup[train_mask, :-n_feat].reshape((-1, 1, n_feat)))
    lstm_train_y = np.ascontiguousarray(mm_sup[train_mask, -n_feat:])
    lstm_val_x = np.ascontiguousarray(mm_sup[val_mask, :-n_feat].reshape((-1, 1, n_feat)))
    lstm_val_y = np.ascontiguousarray(mm_sup[val_mask, -n_feat:])
    lstm_test_x = np.ascontiguousarray(mm_sup[test_mask, :-n_feat].reshape((-1, 1, n_feat)))

    lstm_res = train_forecaster(
        lstm_train_x,
        lstm_train_y,
        val_x=lstm_val_x,
        val_y=lstm_val_y,
        config=LSTM_CONFIG,
    )
    lstm_pred = np.asarray(
        mm_scaler.inverse_transform(predict_forecaster(lstm_res.model, lstm_test_x)),
        dtype=np.float64,
    )

    eval_res = evaluate_quantile_split(
        q_res.model,
        split,
        scaler,
        top_sids,
        extra_predictions={"LSTMForecaster (legacy)": lstm_pred},
    )
    rmse_by_model = dict(
        zip(
            eval_res.baselines["Model"].to_list(), eval_res.baselines["RMSE"].to_list(), strict=True
        )
    )
    q99_row = eval_res.quantile_calibration.filter(pl.col("Quantile") == "q99").row(0, named=True)
    forecast_rows.append(
        {
            "Capture": spec.name,
            "Freq": freq,
            "Quantile RMSE": rmse_by_model["QuantileForecaster (q50)"],
            "LSTM RMSE": rmse_by_model["LSTMForecaster (legacy)"],
            "Persistence RMSE": rmse_by_model["Persistence y(t-1)"],
            "Train Median RMSE": rmse_by_model["Train Median"],
            "Skill vs. LSTM (%)": round(
                100.0
                * (
                    1.0
                    - rmse_by_model["QuantileForecaster (q50)"]
                    / rmse_by_model["LSTMForecaster (legacy)"]
                ),
                1,
            ),
            "q99 Coverage (%)": q99_row["Empirical (%)"],
        }
    )

    # 3) Compare v0.2 legacy meta-alerts vs. v0.3 unadjusted conformal vs. v0.3 BH-FDR conformal
    lstm_pred_df = pl.concat(
        [split.test_index.alias("Date").to_frame(), pl.from_numpy(lstm_pred, schema=top_sids)],
        how="horizontal",
    )
    legacy_anoms = detect_anomalies(eval_res.test_actual, lstm_pred_df, freq)
    legacy_meta = aggregate_meta_alerts(alerts, legacy_anoms)
    legacy_sum = summarize_meta_alerts(alerts, legacy_meta, test_start=test_start)

    test_alerts = alerts.filter(pl.col("Date") >= test_start)
    p1_test_total = int((test_alerts["Priority"].cast(pl.String) == "1").sum())
    # Exact count of P1 alerts retained inside legacy meta-alert open windows
    p1_legacy_retained = 0
    if not legacy_meta.is_empty():
        p1_rows = legacy_meta.filter(pl.col("Priority") == "1")
        if not p1_rows.is_empty():
            p1_dates = set(p1_rows["Date"].explode().to_list())
            p1_legacy_retained = int(
                test_alerts.filter(
                    (pl.col("Priority") == "1") & pl.col("Date").is_in(list(p1_dates))
                ).height
            )
    p1_legacy_recall = 100.0 * p1_legacy_retained / p1_test_total if p1_test_total > 0 else 100.0

    correlation_rows.append(
        {
            "Capture": spec.name,
            "Pipeline": "v0.2 Legacy (LSTM + 3-sigma + meta-alerts)",
            "Flagged SIDs": len(legacy_anoms),
            "Output Units": legacy_sum.meta_alert_count,
            "Compression (%)": round(legacy_sum.compression_ratio, 2),
            "Priority-1 Recall (%)": round(p1_legacy_recall, 2),
        }
    )

    for label, fdr_mode in (
        ("v0.3 Conformal (unadjusted alpha=0.02)", "none"),
        ("v0.3 Conformal (BH-FDR alpha=0.02)", "bh"),
    ):
        c_cfg = ConformalConfig(
            alpha=0.02,
            regime_aware=spec.regime_aware,
            combination="harmonic",
            fdr_control=fdr_mode,
        )
        conf = detect_conformal_anomalies(
            eval_res.test_actual,
            eval_res.test_forecast,
            freq,
            cal_actual=eval_res.val_actual,
            cal_predicted=eval_res.val_forecast,
            config=c_cfg,
        )
        risk = score_alert_risk(alerts, sid_p_values=conf.sid_p_values, freq=freq)
        eps = correlate_episodes(
            alerts,
            risk_scores=risk,
            anomalies=conf.anomalies,
            test_start=test_start,
            risk_threshold=spec.risk_threshold,
            time_threshold=spec.time_threshold,
            theta_seconds=spec.theta_seconds,
        )
        ep_sum = summarize_episodes(alerts, eps, test_start=test_start)
        correlation_rows.append(
            {
                "Capture": spec.name,
                "Pipeline": label,
                "Flagged SIDs": len(conf.anomalies),
                "Output Units": ep_sum.episode_count,
                "Compression (%)": round(ep_sum.compression_ratio, 2),
                "Priority-1 Recall (%)": round(ep_sum.priority1_recall, 2),
            }
        )

forecast_bench = pl.DataFrame(forecast_rows)
forecast_bench

# %%
fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.0))
model_cols = ["Quantile RMSE", "Persistence RMSE", "Train Median RMSE", "LSTM RMSE"]
short_labels = ["Quantile\n(v0.3)", "Persistence\ny(t-1)", "Train\nMedian", "LSTM\n(legacy)"]
bar_colors = ["#0072b2", "#56b4e9", "#999999", "#d55e00"]

for ax, row in zip(axes, forecast_bench.iter_rows(named=True), strict=True):
    vals = [float(row[col]) for col in model_cols]
    bars = ax.bar(short_labels, vals, color=bar_colors, alpha=0.88)
    ax.set_title(f"{row['Capture']} ({row['Freq']})")
    ax.set_ylabel("Test RMSE (per-SID avg)")
    top_y = max(vals) * 1.18
    ax.set_ylim(0.0, top_y)
    for bar, val in zip(bars, vals, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + top_y * 0.02,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize="small",
        )

fig.suptitle("Leak-Free Test RMSE Across Public NIDS Captures (Lower Is Better)", fontsize="large")
fig.tight_layout()
plt.show()

# %% [markdown]
# ## 2. Anomaly detection & correlation ablation (v0.2 vs. v0.3)
# Compare legacy `detect_anomalies` + `aggregate_meta_alerts` against v0.3 conformal calibration (unadjusted vs. BH-FDR) + Time-Cosine episodes.
# Notice two consistent gains:
# - **100.0% Priority-1 recall** across every capture (whereas v0.2 drops critical exploit alerts outside top-K volume spikes).
# - **BH-FDR sharpness:** Benjamini-Hochberg suppresses multiplicity noise across 50-100 concurrent SIDs without sacrificing recall.

# %%
correlation_bench = pl.DataFrame(correlation_rows)
correlation_bench

# %% [markdown]
# ## 3. Modern NIDS format showcase (`parse_suricata_eve` & `parse_snort3_json`)
# Demonstrate end-to-end ingestion of modern **Suricata EVE JSON-Lines** and **Snort 3 `alert_json`** logs into the exact same `ALERT_COLUMNS` schema, followed by unified risk scoring and Time-Cosine episode correlation.

# %%
base_ts = datetime(2026, 11, 15, 10, 0, 0)

suricata_records = [
    # Non-alert EVE event (automatically filtered out by parse_suricata_eve)
    {"timestamp": "2026-11-15T10:00:00.000000+0000", "event_type": "flow", "src_ip": "10.0.0.5"},
    # Background routine ICMP chatter over 24 hours
    *[
        {
            "timestamp": (base_ts - timedelta(hours=24 - h)).strftime("%Y-%m-%dT%H:%M:%S.000000Z"),
            "event_type": "alert",
            "src_ip": "10.0.9.50",
            "dest_ip": "10.0.9.1",
            "alert": {
                "gid": 1,
                "signature_id": 2100483,
                "rev": 5,
                "signature": "GPL ICMP_INFO PING",
                "category": "Misc activity",
                "severity": 3,
            },
        }
        for h in range(24)
    ],
    # Multi-step intrusion: external recon -> RCE exploit -> internal SMB pivot
    {
        "timestamp": "2026-11-15T10:01:10.125000+0000",
        "event_type": "alert",
        "src_ip": "198.51.100.42",
        "src_port": 51234,
        "dest_ip": "10.10.1.20",
        "dest_port": 443,
        "alert": {
            "gid": 1,
            "signature_id": 2030101,
            "rev": 2,
            "signature": "ET SCAN Nmap Scripting Engine User-Agent",
            "category": "Attempted Recon",
            "severity": 2,
        },
    },
    {
        "timestamp": "2026-11-15T10:03:05.450000Z",
        "event_type": "alert",
        "src_ip": "198.51.100.42",
        "src_port": 51290,
        "dest_ip": "10.10.1.20",
        "dest_port": 443,
        "alert": {
            "gid": 1,
            "signature_id": 2035500,
            "rev": 1,
            "signature": "ET EXPLOIT Web Application Remote Code Execution",
            "category": "Attempted Admin",
            "severity": 1,
        },
    },
    {
        "timestamp": "2026-11-15T10:05:40.000000Z",
        "event_type": "alert",
        "src_ip": "10.10.1.20",
        "src_port": 49812,
        "dest_ip": "10.10.1.35",
        "dest_port": 445,
        "alert": {
            "gid": 1,
            "signature_id": 2039900,
            "rev": 1,
            "signature": "ET LATERAL SMB Admin Share Execution",
            "category": "Potentially Bad Traffic",
            "severity": 1,
        },
    },
]

snort3_records = [
    # Independent simultaneous attack from a disjoint source/target pair (must stay separate!)
    {
        "timestamp": "11/15-10:02:15.100000",
        "gid": 1,
        "sid": 58100,
        "rev": 3,
        "msg": "SERVER-WEBAPP SQL Injection Attempt",
        "class": "Web Application Attack",
        "priority": 1,
        "src_ap": "203.0.113.77:60110",
        "dst_ap": "172.16.4.80:8080",
    },
    {
        "timestamp": "2026-11-15T10:02:45.900000Z",
        "gid": 1,
        "sid": 58105,
        "rev": 1,
        "msg": "SERVER-WEBAPP Outbound Credential Exfiltration",
        "class": "Web Application Attack",
        "priority": 1,
        "src_addr": "172.16.4.80",
        "src_port": 54012,
        "dst_addr": "203.0.113.77",
        "dst_port": 443,
    },
]

with tempfile.TemporaryDirectory() as tmpdir:
    eve_path = Path(tmpdir) / "eve.json"
    snort3_path = Path(tmpdir) / "alert_json.txt"
    eve_path.write_text("\n".join(json.dumps(r) for r in suricata_records) + "\n", encoding="utf-8")
    snort3_path.write_text(
        "\n".join(json.dumps(r) for r in snort3_records) + "\n", encoding="utf-8"
    )

    suricata_df = parse_suricata_eve(eve_path)
    snort3_df = parse_snort3_json(snort3_path, default_year=2026)

combined_modern = pl.concat([suricata_df, snort3_df], how="vertical").sort("Date")
print(
    f"Parsed {len(suricata_df)} Suricata EVE + {len(snort3_df)} Snort 3 alerts "
    f"into unified schema ({len(combined_modern)} total)"
)
combined_modern.tail(5)

# %%
modern_risk = score_alert_risk(combined_modern, freq="h")
modern_episodes = correlate_episodes(
    combined_modern,
    risk_scores=modern_risk,
    test_start=base_ts,
    risk_threshold=0.52,
    time_threshold=timedelta(minutes=15),
    theta_seconds=1350.0,
)
format_episodes_table(modern_episodes, top_n=5, max_descriptions=3)

# %%
summarize_episodes(combined_modern, modern_episodes, test_start=base_ts)
