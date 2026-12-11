# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: jupyter,-all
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
# Synthesis benchmark evaluating the full `smart-network-sensor` public API side-by-side across all three bundled captures (`SotM34`, `Threatglass`, `USMA CDX`) plus end-to-end modern JSON-Lines sensor ingestion (**Suricata EVE** & **Snort 3 `alert_json`**).
#
# | At a glance | Outcome |
# | :--- | :--- |
# | **Forecaster & ACI-CQR** | Beats LSTM by **+4.3%** (SotM34), **+15.4%** (Threatglass), **+66.8%** (USMA CDX) RMSE; blackout masking + ACI-CQR holds `q99` at **98.97-99.88%** |
# | **Zero tail extrapolation** | Cross-channel pooled conformal calibration cuts ad-hoc parametric tail flags from **100% → 0** while adding dependence-free direct e-values & CUSUM |
# | **Bypass-free RBA** | Directed variety, peer fan-in/out & periodicity achieve P1 AUROC of **0.9772** (SotM34), **0.8414** (Threatglass), and **0.8713** (USMA CDX) |
# | **GraphWeaver black-hole guard** | Causal DNS/UPnP hub exclusion + joint Time-Cosine cuts Threatglass max episode hosts from **174 → 79** & tags **MITRE ATT&CK** stages |
#
# **Sections:** `1. Forecasting Benchmark` · `2. Detection & Correlation Ablation` · `3. Modern NIDS Formats` · `4. Key Takeaways`

# %% jupyter={"source_hidden": true}
from datetime import datetime, timedelta

import matplotlib.pyplot as plt
import polars as pl

from smart_network_sensor import (
    benchmarks,
    correlation,
    parsers,
    plotting,
    reporting,
)

plotting.apply_plot_style()

# %%
SPECS = benchmarks.DEFAULT_CAPTURES
reporting.render_table(
    benchmarks.capture_presets_table(SPECS),
    title="Bundled Capture Presets",
    subtitle="Identical leak-free split and correlation hyperparameters used in the individual capture notebooks",
    formats={"Risk Threshold": "{:.2f}"},
)

# %% [markdown]
# ## 1. Cross-capture forecasting benchmark
# Evaluate `QuantileForecaster` (`ArcsinhScaler` + RevIN local-mean anchor) against the legacy `LSTMForecaster` (`MinMaxScaler`, 1-step lag) and zero-parameter baselines on the **exact same causal top-SID grids and test horizons**.
#
# ### Test RMSE & tail coverage comparison

# %%
runs = benchmarks.fit_capture_runs(SPECS, lstm_config=benchmarks.DEFAULT_LSTM_CONFIG)
forecast_bench = benchmarks.summarize_forecast_benchmark(runs)
reporting.render_table(
    forecast_bench,
    title="Cross-Capture Forecasting & ACI-CQR Benchmark",
    subtitle="Lower RMSE is better · Outage-masked QuantileForecaster + online ACI-CQR upper-tail calibration",
    formats={
        "Quantile RMSE": "{:.3f}",
        "LSTM RMSE": "{:.3f}",
        "Persistence RMSE": "{:.3f}",
        "Train Median RMSE": "{:.3f}",
        "Skill vs. LSTM (%)": "{:+.1f}%",
        "q99 Coverage (%)": "{:.2f}%",
        "ACI-CQR q99 (%)": "{:.2f}%",
    },
)

# %% [markdown]
# ### Visual RMSE comparison

# %%
plotting.plot_forecast_benchmark(forecast_bench)
plt.show()

# %% [markdown]
# ## 2. Anomaly detection, RBA & GraphWeaver correlation ablation
# Compare legacy 3-sigma detection (`detect_anomalies` + `aggregate_meta_alerts`) against per-SID conformal calibration (exposing ad-hoc exponential tail extrapolation and unguarded hub chaining) and the **exact pooled conformal (BH + direct e-values/CUSUM) + directed RBA + GraphWeaver** pipeline on the exact same fitted forecast runs.
#
# ### Pipeline ablation table

# %%
correlation_bench = benchmarks.evaluate_correlation_ablation(runs)
reporting.render_table(
    correlation_bench,
    title="Detection, Exactness & GraphWeaver Correlation Ablation",
    subtitle="Highlighted rows show exact pooled conformal (0 extrapolated flags) + GraphWeaver hub guards",
    highlight_rows=[2, 5, 8],
    formats={
        "Risk AUROC": "{:.4f}",
        "Compression (%)": "{:.2f}%",
        "Priority-1 Recall (%)": "{:.2f}%",
    },
    wrap_columns={"Pipeline"},
)

# %% [markdown]
# ## 3. Modern NIDS format showcase (Suricata EVE & Snort 3 JSON)
# Ingest real-world JSON-Lines fixtures from [data/examples/suricata_eve.jsonl](../data/examples/suricata_eve.jsonl) (24h routine ICMP baseline + a 3-step external recon → RCE → internal SMB lateral pivot, plus a non-alert `flow` event automatically filtered out) and [data/examples/snort3_alert_json.jsonl](../data/examples/snort3_alert_json.jsonl) (a simultaneous disjoint SQLi + exfiltration attack) into the unified `ALERT_COLUMNS` schema.
#
# ### Unified multi-sensor ingestion

# %%
base_ts = datetime(2026, 11, 15, 10, 0, 0)
suricata_df = parsers.parse_suricata_eve(
    parsers.resolve_data_path("data/examples/suricata_eve.jsonl")
)
snort3_df = parsers.parse_snort3_json(
    parsers.resolve_data_path("data/examples/snort3_alert_json.jsonl"),
    default_year=2026,
)
combined_modern = pl.concat([suricata_df, snort3_df], how="vertical").sort("Date")

reporting.render_table(
    combined_modern.tail(5),
    title=f"Unified Multi-Sensor Alerts ({len(suricata_df)} Suricata EVE + {len(snort3_df)} Snort 3)",
    subtitle="Last 5 alerts from the test window after merging both JSON-Lines sensors into ALERT_COLUMNS",
    badge_columns={"Priority": reporting.PRIORITY_BADGE_STYLES},
    formats={"Priority": reporting.format_priority_badge},
    wrap_columns={"Description"},
)

# %% [markdown]
# ### Correlated multi-sensor episodes (MITRE ATT&CK kill chain)
# Both simultaneous attacks share timestamps (`10:02-10:05`) yet stay cleanly separated into **2 distinct multi-stage episodes** (`Execution → Lateral Movement` pivoting through `10.10.1.20`, and `Execution → Exfiltration / Impact` on `172.16.4.80`) because their host graphs are disjoint.

# %%
modern_risk = correlation.score_alert_risk(combined_modern, freq="h")
modern_episodes = correlation.correlate_episodes(
    combined_modern,
    risk_scores=modern_risk,
    test_start=base_ts,
    risk_threshold=0.52,
    time_threshold=timedelta(minutes=15),
    theta_seconds=1350.0,
)
reporting.render_table(
    reporting.format_episodes_table(modern_episodes, top_n=5, max_descriptions=3),
    title="Correlated Multi-Sensor Attack Episodes",
    subtitle="Disjoint host graphs stay separated with automatic MITRE ATT&CK kill-chain progression",
    badge_columns={"Min Priority": reporting.PRIORITY_BADGE_STYLES},
    formats={"Max Risk": "{:.3f}", "Min Priority": reporting.format_priority_badge},
    wrap_columns={"Kill Chain", "Top Descriptions"},
)

# %% [markdown]
# ### Multi-sensor summary

# %%
correlation.summarize_episodes(combined_modern, modern_episodes, test_start=base_ts)

# %% [markdown]
# ## 4. Key findings & takeaways
# - **Outage-aware forecasting & online ACI-CQR:** Causal blackout masking (`>=24h` silent runs plus lookback-contaminated recovery windows) yields `5.556` test RMSE on SotM34 (`+21.3%` vs. persistence) with `98.75%` raw `q99` coverage, while online Adaptive Conformalized Quantile Regression (Gibbs & Candès, JMLR 2024) maintains `98.97-99.88%` empirical coverage across all three captures.
# - **Extrapolation-free conformal & sequential e-values:** Per-SID conformal calibration suffers resolution collapse on short buffers, forcing 100% of BH rejections onto uncalibrated exponential tail extrapolation (`12/12` on SotM34, `7/7` on Threatglass, `1/1` on USMA CDX). Cross-channel pooled calibration achieves **0 extrapolated flags** across all captures while adding dependence-free direct conformal e-values and anytime-valid Conformal CUSUM e-detectors (Vovk et al., 2024).
# - **Bypass-free RBA & GraphWeaver black-hole guards:** Incorporating clockwork periodicity damping (Uetz et al., CATS 2026), multicast/broadcast damping (Yang et al., USENIX Security 2024), composite `GID:SID` signature keys, and directed peer fan-in/fan-out yields **0.84-0.98 bypass-free P1 AUROC**. Causal infrastructure-hub exclusion (`4.2.2.3`, `8.8.8.8`, `239.255.255.250`) and span-capped joint Time-Cosine correlation cut Threatglass max episode fan-out from `174` down to `79` hosts while reconstructing multi-stage **MITRE ATT&CK** campaigns at **98.65-99.58%** compression and **100.0%** P1 recall.
# - **Multi-sensor ingestion:** Suricata EVE and Snort 3 `alert_json` normalize directly into `ALERT_COLUMNS`, feeding the identical directed RBA, GraphWeaver correlation, and MITRE kill-chain pipeline.
