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
# | **Forecaster gain vs. legacy LSTM** | **+2.0%** (SotM34), **+15.4%** (Threatglass), **+69.3%** (USMA CDX) lower test RMSE on identical leak-free splits |
# | **Forecaster gain vs. persistence** | **+19.5%** (SotM34), **+19.6%** (Threatglass), **+7.9%** (USMA CDX) lower test RMSE |
# | **Priority-1 recall (v0.2 → v0.3)** | Jumps from **64.3-87.9%** on SotM34/Threatglass to **100.00%** across all three captures |
# | **BH-FDR sharpness** | Cuts flagged SIDs by **27%-89%** vs. unadjusted `alpha = 0.02` while preserving 100% P1 recall |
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

# Tip: run "%matplotlib widget" in a notebook cell for interactive pan/zoom via ipympl.
reporting.configure_notebook_display()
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
    title="Cross-Capture Forecasting Benchmark",
    subtitle="Lower RMSE is better · Skill compares v0.3 QuantileForecaster (q50) against legacy LSTMForecaster",
    formats={
        "Quantile RMSE": "{:.3f}",
        "LSTM RMSE": "{:.3f}",
        "Persistence RMSE": "{:.3f}",
        "Train Median RMSE": "{:.3f}",
        "Skill vs. LSTM (%)": "{:+.1f}%",
        "q99 Coverage (%)": "{:.2f}%",
    },
)

# %% [markdown]
# ### Visual RMSE comparison

# %%
plotting.plot_forecast_benchmark(forecast_bench)
plt.show()

# %% [markdown]
# ## 2. Anomaly detection & correlation ablation (v0.2 vs. v0.3)
# Compare legacy v0.2 (`detect_anomalies` + `aggregate_meta_alerts`) against v0.3 conformal calibration (unadjusted vs. BH-FDR) + Time-Cosine episode correlation on the exact same fitted forecast runs.
#
# ### Pipeline ablation table

# %%
correlation_bench = benchmarks.evaluate_correlation_ablation(runs)
reporting.render_table(
    correlation_bench,
    title="Detection & Correlation Ablation (v0.2 vs. v0.3)",
    subtitle="Highlighted rows show the recommended v0.3 BH-FDR conformal + Time-Cosine configuration",
    highlight_rows=[2, 5, 8],
    formats={
        "Compression (%)": "{:.2f}%",
        "Priority-1 Recall (%)": "{:.2f}%",
    },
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
# ### Correlated multi-sensor episodes
# Both simultaneous attacks share timestamps (`10:01-10:05`) yet stay cleanly separated into **2 distinct episodes** because their host graphs are disjoint, while the recon → RCE → SMB lateral pivot chains through the compromised internal pivot host `10.10.1.20`.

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
    subtitle="Disjoint source/target graphs remain cleanly separated despite overlapping timestamps",
    badge_columns={"Min Priority": reporting.PRIORITY_BADGE_STYLES},
    formats={"Max Risk": "{:.3f}", "Min Priority": reporting.format_priority_badge},
    wrap_columns={"Top Descriptions"},
)

# %% [markdown]
# ### Modern showcase SOC scorecard

# %%
correlation.summarize_episodes(combined_modern, modern_episodes, test_start=base_ts)

# %% [markdown]
# ## 4. Key findings & engineering takeaways
# - **Consistent forecasting dominance:** `QuantileForecaster` beats naive persistence, constant baselines, and the legacy `LSTMForecaster` across all three captures, with the sharpest gain on sparse, short-horizon exercise data (`USMA CDX`: `-69.3%` RMSE vs. LSTM) where `ArcsinhScaler` + RevIN local-mean anchoring prevents scale collapse.
# - **Zero dropped Priority-1 alerts:** Legacy v0.2 meta-alerts lose `12.1%` of Priority-1 alerts on `SotM34` and `35.7%` on `Threatglass` whenever exploits fire outside top-K volume spikes. Mandatory P1 retention in v0.3 guarantees **100.0% Priority-1 recall** while achieving **98.7%-99.94%** alert compression.
# - **BH-FDR controls multiplicity cleanly:** Across 50-100 concurrent SIDs, Benjamini-Hochberg reduces noisy SID flags sharply (from `57` → `6` on Threatglass and `33` → `24` on SotM34) without sacrificing incident recall.
# - **Drop-in modern sensor support:** Suricata EVE and Snort 3 `alert_json` normalize directly into `ALERT_COLUMNS`, allowing mixed-fleet sensors to feed the exact same risk scoring and Time-Cosine correlation pipeline without glue code.
