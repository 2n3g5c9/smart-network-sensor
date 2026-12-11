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
# # Benchmark & Modern NIDS Formats
#
# Side-by-side evaluation across all three bundled captures (`SotM34`, `Threatglass`, `USMA CDX`), plus an example merging **Suricata EVE** and **Snort 3 `alert_json`** logs into the same pipeline.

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
    title="Capture Presets",
    subtitle="Same split and correlation settings used in each dataset notebook",
    formats={"Risk Threshold": "{:.2f}"},
)

# %% [markdown]
# ## 1. Forecasting benchmark
# Compare `QuantileForecaster` (`ArcsinhScaler` with per-window mean centering) against the 1-lag `LSTMForecaster` (`MinMaxScaler`) and baseline predictors on the same top-SID grids and test splits.
#
# ### Test RMSE and tail coverage

# %%
runs = benchmarks.fit_capture_runs(SPECS, lstm_config=benchmarks.DEFAULT_LSTM_CONFIG)
forecast_bench = benchmarks.summarize_forecast_benchmark(runs)
reporting.render_table(
    forecast_bench,
    title="Forecasting & ACI-CQR Benchmark",
    subtitle="Lower RMSE is better",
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
# ### RMSE comparison

# %%
plotting.plot_forecast_benchmark(forecast_bench)
plt.show()

# %% [markdown]
# ## 2. Detection and correlation comparison
# Compare the original 3-sigma meta-alert pipeline (`detect_anomalies` + `aggregate_meta_alerts`) against per-SID conformal calibration (which relies on exponential tail extrapolation and unguarded correlation) and pooled conformal + hub-filtered Time-Cosine correlation on the same fitted models.
#
# ### Ablation results

# %%
correlation_bench = benchmarks.evaluate_correlation_ablation(runs)
reporting.render_table(
    correlation_bench,
    title="Detection & Correlation Comparison",
    subtitle="Highlighted rows: pooled conformal (0 extrapolated flags) with hub filtering",
    highlight_rows=[2, 5, 8],
    formats={
        "Risk AUROC": "{:.4f}",
        "Compression (%)": "{:.2f}%",
        "Priority-1 Recall (%)": "{:.2f}%",
    },
    wrap_columns={"Pipeline"},
)

# %% [markdown]
# ## 3. Suricata EVE and Snort 3 JSON
# Load the sample JSONL files from [data/examples/suricata_eve.jsonl](../data/examples/suricata_eve.jsonl) (24h routine ICMP baseline, a 3-step recon -> RCE -> SMB lateral movement chain, plus a non-alert `flow` line that gets filtered out) and [data/examples/snort3_alert_json.jsonl](../data/examples/snort3_alert_json.jsonl) (a simultaneous SQLi + exfiltration pair on a separate host) into the same `ALERT_COLUMNS` schema.
#
# ### Merged sensor alerts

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
    title=f"Merged Alerts ({len(suricata_df)} Suricata EVE + {len(snort3_df)} Snort 3)",
    badge_columns={"Priority": reporting.PRIORITY_BADGE_STYLES},
    formats={"Priority": reporting.format_priority_badge},
    wrap_columns={"Description"},
)

# %% [markdown]
# ### Correlated multi-sensor episodes
# Both attacks happen in the same 3-minute window (`10:02-10:05`), but stay in two separate episodes (`Execution -> Lateral` through `10.10.1.20` and `Execution -> Exfil/Impact` on `172.16.4.80`) because they share no hosts.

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
    title="Correlated Multi-Sensor Episodes",
    badge_columns={"Min Priority": reporting.PRIORITY_BADGE_STYLES},
    formats={"Max Risk": "{:.3f}", "Min Priority": reporting.format_priority_badge},
    wrap_columns={"Kill Chain", "Top Descriptions"},
)

# %% [markdown]
# ### Summary

# %%
correlation.summarize_episodes(combined_modern, modern_episodes, test_start=base_ts)

# %% [markdown]
# ## 4. Notes
# - `QuantileForecaster` beats the 1-lag LSTM on RMSE across all three datasets (+4.3% on SotM34, +15.4% on Threatglass, +66.8% on USMA CDX), and outage masking + online ACI-CQR (Gibbs & Candès, JMLR 2024) keep `q99` test coverage between `98.97%` and `99.88%`.
# - Per-SID conformal calibration runs out of finite-sample resolution on short validation splits, pushing all BH rejections onto exponential tail extrapolation (`12/12` on SotM34, `7/7` on Threatglass, `1/1` on USMA CDX). Pooling across channels removes extrapolated flags (`0` across all three captures) while adding conformal e-values and CUSUM (Vovk et al., 2024).
# - Adding periodicity damping (Uetz et al., CATS 2026), multicast/broadcast damping (Yang et al., USENIX Security 2024), composite `GID:SID` keys, and directed peer fan-in/fan-out gives `0.84-0.98` Priority-1 AUROC without the P1 floor. Excluding shared DNS/UPnP hubs and capping episode spans lowers Threatglass max episode hosts from 174 to 79, with `98.65-99.58%` compression and `100%` Priority-1 recall overall.
# - Suricata EVE and Snort 3 `alert_json` logs parse into the same `ALERT_COLUMNS` schema and run through the same risk-scoring and correlation functions.
