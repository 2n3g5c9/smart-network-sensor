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
# # USMA CDX Network — NSA Cyber Defense Exercise Capture
#
# End-to-end NIDS analysis of the NSA capture from the **United States Military Academy Cyber Defense Exercise (CDX)** (`25,742` multi-line Snort full alerts across `93` hours, `644` unique SIDs).
# Because the exercise lasts under four days (`93` hourly buckets), choosing a validation split wide enough to populate both daytime (`08-19h`) and nighttime (`20-07h`) conformal buffers is essential.

# %%
from datetime import datetime, timedelta

import matplotlib.pyplot as plt

from smart_network_sensor import (
    ConformalConfig,
    QuantileTrainingConfig,
    aggregate_by_sid,
    apply_plot_style,
    build_sid_labels,
    configure_notebook_display,
    correlate_episodes,
    detect_conformal_anomalies,
    evaluate_quantile_split,
    format_episodes_table,
    parse_usma_cdx,
    plot_anomalies,
    plot_conformal_pvalues,
    plot_episodes_overview,
    plot_quantile_fan,
    plot_sid_timeseries,
    plot_training_history,
    prepare_forecast_split,
    resolve_data_path,
    score_alert_risk,
    select_top_sids,
    summarize_capture,
    summarize_conformal,
    summarize_episodes,
    summarize_escalation,
    top_sids_table,
    train_quantile_forecaster,
)

# Tip: run "%matplotlib widget" in a notebook cell for interactive pan/zoom via ipympl.
configure_notebook_display()
apply_plot_style()

# %%
# Centralized pipeline configuration
DATA_PATH = resolve_data_path("data/data_capture_from_NSA")
N_SIDS = 100  # Top-100 training signatures on hourly buckets
LOOKBACK = 12  # 12-hour lookback balances context against the compact 93-hour capture
# Allocate 25% (~20 hours) to validation so both daytime (>=8) and nighttime (>=8)
# diurnal conformal buffers activate without silently falling back to pooled mode.
TRAIN_RATIO = 0.45
VAL_RATIO = 0.25

FORECAST_CONFIG = QuantileTrainingConfig(max_epochs=1000, patience=80, seed=42)
CONFORMAL_CONFIG = ConformalConfig(
    alpha=0.02,
    regime_aware=True,
    combination="harmonic",
    fdr_control="bh",
)

RISK_THRESHOLD = 0.52
TIME_THRESHOLD = timedelta(minutes=15)
THETA_SECONDS = 1350.0

# %% [markdown]
# ## 1. Data preparation & capture profile
# Reassemble multi-line Snort full-alert blocks into a normalized DataFrame and inspect the exercise timeline, quiet overnight intervals, and dominant rules.

# %%
snort_df = parse_usma_cdx(DATA_PATH)
snort_df.head()

# %%
grouped_snort_df, frequency = aggregate_by_sid(snort_df)
sid_labels = build_sid_labels(snort_df)
ylabel = "Alerts / hour" if frequency == "h" else "Alerts / day"

summarize_capture(snort_df, grouped_snort_df, frequency)

# %%
top_sids_table(snort_df, top_n=10)

# %% [markdown]
# ## 2. Leak-free signature selection & time-series split
# Select the top `N_SIDS` signatures strictly inside the training horizon, preserve quiet hours on a regular hourly grid, and fit `ArcsinhScaler` on training rows only.

# %%
top_snort_df, top_sids = select_top_sids(
    snort_df,
    frequency,
    N_SIDS,
    train_ratio=TRAIN_RATIO,
    val_ratio=VAL_RATIO,
    lookback=LOOKBACK,
)
scaler, split = prepare_forecast_split(
    top_snort_df,
    top_sids,
    lookback=LOOKBACK,
    train_ratio=TRAIN_RATIO,
    val_ratio=VAL_RATIO,
)
split_dates = [
    ("Val", split.val_index[0]) if split.val_index is not None else ("Val", split.test_index[0]),
    ("Test", split.test_index[0]),
]
print(
    f"Selected {len(top_sids)} causal SIDs | "
    f"train={split.train_x.shape}, "
    f"val={split.val_x.shape if split.val_x is not None else None}, "
    f"test={split.test_x.shape}"
)

# %%
plot_sid_timeseries(
    top_snort_df,
    title=f"Top {len(top_sids)} causal SIDs (hourly counts, log scale)",
    ylabel=ylabel,
    highlight_top=5,
    sid_labels=sid_labels,
    split_dates=split_dates,
    outage_spans=[(datetime(2009, 11, 8, 18), datetime(2009, 11, 9, 8), "14h overnight pause")],
)
plt.show()

# %% [markdown]
# ## 3. Probabilistic quantile forecasting & baselines
# Train the channel-independent Huber-quantile forecaster, verify convergence with best-epoch tracking, and benchmark against naive persistence and constant baselines.

# %%
result = train_quantile_forecaster(
    split.train_x,
    split.train_y,
    val_x=split.val_x,
    val_y=split.val_y,
    config=FORECAST_CONFIG,
)
plot_training_history(result, mark_best=True)
plt.show()

# %%
eval_res = evaluate_quantile_split(result.model, split, scaler, top_sids)
eval_res.baselines

# %%
eval_res.quantile_calibration

# %%
plot_quantile_fan(
    eval_res.test_actual,
    eval_res.test_forecast,
    top_k=4,
    sid_labels=sid_labels,
    ylabel=ylabel,
)
plt.show()

# %% [markdown]
# ## 4. Regime-aware conformal anomaly detection
# Calibrate causal upper-tail conformal p-values across both active daytime (`11` hours) and quiet nighttime (`9` hours) validation buffers, with anomaly-gated online updates and BH-FDR control.

# %%
conformal = detect_conformal_anomalies(
    eval_res.test_actual,
    eval_res.test_forecast,
    frequency,
    cal_actual=eval_res.val_actual,
    cal_predicted=eval_res.val_forecast,
    config=CONFORMAL_CONFIG,
)
summarize_conformal(
    conformal,
    config=CONFORMAL_CONFIG,
    freq=frequency,
    cal_dates=split.val_index,
    alerts=snort_df,
)

# %%
plot_anomalies(
    eval_res.test_actual,
    conformal.anomalies,
    global_p_values=conformal.global_p_values,
    alpha=CONFORMAL_CONFIG.alpha,
    freq=frequency,
    log_scale=True,
    highlight_top=5,
    sid_labels=sid_labels,
    ylabel=ylabel,
)
plt.show()

# %%
plot_conformal_pvalues(
    conformal,
    alpha=CONFORMAL_CONFIG.alpha,
    annotate_top=3,
    sid_labels=sid_labels,
)
plt.show()

# %% [markdown]
# ## 5. Multi-scale risk scoring & episode correlation
# Score all raw alerts over the exact test horizon and correlate escalated alerts into attack episodes via Time-Cosine graphs.

# %%
test_start = split.test_index[0]
risk_scores = score_alert_risk(snort_df, sid_p_values=conformal.sid_p_values, freq=frequency)
escalation = summarize_escalation(
    snort_df,
    risk_scores=risk_scores,
    anomalies=conformal.anomalies,
    test_start=test_start,
    risk_threshold=RISK_THRESHOLD,
)
episodes = correlate_episodes(
    snort_df,
    risk_scores=risk_scores,
    anomalies=conformal.anomalies,
    test_start=test_start,
    risk_threshold=RISK_THRESHOLD,
    time_threshold=TIME_THRESHOLD,
    theta_seconds=THETA_SECONDS,
)
plot_episodes_overview(episodes, risk_threshold=RISK_THRESHOLD, escalation_breakdown=escalation)
plt.show()

# %%
format_episodes_table(episodes, top_n=10)

# %%
summary = summarize_episodes(snort_df, episodes, test_start=test_start)
summary

# %% [markdown]
# ## 6. Key findings & SOC takeaways
# - **Active diurnal buffers on a short capture:** Expanding the validation split to `25%` (`20` hours: `11` active, `9` quiet) keeps both regime buffers above `min_regime_samples=8` while still noting transparently that small `m` relies on exponential tail extrapolation to reach `p <= 0.02`.
# - **Beating persistence on sparse exercise traffic:** With leak-free causal SID selection and a 20-hour validation horizon, `QuantileForecaster` beats naive persistence `y(t-1)` on both RMSE (`1.442` vs. `1.565`, `+7.9%` skill) and MAE (`0.510` vs. `0.556`).
# - **Red-team assault wave reconstruction:** Across `3,539` test-horizon alerts, correlation collapses the morning assault (`2009-11-11 09:38` → `12:34`) into a single primary Priority-1 episode (`480/481` P1 alerts covering `SMTP ClamAV recipient command injection`, IIS Unicode probes, and `WEB-PHP admin.php access` against the two core Blue Team servers, plus `1` early P1 probe at `09:19`), achieving **99.94% compression** (`2` episodes) and **100.0% Priority-1 recall**. Meanwhile, the steady post-exercise PIM multicast plateau (`BAD-TRAFFIC IP Proto 103 PIM`, ~122/hr after `16:00`) is quickly absorbed by the RevIN local-mean anchor after its onset, keeping analyst focus on the real attack wave.
