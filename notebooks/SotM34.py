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
# # SotM34
#
# Network capture from The Honeynet Project's **Scan of the Month 34** (`bastion snort`, Feb-Mar 2005).
# It contains 47,848 alerts across 77 SIDs over 34.5 days, including a 9.5-day sensor outage (`2005-03-01` to `2005-03-11`), background ICMP/MS-SQL worm noise, and Priority-1 web and database exploit bursts.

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
    parse_sotm34,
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
# Centralized pipeline configuration (all capture-specific knobs in one place)
DATA_PATH = resolve_data_path("data/sotm34")
N_SIDS = 50  # Top-50 training signatures cover ~99% of volume across 77 total SIDs
LOOKBACK = 24  # 24-hour diurnal context window on hourly buckets
TRAIN_RATIO = 0.50
VAL_RATIO = 0.15

FORECAST_CONFIG = QuantileTrainingConfig(max_epochs=600, patience=60, seed=42)
# BH-FDR controls false discoveries across 50 concurrent SIDs while preserving strong surges
CONFORMAL_CONFIG = ConformalConfig(
    alpha=0.02,
    regime_aware=True,
    combination="harmonic",
    fdr_control="bh",
)

# Raise risk_threshold above SotM34's noisy median (~0.52) to filter ICMP singleton chatter
# while retaining 100% of Priority-1 alerts via priority1_floor=0.0.
RISK_THRESHOLD = 0.65
TIME_THRESHOLD = timedelta(minutes=15)
THETA_SECONDS = 1350.0

# %% [markdown]
# ## 1. Data preparation
# Parse the syslog-prefixed Snort alerts and check the capture span, outage gap, priority counts, and top signatures.

# %%
snort_df = parse_sotm34(DATA_PATH)
snort_df.head()

# %%
grouped_snort_df, frequency = aggregate_by_sid(snort_df)
sid_labels = build_sid_labels(snort_df)
ylabel = "Alerts / hour" if frequency == "h" else "Alerts / day"

summarize_capture(snort_df, grouped_snort_df, frequency)

# %%
top_sids_table(snort_df, top_n=10)

# %% [markdown]
# ## 2. Signature selection and train/val/test split
# Pick the top `N_SIDS` signatures using only the training split (so test-period spikes do not bias selection), build a regular hourly grid, and fit `ArcsinhScaler` on training rows.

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
    outage_spans=[(datetime(2005, 3, 2, 0), datetime(2005, 3, 11, 10), "9.5d sensor blackout")],
)
plt.show()

# %% [markdown]
# ## 3. Quantile forecasting and baselines
# Train the channel-independent Huber-quantile forecaster (`q50`, `q90`, `q99`).
# Because 56% of SotM34's training windows sit inside the 9.5-day zero-count blackout while validation/test have zero blackout hours, validation loss plateaus early and early stopping restores the lowest-validation-loss checkpoint.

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
# Calibrate causal upper-tail conformal p-values on the validation horizon (`60` active daytime hours, `61` quiet nighttime hours) with anomaly-gated online updates and Benjamini-Hochberg FDR control across the 50 monitored SIDs.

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
# ## 5. Risk scoring and episode correlation
# Score all raw alerts (including rare Priority-1 rules outside the top-50 volume set), inspect which triggers drive escalation, and correlate escalated alerts into attack episodes via Time-Cosine graphs.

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
# ## 6. Notes
# - Over half of the training split (`2005-03-01` to `2005-03-11`) is a sensor outage. Marking the restored best epoch shows why validation loss stops improving early.
# - `QuantileForecaster` lowers test RMSE by ~19% relative to persistence `y(t-1)` and beats constant baselines. Raw `q99` slightly under-covers during heavy bursts, which online conformal calibration adjusts using daytime/nighttime buffers (`60` active / `61` quiet hours).
# - Setting `RISK_THRESHOLD=0.65` with BH-FDR conformal gating filters out hundreds of Priority-3 ICMP singletons while keeping `100%` of Priority-1 alerts, grouping the WebDAV/HTTP sweeps (`2005-03-24`), MySQL scan (`2005-03-26`), MS-SQL worm traffic (`2005-03-29`), and CodeRed v2 / `cmd.exe` alerts (`2005-03-25`).
