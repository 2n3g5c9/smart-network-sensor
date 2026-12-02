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
# Network capture from The Honeynet Project, Scan of the Month 34, a challenge led by netForensics.

# %%
from datetime import timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl

from smart_network_sensor import (
    ConformalConfig,
    QuantileTrainingConfig,
    aggregate_by_sid,
    apply_plot_style,
    compute_rmse,
    correlate_episodes,
    detect_conformal_anomalies,
    parse_sotm34,
    plot_anomalies,
    plot_conformal_pvalues,
    plot_prediction_error,
    plot_sid_timeseries,
    plot_training_history,
    predict_quantile_forecaster,
    prepare_forecast_split,
    score_alert_risk,
    select_top_sids,
    summarize_episodes,
    train_quantile_forecaster,
)

apply_plot_style()

# %%
DATA_PATH = Path("../data/sotm34")
N_SIDS = 50
LOOKBACK = 24
FORECAST_CONFIG = QuantileTrainingConfig(max_epochs=600, patience=60, seed=42)
CONFORMAL_CONFIG = ConformalConfig(alpha=0.02, regime_aware=True, combination="harmonic")

# %% [markdown]
# ## Data preparation
# Parse syslog-prefixed Snort alerts into a normalized, chronologically sorted DataFrame.

# %%
snort_df = parse_sotm34(DATA_PATH)
snort_df.head()

# %%
snort_df.describe()

# %% [markdown]
# ## Data modeling
# Build complete regular hourly count grids per SID (preserving zero-count hours) and select the top `N_SIDS` signatures.

# %%
grouped_snort_df, frequency = aggregate_by_sid(snort_df)
plot_sid_timeseries(grouped_snort_df, title="Timeseries per SID (logarithmic scale)")
plt.show()

# %%
top_snort_df, top_sids = select_top_sids(snort_df, frequency, N_SIDS)
plot_sid_timeseries(
    top_snort_df,
    title=f"TOP {len(top_sids)} of timeseries per SID (logarithmic scale)",
)
plt.show()

# %% [markdown]
# ## Probabilistic forecasting
# Split the regular grid into leak-free chronological train/validation/test horizons with `ArcsinhScaler` fit strictly on training rows, then train a channel-independent Huber-quantile forecaster.

# %%
scaler, split = prepare_forecast_split(
    top_snort_df,
    top_sids,
    lookback=LOOKBACK,
    train_ratio=0.5,
    val_ratio=0.15,
)
assert split.val_x is not None
assert split.val_y is not None
assert split.val_index is not None
(split.train_x.shape, split.val_x.shape, split.test_x.shape)

# %%
result = train_quantile_forecaster(
    split.train_x,
    split.train_y,
    val_x=split.val_x,
    val_y=split.val_y,
    config=FORECAST_CONFIG,
)
plot_training_history(result)
plt.show()

# %%
q_val = predict_quantile_forecaster(result.model, split.val_x).inverse_transform(scaler)
q_test = predict_quantile_forecaster(result.model, split.test_x).inverse_transform(scaler)

val_true = scaler.inverse_transform(split.val_y)
y_true = scaler.inverse_transform(split.test_y)

val_df = pl.concat(
    [split.val_index.alias("Date").to_frame(), pl.from_numpy(val_true, schema=top_sids)],
    how="horizontal",
)
y_df = pl.concat(
    [split.test_index.alias("Date").to_frame(), pl.from_numpy(y_true, schema=top_sids)],
    how="horizontal",
)
y_hat_df = pl.concat(
    [split.test_index.alias("Date").to_frame(), pl.from_numpy(q_test.median, schema=top_sids)],
    how="horizontal",
)

rmse = compute_rmse(y_true, q_test.median)
print(f"RMSE test (leak-free): {rmse:.3f} (stopped at epoch {result.epochs_run})")

plot_prediction_error(y_df, y_hat_df)
plt.show()

# %% [markdown]
# ## Regime-aware conformal anomaly detection
# Calibrate causal upper-tail conformal p-values on the validation horizon with diurnal regime buffers and anomaly-gated online updates.

# %%
conformal = detect_conformal_anomalies(
    y_df,
    q_test,
    frequency,
    cal_actual=val_df,
    cal_predicted=q_val,
    config=CONFORMAL_CONFIG,
)
plot_anomalies(y_df, conformal.anomalies)
plt.show()

# %%
plot_conformal_pvalues(conformal, alpha=CONFORMAL_CONFIG.alpha)
plt.show()

# %% [markdown]
# ## Multi-scale risk scoring and episode correlation
# Score all raw alerts (including rare Priority-1 rules outside the top-K forecast set) and correlate escalated alerts into attack episodes via Time-Cosine graphs.

# %%
risk_scores = score_alert_risk(snort_df, sid_p_values=conformal.sid_p_values, freq=frequency)
episodes = correlate_episodes(
    snort_df,
    risk_scores=risk_scores,
    anomalies=conformal.anomalies,
    test_start=split.test_index[0],
    time_threshold=timedelta(minutes=15),
    theta_seconds=1350.0,
)
episodes.head()

# %%
summary = summarize_episodes(snort_df, episodes, test_start=split.test_index[0])
print(f"Test-horizon raw alerts: {summary.raw_test_alerts}")
print(
    f"Correlated attack episodes: {summary.episode_count} ({summary.escalated_alerts} escalated alerts)"
)
print(f"Compression ratio: {summary.compression_ratio:.2f}%")
print(
    f"Priority-1 recall: {summary.priority1_recall:.2f}% "
    f"({summary.priority1_retained_alerts}/{summary.priority1_test_alerts})"
)
print(f"{summary.spotted_machines} spotted machines, {summary.spotted_ports} spotted ports")
print(f"Most aggressive machines: {summary.most_aggressive_machines}")
print(f"Most targeted machines: {summary.most_targeted_machines}")
