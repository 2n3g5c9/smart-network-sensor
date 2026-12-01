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
# # USMA CDX Network (NSA capture)
# Network capture made by the NSA for the United States Military Academy Cyber Defense training center.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from smart_network_sensor import (
    TrainingConfig,
    aggregate_by_sid,
    aggregate_meta_alerts,
    apply_plot_style,
    compute_rmse,
    detect_anomalies,
    parse_usma_cdx,
    plot_anomalies,
    plot_prediction_error,
    plot_sid_timeseries,
    plot_training_history,
    predict_forecaster,
    prepare_lstm_split,
    select_top_sids,
    summarize_meta_alerts,
    train_forecaster,
)

apply_plot_style()

# %%
DATA_PATH = Path("../data/data_capture_from_NSA")
N_SIDS = 100
CONFIG = TrainingConfig(max_epochs=2000, neurons=50, patience=100, seed=42)

# %% [markdown]
# ## Data preparation
# Reassemble multi-line Snort full-alert blocks into a normalized DataFrame.

# %%
snort_df = parse_usma_cdx(DATA_PATH)
snort_df.head()

# %%
snort_df.describe(include="all")

# %% [markdown]
# ## Data modeling
# Aggregate alert counts per SID over time and focus on the top-`N_SIDS` signatures.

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
# ## Prediction
# Forecast aggregated per-SID alert flows using a PyTorch LSTM neural network with early stopping.

# %%
scaler, split = prepare_lstm_split(top_snort_df, top_sids)
(split.train_x.shape, split.train_y.shape, split.test_x.shape, split.test_y.shape)

# %%
result = train_forecaster(split.train_x, split.train_y, config=CONFIG)
plot_training_history(result)
plt.show()

# %%
yhat = predict_forecaster(result.model, split.test_x)
inv_yhat = scaler.inverse_transform(yhat)
inv_y = scaler.inverse_transform(split.test_y)

rmse = compute_rmse(inv_y, inv_yhat)
print(f"RMSE test: {rmse:.3f} (stopped at epoch {result.epochs_run})")

y_hat_df = pd.DataFrame(inv_yhat, columns=pd.Index(top_sids), index=split.test_index)
y_df = pd.DataFrame(inv_y, columns=pd.Index(top_sids), index=split.test_index)
plot_prediction_error(y_df, y_hat_df)
plt.show()

# %% [markdown]
# ## Anomaly detection

# %%
anomalies = detect_anomalies(y_df, y_hat_df, frequency)
plot_anomalies(y_df, anomalies)
plt.show()

# %% [markdown]
# ## Meta-alerting on anomalies
# Aggregate raw alerts falling within detected anomaly windows into deduplicated meta-alerts.

# %%
meta_alerts = aggregate_meta_alerts(snort_df, anomalies)
meta_alerts.head()

# %%
summary = summarize_meta_alerts(snort_df, meta_alerts)
print(f"Number of alerts without AI: {summary.raw_test_alerts}")
print(f"Number of alerts with AI: {summary.meta_alert_count}")
print(f"Compression ratio: {summary.compression_ratio:.2f}%")
print(f"{summary.spotted_machines} spotted machines, {summary.spotted_ports} spotted ports")
print(f"Most aggressive machines: {summary.most_aggressive_machines}")
print(f"Most targeted machines: {summary.most_targeted_machines}")
