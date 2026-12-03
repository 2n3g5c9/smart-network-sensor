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
# # Threatglass — Year-Long Malware & Exploit-Kit Capture
#
# End-to-end NIDS analysis of the **Threatglass** fast-alert capture (`469,010` alerts across all `366` days of a leap year, `1,299` unique SIDs).
# Unlike enterprise SOC telemetry where benign traffic dominates, Threatglass originates from active malware/drive-by detonation runs: **over 61% of alerts are Priority-1**, alongside high-volume ambient UPnP/DNS/web-bug signatures (`SID 2925`, `SID 1917`).

# %%
from datetime import timedelta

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
    parse_threatglass,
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
DATA_PATH = resolve_data_path("data/threatglass_samples")
N_SIDS = (
    100  # Top-100 training signatures on daily counts; rare P1 rules stay in Lane B risk scoring
)
LOOKBACK = 14  # Two-week context window on daily buckets
TRAIN_RATIO = 0.50
VAL_RATIO = 0.15

FORECAST_CONFIG = QuantileTrainingConfig(max_epochs=600, patience=60, seed=42)
# Daily buckets have no intraday cycle (regime_aware=False); BH-FDR prevents 100-SID multiplicity inflation
CONFORMAL_CONFIG = ConformalConfig(
    alpha=0.02,
    regime_aware=False,
    combination="harmonic",
    fdr_control="bh",
)

# Threatglass is malware-dense (test risk median ~0.76); raising risk_threshold to 0.70 suppresses
# ~20k lower-priority ambient triggers while retaining 100% of Priority-1 exploit alerts.
RISK_THRESHOLD = 0.70
TIME_THRESHOLD = timedelta(hours=6)
THETA_SECONDS = 32400.0

# %% [markdown]
# ## 1. Data preparation & capture profile
# Parse fast-alert Snort logs into a normalized DataFrame and inspect the full-year coverage, priority skew, and highest-volume signatures.

# %%
snort_df = parse_threatglass(DATA_PATH)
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
# Rank the top `N_SIDS` signatures strictly inside the training period (avoiding test-horizon selection leakage across late-year campaigns), build the 366-day regular grid, and fit `ArcsinhScaler` on training rows only.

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
    title=f"Top {len(top_sids)} causal SIDs (daily counts, log scale)",
    ylabel=ylabel,
    highlight_top=5,
    sid_labels=sid_labels,
    split_dates=split_dates,
)
plt.show()

# %% [markdown]
# ## 3. Probabilistic quantile forecasting & baselines
# Train the channel-independent Huber-quantile forecaster on the 14-day rolling window, compare point accuracy against naive baselines, and inspect empirical coverage across `q50`, `q90`, and `q99`.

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
# ## 4. Online conformal anomaly detection
# Calibrate causal upper-tail conformal p-values on the 53-day validation horizon with anomaly-gated online updates and Benjamini-Hochberg FDR control across the 100 daily channels.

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
# Score all raw alerts (retaining all sparse Priority-1 exploit signatures outside the top-100 volume set), audit escalation triggers, and correlate related detonations into attack episodes via Time-Cosine graphs.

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
# - **Probabilistic calibration:** Causal top-100 selection cuts test RMSE by **~20% vs. persistence** (`11.37` vs. `14.13`) while achieving near-exact tail coverage (`q99` empirical `98.98%` vs. `99.0%` nominal, `-0.02 pp` gap).
# - **Multiple-testing control:** Applying BH-FDR across the 100 daily channels eliminates the wall of false-positive red shading (cutting flagged SIDs from `62` under unadjusted `alpha=0.02` down to the sharpest burst signatures such as `.xxx` policy spikes, Zbot covert DNS C2, and `.tk` lookups).
# - **Malware-heavy corpus dynamics:** Because `54.6%` of Threatglass test alerts (`65,828`) are Priority-1 exploit/trojan signatures (Blackhole, RedKit/Sakura exploit kits, Anunak APT DNS), mandatory P1 retention dominates escalation. Note also that shared infrastructure IPs such as public DNS (`4.2.2.3`) and UPnP multicast (`239.255.255.250`) act as graph hubs across sandbox runs; in a production SOC, allow-listing known resolver/multicast endpoints before correlation prevents unrelated hosts from chaining via shared DNS traffic.
