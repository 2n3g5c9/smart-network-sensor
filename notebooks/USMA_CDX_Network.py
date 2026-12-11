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
# # USMA CDX Network
#
# NSA Snort full-alert capture from the **USMA Cyber Defense Exercise (CDX)** (25,742 multi-line alerts over 93 hours, 644 unique SIDs).
# Because the capture is under four days long, we use a 25% validation split (~20 hours) so both daytime (`08-19h`) and nighttime (`20-07h`) conformal buffers have enough samples.

# %% jupyter={"source_hidden": true}
import matplotlib.pyplot as plt

from smart_network_sensor import (
    benchmarks,
    conformal,
    correlation,
    model,
    parsers,
    plotting,
    reporting,
    timeseries,
)

plotting.apply_plot_style()

# %%
SPEC = benchmarks.CAPTURE_PRESETS["usma_cdx"]
reporting.render_table(
    benchmarks.summarize_capture_config(SPEC),
    title=f"{SPEC.name} Configuration",
    key_column="Parameter",
    wrap_columns={"Setting"},
)

# %% [markdown]
# ## 1. Data preparation
# Parse the multi-line Snort full-alert blocks and inspect the timeline, overnight pause, and top rules.
#
# ### Sample parsed alerts

# %%
snort_df = parsers.parse_usma_cdx(parsers.resolve_data_path(SPEC.data_rel))
reporting.render_table(
    snort_df.head(5),
    title="Sample Parsed Alerts",
    badge_columns={"Priority": reporting.PRIORITY_BADGE_STYLES},
    formats={"Priority": reporting.format_priority_badge},
    wrap_columns={"Description"},
)

# %% [markdown]
# ### Capture overview

# %%
grouped_snort_df, frequency = timeseries.aggregate_by_sid(snort_df)
sid_labels = reporting.build_sid_labels(snort_df)
ylabel = "Alerts / hour" if frequency == "h" else "Alerts / day"

reporting.render_table(
    reporting.summarize_capture(snort_df, grouped_snort_df, frequency),
    title="Capture Overview",
    key_column="Metric",
    wrap_columns={"Value"},
)

# %% [markdown]
# ### Top signatures

# %%
reporting.render_table(
    reporting.top_sids_table(snort_df, top_n=10),
    title="Top 10 Signatures by Volume",
    badge_columns={"Priority": reporting.PRIORITY_BADGE_STYLES},
    formats={"Priority": reporting.format_priority_badge, "Share (%)": "{:.2f}%"},
    wrap_columns={"Description"},
)

# %% [markdown]
# ## 2. Signature selection and train/val/test split
# Rank the top `n_sids` signatures on the training split, build the hourly grid, and fit `ArcsinhScaler` on training rows.
#
# ### Split summary

# %%
top_snort_df, top_sids = timeseries.select_top_sids(
    snort_df,
    frequency,
    SPEC.n_sids,
    train_ratio=SPEC.train_ratio,
    val_ratio=SPEC.val_ratio,
    lookback=SPEC.lookback,
)
scaler, split = timeseries.prepare_forecast_split(
    top_snort_df,
    top_sids,
    lookback=SPEC.lookback,
    train_ratio=SPEC.train_ratio,
    val_ratio=SPEC.val_ratio,
)
split_dates = [
    *([("Val", split.val_index[0])] if split.val_index is not None else []),
    ("Test", split.test_index[0]),
]
reporting.render_table(
    reporting.summarize_split(top_snort_df, split, snort_df, lookback=SPEC.lookback),
    title=f"Train / Validation / Test Split ({len(top_sids)} SIDs)",
    subtitle=f"Lookback = {SPEC.lookback}h (25% validation keeps both day/night buffers populated)",
    key_column="Split",
    formats={"Alert Share (%)": "{:.1f}%"},
)

# %% [markdown]
# ### Top signatures over time

# %%
plotting.plot_sid_timeseries(
    top_snort_df,
    title=f"Top {len(top_sids)} Signatures Over Time ({SPEC.name})",
    ylabel=ylabel,
    highlight_top=5,
    sid_labels=sid_labels,
    split_dates=split_dates,
    outage_spans=SPEC.outage_spans,
)
plt.show()

# %% [markdown]
# ## 3. Quantile forecasting and baselines
# Train `QuantileForecaster` on the 12-hour window and compare test RMSE against persistence and constant baselines.
#
# ### Training loss

# %%
train_res = model.train_quantile_forecaster(
    split.train_x,
    split.train_y,
    val_x=split.val_x,
    val_y=split.val_y,
    config=SPEC.forecast_config,
)
plotting.plot_training_history(train_res, mark_best=True)
plt.show()

# %% [markdown]
# ### Forecast accuracy vs. baselines

# %%
eval_res = reporting.evaluate_quantile_split(train_res.model, split, scaler, top_sids)
reporting.render_table(
    eval_res.baselines,
    title="Test Forecast Accuracy vs. Baselines",
    subtitle="Lower RMSE / MAE is better; positive skill beats persistence y(t-1)",
    highlight_rows=[0],
    formats={
        "RMSE": "{:.3f}",
        "MAE": "{:.3f}",
        "Skill vs. Persistence (%)": "{:+.1f}%",
    },
)

# %% [markdown]
# ### Tail coverage calibration
# As with SotM34, sparse hourly buckets cause `q50` empirical coverage to exceed 50% when zeros match; `q90` and `q99` track upper-tail bursts accurately (`99.76%` at `q99`).

# %%
reporting.render_table(
    eval_res.quantile_calibration,
    title="Empirical Quantile Coverage on Test Horizon",
    subtitle="Upper-tail intervals cover the 09:00 red-team spike after onset",
    formats={
        "Nominal (%)": "{:.1f}%",
        "Empirical (%)": "{:.2f}%",
        "Gap (pp)": "{:+.2f}",
        "Pinball Loss": "{:.4f}",
    },
)

# %% [markdown]
# ### Quantile fan plots

# %%
plotting.plot_quantile_fan(
    eval_res.test_actual,
    eval_res.test_forecast,
    top_k=4,
    sid_labels=sid_labels,
    ylabel=ylabel,
)
plt.show()

# %% [markdown]
# ## 4. Regime-aware conformal anomaly detection
# Calibrate causal upper-tail conformal p-values across both active daytime (`11` hours) and quiet nighttime (`9` hours) validation buffers, with anomaly-gated online updates and BH-FDR multiplicity control.
#
# ### Conformal summary

# %%
conformal_res = conformal.detect_conformal_anomalies(
    eval_res.test_actual,
    eval_res.test_forecast,
    frequency,
    cal_actual=eval_res.val_actual,
    cal_predicted=eval_res.val_forecast,
    config=SPEC.conformal_config,
)
reporting.render_table(
    reporting.summarize_conformal(
        conformal_res,
        config=SPEC.conformal_config,
        freq=frequency,
        cal_dates=split.val_index,
        alerts=snort_df,
    ),
    title="Conformal Calibration & Detection Summary",
    subtitle="Both diurnal buffers exceed min_regime_samples=8 on the 20-hour validation horizon",
    key_column="Metric",
    wrap_columns={"Value"},
)

# %% [markdown]
# ### Anomaly timeline

# %%
plotting.plot_anomalies(
    eval_res.test_actual,
    conformal_res.anomalies,
    global_p_values=conformal_res.global_p_values,
    alpha=SPEC.alpha,
    freq=frequency,
    log_scale=True,
    highlight_top=5,
    sid_labels=sid_labels,
    ylabel=ylabel,
)
plt.show()

# %% [markdown]
# ### Conformal p-values and CUSUM

# %%
plotting.plot_conformal_pvalues(
    conformal_res,
    alpha=SPEC.alpha,
    annotate_top=3,
    sid_labels=sid_labels,
)
plt.show()

# %% [markdown]
# ## 5. Risk scoring and episode correlation
# Score all raw alerts over the exact test horizon and correlate escalated alerts into attack episodes via Time-Cosine graphs.
#
# ### Episodes and escalation breakdown
# Across the 25-hour test horizon, the 3-hour morning assault wave (`09:38 → 12:34`) separates from the earlier single-alert probe at `09:19`.

# %%
test_start = split.test_index[0]
risk_scores = correlation.score_alert_risk(
    snort_df,
    sid_p_values=conformal_res.sid_p_values,
    freq=frequency,
)
escalation = reporting.summarize_escalation(
    snort_df,
    risk_scores=risk_scores,
    anomalies=conformal_res.anomalies,
    test_start=test_start,
    risk_threshold=SPEC.risk_threshold,
)
episodes = correlation.correlate_episodes(
    snort_df,
    risk_scores=risk_scores,
    anomalies=conformal_res.anomalies,
    test_start=test_start,
    risk_threshold=SPEC.risk_threshold,
    time_threshold=SPEC.time_threshold,
    theta_seconds=SPEC.theta_seconds,
)
plotting.plot_episodes_overview(
    episodes,
    risk_threshold=SPEC.risk_threshold,
    escalation_breakdown=escalation,
    test_window=(split.test_index[0], split.test_index[-1]),
)
plt.show()

# %% [markdown]
# ### Priority-ranked attack episodes

# %%
reporting.render_table(
    reporting.format_episodes_table(episodes, top_n=10),
    title="Correlated Attack Episodes",
    subtitle="All 481 Priority-1 test alerts collapse into 2 separate incidents",
    badge_columns={"Min Priority": reporting.PRIORITY_BADGE_STYLES},
    formats={"Max Risk": "{:.3f}", "Min Priority": reporting.format_priority_badge},
    wrap_columns={"Top Descriptions"},
)

# %% [markdown]
# ### Episode summary

# %%
summary = correlation.summarize_episodes(snort_df, episodes, test_start=test_start)
summary

# %% [markdown]
# ## 6. Notes
# - Using a `25%` validation split (`20` hours: `11` daytime, `9` nighttime) keeps both regime buffers above `min_regime_samples=8`, though small `m` still relies on exponential tail extrapolation to reach `p <= 0.02`.
# - With train-only SID selection and a 20-hour validation split, `QuantileForecaster` beats persistence `y(t-1)` on both RMSE (`1.442` vs. `1.565`, `+7.9%` skill) and MAE (`0.510` vs. `0.556`).
# - Across `3,539` test alerts, correlation groups the morning activity (`2009-11-11 09:38` to `12:34`) into 1 main Priority-1 episode (`480/481` P1 alerts across ClamAV SMTP, IIS Unicode probes, and `WEB-PHP admin.php` against the two Blue Team servers, plus 1 early probe at `09:19`), giving `99.94%` compression (`2` episodes) and `100%` Priority-1 recall. The steady PIM multicast traffic after `16:00` (~122/hr) is absorbed by the per-window mean centering after onset.
