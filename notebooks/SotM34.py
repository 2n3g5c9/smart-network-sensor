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
# # SotM34
#
# Network capture from The Honeynet Project's **Scan of the Month 34** (`bastion snort`, Feb-Mar 2005).
# It contains 47,848 alerts across 77 SIDs over 34.5 days, including a 9.5-day sensor outage (`2005-03-01` to `2005-03-11`), background ICMP/MS-SQL worm noise, and Priority-1 web and database exploit bursts.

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
SPEC = benchmarks.CAPTURE_PRESETS["sotm34"]
reporting.render_table(
    benchmarks.summarize_capture_config(SPEC),
    title=f"{SPEC.name} Configuration",
    key_column="Parameter",
    wrap_columns={"Setting"},
)

# %% [markdown]
# ## 1. Data preparation
# Parse the syslog-prefixed Snort alerts and check the capture span, outage gap, priority counts, and top signatures.
#
# ### Sample parsed alerts

# %%
snort_df = parsers.parse_sotm34(parsers.resolve_data_path(SPEC.data_rel))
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
# Pick the top `n_sids` signatures using only the training split (so test-period spikes do not bias selection), build a regular hourly grid, and fit `ArcsinhScaler` on active training rows.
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
    subtitle=f"Lookback = {SPEC.lookback}h",
    key_column="Split",
    formats={"Alert Share (%)": "{:.1f}%"},
)

# %% [markdown]
# ### Top signatures over time
# `SID 2003`, `SID 2004`, and `SID 2050` fire on the exact same MS-SQL worm packets (4,437 alerts each), so their lines overlap under `SID 2050`.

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
# Train the channel-independent Huber-quantile forecaster (`q50`, `q90`, `q99`) with RevIN local-mean anchoring.
# Because 56% of SotM34's training windows sit inside the 9.5-day zero-count blackout while validation/test have zero blackout hours, validation loss plateaus early and early stopping restores the lowest-validation-loss checkpoint.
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
# Sparse hourly counts are zero-inflated, so empirical `q50` coverage (`88.95%`) naturally sits well above `50%` when both actual and predicted medians are zero. Focus on `q90` and `q99` for upper-tail burst readiness.

# %%
reporting.render_table(
    eval_res.quantile_calibration,
    title="Empirical Quantile Coverage on Test Horizon",
    subtitle="Raw q99 slightly under-covers heavy-tailed bursts; conformal calibration corrects this online",
    formats={
        "Nominal (%)": "{:.1f}%",
        "Empirical (%)": "{:.2f}%",
        "Gap (pp)": "{:+.2f}",
        "Pinball Loss": "{:.4f}",
    },
)

# %% [markdown]
# ### Quantile fan plots
# Bursty signatures whose spikes dwarf `q99` automatically switch to a `symlog` vertical axis so both baseline prediction bands and extreme surges stay legible.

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
# Calibrate causal upper-tail conformal p-values on the validation horizon (`60` active daytime hours, `61` quiet nighttime hours) with anomaly-gated online updates and Benjamini-Hochberg (BH-FDR) multiplicity control across the 50 monitored SIDs.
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
    subtitle="Balanced daytime / nighttime calibration buffers with BH-FDR control",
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
# Score all raw alerts (including rare Priority-1 rules outside the top-50 volume set via mandatory Priority-1 retention), audit which triggers drive escalation, and correlate escalated alerts into attack episodes via Time-Cosine graphs.
#
# ### Episodes and escalation breakdown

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
    title="Top 10 Correlated Attack Episodes",
    subtitle="Ranked by peak alert risk",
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
# - Over half of the training split (`2005-03-01` to `2005-03-11`) is a sensor outage; early stopping keeps the lowest-validation-loss checkpoint before training overfits to zero-count windows.
# - `QuantileForecaster` lowers test RMSE by `19.5%` relative to persistence `y(t-1)` and beats constant baselines. Raw `q99` slightly under-covers during heavy bursts, which online conformal calibration adjusts using daytime/nighttime buffers (`60` active / `61` quiet hours).
# - Setting `risk_threshold=0.65` with BH-FDR conformal gating filters out hundreds of Priority-3 ICMP singletons while keeping `100%` of Priority-1 alerts, grouping the WebDAV/HTTP sweeps (`2005-03-24`), MySQL scan (`2005-03-26`), MS-SQL worm traffic (`2005-03-29`), and CodeRed v2 / `cmd.exe` alerts (`2005-03-25`).
