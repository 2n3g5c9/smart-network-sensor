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
# # SotM34 — Honeynet Scan of the Month 34
#
# End-to-end NIDS analysis of The Honeynet Project's **Scan of the Month 34** syslog capture (`bastion snort`, Feb-Mar 2005).
# This capture features a 9.5-day mid-capture sensor blackout (`2005-03-01` → `2005-03-11`), heavy background ICMP/worm noise, and concentrated Priority-1 web and database exploit bursts.
#
# | At a glance | Outcome |
# | :--- | :--- |
# | **Capture scope** | 47,848 raw alerts · 77 unique SIDs · 34d 11h hourly grid (226h sensor blackout) |
# | **Forecasting skill** | `QuantileForecaster` cuts test RMSE by **19.5%** vs. persistence `y(t-1)` (`5.690` vs. `7.065`) |
# | **SOC compression** | **19,774** test alerts → **260** episodes (**98.69%** reduction) with **100.00% Priority-1 recall** (3,532 / 3,532) |
# | **Standout incidents** | WebDAV/HTTP exploit sweeps (`2005-03-24`), 2,229-alert MySQL bot scan (`2005-03-26`), CodeRed v2 / `cmd.exe` attacks |
#
# **Pipeline:** `1. Profile` → `2. Causal Split` → `3. Quantile Forecast` → `4. Conformal Detection` → `5. Risk & Episodes` → `6. SOC Takeaways`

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

# Tip: run "%matplotlib widget" in a notebook cell for interactive pan/zoom via ipympl.
reporting.configure_notebook_display()
plotting.apply_plot_style()

# %%
# Shared preset (override any knob locally via dataclasses.replace(SPEC, ...))
SPEC = benchmarks.CAPTURE_PRESETS["sotm34"]
reporting.render_table(
    benchmarks.summarize_capture_config(SPEC),
    title=f"{SPEC.name} Pipeline Configuration",
    subtitle="Single-source hyperparameters shared with Benchmark_and_Modern_Formats",
    key_column="Parameter",
    wrap_columns={"Setting"},
)

# %% [markdown]
# ## 1. Data preparation & capture profile
# Parse syslog-prefixed Snort alerts into a normalized, chronologically sorted DataFrame and inspect capture completeness, priority mix, and dominant rules.
#
# ### Raw alert sample

# %%
snort_df = parsers.parse_sotm34(parsers.resolve_data_path(SPEC.data_rel))
reporting.render_table(
    snort_df.head(5),
    title="Sample Parsed Alerts",
    subtitle="First 5 chronologically sorted records normalized to ALERT_COLUMNS",
    badge_columns={"Priority": reporting.PRIORITY_BADGE_STYLES},
    formats={"Priority": reporting.format_priority_badge},
    wrap_columns={"Description"},
)

# %% [markdown]
# ### Capture profile

# %%
grouped_snort_df, frequency = timeseries.aggregate_by_sid(snort_df)
sid_labels = reporting.build_sid_labels(snort_df)
ylabel = "Alerts / hour" if frequency == "h" else "Alerts / day"

reporting.render_table(
    reporting.summarize_capture(snort_df, grouped_snort_df, frequency),
    title="Capture Completeness & Priority Mix",
    subtitle="Regular hourly aggregation grid exposing the 226-hour mid-capture blackout",
    key_column="Metric",
    wrap_columns={"Value"},
)

# %% [markdown]
# ### Dominant signatures

# %%
reporting.render_table(
    reporting.top_sids_table(snort_df, top_n=10),
    title="Top 10 Signatures by Alert Volume",
    subtitle="High-volume ICMP and MS-SQL worm chatter coexist with concentrated Priority-1 bursts",
    badge_columns={"Priority": reporting.PRIORITY_BADGE_STYLES},
    formats={"Priority": reporting.format_priority_badge, "Share (%)": "{:.2f}%"},
    wrap_columns={"Description"},
)

# %% [markdown]
# ## 2. Leak-free signature selection & chronological split
# Rank the top `n_sids` signatures strictly inside the chronological training horizon (preventing test-period bursts from leaking into feature selection), build a regular hourly grid, and fit `ArcsinhScaler` on training rows only.
#
# ### Chronological split summary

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
    ("Val", split.val_index[0]) if split.val_index is not None else ("Val", split.test_index[0]),
    ("Test", split.test_index[0]),
]
reporting.render_table(
    reporting.summarize_split(top_snort_df, split, snort_df, lookback=SPEC.lookback),
    title=f"Chronological Split Summary ({len(top_sids)} Causal SIDs)",
    subtitle=f"Lookback window = {SPEC.lookback}h · ArcsinhScaler fitted strictly on Train rows",
    key_column="Split",
    formats={"Alert Share (%)": "{:.1f}%"},
)

# %% [markdown]
# ### Top causal signatures over time
# Notice that `SID 2003`, `SID 2004`, and `SID 2050` fire on identical MS-SQL worm packet counts (4,437 alerts each), so their curves intentionally trace the same path underneath `SID 2050`.

# %%
plotting.plot_sid_timeseries(
    top_snort_df,
    title=f"Top {len(top_sids)} Causal SIDs Over Time ({SPEC.name})",
    ylabel=ylabel,
    highlight_top=5,
    sid_labels=sid_labels,
    split_dates=split_dates,
    outage_spans=SPEC.outage_spans,
)
plt.show()

# %% [markdown]
# ## 3. Probabilistic quantile forecasting & baselines
# Train the channel-independent Huber-quantile forecaster (`q50`, `q90`, `q99`) with RevIN local-mean anchoring.
# Because 56% of SotM34's training windows sit inside the 9.5-day zero-count blackout while validation/test have zero blackout hours, validation loss plateaus early and early stopping restores the lowest-validation-loss checkpoint.
#
# ### Training convergence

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
# ### Point accuracy vs. baselines

# %%
eval_res = reporting.evaluate_quantile_split(train_res.model, split, scaler, top_sids)
reporting.render_table(
    eval_res.baselines,
    title="Test-Horizon Forecast Accuracy vs. Baselines",
    subtitle="Lower RMSE / MAE is better · Positive skill beats naive persistence y(t-1)",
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
# ### Quantile fan diagnostics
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
# ### Calibration health & regime occupancy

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
# ### Sensor-wide anomaly timeline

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
# ### Calibrated p-value trajectory

# %%
plotting.plot_conformal_pvalues(
    conformal_res,
    alpha=SPEC.alpha,
    annotate_top=3,
    sid_labels=sid_labels,
)
plt.show()

# %% [markdown]
# ## 5. Multi-scale risk scoring & episode correlation
# Score all raw alerts (including rare Priority-1 rules outside the top-50 volume set via mandatory Priority-1 retention), audit which triggers drive escalation, and correlate escalated alerts into attack episodes via Time-Cosine graphs.
#
# ### Episode timeline & escalation triggers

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
    subtitle="Ranked by peak alert risk · Full descriptions wrap cleanly without truncation",
    badge_columns={"Min Priority": reporting.PRIORITY_BADGE_STYLES},
    formats={"Max Risk": "{:.3f}", "Min Priority": reporting.format_priority_badge},
    wrap_columns={"Top Descriptions"},
)

# %% [markdown]
# ### Test-horizon SOC scorecard

# %%
summary = correlation.summarize_episodes(snort_df, episodes, test_start=test_start)
summary

# %% [markdown]
# ## 6. Key findings & SOC takeaways
# - **Sensor outage awareness:** Over half of the training horizon (`2005-03-01` → `2005-03-11`) is a complete logging blackout. Marking the restored best epoch makes the early validation optimum immediately transparent instead of looking like training failure.
# - **Forecasting & calibration:** The causal `QuantileForecaster` cuts test RMSE by **19.5%** relative to persistence `y(t-1)` and beats all constant baselines. Raw `q99` slightly under-covers due to heavy-tailed burst regimes, which conformal calibration corrects online using balanced daytime/nighttime buffers (`60` active / `61` quiet hours).
# - **Actionable SOC triage:** Raising `risk_threshold` to `0.65` with BH-FDR conformal gating eliminates hundreds of Priority-3 ICMP singleton episodes while retaining **100.0% of Priority-1 alerts**—surfacing clear multi-step incidents including WebDAV/HTTP exploit sweeps (`2005-03-24`), a 2,229-alert MySQL bot scan (`2005-03-26`), MS-SQL worm propagation (`2005-03-29`), and CodeRed v2 / `cmd.exe` web attacks (`2005-03-25`).
