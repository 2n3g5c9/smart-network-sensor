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
# # USMA CDX Network: NSA Cyber Defense Exercise Capture
#
# End-to-end NIDS analysis of the NSA capture from the **United States Military Academy Cyber Defense Exercise (CDX)** (`25,742` multi-line Snort full alerts across `93` hours, `644` unique SIDs).
# Because the exercise lasts under four days (`93` hourly buckets), choosing a validation split wide enough to populate both daytime (`08-19h`) and nighttime (`20-07h`) conformal buffers is essential.
#
# | At a glance | Outcome |
# | :--- | :--- |
# | **Capture scope** | 25,742 raw alerts · 644 unique SIDs · 93 hourly buckets (14h overnight exercise pause) |
# | **Forecasting skill** | `QuantileForecaster` beats persistence by **+7.9%** RMSE (`1.442` vs. `1.565`) and legacy LSTM by **+69.3%** |
# | **SOC compression** | **3,539** test alerts → **2** episodes (**99.94%** reduction) with **100.00% Priority-1 recall** (481 / 481) |
# | **Standout incident** | Morning red-team assault (`09:38 → 12:34`): ClamAV SMTP injection, IIS Unicode probes, and `admin.php` sweeps |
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
SPEC = benchmarks.CAPTURE_PRESETS["usma_cdx"]
reporting.render_table(
    benchmarks.summarize_capture_config(SPEC),
    title=f"{SPEC.name} Pipeline Configuration",
    subtitle="Single-source hyperparameters shared with Benchmark_and_Modern_Formats",
    key_column="Parameter",
    wrap_columns={"Setting"},
)

# %% [markdown]
# ## 1. Data preparation & capture profile
# Reassemble multi-line Snort full-alert blocks into a normalized DataFrame and inspect the exercise timeline, quiet overnight intervals, and dominant rules.
#
# ### Raw alert sample

# %%
snort_df = parsers.parse_usma_cdx(parsers.resolve_data_path(SPEC.data_rel))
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
    subtitle="Compact 4-day exercise timeline including the 14-hour overnight pause",
    key_column="Metric",
    wrap_columns={"Value"},
)

# %% [markdown]
# ### Dominant signatures

# %%
reporting.render_table(
    reporting.top_sids_table(snort_df, top_n=10),
    title="Top 10 Signatures by Alert Volume",
    subtitle="Red-team HTTP / SMTP exploits mixed with steady multicast and protocol chatter",
    badge_columns={"Priority": reporting.PRIORITY_BADGE_STYLES},
    formats={"Priority": reporting.format_priority_badge, "Share (%)": "{:.2f}%"},
    wrap_columns={"Description"},
)

# %% [markdown]
# ## 2. Leak-free signature selection & chronological split
# Select the top `n_sids` signatures strictly inside the training horizon, preserve quiet hours on a regular hourly grid, and fit `ArcsinhScaler` on training rows only.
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
    subtitle=f"Lookback window = {SPEC.lookback}h · 25% validation keeps both diurnal buffers active",
    key_column="Split",
    formats={"Alert Share (%)": "{:.1f}%"},
)

# %% [markdown]
# ### Top causal signatures over time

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
# Train the channel-independent Huber-quantile forecaster with RevIN local-mean anchoring, verify convergence with best-epoch tracking, and benchmark against naive persistence and constant baselines.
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
# As with SotM34, sparse hourly buckets cause `q50` empirical coverage to exceed 50% when zeros match; `q90` and `q99` track upper-tail bursts accurately (`99.76%` at `q99`).

# %%
reporting.render_table(
    eval_res.quantile_calibration,
    title="Empirical Quantile Coverage on Test Horizon",
    subtitle="Upper-tail intervals cover the sudden 09:00 red-team spike cleanly after onset",
    formats={
        "Nominal (%)": "{:.1f}%",
        "Empirical (%)": "{:.2f}%",
        "Gap (pp)": "{:+.2f}",
        "Pinball Loss": "{:.4f}",
    },
)

# %% [markdown]
# ### Quantile fan diagnostics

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
    subtitle="Both diurnal buffers exceed min_regime_samples=8 on the 20-hour validation horizon",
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
# Score all raw alerts over the exact test horizon and correlate escalated alerts into attack episodes via Time-Cosine graphs.
#
# ### Episode timeline & escalation triggers
# Horizontal bars behind each bubble show episode duration across the full 25-hour test horizon, making the 3-hour morning assault wave (`09:38 → 12:34`) visually distinct from the single-alert `09:19` probe.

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
    subtitle="All 481 Priority-1 test alerts collapse into 2 cleanly separated incidents",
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
# - **Active diurnal buffers on a short capture:** Expanding the validation split to `25%` (`20` hours: `11` active, `9` quiet) keeps both regime buffers above `min_regime_samples=8` while noting transparently that small `m` relies on exponential tail extrapolation to reach `p <= 0.02`.
# - **Beating persistence on sparse exercise traffic:** With leak-free causal SID selection and a 20-hour validation horizon, `QuantileForecaster` beats naive persistence `y(t-1)` on both RMSE (`1.442` vs. `1.565`, `+7.9%` skill) and MAE (`0.510` vs. `0.556`).
# - **Red-team assault wave reconstruction:** Across `3,539` test-horizon alerts, correlation collapses the morning assault (`2009-11-11 09:38` → `12:34`) into a single primary Priority-1 episode (`480/481` P1 alerts covering `SMTP ClamAV recipient command injection`, IIS Unicode probes, and `WEB-PHP admin.php access` against the two core Blue Team servers, plus `1` early P1 probe at `09:19`), achieving **99.94% compression** (`2` episodes) and **100.0% Priority-1 recall**. Meanwhile, the steady post-exercise PIM multicast plateau (`BAD-TRAFFIC IP Proto 103 PIM`, ~122/hr after `16:00`) is quickly absorbed by the RevIN local-mean anchor after its onset, keeping analyst focus on the real attack wave.
