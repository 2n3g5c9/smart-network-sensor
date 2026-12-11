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
# NSA Snort full-alert capture from the **USMA Cyber Defense Exercise (CDX)** (25,742 multi-line alerts over 93 hours, 649 unique `GID:SID` signatures).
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
    mask_outages=SPEC.mask_outages,
    min_outage_buckets=SPEC.min_outage_buckets,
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
    sample_weights=split.train_weights,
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
# ### Quantile coverage
# Because `98.4%` of hourly test cells are zero, overall `q50` coverage is `98.92%`. Checking **Non-Zero (%)** shows active-bucket coverage (`85.0%` at raw `q99`), while online ACI-CQR puts overall `q99` coverage at `99.88%`.

# %%
reporting.render_table(
    eval_res.quantile_calibration,
    title="Test Quantile Coverage (Raw and ACI-CQR)",
    formats={
        "Nominal (%)": "{:.1f}%",
        "Empirical (%)": "{:.2f}%",
        "Non-Zero (%)": "{:.2f}%",
        "Gap (pp)": "{:+.2f}",
        "Pinball Loss": "{:.4f}",
        "ACI-CQR (%)": "{:.2f}%",
    },
)

# %% [markdown]
# ### Quantile fan plots

# %%
plotting.plot_quantile_fan(
    eval_res.test_actual,
    eval_res.calibrated_forecast or eval_res.test_forecast,
    top_k=4,
    sid_labels=sid_labels,
    ylabel=ylabel,
)
plt.show()

# %% [markdown]
# ## 4. Conformal anomaly detection
# Pool nonconformity scores across all 100 channels within daytime (`11h`) and nighttime (`9h`) validation buffers. Exact finite-sample pooled BH across $K$ SIDs needs $m_{\text{regime}} \ge 1/\alpha = 50$ calibration buckets so $1 / (m_{\text{regime}} \cdot K + 1) \le \alpha / K$. With a 20-hour validation split (`m_eff ≈ 865`, floor `0.00115 > 0.00020`) that also contains earlier exercise traffic, pooled conformal does not flag any SID without tail extrapolation, leaving detection to alert-level risk scoring in Section 5.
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
    title="Conformal Calibration & CUSUM Summary",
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
# Periodicity and multicast damping suppress the 1,607 periodic 29.6-second PIM router hellos (`224.0.0.13`, `CV=0.01`), while directed peer fan-in scores the 189-source ClamAV SMTP wave (`SID 12592`) above the risk threshold even without the Priority-1 floor. Time-Cosine correlation then groups the morning activity into separate attack waves.
#
# ### Risk ranking without P1 floor

# %%
test_start = split.test_index[0]
risk_scores = correlation.score_alert_risk(
    snort_df,
    sid_p_values=conformal_res.sid_p_values,
    freq=frequency,
)
reporting.render_table(
    reporting.summarize_risk_quality(
        snort_df,
        risk_scores=risk_scores,
        sid_p_values=conformal_res.sid_p_values,
        freq=frequency,
        test_start=test_start,
        risk_threshold=SPEC.risk_threshold,
    ),
    title="RBA Ranking Quality (No P1 Floor)",
    key_column="Metric",
    wrap_columns={"Value"},
)

# %% [markdown]
# ### Episodes and escalation breakdown

# %%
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
# ### Correlated episodes

# %%
reporting.render_table(
    reporting.format_episodes_table(episodes, top_n=10),
    title="Correlated Episodes",
    badge_columns={"Min Priority": reporting.PRIORITY_BADGE_STYLES},
    formats={"Max Risk": "{:.3f}", "Min Priority": reporting.format_priority_badge},
    wrap_columns={"Kill Chain", "Top Descriptions"},
)

# %% [markdown]
# ### Episode summary

# %%
summary = correlation.summarize_episodes(snort_df, episodes, test_start=test_start)
summary

# %% [markdown]
# ## 6. Notes
# - With only 20 validation hours (11 daytime, 9 nighttime), the pooled BH rank floor $1/(m_{\text{regime}} \cdot K + 1) \le \alpha/K$ requires $m_{\text{regime}} \ge 1/\alpha = 50$ buckets per regime, so finite-sample pooled conformal abstains (`0` flags) rather than extrapolating tail p-values.
# - In the 25-hour test split, `45.4%` of alerts (`1,607 / 3,539`) are periodic 29.55-second PIM multicast hellos (`224.0.0.13`, `CV=0.01`), while `91%` of Priority-1 alerts (`438`) are single-SID distributed ClamAV SMTP alerts (`189` sources targeting `7.204.241.161`). Periodicity and multicast damping drop PIM scores to `~0.07`, while peer fan-in brings RBA to `0.8713` AUROC, `0.5017` AUPRC, and `90.0%` risk-only P1 recall without the P1 floor.
# - Time-Cosine correlation compresses 3,539 test alerts into 18 episodes (`99.49%` reduction, 9 multi-stage `Recon -> Execution` waves, `100%` P1 recall) covering `WEB-PHP admin.php`, Poison Null Byte, SQLi, IIS `cmd.exe`, and ClamAV SMTP alerts.
