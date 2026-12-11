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
    subtitle=(
        f"Lookback = {SPEC.lookback}h, {split.outage_bucket_count} outage train buckets masked"
    ),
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
# ## 3. Quantile forecasting and ACI-CQR calibration
# Train `QuantileForecaster` (`q50`, `q90`, `q99`) while masking the 226-hour outage (`>=24h` all-zero silence) out of both scaler fitting and training loss, then recalibrate upper quantiles online with ACI-CQR (Gibbs & Candès, JMLR 2024).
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
# Because most hourly buckets are zero, raw `q50` coverage is high (`90.18%`); checking **Non-Zero (%)** alongside **ACI-CQR (%)** gives a clearer picture on active hours. Masking both the outage hours and the recovery windows whose lookback overlaps the outage gives `98.75%` raw `q99` coverage (`92.42%` on non-zero buckets), and online ACI-CQR brings it to `99.02%`.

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
# Panels where spikes are much larger than `q99` switch to a `symlog` y-axis so both the prediction band and the spike peak stay visible.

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
# Pool upper-tail nonconformity scores across all 50 SIDs within daytime (`60` hours) and nighttime (`61` hours) calibration buffers (`m_eff > 2,200`). That gives enough resolution for finite-sample BH-FDR ranks without exponential tail extrapolation. We also track sensor-wide conformal e-values (Vovk et al., 2024) and a sequential Conformal CUSUM detector for multi-hour waves.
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
# Score alerts using directed SID variety, peer fan-in/fan-out, burst rate, periodicity damping (Uetz et al., CATS 2026), multicast/broadcast damping (Yang et al., USENIX Security 2024), and conformal surprisal. First check risk ranking without the Priority-1 floor, then group escalated alerts into MITRE ATT&CK-tagged episodes using hub-filtered Time-Cosine correlation.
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
# ### Top correlated episodes

# %%
reporting.render_table(
    reporting.format_episodes_table(episodes, top_n=10),
    title="Top 10 Correlated Episodes",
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
# - Masking the 226-hour logging outage (`2005-03-01` to `2005-03-11`) and the 24 recovery windows whose lookback overlaps it brings test RMSE to `5.556` (+21.3% over persistence) with `98.75%` raw `q99` coverage (`99.02%` after ACI-CQR).
# - Pooled diurnal calibration flags 6 of 50 SIDs using exact finite-sample ranks (`0` extrapolated flags), with `1 / 281` sensor-wide e-value hours and `4 / 281` CUSUM hours (peak `M = 135.91`).
# - Without the Priority-1 floor, risk scoring reaches `0.9772` P1 AUROC (`0.9413` with `rule_level=0`, `87.3%` risk-only P1 recall vs. `3.4%` non-P1 escalation). Episode correlation compresses 19,774 test alerts into 84 episodes (`99.58%` reduction, 16 multi-stage, `100%` P1 recall), surfacing the WebDAV/HTTP sweeps (`2005-03-24`), MySQL scan (`2005-03-26`), and CodeRed v2 / `cmd.exe` bursts.
