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
# # Threatglass
#
# Full-year Snort fast-alert capture from **Threatglass** (469,010 alerts across 366 days of a leap year, 1,299 unique SIDs).
# Because the logs come from malware and exploit-kit detonation runs, over 61% of alerts are Priority-1, mixed with background UPnP, DNS, and web-bug rules (`SID 2925`, `SID 1917`).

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
SPEC = benchmarks.CAPTURE_PRESETS["threatglass"]
reporting.render_table(
    benchmarks.summarize_capture_config(SPEC),
    title=f"{SPEC.name} Configuration",
    key_column="Parameter",
    wrap_columns={"Setting"},
)

# %% [markdown]
# ## 1. Data preparation
# Parse the fast-alert Snort log and inspect the time span, priority distribution, and highest-volume signatures.
#
# ### Sample parsed alerts

# %%
snort_df = parsers.parse_threatglass(parsers.resolve_data_path(SPEC.data_rel))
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
# Rank the top `n_sids` signatures on the training split only, build the 366-day regular grid, and fit `ArcsinhScaler` on training rows. Rarer Priority-1 signatures outside the top 100 are still scored in Section 5.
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
    subtitle=f"Lookback = {SPEC.lookback}d",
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
)
plt.show()

# %% [markdown]
# ## 3. Quantile forecasting and baselines
# Train `QuantileForecaster` on the 14-day rolling window, compare RMSE against simple baselines, and check empirical coverage at `q50`, `q90`, and `q99`.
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
# Pool upper-tail nonconformity scores across all 100 daily channels over the 53-day validation split (`m_eff > 4,100`), giving finite-sample BH-FDR ranks (`0` extrapolated flags) along with conformal e-values and sequential CUSUM.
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
# Score alerts with directed RBA (including periodicity and multicast/broadcast damping), inspect risk ranking without the Priority-1 floor, and group escalated alerts into episodes while excluding high-fan-in infrastructure hubs (`4.2.2.3`, `8.8.8.8`, `239.255.255.250`).
#
# ### Risk ranking and detected hubs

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
    title="RBA Ranking Quality (No P1 Floor) & Hubs",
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
# - `QuantileForecaster` lowers test RMSE by `19.6%` over persistence (`11.366` vs. `14.132`), with `98.98%` raw `q99` coverage (`97.91%` on non-zero days) and `98.97%` under ACI-CQR.
# - Pooled daily calibration (`m_eff > 4,100`) flags the `.tk` DNS spike using finite-sample ranks (`0` extrapolated flags).
# - Checking infrastructure-port fan-in on pre-test alerts automatically excludes 13 shared hubs, including public DNS resolvers (`4.2.2.3`, `4.2.2.5`, `8.8.8.8`) and UPnP multicast (`239.255.255.250`). Combined with span-capped Time-Cosine correlation and RBA (`0.8414` P1 AUROC, `7.4%` non-P1 risk escalation), max episode host count stays at 79 while compressing 120,512 test alerts into 1,621 episodes (`98.65%` reduction, 1,312 multi-stage, `100%` P1 recall).
