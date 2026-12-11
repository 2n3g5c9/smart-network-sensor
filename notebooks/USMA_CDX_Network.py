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
# End-to-end NIDS analysis of the NSA capture from the **United States Military Academy Cyber Defense Exercise (CDX)** (`25,742` multi-line Snort full alerts across `93` hours, `649` unique `GID:SID` signatures).
# Because the exercise lasts under four days (`93` hourly buckets), choosing a validation split wide enough to populate both daytime (`08-19h`) and nighttime (`20-07h`) conformal buffers is essential.
#
# | At a glance | Outcome |
# | :--- | :--- |
# | **Capture scope** | 25,742 raw alerts · 649 unique `GID:SID` signatures · 93 hourly buckets (14h overnight exercise pause) |
# | **Forecasting & ACI-CQR** | `QuantileForecaster` beats persistence by **+8.0%** RMSE (`1.440` vs. `1.565`) and LSTM by **+66.8%**; `q99` **99.76%** (`99.88%` ACI-CQR) |
# | **Bypass-free RBA** | **AUROC 0.8713**, **AUPRC 0.5017**, **90.0%** risk-only P1 recall via periodicity damping + directed peer fan-in |
# | **SOC compression** | **3,539** test alerts → **18** focused wave episodes (**99.49%** reduction, **9** multi-stage, **100.00%** P1 recall) |
# | **Standout incidents** | Morning red-team assault waves (`09:38 → 12:34`): ClamAV SMTP RCE, `admin.php` sweeps, SQLi, and IIS Unicode probes |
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

plotting.apply_plot_style()

# %%
SPEC = benchmarks.CAPTURE_PRESETS["usma_cdx"]
reporting.render_table(
    benchmarks.summarize_capture_config(SPEC),
    title=f"{SPEC.name} Pipeline Configuration",
    subtitle="Shared capture preset (override via dataclasses.replace)",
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
    mask_outages=SPEC.mask_outages,
    min_outage_buckets=SPEC.min_outage_buckets,
)
split_dates = [
    *([("Val", split.val_index[0])] if split.val_index is not None else []),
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
    sample_weights=split.train_weights,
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
# ### Tail coverage calibration (overall, non-zero & ACI-CQR)
# Because `98.4%` of hourly test cells are zero, overall `q50` coverage sits at `98.92%`; **Non-Zero (%)** exposes true active-bucket coverage (`85.0%` at raw `q99`), while online **ACI-CQR** calibrates `q99` to `99.88%`.

# %%
reporting.render_table(
    eval_res.quantile_calibration,
    title="Empirical & ACI-CQR Quantile Coverage on Test Horizon",
    subtitle="Upper-tail intervals cover the 09:00 red-team spike after onset",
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
# ### Quantile fan diagnostics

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
# ## 4. Exact pooled conformal detection & finite-sample resolution audit
# Pool standardized nonconformity scores across all 100 channels within daytime (`11h`) and nighttime (`9h`) validation buffers. Crucially, exact finite-sample pooled BH across $K$ SIDs requires $m_{\text{regime}} \ge 1/\alpha = 50$ calibration buckets ($1 / (m_{\text{regime}} \cdot K + 1) \le \alpha / K$); on a compact 20-hour validation horizon (`m_eff ≈ 865`, floor `0.00115 > 0.00020`) that itself contains prior exercise assaults, exact pooled conformal honestly abstains (`0` fabricated exponential-tail flags) rather than inventing parametric p-values, handing detection cleanly to alert-level RBA in Section 5.
#
# ### Calibration health, exactness & sequential e-values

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
    title="Conformal Calibration, Exactness & Sequential CUSUM Summary",
    subtitle="Honest finite-sample resolution floor (0 extrapolated flags) on a compact 20h validation split",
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
# ## 5. Multi-scale directed RBA, bypass-free audit & MITRE episode correlation
# Score all raw alerts over the exact test horizon: clockwork periodicity + multicast damping crushes the 1,607 routine 29.6-second PIM router hellos (`224.0.0.13`, `CV=0.01`), while directed peer fan-in lifts the 189-source distributed ClamAV SMTP RCE wave (`SID 12592`) above the risk threshold without relying on the Priority-1 bypass. Joint Time-Cosine correlation then separates the morning assault into focused multi-stage waves.
#
# ### Bypass-free RBA prioritization audit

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
    title="Bypass-Free Risk Prioritization Quality",
    subtitle="Periodicity damping + directed fan-in achieve 90.0% risk-only P1 recall without the P1 bypass",
    key_column="Metric",
    wrap_columns={"Value"},
)

# %% [markdown]
# ### Episode timeline & escalation triggers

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
# ### Priority-ranked attack episodes (MITRE ATT&CK kill chain)

# %%
reporting.render_table(
    reporting.format_episodes_table(episodes, top_n=10),
    title="Correlated Attack Episodes",
    subtitle="Joint Time-Cosine separates the morning assault into focused multi-stage red-team waves",
    badge_columns={"Min Priority": reporting.PRIORITY_BADGE_STYLES},
    formats={"Max Risk": "{:.3f}", "Min Priority": reporting.format_priority_badge},
    wrap_columns={"Kill Chain", "Top Descriptions"},
)

# %% [markdown]
# ### Test-horizon summary

# %%
summary = correlation.summarize_episodes(snort_df, episodes, test_start=test_start)
summary

# %% [markdown]
# ## 6. Key findings & takeaways
# - **Honest finite-sample conformal boundaries:** With only `20` validation hours (`11` active, `9` quiet), the exact pooled BH threshold $1/(m_{\text{regime}} \cdot K + 1) \le \alpha/K$ requires $m_{\text{regime}} \ge 1/\alpha = 50$ buckets. Removing ad-hoc exponential tail extrapolation avoids fabricated p-values (`0` extrapolated flags) while preserving exact Type-I error validity.
# - **Periodicity damping & directed fan-in:** In the 25-hour test horizon, `45.4%` of raw alerts (`1,607 / 3,539`) are clockwork `29.55s` PIM multicast hellos (`224.0.0.13`, `CV=0.01`), while `91%` of Priority-1 alerts (`438`) are single-SID distributed ClamAV SMTP attacks (`189` sources → `7.204.241.161`). Periodicity + multicast damping crushes PIM noise to `~0.07` and directed peer fan-in achieves **0.8713 bypass-free RBA AUROC**, **0.5017 AUPRC**, and **90.0% risk-only P1 recall** without relying on the P1 floor bypass.
# - **Multi-stage wave reconstruction:** Joint Time-Cosine correlation compresses `3,539` test alerts into **`18` focused episodes (`99.49%` reduction, `9` multi-stage `Recon → Execution` incidents, `100.0%` P1 recall)** across `WEB-PHP admin.php`, Poison Null Byte, SQL injection, IIS `cmd.exe`, and ClamAV SMTP exploitation.
