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
# # Threatglass: Year-Long Malware & Exploit-Kit Capture
#
# End-to-end NIDS analysis of the **Threatglass** fast-alert capture (`469,010` alerts across all `366` days of a leap year, `1,299` unique SIDs).
# Unlike enterprise SOC telemetry where benign traffic dominates, Threatglass originates from active malware/drive-by detonation runs: **over 61% of alerts are Priority-1**, alongside high-volume ambient UPnP, DNS, and web-bug signatures (`SID 2925`, `SID 1917`).
#
# | At a glance | Outcome |
# | :--- | :--- |
# | **Capture scope** | 469,010 raw alerts · 1,299 unique SIDs · 366 daily buckets (no silent gaps) |
# | **Forecasting & ACI-CQR** | `QuantileForecaster` cuts test RMSE by **19.6%** vs. persistence (`11.366` vs. `14.132`); `q99` **98.98%** (`98.97%` ACI-CQR) |
# | **Exact conformal + CUSUM** | Pooled daily calibration (`m_eff > 4,100`) flags **1 / 100** sharp burst SID (`.tk` DNS) with **0 extrapolated ranks** |
# | **RBA & GraphWeaver guard** | Bypass-free **AUROC 0.8414** (`90.5%` top-20% P1 precision); auto-excludes **13 DNS/UPnP hubs** (`4.2.2.3`, `8.8.8.8`, `239.255.255.250`), bounding max episode fan-out to **79 hosts** |
# | **SOC compression** | **120,512** test alerts → **1,621** episodes (**98.65%** reduction, **1,312** multi-stage, **100.00%** P1 recall) |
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
SPEC = benchmarks.CAPTURE_PRESETS["threatglass"]
reporting.render_table(
    benchmarks.summarize_capture_config(SPEC),
    title=f"{SPEC.name} Pipeline Configuration",
    subtitle="Shared capture preset (override via dataclasses.replace)",
    key_column="Parameter",
    wrap_columns={"Setting"},
)

# %% [markdown]
# ## 1. Data preparation & capture profile
# Parse fast-alert Snort logs into a normalized DataFrame and inspect the full-year coverage, priority skew, and highest-volume signatures.
#
# ### Raw alert sample

# %%
snort_df = parsers.parse_threatglass(parsers.resolve_data_path(SPEC.data_rel))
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
    subtitle="Full 366-day malware detonation corpus with >61% Priority-1 density",
    key_column="Metric",
    wrap_columns={"Value"},
)

# %% [markdown]
# ### Dominant signatures

# %%
reporting.render_table(
    reporting.top_sids_table(snort_df, top_n=10),
    title="Top 10 Signatures by Alert Volume",
    subtitle="Ambient UPnP / web-bug chatter alongside high-volume exploit-kit signatures",
    badge_columns={"Priority": reporting.PRIORITY_BADGE_STYLES},
    formats={"Priority": reporting.format_priority_badge, "Share (%)": "{:.2f}%"},
    wrap_columns={"Description"},
)

# %% [markdown]
# ## 2. Leak-free signature selection & chronological split
# Rank the top `n_sids` signatures strictly inside the training horizon (avoiding test-horizon selection leakage across late-year campaigns), build the 366-day regular grid, and fit `ArcsinhScaler` on training rows only. Rare Priority-1 signatures outside the top-100 volume set still flow directly through alert-level risk scoring in Section 5.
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
    subtitle=f"Lookback window = {SPEC.lookback}d · ArcsinhScaler fitted strictly on Train rows",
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
)
plt.show()

# %% [markdown]
# ## 3. Probabilistic quantile forecasting & baselines
# Train the channel-independent Huber-quantile forecaster on the 14-day rolling window, compare point accuracy against naive baselines, and inspect empirical coverage across `q50`, `q90`, and `q99`.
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

# %%
reporting.render_table(
    eval_res.quantile_calibration,
    title="Empirical & ACI-CQR Quantile Coverage on Test Horizon",
    subtitle="Near-exact upper-tail calibration: q99 empirical 98.98% (97.91% non-zero) · ACI-CQR 98.97%",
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
# ## 4. Exact pooled conformal detection, e-values & sequential CUSUM
# Pool standardized upper-tail nonconformity scores across all 100 daily channels over the 53-day validation horizon (`m_eff > 4,100`), giving **100% exact finite-sample BH-FDR ranks (0 extrapolated flags)** alongside dependence-free direct conformal e-values and the sequential Conformal CUSUM e-detector.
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
    subtitle="Cross-channel pooled daily buffer (0 extrapolated flags) with direct e-values & CUSUM",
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
# ## 5. Multi-scale directed RBA, GraphWeaver hub guards & MITRE episode correlation
# Score all raw alerts with directed RBA (periodicity + multicast/broadcast damping and calibrated conformal surprisal), audit bypass-free prioritization quality (`AUROC`, `AUPRC`, and auto-discovered infrastructure hubs), and correlate related detonations with GraphWeaver causal hub exclusion (`4.2.2.3`, `8.8.8.8`, `239.255.255.250`) and span-capped joint Time-Cosine graphs.
#
# ### Bypass-free RBA prioritization & hub audit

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
    title="Bypass-Free Risk Prioritization Quality & Causal Hubs",
    subtitle="Threshold-free AUROC/AUPRC evaluated without the P1 bypass plus auto-detected infrastructure hubs",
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
    title="Top 10 Correlated Attack Episodes",
    subtitle="Ranked by peak alert risk with MITRE ATT&CK tactic progression and hub-guarded host counts",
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
# - **Probabilistic & ACI-CQR calibration:** Causal top-100 selection cuts test RMSE by **19.6% vs. persistence** (`11.366` vs. `14.132`) with near-exact upper-tail coverage (`q99` empirical `98.98%`, non-zero `97.91%`, online ACI-CQR `98.97%`).
# - **Extrapolation-free multiple testing:** Cross-channel pooled calibration (`m_eff > 4,100`) eliminates ad-hoc exponential tail extrapolation (`0 / 1` extrapolated flags), cleanly isolating the sharp `.tk` DNS surge without false-positive wall shading.
# - **Automated GraphWeaver black-hole prevention:** Causally inspecting historical infrastructure-port fan-in automatically detects and excludes **13 shared hubs**—including public DNS resolvers (`4.2.2.3`, `4.2.2.5`, `8.8.8.8`) and UPnP multicast (`239.255.255.250`)—without any hardcoded IP allow-list. Combined with span-capped joint Time-Cosine correlation and directed RBA (`AUROC = 0.8414`, holding non-P1 risk escalation to **`7.4%`**), max episode host fan-out is bounded to **`79` hosts** while reconstructing **1,312 multi-stage ATT&CK campaigns** (Blackhole, RedKit/Sakura, X20 EK, Zbot C2) at **98.65% compression** and **100.0% P1 recall**.
