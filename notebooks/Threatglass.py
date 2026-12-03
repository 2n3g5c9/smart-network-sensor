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
# # Threatglass — Year-Long Malware & Exploit-Kit Capture
#
# End-to-end NIDS analysis of the **Threatglass** fast-alert capture (`469,010` alerts across all `366` days of a leap year, `1,299` unique SIDs).
# Unlike enterprise SOC telemetry where benign traffic dominates, Threatglass originates from active malware/drive-by detonation runs: **over 61% of alerts are Priority-1**, alongside high-volume ambient UPnP, DNS, and web-bug signatures (`SID 2925`, `SID 1917`).
#
# | At a glance | Outcome |
# | :--- | :--- |
# | **Capture scope** | 469,010 raw alerts · 1,299 unique SIDs · 366 daily buckets (no silent gaps) |
# | **Forecasting skill** | `QuantileForecaster` cuts test RMSE by **19.6%** vs. persistence (`11.366` vs. `14.132`); `q99` coverage **98.98%** |
# | **SOC compression** | **120,512** test alerts → **1,194** episodes (**99.01%** reduction) with **100.00% Priority-1 recall** (65,828 / 65,828) |
# | **Standout incidents** | RedKit/Sakura & Blackhole exploit kits, injected iframe campaigns, Zbot C2, and `.xxx`/`.tk` DNS spikes |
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
SPEC = benchmarks.CAPTURE_PRESETS["threatglass"]
reporting.render_table(
    benchmarks.summarize_capture_config(SPEC),
    title=f"{SPEC.name} Pipeline Configuration",
    subtitle="Single-source hyperparameters shared with Benchmark_and_Modern_Formats",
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
)
split_dates = [
    ("Val", split.val_index[0]) if split.val_index is not None else ("Val", split.test_index[0]),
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

# %%
reporting.render_table(
    eval_res.quantile_calibration,
    title="Empirical Quantile Coverage on Test Horizon",
    subtitle="Near-exact upper-tail calibration: q99 empirical 98.98% vs. 99.0% nominal",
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
# ## 4. Online conformal anomaly detection
# Calibrate causal upper-tail conformal p-values on the 53-day validation horizon with anomaly-gated online updates and Benjamini-Hochberg (BH-FDR) multiplicity control across the 100 daily channels.
#
# ### Calibration health & detection rate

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
    subtitle="Pooled daily calibration buffer with BH-FDR multiplicity control",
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
# Score all raw alerts (retaining all sparse Priority-1 exploit signatures outside the top-100 volume set), audit escalation triggers, and correlate related detonations into attack episodes via Time-Cosine graphs.
#
# ### Episode timeline & escalation triggers
# Because Threatglass produces 1,194 dense malware-sandbox episodes across the 4-month test horizon, background episodes are muted so temporal density remains visible while the top-10 highest-risk incidents stand out in the foreground.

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
# - **Probabilistic calibration:** Causal top-100 selection cuts test RMSE by **19.6% vs. persistence** (`11.366` vs. `14.132`) while achieving near-exact tail coverage (`q99` empirical `98.98%` vs. `99.0%` nominal, `-0.02 pp` gap).
# - **Multiple-testing control:** Applying BH-FDR across the 100 daily channels eliminates the wall of false-positive red shading—cutting flagged SIDs from `57` under unadjusted `alpha=0.02` down to `6` sharp burst signatures (`.xxx` policy spikes, Zbot covert DNS C2, `.tk` lookups).
# - **Malware-heavy corpus dynamics:** Because `54.6%` of Threatglass test alerts (`65,828`) are Priority-1 exploit/trojan signatures (Blackhole, RedKit/Sakura exploit kits, Anunak APT DNS), mandatory P1 retention dominates escalation. Shared infrastructure IPs such as public DNS (`4.2.2.3`) and UPnP multicast (`239.255.255.250`) also act as graph hubs across sandbox runs; in a production SOC, allow-listing known resolver/multicast endpoints before correlation prevents unrelated hosts from chaining via shared DNS traffic.
