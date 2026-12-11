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
# # SotM34: Honeynet Scan of the Month 34
#
# End-to-end NIDS analysis of The Honeynet Project's **Scan of the Month 34** syslog capture (`bastion snort`, Feb-Mar 2005).
# This capture features a 9.5-day mid-capture sensor blackout (`2005-03-01` → `2005-03-11`), heavy background ICMP/worm noise, and concentrated Priority-1 web and database exploit bursts.
#
# | At a glance | Outcome |
# | :--- | :--- |
# | **Capture scope** | 47,848 raw alerts · 77 unique SIDs · 34d 11h hourly grid (226h sensor blackout) |
# | **Forecasting & ACI-CQR** | Outage-masked `QuantileForecaster` cuts test RMSE by **21.3%** vs. persistence (`5.556` vs. `7.065`); `q99` **98.75%** (`99.02%` ACI-CQR) |
# | **Exact conformal + CUSUM** | **6 / 50** SIDs flagged with **0 extrapolated ranks** (100% finite-sample); sensor-wide e-value (`1/281`) & CUSUM (`4/281`, peak `M=135.91`) |
# | **RBA & SOC compression** | Bypass-free **AUROC 0.9772** (behavioral-only **0.9413**); **19,774** alerts → **84** episodes (**99.58%** reduction, **16** multi-stage, **100%** P1 recall) |
# | **Standout incidents** | Multi-stage WebDAV/HTTP exploit sweeps (`2005-03-24`), MySQL bot scan (`2005-03-26`), CodeRed v2 / `cmd.exe` attacks |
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
SPEC = benchmarks.CAPTURE_PRESETS["sotm34"]
reporting.render_table(
    benchmarks.summarize_capture_config(SPEC),
    title=f"{SPEC.name} Pipeline Configuration",
    subtitle="Shared capture preset (override via dataclasses.replace)",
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
    subtitle=(
        f"Lookback = {SPEC.lookback}h · {split.outage_bucket_count} blackout train buckets masked · "
        "ArcsinhScaler fitted on active Train rows"
    ),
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
# ## 3. Outage-aware quantile forecasting & ACI-CQR calibration
# Train the channel-independent Huber-quantile forecaster (`q50`, `q90`, `q99`) with RevIN local-mean anchoring while masking the 226 causally detected blackout hours (`>=24h` all-zero sensor silence) out of both `ArcsinhScaler` fitting and training gradients, then recalibrate upper tails online via Adaptive Conformalized Quantile Regression (ACI-CQR; Gibbs & Candès, JMLR 2024).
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
# Zero-inflated hourly grids inflate overall `q50` coverage (`90.18%`), so inspecting **Non-Zero (%)** conditional coverage alongside **ACI-CQR (%)** verifies real burst readiness. Masking both blackout targets and lookback-contaminated recovery windows achieves **`98.75%`** raw `q99` coverage (**`92.42%` non-zero**), and online ACI-CQR calibrates it to **`99.02%`**.

# %%
reporting.render_table(
    eval_res.quantile_calibration,
    title="Empirical & ACI-CQR Quantile Coverage on Test Horizon",
    subtitle="Causal blackout masking holds raw q99 within -0.25 pp; online ACI-CQR tracks 99.02%",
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
# Bursty signatures whose spikes dwarf `q99` automatically switch to a `symlog` vertical axis so both ACI-CQR prediction bands and extreme surges stay legible.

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
# Pool standardized upper-tail nonconformity scores across all 50 SIDs within each diurnal regime (`60` active daytime / `61` quiet nighttime calibration hours), expanding effective calibration size 50x (`m_eff > 2,200`) so BH-FDR operates on **100% exact finite-sample conformal ranks with zero ad-hoc exponential tail extrapolation**. Pair exact ranks with **direct conformal e-values** (Vovk et al., 2024) for dependence-free sensor-wide testing (`p_e = min(1, 1/E_bar)`) and an anytime-valid **Conformal CUSUM e-detector** for multi-hour attack waves.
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
    subtitle="Cross-channel pooled diurnal buffers (0 extrapolated flags) with direct e-values & CUSUM",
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
# Score all raw alerts with directed SID variety, directed peer fan-in/fan-out sweep breadth, clockwork periodicity damping (Uetz et al., CATS 2026), multicast/broadcast damping (Yang et al., USENIX Security 2024), and calibrated conformal surprisal. First audit prioritization **without** the Priority-1 safety bypass (`AUROC`, `AUPRC`, behavioral-only `AUROC`), then correlate escalated alerts via GraphWeaver hub-guarded joint Time-Cosine graphs enriched with MITRE ATT&CK kill-chain stages.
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
    subtitle="Threshold-free AUROC/AUPRC and risk-only recall evaluated strictly without the P1 safety floor",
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
    subtitle="Ranked by peak alert risk with MITRE ATT&CK tactic progression and host fan-out",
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
# - **Causal blackout masking & ACI-CQR:** Excluding the 226-hour logging blackout (`2005-03-01` → `2005-03-11`) and its 24 lookback-contaminated post-blackout recovery windows strictly inside the training horizon cuts test RMSE to `5.556` (**+21.3%** skill vs. persistence), achieves **`98.75%`** raw `q99` coverage (**`92.42%`** on non-zero bursts), and calibrates to **`99.02%`** under online ACI-CQR.
# - **Extrapolation-free conformal & sequential CUSUM:** Cross-channel pooled diurnal calibration eliminates ad-hoc exponential tail extrapolation (`0 / 8` extrapolated flags across `6` BH-flagged SIDs), keeps sensor-wide dependence-free e-values calibrated (`1 / 281`, `0.4%` at `alpha=2%`), and catches multi-hour assault waves via the Conformal CUSUM e-detector (`4 / 281` hours, peak `M = 135.91`).
# - **Honest RBA & multi-stage SOC triage:** Directed SID variety and peer fan-out achieve **0.9772** bypass-free Priority-1 AUROC (**`0.9413`** behavioral-only with `rule_level=0`, `87.3%` risk-only P1 recall at just `3.4%` non-P1 escalation). GraphWeaver joint Time-Cosine correlation compresses **19,774** alerts into **84** episodes (**99.58%** reduction, `34` singletons), surfacing **16 multi-stage ATT&CK incidents** (`Init Access → Execution`, `Recon → Init Access → Execution`) with **100.0% Priority-1 recall**.
