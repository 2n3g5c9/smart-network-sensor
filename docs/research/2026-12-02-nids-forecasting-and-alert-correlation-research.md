# Research Review & Refined Architecture: NIDS Alert Forecasting, Conformal Calibration, and Noise-Robust Episode Correlation

**Date:** 2026-12-02
**Repository:** `smart-network-sensor`
**Scope:** Empirical audit of `src/smart_network_sensor/`, full-text analysis of 2025-2026 arXiv and OpenAlex literature, leak-free ablation benchmarks on the bundled NIDS captures, and a concrete v0.3 mathematical specification.

---

## 1. Empirical Audit of the Current Pipeline

Diagnostic instrumentation across `data/sotm34`, `data/threatglass_samples`, and `data/data_capture_from_NSA` exposes seven structural defects in the current v0.2 pipeline.

### 1.1 Empirical Baseline & Leakage Audit

| Metric | SotM34 (`N_SIDS=50`) | Threatglass (`N_SIDS=100`) | USMA CDX (`N_SIDS=100`) |
| :--- | ---: | ---: | ---: |
| Raw Snort alerts | 47,848 | 469,010 | 25,742 |
| Unique SIDs in capture | 77 | 1,299 | 644 |
| Aggregation frequency | `h` | `D` | `h` |
| Present time buckets vs. regular grid | 602 / 828 (27.3% missing) | 366 / 366 (0.0% missing) | 79 / 93 (15.1% missing) |
| Largest unindexed time jump in `shift(1)` | 9 days 11 hours | 1 day | 15 hours |
| Zero-count cells in `top_df` | 82.4% | 47.9% | 94.6% |
| Priority-1 SIDs retained in `top_sids` | 18 / 22 (81.8%) | 64 / 913 (7.0%) | 36 / 166 (21.7%) |
| SIDs with `test_max > train_max` (`MinMaxScaler` leak) | 24 / 50 (6 all-zero in train) | 46 / 100 (6 all-zero in train) | 5 / 100 (3 all-zero in train) |
| Max `|Δ weight_hh_l0|` after 2,000 epochs | `0.00e+00` | `0.00e+00` | `0.00e+00` |
| Max `|Δ forget_gate|` in `weight_ih_l0` | `0.00e+00` | `0.00e+00` | `0.00e+00` |
| Reported vs. actual raw alerts in test span | 23,924 vs. 20,768 | 234,505 vs. 210,874 | 12,871 vs. 3,571 |
| Test-period Priority-1 alerts retained in meta-alerts | 3,168 / 3,600 (88.0%) | 65,322 / 126,728 (51.5%) | 481 / 482 (99.8%) |

### 1.2 Leak-Free Regular-Grid Forecasting Benchmark

Once missing zero-count timestamps are restored (`pd.date_range(..., freq=freq)`) and scalers are fit strictly on the chronological training half, the existing 1-lag `LSTMForecaster` (`22,950` to `35,500` parameters) loses to zero-parameter persistence (`y(t-1)`) and constant training-mean baselines on **all three captures** (unseen test spikes exceed `[0, 1]` and saturate `sigmoid`/`tanh` gates). By contrast, a pure-PyTorch **Causal `arcsinh` + Local-Mean Channel-Independent Huber-Quantile Linear** forecaster (`39` to `75` total parameters, derived from the 2025-2026 literature synthesis below) wins across **all three captures**:

| Model (Strict Leak-Free Split on Complete Regular Grid) | Parameters | SotM34 (`h`, `L=24`) RMSE | Threatglass (`D`, `L=14`) RMSE | USMA CDX (`h`, `L=12`) RMSE |
| :--- | ---: | ---: | ---: | ---: |
| `LSTMForecaster` (`n_in=1`, train-only `MinMaxScaler`) | 22,950 - 35,500 | 7.034 | 45.440 | 29.640 |
| Naive persistence `y(t-1)` | 0 | 6.471 | 30.426 | 17.516 |
| Constant training-set mean | 0 | 5.701 | 25.019 | 16.864 |
| **Refined Causal `arcsinh` + Local-Mean CI Huber-Quantile Linear** | **39 - 75** | **5.143 (-26.9% vs. LSTM)** | **23.125 (-49.1% vs. LSTM)** | **15.348 (-48.2% vs. LSTM)** |

### 1.3 Seven Concrete Code-Level Defects

1. **Dead Recurrent and Forget Gates (`src/smart_network_sensor/timeseries.py:242`, `src/smart_network_sensor/model.py:82-87`):**
   `prepare_lstm_split` hardcodes `n_in=1`, feeding `(batch, seq_len=1, n_features)` into `nn.LSTM` with zero `(h_0, c_0)` state. `weight_hh_l0` multiplies `h_0 = 0` and the forget gate multiplies `c_0 = 0`, receiving exact zero gradient for 2,000 epochs.
2. **Irregular Time Grids (`src/smart_network_sensor/timeseries.py:75-85`):**
   `_group_counts` runs `pd.crosstab(dates.dt.floor(freq), sids)` without reindexing onto a contiguous `pd.date_range`, turning a 9.5-day gap in SotM34 and a 15-hour gap in USMA CDX into single `shift(1)` steps.
3. **Pre-Split Target Leakage (`src/smart_network_sensor/timeseries.py:241-246`):**
   `scale_series(top_df)` fits `MinMaxScaler` on `train ∪ test` before splitting, leaking future attack amplitudes into training feature scales across up to 46% of SIDs.
4. **MAE Median Collapse on Sparse Counts (`src/smart_network_sensor/model.py:261`):**
   `nn.L1Loss()` elicits the conditional median, which collapses to zero whenever >50% of buckets are zero.
5. **Oracle Test-Set Thresholding and Masking (`src/smart_network_sensor/anomalies.py:169-187`):**
   `detect_anomalies` computes `mean + sigma * std` over test residuals themselves (allowing one scan spike to inflate `test_std` and mask smaller attacks) and extends windows on `abs(values[next_pos]) > threshold` (`L183`, flagging post-spike drops back to zero).
6. **Frequency-Filtering Inversion (`src/smart_network_sensor/timeseries.py:106-127`):**
   `select_top_sids` discards 93.0% of Priority-1 SIDs in Threatglass (`849 / 913`), resulting in 48.5% of test-period Priority-1 alerts being dropped outside volume-spike windows.
7. **Boundary Truncation, 5-Tuple Destruction, and Uncalibrated Compression Metrics (`src/smart_network_sensor/anomalies.py:200-335`):**
   `aggregate_meta_alerts` uses strict inequality `(dates > window.start) & (dates < window.end)` (`L275-281`), dropping exact boundary timestamps (`00:00:00`), merges unrelated hosts across the entire network into `(Description, Priority)` `frozenset`s, and divides by `len(raw_alerts) // 2` (`L330`, inflating USMA CDX's denominator by 3.6x).

---

## 2. Six Refinements from Full-Text 2025-2026 Literature

Reading full-text 2025-2026 preprints and peer-reviewed studies refines several naive assumptions that would otherwise degrade an upgraded NIDS sensor.

### 2.1 Refinement 1: Why Naive Short-Window Rarity Fails & Multi-Scale Five-Hypothesis Risk Scoring (`Uetz et al., Sep 2026, arXiv:2609.02465`)

While empirical SOC measurements (**Yang et al., USENIX Security 2024**; **Alahmadi et al., USENIX Security 2022**; **Vermeer et al., ACM CCS 2023**) establish that high-volume NIDS rules are mostly benign triggers (~49%) or background scans (~27%), **Uetz, Bönninghausen, Hackländer-Jansen, and Henze (Sep 2026, `arXiv:2609.02465`)** evaluate five formal Risk-Based Alerting (RBA) hypotheses across eight labeled datasets (including `AIT-ADS Suricata`, `SOCBED Suricata`, `APT29S2 Suricata`, `DEDALE`, and production `ERPCorp`) and uncover a critical pitfall:

- **The Burst-Inversion Trap of Naive Rarity (`AUROC = 0.31` at 1m, `0.48` at 1d alone):** True attacks are globally rare across days, yet a single scan or web exploit (`Web server 400 error code` in AIT-ADS, `ERPCorp` exploit burst) emits hundreds of alerts within 10s-2m. Counting raw alert occurrences inside a short or ungrouped window makes attack bursts look *frequent* (`AUROC = 0.06` on ERPCorp at 1m) and sporadic false alarms look *rare*.
- **Spatio-Temporal Rule Variety (`1h`) Is the Strongest Single Signal (`Mean AUROC = 0.87`, `> 0.5` on 8/8 datasets):** Benign misconfigurations fire thousands of alerts on 1-2 rules, whereas multi-step attacks trigger *multiple distinct SIDs* on the same host within an hour. On network alerts, grouping by `Source IP` wins on attacker fan-out (`AIT-ADS Suricata`) while `Destination IP` wins on targeted victim scenarios (`APT29S2 Suricata`), motivating `max(score_src, score_dst)`.
- **Leave-One-Out Optimal Multi-Scale Weights (`Mean AUROC = 0.92`, `0.99` on multi-day captures, 413 alerts/s single-thread):**
  1. **Variety (`1h` triangle window, ~44% weight):** Distinct SIDs triggered per `IPsrc` / `IPdst`.
  2. **Accumulation (`1m` triangle window, ~24% weight):** Captures sub-minute scan/brute-force density lost by `1h`/`1d` histograms.
  3. **Rule Severity (`Priority`, ~12% weight):** Maps Snort Priority `1..4` to `[1.0, 0.67, 0.33, 0.1]`.
  4. **Historical Presence Rarity (`>= 1d` trailing history, ~10% weight):** Measures fraction of *prior historical hours/days* in which `(SID, IPdst)` was active (counting binary bucket presence rather than raw burst multiplicity, preventing burst inversion).
  5. **Aperiodicity / Conformal Forecast Surprise (~10% weight):** Down-weights periodic cron/scanner benign triggers well predicted by the baseline forecaster (**Inam et al., RAID 2025 `Carbon Filter`**; **Han et al., NDSS 2023 `OWAD`**).

### 2.2 Refinement 2: Eliminating Noise Bridges & Simultaneous-Attack Collisions via Time-Cosine Grouping (`Karner et al. AlertBERT, Feb 2026, arXiv:2602.06534`)

**Karner, Landauer, Wurzenberger, and Skopik (Feb 2026, `arXiv:2602.06534`)** prove two failure modes of pure time-window / time-delta alert grouping (`|t_1 - t_2| < \delta`) on `AIT-ADS-A`:
1. **Noise Bridging:** Under high false-positive rates (`more-noise-11`) or concurrent attacks (`simul-attacks`), background alerts form temporal bridges that merge simultaneous unrelated attacks into single bloated meta-alerts (dropping macro grouping AUC from `0.890` to `0.753`, and `dirb` by `0.423`).
2. **Whole-Second Timestamp Discretization (`SotM34`):** Whole-second syslog timestamps create sharp TPR/TNR cliffs at $\delta = 1\text{s}$ when grouping on time alone.

**Fix:** Represent each alert as $a_i = (t_i, e_i)$ (where $e_i$ encodes `(SID, Classification/ATT&CK, IPsrc, IPdst, /24 subnet, port class)` via either lightweight contextual embeddings with timestamp RoPE or normalized entity-feature vectors) and extract connected components under the **Time-Cosine Metric**:

$$d(a_1, a_2; \theta) = \max\!\left(|t_1 - t_2|,\; \theta \cdot \left(1 - \frac{\langle e_1, e_2 \rangle}{\|e_1\| \|e_2\|}\right)\right) < \delta$$

Because the inner loop only inspects alerts within $|t_i - t_j| < \delta$, grouping runs in $O(N \cdot \bar{k}_\delta)$ time, satisfies the metric axioms, severs noise bridges across unrelated host pairs, and separates simultaneous attacks (`AUC = 0.926` to `0.979`). Pair this with ordered host-sequence extraction (`SID_1 -> SID_2 -> SID_3` over 60s/300s windows, **Silva et al., Nov 2026, `arXiv:2611.26824`**; **Nadeem et al., IEEE TDSC 2022 `SAGE`**; **Xie et al., IEEE TIFS 2025 `Traffic2Chain`**; **Liu et al., IEEE TIFS 2025 `DeepDRAC`**) instead of unordered `frozenset` bags.

### 2.3 Refinement 3: Why Student-t Diverges at Zero & Why Pinball Loss Needs Smooth Gradients Under AdamW (`Toto 2.0, May 2026, arXiv:2605.20119`)

Full-text inspection of **Khwaja et al. (`Toto 2.0`, May 2026, `arXiv:2605.20119`, §2.2-2.4)** reveals three critical engineering details for sparse observability and NIDS count series:
1. **Parametric Mixture Instability Near Zero (§2.2):** `Toto 2.0` dropped `Toto 1.0`'s Student-t Mixture Model (`arXiv:2505.14766`) because variance normalization diverges numerically when predictions approach zero (which occurs across 48%-95% of NIDS SID buckets). Sorted multi-quantile output heads avoid zero-variance blowups completely.
2. **Pinball Sign-Gradient Stall Under AdamW (§2.3):** Standard pinball loss $\rho_\tau(u) = u(\tau - \mathbf{1}[u < 0])$ has a three-valued derivative $\{-\tau, 0, 1-\tau\}$ carrying zero residual magnitude information, degrading AdamW's second-moment adaptation. When training lightweight PyTorch models with AdamW, **Huberized (Smooth) Pinball Loss** restores linear gradient magnitude near zero while bounding spike gradients; at foundation scale, `Toto 2.0` uses row-normalized orthogonalized momentum (`NorMuon`).
3. **Causal `arcsinh` Scaling With Floor Guard (§2.4 & §5):** Scaling counts via $z_{t,j} = \operatorname{arcsinh}(y_{t,j} / s_j)$ with $s_j = \max(\bar{y}_{j,\text{train}}, 1.0)$ preserves linear resolution near zero (`arcsinh(z) ≈ z` for `|z| << 1`), compresses extreme port-scan spikes logarithmically (`≈ ln(2z)` for `z >> 1`), and safely handles SIDs that are all-zero during training (`s_j = 1.0`). When zero-shot foundation inference is desired, `Toto 2.0 4M` and `22M` (`Datadog/toto-20`) match `Chronos-2 120M` (`arXiv:2510.15821`) and `Moirai 2.0` (`arXiv:2511.11698`) on observability metrics at 7x-38x smaller size.

### 2.4 Refinement 4: Small-Sample (`T = 60..366`) & Regime-Aware Online Conformal Calibration (`W1-ACAS, Apr 2026, arXiv:2604.20122` & `CPTC, Sep 2025, arXiv:2509.02844`)

Full-text ablations in **Sun and Yu (`CPTC`, `arXiv:2509.02844`, §5.1)** and **Martinez Gil et al. (`W1-ACAS`, Apr 2026, `arXiv:2604.20122`, §4-5 & Appendix C.2.4)** rule out several conformal variants on NIDS count horizons:
1. **`SPCI` and `HopCPT` Undercover on Short Horizons (`T = 60..300`):** Both require $T \ge 10{,}000$ samples to train quantile forests or Hopfield networks on residuals and fail target 90% coverage on $T = 60..300$ (`CPTC` Table 1), matching our exact bucket counts (`USMA CDX = 93`, `Threatglass = 366`, `SotM34 = 828`).
2. **Vanilla `ACI` Over-Covers at Night and Under-Covers at Day/Night Shifts (`CPTC` Fig. 3):** Maintaining state-partitioned online conformal buffers $z_t \in \{\text{active hours}, \text{off-hours}\}$ (**CPTC**) cuts interval width by up to 3.5x while preserving validity even under 50% state-classification noise (Theorem 4.3).
3. **Interpretable Weighted Conformal $p$-Values (`W1-ACAS`):** Mapping one-sided upper nonconformity scores $S_{t,j} = \max(0, y_{t,j} - \hat{q}_{0.90}(x_{t,j})) / \max(\hat{q}_{0.99} - \hat{q}_{0.50}, 1.0)$ (with uniform tie-breaking jitter on discrete zero ties, Proposition 3.1) into weighted conformal $p$-values:
   $$\beta_{t+1,j}(\mathbf{w}) = \frac{1 + \sum_{i=1}^t w_i \, \mathbf{1}[S_{t+1,j} \le S_{i,j}]}{\|\mathbf{w}\|_1 + 1}$$
   gives analysts an exact false-alarm probability scale (`CalErr = 0.005..0.029` across `TSB-AD`). Updating calibration buffers only when $\beta_{t+1,j} \ge \alpha_{\text{freeze}}$ (as in `DSPOT` / `FluxEV`) prevents multi-hour attacks from poisoning subsequent normal thresholds.
4. **Singularity-Free Multivariate Aggregation Across `F = 50..100` SIDs:** While **CoCAI (`Pearson et al., RV 2025, arXiv:2507.17796`)** uses Student-t copula Mahalanobis distance $D_M^2 = Z^\top \hat{\Sigma}^{-1} Z$ when $N_{\text{cal}} \gg F$, inverting a $100 \times 100$ covariance matrix is rank-deficient when $N_{\text{cal}} = 40..180$ (`USMA CDX`, `Threatglass`). Combining per-SID conformal $p$-values via **Fisher's method (`W1-ACAS-F`, lowest `CalErr = 0.001..0.029`)** or **Wilson's Harmonic Mean $p$-value (`W1-ACAS-H`, $\rho_t = F / \sum_{j=1}^F \beta_{t,j}^{-1}$, valid under arbitrary inter-SID dependence with zero matrix inversion)** solves the $F > N_{\text{cal}}$ regime cleanly while ranking contributing SIDs by $\beta_{t,j}$.

### 2.5 Refinement 5: Temporal Integrity Caveats (`Heinzl & Nissl, Oct 2026, arXiv:2610.35151`)

**Heinzl and Nissl (Oct 2026, `arXiv:2610.35151`)** formalize why intrusion correlation breaks under clock skew, syslog second-truncation, batch flush jitter, and out-of-order sensor delivery. Parsers and episode correlators should preserve original arrival order as a tie-breaker (`mergesort` already used in `parsers.py:135`), apply symmetric tolerance $\epsilon_{\text{clock}}$ (1-2s on syslog captures) before causal edge pruning, and use smooth triangular temporal kernels (`Uetz et al., 2026`, Fig. 3) rather than brittle box cutoffs.

### 2.6 Refinement 6: Prevalence-Adjusted & Calibration-Aware Evaluation (`Uetz et al., 2026`; `AlertBERT, 2026`; `TSB-AD, 2024`)

Because 1-2 noisy signatures often account for >70% of raw NIDS alerts, unadjusted metrics hide failures on rare high-severity rules. Evaluation should report:
1. **Exact Test-Horizon Alert Reduction Rate** (using `len(alerts[Date >= test_start])` rather than `len(alerts) // 2`) paired with **Priority-1 / True-Attack Recall (Completeness $R_c$)** and **Meta-Alert Purity (Soundness $R_s$)**.
2. **SID-Prevalence-Adjusted AUROC & Average Precision (AP)** plus **Inverse Balanced Brier Score (`IBBS = 1 - 0.5 * (MSE_T + MSE_F)`)** (**Uetz et al., 2026, §7.3**).
3. **Pairwise Episode Grouping ROC-AUC** (both *including* and *excluding* noise alerts, **Karner et al., 2026, §4.3**) on **AIT-ADS / AIT-ADS-A (`arXiv:2308.12627`, `arXiv:2602.06534`)** and **CATS / DEDALE / SOCBED (`arXiv:2609.02465`)**.
4. **Threshold-Free `VUS-PR` (`Paparrizos et al., PVLDB 2022`)**, **Affiliation F1 (`Huet et al., KDD 2022`)**, and **Conformal Calibration Error (`CalErr`, `arXiv:2604.20122`)** on time-series anomaly scores.

---

## 3. Concrete Refined Target Architecture for `smart-network-sensor` (v0.3)

This design keeps runtime dependencies lean (`numpy`, `pandas`, `scikit-learn`, `torch`, `matplotlib`), runs deterministically in <1 second per capture on CPU, and fixes every identified flaw:

```text
Raw Logs (Snort 2 / Snort 3 JSON / Suricata EVE JSON)
   │  parsers.py: normalize timestamps, rules, priorities, and endpoints
   ▼
Normalized Alerts DataFrame (ALL SIDs retained; zero-drop guarantee)
   ├──────────────────────────────────────────────────────────────────────────┐
   │ Lane A: Regular-Grid Count Forecaster (timeseries.py + model.py)         │ Lane B: Per-Alert Multi-Scale RBA Scorer
   │  1. Reindex onto complete pd.date_range(freq) with fill_value=0.0        │  1. Accumulation (1m triangle, IPsrc/IPdst)
   │  2. Split train / val / test chronologically FIRST                       │  2. Rule Variety (1h triangle, unique SIDs/IP)
   │  3. Causal scale s_j = max(train_mean_j, 1.0); z = arcsinh(y / s_j)      │  3. Rule Severity (Priority 1..4)
   │  4. Channel-Independent Local-Mean RevIN Huber-Quantile head             │  4. Historical Bucket Rarity (prior presence)
   │     predicting sorted (q50, q90, q99)                                    │
   │  5. Regime-aware online conformal p-values β_{t,j} (conformal.py)        │
   │     + HMP / Fisher sensor p-value ρ_t (anomaly-frozen buffer updates)    │
   └───────────────────────────────┬──────────────────────────────────────────┘
                                   ▼
   Unified Alert Risk Score r_i ∈ [0, 1] (combining Lane B + Conformal Surprise 1 - β_{t, SID_i})
                                   │
                                   ▼  correlation.py: Time-Cosine Episode Graph (AlertBERT Eq. 2)
   Connected Components over d(a_1, a_2; θ) = max(|t_1 - t_2|, θ(1 - cos(e_1, e_2))) < δ
   preserving directed flow edges, ordered SID sequences, and exact test-horizon Priority-1 recall
```

### Module-by-Module Implementation Plan

| Priority | Module | Exact Changes |
| :--- | :--- | :--- |
| **P0: Correctness & Leak Removal** | `timeseries.py`, `anomalies.py` | • Reindex `_group_counts` onto `pd.date_range(min_ts, max_ts, freq=freq)` (`fill_value=0.0`).<br>• Split `train`/`val`/`test` *before* fitting any scaler (`prepare_forecast_split` + leak-free `prepare_lstm_split`); pass multi-step `lookback` (`24` / `14` / `12`) and `val_x`/`val_y` to training.<br>• Add exact `raw_test_alerts = int((alerts["Date"] >= test_start).sum())` while keeping legacy `detect_anomalies` and `aggregate_meta_alerts` backward-compatible. |
| **P1: Causal `arcsinh` Quantile Forecaster & Conformal $p$-Values** | `timeseries.py`, `model.py`, `conformal.py`, `plotting.py` | • Add `ArcsinhScaler` ($s_j = \max(\bar{y}_{j,\text{train}}, 1.0)$).<br>• Add `QuantileForecaster` (`RevIN` local-mean anchor + Huberized pinball loss on $\tau \in \{0.5, 0.9, 0.99\}$ with non-crossing sort, validated to cut test RMSE across all 3 captures) alongside `LSTMForecaster`.<br>• Add `detect_conformal_anomalies` + `plot_conformal_pvalues` with regime-partitioned (`active`/`quiet`) online conformal $p$-values (`W1-ACAS` / `CPTC`), anomaly-gated buffer updates, and Harmonic-Mean / active-channel Fisher multi-SID $p$-value aggregation. |
| **P2: Five-Signal Risk Triage, Time-Cosine Episodes & Structured Parsers** | `parsers.py`, `correlation.py` | • Score all alerts (retaining 100% of Priority-1 alerts via `priority1_floor=0.0`) using the five-module continuous risk score (`Variety@1h` triangle, `Accumulation@1m` triangle, `RuleLevel`, `HistoricalBucketRarity`, `ConformalSurprise`).<br>• Add `correlate_episodes` and `summarize_episodes` via **Time-Cosine Connected-Component Episode Graphs** (with host, `/24` subnet, rule, classification, and port-class embeddings) plus `parse_suricata_eve` and `parse_snort3_json`. *(Future roadmap: Community ID hashing, exogenous zero-run covariates, and external **AIT-ADS** / **CATS** benchmark harnesses).* |

---

## 4. Primary References

*Literature retrieved and verified via the `literature-search-arxiv` and `literature-search-openalex` skills alongside primary publisher proceedings.*

### Newly Integrated 2025-2026 Full-Text Preprints & OpenAlex Studies
1. **Uetz, R., Bönninghausen, P., Hackländer-Jansen, L., & Henze, M. (2026).** *Can Risk-Based Alerting Mitigate Cybersecurity Alert Fatigue?* arXiv:2609.02465. https://arxiv.org/abs/2609.02465
2. **Karner, L., Landauer, M., Wurzenberger, M., & Skopik, F. (2026).** *AlertBERT: A noise-robust alert grouping framework for simultaneous cyber attacks.* arXiv:2602.06534. https://arxiv.org/abs/2602.06534
3. **Silva, M., Vitorino, J., Pinto, D., & Maia, E. (2026).** *A Unified Framework for Intelligent Cyber Attack Detection and Alert Correlation.* arXiv:2611.26824. https://arxiv.org/abs/2611.26824
4. **Heinzl, R., & Nissl, M. (2026).** *SoK: Timestamps Are Not a Time Model: Rethinking Temporal Reasoning in Host-Based Intrusion Detection.* arXiv:2610.35151. https://arxiv.org/abs/2610.35151
5. **Martinez Gil, N., O'Donncha, F., Gifford, W. M., & Zhou, N. (2026).** *Adaptive Conformal Anomaly Detection with Time Series Foundation Models for Signal Monitoring (W1-ACAS).* arXiv:2604.20122. https://arxiv.org/abs/2604.20122
6. **Khwaja, E., Lettieri, C., Woo, G., Belouadah, E., et al. (2026).** *Toto 2.0: Time Series Forecasting Enters the Scaling Era.* arXiv:2605.20119. https://arxiv.org/abs/2605.20119
7. **Sun, S., & Yu, R. (2025).** *Conformal Prediction for Time-series Forecasting with Change Points (CPTC).* arXiv:2509.02844. https://arxiv.org/abs/2509.02844
8. **Pearson, N. A., Zanello, F., Russo, D., Bortolussi, L., & Cairoli, F. (2025).** *CoCAI: Copula-based Conformal Anomaly Identification for Multivariate Time-Series.* RV 2025 / arXiv:2507.17796. https://arxiv.org/abs/2507.17796 (DOI: https://doi.org/10.1007/978-3-032-05435-7_17)
9. **Shang, W., Tian, S., Wan, X., & Chang, P. (2025).** *COGNOS: Universal Enhancement for Time Series Anomaly Detection via Constrained Gaussian-Noise Optimization and Smoothing.* arXiv:2511.06894. https://arxiv.org/abs/2511.06894
10. **Lu, E. D., Findling, C., Clausel, M., & Leite, A. (2025).** *Adaptive Regime-Switching Forecasts with Distribution-Free Uncertainty: Deep Switching State-Space Models Meet Conformal Prediction.* arXiv:2512.03298. https://arxiv.org/abs/2512.03298
11. **Jalalvand, F., Chhetri, M. B., Nepal, S., & Paris, C. (2025).** *Adaptive alert prioritisation in security operations centres via learning to defer with human feedback.* arXiv:2506.18462. https://arxiv.org/abs/2506.18462
12. **Tariq, S., Chhetri, M. B., Nepal, S., & Paris, C. (2025).** *Alert fatigue in security operations centres: Research challenges and opportunities.* ACM Computing Surveys. https://doi.org/10.1145/3723158
13. **Network Intrusion Datasets Survey (2025).** *Network intrusion datasets: A survey, limitations, and recommendations.* Computers & Security. https://doi.org/10.1016/j.cose.2025.104510 (OpenAlex)
14. **AI-Augmented SOC Survey (2025).** *AI-Augmented SOC: A Survey of LLMs and Agents for Security Automation.* Journal of Cybersecurity and Privacy, 5(4), 95. https://doi.org/10.3390/jcp5040095 (OpenAlex)

### Time-Series Forecasting & Intermittent Count Modeling
15. **Cohen, B., Khwaja, E., Wang, K., Masson, C., Ramé, E., Doubli, Y., & Abou-Amal, O. (2024).** *Toto: Time Series Optimized Transformer for Observability.* arXiv:2407.07874. https://arxiv.org/abs/2407.07874
16. **Cohen, B., Khwaja, E., Doubli, Y., Lemaachi, S., Lettieri, C., Masson, C., et al. (2025).** *This Time is Different: An Observability Perspective on Time Series Foundation Models.* arXiv:2505.14766. https://arxiv.org/abs/2505.14766
17. **Ansari, A. F., Stella, L., Turkmen, C., Zhang, X., Mercado, P., et al. (2024).** *Chronos: Learning the Language of Time Series.* TMLR. https://arxiv.org/abs/2403.07815
18. **Ansari, A. F., Shchur, O., Küken, J., Auer, A., Han, B., et al. (2025).** *Chronos-2: From Univariate to Universal Forecasting.* arXiv:2510.15821. https://arxiv.org/abs/2510.15821
19. **Woo, G., Liu, C., Kumar, A., Xiong, C., Savarese, S., & Sahoo, D. (2024).** *Unified Training of Universal Time Series Forecasting Transformers (Moirai).* ICML 2024. https://arxiv.org/abs/2402.02592
20. **Liu, C., Aksu, T., Liu, J., Xu, L., et al. (2025).** *Moirai 2.0: When Less Is More for Time Series Forecasting.* arXiv:2511.11698. https://arxiv.org/abs/2511.11698
21. **Auer, A., Podest, P., Klotz, D., Böck, S., Klambauer, G., & Hochreiter, S. (2025).** *TiRex: Zero-Shot Forecasting Across Long and Short Horizons with Enhanced In-Context Learning.* arXiv:2505.23719. https://arxiv.org/abs/2505.23719
22. **Das, A., Kong, W., Sen, R., & Zhou, Y. (2024).** *A decoder-only foundation model for time-series forecasting (TimesFM).* ICML 2024. https://arxiv.org/abs/2310.10688
23. **Liu, Y., Qin, G., Shi, Z., Chen, Z., Yang, C., et al. (2025).** *Sundial: A Family of Highly Capable Time Series Foundation Models.* ICML 2025. https://arxiv.org/abs/2502.00816
24. **Hoo, S. B., Müller, S., Salinas, D., & Hutter, F. (2025).** *From Tables to Time: Extending TabPFN-v2 to Time Series Forecasting.* arXiv:2501.02945. https://arxiv.org/abs/2501.02945
25. **Zeng, A., Chen, M., Zhang, L., & Xu, Q. (2023).** *Are Transformers Effective for Time Series Forecasting? (DLinear / NLinear).* AAAI 2023. https://arxiv.org/abs/2205.13504
26. **Li, Z., Qi, S., Li, Y., & Xu, Z. (2023).** *Revisiting Long-term Time Series Forecasting: An Investigation on Linear Mapping (RLinear).* arXiv:2305.10721. https://arxiv.org/abs/2305.10721
27. **Kim, T., Kim, J., Tae, Y., Park, C., Choi, J.-H., & Choo, J. (2022).** *Reversible Instance Normalization for Accurate Time-Series Forecasting against Distribution Shift (RevIN).* ICLR 2022. https://openreview.net/forum?id=cGDAkQo1C0p
28. **Nie, Y., Nguyen, N. H., Sinthong, P., & Kalagnanam, J. (2023).** *A Time Series is Worth 64 Words: Long-term Forecasting with Transformers (PatchTST).* ICLR 2023. https://arxiv.org/abs/2211.14730
29. **Chen, S.-A., Li, C.-L., Yoder, N., Arik, S. O., & Pfister, T. (2023).** *TSMixer: An All-MLP Architecture for Time Series Forecasting.* TMLR 2023. https://arxiv.org/abs/2303.06053
30. **Liu, Y., Hu, T., Zhang, H., Wu, H., Wang, S., Ma, L., & Long, M. (2024).** *iTransformer: Inverted Transformers Are Effective for Time Series Forecasting.* ICLR 2024. https://arxiv.org/abs/2310.06625
31. **Luo, D., & Wang, X. (2024).** *ModernTCN: A Modern Pure Convolution Structure for General Time Series Analysis.* ICLR 2024. https://openreview.net/forum?id=vpJMJerXHU
32. **Wang, Y., Wu, H., Dong, J., Qin, G., Zhang, H., et al. (2024).** *TimeXer: Empowering Transformers for Time Series Forecasting with Exogenous Variables.* NeurIPS 2024. https://arxiv.org/abs/2402.19072
33. **Kraus, M., Divo, F., Dhami, D. S., & Kersting, K. (2025).** *xLSTM-Mixer: Multivariate Time Series Forecasting by Mixing via Scalar Memories.* NeurIPS 2025. https://arxiv.org/abs/2410.16928
34. **Salinas, D., Flunkert, V., Gasthaus, J., & Januschowski, T. (2020).** *DeepAR: Probabilistic forecasting with autoregressive recurrent networks.* International Journal of Forecasting, 36(3), 1181-1191. https://arxiv.org/abs/1704.04110
35. **Zhuang, D., Wang, S., Koutsopoulos, H., & Zhao, J. (2022).** *Uncertainty Quantification of Spatiotemporal Travel Demand with Probabilistic Graph Neural Networks (STZINB).* arXiv:2203.08190. https://arxiv.org/abs/2203.08190
36. **Makridakis, S., Spiliotis, E., & Assimakopoulos, V. (2022).** *M5 accuracy competition: Results, findings, and conclusions.* International Journal of Forecasting, 38(4), 1346-1364. https://doi.org/10.1016/j.ijforecast.2021.11.013
37. **Park, Y., Maddix, D. C., Aubet, F.-X., Kan, K., Gasthaus, J., & Wang, Y. (2022).** *Learning Quantile Functions without Quantile Crossing for Distribution-free Time Series Forecasting.* AISTATS 2022. https://arxiv.org/abs/2111.06581
38. **Teunter, R. H., Syntetos, A. A., & Babai, M. Z. (2011).** *Intermittent demand: Linking forecasting to inventory obsolescence (TSB).* EJOR, 214(3), 606-615. https://doi.org/10.1016/j.ejor.2011.05.018
39. **Svetunkov, I., & Boylan, J. E. (2023).** *iETS: State space model for intermittent demand forecasting.* IJPE, 265, 109013. https://doi.org/10.1016/j.ijpe.2023.109013
40. **Türkmen, A. C., Wang, Y., & Januschowski, T. (2021).** *Intermittent Demand Forecasting with Deep Renewal Processes.* PLOS ONE, 16(11), e0259764. https://arxiv.org/abs/1911.10416

### Calibrated Time-Series Anomaly Detection & Evaluation
41. **Wu, R., & Keogh, E. J. (2023).** *Current Time Series Anomaly Detection Benchmarks are Flawed and are Creating the Illusion of Progress.* IEEE TKDE, 35(3), 2421-2429. https://arxiv.org/abs/2009.13807
42. **Schmidl, S., Wenig, P., & Papenbrock, T. (2022).** *Anomaly Detection in Time Series: A Comprehensive Evaluation (TimeEval).* PVLDB, 15(9), 1779-1797. https://www.vldb.org/pvldb/vol15/p1779-wenig.pdf
43. **Wagner, D., Michels, T., Schulz, F. C. F., Nair, A., Rudolph, M., & Kloft, M. (2023).** *TimeSeAD: Benchmarking Deep Multivariate Time-Series Anomaly Detection.* TMLR 2023. https://openreview.net/forum?id=iMmsCI0JsS
44. **Liu, Q., & Paparrizos, J. (2024).** *The Elephant in the Room: Towards A Reliable Time-Series Anomaly Detection Benchmark (TSB-AD).* NeurIPS 2024. https://openreview.net/forum?id=gerNCVqqtR
45. **Romano, Y., Patterson, E., & Candès, E. (2019).** *Conformalized Quantile Regression (CQR).* NeurIPS 2019. https://arxiv.org/abs/1905.03222
46. **Xu, C., & Xie, Y. (2021 / 2023).** *Conformal prediction interval for dynamic time-series (EnbPI).* ICML 2021 / IEEE TPAMI 2023. https://arxiv.org/abs/2010.09107
47. **Xu, C., & Xie, Y. (2023).** *Sequential Predictive Conformal Inference for Time Series (SPCI).* ICML 2023. https://arxiv.org/abs/2212.03463
48. **Gibbs, I., & Candès, E. (2021).** *Adaptive Conformal Inference Under Distribution Shift (ACI).* NeurIPS 2021. https://arxiv.org/abs/2106.00170
49. **Zaffran, M., Féron, O., Goude, Y., Josse, J., & Dieuleveut, A. (2022).** *Adaptive Conformal Predictions for Time Series (AgACI).* ICML 2022. https://arxiv.org/abs/2202.07282
50. **Gibbs, I., & Candès, E. (2024).** *Conformal Inference for Online Prediction with Arbitrary Distribution Shifts (DtACI).* JMLR, 25(162), 1-36. https://arxiv.org/abs/2208.08401
51. **Barber, R. F., Candès, E. J., Ramdas, A., & Tibshirani, R. J. (2023).** *Conformal prediction beyond exchangeability (NexCP).* Annals of Statistics, 51(2), 816-845. https://arxiv.org/abs/2202.13415
52. **Sun, S., & Yu, R. (2024).** *Copula Conformal Prediction for Multi-step Time Series Forecasting (CopulaCPTS).* ICLR 2024. https://arxiv.org/abs/2212.03281
53. **Xu, C., Jiang, H., & Xie, Y. (2024).** *Conformal Prediction for Multi-dimensional Time Series by Ellipsoidal Sets (MultiDimSPCI).* ICML 2024. https://arxiv.org/abs/2403.03850
54. **Wilson, D. J. (2019).** *The harmonic mean p-value for combining dependent tests.* PNAS, 116(4), 1195-1200. https://doi.org/10.1073/pnas.1814092116
55. **Siffer, A., Fouque, P.-A., Termier, A., & Largouët, C. (2017).** *Anomaly Detection in Streams with Extreme Value Theory (POT / SPOT / DSPOT).* ACM SIGKDD 2017, 1067-1075. https://doi.org/10.1145/3097983.3098144
56. **Li, J., Di, S., Shen, Y., & Chen, L. (2021).** *FluxEV: A Fast and Effective Unsupervised Framework for Time-Series Anomaly Detection.* ACM WSDM 2021, 824-832. https://doi.org/10.1145/3437963.3441823
57. **Rousseeuw, P. J., & Croux, C. (1993).** *Alternatives to the Median Absolute Deviation.* JASA, 88(424), 1273-1283. https://doi.org/10.1080/01621459.1993.10476408
58. **Kim, S., Choi, K., Choi, H.-S., Lee, B., & Yoon, S. (2022).** *Towards a Rigorous Evaluation of Time-Series Anomaly Detection (PA%K).* AAAI 2022, 36(7), 7194-7201. https://arxiv.org/abs/2109.05257
59. **Paparrizos, J., Boniol, P., Palpanas, T., Tsay, R. S., Elmore, A. J., & Franklin, M. J. (2022).** *Volume Under the Surface: A New Accuracy Evaluation Measure for Time-Series Anomaly Detection (VUS).* PVLDB, 15(11), 2774-2787. https://www.vldb.org/pvldb/vol15/p2774-paparrizos.pdf
60. **Huet, A., Navarro, J. M., & Rossi, D. (2022).** *Local Evaluation of Time Series Anomaly Detection Algorithms (Affiliation Metrics).* ACM SIGKDD 2022, 635-645. https://arxiv.org/abs/2206.13167

### NIDS Alert Correlation, SOC Triage, Schemas & Benchmarks
61. **Yang, L., Chen, Z., Wang, C., Zhang, Z., Booma, S., et al. (2024).** *True Attacks, Attack Attempts, or Benign Triggers? An Empirical Measurement of Network Alerts in a Security Operations Center.* USENIX Security 24. https://www.usenix.org/conference/usenixsecurity24/presentation/yang-limin
62. **Alahmadi, B. A., Axon, L., & Martinovic, I. (2022).** *99% False Positives: A Qualitative Study of SOC Analysts' Perspectives on Security Alarms.* USENIX Security 22. https://www.usenix.org/conference/usenixsecurity22/presentation/alahmadi
63. **Vermeer, M., Kadenko, N., van Eeten, M., Gañán, C., & Parkin, S. (2023).** *Alert Alchemy: SOC Workflows and Decisions in the Management of NIDS Rules.* ACM CCS 2023. https://doi.org/10.1145/3576915.3616581
64. **Inam, M. A., Oliver, J., Batta, R., & Bates, A. (2025).** *Carbon Filter: Scalable, Efficient, and Secure Alert Triage for Endpoint Detection & Response.* RAID 2025. https://doi.org/10.1109/RAID67961.2025.00050
65. **Han, D., Wang, Z., Chen, W., Wang, K., Yu, R., et al. (2023).** *Anomaly Detection in the Open World: Normality Shift Detection, Explanation, and Adaptation (OWAD).* NDSS 2023. https://doi.org/10.14722/ndss.2023.24830
66. **Nadeem, A., Verwer, S., Moskal, S., & Yang, S. J. (2022).** *Alert-Driven Attack Graph Generation Using S-PDFA (SAGE).* IEEE TDSC, 19(2), 731-746. https://doi.org/10.1109/TDSC.2021.3117348
67. **van Ede, T., Aghakhani, H., Spahn, N., Bortolameotti, R., Cova, M., et al. (2022).** *DEEPCASE: Semi-Supervised Contextual Analysis of Security Events.* IEEE S&P 2022, 522-539. https://doi.org/10.1109/SP46214.2022.9833671
68. **Liu, Y., Shu, X., Sun, Y., Jang, J., & Mittal, P. (2022).** *RAPID: Real-Time Alert Investigation with Context-aware Prioritization for Efficient Threat Discovery.* ACSAC 2022. https://doi.org/10.1145/3564625.3567997
69. **Xie, J., Li, S., Yun, X., Yin, T., Xu, H., & Sun, P. (2025).** *Traffic2Chain: Revealing Covert Multi-Step Attacks Through Unsupervised Traffic Behaviour Correlation.* IEEE TIFS. https://doi.org/10.1109/TIFS.2025.3601396
70. **Liu, Y., Ruan, G., Luo, Z., Zhang, S., Liu, D., et al. (2025).** *DeepDRAC: Disposition Recommendation for Alert Clusters Based on Security Event Patterns.* IEEE TIFS. https://doi.org/10.1109/TIFS.2025.3580337
71. **Liu, Y., Xu, Z., Luo, Z., Shang, J., Zhang, S., et al. (2025).** *MuSAR: Multi-Step Attack Reconstruction from Lightweight Security Logs via Event-Level Semantic Association in Multi-Host Environments.* RAID 2025. https://doi.org/10.1109/RAID67961.2025.00038
72. **Wu, W., Qiao, W., Li, T., Feng, Y., Ma, Z., Ma, J., & Liu, Y. (2026).** *Cutting the Fuse: Actionable APT Attack Blocking in Provenance-based IDS (ProvX).* USENIX Security 26 / arXiv:2410.14441. https://arxiv.org/abs/2410.14441
73. **Huang, Z., Soliman, H., Paul, S., & Xu, K. S. (2022).** *A Mutually Exciting Latent Space Hawkes Process Model for Continuous-time Networks.* UAI 2022. https://arxiv.org/abs/2205.09263
74. **Daniel, N., Kaiser, F. K., Giladi, S., Sharabi, S., et al. (2024).** *Labeling NIDS Rules with MITRE ATT&CK Techniques: Machine Learning vs. Large Language Models.* arXiv:2412.10978. https://arxiv.org/abs/2412.10978
75. **Ning, P., Cui, Y., & Reeves, D. S. (2002).** *Constructing Attack Scenarios through Correlation of Intrusion Alerts.* ACM CCS 2002, 245-254. https://doi.org/10.1145/586110.586144
76. **Landauer, M., Skopik, F., & Wurzenberger, M. (2024).** *Introducing a New Alert Data Set for Multi-Step Attack Analysis (AIT-ADS).* ACM CSET 2024 / arXiv:2308.12627. https://arxiv.org/abs/2308.12627 (DOI: https://doi.org/10.1145/3675741.3675748)
77. **Freitas, S., Kalajdjieski, J., Gharib, A., & McCann, R. (2025).** *AI-Driven Guided Response for Security Operation Centers with Microsoft Copilot for Security (GUIDE Dataset).* WWW '25 / arXiv:2407.09017. https://arxiv.org/abs/2407.09017
78. **Open Cybersecurity Schema Framework (OCSF) & Suricata EVE JSON / Community ID Specifications:** https://schema.ocsf.io/ · https://suricata.readthedocs.io/en/latest/output/eve-json.html · https://github.com/corelight/community-id-spec
