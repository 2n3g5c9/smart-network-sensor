"""Shared capture presets and cross-capture benchmark runners for NIDS notebooks."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Final

import numpy as np
import polars as pl
from numpy.typing import NDArray
from sklearn.metrics import roc_auc_score

from smart_network_sensor._validation import Frequency, with_date_column
from smart_network_sensor.anomalies import (
    aggregate_meta_alerts,
    detect_anomalies,
    summarize_meta_alerts,
)
from smart_network_sensor.conformal import ConformalConfig, detect_conformal_anomalies
from smart_network_sensor.correlation import (
    correlate_episodes,
    score_alert_risk,
    summarize_episodes,
)
from smart_network_sensor.model import (
    QuantileTrainingConfig,
    TrainingConfig,
    predict_forecaster,
    train_forecaster,
    train_quantile_forecaster,
)
from smart_network_sensor.parsers import (
    parse_sotm34,
    parse_threatglass,
    parse_usma_cdx,
    resolve_data_path,
)
from smart_network_sensor.reporting import QuantileSplitEvaluation, evaluate_quantile_split
from smart_network_sensor.timeseries import (
    SupervisedSplit,
    aggregate_by_sid,
    prepare_forecast_split,
    scale_series,
    select_top_sids,
    series_to_supervised,
)


@dataclass(frozen=True)
class CaptureSpec:
    """Reproducible pipeline configuration for a bundled NIDS capture."""

    name: str
    parser: Callable[[Path], pl.DataFrame]
    data_rel: str
    n_sids: int
    lookback: int
    train_ratio: float
    val_ratio: float
    regime_aware: bool
    max_epochs: int
    patience: int
    risk_threshold: float
    time_threshold: timedelta
    theta_seconds: float
    alpha: float = 0.02
    seed: int = 42
    mask_outages: bool = True
    min_outage_buckets: int = 24
    outage_spans: tuple[tuple[datetime, datetime, str], ...] = ()
    rationale: str = ""

    @property
    def forecast_config(self) -> QuantileTrainingConfig:
        """Build the Huber-quantile training configuration for this capture."""
        return QuantileTrainingConfig(
            max_epochs=self.max_epochs,
            patience=self.patience,
            seed=self.seed,
        )

    @property
    def conformal_config(self) -> ConformalConfig:
        """Build the exact pooled BH-FDR + direct conformal e-value configuration."""
        return ConformalConfig(
            alpha=self.alpha,
            regime_aware=self.regime_aware,
            combination="e_value",
            fdr_control="bh",
            calibration_mode="pooled",
        )


@dataclass(frozen=True)
class CaptureBenchmarkRun:
    """Fitted forecasting artifacts for a single capture used across benchmark sections."""

    spec: CaptureSpec
    alerts: pl.DataFrame
    freq: Frequency
    top_sids: list[str]
    split: SupervisedSplit
    eval_res: QuantileSplitEvaluation
    lstm_pred: NDArray[np.float64]


DEFAULT_LSTM_CONFIG: Final[TrainingConfig] = TrainingConfig(
    max_epochs=250,
    neurons=50,
    batch_size=72,
    patience=35,
    seed=42,
)

CAPTURE_PRESETS: Final[dict[str, CaptureSpec]] = {
    "sotm34": CaptureSpec(
        name="SotM34",
        parser=parse_sotm34,
        data_rel="data/sotm34",
        n_sids=50,
        lookback=24,
        train_ratio=0.50,
        val_ratio=0.15,
        regime_aware=True,
        max_epochs=600,
        patience=60,
        risk_threshold=0.65,
        time_threshold=timedelta(minutes=15),
        theta_seconds=1350.0,
        outage_spans=(
            (datetime(2005, 3, 2, 0), datetime(2005, 3, 11, 10), "9.5d sensor blackout"),
        ),
        rationale=(
            "Top-50 causal SIDs, 24h diurnal window with causal blackout masking (>=24h), "
            "exact pooled conformal + CUSUM, and directed RBA + GraphWeaver correlation."
        ),
    ),
    "threatglass": CaptureSpec(
        name="Threatglass",
        parser=parse_threatglass,
        data_rel="data/threatglass_samples",
        n_sids=100,
        lookback=14,
        train_ratio=0.50,
        val_ratio=0.15,
        regime_aware=False,
        max_epochs=600,
        patience=60,
        risk_threshold=0.70,
        time_threshold=timedelta(hours=6),
        theta_seconds=32400.0,
        rationale=(
            "Daily buckets (pooled conformal m_eff > 4,000), 14d lookback, causal DNS/UPnP "
            "hub exclusion + span-capped joint Time-Cosine prevents 200+ host black-hole chaining."
        ),
    ),
    "usma_cdx": CaptureSpec(
        name="USMA CDX",
        parser=parse_usma_cdx,
        data_rel="data/data_capture_from_NSA",
        n_sids=100,
        lookback=12,
        train_ratio=0.45,
        val_ratio=0.25,
        regime_aware=True,
        max_epochs=1000,
        patience=80,
        risk_threshold=0.52,
        time_threshold=timedelta(minutes=15),
        theta_seconds=1350.0,
        outage_spans=(
            (datetime(2009, 11, 8, 18), datetime(2009, 11, 9, 8), "14h overnight pause"),
        ),
        rationale=(
            "Compact 93h exercise: 25% validation (~20h) keeps diurnal buffers active; "
            "periodicity + multicast damping crushes 29.6s PIM hellos while fan-in lifts ClamAV."
        ),
    ),
}

DEFAULT_CAPTURES: Final[tuple[CaptureSpec, ...]] = (
    CAPTURE_PRESETS["sotm34"],
    CAPTURE_PRESETS["threatglass"],
    CAPTURE_PRESETS["usma_cdx"],
)


def _format_window_delta(delta: timedelta) -> str:
    total_minutes = int(delta.total_seconds() // 60)
    if total_minutes >= 60 and total_minutes % 60 == 0:
        return f"{total_minutes // 60}h"
    return f"{total_minutes}m"


def summarize_capture_config(spec: CaptureSpec) -> pl.DataFrame:
    """Return a key-value configuration table for a single capture notebook."""
    test_pct = round(100.0 * (1.0 - spec.train_ratio - spec.val_ratio))
    split_txt = (
        f"{round(100.0 * spec.train_ratio)}% train / "
        f"{round(100.0 * spec.val_ratio)}% val / {test_pct}% test"
    )
    regime_txt = (
        "Diurnal (active 08\u201319h / quiet 20\u201307h)"
        if spec.regime_aware
        else "Pooled (daily)"
    )
    rows = [
        ("Dataset path", spec.data_rel),
        ("Monitored top SIDs", f"Top {spec.n_sids:,} (selected strictly on train horizon)"),
        ("Lookback & split", f"{spec.lookback} buckets · {split_txt}"),
        (
            "Forecaster budget",
            f"max_epochs={spec.max_epochs:,}, patience={spec.patience}, seed={spec.seed}",
        ),
        (
            "Conformal detector",
            f"pooled exact finite-sample, \u03b1={spec.alpha:g}, direct e-value + CUSUM, "
            f"BH-FDR, {regime_txt}",
        ),
        (
            "Episode correlation",
            f"directed RBA risk ≥ {spec.risk_threshold:.2f} (P1 floor=0.00), "
            f"joint Δt + θ·d_cos ≤ {_format_window_delta(spec.time_threshold)}, "
            f"θ={spec.theta_seconds:,.0f}s, auto hub suppression",
        ),
    ]
    if spec.rationale:
        rows.append(("Tuning rationale", spec.rationale))
    return pl.DataFrame(rows, schema=["Parameter", "Setting"], orient="row")


def capture_presets_table(specs: Sequence[CaptureSpec] = DEFAULT_CAPTURES) -> pl.DataFrame:
    """Summarize capture-specific hyperparameters side-by-side for cross-capture benchmarks."""
    rows = [
        {
            "Capture": spec.name,
            "Top SIDs": spec.n_sids,
            "Lookback": spec.lookback,
            "Train / Val / Test": (
                f"{round(100.0 * spec.train_ratio)} / "
                f"{round(100.0 * spec.val_ratio)} / "
                f"{round(100.0 * (1.0 - spec.train_ratio - spec.val_ratio))}%"
            ),
            "Diurnal Regime": "Yes" if spec.regime_aware else "No (daily)",
            "Risk Threshold": spec.risk_threshold,
            "Episode Δt": _format_window_delta(spec.time_threshold),
        }
        for spec in specs
    ]
    return pl.DataFrame(rows)


def fit_capture_runs(
    specs: Sequence[CaptureSpec] = DEFAULT_CAPTURES,
    *,
    lstm_config: TrainingConfig = DEFAULT_LSTM_CONFIG,
) -> list[CaptureBenchmarkRun]:
    """Fit QuantileForecaster and LSTMForecaster on identical leak-free splits."""
    runs: list[CaptureBenchmarkRun] = []
    for spec in specs:
        alerts = spec.parser(resolve_data_path(spec.data_rel))
        _, freq = aggregate_by_sid(alerts)
        top_df, top_sids = select_top_sids(
            alerts,
            freq,
            spec.n_sids,
            train_ratio=spec.train_ratio,
            val_ratio=spec.val_ratio,
            lookback=spec.lookback,
        )
        scaler, split = prepare_forecast_split(
            top_df,
            top_sids,
            lookback=spec.lookback,
            train_ratio=spec.train_ratio,
            val_ratio=spec.val_ratio,
            mask_outages=spec.mask_outages,
            min_outage_buckets=spec.min_outage_buckets,
        )

        q_res = train_quantile_forecaster(
            split.train_x,
            split.train_y,
            val_x=split.val_x,
            val_y=split.val_y,
            sample_weights=split.train_weights,
            config=spec.forecast_config,
        )

        # Fit LSTMForecaster on the same training horizon and score on the identical test slice
        raw_matrix = top_df.select(top_sids).to_numpy()
        test_start = split.test_index[0]
        train_end_pos = len(split.train_y) + spec.lookback
        mm_scaler, _ = scale_series(raw_matrix[:train_end_pos])
        mm_scaled = np.asarray(mm_scaler.transform(raw_matrix), dtype=np.float64)
        mm_sup = series_to_supervised(mm_scaled, top_sids, n_in=1, n_out=1, dropnan=True).to_numpy()
        n_feat = len(top_sids)
        sup_dates = top_df["Date"].slice(1)
        val_start = split.val_index[0] if split.val_index is not None else test_start
        train_mask = (sup_dates < val_start).to_numpy()
        val_mask = ((sup_dates >= val_start) & (sup_dates < test_start)).to_numpy()
        test_mask = (sup_dates >= test_start).to_numpy()

        lstm_train_x = np.ascontiguousarray(mm_sup[train_mask, :-n_feat].reshape((-1, 1, n_feat)))
        lstm_train_y = np.ascontiguousarray(mm_sup[train_mask, -n_feat:])
        has_val = bool(val_mask.any())
        lstm_val_x = (
            np.ascontiguousarray(mm_sup[val_mask, :-n_feat].reshape((-1, 1, n_feat)))
            if has_val
            else None
        )
        lstm_val_y = np.ascontiguousarray(mm_sup[val_mask, -n_feat:]) if has_val else None
        lstm_test_x = np.ascontiguousarray(mm_sup[test_mask, :-n_feat].reshape((-1, 1, n_feat)))

        lstm_res = train_forecaster(
            lstm_train_x,
            lstm_train_y,
            val_x=lstm_val_x,
            val_y=lstm_val_y,
            config=lstm_config,
        )
        lstm_pred = np.asarray(
            mm_scaler.inverse_transform(predict_forecaster(lstm_res.model, lstm_test_x)),
            dtype=np.float64,
        )

        eval_res = evaluate_quantile_split(
            q_res.model,
            split,
            scaler,
            top_sids,
            extra_predictions={"LSTMForecaster": lstm_pred},
        )
        runs.append(
            CaptureBenchmarkRun(
                spec=spec,
                alerts=alerts,
                freq=freq,
                top_sids=top_sids,
                split=split,
                eval_res=eval_res,
                lstm_pred=lstm_pred,
            )
        )
    return runs


def summarize_forecast_benchmark(runs: Sequence[CaptureBenchmarkRun]) -> pl.DataFrame:
    """Compile cross-capture test RMSE and tail-coverage metrics from fitted benchmark runs."""
    schema: dict[str, pl.DataType] = {
        "Capture": pl.String(),
        "Freq": pl.String(),
        "Quantile RMSE": pl.Float64(),
        "LSTM RMSE": pl.Float64(),
        "Persistence RMSE": pl.Float64(),
        "Train Median RMSE": pl.Float64(),
        "Skill vs. LSTM (%)": pl.Float64(),
        "q99 Coverage (%)": pl.Float64(),
        "ACI-CQR q99 (%)": pl.Float64(),
    }
    if not runs:
        return pl.DataFrame(schema=schema)
    rows: list[dict[str, object]] = []
    for run in runs:
        rmse_by_model = dict(
            zip(
                run.eval_res.baselines["Model"].to_list(),
                run.eval_res.baselines["RMSE"].to_list(),
                strict=True,
            )
        )
        q99_row = run.eval_res.quantile_calibration.filter(pl.col("Quantile") == "q99").row(
            0, named=True
        )
        q_rmse = float(rmse_by_model["QuantileForecaster (q50)"])
        lstm_rmse = float(rmse_by_model["LSTMForecaster"])
        skill_vs_lstm = 100.0 * (1.0 - q_rmse / lstm_rmse) if lstm_rmse > 0.0 else 0.0
        rows.append(
            {
                "Capture": run.spec.name,
                "Freq": run.freq,
                "Quantile RMSE": q_rmse,
                "LSTM RMSE": lstm_rmse,
                "Persistence RMSE": float(rmse_by_model["Persistence y(t-1)"]),
                "Train Median RMSE": float(rmse_by_model["Train Median"]),
                "Skill vs. LSTM (%)": round(skill_vs_lstm, 1),
                "q99 Coverage (%)": float(q99_row["Empirical (%)"]),
                "ACI-CQR q99 (%)": float(q99_row.get("ACI-CQR (%)", q99_row["Empirical (%)"])),
            }
        )
    return pl.DataFrame(rows, schema=schema)


def evaluate_correlation_ablation(runs: Sequence[CaptureBenchmarkRun]) -> pl.DataFrame:
    """Compare legacy 3-sigma, per-SID exp-tail conformal, and exact pooled GraphWeaver."""
    schema: dict[str, pl.DataType] = {
        "Capture": pl.String(),
        "Pipeline": pl.String(),
        "Flagged SIDs": pl.Int64(),
        "Extrapolated": pl.Int64(),
        "Risk AUROC": pl.Float64(),
        "Output Units": pl.Int64(),
        "Max Hosts": pl.Int64(),
        "Multi-Stage": pl.Int64(),
        "Compression (%)": pl.Float64(),
        "Priority-1 Recall (%)": pl.Float64(),
    }
    if not runs:
        return pl.DataFrame(schema=schema)
    rows: list[dict[str, object]] = []
    for run in runs:
        spec = run.spec
        test_start = run.split.test_index[0]

        lstm_pred_df = with_date_column(run.split.test_index, run.lstm_pred, run.top_sids)
        legacy_anoms = detect_anomalies(run.eval_res.test_actual, lstm_pred_df, run.freq)
        legacy_meta = aggregate_meta_alerts(run.alerts, legacy_anoms)
        legacy_sum = summarize_meta_alerts(run.alerts, legacy_meta, test_start=test_start)

        test_alerts = run.alerts.filter(pl.col("Date") >= test_start)
        p1_mask = np.asarray(
            (test_alerts["Priority"].cast(pl.String) == "1").fill_null(False).to_numpy(),
            dtype=bool,
        )
        p1_test_total = int(p1_mask.sum())
        has_both_classes = 0 < p1_test_total < len(p1_mask)

        p1_legacy_retained = 0
        if not legacy_meta.is_empty():
            p1_rows = legacy_meta.filter(pl.col("Priority") == "1")
            if not p1_rows.is_empty():
                p1_dates = p1_rows["Date"].explode().unique()
                p1_legacy_retained = int(
                    test_alerts.filter(
                        (pl.col("Priority").cast(pl.String) == "1")
                        & pl.col("Date").is_in(p1_dates.implode())
                    ).height
                )
        p1_legacy_recall = (
            100.0 * p1_legacy_retained / p1_test_total if p1_test_total > 0 else 100.0
        )

        legacy_max_hosts = (
            max(
                (
                    len(set(s) | set(d))
                    for s, d in zip(
                        legacy_meta["IPsrc"].to_list(),
                        legacy_meta["IPdst"].to_list(),
                        strict=True,
                    )
                ),
                default=0,
            )
            if not legacy_meta.is_empty()
            else 0
        )

        rows.append(
            {
                "Capture": spec.name,
                "Pipeline": "Legacy (LSTM + 3-sigma + meta-alerts)",
                "Flagged SIDs": len(legacy_anoms),
                "Extrapolated": 0,
                "Risk AUROC": None,
                "Output Units": legacy_sum.meta_alert_count,
                "Max Hosts": legacy_max_hosts,
                "Multi-Stage": 0,
                "Compression (%)": round(legacy_sum.compression_ratio, 2),
                "Priority-1 Recall (%)": round(p1_legacy_recall, 2),
            }
        )

        variants: tuple[tuple[str, ConformalConfig, bool, bool], ...] = (
            (
                f"Per-SID Conformal (exp-tail BH \u03b1={spec.alpha:g}) + Unguarded Corr",
                ConformalConfig(
                    alpha=spec.alpha,
                    regime_aware=spec.regime_aware,
                    combination="harmonic",
                    fdr_control="bh",
                    calibration_mode="per_sid",
                ),
                False,
                False,
            ),
            (
                f"Pooled Conformal (exact BH + E/CUSUM \u03b1={spec.alpha:g}) + GraphWeaver",
                spec.conformal_config,
                True,
                True,
            ),
        )

        for label, c_cfg, hub_guard, joint_metric in variants:
            conf = detect_conformal_anomalies(
                run.eval_res.test_actual,
                run.eval_res.test_forecast,
                run.freq,
                cal_actual=run.eval_res.val_actual,
                cal_predicted=run.eval_res.val_forecast,
                config=c_cfg,
            )
            risk = score_alert_risk(run.alerts, sid_p_values=conf.sid_p_values, freq=run.freq)
            test_risk = (
                run.alerts.with_columns(risk.alias("_r"))
                .filter(pl.col("Date") >= test_start)["_r"]
                .to_numpy()
            )
            auroc_val = (
                round(float(roc_auc_score(p1_mask, test_risk)), 4) if has_both_classes else None
            )
            eps = correlate_episodes(
                run.alerts,
                risk_scores=risk,
                anomalies=conf.anomalies,
                test_start=test_start,
                risk_threshold=spec.risk_threshold,
                time_threshold=spec.time_threshold,
                theta_seconds=spec.theta_seconds,
                suppress_special_ips=hub_guard,
                suppress_infra_hubs=hub_guard,
                joint_time_cosine=joint_metric,
            )
            ep_sum = summarize_episodes(run.alerts, eps, test_start=test_start)
            rows.append(
                {
                    "Capture": spec.name,
                    "Pipeline": label,
                    "Flagged SIDs": len(conf.anomalies),
                    "Extrapolated": conf.extrapolated_flag_count,
                    "Risk AUROC": auroc_val,
                    "Output Units": ep_sum.episode_count,
                    "Max Hosts": ep_sum.max_episode_hosts,
                    "Multi-Stage": ep_sum.multi_stage_episodes,
                    "Compression (%)": round(ep_sum.compression_ratio, 2),
                    "Priority-1 Recall (%)": round(ep_sum.priority1_recall, 2),
                }
            )
    return pl.DataFrame(rows, schema=schema)
