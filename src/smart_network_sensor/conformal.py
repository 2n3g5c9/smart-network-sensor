"""Regime-aware online conformal anomaly calibration, direct conformal e-values, and CUSUM."""

import math
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Final, Literal

import numpy as np
import polars as pl
from numpy.typing import NDArray

from smart_network_sensor._validation import (
    Frequency,
    validate_datetime_column,
    validate_frequency,
    validate_positive_float,
    validate_positive_int,
    validate_probability,
    with_date_column,
)
from smart_network_sensor.anomalies import AnomalyWindow
from smart_network_sensor.model import QuantileForecast

type PValueCombination = Literal["harmonic", "wilson_harmonic", "fisher", "e_value"]
type FDRControl = Literal["none", "bh", "ebh"]
type CalibrationMode = Literal["per_sid", "pooled"]

_VALID_COMBINATIONS: Final[tuple[PValueCombination, ...]] = (
    "harmonic",
    "wilson_harmonic",
    "fisher",
    "e_value",
)
_VALID_FDR_CONTROLS: Final[tuple[FDRControl, ...]] = ("none", "bh", "ebh")
_VALID_CALIBRATION_MODES: Final[tuple[CalibrationMode, ...]] = ("per_sid", "pooled")
_QUIET_REGIME: Final[int] = 0
_ACTIVE_REGIME: Final[int] = 1


def _validate_decay(value: float) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(value)
        or not 0.0 < float(value) <= 1.0
    ):
        msg = f"decay must be in (0, 1], got {value!r}"
        raise ValueError(msg)


@dataclass(frozen=True)
class ConformalConfig:
    """Configuration for online regime-aware conformal anomaly detection."""

    alpha: float = 0.02
    freeze_alpha: float | None = None
    decay: float = 0.99
    regime_aware: bool = True
    min_regime_samples: int = 8
    max_history: int = 256
    combination: PValueCombination = "harmonic"
    fdr_control: FDRControl = "none"
    calibration_mode: CalibrationMode = "per_sid"
    e_power: float = 1.5
    e_baseline: float = 0.05

    def __post_init__(self) -> None:
        validate_probability(self.alpha, "alpha")
        if self.freeze_alpha is not None:
            validate_probability(self.freeze_alpha, "freeze_alpha")
        _validate_decay(self.decay)
        if not isinstance(self.regime_aware, bool):
            msg = f"regime_aware must be a bool, got {self.regime_aware!r}"
            raise ValueError(msg)
        validate_positive_int(self.min_regime_samples, "min_regime_samples")
        validate_positive_int(self.max_history, "max_history")
        if self.combination not in _VALID_COMBINATIONS:
            msg = f"combination must be one of {_VALID_COMBINATIONS}, got {self.combination!r}"
            raise ValueError(msg)
        if self.fdr_control not in _VALID_FDR_CONTROLS:
            msg = f"fdr_control must be one of {_VALID_FDR_CONTROLS}, got {self.fdr_control!r}"
            raise ValueError(msg)
        if self.calibration_mode not in _VALID_CALIBRATION_MODES:
            msg = (
                f"calibration_mode must be one of {_VALID_CALIBRATION_MODES}, "
                f"got {self.calibration_mode!r}"
            )
            raise ValueError(msg)
        validate_positive_float(self.e_power, "e_power")
        validate_positive_float(self.e_baseline, "e_baseline")


_DEFAULT_CONFORMAL_CONFIG: Final[ConformalConfig] = ConformalConfig()


@dataclass(frozen=True)
class ConformalResult:
    """Detected anomaly windows, calibrated conformal p-values, direct e-values, and CUSUM."""

    anomalies: dict[str, list[AnomalyWindow]]
    sid_p_values: pl.DataFrame
    global_p_values: pl.Series
    nonconformity_scores: pl.DataFrame
    sid_e_values: pl.DataFrame
    global_e_values: pl.Series
    cusum_e_values: pl.Series
    extrapolated_flag_count: int = 0
    min_effective_calibration: float = 0.0


def _validate_actual_frame(
    frame: pl.DataFrame, name: str
) -> tuple[NDArray[np.float64], pl.Series, list[str]]:
    dt_series = validate_datetime_column(frame, name, strict_monotonic=True)
    sid_cols = [col for col in frame.columns if col != "Date"]
    if frame.is_empty() or not sid_cols:
        return np.empty((len(frame), len(sid_cols)), dtype=np.float64), dt_series, sid_cols
    values = np.asarray(
        frame.select(pl.col(sid_cols).cast(pl.Float64)).to_numpy(order="c"),
        dtype=np.float64,
    )
    return values, dt_series, sid_cols


def _compute_upper_scores(
    actual: pl.DataFrame,
    predicted: pl.DataFrame | QuantileForecast,
    *,
    subject: str,
) -> NDArray[np.float64]:
    actual_arr, dt_series, sid_cols = _validate_actual_frame(actual, f"{subject}_actual")
    if actual.is_empty() or not sid_cols:
        return np.empty(actual_arr.shape, dtype=np.float64)

    if isinstance(predicted, QuantileForecast):
        if predicted.median.shape != actual_arr.shape:
            msg = (
                f"Shape mismatch between {subject}_actual {actual_arr.shape} "
                f"and QuantileForecast {predicted.median.shape}"
            )
            raise ValueError(msg)
        upper_candidates = [idx for idx, level in enumerate(predicted.levels) if level > 0.5]
        upper_idx = upper_candidates[0] if upper_candidates else -1
        q_upper = predicted.quantiles[:, :, upper_idx]
        q_top = predicted.quantiles[:, :, -1]
        spread = np.maximum(q_top - predicted.median, 1.0)
        with np.errstate(invalid="ignore"):
            raw_excess = np.maximum(0.0, actual_arr - q_upper)
            return np.ascontiguousarray(raw_excess / spread, dtype=np.float64)

    pred_dates = validate_datetime_column(predicted, f"{subject}_predicted", strict_monotonic=False)
    if predicted.shape != actual.shape:
        msg = (
            f"Shape mismatch between {subject}_actual {actual.shape} "
            f"and {subject}_predicted {predicted.shape}"
        )
        raise ValueError(msg)
    if actual.columns != predicted.columns:
        msg = f"Column mismatch between {subject}_actual and {subject}_predicted"
        raise ValueError(msg)
    if not dt_series.equals(pred_dates):
        msg = f"Date mismatch between {subject}_actual and {subject}_predicted"
        raise ValueError(msg)

    pred_arr = np.asarray(
        predicted.select(pl.col(sid_cols).cast(pl.Float64)).to_numpy(order="c"),
        dtype=np.float64,
    )
    with np.errstate(invalid="ignore"):
        raw_excess = np.maximum(0.0, actual_arr - pred_arr)
        denom = np.sqrt(np.maximum(pred_arr, 1.0))
        return np.ascontiguousarray(raw_excess / denom, dtype=np.float64)


def _regime_id(ts: datetime, *, freq: Frequency, enabled: bool) -> int:
    if not enabled or freq != "h":
        return _QUIET_REGIME
    return _ACTIVE_REGIME if 8 <= ts.hour < 20 else _QUIET_REGIME


def _e_transform_scalar(score: float, *, baseline: float, power: float) -> float:
    if not math.isfinite(score) or score <= 0.0:
        return baseline
    return baseline + (score**power)


def _e_transform_array(
    scores: NDArray[np.float64], *, baseline: float, power: float
) -> NDArray[np.float64]:
    safe = np.where(np.isfinite(scores) & (scores > 0.0), scores, 0.0)
    return baseline + np.power(safe, power)


def _weighted_conformal_pvalue_and_evalue(
    score: float,
    history: deque[float],
    decay: float,
    *,
    e_baseline: float,
    e_power: float,
) -> tuple[float, float, float]:
    """Return ``(p_value, e_value, eff_w_sum)`` for per-SID calibration mode."""
    m = len(history)
    if m == 0:
        if not math.isfinite(score) or score <= 0.0:
            return 1.0, 1.0, 0.0
        return math.exp(-min(score, 60.0)), 1.0, 0.0

    hist_arr = np.fromiter(history, dtype=np.float64, count=m)
    weights = decay ** np.arange(m - 1, -1, -1, dtype=np.float64)
    w_sum = float(weights.sum())

    g_test = _e_transform_scalar(score, baseline=e_baseline, power=e_power)
    g_hist = _e_transform_array(hist_arr, baseline=e_baseline, power=e_power)
    g_wsum = float(np.dot(weights, g_hist))
    e_val = (w_sum + 1.0) * g_test / (g_test + g_wsum)

    if not math.isfinite(score) or score <= 0.0:
        return 1.0, float(e_val), w_sum

    s_max = float(hist_arr.max())
    if score <= s_max:
        exceed_w = float(weights[hist_arr >= score].sum())
        return float(min(1.0, (1.0 + exceed_w) / (w_sum + 1.0))), float(e_val), w_sum

    pos = hist_arr[hist_arr > 0.0]
    pos_std = float(pos.std()) if pos.size >= 2 else 0.0
    all_std = float(hist_arr.std()) if m >= 2 else 0.0
    scale = max(pos_std, all_std, 1.0)
    tail = math.exp(-min((score - s_max) / scale, 60.0))
    return float((1.0 / (w_sum + 1.0)) * tail), float(e_val), w_sum


def _exact_chi2_even_sf(stat: float, n_features: int) -> float:
    """Exact survival function of Chi-Squared(df=2 * n_features) via Erlang Poisson sum."""
    if stat <= 0.0:
        return 1.0
    half_x = 0.5 * stat
    if half_x > 700.0 and half_x > float(n_features) * 4.0:
        return 0.0
    log_term = -half_x
    total = math.exp(log_term) if log_term > -745.0 else 0.0
    for r in range(1, n_features):
        log_term += math.log(half_x) - math.log(r)
        if log_term > -745.0:
            total += math.exp(log_term)
    return float(min(1.0, max(0.0, total)))


def _combine_global_pvalues(
    p_matrix: NDArray[np.float64],
    global_e_arr: NDArray[np.float64],
    method: PValueCombination,
) -> NDArray[np.float64]:
    n_rows, n_cols = p_matrix.shape
    if n_rows == 0 or n_cols == 0:
        return np.ones(n_rows, dtype=np.float64)

    if method == "e_value":
        safe_e = np.maximum(global_e_arr, 1e-12)
        return np.ascontiguousarray(np.clip(1.0 / safe_e, 0.0, 1.0), dtype=np.float64)

    clamped = np.clip(p_matrix, 1e-12, 1.0)
    if method == "harmonic":
        hmp = float(n_cols) / np.sum(1.0 / clamped, axis=1)
        return np.ascontiguousarray(np.clip(hmp, 0.0, 1.0), dtype=np.float64)

    if method == "wilson_harmonic":
        raw_hmp = float(n_cols) / np.sum(1.0 / clamped, axis=1)
        factor = 1.0 if n_cols <= 1 else (math.log(float(n_cols)) + 0.874)
        return np.ascontiguousarray(np.clip(raw_hmp * factor, 0.0, 1.0), dtype=np.float64)

    stats = -2.0 * np.sum(np.log(clamped), axis=1)
    combined = [
        1.0 if float(stats[row_idx]) <= 0.0 else _exact_chi2_even_sf(float(stats[row_idx]), n_cols)
        for row_idx in range(n_rows)
    ]
    return np.ascontiguousarray(combined, dtype=np.float64)


def _benjamini_hochberg_mask(
    p_matrix: NDArray[np.float64],
    scores_matrix: NDArray[np.float64],
    alpha: float,
) -> NDArray[np.bool_]:
    """Return per-(row, SID) anomaly mask applying Benjamini-Hochberg across SIDs per timestep."""
    n_rows, n_cols = p_matrix.shape
    mask = np.zeros((n_rows, n_cols), dtype=bool)
    if n_rows == 0 or n_cols == 0:
        return mask

    thresholds = (np.arange(1, n_cols + 1, dtype=np.float64) / float(n_cols)) * alpha
    for row_idx in range(n_rows):
        row_p = p_matrix[row_idx]
        order = np.argsort(row_p, kind="mergesort")
        sorted_p = row_p[order]
        passed = np.nonzero(sorted_p <= thresholds)[0]
        if passed.size > 0:
            cutoff = int(passed[-1]) + 1
            selected = order[:cutoff]
            mask[row_idx, selected] = scores_matrix[row_idx, selected] > 0.0
    return mask


def _e_bh_mask(
    e_matrix: NDArray[np.float64],
    scores_matrix: NDArray[np.float64],
    alpha: float,
) -> NDArray[np.bool_]:
    """Return per-(row, SID) mask applying e-BH (Wang & Ramdas 2022, JRSS-B).

    Guarantees FDR <= ``alpha`` under arbitrary cross-SID dependence.
    """
    n_rows, n_cols = e_matrix.shape
    mask = np.zeros((n_rows, n_cols), dtype=bool)
    if n_rows == 0 or n_cols == 0:
        return mask

    thresholds = float(n_cols) / (np.arange(1, n_cols + 1, dtype=np.float64) * alpha)
    for row_idx in range(n_rows):
        row_e = e_matrix[row_idx]
        order = np.argsort(-row_e, kind="mergesort")
        sorted_e = row_e[order]
        passed = np.nonzero(sorted_e >= thresholds)[0]
        if passed.size > 0:
            cutoff = int(passed[-1]) + 1
            selected = order[:cutoff]
            mask[row_idx, selected] = scores_matrix[row_idx, selected] > 0.0
    return mask


def _run_per_sid_calibration(
    scores_test: NDArray[np.float64],
    test_timestamps: list[datetime],
    cal_scores: NDArray[np.float64] | None,
    cal_timestamps: list[datetime],
    *,
    freq: Frequency,
    config: ConformalConfig,
    freeze_threshold: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], float]:
    n_test, n_sids = scores_test.shape
    p_matrix = np.ones((n_test, n_sids), dtype=np.float64)
    e_matrix = np.ones((n_test, n_sids), dtype=np.float64)
    floor_matrix = np.zeros((n_test, n_sids), dtype=np.float64)
    min_w_sum = float("inf")

    for col_idx in range(n_sids):
        pooled_buf: deque[float] = deque(maxlen=config.max_history)
        regime_bufs: dict[int, deque[float]] = {
            _QUIET_REGIME: deque(maxlen=config.max_history),
            _ACTIVE_REGIME: deque(maxlen=config.max_history),
        }

        if cal_scores is not None:
            for row_idx, ts in enumerate(cal_timestamps):
                val = float(cal_scores[row_idx, col_idx])
                if math.isfinite(val):
                    pooled_buf.append(val)
                    reg = _regime_id(ts, freq=freq, enabled=config.regime_aware)
                    regime_bufs[reg].append(val)

        for row_idx, ts in enumerate(test_timestamps):
            score = float(scores_test[row_idx, col_idx])
            reg = _regime_id(ts, freq=freq, enabled=config.regime_aware)
            active_buf = (
                regime_bufs[reg]
                if config.regime_aware and len(regime_bufs[reg]) >= config.min_regime_samples
                else pooled_buf
            )
            pval, eval_s, w_sum = _weighted_conformal_pvalue_and_evalue(
                score,
                active_buf,
                config.decay,
                e_baseline=config.e_baseline,
                e_power=config.e_power,
            )
            p_matrix[row_idx, col_idx] = pval
            e_matrix[row_idx, col_idx] = eval_s
            floor_matrix[row_idx, col_idx] = 1.0 / (w_sum + 1.0)
            min_w_sum = min(min_w_sum, w_sum)

            # Anomaly-gated online update prevents sustained attacks from inflating thresholds
            if math.isfinite(score) and pval > freeze_threshold:
                pooled_buf.append(score)
                regime_bufs[reg].append(score)

    return p_matrix, e_matrix, floor_matrix, (0.0 if not math.isfinite(min_w_sum) else min_w_sum)


def _run_pooled_calibration(
    scores_test: NDArray[np.float64],
    test_timestamps: list[datetime],
    cal_scores: NDArray[np.float64] | None,
    cal_timestamps: list[datetime],
    *,
    freq: Frequency,
    config: ConformalConfig,
    freeze_threshold: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], float]:
    """Cross-channel panel/regime conformal calibration with exact finite-sample ranks.

    Pools standardized nonconformity scores across all ``K`` channels within each regime
    buffer (weighted by bucket age ``decay``), expanding the effective calibration sample
    size ``K``-fold without any parametric tail extrapolation.
    """
    n_test, n_sids = scores_test.shape
    p_matrix = np.ones((n_test, n_sids), dtype=np.float64)
    e_matrix = np.ones((n_test, n_sids), dtype=np.float64)
    floor_matrix = np.zeros((n_test, n_sids), dtype=np.float64)
    min_w_sum = float("inf")

    pooled_rows: deque[NDArray[np.float64]] = deque(maxlen=config.max_history)
    regime_rows: dict[int, deque[NDArray[np.float64]]] = {
        _QUIET_REGIME: deque(maxlen=config.max_history),
        _ACTIVE_REGIME: deque(maxlen=config.max_history),
    }

    if cal_scores is not None:
        for row_idx, ts in enumerate(cal_timestamps):
            row_copy = np.asarray(cal_scores[row_idx], dtype=np.float64).copy()
            pooled_rows.append(row_copy)
            reg = _regime_id(ts, freq=freq, enabled=config.regime_aware)
            regime_rows[reg].append(row_copy)

    for row_idx, ts in enumerate(test_timestamps):
        reg = _regime_id(ts, freq=freq, enabled=config.regime_aware)
        active_buf = (
            regime_rows[reg]
            if config.regime_aware and len(regime_rows[reg]) >= config.min_regime_samples
            else pooled_rows
        )
        row_test = scores_test[row_idx]
        n_buckets = len(active_buf)

        if n_buckets == 0:
            floor_matrix[row_idx, :] = 1.0
            min_w_sum = min(min_w_sum, 0.0)
            clean_row = np.where(np.isfinite(row_test), row_test, np.nan)
            pooled_rows.append(clean_row)
            regime_rows[reg].append(clean_row)
            continue

        row_arr = np.vstack(list(active_buf))  # (n_buckets, n_sids)
        bucket_weights = config.decay ** np.arange(n_buckets - 1, -1, -1, dtype=np.float64)
        flat_scores = row_arr.ravel()
        flat_weights = np.repeat(bucket_weights, n_sids)
        finite_mask = np.isfinite(flat_scores)
        flat_scores = flat_scores[finite_mask]
        flat_weights = flat_weights[finite_mask]

        if flat_scores.size == 0:
            floor_matrix[row_idx, :] = 1.0
            min_w_sum = min(min_w_sum, 0.0)
            continue

        w_sum = float(flat_weights.sum())
        min_w_sum = min(min_w_sum, w_sum)
        exact_floor = 1.0 / (w_sum + 1.0)
        floor_matrix[row_idx, :] = exact_floor

        pos_mask = flat_scores > 0.0
        pos_scores = flat_scores[pos_mask]
        pos_weights = flat_weights[pos_mask]

        # Non-positive calibration scores map to e_baseline, so np.power only runs on positive tail
        g_cal_wsum = config.e_baseline * w_sum
        if pos_scores.size > 0:
            g_cal_wsum += float(np.dot(pos_weights, np.power(pos_scores, config.e_power)))

        g_test = _e_transform_array(row_test, baseline=config.e_baseline, power=config.e_power)
        e_matrix[row_idx, :] = (w_sum + 1.0) * g_test / (g_test + g_cal_wsum)

        test_pos_indices = np.flatnonzero(np.isfinite(row_test) & (row_test > 0.0))
        if test_pos_indices.size > 0:
            if pos_scores.size > 0:
                order = np.argsort(pos_scores, kind="mergesort")
                s_sorted = pos_scores[order]
                rev_cum_w = np.cumsum(pos_weights[order][::-1])[::-1]
                for col_idx in test_pos_indices:
                    sc = float(row_test[col_idx])
                    pos = int(np.searchsorted(s_sorted, sc, side="left"))
                    exceed_w = float(rev_cum_w[pos]) if pos < len(rev_cum_w) else 0.0
                    p_matrix[row_idx, col_idx] = min(1.0, (1.0 + exceed_w) / (w_sum + 1.0))
            else:
                p_matrix[row_idx, test_pos_indices] = exact_floor

        # Row-level anomaly-gated online update: skip updating calibration buffers on
        # sensor-wide anomalous buckets (and mask extreme e-BH-level spikes) without
        # amputating the normal upper tail of individual channels.
        row_global_e = float(np.mean(e_matrix[row_idx]))
        spike_cap = float(n_sids) / freeze_threshold
        if row_global_e < (1.0 / freeze_threshold):
            clean_update = np.where(
                np.isfinite(row_test) & (e_matrix[row_idx] < spike_cap),
                row_test,
                np.nan,
            )
            if np.isfinite(clean_update).any():
                pooled_rows.append(clean_update)
                regime_rows[reg].append(clean_update)

    return p_matrix, e_matrix, floor_matrix, (0.0 if not math.isfinite(min_w_sum) else min_w_sum)


def detect_conformal_anomalies(
    actual: pl.DataFrame,
    predicted: pl.DataFrame | QuantileForecast,
    freq: Frequency,
    *,
    cal_actual: pl.DataFrame | None = None,
    cal_predicted: pl.DataFrame | QuantileForecast | None = None,
    config: ConformalConfig = _DEFAULT_CONFORMAL_CONFIG,
) -> ConformalResult:
    """Detect per-SID anomaly windows using causal regime-aware conformal p- and e-values."""
    validate_frequency(freq)
    if (cal_actual is None) != (cal_predicted is None):
        msg = "cal_actual and cal_predicted must either both be provided or both be None"
        raise ValueError(msg)

    scores_test = _compute_upper_scores(actual, predicted, subject="test")
    test_dates = actual["Date"]
    sid_cols = [col for col in actual.columns if col != "Date"]

    if actual.is_empty() or not sid_cols:
        empty_schema: dict[str, pl.DataType] = {
            "Date": test_dates.dtype,
            **{col: pl.Float64() for col in sid_cols},
        }
        empty_frame = (
            pl.DataFrame({"Date": test_dates})
            if len(test_dates) > 0
            else pl.DataFrame(schema=empty_schema)
        )
        ones_vals = (
            np.ones(len(test_dates), dtype=np.float64)
            if len(test_dates) > 0
            else np.empty(0, dtype=np.float64)
        )
        return ConformalResult(
            anomalies={},
            sid_p_values=empty_frame,
            global_p_values=pl.Series("global_p_value", ones_vals, dtype=pl.Float64),
            nonconformity_scores=empty_frame,
            sid_e_values=empty_frame,
            global_e_values=pl.Series("global_e_value", ones_vals, dtype=pl.Float64),
            cusum_e_values=pl.Series("cusum_e_value", ones_vals, dtype=pl.Float64),
            extrapolated_flag_count=0,
            min_effective_calibration=0.0,
        )

    cal_scores: NDArray[np.float64] | None = None
    cal_dates: pl.Series | None = None
    if cal_actual is not None and cal_predicted is not None:
        cal_sid_cols = [col for col in cal_actual.columns if col != "Date"]
        if sid_cols != cal_sid_cols:
            msg = "Column mismatch between actual and cal_actual"
            raise ValueError(msg)
        cal_scores = _compute_upper_scores(cal_actual, cal_predicted, subject="cal")
        cal_dates = cal_actual["Date"]

    n_test, _ = scores_test.shape
    freeze_threshold = config.alpha if config.freeze_alpha is None else config.freeze_alpha
    min_window = timedelta(hours=1) if freq == "h" else timedelta(days=1)
    test_timestamps: list[datetime] = test_dates.to_list()
    cal_timestamps: list[datetime] = cal_dates.to_list() if cal_dates is not None else []

    if config.calibration_mode == "pooled":
        p_matrix, e_matrix, floor_matrix, min_eff_m = _run_pooled_calibration(
            scores_test,
            test_timestamps,
            cal_scores,
            cal_timestamps,
            freq=freq,
            config=config,
            freeze_threshold=freeze_threshold,
        )
    else:
        p_matrix, e_matrix, floor_matrix, min_eff_m = _run_per_sid_calibration(
            scores_test,
            test_timestamps,
            cal_scores,
            cal_timestamps,
            freq=freq,
            config=config,
            freeze_threshold=freeze_threshold,
        )

    if config.fdr_control == "bh":
        flag_matrix = _benjamini_hochberg_mask(p_matrix, scores_test, config.alpha)
    elif config.fdr_control == "ebh":
        flag_matrix = _e_bh_mask(e_matrix, scores_test, config.alpha)
    else:
        flag_matrix = (p_matrix <= config.alpha) & (scores_test > 0.0)

    extrapolated_flags = (
        0
        if config.calibration_mode == "pooled" or config.fdr_control == "ebh"
        else int((flag_matrix & (p_matrix < floor_matrix - 1e-12)).sum())
    )

    anomalies: dict[str, list[AnomalyWindow]] = {}
    for col_idx, sid in enumerate(sid_cols):
        sid_windows: list[AnomalyWindow] = []
        pos = 0
        while pos < n_test:
            if bool(flag_matrix[pos, col_idx]):
                start_ts = test_timestamps[pos]
                last_pos = pos
                while last_pos + 1 < n_test and bool(flag_matrix[last_pos + 1, col_idx]):
                    last_pos += 1
                end_ts = test_timestamps[last_pos] + min_window
                sid_windows.append(AnomalyWindow(start=start_ts, end=end_ts))
                pos = last_pos + 1
            else:
                pos += 1

        if sid_windows:
            anomalies[sid] = sid_windows

    # Sensor-wide average conformal e-value (exact E[E_bar] <= 1 under arbitrary dependence)
    # and anytime-valid Conformal CUSUM e-detector with safe betting (Vovk et al. 2024; Shin 2024):
    # E_bet = 0.5 + 0.5 * E_bar strictly preserves E[E_bet] <= 1 and prevents zero-collapse.
    global_e = np.ascontiguousarray(np.mean(e_matrix, axis=1), dtype=np.float64)
    cusum_e = np.ones(n_test, dtype=np.float64)
    running_m = 1.0
    for row_idx in range(n_test):
        e_bet = 0.5 + 0.5 * float(global_e[row_idx])
        running_m = min(1e12, max(1.0, running_m) * e_bet)
        cusum_e[row_idx] = running_m

    global_p = _combine_global_pvalues(p_matrix, global_e, config.combination)
    return ConformalResult(
        anomalies=anomalies,
        sid_p_values=with_date_column(test_dates, p_matrix, sid_cols),
        global_p_values=pl.Series("global_p_value", global_p, dtype=pl.Float64),
        nonconformity_scores=with_date_column(test_dates, scores_test, sid_cols),
        sid_e_values=with_date_column(test_dates, e_matrix, sid_cols),
        global_e_values=pl.Series("global_e_value", global_e, dtype=pl.Float64),
        cusum_e_values=pl.Series("cusum_e_value", cusum_e, dtype=pl.Float64),
        extrapolated_flag_count=extrapolated_flags,
        min_effective_calibration=min_eff_m,
    )
