"""Regime-aware online conformal anomaly calibration for multivariate NIDS series."""

import math
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Final, Literal

import numpy as np
import polars as pl
from numpy.typing import NDArray

from smart_network_sensor.anomalies import (
    AnomalyWindow,
    _validate_frequency,
    _validate_positive_int,
)
from smart_network_sensor.model import QuantileForecast
from smart_network_sensor.timeseries import Frequency

type PValueCombination = Literal["harmonic", "fisher"]
type FDRControl = Literal["none", "bh"]

_VALID_COMBINATIONS: Final[tuple[PValueCombination, ...]] = ("harmonic", "fisher")
_VALID_FDR_CONTROLS: Final[tuple[FDRControl, ...]] = ("none", "bh")
_QUIET_REGIME: Final[int] = 0
_ACTIVE_REGIME: Final[int] = 1


def _validate_probability(value: float, name: str) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(value)
        or not 0.0 < float(value) < 1.0
    ):
        msg = f"{name} must be a finite probability strictly in (0, 1), got {value!r}"
        raise ValueError(msg)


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

    def __post_init__(self) -> None:
        _validate_probability(self.alpha, "alpha")
        if self.freeze_alpha is not None:
            _validate_probability(self.freeze_alpha, "freeze_alpha")
        _validate_decay(self.decay)
        if not isinstance(self.regime_aware, bool):
            msg = f"regime_aware must be a bool, got {self.regime_aware!r}"
            raise ValueError(msg)
        _validate_positive_int(self.min_regime_samples, "min_regime_samples")
        _validate_positive_int(self.max_history, "max_history")
        if self.combination not in _VALID_COMBINATIONS:
            msg = f"combination must be one of {_VALID_COMBINATIONS}, got {self.combination!r}"
            raise ValueError(msg)
        if self.fdr_control not in _VALID_FDR_CONTROLS:
            msg = f"fdr_control must be one of {_VALID_FDR_CONTROLS}, got {self.fdr_control!r}"
            raise ValueError(msg)


_DEFAULT_CONFORMAL_CONFIG: Final[ConformalConfig] = ConformalConfig()


@dataclass(frozen=True)
class ConformalResult:
    """Detected anomaly windows and calibrated per-SID and global conformal p-values."""

    anomalies: dict[str, list[AnomalyWindow]]
    sid_p_values: pl.DataFrame
    global_p_values: pl.Series
    nonconformity_scores: pl.DataFrame


def _validate_actual_frame(
    frame: pl.DataFrame, name: str
) -> tuple[NDArray[np.float64], pl.Series, list[str]]:
    if "Date" not in frame.columns or not isinstance(frame.schema["Date"], pl.Datetime):
        actual_dtype = frame.schema.get("Date", "missing")
        msg = f"{name} must contain a Datetime 'Date' column, got {actual_dtype}"
        raise TypeError(msg)
    dt_series = frame["Date"]
    if (
        dt_series.null_count() > 0
        or not dt_series.is_sorted()
        or dt_series.n_unique() != len(dt_series)
    ):
        msg = (
            f"{name} 'Date' column must be strictly increasing without duplicate or null timestamps"
        )
        raise ValueError(msg)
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

    if "Date" not in predicted.columns or not isinstance(predicted.schema["Date"], pl.Datetime):
        pred_dtype = predicted.schema.get("Date", "missing")
        msg = f"{subject}_predicted must contain a Datetime 'Date' column, got {pred_dtype}"
        raise TypeError(msg)
    if predicted.shape != actual.shape:
        msg = (
            f"Shape mismatch between {subject}_actual {actual.shape} "
            f"and {subject}_predicted {predicted.shape}"
        )
        raise ValueError(msg)
    if actual.columns != predicted.columns:
        msg = f"Column mismatch between {subject}_actual and {subject}_predicted"
        raise ValueError(msg)
    if not dt_series.equals(predicted["Date"]):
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


def _weighted_conformal_pvalue(score: float, history: deque[float], decay: float) -> float:
    if not math.isfinite(score) or score <= 0.0:
        return 1.0
    m = len(history)
    if m == 0:
        return math.exp(-min(score, 60.0))

    hist_arr = np.fromiter(history, dtype=np.float64, count=m)
    weights = decay ** np.arange(m - 1, -1, -1, dtype=np.float64)
    w_sum = float(weights.sum())
    s_max = float(hist_arr.max())

    if score <= s_max:
        exceed_w = float(weights[hist_arr >= score].sum())
        return float(min(1.0, (1.0 + exceed_w) / (w_sum + 1.0)))

    pos = hist_arr[hist_arr > 0.0]
    pos_std = float(pos.std()) if pos.size >= 2 else 0.0
    all_std = float(hist_arr.std()) if m >= 2 else 0.0
    scale = max(pos_std, all_std, 1.0)
    tail = math.exp(-min((score - s_max) / scale, 60.0))
    return float((1.0 / (w_sum + 1.0)) * tail)


def _exact_chi2_even_sf(stat: float, n_features: int) -> float:
    """Exact survival function of Chi-Squared(df=2 * n_features) via Erlang Poisson sum."""
    if stat <= 0.0:
        return 1.0
    half_x = 0.5 * stat
    if half_x > 700.0:
        return 0.0
    # Compute sum_{r=0}^{F-1} exp(-half_x) * half_x^r / r! stably in log-space
    log_term = -half_x
    total = math.exp(log_term)
    for r in range(1, n_features):
        log_term += math.log(half_x) - math.log(r)
        if log_term > -745.0:
            total += math.exp(log_term)
    return float(min(1.0, max(0.0, total)))


def _combine_pvalues(
    p_matrix: NDArray[np.float64],
    method: PValueCombination,
) -> NDArray[np.float64]:
    n_rows, n_cols = p_matrix.shape
    if n_rows == 0 or n_cols == 0:
        return np.ones(n_rows, dtype=np.float64)

    clamped = np.clip(p_matrix, 1e-12, 1.0)
    if method == "harmonic":
        hmp = float(n_cols) / np.sum(1.0 / clamped, axis=1)
        return np.ascontiguousarray(np.clip(hmp, 0.0, 1.0), dtype=np.float64)

    stats = -2.0 * np.sum(np.log(clamped), axis=1)
    active_counts = np.sum(p_matrix < 1.0 - 1e-12, axis=1)
    combined = [
        1.0
        if int(active_counts[row_idx]) == 0
        else _exact_chi2_even_sf(float(stats[row_idx]), int(active_counts[row_idx]))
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


def detect_conformal_anomalies(
    actual: pl.DataFrame,
    predicted: pl.DataFrame | QuantileForecast,
    freq: Frequency,
    *,
    cal_actual: pl.DataFrame | None = None,
    cal_predicted: pl.DataFrame | QuantileForecast | None = None,
    config: ConformalConfig = _DEFAULT_CONFORMAL_CONFIG,
) -> ConformalResult:
    """Detect per-SID anomaly windows using causal regime-aware conformal p-values."""
    _validate_frequency(freq)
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
        global_vals = (
            np.ones(len(test_dates), dtype=np.float64)
            if len(test_dates) > 0
            else np.empty(0, dtype=np.float64)
        )
        return ConformalResult(
            anomalies={},
            sid_p_values=empty_frame,
            global_p_values=pl.Series("global_p_value", global_vals, dtype=pl.Float64),
            nonconformity_scores=empty_frame,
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

    n_test, n_sids = scores_test.shape
    p_matrix = np.ones((n_test, n_sids), dtype=np.float64)
    freeze_threshold = config.alpha if config.freeze_alpha is None else config.freeze_alpha
    min_window = timedelta(hours=1) if freq == "h" else timedelta(days=1)
    test_timestamps: list[datetime] = test_dates.to_list()
    cal_timestamps: list[datetime] = cal_dates.to_list() if cal_dates is not None else []

    anomalies: dict[str, list[AnomalyWindow]] = {}

    for col_idx in range(n_sids):
        pooled_buf: deque[float] = deque(maxlen=config.max_history)
        regime_bufs: dict[int, deque[float]] = {
            0: deque(maxlen=config.max_history),
            1: deque(maxlen=config.max_history),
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
            pval = _weighted_conformal_pvalue(score, active_buf, config.decay)
            p_matrix[row_idx, col_idx] = pval

            # Anomaly-gated online update prevents sustained attacks from inflating thresholds
            if math.isfinite(score) and pval > freeze_threshold:
                pooled_buf.append(score)
                regime_bufs[reg].append(score)

    if config.fdr_control == "bh":
        flag_matrix = _benjamini_hochberg_mask(p_matrix, scores_test, config.alpha)
    else:
        flag_matrix = (p_matrix <= config.alpha) & (scores_test > 0.0)

    # Build half-open [start, end) windows strictly on positive anomalous surges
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

    global_p = _combine_pvalues(p_matrix, config.combination)
    date_frame = test_dates.alias("Date").to_frame()
    sid_p_values = pl.concat(
        [date_frame, pl.from_numpy(p_matrix, schema=sid_cols)],
        how="horizontal",
    )
    nonconformity_scores = pl.concat(
        [date_frame, pl.from_numpy(scores_test, schema=sid_cols)],
        how="horizontal",
    )
    return ConformalResult(
        anomalies=anomalies,
        sid_p_values=sid_p_values,
        global_p_values=pl.Series("global_p_value", global_p, dtype=pl.Float64),
        nonconformity_scores=nonconformity_scores,
    )
