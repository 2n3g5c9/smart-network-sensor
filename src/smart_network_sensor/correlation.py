"""Multi-scale Risk-Based Alerting (RBA) and Time-Cosine episode correlation."""

import html
import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Final

import numpy as np
import polars as pl

from smart_network_sensor.anomalies import (
    AnomalyWindow,
    _is_missing,
    _summarize_hosts_and_ports,
    _validate_frequency,
    _validate_positive_int,
)
from smart_network_sensor.timeseries import Frequency

EPISODE_COLUMNS: Final[tuple[str, ...]] = (
    "start_time",
    "end_time",
    "alert_count",
    "priority1_count",
    "max_risk",
    "min_priority",
    "sid_sequence",
    "descriptions",
    "flows",
    "Date",
    "IPsrc",
    "Psrc",
    "IPdst",
    "Pdst",
)

_REQUIRED_CORRELATION_COLUMNS: Final[tuple[str, ...]] = (
    "Date",
    "SID",
    "Description",
    "Priority",
    "IPsrc",
    "Psrc",
    "IPdst",
    "Pdst",
)
_PRIORITY_SCORES: Final[dict[str, float]] = {
    "1": 1.0,
    "2": 0.65,
    "3": 0.30,
    "4": 0.10,
}
_POLARS_FREQ: Final[dict[Frequency, str]] = {"D": "1d", "h": "1h"}
_FLOW_STRUCT: Final[pl.Struct] = pl.Struct(
    {
        "IPsrc": pl.String(),
        "IPdst": pl.String(),
        "Pdst": pl.String(),
    }
)


def _validate_non_negative_float(value: float, name: str) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(value)
        or value < 0.0
    ):
        msg = f"{name} must be a finite non-negative number, got {value!r}"
        raise ValueError(msg)


@dataclass(frozen=True)
class RiskWeights:
    """Module weights for five-hypothesis continuous alert risk prioritization."""

    variety_1h: float = 0.44
    accumulation_1m: float = 0.24
    rule_level: float = 0.12
    rarity_1d: float = 0.10
    conformal_surprise: float = 0.10

    def __post_init__(self) -> None:
        _validate_non_negative_float(self.variety_1h, "variety_1h")
        _validate_non_negative_float(self.accumulation_1m, "accumulation_1m")
        _validate_non_negative_float(self.rule_level, "rule_level")
        _validate_non_negative_float(self.rarity_1d, "rarity_1d")
        _validate_non_negative_float(self.conformal_surprise, "conformal_surprise")
        total = (
            self.variety_1h
            + self.accumulation_1m
            + self.rule_level
            + self.rarity_1d
            + self.conformal_surprise
        )
        if total <= 0.0:
            msg = "Sum of RiskWeights must be strictly positive"
            raise ValueError(msg)

    def normalized(self) -> tuple[float, float, float, float, float]:
        """Return unit-sum weights across the five risk hypotheses."""
        total = (
            self.variety_1h
            + self.accumulation_1m
            + self.rule_level
            + self.rarity_1d
            + self.conformal_surprise
        )
        return (
            self.variety_1h / total,
            self.accumulation_1m / total,
            self.rule_level / total,
            self.rarity_1d / total,
            self.conformal_surprise / total,
        )


_DEFAULT_RISK_WEIGHTS: Final[RiskWeights] = RiskWeights()


@dataclass(frozen=True)
class EpisodeSummary:
    """Compression, host attribution, and Priority-1 recall metrics for correlated episodes."""

    raw_test_alerts: int
    escalated_alerts: int
    episode_count: int
    compression_ratio: float
    priority1_test_alerts: int
    priority1_retained_alerts: int
    priority1_recall: float
    spotted_machines: int
    spotted_ports: int
    most_aggressive_machines: list[str]
    most_targeted_machines: list[str]

    def to_frame(self) -> pl.DataFrame:
        """Convert episode summary metrics into a two-column Polars DataFrame."""
        esc_pct = (
            100.0 * self.escalated_alerts / self.raw_test_alerts
            if self.raw_test_alerts > 0
            else 0.0
        )
        rows = [
            ("Test-horizon raw alerts", f"{self.raw_test_alerts:,}"),
            (
                "Escalated alerts",
                f"{self.escalated_alerts:,} ({esc_pct:.1f}% of test)",
            ),
            ("Correlated attack episodes", f"{self.episode_count:,}"),
            ("Alert-to-episode compression", f"{self.compression_ratio:.2f}%"),
            (
                "Priority-1 recall",
                f"{self.priority1_recall:.2f}% "
                f"({self.priority1_retained_alerts:,}/{self.priority1_test_alerts:,})",
            ),
            ("Spotted machines", f"{self.spotted_machines:,}"),
            ("Spotted ports", f"{self.spotted_ports:,}"),
            (
                "Most aggressive machines",
                ", ".join(self.most_aggressive_machines) or "-",
            ),
            (
                "Most targeted machines",
                ", ".join(self.most_targeted_machines) or "-",
            ),
        ]
        return pl.DataFrame(rows, schema=["Metric", "Value"], orient="row")

    def _repr_html_(self) -> str:
        frame = self.to_frame()
        body = "".join(
            f"<tr><th style='text-align:left;padding:4px 10px'>{html.escape(str(metric))}</th>"
            f"<td style='text-align:left;padding:4px 10px'>{html.escape(str(value))}</td></tr>"
            for metric, value in frame.iter_rows()
        )
        return (
            "<table style='border-collapse:collapse'>"
            "<thead><tr><th style='text-align:left;padding:4px 10px'>Metric</th>"
            "<th style='text-align:left;padding:4px 10px'>Value</th></tr></thead>"
            f"<tbody>{body}</tbody></table>"
        )


def _validate_alerts_for_correlation(alerts: pl.DataFrame) -> None:
    missing = [col for col in _REQUIRED_CORRELATION_COLUMNS if col not in alerts.columns]
    if missing:
        msg = f"alerts is missing required columns: {', '.join(missing)}"
        raise ValueError(msg)
    if not alerts.is_empty() and not isinstance(alerts.schema["Date"], pl.Datetime):
        msg = f"alerts['Date'] must have a datetime dtype, got {alerts.schema['Date']}"
        raise ValueError(msg)


def _subnet24(ip: str) -> str:
    parts = ip.split(".")
    if len(parts) == 4:
        return f"{parts[0]}.{parts[1]}.{parts[2]}"
    return ip


def _port_class(port_str: str | None) -> str:
    if not port_str or not port_str.isdigit():
        return ""
    port = int(port_str)
    if port < 1024:
        return "well_known"
    if port < 49152:
        return "registered"
    return "ephemeral"


def score_alert_risk(
    alerts: pl.DataFrame,
    *,
    sid_p_values: pl.DataFrame | None = None,
    freq: Frequency = "h",
    weights: RiskWeights = _DEFAULT_RISK_WEIGHTS,
) -> pl.Series:
    """Compute continuous ``[0, 1]`` risk scores per alert using five causal RBA signals."""
    _validate_frequency(freq)
    _validate_alerts_for_correlation(alerts)
    if alerts.is_empty():
        return pl.Series("risk_score", [], dtype=pl.Float64)

    w_var, w_acc, w_lvl, w_rar, w_conf = weights.normalized()

    prep = (
        alerts.lazy()
        .with_row_index("_orig_idx")
        .sort("Date", maintain_order=True)
        .select(
            pl.col("_orig_idx"),
            pl.col("Date").dt.epoch("us").fill_null(0).alias("_us"),
            pl.col("Date").dt.truncate(_POLARS_FREQ[freq]).alias("_bucket"),
            pl.col("SID").cast(pl.String).fill_null("").alias("_sid"),
            pl.col("Priority").cast(pl.String).fill_null("4").alias("_prio"),
            pl.col("IPsrc").cast(pl.String).fill_null("").alias("_src"),
            pl.col("IPdst").cast(pl.String).fill_null("").alias("_dst"),
        )
        .collect()
    )

    order = prep["_orig_idx"].to_numpy().astype(np.intp)
    us_times = prep["_us"].to_numpy()
    buckets: list[datetime | None] = prep["_bucket"].to_list()
    sids: list[str] = prep["_sid"].to_list()
    prios: list[str] = prep["_prio"].to_list()
    srcs: list[str] = prep["_src"].to_list()
    dsts: list[str] = prep["_dst"].to_list()

    pval_lookup: dict[tuple[datetime, str], float] = {}
    if sid_p_values is not None and not sid_p_values.is_empty():
        p_dates: list[datetime] = sid_p_values["Date"].to_list()
        p_sid_cols = [col for col in sid_p_values.columns if col != "Date"]
        if p_sid_cols:
            p_arr = np.asarray(
                sid_p_values.select(pl.col(p_sid_cols).cast(pl.Float64)).to_numpy(order="c"),
                dtype=np.float64,
            )
            for col_i, sid_key in enumerate(p_sid_cols):
                for row_i, ts_key in enumerate(p_dates):
                    val = float(p_arr[row_i, col_i])
                    if math.isfinite(val):
                        pval_lookup[(ts_key, sid_key)] = val

    n_rows = len(prep)
    sorted_scores = np.zeros(n_rows, dtype=np.float64)

    win_1m_us = 60 * 1_000_000
    win_1h_us = 3600 * 1_000_000
    inv_win_1m = 1.0 / float(win_1m_us)
    inv_win_1h = 1.0 / float(win_1h_us)
    left_1m = 0
    left_1h = 0

    # O(1) exact triangle-kernel accumulators: sum(1 - (t - t_k) / W) = cnt - (t * cnt - tsum) / W
    host_1m_cnt: Counter[str] = Counter()
    host_1m_tsum: defaultdict[str, int] = defaultdict(int)
    host_sid_cnt: dict[str, dict[str, int]] = defaultdict(dict)
    host_sid_last_us: dict[str, dict[str, int]] = defaultdict(dict)

    # Historical bucket rarity updates strictly at bucket transitions to prevent burst inversion
    prior_bucket_total = 0
    sid_prior_buckets: Counter[str] = Counter()
    current_bucket = buckets[0]
    current_bucket_sids: set[str] = set()

    def _triangle_acc(ip: str, now_us: int) -> float:
        cnt = host_1m_cnt.get(ip, 0)
        if cnt <= 1:
            return 1.0
        return max(1.0, float(cnt) - float(now_us * cnt - host_1m_tsum[ip]) * inv_win_1m)

    def _triangle_variety(ip: str, now_us: int) -> float:
        last_map = host_sid_last_us.get(ip)
        if not last_map or len(last_map) <= 1:
            return 1.0
        return max(
            1.0,
            sum(max(0.0, 1.0 - float(now_us - ts_k) * inv_win_1h) for ts_k in last_map.values()),
        )

    for idx in range(n_rows):
        t_us = int(us_times[idx])
        b_ts = buckets[idx]
        sid = sids[idx]
        src = srcs[idx]
        dst = dsts[idx]

        if b_ts != current_bucket:
            prior_bucket_total += 1
            for seen_sid in current_bucket_sids:
                sid_prior_buckets[seen_sid] += 1
            current_bucket = b_ts
            current_bucket_sids.clear()
        if sid:
            current_bucket_sids.add(sid)

        # Update 1-minute triangle-weighted host accumulation across involved IPs
        while t_us - int(us_times[left_1m]) >= win_1m_us:
            old_t = int(us_times[left_1m])
            old_src = srcs[left_1m]
            old_dst = dsts[left_1m]
            if old_src:
                host_1m_cnt[old_src] -= 1
                host_1m_tsum[old_src] -= old_t
            if old_dst and old_dst != old_src:
                host_1m_cnt[old_dst] -= 1
                host_1m_tsum[old_dst] -= old_t
            left_1m += 1

        if src:
            host_1m_cnt[src] += 1
            host_1m_tsum[src] += t_us
        if dst and dst != src:
            host_1m_cnt[dst] += 1
            host_1m_tsum[dst] += t_us

        # Update 1-hour triangle-weighted host rule variety across involved IPs
        while t_us - int(us_times[left_1h]) >= win_1h_us:
            old_src = srcs[left_1h]
            old_dst = dsts[left_1h]
            old_sid = sids[left_1h]
            if old_sid:
                if old_src:
                    s_map = host_sid_cnt[old_src]
                    if s_map[old_sid] <= 1:
                        del s_map[old_sid]
                        host_sid_last_us[old_src].pop(old_sid, None)
                    else:
                        s_map[old_sid] -= 1
                if old_dst and old_dst != old_src:
                    d_map = host_sid_cnt[old_dst]
                    if d_map[old_sid] <= 1:
                        del d_map[old_sid]
                        host_sid_last_us[old_dst].pop(old_sid, None)
                    else:
                        d_map[old_sid] -= 1
            left_1h += 1

        if sid:
            if src:
                s_map = host_sid_cnt[src]
                s_map[sid] = s_map.get(sid, 0) + 1
                host_sid_last_us[src][sid] = t_us
            if dst and dst != src:
                d_map = host_sid_cnt[dst]
                d_map[sid] = d_map.get(sid, 0) + 1
                host_sid_last_us[dst][sid] = t_us

        # 1. Variety (1h triangle-weighted distinct SIDs on either involved host)
        v_eff = max(
            _triangle_variety(src, t_us) if src else 1.0,
            _triangle_variety(dst, t_us) if dst else 1.0,
        )
        s_var = 1.0 - 1.0 / (1.0 + 0.8 * max(0.0, v_eff - 1.0))

        # 2. Accumulation (1m triangle-weighted burst mass on either involved host)
        a_eff = max(
            _triangle_acc(src, t_us) if src else 1.0,
            _triangle_acc(dst, t_us) if dst else 1.0,
        )
        s_acc = 1.0 - 1.0 / (1.0 + math.log1p(max(0.0, a_eff - 1.0)))

        # 3. Rule severity level
        s_lvl = _PRIORITY_SCORES.get(prios[idx], 0.10)

        # 4. Historical active-bucket rarity (immune to local burst multiplicity)
        if prior_bucket_total == 0:
            s_rar = 0.5
        else:
            s_rar = 1.0 - (sid_prior_buckets[sid] / prior_bucket_total)

        # 5. Conformal forecast surprise (falls back to historical rarity for unmodeled rare SIDs)
        pval = pval_lookup.get((b_ts, sid)) if b_ts is not None else None
        s_conf = (1.0 - pval) if pval is not None else s_rar

        sorted_scores[idx] = (
            w_var * s_var + w_acc * s_acc + w_lvl * s_lvl + w_rar * s_rar + w_conf * s_conf
        )

    restored = np.empty(n_rows, dtype=np.float64)
    restored[order] = np.clip(sorted_scores, 0.0, 1.0)
    return pl.Series("risk_score", restored, dtype=pl.Float64)


def _build_entity_embedding(
    ip_src: str,
    ip_dst: str,
    p_dst: str | None,
    sid: str,
    classification: str,
) -> dict[str, float]:
    vec: dict[str, float] = {}
    if ip_src:
        k_src = f"host:{ip_src}"
        vec[k_src] = vec.get(k_src, 0.0) + 1.0
        k_s24 = f"net24:{_subnet24(ip_src)}"
        vec[k_s24] = max(vec.get(k_s24, 0.0), 0.45)
    if ip_dst:
        k_dst = f"host:{ip_dst}"
        vec[k_dst] = vec.get(k_dst, 0.0) + 1.0
        k_d24 = f"net24:{_subnet24(ip_dst)}"
        vec[k_d24] = max(vec.get(k_d24, 0.0), 0.45)
    if sid:
        vec[f"sid:{sid}"] = 0.30
    if classification:
        vec[f"cls:{classification}"] = 0.20
    pcls = _port_class(p_dst)
    if pcls:
        vec[f"pcls:{pcls}"] = 0.15

    norm = math.sqrt(sum(val * val for val in vec.values()))
    if norm > 0.0:
        for key in vec:
            vec[key] /= norm
    return vec


def _cosine_distance(e1: dict[str, float], e2: dict[str, float]) -> float:
    if len(e1) > len(e2):
        e1, e2 = e2, e1
    dot = sum(val * e2.get(key, 0.0) for key, val in e1.items())
    return max(0.0, min(2.0, 1.0 - dot))


def _episode_schema(date_dtype: pl.DataType | None = None) -> dict[str, pl.DataType]:
    resolved_date = date_dtype if isinstance(date_dtype, pl.Datetime) else pl.Datetime("us")
    return {
        "start_time": resolved_date,
        "end_time": resolved_date,
        "alert_count": pl.Int64(),
        "priority1_count": pl.Int64(),
        "max_risk": pl.Float64(),
        "min_priority": pl.String(),
        "sid_sequence": pl.List(pl.String()),
        "descriptions": pl.List(pl.String()),
        "flows": pl.List(_FLOW_STRUCT),
        "Date": pl.List(resolved_date),
        "IPsrc": pl.List(pl.String()),
        "Psrc": pl.List(pl.String()),
        "IPdst": pl.List(pl.String()),
        "Pdst": pl.List(pl.String()),
    }


def _empty_episodes(date_dtype: pl.DataType | None = None) -> pl.DataFrame:
    return pl.DataFrame(schema=_episode_schema(date_dtype))


@dataclass
class _FlowAtom:
    """Micro-cluster of identical (IPsrc, IPdst, Pdst, SID) alerts within delta seconds."""

    start_us: int
    end_us: int
    embedding: dict[str, float]
    row_indices: list[int]


def correlate_episodes(
    alerts: pl.DataFrame,
    *,
    risk_scores: pl.Series | None = None,
    anomalies: Mapping[str, Sequence[AnomalyWindow]] | None = None,
    test_start: datetime | None = None,
    risk_threshold: float = 0.52,
    priority1_floor: float = 0.0,
    time_threshold: timedelta = timedelta(minutes=15),
    theta_seconds: float = 1350.0,
) -> pl.DataFrame:
    """Correlate escalated alerts into multi-step attack episodes via Time-Cosine graphs."""
    _validate_alerts_for_correlation(alerts)
    _validate_non_negative_float(risk_threshold, "risk_threshold")
    _validate_non_negative_float(priority1_floor, "priority1_floor")
    _validate_non_negative_float(theta_seconds, "theta_seconds")
    delta_sec = time_threshold.total_seconds()
    if delta_sec <= 0.0:
        msg = f"time_threshold must be > 0s, got {time_threshold!r}"
        raise ValueError(msg)

    date_dtype = alerts.schema["Date"]
    if alerts.is_empty():
        return _empty_episodes(date_dtype)

    scores = score_alert_risk(alerts) if risk_scores is None else risk_scores
    if len(scores) != len(alerts):
        msg = f"Length mismatch between alerts ({len(alerts)}) and risk_scores ({len(scores)})"
        raise ValueError(msg)

    work_lf = alerts.with_columns(scores.cast(pl.Float64).alias("_risk")).lazy()
    if test_start is not None:
        work_lf = work_lf.filter(pl.col("Date") >= test_start)
    work = work_lf.sort("Date", maintain_order=True).collect()
    if work.is_empty():
        return _empty_episodes(date_dtype)

    # Mark alerts belonging to a spiked SID inside its half-open [window.start, window.end) span
    in_sid_window = np.zeros(len(work), dtype=bool)
    if anomalies:
        dates_s = work["Date"]
        work_sids = work["SID"].cast(pl.String)
        has_no_nulls = dates_s.null_count() == 0
        for anom_sid, windows in anomalies.items():
            sid_str = str(anom_sid)
            for win in windows:
                if _is_missing(win.start) or _is_missing(win.end) or win.end <= win.start:
                    continue
                if has_no_nulls:
                    lo = int(dates_s.search_sorted(win.start, side="left"))
                    hi = int(dates_s.search_sorted(win.end, side="left"))
                    if lo < hi:
                        in_sid_window[lo:hi] |= (
                            work_sids.slice(lo, hi - lo).eq(sid_str).fill_null(False).to_numpy()
                        )
                else:
                    matched = (
                        ((dates_s >= win.start) & (dates_s < win.end) & (work_sids == sid_str))
                        .fill_null(False)
                        .to_numpy()
                    )
                    in_sid_window |= matched

    esc = work.filter(
        (pl.col("_risk") >= risk_threshold)
        | pl.Series("_in_win", in_sid_window)
        | (
            (pl.col("Priority").cast(pl.String) == "1").fill_null(False)
            & (pl.col("_risk") >= priority1_floor)
        )
    )
    if esc.is_empty():
        return _empty_episodes(date_dtype)

    cls_expr = (
        pl.col("Classification").cast(pl.String).fill_null("")
        if "Classification" in esc.columns
        else pl.lit("", dtype=pl.String)
    )
    esc_prep = esc.select(
        pl.col("Date"),
        pl.col("Date").dt.epoch("us").fill_null(0).alias("_us"),
        pl.col("SID").cast(pl.String).fill_null("").alias("_sid"),
        cls_expr.alias("_cls"),
        pl.col("Description").cast(pl.String).alias("_desc"),
        pl.col("Priority").cast(pl.String).alias("_prio"),
        pl.col("IPsrc").cast(pl.String).fill_null("").alias("_src"),
        pl.col("Psrc").cast(pl.String).alias("_psrc"),
        pl.col("IPdst").cast(pl.String).fill_null("").alias("_dst"),
        pl.col("Pdst").cast(pl.String).alias("_pdst"),
        pl.col("_risk"),
    )

    n_esc = len(esc_prep)
    us_arr = esc_prep["_us"].to_numpy()
    delta_us = int(delta_sec * 1_000_000)

    sids_list: list[str] = esc_prep["_sid"].to_list()
    cls_list: list[str] = esc_prep["_cls"].to_list()
    srcs_list: list[str] = esc_prep["_src"].to_list()
    dsts_list: list[str] = esc_prep["_dst"].to_list()
    pdsts_list: list[str | None] = esc_prep["_pdst"].to_list()

    # Step 1: Coalesce identical (IPsrc, IPdst, Pdst, SID) micro-bursts within delta_us
    atoms: list[_FlowAtom] = []
    last_atom_by_key: dict[tuple[str, str, str | None, str], int] = {}

    for idx in range(n_esc):
        t_us = int(us_arr[idx])
        key = (srcs_list[idx], dsts_list[idx], pdsts_list[idx], sids_list[idx])
        atom_idx = last_atom_by_key.get(key)
        if atom_idx is not None and t_us - atoms[atom_idx].end_us < delta_us:
            atoms[atom_idx].end_us = t_us
            atoms[atom_idx].row_indices.append(idx)
        else:
            emb = _build_entity_embedding(
                srcs_list[idx],
                dsts_list[idx],
                pdsts_list[idx],
                sids_list[idx],
                cls_list[idx],
            )
            atoms.append(_FlowAtom(start_us=t_us, end_us=t_us, embedding=emb, row_indices=[idx]))
            last_atom_by_key[key] = len(atoms) - 1

    # Step 2: AlertBERT Time-Cosine graph connected components over atoms
    n_atoms = len(atoms)
    parent = list(range(n_atoms))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    max_cos_dist = delta_sec / theta_seconds if theta_seconds > 0.0 else 2.0
    left_atom = 0
    for i in range(n_atoms):
        ai = atoms[i]
        while left_atom < i and ai.start_us - atoms[left_atom].end_us >= delta_us:
            left_atom += 1
        for j in range(left_atom, i):
            aj = atoms[j]
            time_gap_sec = max(0.0, (ai.start_us - aj.end_us) / 1_000_000.0)
            if time_gap_sec >= delta_sec:
                continue
            cos_dist = _cosine_distance(ai.embedding, aj.embedding)
            if cos_dist < max_cos_dist and max(time_gap_sec, theta_seconds * cos_dist) < delta_sec:
                _union(i, j)

    comp_rows: dict[int, list[int]] = defaultdict(list)
    for atom_idx, atom in enumerate(atoms):
        comp_rows[_find(atom_idx)].extend(atom.row_indices)

    dates_col: list[datetime | None] = esc_prep["Date"].to_list()
    desc_col: list[str | None] = esc_prep["_desc"].to_list()
    prio_col: list[str | None] = esc_prep["_prio"].to_list()
    psrc_col: list[str | None] = esc_prep["_psrc"].to_list()
    esc_risk = np.asarray(esc_prep["_risk"].to_numpy(), dtype=np.float64)

    cols: dict[str, list[object]] = {col: [] for col in EPISODE_COLUMNS}
    for member_indices in comp_rows.values():
        member_indices.sort()
        sid_seq: list[str] = []
        desc_seq: list[str] = []
        desc_seen: set[str] = set()
        flows: set[tuple[str, str, str | None]] = set()
        date_set: set[datetime] = set()
        ip_srcs: set[str] = set()
        p_srcs: set[str] = set()
        ip_dsts: set[str] = set()
        p_dsts: set[str] = set()
        priorities: list[int] = []
        p1_count = 0

        for r_idx in member_indices:
            sid_val = sids_list[r_idx]
            if sid_val and (not sid_seq or sid_seq[-1] != sid_val):
                sid_seq.append(sid_val)
            d_val = desc_col[r_idx]
            if d_val is not None and d_val not in desc_seen:
                desc_seen.add(d_val)
                desc_seq.append(d_val)
            p_val = prio_col[r_idx]
            if p_val is not None:
                if p_val == "1":
                    p1_count += 1
                if p_val.isdigit():
                    priorities.append(int(p_val))

            ts_val = dates_col[r_idx]
            if ts_val is not None:
                date_set.add(ts_val)
            src_val = srcs_list[r_idx]
            dst_val = dsts_list[r_idx]
            ps_str = psrc_col[r_idx]
            pd_str = pdsts_list[r_idx]

            if src_val:
                ip_srcs.add(src_val)
            if ps_str is not None:
                p_srcs.add(ps_str)
            if dst_val:
                ip_dsts.add(dst_val)
            if pd_str is not None:
                p_dsts.add(pd_str)
            if src_val and dst_val:
                flows.add((src_val, dst_val, pd_str))

        min_prio = str(min(priorities)) if priorities else "4"
        max_r = float(esc_risk[member_indices].max())
        sorted_flows = [
            {"IPsrc": s, "IPdst": d, "Pdst": p}
            for s, d, p in sorted(flows, key=lambda f: (f[0], f[1], "" if f[2] is None else f[2]))
        ]
        cols["start_time"].append(dates_col[member_indices[0]])
        cols["end_time"].append(dates_col[member_indices[-1]])
        cols["alert_count"].append(len(member_indices))
        cols["priority1_count"].append(p1_count)
        cols["max_risk"].append(max_r)
        cols["min_priority"].append(min_prio)
        cols["sid_sequence"].append(sid_seq)
        cols["descriptions"].append(desc_seq)
        cols["flows"].append(sorted_flows)
        cols["Date"].append(sorted(date_set))
        cols["IPsrc"].append(sorted(ip_srcs))
        cols["Psrc"].append(sorted(p_srcs))
        cols["IPdst"].append(sorted(ip_dsts))
        cols["Pdst"].append(sorted(p_dsts))

    return pl.DataFrame(cols, schema=_episode_schema(date_dtype)).sort(
        ["max_risk", "alert_count", "start_time"],
        descending=[True, True, False],
        maintain_order=True,
    )


def summarize_episodes(
    raw_alerts: pl.DataFrame,
    episodes: pl.DataFrame,
    *,
    test_start: datetime | None = None,
    top_k: int = 5,
) -> EpisodeSummary:
    """Summarize episode compression ratio, exact Priority-1 recall, and top hosts."""
    _validate_positive_int(top_k, "top_k")

    if raw_alerts.is_empty():
        test_slice = raw_alerts
    elif test_start is not None:
        test_slice = raw_alerts.filter(pl.col("Date") >= test_start)
    else:
        test_slice = raw_alerts.slice(len(raw_alerts) // 2)

    raw_test_alerts = len(test_slice)
    episode_count = len(episodes)
    escalated_alerts = (
        int(episodes["alert_count"].sum())
        if "alert_count" in episodes.columns and episode_count > 0
        else 0
    )
    compression_ratio = (
        max(0.0, 100.0 * (1.0 - episode_count / raw_test_alerts)) if raw_test_alerts > 0 else 0.0
    )

    p1_total = (
        int((test_slice["Priority"].cast(pl.String) == "1").sum())
        if not test_slice.is_empty() and "Priority" in test_slice.columns
        else 0
    )
    p1_retained = (
        min(p1_total, int(episodes["priority1_count"].sum()))
        if p1_total > 0 and episode_count > 0 and "priority1_count" in episodes.columns
        else 0
    )
    p1_recall = (100.0 * p1_retained / p1_total) if p1_total > 0 else 100.0

    if episode_count == 0:
        return EpisodeSummary(
            raw_test_alerts=raw_test_alerts,
            escalated_alerts=0,
            episode_count=0,
            compression_ratio=compression_ratio,
            priority1_test_alerts=p1_total,
            priority1_retained_alerts=0,
            priority1_recall=0.0 if p1_total > 0 else 100.0,
            spotted_machines=0,
            spotted_ports=0,
            most_aggressive_machines=[],
            most_targeted_machines=[],
        )

    spotted_machines, spotted_ports, most_aggressive, most_targeted = _summarize_hosts_and_ports(
        episodes,
        top_k,
    )

    return EpisodeSummary(
        raw_test_alerts=raw_test_alerts,
        escalated_alerts=escalated_alerts,
        episode_count=episode_count,
        compression_ratio=compression_ratio,
        priority1_test_alerts=p1_total,
        priority1_retained_alerts=p1_retained,
        priority1_recall=p1_recall,
        spotted_machines=spotted_machines,
        spotted_ports=spotted_ports,
        most_aggressive_machines=most_aggressive,
        most_targeted_machines=most_targeted,
    )
