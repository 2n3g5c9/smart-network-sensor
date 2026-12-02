"""Multi-scale Risk-Based Alerting (RBA) and Time-Cosine episode correlation."""

import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Final

import numpy as np
import pandas as pd

from smart_network_sensor.anomalies import (
    AnomalyWindow,
    _is_missing,
    _iter_non_null_strings,
    _top_k_by_frequency,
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


def _validate_alerts_for_correlation(alerts: pd.DataFrame) -> None:
    if alerts.columns.has_duplicates:
        msg = "alerts columns must be unique"
        raise ValueError(msg)
    missing = [col for col in _REQUIRED_CORRELATION_COLUMNS if col not in alerts.columns]
    if missing:
        msg = f"alerts is missing required columns: {', '.join(missing)}"
        raise ValueError(msg)
    if not alerts.empty and not pd.api.types.is_datetime64_any_dtype(alerts["Date"]):
        msg = f"alerts['Date'] must have a datetime dtype, got {alerts['Date'].dtype}"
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
    alerts: pd.DataFrame,
    *,
    sid_p_values: pd.DataFrame | None = None,
    freq: Frequency = "h",
    weights: RiskWeights = _DEFAULT_RISK_WEIGHTS,
) -> pd.Series:
    """Compute continuous ``[0, 1]`` risk scores per alert using five causal RBA signals."""
    _validate_frequency(freq)
    _validate_alerts_for_correlation(alerts)
    if alerts.empty:
        return pd.Series(dtype=np.float64, index=alerts.index, name="risk_score")

    w_var, w_acc, w_lvl, w_rar, w_conf = weights.normalized()

    order = np.argsort(alerts["Date"].to_numpy(dtype="datetime64[ns]"), kind="mergesort")
    sorted_df = alerts.iloc[order]

    ns_times = sorted_df["Date"].to_numpy(dtype="datetime64[ns]").astype(np.int64)
    buckets = sorted_df["Date"].dt.floor(freq).tolist()
    sids = [str(v) if not _is_missing(v) else "" for v in sorted_df["SID"]]
    prios = [str(v) if not _is_missing(v) else "4" for v in sorted_df["Priority"]]
    srcs = [str(v) if not _is_missing(v) else "" for v in sorted_df["IPsrc"]]
    dsts = [str(v) if not _is_missing(v) else "" for v in sorted_df["IPdst"]]

    pval_lookup: dict[tuple[pd.Timestamp, str], float] = {}
    if sid_p_values is not None and not sid_p_values.empty:
        p_idx = pd.DatetimeIndex(sid_p_values.index).tolist()
        p_arr = sid_p_values.to_numpy(dtype=np.float64)
        for col_i, col_name in enumerate(sid_p_values.columns):
            sid_key = str(col_name)
            for row_i, ts_key in enumerate(p_idx):
                val = float(p_arr[row_i, col_i])
                if math.isfinite(val):
                    pval_lookup[(ts_key, sid_key)] = val

    n_rows = len(sorted_df)
    sorted_scores = np.zeros(n_rows, dtype=np.float64)

    win_1m_ns = 60 * 1_000_000_000
    win_1h_ns = 3600 * 1_000_000_000
    inv_win_1m = 1.0 / float(win_1m_ns)
    inv_win_1h = 1.0 / float(win_1h_ns)
    left_1m = 0
    left_1h = 0

    # O(1) exact triangle-kernel accumulators: sum(1 - (t - t_k) / W) = cnt - (t * cnt - tsum) / W
    host_1m_cnt: Counter[str] = Counter()
    host_1m_tsum: defaultdict[str, int] = defaultdict(int)
    host_sid_cnt: dict[str, dict[str, int]] = defaultdict(dict)
    host_sid_last_ns: dict[str, dict[str, int]] = defaultdict(dict)

    # Historical bucket rarity updates strictly at bucket transitions to prevent burst inversion
    prior_bucket_total = 0
    sid_prior_buckets: Counter[str] = Counter()
    current_bucket = buckets[0]
    current_bucket_sids: set[str] = set()

    def _triangle_acc(ip: str, now_ns: int) -> float:
        cnt = host_1m_cnt.get(ip, 0)
        if cnt <= 1:
            return 1.0
        return max(1.0, float(cnt) - float(now_ns * cnt - host_1m_tsum[ip]) * inv_win_1m)

    def _triangle_variety(ip: str, now_ns: int) -> float:
        last_map = host_sid_last_ns.get(ip)
        if not last_map or len(last_map) <= 1:
            return 1.0
        return max(
            1.0,
            sum(max(0.0, 1.0 - float(now_ns - ts_k) * inv_win_1h) for ts_k in last_map.values()),
        )

    for idx in range(n_rows):
        t_ns = int(ns_times[idx])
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
        while t_ns - int(ns_times[left_1m]) >= win_1m_ns:
            old_t = int(ns_times[left_1m])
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
            host_1m_tsum[src] += t_ns
        if dst and dst != src:
            host_1m_cnt[dst] += 1
            host_1m_tsum[dst] += t_ns

        # Update 1-hour triangle-weighted host rule variety across involved IPs
        while t_ns - int(ns_times[left_1h]) >= win_1h_ns:
            old_src = srcs[left_1h]
            old_dst = dsts[left_1h]
            old_sid = sids[left_1h]
            if old_sid:
                if old_src:
                    s_map = host_sid_cnt[old_src]
                    if s_map[old_sid] <= 1:
                        del s_map[old_sid]
                        host_sid_last_ns[old_src].pop(old_sid, None)
                    else:
                        s_map[old_sid] -= 1
                if old_dst and old_dst != old_src:
                    d_map = host_sid_cnt[old_dst]
                    if d_map[old_sid] <= 1:
                        del d_map[old_sid]
                        host_sid_last_ns[old_dst].pop(old_sid, None)
                    else:
                        d_map[old_sid] -= 1
            left_1h += 1

        if sid:
            if src:
                s_map = host_sid_cnt[src]
                s_map[sid] = s_map.get(sid, 0) + 1
                host_sid_last_ns[src][sid] = t_ns
            if dst and dst != src:
                d_map = host_sid_cnt[dst]
                d_map[sid] = d_map.get(sid, 0) + 1
                host_sid_last_ns[dst][sid] = t_ns

        # 1. Variety (1h triangle-weighted distinct SIDs on either involved host)
        v_eff = max(
            _triangle_variety(src, t_ns) if src else 1.0,
            _triangle_variety(dst, t_ns) if dst else 1.0,
        )
        s_var = 1.0 - 1.0 / (1.0 + 0.8 * max(0.0, v_eff - 1.0))

        # 2. Accumulation (1m triangle-weighted burst mass on either involved host)
        a_eff = max(
            _triangle_acc(src, t_ns) if src else 1.0,
            _triangle_acc(dst, t_ns) if dst else 1.0,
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
        pval = pval_lookup.get((b_ts, sid))
        s_conf = (1.0 - pval) if pval is not None else s_rar

        sorted_scores[idx] = (
            w_var * s_var + w_acc * s_acc + w_lvl * s_lvl + w_rar * s_rar + w_conf * s_conf
        )

    restored = np.empty(n_rows, dtype=np.float64)
    restored[order] = np.clip(sorted_scores, 0.0, 1.0)
    return pd.Series(restored, index=alerts.index, name="risk_score")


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


def _empty_episodes() -> pd.DataFrame:
    return pd.DataFrame(columns=list(EPISODE_COLUMNS))


@dataclass
class _FlowAtom:
    """Micro-cluster of identical (IPsrc, IPdst, Pdst, SID) alerts within delta seconds."""

    start_ns: int
    end_ns: int
    embedding: dict[str, float]
    row_indices: list[int]


def correlate_episodes(
    alerts: pd.DataFrame,
    *,
    risk_scores: pd.Series | None = None,
    anomalies: Mapping[str, Sequence[AnomalyWindow]] | None = None,
    test_start: pd.Timestamp | datetime | None = None,
    risk_threshold: float = 0.52,
    priority1_floor: float = 0.0,
    time_threshold: timedelta = timedelta(minutes=15),
    theta_seconds: float = 1350.0,
) -> pd.DataFrame:
    """Correlate escalated alerts into multi-step attack episodes via Time-Cosine graphs."""
    _validate_alerts_for_correlation(alerts)
    _validate_non_negative_float(risk_threshold, "risk_threshold")
    _validate_non_negative_float(priority1_floor, "priority1_floor")
    _validate_non_negative_float(theta_seconds, "theta_seconds")
    delta_sec = time_threshold.total_seconds()
    if delta_sec <= 0.0:
        msg = f"time_threshold must be > 0s, got {time_threshold!r}"
        raise ValueError(msg)

    if alerts.empty:
        return _empty_episodes()

    scores = score_alert_risk(alerts) if risk_scores is None else risk_scores
    if len(scores) != len(alerts):
        msg = f"Length mismatch between alerts ({len(alerts)}) and risk_scores ({len(scores)})"
        raise ValueError(msg)

    work = alerts.copy()
    work["_risk"] = scores.to_numpy(dtype=np.float64)
    if test_start is not None:
        work = work.loc[work["Date"] >= pd.Timestamp(test_start)]
    if work.empty:
        return _empty_episodes()

    work = work.sort_values(by="Date", kind="mergesort").reset_index(drop=True)

    # Mark alerts belonging to a spiked SID inside its half-open [window.start, window.end) span
    in_sid_window = np.zeros(len(work), dtype=bool)
    if anomalies:
        dates_s = work["Date"]
        sids_s = work["SID"].astype("string")
        for anom_sid, windows in anomalies.items():
            sid_str = str(anom_sid)
            for win in windows:
                if _is_missing(win.start) or _is_missing(win.end) or win.end <= win.start:
                    continue
                lo = int(dates_s.searchsorted(win.start, side="left"))
                hi = int(dates_s.searchsorted(win.end, side="left"))
                if lo < hi:
                    slice_sids = sids_s.iloc[lo:hi].to_numpy()
                    in_sid_window[lo:hi] |= slice_sids == sid_str

    risk_arr = work["_risk"].to_numpy(dtype=np.float64)
    prio_is_1 = work["Priority"].astype("string").to_numpy() == "1"
    escalated_mask = (
        (risk_arr >= risk_threshold) | in_sid_window | (prio_is_1 & (risk_arr >= priority1_floor))
    )
    if not bool(escalated_mask.any()):
        return _empty_episodes()

    esc = work.loc[escalated_mask].reset_index(drop=True)
    n_esc = len(esc)
    ns_arr = esc["Date"].to_numpy(dtype="datetime64[ns]").astype(np.int64)
    delta_ns = int(delta_sec * 1_000_000_000)

    sids_list = [str(v) if not _is_missing(v) else "" for v in esc["SID"]]
    cls_list = [
        str(v) if ("Classification" in esc.columns and not _is_missing(v)) else ""
        for v in (esc["Classification"] if "Classification" in esc.columns else [None] * n_esc)
    ]
    srcs_list = [str(v) if not _is_missing(v) else "" for v in esc["IPsrc"]]
    dsts_list = [str(v) if not _is_missing(v) else "" for v in esc["IPdst"]]
    pdsts_list = [str(v) if not _is_missing(v) else None for v in esc["Pdst"]]

    # Step 1: Coalesce identical (IPsrc, IPdst, Pdst, SID) micro-bursts within delta_ns
    atoms: list[_FlowAtom] = []
    last_atom_by_key: dict[tuple[str, str, str | None, str], int] = {}

    for idx in range(n_esc):
        t_ns = int(ns_arr[idx])
        key = (srcs_list[idx], dsts_list[idx], pdsts_list[idx], sids_list[idx])
        atom_idx = last_atom_by_key.get(key)
        if atom_idx is not None and t_ns - atoms[atom_idx].end_ns < delta_ns:
            atoms[atom_idx].end_ns = t_ns
            atoms[atom_idx].row_indices.append(idx)
        else:
            emb = _build_entity_embedding(
                srcs_list[idx],
                dsts_list[idx],
                pdsts_list[idx],
                sids_list[idx],
                cls_list[idx],
            )
            atoms.append(_FlowAtom(start_ns=t_ns, end_ns=t_ns, embedding=emb, row_indices=[idx]))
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
        while left_atom < i and ai.start_ns - atoms[left_atom].end_ns >= delta_ns:
            left_atom += 1
        for j in range(left_atom, i):
            aj = atoms[j]
            time_gap_sec = max(0.0, (ai.start_ns - aj.end_ns) / 1_000_000_000.0)
            if time_gap_sec >= delta_sec:
                continue
            cos_dist = _cosine_distance(ai.embedding, aj.embedding)
            if cos_dist < max_cos_dist and max(time_gap_sec, theta_seconds * cos_dist) < delta_sec:
                _union(i, j)

    comp_rows: dict[int, list[int]] = defaultdict(list)
    for atom_idx, atom in enumerate(atoms):
        comp_rows[_find(atom_idx)].extend(atom.row_indices)

    dates_col = esc["Date"].tolist()
    desc_col = esc["Description"].tolist()
    prio_col = esc["Priority"].tolist()
    psrc_col = esc["Psrc"].tolist()
    esc_risk = esc["_risk"].to_numpy(dtype=np.float64)

    records: list[dict[str, object]] = []
    for member_indices in comp_rows.values():
        member_indices.sort()
        sid_seq: list[str] = []
        desc_seq: list[str] = []
        flows: set[tuple[str, str, str | None]] = set()
        date_set: set[object] = set()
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
            if not _is_missing(d_val):
                d_str = str(d_val)
                if d_str not in desc_seq:
                    desc_seq.append(d_str)
            p_val = prio_col[r_idx]
            if not _is_missing(p_val):
                p_str = str(p_val)
                if p_str == "1":
                    p1_count += 1
                if p_str.isdigit():
                    priorities.append(int(p_str))

            ts_val = dates_col[r_idx]
            if not _is_missing(ts_val):
                date_set.add(ts_val)
            src_val = srcs_list[r_idx]
            dst_val = dsts_list[r_idx]
            ps_raw = psrc_col[r_idx]
            ps_str = str(ps_raw) if not _is_missing(ps_raw) else None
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
        records.append(
            {
                "start_time": dates_col[member_indices[0]],
                "end_time": dates_col[member_indices[-1]],
                "alert_count": len(member_indices),
                "priority1_count": p1_count,
                "max_risk": max_r,
                "min_priority": min_prio,
                "sid_sequence": tuple(sid_seq),
                "descriptions": tuple(desc_seq),
                "flows": frozenset(flows),
                "Date": frozenset(date_set),
                "IPsrc": frozenset(ip_srcs),
                "Psrc": frozenset(p_srcs),
                "IPdst": frozenset(ip_dsts),
                "Pdst": frozenset(p_dsts),
            }
        )

    episodes_df = pd.DataFrame(records, columns=list(EPISODE_COLUMNS))
    return episodes_df.sort_values(
        by=["max_risk", "alert_count", "start_time"],
        ascending=[False, False, True],
        kind="mergesort",
    ).reset_index(drop=True)


def summarize_episodes(
    raw_alerts: pd.DataFrame,
    episodes: pd.DataFrame,
    *,
    test_start: pd.Timestamp | datetime | None = None,
    top_k: int = 5,
) -> EpisodeSummary:
    """Summarize episode compression ratio, exact Priority-1 recall, and top hosts."""
    _validate_positive_int(top_k, "top_k")

    if raw_alerts.empty:
        test_slice = raw_alerts
    elif test_start is not None:
        test_slice = raw_alerts.loc[raw_alerts["Date"] >= pd.Timestamp(test_start)]
    else:
        test_slice = raw_alerts.iloc[len(raw_alerts) // 2 :]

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
        int((test_slice["Priority"].astype("string") == "1").sum())
        if not test_slice.empty and "Priority" in test_slice.columns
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

    ip_src_counts = Counter(_iter_non_null_strings(episodes["IPsrc"]))
    ip_dst_counts = Counter(_iter_non_null_strings(episodes["IPdst"]))
    spotted_machines = len(ip_src_counts.keys() | ip_dst_counts.keys())
    spotted_ports = len(
        {
            *_iter_non_null_strings(episodes["Psrc"]),
            *_iter_non_null_strings(episodes["Pdst"]),
        }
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
        most_aggressive_machines=_top_k_by_frequency(ip_src_counts, top_k),
        most_targeted_machines=_top_k_by_frequency(ip_dst_counts, top_k),
    )
