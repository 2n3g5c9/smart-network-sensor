"""Multi-scale Risk-Based Alerting (RBA), MITRE ATT&CK mapping, and GraphWeaver correlation."""

import ipaddress
import math
from collections import Counter, defaultdict, deque
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Final

import numpy as np
import polars as pl
from numpy.typing import NDArray

from smart_network_sensor._validation import (
    POLARS_FREQ,
    Frequency,
    is_missing,
    normalize_signature_keys,
    validate_alerts_frame,
    validate_frequency,
    validate_non_negative_float,
    validate_positive_int,
)
from smart_network_sensor.anomalies import AnomalyWindow, _summarize_hosts_and_ports

EPISODE_COLUMNS: Final[tuple[str, ...]] = (
    "start_time",
    "end_time",
    "alert_count",
    "priority1_count",
    "host_count",
    "max_risk",
    "min_priority",
    "stage_count",
    "forward_progression",
    "tactics",
    "sid_sequence",
    "descriptions",
    "flows",
    "Date",
    "IPsrc",
    "Psrc",
    "IPdst",
    "Pdst",
)

TACTIC_STAGE: Final[dict[str, int]] = {
    "Policy / Anomaly": 0,
    "Reconnaissance": 1,
    "Initial Access": 2,
    "Execution": 3,
    "Privilege Escalation": 4,
    "Lateral Movement": 5,
    "Command & Control": 6,
    "Exfiltration / Impact": 7,
}

_INFRASTRUCTURE_PORTS: Final[tuple[str, ...]] = ("53", "67", "68", "123", "137", "138", "1900")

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
_FLOW_STRUCT: Final[pl.Struct] = pl.Struct(
    {
        "IPsrc": pl.String(),
        "IPdst": pl.String(),
        "Pdst": pl.String(),
    }
)


def _validate_unit_interval(value: float, name: str) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(value)
        or not 0.0 <= float(value) <= 1.0
    ):
        msg = f"{name} must be a finite number in [0, 1], got {value!r}"
        raise ValueError(msg)


def is_special_infrastructure_ip(ip: str) -> bool:
    """Return True for RFC/IANA multicast, broadcast, unspecified, or link-local IPs."""
    if not ip:
        return False
    if ip == "255.255.255.255" or ip.endswith(".255"):
        return True
    try:
        addr = ipaddress.ip_address(ip)
    except ValueError:
        return False
    return bool(addr.is_multicast or addr.is_unspecified or addr.is_link_local)


def detect_infrastructure_hubs(
    alerts: pl.DataFrame,
    *,
    before: datetime | None = None,
    min_peers: int = 15,
) -> frozenset[str]:
    """Causally identify high-fan-in shared infrastructure hubs (DNS/NTP/SSDP/DHCP/NetBIOS).

    Restricting discovery to ``Date < before`` prevents test-horizon leakage while keeping
    public resolvers (e.g., ``4.2.2.3``, ``8.8.8.8``) and multicast services from chaining
    unrelated hosts into "black hole" episodes (GraphWeaver, Freitas & Gharib 2024).
    """
    validate_positive_int(min_peers, "min_peers")
    validate_alerts_frame(alerts, ("Date", "IPsrc", "Psrc", "IPdst", "Pdst"))
    if alerts.is_empty():
        return frozenset()

    pool = alerts.filter(pl.col("Date") < before) if before is not None else alerts
    if pool.is_empty():
        return frozenset()

    infra_rows = pool.filter(
        pl.col("Pdst").cast(pl.String).is_in(_INFRASTRUCTURE_PORTS)
        | pl.col("Psrc").cast(pl.String).is_in(_INFRASTRUCTURE_PORTS)
    )
    if infra_rows.is_empty():
        return frozenset()

    hubs: set[str] = set()
    src_peers = (
        infra_rows.group_by("IPsrc")
        .agg(pl.col("IPdst").drop_nulls().n_unique().alias("_deg"))
        .filter(pl.col("_deg") >= min_peers)
    )
    for ip in src_peers["IPsrc"].drop_nulls().to_list():
        hubs.add(str(ip))

    dst_peers = (
        infra_rows.group_by("IPdst")
        .agg(pl.col("IPsrc").drop_nulls().n_unique().alias("_deg"))
        .filter(pl.col("_deg") >= min_peers)
    )
    for ip in dst_peers["IPdst"].drop_nulls().to_list():
        hubs.add(str(ip))

    return frozenset(hubs)


def map_alert_to_tactic(
    classification: str | None,
    description: str | None = None,
) -> tuple[str, int]:
    """Map Snort/Suricata classification and description to a MITRE ATT&CK tactic and stage."""
    cls = (classification or "").strip().lower()
    desc = (description or "").strip().lower()

    # High-precision description cues take precedence over generic Snort classtypes
    if any(kw in desc for kw in ("exfiltration", "exfil", "data theft")):
        return "Exfiltration / Impact", TACTIC_STAGE["Exfiltration / Impact"]
    if any(kw in desc for kw in ("lateral", "smb admin share", "psexec", "worm propagation")):
        return "Lateral Movement", TACTIC_STAGE["Lateral Movement"]
    if any(
        kw in desc
        for kw in (
            "c&c",
            "c2",
            "trojan",
            "bot ",
            "botnet",
            "covert dns",
            "rootkit",
            "zbot",
            "beacon",
            "backdoor",
            "malware",
        )
    ):
        return "Command & Control", TACTIC_STAGE["Command & Control"]
    if any(
        kw in desc
        for kw in (
            "shellcode",
            "cmd.exe",
            "command injection",
            "remote code execution",
            "rce",
            "overflow",
            "sql injection",
            "sql update injection",
            "double decoding",
            "poison null byte",
        )
    ):
        return "Execution", TACTIC_STAGE["Execution"]

    # Standard Snort 2 / Snort 3 / Suricata classtypes
    if "network trojan" in cls or "backdoor" in cls:
        return "Command & Control", TACTIC_STAGE["Command & Control"]
    if any(
        kw in cls
        for kw in (
            "administrator privilege",
            "user privilege",
            "default username",
            "suspicious username",
            "attempted admin",
        )
    ):
        return "Privilege Escalation", TACTIC_STAGE["Privilege Escalation"]
    if "executable code" in cls or "shellcode" in cls:
        return "Execution", TACTIC_STAGE["Execution"]
    if any(
        kw in cls
        for kw in (
            "web application attack",
            "vulnerable web application",
            "misc attack",
            "rpc",
        )
    ):
        return "Initial Access", TACTIC_STAGE["Initial Access"]
    if "denial of service" in cls:
        return "Exfiltration / Impact", TACTIC_STAGE["Exfiltration / Impact"]
    if any(kw in cls for kw in ("network scan", "recon", "information leak")):
        return "Reconnaissance", TACTIC_STAGE["Reconnaissance"]

    # Description fallback for preprocessor / uncategorized rules
    if any(
        kw in desc
        for kw in (
            "scan",
            "nmap",
            "ping",
            "vrfy",
            "directory traversal",
            "/etc/passwd",
            "admin.php",
            "discover",
            "unicode",
            "oversize request",
        )
    ):
        return "Reconnaissance", TACTIC_STAGE["Reconnaissance"]
    if any(
        kw in desc for kw in ("exe ", "dll", "jar", "java archive", "exploit", "attack-responses")
    ):
        return "Initial Access", TACTIC_STAGE["Initial Access"]

    return "Policy / Anomaly", TACTIC_STAGE["Policy / Anomaly"]


@dataclass(frozen=True)
class RiskWeights:
    """Modular weights and benign-trigger dampeners for causal Risk-Based Alerting (RBA)."""

    variety_1h: float = 0.25
    peer_fan_1h: float = 0.10
    accumulation_1m: float = 0.15
    rule_level: float = 0.20
    rarity_1d: float = 0.15
    conformal_surprise: float = 0.15
    periodicity_penalty: float = 0.55
    infra_penalty: float = 0.60

    def __post_init__(self) -> None:
        validate_non_negative_float(self.variety_1h, "variety_1h")
        validate_non_negative_float(self.peer_fan_1h, "peer_fan_1h")
        validate_non_negative_float(self.accumulation_1m, "accumulation_1m")
        validate_non_negative_float(self.rule_level, "rule_level")
        validate_non_negative_float(self.rarity_1d, "rarity_1d")
        validate_non_negative_float(self.conformal_surprise, "conformal_surprise")
        _validate_unit_interval(self.periodicity_penalty, "periodicity_penalty")
        _validate_unit_interval(self.infra_penalty, "infra_penalty")
        total = (
            self.variety_1h
            + self.peer_fan_1h
            + self.accumulation_1m
            + self.rule_level
            + self.rarity_1d
            + self.conformal_surprise
        )
        if total <= 0.0:
            msg = "Sum of RiskWeights must be strictly positive"
            raise ValueError(msg)

    def normalized(self) -> tuple[float, float, float, float, float, float]:
        """Return unit-sum weights across the six risk hypotheses."""
        total = (
            self.variety_1h
            + self.peer_fan_1h
            + self.accumulation_1m
            + self.rule_level
            + self.rarity_1d
            + self.conformal_surprise
        )
        return (
            self.variety_1h / total,
            self.peer_fan_1h / total,
            self.accumulation_1m / total,
            self.rule_level / total,
            self.rarity_1d / total,
            self.conformal_surprise / total,
        )


_DEFAULT_RISK_WEIGHTS: Final[RiskWeights] = RiskWeights()


@dataclass(frozen=True)
class EpisodeSummary:
    """Compression, structural health, host attribution, and Priority-1 recall metrics."""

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
    multi_stage_episodes: int = 0
    max_episode_hosts: int = 0
    singleton_episodes: int = 0

    def to_frame(self) -> pl.DataFrame:
        """Convert episode summary metrics into a two-column Polars DataFrame."""
        esc_pct = (
            100.0 * self.escalated_alerts / self.raw_test_alerts
            if self.raw_test_alerts > 0
            else 0.0
        )
        multi_pct = (
            100.0 * self.multi_stage_episodes / self.episode_count
            if self.episode_count > 0
            else 0.0
        )
        single_pct = (
            100.0 * self.singleton_episodes / self.episode_count if self.episode_count > 0 else 0.0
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
                "Multi-stage episodes (>=2 ATT&CK tactics)",
                f"{self.multi_stage_episodes:,} ({multi_pct:.1f}%)",
            ),
            (
                "Structural health (max hosts / singletons)",
                f"{self.max_episode_hosts:,} max hosts · "
                f"{self.singleton_episodes:,} singletons ({single_pct:.1f}%)",
            ),
            (
                "Priority-1 recall (with P1 safety floor)",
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
        from smart_network_sensor.reporting import render_table

        return render_table(
            self.to_frame(),
            title="Episode Summary",
            subtitle=(
                "Correlated episode compression, kill-chain breadth, "
                "structural health, and Priority-1 recall"
            ),
            key_column="Metric",
            wrap_columns={"Value"},
        ).to_html()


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


def _compute_escalation_masks(
    work: pl.DataFrame,
    *,
    anomalies: Mapping[str, Sequence[AnomalyWindow]] | None,
    risk_threshold: float,
    priority1_floor: float,
) -> tuple[NDArray[np.bool_], NDArray[np.bool_], NDArray[np.bool_]]:
    """Return boolean masks ``(by_risk, by_conformal, by_priority1)`` for sorted ``work``."""
    by_risk = np.asarray(
        (work["_risk"] >= risk_threshold).fill_null(False).to_numpy(),
        dtype=bool,
    )
    by_p1 = np.asarray(
        (
            (work["Priority"].cast(pl.String) == "1").fill_null(False)
            & (work["_risk"] >= priority1_floor).fill_null(False)
        ).to_numpy(),
        dtype=bool,
    )

    by_conformal = np.zeros(len(work), dtype=bool)
    if anomalies:
        dates_s = work["Date"]
        work_sids = normalize_signature_keys(work)
        has_no_nulls = dates_s.null_count() == 0
        for anom_sid, windows in anomalies.items():
            sid_str = str(anom_sid)
            for win in windows:
                if is_missing(win.start) or is_missing(win.end) or win.end <= win.start:
                    continue
                if has_no_nulls:
                    lo = int(dates_s.search_sorted(win.start, side="left"))
                    hi = int(dates_s.search_sorted(win.end, side="left"))
                    if lo < hi:
                        by_conformal[lo:hi] |= (
                            work_sids.slice(lo, hi - lo).eq(sid_str).fill_null(False).to_numpy()
                        )
                else:
                    by_conformal |= (
                        ((dates_s >= win.start) & (dates_s < win.end) & (work_sids == sid_str))
                        .fill_null(False)
                        .to_numpy()
                    )

    return by_risk, by_conformal, by_p1


def score_alert_risk(
    alerts: pl.DataFrame,
    *,
    sid_p_values: pl.DataFrame | None = None,
    freq: Frequency = "h",
    weights: RiskWeights = _DEFAULT_RISK_WEIGHTS,
) -> pl.Series:
    """Compute continuous ``[0, 1]`` risk scores per alert using six causal RBA signals.

    Incorporates directed SID variety (preventing honeypot/victim hubs from inflating benign
    pings), directed peer fan-in/fan-out sweep breadth, triangle-kernel burst accumulation,
    rule severity, historical bucket rarity, nonlinear calibrated conformal surprisal,
    clockwork periodicity damping (Uetz et al., CATS 2026), and multicast/broadcast benign
    infrastructure damping (Yang et al., USENIX Security 2024).
    """
    validate_frequency(freq)
    validate_alerts_frame(alerts, _REQUIRED_CORRELATION_COLUMNS)
    if alerts.is_empty():
        return pl.Series("risk_score", [], dtype=pl.Float64)

    w_var, w_fan, w_acc, w_lvl, w_rar, w_conf = weights.normalized()

    sig_keys = normalize_signature_keys(alerts)
    prep = (
        alerts.with_columns(sig_keys.alias("_sig"))
        .lazy()
        .with_row_index("_orig_idx")
        .sort("Date", maintain_order=True)
        .select(
            pl.col("_orig_idx"),
            pl.col("Date").dt.epoch("us").fill_null(0).alias("_us"),
            pl.col("Date").dt.truncate(POLARS_FREQ[freq]).alias("_bucket"),
            pl.col("_sig").fill_null("").alias("_sid"),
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

    # Directed O(1) triangle-kernel accumulators
    src_1m_cnt: Counter[str] = Counter()
    src_1m_tsum: defaultdict[str, int] = defaultdict(int)
    dst_1m_cnt: Counter[str] = Counter()
    dst_1m_tsum: defaultdict[str, int] = defaultdict(int)

    # Directed 1h SID variety and (host, SID) peer fan-out / fan-in counters
    src_sid_cnt: dict[str, dict[str, int]] = defaultdict(dict)
    src_sid_last_us: dict[str, dict[str, int]] = defaultdict(dict)
    dst_sid_cnt: dict[str, dict[str, int]] = defaultdict(dict)
    dst_sid_last_us: dict[str, dict[str, int]] = defaultdict(dict)
    src_sid_peers: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    dst_sid_peers: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)

    # Causal flow periodicity tracker per (src, dst, sid)
    flow_last_us: dict[tuple[str, str, str], int] = {}
    flow_dts: dict[tuple[str, str, str], deque[float]] = defaultdict(lambda: deque(maxlen=8))

    # Historical bucket rarity updates strictly at bucket transitions to prevent burst inversion
    prior_bucket_total = 0
    sid_prior_buckets: Counter[str] = Counter()
    current_bucket = buckets[0]
    current_bucket_sids: set[str] = set()

    infra_cache: dict[str, bool] = {}

    def _is_infra(ip: str) -> bool:
        cached = infra_cache.get(ip)
        if cached is None:
            cached = is_special_infrastructure_ip(ip)
            infra_cache[ip] = cached
        return cached

    def _triangle_acc(
        cnt_map: Counter[str], tsum_map: defaultdict[str, int], ip: str, now_us: int
    ) -> float:
        cnt = cnt_map.get(ip, 0)
        if cnt <= 1:
            return 1.0
        return max(1.0, float(cnt) - float(now_us * cnt - tsum_map[ip]) * inv_win_1m)

    def _triangle_variety(last_map: dict[str, int] | None, now_us: int) -> float:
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

        while t_us - int(us_times[left_1m]) >= win_1m_us:
            old_t = int(us_times[left_1m])
            old_src = srcs[left_1m]
            old_dst = dsts[left_1m]
            if old_src:
                src_1m_cnt[old_src] -= 1
                src_1m_tsum[old_src] -= old_t
            if old_dst:
                dst_1m_cnt[old_dst] -= 1
                dst_1m_tsum[old_dst] -= old_t
            left_1m += 1

        if src:
            src_1m_cnt[src] += 1
            src_1m_tsum[src] += t_us
        if dst:
            dst_1m_cnt[dst] += 1
            dst_1m_tsum[dst] += t_us

        while t_us - int(us_times[left_1h]) >= win_1h_us:
            old_src = srcs[left_1h]
            old_dst = dsts[left_1h]
            old_sid = sids[left_1h]
            if old_sid:
                if old_src:
                    s_map = src_sid_cnt[old_src]
                    if s_map[old_sid] <= 1:
                        del s_map[old_sid]
                        src_sid_last_us[old_src].pop(old_sid, None)
                    else:
                        s_map[old_sid] -= 1
                    if old_dst:
                        sp_map = src_sid_peers[(old_src, old_sid)]
                        if sp_map[old_dst] <= 1:
                            del sp_map[old_dst]
                        else:
                            sp_map[old_dst] -= 1
                if old_dst:
                    d_map = dst_sid_cnt[old_dst]
                    if d_map[old_sid] <= 1:
                        del d_map[old_sid]
                        dst_sid_last_us[old_dst].pop(old_sid, None)
                    else:
                        d_map[old_sid] -= 1
                    if old_src:
                        dp_map = dst_sid_peers[(old_dst, old_sid)]
                        if dp_map[old_src] <= 1:
                            del dp_map[old_src]
                        else:
                            dp_map[old_src] -= 1
            left_1h += 1

        if sid:
            if src:
                s_map = src_sid_cnt[src]
                s_map[sid] = s_map.get(sid, 0) + 1
                src_sid_last_us[src][sid] = t_us
                if dst:
                    src_sid_peers[(src, sid)][dst] += 1
            if dst:
                d_map = dst_sid_cnt[dst]
                d_map[sid] = d_map.get(sid, 0) + 1
                dst_sid_last_us[dst][sid] = t_us
                if src:
                    dst_sid_peers[(dst, sid)][src] += 1

        # Mechanical clockwork periodicity detector (median interval >= 5s and CV < 0.25)
        clockwork_score = 0.0
        if weights.periodicity_penalty > 0.0 and src and dst and sid:
            flow_key = (src, dst, sid)
            prev_us = flow_last_us.get(flow_key)
            flow_last_us[flow_key] = t_us
            if prev_us is not None and t_us > prev_us:
                dts = flow_dts[flow_key]
                dts.append(float(t_us - prev_us) / 1_000_000.0)
                if len(dts) >= 5:
                    dt_arr = np.fromiter(dts, dtype=np.float64, count=len(dts))
                    med_dt = float(np.median(dt_arr))
                    if med_dt >= 5.0:
                        mean_dt = float(dt_arr.mean())
                        cv = float(dt_arr.std() / max(mean_dt, 1e-9))
                        if cv < 0.25:
                            clockwork_score = max(0.0, 1.0 - cv / 0.25)

        src_infra = _is_infra(src) if src else False
        dst_infra = _is_infra(dst) if dst else False

        # 1. Directed SID variety (source primary; destination attenuated to avoid hub bleed)
        v_src = _triangle_variety(src_sid_last_us.get(src), t_us) if src else 1.0
        v_dst = (
            _triangle_variety(dst_sid_last_us.get(dst), t_us) if (dst and not dst_infra) else 1.0
        )
        v_eff = max(v_src, 1.0 + 0.35 * max(0.0, v_dst - 1.0))
        s_var = 1.0 - 1.0 / (1.0 + 0.8 * max(0.0, v_eff - 1.0))

        # 2. Directed peer fan-out (bot/scanner sweep) & non-infra fan-in (distributed assault)
        if sid:
            src_peers_map = src_sid_peers.get((src, sid)) if src else None
            dst_peers_map = dst_sid_peers.get((dst, sid)) if (dst and not dst_infra) else None
            fan_out = len(src_peers_map) if src_peers_map is not None else 1
            fan_in = len(dst_peers_map) if dst_peers_map is not None else 1
            fan_eff = max(fan_out, fan_in)
            s_fan = 1.0 - 1.0 / (1.0 + 0.5 * math.log1p(max(0.0, float(fan_eff - 1))))
        else:
            s_fan = 0.0

        # 3. Directed burst accumulation (1m)
        a_src = _triangle_acc(src_1m_cnt, src_1m_tsum, src, t_us) if src else 1.0
        a_dst = (
            _triangle_acc(dst_1m_cnt, dst_1m_tsum, dst, t_us) if (dst and not dst_infra) else 1.0
        )
        a_eff = max(a_src, a_dst)
        s_acc = 1.0 - 1.0 / (1.0 + math.log1p(max(0.0, a_eff - 1.0)))

        # 4. Rule severity level
        s_lvl = _PRIORITY_SCORES.get(prios[idx], 0.10)

        # 5. Historical bucket rarity
        s_rar = (
            0.5 if prior_bucket_total == 0 else 1.0 - (sid_prior_buckets[sid] / prior_bucket_total)
        )

        # 6. Nonlinear calibrated conformal surprisal (normal p >= 0.10 maps to 0.0)
        pval = pval_lookup.get((b_ts, sid)) if b_ts is not None else None
        if pval is not None:
            surprisal = max(0.0, -math.log10(max(pval, 1e-12)) - 1.0)
            s_conf = 1.0 - 1.0 / (1.0 + 2.0 * surprisal)
        else:
            s_conf = s_rar

        raw_score = (
            w_var * s_var
            + w_fan * s_fan
            + w_acc * s_acc
            + w_lvl * s_lvl
            + w_rar * s_rar
            + w_conf * s_conf
        )

        damping = 1.0
        if clockwork_score > 0.0:
            damping *= 1.0 - weights.periodicity_penalty * clockwork_score
        if weights.infra_penalty > 0.0 and (src_infra or dst_infra):
            damping *= 1.0 - weights.infra_penalty

        sorted_scores[idx] = raw_score * damping

    restored = np.empty(n_rows, dtype=np.float64)
    restored[order] = np.clip(sorted_scores, 0.0, 1.0)
    return pl.Series("risk_score", restored, dtype=pl.Float64)


def _build_entity_embedding(
    ip_src: str,
    ip_dst: str,
    p_dst: str | None,
    sid: str,
    classification: str,
    tactic: str,
    *,
    suppressed_hubs: frozenset[str],
    suppress_special_ips: bool,
) -> dict[str, float]:
    vec: dict[str, float] = {}
    for host_ip in (ip_src, ip_dst):
        if not host_ip:
            continue
        if suppress_special_ips and is_special_infrastructure_ip(host_ip):
            continue
        if host_ip in suppressed_hubs:
            continue
        k_host = f"host:{host_ip}"
        vec[k_host] = vec.get(k_host, 0.0) + 1.0
        k_s24 = f"net24:{_subnet24(host_ip)}"
        vec[k_s24] = max(vec.get(k_s24, 0.0), 0.40)

    if sid:
        vec[f"sid:{sid}"] = 0.30
    if tactic and tactic != "Policy / Anomaly":
        vec[f"tac:{tactic}"] = 0.20
    elif classification:
        vec[f"cls:{classification}"] = 0.15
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
        "host_count": pl.Int64(),
        "max_risk": pl.Float64(),
        "min_priority": pl.String(),
        "stage_count": pl.Int64(),
        "forward_progression": pl.Boolean(),
        "tactics": pl.List(pl.String()),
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
    suppress_special_ips: bool = True,
    suppress_infra_hubs: bool = True,
    ignore_hubs: Collection[str] | None = None,
    joint_time_cosine: bool = True,
    max_episode_span: timedelta | None = None,
) -> pl.DataFrame:
    """Correlate escalated alerts into MITRE-enriched attack episodes via GraphWeaver guards.

    Applies causal infrastructure-hub exclusion (DNS/NTP/SSDP/DHCP/NetBIOS resolvers and
    multicast/broadcast endpoints), true joint Time-Cosine metric gating
    (``dt + theta * d_cos < delta``), and a component span cap to prevent runaway
    single-linkage "black hole" over-correlation.
    """
    validate_alerts_frame(alerts, _REQUIRED_CORRELATION_COLUMNS)
    validate_non_negative_float(risk_threshold, "risk_threshold")
    validate_non_negative_float(priority1_floor, "priority1_floor")
    validate_non_negative_float(theta_seconds, "theta_seconds")
    delta_sec = time_threshold.total_seconds()
    if delta_sec <= 0.0:
        msg = f"time_threshold must be > 0s, got {time_threshold!r}"
        raise ValueError(msg)
    if max_episode_span is not None and max_episode_span.total_seconds() <= 0.0:
        msg = f"max_episode_span must be > 0s, got {max_episode_span!r}"
        raise ValueError(msg)

    date_dtype = alerts.schema["Date"]
    if alerts.is_empty():
        return _empty_episodes(date_dtype)

    scores = score_alert_risk(alerts) if risk_scores is None else risk_scores
    if len(scores) != len(alerts):
        msg = f"Length mismatch between alerts ({len(alerts)}) and risk_scores ({len(scores)})"
        raise ValueError(msg)

    suppressed: set[str] = {str(ip) for ip in ignore_hubs} if ignore_hubs is not None else set()
    if suppress_infra_hubs:
        suppressed |= set(detect_infrastructure_hubs(alerts, before=test_start))
    suppressed_hubs = frozenset(suppressed)

    work_lf = alerts.with_columns(scores.cast(pl.Float64).alias("_risk")).lazy()
    if test_start is not None:
        work_lf = work_lf.filter(pl.col("Date") >= test_start)
    work = work_lf.sort("Date", maintain_order=True).collect()
    if work.is_empty():
        return _empty_episodes(date_dtype)

    by_risk, by_conformal, by_p1 = _compute_escalation_masks(
        work,
        anomalies=anomalies,
        risk_threshold=risk_threshold,
        priority1_floor=priority1_floor,
    )
    esc = work.filter(pl.Series("_esc", by_risk | by_conformal | by_p1))
    if esc.is_empty():
        return _empty_episodes(date_dtype)

    cls_expr = (
        pl.col("Classification").cast(pl.String).fill_null("")
        if "Classification" in esc.columns
        else pl.lit("", dtype=pl.String)
    )
    esc_sig = normalize_signature_keys(esc)
    esc_prep = esc.with_columns(esc_sig.alias("_sig")).select(
        pl.col("Date"),
        pl.col("Date").dt.epoch("us").fill_null(0).alias("_us"),
        pl.col("_sig").fill_null("").alias("_sid"),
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
    resolved_span = (
        max_episode_span
        if max_episode_span is not None
        else (time_threshold * 4 if joint_time_cosine else None)
    )
    max_span_us = int(resolved_span.total_seconds() * 1_000_000) if resolved_span is not None else 0

    sids_list: list[str] = esc_prep["_sid"].to_list()
    cls_list: list[str] = esc_prep["_cls"].to_list()
    desc_col: list[str | None] = esc_prep["_desc"].to_list()
    srcs_list: list[str] = esc_prep["_src"].to_list()
    dsts_list: list[str] = esc_prep["_dst"].to_list()
    pdsts_list: list[str | None] = esc_prep["_pdst"].to_list()

    tactics_mapped = [
        map_alert_to_tactic(cls_v, desc_v) for cls_v, desc_v in zip(cls_list, desc_col, strict=True)
    ]

    # Coalesce identical (IPsrc, IPdst, Pdst, SID) micro-bursts within delta_us (and span cap)
    atoms: list[_FlowAtom] = []
    last_atom_by_key: dict[tuple[str, str, str | None, str], int] = {}

    for idx in range(n_esc):
        t_us = int(us_arr[idx])
        key = (srcs_list[idx], dsts_list[idx], pdsts_list[idx], sids_list[idx])
        atom_idx = last_atom_by_key.get(key)
        within_span = (
            max_span_us <= 0 or atom_idx is None or (t_us - atoms[atom_idx].start_us <= max_span_us)
        )
        if atom_idx is not None and t_us - atoms[atom_idx].end_us < delta_us and within_span:
            atoms[atom_idx].end_us = t_us
            atoms[atom_idx].row_indices.append(idx)
        else:
            emb = _build_entity_embedding(
                srcs_list[idx],
                dsts_list[idx],
                pdsts_list[idx],
                sids_list[idx],
                cls_list[idx],
                tactics_mapped[idx][0],
                suppressed_hubs=suppressed_hubs,
                suppress_special_ips=suppress_special_ips,
            )
            atoms.append(_FlowAtom(start_us=t_us, end_us=t_us, embedding=emb, row_indices=[idx]))
            last_atom_by_key[key] = len(atoms) - 1

    # Connected components over the Time-Cosine similarity graph with span guard
    n_atoms = len(atoms)
    parent = list(range(n_atoms))
    comp_start = [atom.start_us for atom in atoms]
    comp_end = [atom.end_us for atom in atoms]

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra == rb:
            return
        new_start = min(comp_start[ra], comp_start[rb])
        new_end = max(comp_end[ra], comp_end[rb])
        if max_span_us > 0 and (new_end - new_start) > max_span_us:
            return
        if ra < rb:
            parent[rb] = ra
            comp_start[ra] = new_start
            comp_end[ra] = new_end
        else:
            parent[ra] = rb
            comp_start[rb] = new_start
            comp_end[rb] = new_end

    # Prune expired atoms as start_us advances so long-lived flows never pin scans
    active_atoms: list[int] = []
    for i in range(n_atoms):
        ai = atoms[i]
        emb_i = ai.embedding
        next_active: list[int] = []
        for j in active_atoms:
            aj = atoms[j]
            gap_us = ai.start_us - aj.end_us
            if gap_us >= delta_us:
                continue
            next_active.append(j)
            if _find(i) == _find(j):
                continue
            d_cos = _cosine_distance(emb_i, aj.embedding)
            if joint_time_cosine:
                dt_s = max(0.0, float(gap_us) / 1_000_000.0)
                if dt_s + theta_seconds * d_cos < delta_sec:
                    _union(i, j)
            elif theta_seconds * d_cos < delta_sec:
                _union(i, j)
        next_active.append(i)
        active_atoms = next_active

    comp_rows: dict[int, list[int]] = defaultdict(list)
    for atom_idx, atom in enumerate(atoms):
        comp_rows[_find(atom_idx)].extend(atom.row_indices)

    dates_col: list[datetime | None] = esc_prep["Date"].to_list()
    prio_col: list[str | None] = esc_prep["_prio"].to_list()
    psrc_col: list[str | None] = esc_prep["_psrc"].to_list()
    esc_risk = np.asarray(esc_prep["_risk"].to_numpy(), dtype=np.float64)

    cols: dict[str, list[object]] = {col: [] for col in EPISODE_COLUMNS}
    for member_indices in comp_rows.values():
        member_indices.sort()
        sid_seq: list[str] = []
        tactic_seq: list[str] = []
        stage_seq: list[int] = []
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
            tac_val, stg_val = tactics_mapped[r_idx]
            if stg_val > 0 and (not tactic_seq or tactic_seq[-1] != tac_val):
                tactic_seq.append(tac_val)
                stage_seq.append(stg_val)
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
        uniq_stages = len(set(stage_seq))
        fwd_prog = any(stage_seq[k + 1] > stage_seq[k] for k in range(len(stage_seq) - 1))
        sorted_flows = [
            {"IPsrc": s, "IPdst": d, "Pdst": p}
            for s, d, p in sorted(flows, key=lambda f: (f[0], f[1], "" if f[2] is None else f[2]))
        ]
        cols["start_time"].append(dates_col[member_indices[0]])
        cols["end_time"].append(dates_col[member_indices[-1]])
        cols["alert_count"].append(len(member_indices))
        cols["priority1_count"].append(p1_count)
        cols["host_count"].append(len(ip_srcs | ip_dsts))
        cols["max_risk"].append(max_r)
        cols["min_priority"].append(min_prio)
        cols["stage_count"].append(uniq_stages)
        cols["forward_progression"].append(fwd_prog)
        cols["tactics"].append(tactic_seq)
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
    """Summarize episode compression, structural health, Priority-1 recall, and top hosts."""
    validate_positive_int(top_k, "top_k")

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
            multi_stage_episodes=0,
            max_episode_hosts=0,
            singleton_episodes=0,
        )

    spotted_machines, spotted_ports, most_aggressive, most_targeted = _summarize_hosts_and_ports(
        episodes,
        top_k,
    )
    multi_stage = (
        int((episodes["stage_count"] >= 2).sum()) if "stage_count" in episodes.columns else 0
    )
    if "host_count" in episodes.columns:
        max_h_raw = episodes["host_count"].max()
        max_hosts = int(max_h_raw) if isinstance(max_h_raw, int | float) else 0
    else:
        max_hosts = max(
            (
                len(set(s) | set(d))
                for s, d in zip(
                    episodes["IPsrc"].to_list(), episodes["IPdst"].to_list(), strict=True
                )
            ),
            default=0,
        )
    singletons = (
        int((episodes["alert_count"] == 1).sum()) if "alert_count" in episodes.columns else 0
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
        multi_stage_episodes=multi_stage,
        max_episode_hosts=max_hosts,
        singleton_episodes=singletons,
    )
