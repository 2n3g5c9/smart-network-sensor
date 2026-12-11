from datetime import datetime, timedelta

import polars as pl
import pytest

from smart_network_sensor.anomalies import AnomalyWindow
from smart_network_sensor.correlation import (
    EPISODE_COLUMNS,
    EpisodeSummary,
    RiskWeights,
    correlate_episodes,
    score_alert_risk,
    summarize_episodes,
)


def _alert(
    ts: datetime,
    *,
    sid: str,
    desc: str,
    prio: str,
    src: str,
    dst: str,
    psrc: str | None = "50000",
    pdst: str | None = "443",
    cls: str | None = "Attempted Admin",
) -> dict[str, object]:
    return {
        "Date": ts,
        "GID": "1",
        "SID": sid,
        "Rev": "1",
        "Description": desc,
        "Classification": cls,
        "Priority": prio,
        "IPsrc": src,
        "Psrc": psrc,
        "IPdst": dst,
        "Pdst": pdst,
    }


def test_score_alert_risk_prevents_burst_rarity_inversion_and_rewards_variety() -> None:
    t0 = datetime(2026, 5, 1, 0, 0, 0)
    # 48 hours of chronic single-rule background noise on SID "900" (Priority 3)
    rows: list[dict[str, object]] = [
        _alert(
            t0 + timedelta(hours=h, minutes=5),
            sid="900",
            desc="Chronic Benign Trigger",
            prio="3",
            src="10.0.1.50",
            dst="10.0.1.1",
            cls="Misc activity",
        )
        for h in range(48)
    ]

    # At hour 49: never-before-seen multi-rule attack burst from 172.16.9.9 -> 10.0.2.10
    # firing 20 rapid alerts across 4 distinct SIDs (including rare Priority-1 exploit SID "7777"
    # that never appeared in training!). Historical bucket rarity must NOT invert during the burst.
    burst_base = t0 + timedelta(hours=49)
    for i in range(20):
        sid = ("7001", "7002", "7003", "7777")[i % 4]
        prio = "1" if sid == "7777" else "2"
        rows.append(
            _alert(
                burst_base + timedelta(seconds=i * 2),
                sid=sid,
                desc=f"Attack Stage {sid}",
                prio=prio,
                src="172.16.9.9",
                dst="10.0.2.10",
            )
        )

    alerts = pl.DataFrame(rows)
    scores = score_alert_risk(alerts, freq="h", weights=RiskWeights())

    assert len(scores) == len(alerts)
    assert ((scores >= 0.0) & (scores <= 1.0)).all()

    chronic_tail_score = float(scores[47])
    burst_mean_raw = scores.slice(48).mean()
    assert isinstance(burst_mean_raw, float)
    attack_burst_mean = burst_mean_raw
    rare_p1_last = float(scores[-1])

    assert attack_burst_mean > chronic_tail_score + 0.35
    assert rare_p1_last > 0.75


def test_correlate_episodes_separates_simultaneous_attacks_links_pivots_and_keeps_boundaries() -> (
    None
):
    t_win = datetime(2026, 5, 2, 12, 0, 0)
    alerts = pl.DataFrame(
        [
            # Campaign 1 on exact window boundary 12:00:00: 198.51.100.7 -> 10.1.1.10 (Initial)
            # followed by lateral pivot 10.1.1.10 -> 10.1.1.20!
            _alert(
                t_win,
                sid="5001",
                desc="Web Exploit",
                prio="1",
                src="198.51.100.7",
                dst="10.1.1.10",
                pdst="80",
            ),
            _alert(
                t_win + timedelta(minutes=2),
                sid="5002",
                desc="SMB Lateral Pivot",
                prio="1",
                src="10.1.1.10",
                dst="10.1.1.20",
                pdst="445",
            ),
            # Simultaneous Campaign 2 at the EXACT same timestamps on disjoint hosts/subnets:
            # 203.0.113.99 -> 172.20.5.8 (must NOT merge with Campaign 1 via time-window noise!)
            _alert(
                t_win + timedelta(seconds=30),
                sid="5001",
                desc="Web Exploit",
                prio="1",
                src="203.0.113.99",
                dst="172.20.5.8",
                pdst="8080",
            ),
            # Unrelated low-priority background noise on a non-anomalous SID in the same hour
            _alert(
                t_win + timedelta(minutes=5),
                sid="9999",
                desc="Routine Ping",
                prio="3",
                src="10.99.0.1",
                dst="10.99.0.2",
                psrc=None,
                pdst=None,
                cls="Misc activity",
            ),
        ]
    )

    risk = score_alert_risk(alerts, freq="h")
    anomalies = {"5001": [AnomalyWindow(start=t_win, end=t_win + timedelta(hours=1))]}
    episodes = correlate_episodes(
        alerts,
        risk_scores=risk,
        anomalies=anomalies,
        test_start=t_win,
        risk_threshold=0.65,
    )

    assert tuple(episodes.columns) == EPISODE_COLUMNS
    assert len(episodes) == 2  # Campaign 1 (2-step pivot) and Campaign 2 separated cleanly!

    camp1 = episodes.row(0, named=True)
    assert camp1["alert_count"] == 2
    assert camp1["sid_sequence"] == ["5001", "5002"]
    assert {"IPsrc": "198.51.100.7", "IPdst": "10.1.1.10", "Pdst": "80"} in camp1["flows"]
    assert {"IPsrc": "10.1.1.10", "IPdst": "10.1.1.20", "Pdst": "445"} in camp1["flows"]
    assert set(camp1["IPsrc"]) == {"198.51.100.7", "10.1.1.10"}

    camp2 = episodes.row(1, named=True)
    assert camp2["alert_count"] == 1
    assert camp2["IPsrc"] == ["203.0.113.99"]
    assert camp2["IPdst"] == ["172.20.5.8"]

    ep_summary = summarize_episodes(alerts, episodes, test_start=t_win)
    assert isinstance(ep_summary, EpisodeSummary)
    assert ep_summary.raw_test_alerts == 4
    assert ep_summary.episode_count == 2
    assert ep_summary.priority1_test_alerts == 3
    assert ep_summary.priority1_retained_alerts == 3
    assert ep_summary.priority1_recall == pytest.approx(100.0)


def test_risk_weights_validation() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        RiskWeights(variety_1h=-0.1)
    with pytest.raises(ValueError, match="periodicity_penalty"):
        RiskWeights(periodicity_penalty=1.5)
    with pytest.raises(ValueError, match="infra_penalty"):
        RiskWeights(infra_penalty=-0.1)
    with pytest.raises(ValueError, match="positive"):
        RiskWeights(
            variety_1h=0.0,
            peer_fan_1h=0.0,
            accumulation_1m=0.0,
            rule_level=0.0,
            rarity_1d=0.0,
            conformal_surprise=0.0,
        )


def test_correlation_unsorted_rows_conformal_surprise_and_edge_cases() -> None:
    t0 = datetime(2026, 6, 1, 10, 0, 0)
    alerts = pl.DataFrame(
        [
            _alert(
                t0 + timedelta(minutes=10),
                sid="101",
                desc="Second",
                prio="2",
                src="10.0.0.2",
                dst="10.0.0.9",
            ),
            _alert(t0, sid="101", desc="First", prio="2", src="10.0.0.1", dst="10.0.0.9"),
        ]
    )
    sid_p = pl.DataFrame({"Date": [t0], "101": [0.001]})
    scores = score_alert_risk(alerts, sid_p_values=sid_p, freq="h")
    baseline = score_alert_risk(alerts, freq="h")
    assert len(scores) == 2
    # Row 1 corresponds to t0 (preserved in original input row order)
    assert float(scores[1]) > float(baseline[1]) + 0.04

    empty_alerts = alerts.head(0)
    empty_scores = score_alert_risk(empty_alerts)
    assert empty_scores.is_empty()
    empty_ep = correlate_episodes(empty_alerts)
    assert tuple(empty_ep.columns) == EPISODE_COLUMNS
    assert empty_ep.is_empty()

    zero_summary = summarize_episodes(alerts, empty_ep, test_start=t0)
    assert zero_summary.raw_test_alerts == 2
    assert zero_summary.episode_count == 0
    assert zero_summary.compression_ratio == pytest.approx(100.0)

    with pytest.raises(ValueError, match="time_threshold"):
        correlate_episodes(alerts, time_threshold=timedelta(seconds=0))
    with pytest.raises(ValueError, match="Length mismatch"):
        correlate_episodes(alerts, risk_scores=scores.head(1))
    with pytest.raises(ValueError, match="missing required columns"):
        score_alert_risk(pl.DataFrame({"Date": [t0]}))

    frame = zero_summary.to_frame()
    assert frame.columns == ["Metric", "Value"]
    assert len(frame) == 11
    html_repr = zero_summary._repr_html_()
    assert "<table" in html_repr
    assert "Priority-1 recall" in html_repr


def test_periodicity_infra_damping_hub_exclusion_and_mitre_kill_chain() -> None:
    from smart_network_sensor.correlation import (
        detect_infrastructure_hubs,
        is_special_infrastructure_ip,
        map_alert_to_tactic,
    )

    assert is_special_infrastructure_ip("224.0.0.13")
    assert is_special_infrastructure_ip("239.255.255.250")
    assert is_special_infrastructure_ip("0.0.0.0")
    assert is_special_infrastructure_ip("255.255.255.255")
    assert not is_special_infrastructure_ip("10.10.1.20")

    assert map_alert_to_tactic("Attempted Recon", "ET SCAN Nmap")[0] == "Reconnaissance"
    assert map_alert_to_tactic("Web Application Attack", "WEB-IIS cmd.exe access")[0] == "Execution"
    assert (
        map_alert_to_tactic("Potentially Bad Traffic", "ET LATERAL SMB Admin Share Execution")[0]
        == "Lateral Movement"
    )
    assert map_alert_to_tactic("A Network Trojan was detected", "Zbot C2")[0] == "Command & Control"

    # Build a capture with:
    # 1. History of 20 hosts querying public DNS 4.2.2.3:53 (auto-detected as infra hub)
    # 2. Clockwork 30-second multicast PIM heartbeat (damped by periodicity + infra)
    # 3. Two unrelated hosts querying 4.2.2.3:53 with P1 malware DNS (must NOT chain)
    t0 = datetime(2026, 7, 1, 0, 0, 0)
    rows: list[dict[str, object]] = [
        _alert(
            t0 + timedelta(minutes=i),
            sid="100",
            desc="DNS query",
            prio="3",
            src=f"192.168.{i + 1}.10",
            dst="4.2.2.3",
            pdst="53",
            cls="Misc activity",
        )
        for i in range(20)
    ]
    # 12 clockwork 30-second PIM multicast alerts
    rows.extend(
        _alert(
            t0 + timedelta(hours=1, seconds=k * 30),
            sid="2189",
            desc="BAD-TRAFFIC IP Proto 103 PIM",
            prio="2",
            src="10.0.0.254",
            dst="224.0.0.13",
            psrc=None,
            pdst=None,
            cls="Detection of a non-standard protocol or event",
        )
        for k in range(12)
    )

    test_start = t0 + timedelta(hours=2)
    # Two unrelated compromised hosts querying the shared DNS hub 4.2.2.3 within 1 minute
    rows.append(
        _alert(
            test_start + timedelta(seconds=10),
            sid="9001",
            desc="ET TROJAN Zbot Covert DNS",
            prio="1",
            src="192.168.50.10",
            dst="4.2.2.3",
            pdst="53",
            cls="A Network Trojan was Detected",
        )
    )
    rows.append(
        _alert(
            test_start + timedelta(seconds=25),
            sid="9002",
            desc="ET EXPLOIT Remote Code Execution",
            prio="1",
            src="192.168.50.10",
            dst="198.51.100.5",
            pdst="443",
            cls="Web Application Attack",
        )
    )
    rows.append(
        _alert(
            test_start + timedelta(seconds=40),
            sid="9001",
            desc="ET TROJAN Zbot Covert DNS",
            prio="1",
            src="192.168.99.10",
            dst="4.2.2.3",
            pdst="53",
            cls="A Network Trojan was Detected",
        )
    )

    alerts = pl.DataFrame(rows).sort("Date")
    hubs = detect_infrastructure_hubs(alerts, before=test_start, min_peers=15)
    assert "4.2.2.3" in hubs

    risks = score_alert_risk(alerts, freq="h")
    pim_tail_score = float(
        alerts.with_columns(risks.alias("r")).filter(pl.col("SID") == "2189")["r"][-1]
    )
    assert pim_tail_score < 0.15  # Periodicity + multicast damping crushes clockwork PIM noise

    # With GraphWeaver hub exclusion, 192.168.50.10 and 192.168.99.10 stay separated (2 episodes)
    guarded = correlate_episodes(
        alerts,
        risk_scores=risks,
        test_start=test_start,
        suppress_infra_hubs=True,
    )
    assert len(guarded) == 2
    assert any(int(s) >= 2 for s in guarded["stage_count"].to_list())

    # Without hub exclusion, shared 4.2.2.3 merges both unrelated hosts into 1 black-hole episode
    unguarded = correlate_episodes(
        alerts,
        risk_scores=risks,
        test_start=test_start,
        suppress_infra_hubs=False,
        joint_time_cosine=False,
    )
    assert len(unguarded) == 1


def test_composite_gid_sid_prevents_rarity_bleed_and_episode_sid_collision() -> None:
    t0 = datetime(2026, 8, 1, 0, 0, 0)
    # 24 hours of benign TCP PAWS noise on GID 129, SID 4
    rows: list[dict[str, object]] = [
        {
            "Date": t0 + timedelta(hours=h, minutes=1),
            "GID": "129",
            "SID": "4",
            "Rev": "1",
            "Description": "TCP Timestamp is outside of PAWS window",
            "Classification": "Misc activity",
            "Priority": "3",
            "IPsrc": "10.0.0.10",
            "Psrc": "40000",
            "IPdst": "10.0.0.20",
            "Pdst": "80",
        }
        for h in range(24)
    ]
    # Hour 25: rare SMTP buffer overflow on GID 124, SAME numeric SID 4!
    test_ts = t0 + timedelta(hours=25)
    rows.append(
        {
            "Date": test_ts,
            "GID": "124",
            "SID": "4",
            "Rev": "1",
            "Description": "(smtp) Attempted specific command buffer overflow",
            "Classification": "Attempted Admin",
            "Priority": "1",
            "IPsrc": "198.51.100.9",
            "Psrc": "55555",
            "IPdst": "10.0.0.25",
            "Pdst": "25",
        }
    )
    alerts = pl.DataFrame(rows)
    scores = score_alert_risk(alerts, freq="h")
    # GID 124:4 must NOT inherit chronic rarity=0 from GID 129:4
    assert float(scores[-1]) > float(scores[-2]) + 0.30

    episodes = correlate_episodes(alerts, risk_scores=scores, test_start=test_ts)
    assert len(episodes) == 1
    assert episodes["sid_sequence"][0].to_list() == ["124:4"]
