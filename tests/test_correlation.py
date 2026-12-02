from datetime import datetime, timedelta

import pandas as pd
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

    alerts = pd.DataFrame(rows)
    scores = score_alert_risk(alerts, freq="h", weights=RiskWeights())

    assert len(scores) == len(alerts)
    assert ((scores >= 0.0) & (scores <= 1.0)).all()

    chronic_tail_score = float(scores.iloc[47])
    attack_burst_mean = float(scores.iloc[48:].mean())
    rare_p1_last = float(scores.iloc[-1])

    assert attack_burst_mean > chronic_tail_score + 0.35
    assert rare_p1_last > 0.75


def test_correlate_episodes_separates_simultaneous_attacks_links_pivots_and_keeps_boundaries() -> (
    None
):
    t_win = datetime(2026, 5, 2, 12, 0, 0)
    alerts = pd.DataFrame(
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
    anomalies = {
        "5001": [
            AnomalyWindow(start=pd.Timestamp(t_win), end=pd.Timestamp(t_win + timedelta(hours=1)))
        ]
    }
    episodes = correlate_episodes(
        alerts,
        risk_scores=risk,
        anomalies=anomalies,
        test_start=pd.Timestamp(t_win),
        risk_threshold=0.65,
    )

    assert tuple(episodes.columns) == EPISODE_COLUMNS
    assert len(episodes) == 2  # Campaign 1 (2-step pivot) and Campaign 2 separated cleanly!

    camp1 = episodes.iloc[0]
    assert camp1["alert_count"] == 2
    assert camp1["sid_sequence"] == ("5001", "5002")
    assert ("198.51.100.7", "10.1.1.10", "80") in camp1["flows"]
    assert ("10.1.1.10", "10.1.1.20", "445") in camp1["flows"]
    assert camp1["IPsrc"] == frozenset({"198.51.100.7", "10.1.1.10"})

    camp2 = episodes.iloc[1]
    assert camp2["alert_count"] == 1
    assert camp2["IPsrc"] == frozenset({"203.0.113.99"})
    assert camp2["IPdst"] == frozenset({"172.20.5.8"})

    ep_summary = summarize_episodes(alerts, episodes, test_start=pd.Timestamp(t_win))
    assert isinstance(ep_summary, EpisodeSummary)
    assert ep_summary.raw_test_alerts == 4
    assert ep_summary.episode_count == 2
    assert ep_summary.priority1_test_alerts == 3
    assert ep_summary.priority1_retained_alerts == 3
    assert ep_summary.priority1_recall == pytest.approx(100.0)


def test_risk_weights_validation() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        RiskWeights(variety_1h=-0.1)
    with pytest.raises(ValueError, match="positive"):
        RiskWeights(
            variety_1h=0.0,
            accumulation_1m=0.0,
            rule_level=0.0,
            rarity_1d=0.0,
            conformal_surprise=0.0,
        )


def test_correlation_unsorted_index_conformal_surprise_and_edge_cases() -> None:
    t0 = datetime(2026, 6, 1, 10, 0, 0)
    alerts = pd.DataFrame(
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
        ],
        index=[42, 7],
    )
    sid_p = pd.DataFrame({"101": [0.001]}, index=pd.DatetimeIndex([pd.Timestamp(t0)]))
    scores = score_alert_risk(alerts, sid_p_values=sid_p, freq="h")
    baseline = score_alert_risk(alerts, freq="h")
    assert list(scores.index) == [42, 7]
    assert float(scores.loc[7]) > float(baseline.loc[7]) + 0.04

    empty_alerts = alerts.iloc[0:0]
    empty_scores = score_alert_risk(empty_alerts)
    assert empty_scores.empty
    empty_ep = correlate_episodes(empty_alerts)
    assert tuple(empty_ep.columns) == EPISODE_COLUMNS
    assert empty_ep.empty

    zero_summary = summarize_episodes(alerts, empty_ep, test_start=pd.Timestamp(t0))
    assert zero_summary.raw_test_alerts == 2
    assert zero_summary.episode_count == 0
    assert zero_summary.compression_ratio == pytest.approx(100.0)

    with pytest.raises(ValueError, match="time_threshold"):
        correlate_episodes(alerts, time_threshold=timedelta(seconds=0))
    with pytest.raises(ValueError, match="Length mismatch"):
        correlate_episodes(alerts, risk_scores=scores.iloc[:1])
    with pytest.raises(ValueError, match="missing required columns"):
        score_alert_risk(pd.DataFrame({"Date": [t0]}))
