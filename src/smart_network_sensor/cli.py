"""Command-line interface for triaging Snort and Suricata NIDS captures."""

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import polars as pl

from smart_network_sensor._validation import Frequency
from smart_network_sensor.correlation import (
    correlate_episodes,
    score_alert_risk,
    summarize_episodes,
)
from smart_network_sensor.parsers import (
    parse_snort3_json,
    parse_sotm34,
    parse_suricata_eve,
    parse_threatglass,
    parse_usma_cdx,
)
from smart_network_sensor.reporting import format_episodes_table

type LogFormat = Literal["suricata", "snort3", "sotm34", "threatglass", "usma_cdx"]


def _parse_capture(
    path: Path,
    log_format: LogFormat,
    *,
    default_year: int | None,
    include_preprocessors: bool,
) -> pl.DataFrame:
    if log_format == "suricata":
        return parse_suricata_eve(path)
    if log_format == "snort3":
        return (
            parse_snort3_json(path, default_year=default_year)
            if default_year is not None
            else parse_snort3_json(path)
        )
    if log_format == "sotm34":
        return (
            parse_sotm34(
                path,
                default_year=default_year,
                include_preprocessors=include_preprocessors,
            )
            if default_year is not None
            else parse_sotm34(path, include_preprocessors=include_preprocessors)
        )
    if log_format == "threatglass":
        return (
            parse_threatglass(path, default_year=default_year)
            if default_year is not None
            else parse_threatglass(path)
        )
    return (
        parse_usma_cdx(path, default_year=default_year)
        if default_year is not None
        else parse_usma_cdx(path)
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="smart-network-sensor",
        description=(
            "Parse Snort/Suricata NIDS logs (plain text or .gz), score causal RBA risk, "
            "and correlate GraphWeaver MITRE ATT&CK attack episodes."
        ),
    )
    parser.add_argument("path", type=Path, help="Path to a NIDS alert log (.log, .jsonl, or .gz).")
    parser.add_argument(
        "-f",
        "--format",
        dest="log_format",
        required=True,
        choices=("suricata", "snort3", "sotm34", "threatglass", "usma_cdx"),
        help="Input log format.",
    )
    parser.add_argument(
        "--default-year",
        type=int,
        default=None,
        help="Override default year for yearless Snort timestamps.",
    )
    parser.add_argument(
        "--include-preprocessors",
        action="store_true",
        help="Include priority-less preprocessor/Spade lines when parsing SotM34 syslog logs.",
    )
    parser.add_argument(
        "--freq",
        choices=("h", "D"),
        default="h",
        help="Bucket frequency for causal rarity tracking (default: h).",
    )
    parser.add_argument(
        "--test-start",
        type=str,
        default=None,
        help="Optional ISO-8601 start timestamp for episode triage (default: full capture).",
    )
    parser.add_argument(
        "--risk-threshold",
        type=float,
        default=0.52,
        help="Minimum RBA risk score for episode escalation (default: 0.52).",
    )
    parser.add_argument(
        "--time-threshold-minutes",
        type=float,
        default=15.0,
        help="Maximum Time-Cosine correlation window in minutes (default: 15.0).",
    )
    parser.add_argument(
        "--theta-seconds",
        type=float,
        default=1350.0,
        help="Entity cosine-distance penalty weight in seconds (default: 1350.0).",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=10,
        help="Number of top episodes to print (default: 10).",
    )
    parser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Emit summary and top episodes as JSON.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the NIDS triage CLI and return a process exit code."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        test_start = datetime.fromisoformat(args.test_start) if args.test_start else None
        alerts = _parse_capture(
            args.path,
            args.log_format,
            default_year=args.default_year,
            include_preprocessors=bool(args.include_preprocessors),
        )
        freq: Frequency = args.freq
        risk = score_alert_risk(alerts, freq=freq)
        episodes = correlate_episodes(
            alerts,
            risk_scores=risk,
            test_start=test_start,
            risk_threshold=args.risk_threshold,
            time_threshold=timedelta(minutes=args.time_threshold_minutes),
            theta_seconds=args.theta_seconds,
        )
        effective_start = test_start if test_start is not None else alerts["Date"][0]
        summary = summarize_episodes(alerts, episodes, test_start=effective_start)
        top_table = format_episodes_table(episodes, top_n=args.top)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.as_json:
        payload: dict[str, Any] = {
            "summary": asdict(summary),
            "episodes": top_table.to_dicts(),
        }
        print(json.dumps(payload, indent=2))
        return 0

    print(
        f"Parsed {len(alerts):,} alerts -> {summary.episode_count:,} correlated episodes "
        f"({summary.compression_ratio:.2f}% compression, "
        f"{summary.multi_stage_episodes:,} multi-stage, "
        f"{summary.priority1_recall:.1f}% P1 recall)"
    )
    if not top_table.is_empty():
        with pl.Config(tbl_cols=-1, tbl_rows=args.top, tbl_width_chars=140):
            print(top_table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
