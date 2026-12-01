"""Parsers for raw Snort NIDS alert captures."""

import re
from collections.abc import Iterable, Iterator
from datetime import datetime
from pathlib import Path
from typing import Final

import pandas as pd

ALERT_COLUMNS: Final[tuple[str, ...]] = (
    "Date",
    "GID",
    "SID",
    "Rev",
    "Description",
    "Classification",
    "Priority",
    "IPsrc",
    "Psrc",
    "IPdst",
    "Pdst",
)

type _AlertRow = tuple[
    datetime,
    str,
    str,
    str,
    str,
    str | None,
    str,
    str,
    str | None,
    str,
    str | None,
]

_SYSLOG_MONTHS: Final[dict[str, int]] = {
    "Jan": 1,
    "Feb": 2,
    "Mar": 3,
    "Apr": 4,
    "May": 5,
    "Jun": 6,
    "Jul": 7,
    "Aug": 8,
    "Sep": 9,
    "Oct": 10,
    "Nov": 11,
    "Dec": 12,
}

_SOTM34_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"(?P<month>\w{3})\s+(?P<day>\d{1,2})\s+"
    r"(?P<hour>\d{2}):(?P<minute>\d{2}):(?P<second>\d{2}) bastion snort: "
    r"\[(?P<gid>\d+):(?P<sid>\d+):(?P<rev>\d+)\] (?P<description>.*?) "
    r"(?:\[Classification: (?P<classification>.*?)\] )?"
    r"\[Priority: (?P<priority>\d+)\].*?\s+"
    r"(?P<ipsrc>(?:\d+\.){3}\d+)(?::(?P<psrc>\d+))? -> "
    r"(?P<ipdst>(?:\d+\.){3}\d+)(?::(?P<pdst>\d+))?$"
)

_THREATGLASS_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"(?P<date>\d{2}/\d{2}-\d{2}:\d{2}:\d{2}\.\d{6})\s+\[\*\*\] "
    r"\[(?P<gid>\d+):(?P<sid>\d+):(?P<rev>\d+)\] (?P<description>.*?) \[\*\*\] "
    r"(?:\[Classification: (?P<classification>.*?)\] )?"
    r"\[Priority: (?P<priority>\d+)\].*?\s+"
    r"(?P<ipsrc>(?:\d+\.){3}\d+)(?::(?P<psrc>\d+))? -> "
    r"(?P<ipdst>(?:\d+\.){3}\d+)(?::(?P<pdst>\d+))?$"
)

_USMA_SNORT_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"\[\*\*\] \[(?P<gid>\d+):(?P<sid>\d+):(?P<rev>\d+)\] (?P<description>.*?) \[\*\*\]\s+"
    r"(?:\[Classification: (?P<classification>.*?)\] )?"
    r"\[Priority: (?P<priority>\d+)\]\s+"
    r"(?P<date>\d{2}/\d{2}-\d{2}:\d{2}:\d{2}\.\d{6})\s+"
    r"(?P<ipsrc>(?:\d+\.){3}\d+)(?::(?P<psrc>\d+))? -> "
    r"(?P<ipdst>(?:\d+\.){3}\d+)(?::(?P<pdst>\d+))?(?:\s|$)"
)


def _validate_year(default_year: int) -> None:
    if isinstance(default_year, bool) or not 1 <= default_year <= 9999:
        msg = f"default_year must be between 1 and 9999, got {default_year}"
        raise ValueError(msg)


def _parse_numeric_date(raw_date: str, default_year: int) -> datetime | None:
    try:
        return datetime.strptime(
            f"{default_year:04d}/{raw_date}",
            "%Y/%m/%d-%H:%M:%S.%f",
        )
    except ValueError:
        return None


def _parse_syslog_date(matched: re.Match[str], default_year: int) -> datetime | None:
    month = _SYSLOG_MONTHS.get(matched.group("month"))
    if month is None:
        return None
    try:
        return datetime(
            default_year,
            month,
            int(matched.group("day")),
            int(matched.group("hour")),
            int(matched.group("minute")),
            int(matched.group("second")),
        )
    except ValueError:
        return None


def _iter_alert_blocks(lines: Iterable[str]) -> Iterator[str]:
    current_parts: list[str] = []
    for raw_line in lines:
        stripped = raw_line.strip()
        if stripped:
            current_parts.append(stripped)
        elif current_parts:
            yield " ".join(current_parts)
            current_parts = []
    if current_parts:
        yield " ".join(current_parts)


def _build_alerts_dataframe(rows: list[_AlertRow], source_path: Path) -> pd.DataFrame:
    if not rows:
        msg = f"No valid Snort alerts found in {source_path}"
        raise ValueError(msg)
    return (
        pd.DataFrame(rows, columns=list(ALERT_COLUMNS))
        .sort_values(by="Date", kind="mergesort")
        .reset_index(drop=True)
    )


def _extract_row(matched: re.Match[str], parsed_date: datetime) -> _AlertRow:
    return (
        parsed_date,
        matched.group("gid"),
        matched.group("sid"),
        matched.group("rev"),
        matched.group("description"),
        matched.group("classification"),
        matched.group("priority"),
        matched.group("ipsrc"),
        matched.group("psrc"),
        matched.group("ipdst"),
        matched.group("pdst"),
    )


def parse_sotm34(path: Path | str, *, default_year: int = 2005) -> pd.DataFrame:
    """Parse syslog-prefixed Snort alerts from Scan of the Month 34."""
    _validate_year(default_year)
    file_path = Path(path)
    rows: list[_AlertRow] = []

    with file_path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            matched = _SOTM34_PATTERN.match(line.rstrip())
            if matched is None:
                continue
            parsed_date = _parse_syslog_date(matched, default_year)
            if parsed_date is None:
                continue
            rows.append(_extract_row(matched, parsed_date))

    return _build_alerts_dataframe(rows, file_path)


def parse_threatglass(path: Path | str, *, default_year: int = 2020) -> pd.DataFrame:
    """Parse fast-alert Snort logs from the Threatglass dataset.

    Defaults to a leap year (2020) because the Threatglass capture includes Feb 29.
    """
    _validate_year(default_year)
    file_path = Path(path)
    rows: list[_AlertRow] = []

    with file_path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            matched = _THREATGLASS_PATTERN.match(line.rstrip())
            if matched is None:
                continue
            parsed_date = _parse_numeric_date(matched.group("date"), default_year)
            if parsed_date is None:
                continue
            rows.append(_extract_row(matched, parsed_date))

    return _build_alerts_dataframe(rows, file_path)


def parse_usma_cdx(path: Path | str, *, default_year: int = 2009) -> pd.DataFrame:
    """Parse multi-line Snort full-alert blocks from the USMA CDX NSA capture."""
    _validate_year(default_year)
    file_path = Path(path)
    rows: list[_AlertRow] = []

    with file_path.open("r", encoding="utf-8", errors="replace") as handle:
        for block in _iter_alert_blocks(handle):
            matched = _USMA_SNORT_PATTERN.match(block)
            if matched is None:
                continue
            parsed_date = _parse_numeric_date(matched.group("date"), default_year)
            if parsed_date is None:
                continue
            rows.append(_extract_row(matched, parsed_date))

    return _build_alerts_dataframe(rows, file_path)
