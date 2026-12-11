"""Parsers for raw Snort and Suricata NIDS alert captures."""

import gzip
import ipaddress
import json
import re
from collections.abc import Generator, Iterable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Any, Final

import polars as pl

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

_ALERT_SCHEMA: Final[dict[str, pl.DataType]] = {
    "Date": pl.Datetime("us"),
    "GID": pl.String(),
    "SID": pl.String(),
    "Rev": pl.String(),
    "Description": pl.String(),
    "Classification": pl.String(),
    "Priority": pl.String(),
    "IPsrc": pl.String(),
    "Psrc": pl.String(),
    "IPdst": pl.String(),
    "Pdst": pl.String(),
}

type _AlertRow = tuple[
    datetime,
    str,
    str,
    str,
    str,
    str | None,
    str | None,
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

_SOTM34_FULL_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"(?P<month>\w{3})\s+(?P<day>\d{1,2})\s+"
    r"(?P<hour>\d{2}):(?P<minute>\d{2}):(?P<second>\d{2}) bastion snort: "
    r"\[(?P<gid>\d+):(?P<sid>\d+):(?P<rev>\d+)\] (?P<description>.*?)\s+"
    r"(?:\[Classification: (?P<classification>.*?)\]\s+)?"
    r"(?:\[Priority: (?P<priority>\d+)\]:?\s+)?"
    r"\{[^}]+\}\s+"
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


def resolve_data_path(path: Path | str) -> Path:
    """Resolve a dataset path from either the repo root or ``notebooks/``."""
    candidate = Path(path)
    if candidate.exists():
        return candidate
    if not candidate.is_absolute():
        parent_candidate = Path("..") / candidate
        if parent_candidate.exists():
            return parent_candidate
        repo_root = Path(__file__).resolve().parents[2]
        repo_candidate = repo_root / candidate
        if repo_candidate.exists():
            return repo_candidate
        # Also allow "../data/foo" passed while running from repository root.
        parts = candidate.parts
        if parts and parts[0] == "..":
            trimmed = repo_root.joinpath(*parts[1:])
            if trimmed.exists():
                return trimmed
    msg = f"Dataset path does not exist: {path}"
    raise FileNotFoundError(msg)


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


def _build_alerts_dataframe(
    rows: list[_AlertRow],
    source_path: Path,
    *,
    label: str = "Snort",
) -> pl.DataFrame:
    if not rows:
        msg = f"No valid {label} alerts found in {source_path}"
        raise ValueError(msg)
    columns = dict(zip(ALERT_COLUMNS, zip(*rows, strict=True), strict=True))
    return pl.DataFrame(columns, schema=_ALERT_SCHEMA).sort("Date", maintain_order=True)


def _parse_iso_or_numeric_date(
    raw_date: object, *, default_year: int | None = None
) -> datetime | None:
    if not isinstance(raw_date, str) or not raw_date.strip():
        return None
    text = raw_date.strip()
    # Normalize compact +HHMM/-HHMM timezone suffix (common in Suricata EVE) to +HH:MM
    if len(text) >= 5 and text[-5] in ("+", "-") and text[-4:].isdigit():
        text = f"{text[:-2]}:{text[-2:]}"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        if default_year is not None:
            return _parse_numeric_date(text, default_year)
        return None
    if parsed.tzinfo is not None:
        return parsed.astimezone(UTC).replace(tzinfo=None)
    return parsed


def _opt_str(value: object) -> str | None:
    if value is None or isinstance(value, bool):
        return None
    text = str(value).strip()
    return text if text else None


@contextmanager
def _open_text_file(file_path: Path) -> Generator[IO[str]]:
    """Open a plain-text or gzip-compressed NIDS log transparently as UTF-8 text."""
    with file_path.open("rb") as probe:
        magic = probe.read(2)
    if magic == b"\x1f\x8b":
        with gzip.open(file_path, "rt", encoding="utf-8", errors="replace") as gz_handle:
            yield gz_handle
    else:
        with file_path.open("r", encoding="utf-8", errors="replace") as txt_handle:
            yield txt_handle


def _split_ap(ap: object) -> tuple[str | None, str | None]:
    text = _opt_str(ap)
    if text is None:
        return None, None
    # Bracketed IPv6 endpoint: "[2001:db8::1]:443" or "[2001:db8::1]"
    if text.startswith("["):
        close_idx = text.find("]")
        if close_idx > 1:
            host = text[1:close_idx].strip() or None
            rest = text[close_idx + 1 :]
            if rest.startswith(":"):
                port = rest[1:]
                return host, (port if port.isdigit() else None)
            return host, None
    # Standard IPv4:port
    if text.count(":") == 1:
        host, port = text.rsplit(":", 1)
        return (host or None), (port if port.isdigit() else None)
    # Bare IPv6 address vs. unbracketed full IPv6:port
    if ":" in text:
        try:
            ipaddress.ip_address(text)
            return text, None
        except ValueError:
            host, port = text.rsplit(":", 1)
            if port.isdigit():
                try:
                    ipaddress.ip_address(host)
                    return host, port
                except ValueError:
                    pass
    return text, None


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


def parse_sotm34(
    path: Path | str,
    *,
    default_year: int = 2005,
    include_preprocessors: bool = False,
) -> pl.DataFrame:
    """Parse syslog-prefixed Snort alerts from Scan of the Month 34.

    By default only prioritized signature alerts (with ``[Priority: N]``) are included.
    Set ``include_preprocessors=True`` to also ingest Snort preprocessor and Spade
    anomaly alerts that omit ``[Priority: N]`` (stored with ``Priority=None``).
    """
    _validate_year(default_year)
    if not isinstance(include_preprocessors, bool):
        msg = f"include_preprocessors must be a bool, got {include_preprocessors!r}"
        raise ValueError(msg)
    file_path = Path(path)
    pattern = _SOTM34_FULL_PATTERN if include_preprocessors else _SOTM34_PATTERN
    rows: list[_AlertRow] = []

    with _open_text_file(file_path) as handle:
        for line in handle:
            matched = pattern.match(line.rstrip())
            if matched is None:
                continue
            parsed_date = _parse_syslog_date(matched, default_year)
            if parsed_date is None:
                continue
            rows.append(_extract_row(matched, parsed_date))

    return _build_alerts_dataframe(rows, file_path)


def parse_threatglass(path: Path | str, *, default_year: int = 2020) -> pl.DataFrame:
    """Parse fast-alert Snort logs from the Threatglass dataset.

    Defaults to a leap year (2020) because the Threatglass capture includes Feb 29.
    """
    _validate_year(default_year)
    file_path = Path(path)
    rows: list[_AlertRow] = []

    with _open_text_file(file_path) as handle:
        for line in handle:
            matched = _THREATGLASS_PATTERN.match(line.rstrip())
            if matched is None:
                continue
            parsed_date = _parse_numeric_date(matched.group("date"), default_year)
            if parsed_date is None:
                continue
            rows.append(_extract_row(matched, parsed_date))

    return _build_alerts_dataframe(rows, file_path)


def parse_usma_cdx(path: Path | str, *, default_year: int = 2009) -> pl.DataFrame:
    """Parse multi-line Snort full-alert blocks from the USMA CDX NSA capture."""
    _validate_year(default_year)
    file_path = Path(path)
    rows: list[_AlertRow] = []

    with _open_text_file(file_path) as handle:
        for block in _iter_alert_blocks(handle):
            matched = _USMA_SNORT_PATTERN.match(block)
            if matched is None:
                continue
            parsed_date = _parse_numeric_date(matched.group("date"), default_year)
            if parsed_date is None:
                continue
            rows.append(_extract_row(matched, parsed_date))

    return _build_alerts_dataframe(rows, file_path)


def _iter_jsonl_dicts(file_path: Path) -> Iterator[dict[str, Any]]:
    with _open_text_file(file_path) as handle:
        for raw_line in handle:
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                payload: Any = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict):
                yield payload


def parse_suricata_eve(path: Path | str) -> pl.DataFrame:
    """Parse Suricata EVE JSON-Lines alert records into normalized UTC timestamps."""
    file_path = Path(path)
    rows: list[_AlertRow] = []

    for payload in _iter_jsonl_dicts(file_path):
        if payload.get("event_type") != "alert":
            continue

        parsed_date = _parse_iso_or_numeric_date(payload.get("timestamp"))
        alert_obj = payload.get("alert")
        if parsed_date is None or not isinstance(alert_obj, dict):
            continue

        sid = _opt_str(alert_obj.get("signature_id"))
        desc = _opt_str(alert_obj.get("signature"))
        prio = _opt_str(alert_obj.get("severity"))
        ip_src = _opt_str(payload.get("src_ip"))
        ip_dst = _opt_str(payload.get("dest_ip"))
        if sid is None or desc is None or prio is None or ip_src is None or ip_dst is None:
            continue

        gid = _opt_str(alert_obj.get("gid")) or "1"
        rev = _opt_str(alert_obj.get("rev")) or "1"
        classification = _opt_str(alert_obj.get("category"))
        p_src = _opt_str(payload.get("src_port"))
        p_dst = _opt_str(payload.get("dest_port"))
        rows.append(
            (
                parsed_date,
                gid,
                sid,
                rev,
                desc,
                classification,
                prio,
                ip_src,
                p_src,
                ip_dst,
                p_dst,
            )
        )

    return _build_alerts_dataframe(rows, file_path, label="Suricata EVE")


def parse_snort3_json(path: Path | str, *, default_year: int = 2026) -> pl.DataFrame:
    """Parse Snort 3 ``alert_json`` JSON-Lines records into normalized alerts."""
    _validate_year(default_year)
    file_path = Path(path)
    rows: list[_AlertRow] = []

    for payload in _iter_jsonl_dicts(file_path):
        parsed_date = _parse_iso_or_numeric_date(
            payload.get("timestamp"),
            default_year=default_year,
        )
        sid = _opt_str(payload.get("sid"))
        desc = _opt_str(payload.get("msg"))
        prio = _opt_str(payload.get("priority"))
        if parsed_date is None or sid is None or desc is None or prio is None:
            continue

        ip_src = _opt_str(payload.get("src_addr"))
        p_src = _opt_str(payload.get("src_port"))
        if ip_src is None:
            ip_src, ap_psrc = _split_ap(payload.get("src_ap"))
            p_src = p_src or ap_psrc

        ip_dst = _opt_str(payload.get("dst_addr"))
        p_dst = _opt_str(payload.get("dst_port"))
        if ip_dst is None:
            ip_dst, ap_pdst = _split_ap(payload.get("dst_ap"))
            p_dst = p_dst or ap_pdst

        if ip_src is None or ip_dst is None:
            continue

        gid = _opt_str(payload.get("gid")) or "1"
        rev = _opt_str(payload.get("rev")) or "1"
        classification = _opt_str(payload.get("class"))
        rows.append(
            (
                parsed_date,
                gid,
                sid,
                rev,
                desc,
                classification,
                prio,
                ip_src,
                p_src,
                ip_dst,
                p_dst,
            )
        )

    return _build_alerts_dataframe(rows, file_path, label="Snort 3 JSON")
