from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest

from smart_network_sensor.parsers import (
    ALERT_COLUMNS,
    parse_sotm34,
    parse_threatglass,
    parse_usma_cdx,
)


def test_parse_sotm34_handles_double_space_days_and_optional_fields(tmp_path: Path) -> None:
    log = tmp_path / "sotm34"
    log.write_text(
        "\n".join(
            [
                "Mar  1 08:05:10 bastion snort: [1:483:5] ICMP PING "
                "[Classification: Misc activity] [Priority: 3]: "
                "{ICMP} 70.81.243.88 -> 11.11.79.100",
                "Feb 25 12:23:54 bastion snort: [1:2003:8] MS-SQL Worm "
                "[Priority: 2]: {UDP} 61.185.28.41:1067 -> 11.11.79.89:1434",
                "Feb 30 12:23:55 bastion snort: [1:2003:8] Bad Date "
                "[Priority: 2]: {UDP} 61.185.28.41:1067 -> 11.11.79.89:1434",
                "Feb 25 12:24:00 bastion sshd[123]: unrelated syslog line",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    df = parse_sotm34(log, default_year=2005)

    assert tuple(df.columns) == ALERT_COLUMNS
    assert len(df) == 2
    # Sorted chronologically: Feb 25 comes before Mar 1
    assert pd.Timestamp(df.iloc[0]["Date"]).to_pydatetime() == datetime(2005, 2, 25, 12, 23, 54)
    assert pd.isna(df.iloc[0]["Classification"])
    assert df.iloc[0]["Psrc"] == "1067"
    assert df.iloc[0]["Pdst"] == "1434"
    assert pd.Timestamp(df.iloc[1]["Date"]).to_pydatetime() == datetime(2005, 3, 1, 8, 5, 10)
    assert df.iloc[1]["Classification"] == "Misc activity"
    assert pd.isna(df.iloc[1]["Psrc"])
    assert pd.isna(df.iloc[1]["Pdst"])


def test_parse_threatglass_handles_leap_day_and_sorts(tmp_path: Path) -> None:
    log = tmp_path / "threatglass"
    log.write_text(
        "\n".join(
            [
                "05/30-19:09:10.917356  [**] [1:527:8] BAD-TRAFFIC same SRC/DST [**] "
                "[Classification: Potentially Bad Traffic] [Priority: 2] "
                "{UDP} 0.0.0.0:68 -> 255.255.255.255:67",
                "02/29-01:02:03.123456  [**] [1:2012811:2] ET DNS Query [**] "
                "[Priority: 2] {ICMP} 192.168.88.10 -> 4.2.2.3",
                "02/30-01:02:03.123456  [**] [1:2012811:2] Invalid Date [**] "
                "[Priority: 2] {ICMP} 192.168.88.10 -> 4.2.2.3",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    df = parse_threatglass(str(log))

    assert tuple(df.columns) == ALERT_COLUMNS
    assert len(df) == 2
    assert pd.Timestamp(df.iloc[0]["Date"]).to_pydatetime() == datetime(
        2020, 2, 29, 1, 2, 3, 123456
    )
    assert df.iloc[0]["SID"] == "2012811"
    assert pd.isna(df.iloc[0]["Classification"])
    assert pd.isna(df.iloc[0]["Psrc"])
    assert pd.Timestamp(df.iloc[1]["Date"]).to_pydatetime() == datetime(
        2020, 5, 30, 19, 9, 10, 917356
    )
    assert df.iloc[1]["IPdst"] == "255.255.255.255"


def test_parse_usma_cdx_handles_multiline_crlf_blocks(tmp_path: Path) -> None:
    log = tmp_path / "nsa"
    log.write_bytes(
        b"[**] [129:4:1] TCP Timestamp is outside of PAWS window [**]\r\n"
        b"[Priority: 3] \r\n"
        b"11/08-09:45:54.394828 7.204.241.161:25 -> 10.1.60.203:50176\r\n"
        b"TCP TTL:64 TOS:0x0 ID:1283 IpLen:20 DgmLen:40 DF\r\n"
        b"\r\n"
        b"[**] [1:384:5] ICMP PING [**]\r\n"
        b"[Classification: Misc activity] [Priority: 3] \r\n"
        b"11/08-09:43:09.173299 10.1.60.203 -> 7.204.241.161\r\n"
        b"ICMP TTL:63\r\n"
        b"\r\n"
        b"[**] [1:384:5] Bad Date Block [**]\r\n"
        b"[Priority: 3] \r\n"
        b"02/30-09:43:09.173299 10.1.60.203 -> 7.204.241.161\r\n"
    )

    df = parse_usma_cdx(log, default_year=2009)

    assert tuple(df.columns) == ALERT_COLUMNS
    assert len(df) == 2
    assert pd.Timestamp(df.iloc[0]["Date"]).to_pydatetime() == datetime(
        2009, 11, 8, 9, 43, 9, 173299
    )
    assert df.iloc[0]["Classification"] == "Misc activity"
    assert pd.isna(df.iloc[0]["Psrc"])
    assert pd.isna(df.iloc[0]["Pdst"])
    assert pd.Timestamp(df.iloc[1]["Date"]).to_pydatetime() == datetime(
        2009, 11, 8, 9, 45, 54, 394828
    )
    assert df.iloc[1]["SID"] == "4"
    assert pd.isna(df.iloc[1]["Classification"])
    assert df.iloc[1]["Pdst"] == "50176"


@pytest.mark.parametrize("parser", [parse_sotm34, parse_threatglass, parse_usma_cdx])
def test_parsers_raise_on_missing_file(
    tmp_path: Path,
    parser: Callable[[Path], pd.DataFrame],
) -> None:
    with pytest.raises(FileNotFoundError):
        parser(tmp_path / "does_not_exist")


@pytest.mark.parametrize("parser", [parse_sotm34, parse_threatglass, parse_usma_cdx])
def test_parsers_raise_when_no_alerts_match(
    tmp_path: Path,
    parser: Callable[[Path], pd.DataFrame],
) -> None:
    empty = tmp_path / "empty.log"
    empty.write_text("not a snort alert\n\nstill nothing\n", encoding="utf-8")
    with pytest.raises(ValueError, match="No valid Snort alerts"):
        parser(empty)
