from datetime import datetime
from pathlib import Path
from typing import Any, Protocol, cast

import polars as pl
import pytest

from smart_network_sensor.parsers import (
    ALERT_COLUMNS,
    parse_snort3_json,
    parse_sotm34,
    parse_suricata_eve,
    parse_threatglass,
    parse_usma_cdx,
    resolve_data_path,
)


class _AlertParser(Protocol):
    def __call__(self, path: Path | str, *, default_year: int = ...) -> pl.DataFrame: ...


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
    assert isinstance(df.schema["Date"], pl.Datetime)
    assert len(df) == 2

    # Sorted chronologically: Feb 25 comes before Mar 1; assert all 11 columns
    first = df.row(0, named=True)
    assert first["Date"] == datetime(2005, 2, 25, 12, 23, 54)
    assert first["GID"] == "1"
    assert first["SID"] == "2003"
    assert first["Rev"] == "8"
    assert first["Description"] == "MS-SQL Worm"
    assert first["Classification"] is None
    assert first["Priority"] == "2"
    assert first["IPsrc"] == "61.185.28.41"
    assert first["Psrc"] == "1067"
    assert first["IPdst"] == "11.11.79.89"
    assert first["Pdst"] == "1434"

    second = df.row(1, named=True)
    assert second["Date"] == datetime(2005, 3, 1, 8, 5, 10)
    assert second["GID"] == "1"
    assert second["SID"] == "483"
    assert second["Rev"] == "5"
    assert second["Description"] == "ICMP PING"
    assert second["Classification"] == "Misc activity"
    assert second["Priority"] == "3"
    assert second["IPsrc"] == "70.81.243.88"
    assert second["Psrc"] is None
    assert second["IPdst"] == "11.11.79.100"
    assert second["Pdst"] is None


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
    assert isinstance(df.schema["Date"], pl.Datetime)
    assert len(df) == 2

    first = df.row(0, named=True)
    assert first["Date"] == datetime(2020, 2, 29, 1, 2, 3, 123456)
    assert first["GID"] == "1"
    assert first["SID"] == "2012811"
    assert first["Rev"] == "2"
    assert first["Description"] == "ET DNS Query"
    assert first["Classification"] is None
    assert first["Priority"] == "2"
    assert first["IPsrc"] == "192.168.88.10"
    assert first["Psrc"] is None
    assert first["IPdst"] == "4.2.2.3"
    assert first["Pdst"] is None

    second = df.row(1, named=True)
    assert second["Date"] == datetime(2020, 5, 30, 19, 9, 10, 917356)
    assert second["GID"] == "1"
    assert second["SID"] == "527"
    assert second["Rev"] == "8"
    assert second["Description"] == "BAD-TRAFFIC same SRC/DST"
    assert second["Classification"] == "Potentially Bad Traffic"
    assert second["Priority"] == "2"
    assert second["IPsrc"] == "0.0.0.0"
    assert second["Psrc"] == "68"
    assert second["IPdst"] == "255.255.255.255"
    assert second["Pdst"] == "67"


def test_parse_usma_cdx_handles_multiline_crlf_blocks(tmp_path: Path) -> None:
    log = tmp_path / "nsa"
    # Invalid block placed between two valid blocks so the final valid block
    # sits at EOF with no trailing blank line (exercising EOF flush).
    log.write_bytes(
        b"[**] [129:4:1] TCP Timestamp is outside of PAWS window [**]\r\n"
        b"[Priority: 3] \r\n"
        b"11/08-09:45:54.394828 7.204.241.161:25 -> 10.1.60.203:50176\r\n"
        b"TCP TTL:64 TOS:0x0 ID:1283 IpLen:20 DgmLen:40 DF\r\n"
        b"\r\n"
        b"[**] [1:384:5] Bad Date Block [**]\r\n"
        b"[Priority: 3] \r\n"
        b"02/30-09:43:09.173299 10.1.60.203 -> 7.204.241.161\r\n"
        b"\r\n"
        b"[**] [1:384:5] ICMP PING [**]\r\n"
        b"[Classification: Misc activity] [Priority: 3] \r\n"
        b"11/08-09:43:09.173299 10.1.60.203 -> 7.204.241.161\r\n"
        b"ICMP TTL:63\r\n"
    )

    df = parse_usma_cdx(log, default_year=2009)

    assert tuple(df.columns) == ALERT_COLUMNS
    assert isinstance(df.schema["Date"], pl.Datetime)
    assert len(df) == 2

    first = df.row(0, named=True)
    assert first["Date"] == datetime(2009, 11, 8, 9, 43, 9, 173299)
    assert first["GID"] == "1"
    assert first["SID"] == "384"
    assert first["Rev"] == "5"
    assert first["Description"] == "ICMP PING"
    assert first["Classification"] == "Misc activity"
    assert first["Priority"] == "3"
    assert first["IPsrc"] == "10.1.60.203"
    assert first["Psrc"] is None
    assert first["IPdst"] == "7.204.241.161"
    assert first["Pdst"] is None

    second = df.row(1, named=True)
    assert second["Date"] == datetime(2009, 11, 8, 9, 45, 54, 394828)
    assert second["GID"] == "129"
    assert second["SID"] == "4"
    assert second["Rev"] == "1"
    assert second["Description"] == "TCP Timestamp is outside of PAWS window"
    assert second["Classification"] is None
    assert second["Priority"] == "3"
    assert second["IPsrc"] == "7.204.241.161"
    assert second["Psrc"] == "25"
    assert second["IPdst"] == "10.1.60.203"
    assert second["Pdst"] == "50176"


@pytest.mark.parametrize("parser", [parse_sotm34, parse_threatglass, parse_usma_cdx])
def test_parsers_raise_on_missing_file(
    tmp_path: Path,
    parser: _AlertParser,
) -> None:
    with pytest.raises(FileNotFoundError):
        parser(tmp_path / "does_not_exist")


@pytest.mark.parametrize("parser", [parse_sotm34, parse_threatglass, parse_usma_cdx])
def test_parsers_raise_on_empty_zero_byte_file(
    tmp_path: Path,
    parser: _AlertParser,
) -> None:
    empty = tmp_path / "zero.log"
    empty.write_bytes(b"")
    with pytest.raises(ValueError, match="No valid Snort alerts"):
        parser(empty)


@pytest.mark.parametrize("parser", [parse_sotm34, parse_threatglass, parse_usma_cdx])
def test_parsers_raise_when_no_alerts_match(
    tmp_path: Path,
    parser: _AlertParser,
) -> None:
    empty = tmp_path / "empty.log"
    empty.write_text("not a snort alert\n\nstill nothing\n", encoding="utf-8")
    with pytest.raises(ValueError, match="No valid Snort alerts"):
        parser(empty)


@pytest.mark.parametrize("parser", [parse_sotm34, parse_threatglass, parse_usma_cdx])
@pytest.mark.parametrize("invalid_year", [0, -1, 10000])
def test_parsers_raise_on_invalid_default_year(
    tmp_path: Path,
    parser: _AlertParser,
    invalid_year: int,
) -> None:
    log = tmp_path / "any.log"
    log.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="default_year"):
        parser(log, default_year=invalid_year)


def test_parsers_accept_sub_1000_default_year(tmp_path: Path) -> None:
    sotm = tmp_path / "sotm"
    sotm.write_text(
        "Feb 25 12:23:54 bastion snort: [1:2003:8] MS-SQL Worm "
        "[Priority: 2]: {UDP} 61.185.28.41:1067 -> 11.11.79.89:1434\n",
        encoding="utf-8",
    )
    tg = tmp_path / "tg"
    tg.write_text(
        "05/30-19:09:10.917356  [**] [1:527:8] BAD-TRAFFIC [**] "
        "[Priority: 2] {UDP} 0.0.0.0:68 -> 255.255.255.255:67\n",
        encoding="utf-8",
    )
    usma = tmp_path / "usma"
    usma.write_text(
        "[**] [1:384:5] ICMP PING [**]\n"
        "[Priority: 3]\n"
        "11/08-09:43:09.173299 10.1.60.203 -> 7.204.241.161\n",
        encoding="utf-8",
    )

    assert parse_sotm34(sotm, default_year=500)["Date"][0].year == 500
    assert parse_threatglass(tg, default_year=500)["Date"][0].year == 500
    assert parse_usma_cdx(usma, default_year=500)["Date"][0].year == 500


def test_parsers_reject_malformed_ip_and_trailing_port_garbage(tmp_path: Path) -> None:
    sotm = tmp_path / "sotm_malformed"
    sotm.write_text(
        "\n".join(
            [
                "Feb 25 12:23:54 bastion snort: [1:2003:8] Bad Src IP "
                "[Priority: 2]: {UDP} 999.192.168.1.1:1067 -> 11.11.79.89:1434",
                "Feb 25 12:23:55 bastion snort: [1:2003:8] Trailing Port Junk "
                "[Priority: 2]: {UDP} 61.185.28.41:1067 -> 11.11.79.89:1434junk",
                "Feb 25 12:23:56 bastion snort: [1:2003:8] Extra Dst Octet "
                "[Priority: 2]: {ICMP} 61.185.28.41 -> 11.11.79.89.99",
                "Feb 25 12:23:57 bastion snort: [1:100:1] Valid Alert "
                "[Priority: 2]: {UDP} 61.185.28.41:1067 -> 11.11.79.89:1434",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    tg = tmp_path / "tg_malformed"
    tg.write_text(
        "\n".join(
            [
                "05/30-19:09:10.917356  [**] [1:527:8] Bad Src IP [**] "
                "[Priority: 2] {UDP} 999.192.168.1.1:68 -> 255.255.255.255:67",
                "05/30-19:09:11.917356  [**] [1:527:8] Trailing Port Junk [**] "
                "[Priority: 2] {UDP} 0.0.0.0:68 -> 255.255.255.255:67junk",
                "05/30-19:09:12.917356  [**] [1:100:1] Valid Alert [**] "
                "[Priority: 2] {UDP} 0.0.0.0:68 -> 255.255.255.255:67",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    usma = tmp_path / "usma_malformed"
    usma.write_text(
        "[**] [1:527:8] Trailing Port Junk [**]\n"
        "[Priority: 3]\n"
        "11/08-09:45:54.394828 7.204.241.161:25 -> 10.1.60.203:50176junk\n"
        "TCP TTL:64\n"
        "\n"
        "[**] [1:527:8] Extra Dst Octet [**]\n"
        "[Priority: 3]\n"
        "11/08-09:45:55.394828 7.204.241.161 -> 10.1.60.203.99\n"
        "ICMP TTL:64\n"
        "\n"
        "[**] [1:100:1] Valid Alert [**]\n"
        "[Priority: 3]\n"
        "11/08-09:45:56.394828 7.204.241.161:25 -> 10.1.60.203:50176\n"
        "TCP TTL:64\n",
        encoding="utf-8",
    )

    assert parse_sotm34(sotm)["SID"].to_list() == ["100"]
    assert parse_threatglass(tg)["SID"].to_list() == ["100"]
    assert parse_usma_cdx(usma)["SID"].to_list() == ["100"]


def test_parsers_preserve_input_order_for_identical_timestamps(tmp_path: Path) -> None:
    sotm = tmp_path / "sotm_ties"
    sotm.write_text(
        "\n".join(
            [
                "Feb 25 12:23:54 bastion snort: [1:300:1] First "
                "[Priority: 2]: {UDP} 1.1.1.1:10 -> 2.2.2.2:20",
                "Feb 25 12:23:54 bastion snort: [1:100:1] Second "
                "[Priority: 2]: {UDP} 1.1.1.1:10 -> 2.2.2.2:20",
                "Feb 25 12:23:54 bastion snort: [1:200:1] Third "
                "[Priority: 2]: {UDP} 1.1.1.1:10 -> 2.2.2.2:20",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    tg = tmp_path / "tg_ties"
    tg.write_text(
        "\n".join(
            [
                "05/30-19:09:10.917356  [**] [1:300:1] First [**] "
                "[Priority: 2] {UDP} 1.1.1.1:10 -> 2.2.2.2:20",
                "05/30-19:09:10.917356  [**] [1:100:1] Second [**] "
                "[Priority: 2] {UDP} 1.1.1.1:10 -> 2.2.2.2:20",
                "05/30-19:09:10.917356  [**] [1:200:1] Third [**] "
                "[Priority: 2] {UDP} 1.1.1.1:10 -> 2.2.2.2:20",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    usma = tmp_path / "usma_ties"
    usma.write_text(
        "[**] [1:300:1] First [**]\n"
        "[Priority: 3]\n"
        "11/08-09:45:54.394828 1.1.1.1:10 -> 2.2.2.2:20\n\n"
        "[**] [1:100:1] Second [**]\n"
        "[Priority: 3]\n"
        "11/08-09:45:54.394828 1.1.1.1:10 -> 2.2.2.2:20\n\n"
        "[**] [1:200:1] Third [**]\n"
        "[Priority: 3]\n"
        "11/08-09:45:54.394828 1.1.1.1:10 -> 2.2.2.2:20\n",
        encoding="utf-8",
    )

    assert parse_sotm34(sotm)["SID"].to_list() == ["300", "100", "200"]
    assert parse_threatglass(tg)["SID"].to_list() == ["300", "100", "200"]
    assert parse_usma_cdx(usma)["SID"].to_list() == ["300", "100", "200"]


def test_parse_suricata_eve_filters_non_alerts_normalizes_utc_and_preserves_ties(
    tmp_path: Path,
) -> None:
    eve = tmp_path / "eve.json"
    eve.write_text(
        "\n".join(
            [
                '{"timestamp":"2026-03-10T14:00:05.000000+0200","event_type":"flow","src_ip":"1.1.1.1"}',
                '{"timestamp":"2026-03-10T12:00:02.500000Z","event_type":"alert",'
                '"src_ip":"10.0.0.5","src_port":54321,"dest_ip":"192.168.1.10","dest_port":443,'
                '"alert":{"gid":1,"signature_id":2024001,"rev":3,'
                '"signature":"ET EXPLOIT Remote Command Execution",'
                '"category":"Attempted Admin","severity":1}}',
                '{"timestamp":"2026-03-10T12:00:01.000000+00:00","event_type":"alert",'
                '"src_ip":"10.0.0.8","dest_ip":"192.168.1.1",'
                '"alert":{"signature_id":2100483,"signature":"GPL ICMP_INFO PING","severity":3}}',
                '{"timestamp":"2026-03-10T12:00:01.000000+00:00","event_type":"alert",'
                '"src_ip":"10.0.0.9","src_port":1111,"dest_ip":"192.168.1.2","dest_port":80,'
                '"alert":{"gid":1,"signature_id":2000999,"rev":1,'
                '"signature":"Second Tie","severity":2}}',
                "not valid json line",
                '{"timestamp":"bad-ts","event_type":"alert","src_ip":"1.1.1.1","dest_ip":"2.2.2.2",'
                '"alert":{"signature_id":1,"signature":"Bad TS","severity":1}}',
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    df = parse_suricata_eve(eve)

    assert tuple(df.columns) == ALERT_COLUMNS
    date_dtype = df.schema["Date"]
    assert isinstance(date_dtype, pl.Datetime)
    assert date_dtype.time_zone is None
    assert len(df) == 3
    assert df["SID"].to_list() == ["2100483", "2000999", "2024001"]

    first = df.row(0, named=True)
    assert first["Date"] == datetime(2026, 3, 10, 12, 0, 1)
    assert first["GID"] == "1"
    assert first["Rev"] == "1"
    assert first["Classification"] is None
    assert first["Priority"] == "3"
    assert first["Psrc"] is None
    assert first["Pdst"] is None

    third = df.row(2, named=True)
    assert third["Date"] == datetime(2026, 3, 10, 12, 0, 2, 500000)
    assert third["SID"] == "2024001"
    assert third["Rev"] == "3"
    assert third["Description"] == "ET EXPLOIT Remote Command Execution"
    assert third["Classification"] == "Attempted Admin"
    assert third["Priority"] == "1"
    assert third["IPsrc"] == "10.0.0.5"
    assert third["Psrc"] == "54321"
    assert third["IPdst"] == "192.168.1.10"
    assert third["Pdst"] == "443"


def test_parse_snort3_json_supports_addr_ports_and_src_ap_formats(tmp_path: Path) -> None:
    snort3 = tmp_path / "alert_json.txt"
    snort3.write_text(
        "\n".join(
            [
                '{"timestamp":"03/15-09:30:00.250000","gid":1,"sid":4001,"rev":2,'
                '"msg":"SERVER-WEBAPP SQLi","class":"Web Application Attack","priority":1,'
                '"src_ap":"172.16.0.4:50500","dst_ap":"10.10.0.80:8080"}',
                '{"timestamp":"2026-03-15T09:29:59.000000Z","gid":116,"sid":400,"rev":1,'
                '"msg":"ICMP Echo","priority":3,"src_addr":"172.16.0.4","dst_addr":"10.10.0.80"}',
                "malformed-json",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    df = parse_snort3_json(snort3, default_year=2026)

    assert tuple(df.columns) == ALERT_COLUMNS
    assert len(df) == 2
    assert df["SID"].to_list() == ["400", "4001"]

    icmp = df.row(0, named=True)
    assert icmp["Date"] == datetime(2026, 3, 15, 9, 29, 59)
    assert icmp["GID"] == "116"
    assert icmp["Classification"] is None
    assert icmp["Psrc"] is None
    assert icmp["Pdst"] is None

    webapp = df.row(1, named=True)
    assert webapp["Date"] == datetime(2026, 3, 15, 9, 30, 0, 250000)
    assert webapp["IPsrc"] == "172.16.0.4"
    assert webapp["Psrc"] == "50500"
    assert webapp["IPdst"] == "10.10.0.80"
    assert webapp["Pdst"] == "8080"


def test_json_parsers_raise_on_missing_or_unmatched_files(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        parse_suricata_eve(tmp_path / "missing_eve.json")
    with pytest.raises(FileNotFoundError):
        parse_snort3_json(tmp_path / "missing_snort3.json")

    empty_eve = tmp_path / "only_flows.json"
    empty_eve.write_text(
        '{"event_type":"flow","timestamp":"2026-01-01T00:00:00Z"}\n', encoding="utf-8"
    )
    with pytest.raises(ValueError, match="No valid"):
        parse_suricata_eve(empty_eve)
    with pytest.raises(ValueError, match="No valid"):
        parse_snort3_json(empty_eve)
    with pytest.raises(ValueError, match="default_year"):
        parse_snort3_json(empty_eve, default_year=0)


def test_resolve_data_path_finds_bundled_and_temp_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sample = tmp_path / "sample.log"
    sample.write_text("ok", encoding="utf-8")
    assert resolve_data_path(sample) == sample

    # Resolving from inside a nested directory still finds bundled data/sotm34
    monkeypatch.chdir(tmp_path)
    resolved = resolve_data_path("../data/sotm34")
    assert resolved.exists()
    assert resolved.name == "sotm34"

    resolved_rel = resolve_data_path("data/sotm34")
    assert resolved_rel.exists()
    assert resolved_rel.name == "sotm34"

    with pytest.raises(FileNotFoundError):
        resolve_data_path("data/does_not_exist_anywhere")


def test_parse_sotm34_include_preprocessors_and_gzip_support(tmp_path: Path) -> None:
    import gzip

    log_text = (
        "\n".join(
            [
                "Feb 25 12:23:54 bastion snort: [1:2003:8] MS-SQL Worm "
                "[Classification: Misc Attack] [Priority: 2]: "
                "{UDP} 61.185.28.41:1067 -> 11.11.79.89:1434",
                "Feb 25 13:09:33 bastion snort: [111:2:1] (spp_stream4) possible EVASIVE RST "
                "{TCP} 220.170.88.36:2997 -> 11.11.79.69:3128",
                "Mar  2 00:09:01 bastion snort: [104:4:1] Spade: odd dest port: 1.0000 "
                "{UDP} 129.49.7.3:53 -> 11.11.79.67:4588",
            ]
        )
        + "\n"
    )
    plain = tmp_path / "sotm_preproc.log"
    plain.write_text(log_text, encoding="utf-8")
    gz_log = tmp_path / "sotm_preproc.log.gz"
    gz_log.write_bytes(gzip.compress(log_text.encode("utf-8")))

    default_df = parse_sotm34(plain, default_year=2005)
    assert len(default_df) == 1
    assert default_df["SID"].to_list() == ["2003"]

    full_df = parse_sotm34(plain, default_year=2005, include_preprocessors=True)
    assert len(full_df) == 3
    assert full_df["GID"].to_list() == ["1", "111", "104"]
    assert full_df["Priority"].to_list() == ["2", None, None]

    # Transparent gzip decompression produces identical rows
    gz_df = parse_sotm34(gz_log, default_year=2005, include_preprocessors=True)
    assert gz_df.equals(full_df)

    with pytest.raises(ValueError, match="include_preprocessors"):
        parse_sotm34(plain, include_preprocessors=cast(Any, "yes"))


def test_parse_snort3_json_handles_ipv6_ap_and_gzip(tmp_path: Path) -> None:
    import gzip

    payload = (
        "\n".join(
            [
                '{"timestamp":"2026-03-15T09:30:00Z","gid":1,"sid":5001,"rev":1,'
                '"msg":"IPv6 Bracketed","priority":1,'
                '"src_ap":"[2001:db8::1]:54321","dst_ap":"[2001:db8::2]:443"}',
                '{"timestamp":"2026-03-15T09:30:01Z","gid":1,"sid":5002,"rev":1,'
                '"msg":"IPv6 Bare","priority":2,'
                '"src_ap":"2001:db8::10","dst_ap":"2001:db8::20"}',
                '{"timestamp":"2026-03-15T09:30:02Z","gid":1,"sid":5003,"rev":1,'
                '"msg":"IPv6 Full Port","priority":2,'
                '"src_ap":"2001:0db8:0000:0000:0000:0000:0000:0001:8080",'
                '"dst_ap":"[2001:db8::9]"}',
            ]
        )
        + "\n"
    )
    gz_path = tmp_path / "snort3_v6.jsonl.gz"
    gz_path.write_bytes(gzip.compress(payload.encode("utf-8")))

    df = parse_snort3_json(gz_path)
    assert len(df) == 3
    r0 = df.row(0, named=True)
    assert r0["IPsrc"] == "2001:db8::1"
    assert r0["Psrc"] == "54321"
    assert r0["IPdst"] == "2001:db8::2"
    assert r0["Pdst"] == "443"

    r1 = df.row(1, named=True)
    assert r1["IPsrc"] == "2001:db8::10"
    assert r1["Psrc"] is None
    assert r1["IPdst"] == "2001:db8::20"
    assert r1["Pdst"] is None

    r2 = df.row(2, named=True)
    assert r2["IPsrc"] == "2001:0db8:0000:0000:0000:0000:0000:0001"
    assert r2["Psrc"] == "8080"
    assert r2["IPdst"] == "2001:db8::9"
    assert r2["Pdst"] is None
