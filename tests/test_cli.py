import gzip
import json
from pathlib import Path

import pytest

from smart_network_sensor.cli import main
from smart_network_sensor.parsers import resolve_data_path


def test_cli_triages_suricata_eve_json_and_text_modes(capsys: pytest.CaptureFixture[str]) -> None:
    eve_path = resolve_data_path("data/examples/suricata_eve.jsonl")

    rc_text = main([str(eve_path), "--format", "suricata", "--top", "5"])
    assert rc_text == 0
    out_text = capsys.readouterr().out
    assert "Parsed 27 alerts" in out_text
    assert "correlated episodes" in out_text

    rc_json = main(
        [
            str(eve_path),
            "--format",
            "suricata",
            "--test-start",
            "2026-11-15T10:00:00",
            "--json",
        ]
    )
    assert rc_json == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["summary"]["episode_count"] >= 1
    assert payload["summary"]["priority1_recall"] == pytest.approx(100.0)
    assert len(payload["episodes"]) >= 1


def test_cli_supports_snort3_gzip_and_sotm34_preprocessors(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    snort3_src = resolve_data_path("data/examples/snort3_alert_json.jsonl")
    gz_path = tmp_path / "snort3.jsonl.gz"
    gz_path.write_bytes(gzip.compress(snort3_src.read_bytes()))

    rc = main([str(gz_path), "--format", "snort3", "--default-year", "2026", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["summary"]["raw_test_alerts"] == 2
    assert payload["summary"]["episode_count"] == 1

    sotm_log = tmp_path / "sotm_preproc.log"
    sotm_log.write_text(
        "\n".join(
            [
                "Feb 25 12:23:54 bastion snort: [1:2003:8] MS-SQL Worm "
                "[Priority: 1]: {UDP} 61.185.28.41:1067 -> 11.11.79.89:1434",
                "Feb 25 13:09:33 bastion snort: [111:2:1] (spp_stream4) EVASIVE RST "
                "{TCP} 220.170.88.36:2997 -> 11.11.79.69:3128",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    rc_preproc = main(
        [
            str(sotm_log),
            "--format",
            "sotm34",
            "--include-preprocessors",
            "--json",
        ]
    )
    assert rc_preproc == 0
    preproc_payload = json.loads(capsys.readouterr().out)
    assert preproc_payload["summary"]["raw_test_alerts"] == 2


def test_cli_returns_nonzero_on_missing_file_or_bad_timestamp(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc_missing = main([str(tmp_path / "missing.jsonl"), "--format", "suricata"])
    assert rc_missing == 2
    assert "error:" in capsys.readouterr().err

    eve_path = resolve_data_path("data/examples/suricata_eve.jsonl")
    rc_bad_ts = main([str(eve_path), "--format", "suricata", "--test-start", "not-a-date"])
    assert rc_bad_ts == 2
    assert "error:" in capsys.readouterr().err
