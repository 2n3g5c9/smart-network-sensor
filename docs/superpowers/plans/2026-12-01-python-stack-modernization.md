# Python Stack Modernization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Modernize `smart-network-sensor` to Python 3.15, PyTorch 2.15, JupyterLab 4, Jupytext, the full Astral toolchain (`uv`, `uv_build`, `ruff`, `ty`), `prek` git-hook gates, `pytest`, and GitHub Actions CI, with all three notebooks re-executed end-to-end and paired as `py:percent` scripts.

**Architecture:** Extract the duplicated Snort parsing, time-series preparation, LSTM forecasting, anomaly detection, meta-alert aggregation, and Matplotlib plotting logic from the three legacy notebooks into a strictly typed `src/smart_network_sensor/` package built with `uv_build`. Pair each `notebooks/*.ipynb` with a token-efficient `notebooks/*.py` via Jupytext, gated by `prek.toml` and a timestamp-independent `pytest` sync test in CI.

**Tech Stack:** Python 3.15, `uv` / `uv_build`, `ruff`, `ty`, `prek`, PyTorch 2.15, Pandas 3.1, NumPy 2.5, scikit-learn 1.9, Matplotlib 3.11, JupyterLab 4.6, Notebook 7.6, Jupytext 1.19, `nbconvert`, `pytest`, GitHub Actions.

---

## File Map

| Action | Path | Responsibility |
| --- | --- | --- |
| Delete | `Pipfile`, `Pipfile.lock` | Legacy Python 3.7 Pipenv configuration |
| Modify | `.gitignore` | Modern Python, `uv`, Ruff, `pytest`, Jupyter, build ignores |
| Create | `.python-version` | Pin project interpreter to `3.15` |
| Create | `pyproject.toml` | PEP 621 metadata, `uv_build`, PEP 735 groups, Ruff, `ty`, Jupytext, `pytest` config |
| Create | `uv.lock` | Generated reproducible lockfile via `uv sync` |
| Create | `prek.toml` | Rust `prek` hooks: built-ins, `uv lock --check`, Ruff, Jupytext sync, `ty` |
| Create | `.github/workflows/ci.yml` | GitHub Actions CI using `astral-sh/setup-uv` |
| Create | `src/smart_network_sensor/py.typed` | PEP 561 typed package marker |
| Create | `src/smart_network_sensor/__init__.py` | Public API exports |
| Create | `src/smart_network_sensor/parsers.py` | Fixed-format Snort parsers for SotM34, Threatglass, USMA CDX |
| Create | `src/smart_network_sensor/timeseries.py` | SID aggregation, top-N selection, scaling, supervised framing, train/test split |
| Create | `src/smart_network_sensor/model.py` | Typed PyTorch `LSTMForecaster`, `TrainingConfig`, training with early stopping, prediction, RMSE |
| Create | `src/smart_network_sensor/anomalies.py` | Anomaly window detection, `frozenset` meta-alerting, `AlertSummary` stats |
| Create | `src/smart_network_sensor/plotting.py` | Matplotlib 3.11 visualization helpers (`seaborn-v0_8-colorblind`) |
| Create | `tests/test_parsers.py` | Unit tests for all 3 Snort parsers and error cases |
| Create | `tests/test_timeseries.py` | Unit tests for aggregation, top-N alignment, scaling, supervised framing |
| Create | `tests/test_model.py` | Unit tests for PyTorch training, determinism, early stopping, validation, RMSE |
| Create | `tests/test_anomalies.py` | Unit tests for anomaly windows, `frozenset` meta-alerts, summary metrics |
| Create | `tests/test_plotting.py` | Headless `Agg` smoke tests for all 4 plot functions |
| Create | `tests/test_pipeline.py` | Synthetic end-to-end pipeline test + timestamp-independent Jupytext sync gate |
| Create | `notebooks/SotM34.py`, `notebooks/Threatglass.py`, `notebooks/USMA_CDX_Network.py` | Token-efficient Jupytext `py:percent` notebook sources |
| Modify | `notebooks/SotM34.ipynb`, `notebooks/Threatglass.ipynb`, `notebooks/USMA_CDX_Network.ipynb` | Executed, paired Jupyter notebooks with fresh charts and metrics |
| Modify | `README.md` | Updated setup, JupyterLab, Jupytext, `prek`, and Astral toolchain docs |

---

### Task 1: Project Scaffolding, `uv` Toolchain & Config Files

**Files:**
- Delete: `Pipfile`, `Pipfile.lock`
- Modify: `.gitignore`
- Create: `.python-version`
- Create: `pyproject.toml`
- Create: `src/smart_network_sensor/__init__.py`
- Create: `src/smart_network_sensor/py.typed`
- Create: `prek.toml`
- Create: `.github/workflows/ci.yml`
- Generate: `uv.lock`

- [ ] **Step 1: Remove legacy Pipenv files**

Run:
```bash
git rm Pipfile Pipfile.lock
```
Expected: Both `Pipfile` and `Pipfile.lock` removed from working tree and git index.

- [ ] **Step 2: Create `.python-version` and update `.gitignore`**

Write `.python-version`:
```text
3.15
```

Write `.gitignore`:
```gitignore
# Python & virtual environments
.venv/
__pycache__/
*.py[cod]
*$py.class
*.egg-info/
dist/
build/

# Tool caches
.pytest_cache/
.ruff_cache/
.coverage
htmlcov/

# Jupyter
.ipynb_checkpoints/

# Editors & OS
.idea/
.vscode/
.DS_Store
```

- [ ] **Step 3: Create `pyproject.toml` and minimal package scaffold**

Write `pyproject.toml`:
```toml
[build-system]
requires = ["uv_build>=0.13,<0.14"]
build-backend = "uv_build"

[project]
name = "smart-network-sensor"
version = "0.2.0"
description = "LSTM-based anomaly detection and meta-alert compression for Snort NIDS captures."
readme = "README.md"
license = "MIT"
license-files = ["LICENSE"]
requires-python = ">=3.15"
dependencies = [
    "matplotlib>=3.11",
    "numpy>=2.5",
    "pandas>=3.1",
    "scikit-learn>=1.9",
    "torch>=2.15",
]

[dependency-groups]
notebooks = [
    "ipykernel>=7.4",
    "jupyterlab>=4.6",
    "jupytext>=1.19",
    "nbconvert>=7.17",
    "notebook>=7.6",
]
dev = [
    { include-group = "notebooks" },
    "pandas-stubs>=3.1",
    "prek>=0.5",
    "pytest>=9.2",
    "ruff>=0.17",
    "ty>=1.0",
]

[tool.uv]
default-groups = ["dev"]

[tool.jupytext]
formats = "ipynb,py:percent"
notebook_metadata_filter = "-jupytext.text_representation.jupytext_version"
cell_metadata_filter = "-all"

[tool.ruff]
target-version = "py315"
line-length = 100
extend-exclude = ["notebooks/*.ipynb"]

[tool.ruff.lint]
select = [
    "E",
    "F",
    "W",
    "I",
    "UP",
    "B",
    "SIM",
    "PERF",
    "NPY",
    "PD",
    "RUF",
    "PT",
]

[tool.ruff.lint.per-file-ignores]
"notebooks/*.py" = ["B018"]

[tool.ty.environment]
python-version = "3.15"
root = ["./src"]

[tool.ty.src]
include = ["src", "tests", "notebooks"]
exclude = ["notebooks/*.ipynb"]

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = ["-ra", "--strict-markers"]
```

Write `src/smart_network_sensor/py.typed` (empty file).

Write `src/smart_network_sensor/__init__.py`:
```python
"""Smart Network Sensor: LSTM-based NIDS alert forecasting and meta-alert compression."""

__all__: list[str] = []
```

- [ ] **Step 4: Create `prek.toml` and `.github/workflows/ci.yml`**

Write `prek.toml`:
```toml
default_stages = ["pre-commit"]

[[repos]]
repo = "builtin"
hooks = [
    { id = "check-merge-conflict" },
    { id = "check-toml" },
    { id = "check-yaml" },
    { id = "end-of-file-fixer", exclude = "^(data/|notebooks/.*\\.ipynb$|img/)" },
    { id = "trailing-whitespace", exclude = "^(data/|notebooks/.*\\.ipynb$|img/)" },
]

[[repos]]
repo = "local"

[[repos.hooks]]
id = "uv-lock"
name = "uv lock --check"
language = "system"
entry = "uv lock --check"
files = "^(pyproject\\.toml|uv\\.lock)$"
pass_filenames = false

[[repos.hooks]]
id = "ruff-check"
name = "ruff check"
language = "system"
entry = "uv run ruff check --fix --exit-non-zero-on-fix"
files = "^(src|tests|notebooks)/.*\\.py$"

[[repos.hooks]]
id = "ruff-format"
name = "ruff format"
language = "system"
entry = "uv run ruff format"
files = "^(src|tests|notebooks)/.*\\.py$"

[[repos.hooks]]
id = "jupytext-sync"
name = "jupytext sync"
language = "system"
entry = "uv run jupytext --sync"
files = "^notebooks/.*\\.(py|ipynb)$"

[[repos.hooks]]
id = "ty-check"
name = "ty check"
language = "system"
entry = "uv run ty check"
files = "^(src|tests|notebooks)/.*\\.py$"
pass_filenames = false
```

Write `.github/workflows/ci.yml`:
```yaml
name: CI

on:
  push:
    branches: [master]
  pull_request:

permissions:
  contents: read

jobs:
  check:
    runs-on: ubuntu-latest
    steps:
      - name: Checkout repository
        uses: actions/checkout@v4

      - name: Install uv
        uses: astral-sh/setup-uv@v6
        with:
          enable-cache: true

      - name: Sync environment
        run: uv sync --locked

      - name: Verify lockfile
        run: uv lock --check

      - name: Lint with Ruff
        run: uv run ruff check

      - name: Check formatting with Ruff
        run: uv run ruff format --check

      - name: Type-check with ty
        run: uv run ty check

      - name: Run pytest
        run: uv run pytest
```

- [ ] **Step 5: Provision Python 3.15 environment and verify toolchain**

Run:
```bash
uv sync
uv run python --version
prek validate-config prek.toml
uv run ruff check
uv run ruff format --check
uv run ty check
```
Expected:
- `uv sync` resolves and creates `uv.lock` + `.venv` using Python 3.15.x with zero source compilation.
- `uv run python --version` outputs `Python 3.15.x`.
- `prek validate-config prek.toml`, `ruff check`, `ruff format --check`, and `ty check` all exit 0.

- [ ] **Step 6: Commit Task 1**

```bash
git add .gitignore .python-version pyproject.toml uv.lock prek.toml .github/workflows/ci.yml src/smart_network_sensor/__init__.py src/smart_network_sensor/py.typed
git commit -m "build: migrate toolchain to Python 3.15, uv, ruff, ty, prek, and CI"
```

---

### Task 2: Snort Alert Parsers (`parsers.py`)

**Files:**
- Create: `tests/test_parsers.py`
- Create: `src/smart_network_sensor/parsers.py`

- [ ] **Step 1: Write failing parser tests**

Write `tests/test_parsers.py`:
```python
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
    assert df.iloc[0]["Date"].to_pydatetime() == datetime(2005, 2, 25, 12, 23, 54)
    assert df.iloc[0]["Classification"] is None
    assert df.iloc[0]["Psrc"] == "1067"
    assert df.iloc[0]["Pdst"] == "1434"
    assert df.iloc[1]["Date"].to_pydatetime() == datetime(2005, 3, 1, 8, 5, 10)
    assert df.iloc[1]["Classification"] == "Misc activity"
    assert df.iloc[1]["Psrc"] is None
    assert df.iloc[1]["Pdst"] is None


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
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    df = parse_threatglass(log)

    assert tuple(df.columns) == ALERT_COLUMNS
    assert len(df) == 2
    assert df.iloc[0]["Date"].to_pydatetime() == datetime(2020, 2, 29, 1, 2, 3, 123456)
    assert df.iloc[0]["SID"] == "2012811"
    assert df.iloc[1]["Date"].to_pydatetime() == datetime(2020, 5, 30, 19, 9, 10, 917356)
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
    )

    df = parse_usma_cdx(log, default_year=2009)

    assert tuple(df.columns) == ALERT_COLUMNS
    assert len(df) == 2
    assert df.iloc[0]["Date"].to_pydatetime() == datetime(2009, 11, 8, 9, 43, 9, 173299)
    assert df.iloc[0]["Classification"] == "Misc activity"
    assert df.iloc[0]["Psrc"] is None
    assert df.iloc[1]["Date"].to_pydatetime() == datetime(2009, 11, 8, 9, 45, 54, 394828)
    assert df.iloc[1]["SID"] == "4"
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_parsers.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'smart_network_sensor.parsers'`.

- [ ] **Step 3: Implement `src/smart_network_sensor/parsers.py`**

Write `src/smart_network_sensor/parsers.py`:
```python
"""Parsers for raw Snort NIDS alert captures."""

from __future__ import annotations

import re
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

_SOTM34_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"(?P<date>\w{3}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2}) bastion snort: "
    r"\[(?P<gid>\d+):(?P<sid>\d+):(?P<rev>\d+)\] (?P<description>.*?) "
    r"(?:\[Classification: (?P<classification>.*?)\] )?"
    r"\[Priority: (?P<priority>\d+)\].*?"
    r"(?P<ipsrc>(?:\d+\.){3}\d+)(?::(?P<psrc>\d+))? -> "
    r"(?P<ipdst>(?:\d+\.){3}\d+)(?::(?P<pdst>\d+))?"
)

_THREATGLASS_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"(?P<date>\d{2}/\d{2}-\d{2}:\d{2}:\d{2}\.\d{6})\s+\[\*\*\] "
    r"\[(?P<gid>\d+):(?P<sid>\d+):(?P<rev>\d+)\] (?P<description>.*?) \[\*\*\] "
    r"(?:\[Classification: (?P<classification>.*?)\] )?"
    r"\[Priority: (?P<priority>\d+)\].*?"
    r"(?P<ipsrc>(?:\d+\.){3}\d+)(?::(?P<psrc>\d+))? -> "
    r"(?P<ipdst>(?:\d+\.){3}\d+)(?::(?P<pdst>\d+))?"
)

_USMA_HEADER_REORDER_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"(.*?) (\d{2}/\d{2}-\d{2}:\d{2}:\d{2}\.\d{6}) (.*)"
)

_USMA_SNORT_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"(?P<date>\d{2}/\d{2}-\d{2}:\d{2}:\d{2}\.\d{6}) \[\*\*\] "
    r"\[(?P<gid>\d+):(?P<sid>\d+):(?P<rev>\d+)\] (?P<description>.*?) \[\*\*\]\s+"
    r"(?:\[Classification: (?P<classification>.*?)\] )?"
    r"\[Priority: (?P<priority>\d+)\]\s+"
    r"(?P<ipsrc>(?:\d+\.){3}\d+)(?::(?P<psrc>\d+))? -> "
    r"(?P<ipdst>(?:\d+\.){3}\d+)(?::(?P<pdst>\d+))?(?:\s+.*|$)"
)


def _build_alerts_dataframe(
    rows: list[tuple[datetime, str, str, str, str, str | None, str, str, str | None, str, str | None]],
    source_path: Path,
) -> pd.DataFrame:
    if not rows:
        msg = f"No valid Snort alerts found in {source_path}"
        raise ValueError(msg)
    return (
        pd.DataFrame(rows, columns=list(ALERT_COLUMNS))
        .sort_values(by="Date", kind="mergesort")
        .reset_index(drop=True)
    )


def _extract_row(
    matched: re.Match[str],
    parsed_date: datetime,
) -> tuple[datetime, str, str, str, str, str | None, str, str, str | None, str, str | None]:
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
    file_path = Path(path)
    rows: list[
        tuple[datetime, str, str, str, str, str | None, str, str, str | None, str, str | None]
    ] = []

    with file_path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            matched = _SOTM34_PATTERN.match(line.rstrip())
            if matched is None:
                continue
            normalized_date = " ".join(matched.group("date").split())
            try:
                parsed_date = datetime.strptime(
                    f"{default_year} {normalized_date}",
                    "%Y %b %d %H:%M:%S",
                )
            except ValueError:
                continue
            rows.append(_extract_row(matched, parsed_date))

    return _build_alerts_dataframe(rows, file_path)


def parse_threatglass(path: Path | str, *, default_year: int = 2020) -> pd.DataFrame:
    """Parse fast-alert Snort logs from the Threatglass dataset.

    Defaults to a leap year (2020) because the Threatglass capture includes Feb 29.
    """
    file_path = Path(path)
    rows: list[
        tuple[datetime, str, str, str, str, str | None, str, str, str | None, str, str | None]
    ] = []

    with file_path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            matched = _THREATGLASS_PATTERN.match(line.rstrip())
            if matched is None:
                continue
            try:
                parsed_date = datetime.strptime(
                    f"{default_year}/{matched.group('date')}",
                    "%Y/%m/%d-%H:%M:%S.%f",
                )
            except ValueError:
                continue
            rows.append(_extract_row(matched, parsed_date))

    return _build_alerts_dataframe(rows, file_path)


def parse_usma_cdx(path: Path | str, *, default_year: int = 2009) -> pd.DataFrame:
    """Parse multi-line Snort full-alert blocks from the USMA CDX NSA capture."""
    file_path = Path(path)
    blocks: list[str] = []
    current_parts: list[str] = []

    with file_path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            stripped = raw_line.strip()
            if stripped:
                current_parts.append(stripped)
            elif current_parts:
                blocks.append(" ".join(current_parts))
                current_parts = []
        if current_parts:
            blocks.append(" ".join(current_parts))

    rows: list[
        tuple[datetime, str, str, str, str, str | None, str, str, str | None, str, str | None]
    ] = []

    for block in blocks:
        reordered = _USMA_HEADER_REORDER_PATTERN.match(block)
        if reordered is None:
            continue
        cleaned = f"{reordered.group(2)} {reordered.group(1)} {reordered.group(3)}"
        matched = _USMA_SNORT_PATTERN.match(cleaned)
        if matched is None:
            continue
        try:
            parsed_date = datetime.strptime(
                f"{default_year}/{matched.group('date')}",
                "%Y/%m/%d-%H:%M:%S.%f",
            )
        except ValueError:
            continue
        rows.append(_extract_row(matched, parsed_date))

    return _build_alerts_dataframe(rows, file_path)
```

- [ ] **Step 4: Run tests, Ruff, and `ty`**

Run:
```bash
uv run pytest tests/test_parsers.py -v
uv run ruff check src/smart_network_sensor/parsers.py tests/test_parsers.py
uv run ruff format --check src/smart_network_sensor/parsers.py tests/test_parsers.py
uv run ty check
```
Expected: All tests in `tests/test_parsers.py` PASS, Ruff and `ty` report zero issues.

- [ ] **Step 5: Commit Task 2**

```bash
git add src/smart_network_sensor/parsers.py tests/test_parsers.py
git commit -m "feat: add typed Snort alert parsers for SotM34, Threatglass, and USMA CDX"
```

---

### Task 3: Time-Series Aggregation, Scaling & Supervised Framing (`timeseries.py`)

**Files:**
- Create: `tests/test_timeseries.py`
- Create: `src/smart_network_sensor/timeseries.py`

- [ ] **Step 1: Write failing time-series tests**

Write `tests/test_timeseries.py`:
```python
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from smart_network_sensor.timeseries import (
    aggregate_by_sid,
    prepare_lstm_split,
    scale_series,
    select_top_sids,
    series_to_supervised,
    split_train_test,
)


def _make_alerts(n_hours: int = 12, start: datetime = datetime(2020, 1, 1)) -> pd.DataFrame:
    rows = []
    for hour in range(n_hours):
        ts = start + timedelta(hours=hour)
        # SID "200" occurs 3x per hour, SID "100" occurs 2x, SID "300" occurs 1x
        for sid, count in (("200", 3), ("100", 2), ("300", 1)):
            for _ in range(count):
                rows.append({"Date": ts, "SID": sid})
    return pd.DataFrame(rows)


def test_aggregate_by_sid_falls_back_to_hourly_when_below_min_periods() -> None:
    alerts = _make_alerts(n_hours=48)
    grouped, freq = aggregate_by_sid(alerts, min_periods=100)

    assert freq == "h"
    assert len(grouped) == 48
    assert grouped["200"].iloc[0] == 3.0


def test_aggregate_by_sid_keeps_daily_when_meeting_min_periods() -> None:
    start = datetime(2020, 1, 1)
    alerts = pd.DataFrame(
        [{"Date": start + timedelta(days=day), "SID": "100"} for day in range(120)]
    )
    grouped, freq = aggregate_by_sid(alerts, min_periods=100)

    assert freq == "D"
    assert len(grouped) == 120


def test_select_top_sids_aligns_columns_and_clamps_n_sids() -> None:
    alerts = _make_alerts(n_hours=10)
    top_df, top_sids = select_top_sids(alerts, freq="h", n_sids=2)

    assert top_sids == ["200", "100"]
    assert list(top_df.columns) == ["200", "100"]
    assert float(top_df["200"].sum()) == 30.0
    assert float(top_df["100"].sum()) == 20.0

    # Clamping when requested n_sids exceeds available unique SIDs
    all_df, all_sids = select_top_sids(alerts, freq="h", n_sids=50)
    assert all_sids == ["200", "100", "300"]
    assert list(all_df.columns) == ["200", "100", "300"]


def test_split_train_test_splits_dataframe_and_validates() -> None:
    frame = pd.DataFrame({"a": range(10)})
    train, test = split_train_test(frame, train_ratio=0.5)

    assert len(train) == 6
    assert len(test) == 4
    assert list(train["a"]) == [0, 1, 2, 3, 4, 5]
    assert list(test["a"]) == [6, 7, 8, 9]

    with pytest.raises(ValueError, match="train_ratio"):
        split_train_test(frame, train_ratio=1.0)
    with pytest.raises(ValueError, match="at least 2 rows"):
        split_train_test(pd.DataFrame({"a": [1]}))


def test_scale_series_round_trip() -> None:
    values = np.array([[0.0, 10.0], [5.0, 20.0], [10.0, 30.0]])
    scaler, scaled = scale_series(values)

    assert scaled.min() == pytest.approx(0.0)
    assert scaled.max() == pytest.approx(1.0)
    np.testing.assert_allclose(scaler.inverse_transform(scaled), values)


def test_series_to_supervised_exact_column_names_and_lags() -> None:
    data = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])
    reframed = series_to_supervised(data, ["sidA", "sidB"], n_in=1, n_out=1)

    assert list(reframed.columns) == ["sidA(t-1)", "sidB(t-1)", "sidA(t)", "sidB(t)"]
    assert len(reframed) == 2
    assert reframed.iloc[0]["sidA(t-1)"] == 1.0
    assert reframed.iloc[0]["sidA(t)"] == 2.0
    assert reframed.iloc[1]["sidB(t-1)"] == 20.0
    assert reframed.iloc[1]["sidB(t)"] == 30.0


def test_prepare_lstm_split_shapes_and_index_alignment() -> None:
    alerts = _make_alerts(n_hours=20)
    top_df, top_sids = select_top_sids(alerts, freq="h", n_sids=2)
    scaler, split = prepare_lstm_split(top_df, top_sids)

    assert scaler is not None
    assert split.train_x.ndim == 3
    assert split.test_x.ndim == 3
    assert split.train_x.shape[1:] == (1, 2)
    assert split.train_y.shape == (split.train_x.shape[0], 2)
    assert split.test_y.shape == (split.test_x.shape[0], 2)
    assert len(split.test_index) == split.test_x.shape[0]
    assert split.test_index[-1] == top_df.index[-1]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_timeseries.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'smart_network_sensor.timeseries'`.

- [ ] **Step 3: Implement `src/smart_network_sensor/timeseries.py`**

Write `src/smart_network_sensor/timeseries.py`:
```python
"""Time-series aggregation, scaling, and supervised framing for NIDS alerts."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.preprocessing import MinMaxScaler

Frequency = Literal["D", "h"]


@dataclass(frozen=True)
class SupervisedSplit:
    """Train/test arrays shaped for single-step LSTM sequence forecasting."""

    train_x: NDArray[np.float64]
    train_y: NDArray[np.float64]
    test_x: NDArray[np.float64]
    test_y: NDArray[np.float64]
    test_index: pd.DatetimeIndex


def _group_counts(alerts: pd.DataFrame, freq: Frequency) -> pd.DataFrame:
    grouper = pd.Grouper(key="Date", freq=freq)
    grouped = (
        alerts[["Date", "SID"]]
        .groupby([grouper, "SID"])["SID"]
        .count()
        .unstack(level=1)
        .fillna(0.0)
    )
    return grouped.astype(float)


def aggregate_by_sid(
    alerts: pd.DataFrame,
    *,
    min_periods: int = 100,
) -> tuple[pd.DataFrame, Frequency]:
    """Aggregate alert counts per SID daily, falling back to hourly if sparse."""
    freq: Frequency = "D"
    grouped = _group_counts(alerts, freq)
    if len(grouped) < min_periods:
        freq = "h"
        grouped = _group_counts(alerts, freq)
    return grouped, freq


def select_top_sids(
    alerts: pd.DataFrame,
    freq: Frequency,
    n_sids: int,
) -> tuple[pd.DataFrame, list[str]]:
    """Aggregate counts for the top-N most frequent SIDs with aligned column order."""
    if n_sids < 1:
        msg = f"n_sids must be >= 1, got {n_sids}"
        raise ValueError(msg)

    counts = alerts["SID"].value_counts()
    top_sids = [str(sid) for sid in counts.head(n_sids).index.tolist()]
    filtered = alerts[alerts["SID"].isin(top_sids)]
    top_df = _group_counts(filtered, freq).reindex(columns=top_sids, fill_value=0.0)
    return top_df, top_sids


def split_train_test(
    frame: pd.DataFrame,
    *,
    train_ratio: float = 0.5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a chronological DataFrame into train and test slices using .iloc."""
    if not 0.0 < train_ratio < 1.0:
        msg = f"train_ratio must be strictly between 0 and 1, got {train_ratio}"
        raise ValueError(msg)
    if len(frame) < 2:
        msg = f"frame must contain at least 2 rows, got {len(frame)}"
        raise ValueError(msg)

    split_idx = int(train_ratio * len(frame)) + 1
    split_idx = min(max(split_idx, 1), len(frame) - 1)
    return frame.iloc[:split_idx].copy(), frame.iloc[split_idx:].copy()


def scale_series(
    values: pd.DataFrame | NDArray[np.float64],
) -> tuple[MinMaxScaler, NDArray[np.float64]]:
    """Scale a 2D feature matrix to [0, 1] using MinMaxScaler."""
    scaler = MinMaxScaler(feature_range=(0.0, 1.0))
    scaled = np.asarray(scaler.fit_transform(values), dtype=np.float64)
    return scaler, scaled


def series_to_supervised(
    data: NDArray[np.float64],
    sids: Sequence[str],
    *,
    n_in: int = 1,
    n_out: int = 1,
    dropnan: bool = True,
) -> pd.DataFrame:
    """Frame a multivariate time series as lagged (X, y) supervised columns."""
    array = np.asarray(data, dtype=np.float64)
    n_vars = 1 if array.ndim == 1 else array.shape[1]
    if len(sids) != n_vars:
        msg = f"Length of sids ({len(sids)}) must match feature count ({n_vars})"
        raise ValueError(msg)

    df = pd.DataFrame(array)
    cols: list[pd.DataFrame] = []
    names: list[str] = []

    for i in range(n_in, 0, -1):
        cols.append(df.shift(i))
        names.extend(f"{sids[j]}(t-{i})" for j in range(n_vars))

    for i in range(n_out):
        cols.append(df.shift(-i))
        suffix = "(t)" if i == 0 else f"(t+{i})"
        names.extend(f"{sids[j]}{suffix}" for j in range(n_vars))

    reframed = pd.concat(cols, axis=1)
    reframed.columns = pd.Index(names)
    if dropnan:
        reframed = reframed.dropna()
    return reframed


def prepare_lstm_split(
    top_df: pd.DataFrame,
    top_sids: Sequence[str],
    *,
    train_ratio: float = 0.5,
) -> tuple[MinMaxScaler, SupervisedSplit]:
    """Scale, reframe, split, and reshape a top-SID DataFrame for LSTM modeling."""
    scaler, scaled = scale_series(top_df)
    reframed = series_to_supervised(scaled, top_sids, n_in=1, n_out=1, dropnan=True)
    values = reframed.to_numpy(dtype=np.float64)
    n_features = len(top_sids)

    split_idx = int(train_ratio * len(values)) + 1
    split_idx = min(max(split_idx, 1), len(values) - 1)
    train, test = values[:split_idx], values[split_idx:]

    train_x = train[:, :-n_features].reshape((train.shape[0], 1, n_features))
    train_y = train[:, -n_features:]
    test_x = test[:, :-n_features].reshape((test.shape[0], 1, n_features))
    test_y = test[:, -n_features:]

    test_index = pd.DatetimeIndex(top_df.index[-len(test) :])
    return scaler, SupervisedSplit(
        train_x=train_x,
        train_y=train_y,
        test_x=test_x,
        test_y=test_y,
        test_index=test_index,
    )
```

- [ ] **Step 4: Run tests, Ruff, and `ty`**

Run:
```bash
uv run pytest tests/test_timeseries.py -v
uv run ruff check src/smart_network_sensor/timeseries.py tests/test_timeseries.py
uv run ruff format --check src/smart_network_sensor/timeseries.py tests/test_timeseries.py
uv run ty check
```
Expected: All tests PASS, Ruff and `ty` exit 0.

- [ ] **Step 5: Commit Task 3**

```bash
git add src/smart_network_sensor/timeseries.py tests/test_timeseries.py
git commit -m "feat: add time-series aggregation, scaling, and supervised framing module"
```

---

### Task 4: PyTorch 2.15 LSTM Forecaster (`model.py`)

**Files:**
- Create: `tests/test_model.py`
- Create: `src/smart_network_sensor/model.py`

- [ ] **Step 1: Write failing model tests**

Write `tests/test_model.py`:
```python
import numpy as np
import pytest

from smart_network_sensor.model import (
    TrainingConfig,
    compute_rmse,
    predict_forecaster,
    train_forecaster,
)


def _synthetic_sequence(n_samples: int = 40, n_features: int = 3) -> tuple[np.ndarray, np.ndarray]:
    t = np.linspace(0.0, 4.0 * np.pi, n_samples + 1, dtype=np.float64)
    series = np.column_stack([0.5 + 0.5 * np.sin(t + i) for i in range(n_features)])
    x = series[:-1].reshape((n_samples, 1, n_features))
    y = series[1:]
    return x, y


def test_train_forecaster_reduces_loss_and_is_deterministic() -> None:
    train_x, train_y = _synthetic_sequence()
    cfg = TrainingConfig(max_epochs=60, neurons=16, batch_size=16, patience=60, seed=123)

    res1 = train_forecaster(train_x, train_y, config=cfg)
    res2 = train_forecaster(train_x, train_y, config=cfg)

    assert res1.epochs_run == 60
    assert res1.train_losses[-1] < res1.train_losses[0]
    assert res1.val_losses == []
    np.testing.assert_allclose(
        predict_forecaster(res1.model, train_x),
        predict_forecaster(res2.model, train_x),
        rtol=1e-6,
        atol=1e-6,
    )


def test_train_forecaster_supports_validation_and_early_stopping() -> None:
    x, y = _synthetic_sequence(n_samples=30, n_features=2)
    cfg = TrainingConfig(
        max_epochs=500,
        neurons=8,
        batch_size=16,
        patience=5,
        min_delta=1.0,  # Forces early stopping after patience + 1 epochs
        seed=7,
    )

    result = train_forecaster(x[:20], y[:20], val_x=x[20:], val_y=y[20:], config=cfg)

    assert len(result.val_losses) == result.epochs_run
    assert result.epochs_run < cfg.max_epochs
    preds = predict_forecaster(result.model, x[20:])
    assert preds.shape == y[20:].shape
    assert compute_rmse(y[20:], preds) >= 0.0


def test_train_forecaster_validates_input_shapes() -> None:
    x, y = _synthetic_sequence(n_samples=10, n_features=2)

    with pytest.raises(ValueError, match="3D"):
        train_forecaster(x.reshape(10, 2), y)
    with pytest.raises(ValueError, match="2D"):
        train_forecaster(x, y.reshape(10, 1, 2))
    with pytest.raises(ValueError, match="val_x and val_y"):
        train_forecaster(x, y, val_x=x)
    with pytest.raises(ValueError, match="Feature mismatch"):
        train_forecaster(x, y[:, :1])


def test_compute_rmse_known_value() -> None:
    y_true = np.array([[1.0, 2.0], [3.0, 4.0]])
    y_pred = np.array([[2.0, 2.0], [3.0, 3.0]])
    # Squared errors: [1, 0, 0, 1] -> mean = 0.5 -> sqrt(0.5)
    assert compute_rmse(y_true, y_pred) == pytest.approx(np.sqrt(0.5))
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_model.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'smart_network_sensor.model'`.

- [ ] **Step 3: Implement `src/smart_network_sensor/model.py`**

Write `src/smart_network_sensor/model.py`:
```python
"""PyTorch LSTM forecaster for multivariate NIDS alert time series."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from sklearn.metrics import root_mean_squared_error
from torch import nn


class LSTMForecaster(nn.Module):
    """Single-layer LSTM followed by a linear projection across all SIDs."""

    def __init__(self, n_features: int, neurons: int = 50) -> None:
        super().__init__()
        self.lstm = nn.LSTM(input_size=n_features, hidden_size=neurons, batch_first=True)
        self.head = nn.Linear(neurons, n_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sequence_out, _ = self.lstm(x)
        return self.head(sequence_out[:, -1, :])


@dataclass(frozen=True)
class TrainingConfig:
    """Hyperparameters and reproducibility controls for LSTM training."""

    max_epochs: int = 2000
    neurons: int = 50
    batch_size: int = 72
    learning_rate: float = 1e-3
    patience: int = 100
    min_delta: float = 1e-5
    seed: int = 42
    device: str | None = None


@dataclass(frozen=True)
class TrainingResult:
    """Trained model and epoch-level loss curves."""

    model: LSTMForecaster
    train_losses: list[float]
    val_losses: list[float]
    epochs_run: int
    best_loss: float


def _validate_arrays(
    train_x: NDArray[np.float64],
    train_y: NDArray[np.float64],
    val_x: NDArray[np.float64] | None,
    val_y: NDArray[np.float64] | None,
) -> None:
    if train_x.ndim != 3:
        msg = f"train_x must be a 3D array (samples, timesteps, features), got shape {train_x.shape}"
        raise ValueError(msg)
    if train_y.ndim != 2:
        msg = f"train_y must be a 2D array (samples, features), got shape {train_y.shape}"
        raise ValueError(msg)
    if train_x.shape[0] == 0 or train_x.shape[0] != train_y.shape[0]:
        msg = f"Sample count mismatch between train_x {train_x.shape} and train_y {train_y.shape}"
        raise ValueError(msg)
    if train_x.shape[2] != train_y.shape[1]:
        msg = f"Feature mismatch between train_x {train_x.shape} and train_y {train_y.shape}"
        raise ValueError(msg)
    if (val_x is None) != (val_y is None):
        msg = "val_x and val_y must either both be provided or both be None"
        raise ValueError(msg)
    if val_x is not None and val_y is not None:
        if val_x.ndim != 3 or val_y.ndim != 2:
            msg = f"Invalid validation shapes: val_x={val_x.shape}, val_y={val_y.shape}"
            raise ValueError(msg)
        if val_x.shape[0] != val_y.shape[0] or val_x.shape[2] != train_x.shape[2]:
            msg = f"Validation shape mismatch: val_x={val_x.shape}, val_y={val_y.shape}"
            raise ValueError(msg)


def train_forecaster(
    train_x: NDArray[np.float64],
    train_y: NDArray[np.float64],
    *,
    val_x: NDArray[np.float64] | None = None,
    val_y: NDArray[np.float64] | None = None,
    config: TrainingConfig = TrainingConfig(),
) -> TrainingResult:
    """Train an LSTMForecaster with L1 (MAE) loss, Adam, and early stopping."""
    _validate_arrays(train_x, train_y, val_x, val_y)

    torch.manual_seed(config.seed)
    device = torch.device(config.device or "cpu")

    n_samples, _, n_features = train_x.shape
    model = LSTMForecaster(n_features=n_features, neurons=config.neurons).to(device)
    criterion = nn.L1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

    x_train_t = torch.as_tensor(train_x, dtype=torch.float32, device=device)
    y_train_t = torch.as_tensor(train_y, dtype=torch.float32, device=device)
    x_val_t = (
        torch.as_tensor(val_x, dtype=torch.float32, device=device) if val_x is not None else None
    )
    y_val_t = (
        torch.as_tensor(val_y, dtype=torch.float32, device=device) if val_y is not None else None
    )

    train_losses: list[float] = []
    val_losses: list[float] = []
    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    stale_epochs = 0

    for _ in range(config.max_epochs):
        model.train()
        for start in range(0, n_samples, config.batch_size):
            end = start + config.batch_size
            optimizer.zero_grad()
            preds = model(x_train_t[start:end])
            loss = criterion(preds, y_train_t[start:end])
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            epoch_train_loss = float(criterion(model(x_train_t), y_train_t).item())
            train_losses.append(epoch_train_loss)

            if x_val_t is not None and y_val_t is not None:
                epoch_val_loss = float(criterion(model(x_val_t), y_val_t).item())
                val_losses.append(epoch_val_loss)
                monitored = epoch_val_loss
            else:
                monitored = epoch_train_loss

        if best_loss - monitored > config.min_delta:
            best_loss = monitored
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= config.patience:
                break

    model.load_state_dict(best_state)
    model.eval()

    return TrainingResult(
        model=model,
        train_losses=train_losses,
        val_losses=val_losses,
        epochs_run=len(train_losses),
        best_loss=best_loss,
    )


def predict_forecaster(
    model: LSTMForecaster,
    test_x: NDArray[np.float64],
    *,
    device: str | None = None,
) -> NDArray[np.float64]:
    """Run inference on 3D test sequences and return float64 predictions."""
    if test_x.ndim != 3:
        msg = f"test_x must be a 3D array (samples, timesteps, features), got shape {test_x.shape}"
        raise ValueError(msg)

    target_device = (
        torch.device(device) if device is not None else next(model.parameters()).device
    )
    model.eval()
    with torch.no_grad():
        inputs = torch.as_tensor(test_x, dtype=torch.float32, device=target_device)
        preds = model(inputs).cpu().numpy()
    return np.asarray(preds, dtype=np.float64)


def compute_rmse(y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
    """Compute root mean squared error between ground truth and predictions."""
    return float(root_mean_squared_error(y_true, y_pred))
```

- [ ] **Step 4: Run tests, Ruff, and `ty`**

Run:
```bash
uv run pytest tests/test_model.py -v
uv run ruff check src/smart_network_sensor/model.py tests/test_model.py
uv run ruff format --check src/smart_network_sensor/model.py tests/test_model.py
uv run ty check
```
Expected: All tests PASS, Ruff and `ty` exit 0.

- [ ] **Step 5: Commit Task 4**

```bash
git add src/smart_network_sensor/model.py tests/test_model.py
git commit -m "feat: add PyTorch 2.15 LSTM forecaster with early stopping"
```

---

### Task 5: Anomaly Detection & Meta-Alerting (`anomalies.py`)

**Files:**
- Create: `tests/test_anomalies.py`
- Create: `src/smart_network_sensor/anomalies.py`

- [ ] **Step 1: Write failing anomaly detection & meta-alert tests**

Write `tests/test_anomalies.py`:
```python
from datetime import datetime, timedelta

import pandas as pd
import pytest

from smart_network_sensor.anomalies import (
    AnomalyWindow,
    aggregate_meta_alerts,
    detect_anomalies,
    summarize_meta_alerts,
)


def test_detect_anomalies_finds_and_extends_windows() -> None:
    index = pd.date_range("2020-01-01", periods=30, freq="h")
    predicted = pd.DataFrame({"100": [1.0] * 30}, index=index)
    actual_vals = [1.0] * 30
    actual_vals[10] = 50.0  # Spike opening window
    actual_vals[11] = 45.0  # Contiguous spike extending window
    actual = pd.DataFrame({"100": actual_vals}, index=index)

    anomalies = detect_anomalies(actual, predicted, freq="h", sigma=3.0)

    assert "100" in anomalies
    assert len(anomalies["100"]) == 1
    assert anomalies["100"][0] == AnomalyWindow(start=index[10], end=index[11])


def test_aggregate_meta_alerts_uses_frozensets_and_handles_empty() -> None:
    start = datetime(2020, 1, 1, 10, 0, 0)
    alerts = pd.DataFrame(
        [
            {
                "Date": start + timedelta(minutes=15),
                "GID": "1",
                "SID": "100",
                "Rev": "1",
                "Description": "Port Scan",
                "Classification": "Attempted Recon",
                "Priority": "2",
                "IPsrc": "10.0.0.1",
                "Psrc": "12345",
                "IPdst": "10.0.0.2",
                "Pdst": "80",
            },
            {
                "Date": start + timedelta(minutes=30),
                "GID": "1",
                "SID": "100",
                "Rev": "1",
                "Description": "Port Scan",
                "Classification": "Attempted Recon",
                "Priority": "2",
                "IPsrc": "10.0.0.1",
                "Psrc": None,
                "IPdst": "10.0.0.3",
                "Pdst": "443",
            },
        ]
    )

    # Empty anomaly map returns typed empty DataFrame safely
    empty_meta = aggregate_meta_alerts(alerts, {})
    assert empty_meta.empty
    assert list(empty_meta.columns) == ["Date", "IPsrc", "Psrc", "IPdst", "Pdst"]

    # Non-empty window aggregates into frozensets
    window = AnomalyWindow(start=pd.Timestamp(start), end=pd.Timestamp(start + timedelta(hours=1)))
    meta = aggregate_meta_alerts(alerts, {"100": [window]})

    assert len(meta) == 1
    row = meta.iloc[0]
    assert row["IPsrc"] == frozenset({"10.0.0.1"})
    assert row["IPdst"] == frozenset({"10.0.0.2", "10.0.0.3"})
    assert row["Pdst"] == frozenset({"80", "443"})


def test_summarize_meta_alerts_computes_compression_and_top_hosts() -> None:
    raw = pd.DataFrame({"SID": ["1"] * 200})
    meta = pd.DataFrame(
        {
            "Date": [frozenset({pd.Timestamp("2020-01-01")}), frozenset({pd.Timestamp("2020-01-02")})],
            "IPsrc": [frozenset({"1.1.1.1", "2.2.2.2"}), frozenset({"1.1.1.1"})],
            "Psrc": [frozenset({"1000", None}), frozenset({"2000"})],
            "IPdst": [frozenset({"9.9.9.9"}), frozenset({"9.9.9.9", "8.8.8.8"})],
            "Pdst": [frozenset({"80"}), frozenset({"443"})],
        },
        index=pd.MultiIndex.from_tuples(
            [("Alert A", "1"), ("Alert B", "2")], names=["Description", "Priority"]
        ),
    )

    summary = summarize_meta_alerts(raw, meta, top_k=2)

    assert summary.raw_test_alerts == 100
    assert summary.meta_alert_count == 2
    assert summary.compression_ratio == pytest.approx(98.0)
    assert summary.spotted_machines == 4
    assert summary.spotted_ports == 4  # Excludes None
    assert summary.most_aggressive_machines[0] == "1.1.1.1"
    assert summary.most_targeted_machines[0] == "9.9.9.9"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_anomalies.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'smart_network_sensor.anomalies'`.

- [ ] **Step 3: Implement `src/smart_network_sensor/anomalies.py`**

Write `src/smart_network_sensor/anomalies.py`:
```python
"""Anomaly window detection and meta-alert aggregation for NIDS alerts."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import timedelta
from typing import Final

import numpy as np
import pandas as pd

from smart_network_sensor.timeseries import Frequency

META_ALERT_COLUMNS: Final[tuple[str, ...]] = ("Date", "IPsrc", "Psrc", "IPdst", "Pdst")


@dataclass(frozen=True)
class AnomalyWindow:
    """Time interval where prediction residuals exceed the anomaly threshold."""

    start: pd.Timestamp
    end: pd.Timestamp


@dataclass(frozen=True)
class AlertSummary:
    """High-level compression and host statistics derived from meta-alerts."""

    raw_test_alerts: int
    meta_alert_count: int
    compression_ratio: float
    spotted_machines: int
    spotted_ports: int
    most_aggressive_machines: list[str]
    most_targeted_machines: list[str]


def detect_anomalies(
    actual: pd.DataFrame,
    predicted: pd.DataFrame,
    freq: Frequency,
    *,
    sigma: float = 3.0,
) -> dict[str, list[AnomalyWindow]]:
    """Detect per-SID anomaly windows where residual error exceeds mean + sigma * std."""
    anomalies: dict[str, list[AnomalyWindow]] = {}
    errors = actual.subtract(predicted)
    thresholds = errors.mean() + sigma * errors.std()
    min_window = timedelta(hours=1) if freq == "h" else timedelta(days=1)

    timestamps = list(errors.index)
    for sid in errors.columns:
        sid_str = str(sid)
        threshold = float(thresholds[sid])
        if np.isnan(threshold):
            continue
        series = errors[sid]

        for pos, idx in enumerate(timestamps):
            existing = anomalies.get(sid_str)
            if existing and existing[-1].end >= idx:
                continue
            if float(series.iloc[pos]) <= threshold:
                continue

            end_ts = pd.Timestamp(idx) + min_window
            for next_pos in range(pos + 1, len(timestamps)):
                if abs(float(series.iloc[next_pos])) > threshold:
                    end_ts = pd.Timestamp(timestamps[next_pos])
                else:
                    break
            anomalies.setdefault(sid_str, []).append(
                AnomalyWindow(start=pd.Timestamp(idx), end=end_ts)
            )

    return anomalies


def _empty_meta_alerts() -> pd.DataFrame:
    empty_index = pd.MultiIndex.from_tuples([], names=["Description", "Priority"])
    return pd.DataFrame(columns=list(META_ALERT_COLUMNS), index=empty_index)


def aggregate_meta_alerts(
    alerts: pd.DataFrame,
    anomalies: Mapping[str, Sequence[AnomalyWindow]],
) -> pd.DataFrame:
    """Aggregate raw alerts falling inside detected anomaly windows into meta-alerts."""
    alert_frames: list[pd.DataFrame] = []

    for windows in anomalies.values():
        for window in windows:
            mask = (alerts["Date"] > window.start) & (alerts["Date"] < window.end)
            subset = alerts.loc[mask]
            if subset.empty:
                continue
            deduped = subset.drop(
                columns=["GID", "SID", "Rev", "Classification"], errors="ignore"
            ).drop_duplicates()
            if deduped.empty:
                continue

            grouped = deduped.groupby(["Description", "Priority"], sort=False)
            aggregated = pd.DataFrame(
                {col: grouped[col].agg(frozenset) for col in META_ALERT_COLUMNS}
            )
            alert_frames.append(aggregated)

    if not alert_frames:
        return _empty_meta_alerts()

    combined = pd.concat(alert_frames)
    return combined.drop_duplicates().sort_index()


def _collect_non_null_strings(column: Iterable[frozenset[object]]) -> list[str]:
    values: list[str] = []
    for entry in column:
        for item in entry:
            if item is not None and not pd.isna(item):
                values.append(str(item))
    return values


def summarize_meta_alerts(
    raw_alerts: pd.DataFrame,
    meta_alerts: pd.DataFrame,
    *,
    top_k: int = 5,
) -> AlertSummary:
    """Compute alert compression ratio, unique spotted hosts/ports, and top IPs."""
    raw_test_alerts = len(raw_alerts) // 2
    meta_alert_count = len(meta_alerts)
    compression_ratio = (
        100.0 * (1.0 - meta_alert_count / raw_test_alerts) if raw_test_alerts > 0 else 0.0
    )

    if meta_alerts.empty:
        return AlertSummary(
            raw_test_alerts=raw_test_alerts,
            meta_alert_count=0,
            compression_ratio=compression_ratio,
            spotted_machines=0,
            spotted_ports=0,
            most_aggressive_machines=[],
            most_targeted_machines=[],
        )

    ip_src_list = _collect_non_null_strings(meta_alerts["IPsrc"])
    ip_dst_list = _collect_non_null_strings(meta_alerts["IPdst"])
    p_src_list = _collect_non_null_strings(meta_alerts["Psrc"])
    p_dst_list = _collect_non_null_strings(meta_alerts["Pdst"])

    spotted_machines = len(set(ip_src_list) | set(ip_dst_list))
    spotted_ports = len(set(p_src_list) | set(p_dst_list))
    most_aggressive = [ip for ip, _ in Counter(ip_src_list).most_common(top_k)]
    most_targeted = [ip for ip, _ in Counter(ip_dst_list).most_common(top_k)]

    return AlertSummary(
        raw_test_alerts=raw_test_alerts,
        meta_alert_count=meta_alert_count,
        compression_ratio=compression_ratio,
        spotted_machines=spotted_machines,
        spotted_ports=spotted_ports,
        most_aggressive_machines=most_aggressive,
        most_targeted_machines=most_targeted,
    )
```

- [ ] **Step 4: Run tests, Ruff, and `ty`**

Run:
```bash
uv run pytest tests/test_anomalies.py -v
uv run ruff check src/smart_network_sensor/anomalies.py tests/test_anomalies.py
uv run ruff format --check src/smart_network_sensor/anomalies.py tests/test_anomalies.py
uv run ty check
```
Expected: All tests PASS, Ruff and `ty` exit 0.

- [ ] **Step 5: Commit Task 5**

```bash
git add src/smart_network_sensor/anomalies.py tests/test_anomalies.py
git commit -m "feat: add anomaly detection and frozenset meta-alert aggregation"
```

---

### Task 6: Matplotlib 3.11 Visualization Helpers (`plotting.py`) & Public Facade (`__init__.py`)

**Files:**
- Create: `tests/test_plotting.py`
- Create: `src/smart_network_sensor/plotting.py`
- Modify: `src/smart_network_sensor/__init__.py`

- [ ] **Step 1: Write failing plotting & facade tests**

Write `tests/test_plotting.py`:
```python
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

import smart_network_sensor as sns_pkg
from smart_network_sensor.anomalies import AnomalyWindow
from smart_network_sensor.model import LSTMForecaster, TrainingResult
from smart_network_sensor.plotting import (
    PLOT_STYLE,
    apply_plot_style,
    plot_anomalies,
    plot_prediction_error,
    plot_sid_timeseries,
    plot_training_history,
)


def test_plotting_helpers_render_figures_headlessly() -> None:
    matplotlib.use("Agg")
    apply_plot_style()
    assert PLOT_STYLE == "seaborn-v0_8-colorblind"

    index = pd.date_range("2020-01-01", periods=5, freq="h")
    actual = pd.DataFrame({"100": [1.0, 2.0, 5.0, 2.0, 1.0]}, index=index)
    predicted = pd.DataFrame({"100": [1.0, 1.5, 1.5, 1.5, 1.0]}, index=index)
    anomalies = {"100": [AnomalyWindow(start=index[2], end=index[3])]}
    result = TrainingResult(
        model=LSTMForecaster(n_features=1, neurons=4),
        train_losses=[0.5, 0.3, 0.2],
        val_losses=[0.55, 0.35, 0.25],
        epochs_run=3,
        best_loss=0.25,
    )

    figs = [
        plot_sid_timeseries(actual, title="Timeseries"),
        plot_training_history(result),
        plot_prediction_error(actual, predicted),
        plot_anomalies(actual, anomalies),
    ]
    for fig in figs:
        assert isinstance(fig, Figure)
        plt.close(fig)


def test_public_package_exports() -> None:
    expected = {
        "ALERT_COLUMNS",
        "AlertSummary",
        "AnomalyWindow",
        "LSTMForecaster",
        "SupervisedSplit",
        "TrainingConfig",
        "TrainingResult",
        "aggregate_by_sid",
        "aggregate_meta_alerts",
        "apply_plot_style",
        "compute_rmse",
        "detect_anomalies",
        "parse_sotm34",
        "parse_threatglass",
        "parse_usma_cdx",
        "plot_anomalies",
        "plot_prediction_error",
        "plot_sid_timeseries",
        "plot_training_history",
        "predict_forecaster",
        "prepare_lstm_split",
        "scale_series",
        "select_top_sids",
        "series_to_supervised",
        "split_train_test",
        "summarize_meta_alerts",
        "train_forecaster",
    }
    assert expected.issubset(set(sns_pkg.__all__))
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_plotting.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'smart_network_sensor.plotting'`.

- [ ] **Step 3: Implement `src/smart_network_sensor/plotting.py` and `src/smart_network_sensor/__init__.py`**

Write `src/smart_network_sensor/plotting.py`:
```python
"""Matplotlib 3.11 visualization helpers for NIDS alert analysis."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Final

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

from smart_network_sensor.anomalies import AnomalyWindow
from smart_network_sensor.model import TrainingResult

PLOT_STYLE: Final[str] = "seaborn-v0_8-colorblind"


def apply_plot_style() -> None:
    """Apply the colorblind-friendly Matplotlib theme."""
    plt.style.use(PLOT_STYLE)


def plot_sid_timeseries(
    df: pd.DataFrame,
    *,
    title: str,
    log_scale: bool = True,
    figsize: tuple[float, float] = (16.0, 4.0),
) -> Figure:
    """Plot alert count time series per SID."""
    fig, ax = plt.subplots(figsize=figsize)
    df.plot(ax=ax, legend=False)
    ax.set_title(title)
    if log_scale:
        ax.set_yscale("log")
    return fig


def plot_training_history(
    result: TrainingResult,
    *,
    figsize: tuple[float, float] = (16.0, 4.0),
) -> Figure:
    """Plot LSTM training (and optional validation) MAE loss curves."""
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(result.train_losses, label="train")
    if result.val_losses:
        ax.plot(result.val_losses, label="val")
    ax.set_title(f"LSTM Training Loss (stopped at epoch {result.epochs_run})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MAE Loss")
    ax.legend()
    return fig


def plot_prediction_error(
    actual: pd.DataFrame,
    predicted: pd.DataFrame,
    *,
    figsize: tuple[float, float] = (16.0, 4.0),
) -> Figure:
    """Plot absolute per-SID prediction error over the test horizon."""
    fig, ax = plt.subplots(figsize=figsize)
    actual.subtract(predicted).abs().plot(ax=ax, legend=False)
    ax.set_title("Prediction Error")
    return fig


def plot_anomalies(
    actual: pd.DataFrame,
    anomalies: Mapping[str, Sequence[AnomalyWindow]],
    *,
    figsize: tuple[float, float] = (16.0, 4.0),
) -> Figure:
    """Plot test-period alert series overlaid with shaded anomaly windows."""
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(actual)
    ax.set_title("Anomaly detection on NIDS alerts")
    for windows in anomalies.values():
        for window in windows:
            ax.axvspan(window.start, window.end, color="red", alpha=0.1)
    return fig
```

Write `src/smart_network_sensor/__init__.py`:
```python
"""Smart Network Sensor: LSTM-based NIDS alert forecasting and meta-alert compression."""

from smart_network_sensor.anomalies import (
    META_ALERT_COLUMNS,
    AlertSummary,
    AnomalyWindow,
    aggregate_meta_alerts,
    detect_anomalies,
    summarize_meta_alerts,
)
from smart_network_sensor.model import (
    LSTMForecaster,
    TrainingConfig,
    TrainingResult,
    compute_rmse,
    predict_forecaster,
    train_forecaster,
)
from smart_network_sensor.parsers import (
    ALERT_COLUMNS,
    parse_sotm34,
    parse_threatglass,
    parse_usma_cdx,
)
from smart_network_sensor.plotting import (
    PLOT_STYLE,
    apply_plot_style,
    plot_anomalies,
    plot_prediction_error,
    plot_sid_timeseries,
    plot_training_history,
)
from smart_network_sensor.timeseries import (
    Frequency,
    SupervisedSplit,
    aggregate_by_sid,
    prepare_lstm_split,
    scale_series,
    select_top_sids,
    series_to_supervised,
    split_train_test,
)

__all__ = [
    "ALERT_COLUMNS",
    "META_ALERT_COLUMNS",
    "PLOT_STYLE",
    "AlertSummary",
    "AnomalyWindow",
    "Frequency",
    "LSTMForecaster",
    "SupervisedSplit",
    "TrainingConfig",
    "TrainingResult",
    "aggregate_by_sid",
    "aggregate_meta_alerts",
    "apply_plot_style",
    "compute_rmse",
    "detect_anomalies",
    "parse_sotm34",
    "parse_threatglass",
    "parse_usma_cdx",
    "plot_anomalies",
    "plot_prediction_error",
    "plot_sid_timeseries",
    "plot_training_history",
    "predict_forecaster",
    "prepare_lstm_split",
    "scale_series",
    "select_top_sids",
    "series_to_supervised",
    "split_train_test",
    "summarize_meta_alerts",
    "train_forecaster",
]
```

- [ ] **Step 4: Run tests, Ruff, and `ty`**

Run:
```bash
uv run pytest tests/test_plotting.py -v
uv run ruff check src/ tests/
uv run ruff format --check src/ tests/
uv run ty check
```
Expected: All tests PASS, Ruff and `ty` exit 0.

- [ ] **Step 5: Commit Task 6**

```bash
git add src/smart_network_sensor/plotting.py src/smart_network_sensor/__init__.py tests/test_plotting.py
git commit -m "feat: add Matplotlib 3.11 plotting helpers and public package exports"
```

---

### Task 7: Paired Jupytext Notebooks, End-to-End Execution & Pipeline/Sync Tests

**Files:**
- Create: `tests/test_pipeline.py`
- Create: `notebooks/SotM34.py`
- Create: `notebooks/Threatglass.py`
- Create: `notebooks/USMA_CDX_Network.py`
- Modify: `notebooks/SotM34.ipynb`
- Modify: `notebooks/Threatglass.ipynb`
- Modify: `notebooks/USMA_CDX_Network.ipynb`

- [ ] **Step 1: Write `tests/test_pipeline.py` (synthetic E2E + Jupytext sync gate)**

Write `tests/test_pipeline.py`:
```python
from datetime import datetime, timedelta
from pathlib import Path

import jupytext
import pandas as pd

from smart_network_sensor import (
    TrainingConfig,
    aggregate_by_sid,
    aggregate_meta_alerts,
    compute_rmse,
    detect_anomalies,
    parse_sotm34,
    predict_forecaster,
    prepare_lstm_split,
    select_top_sids,
    summarize_meta_alerts,
    train_forecaster,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = REPO_ROOT / "notebooks"


def test_end_to_end_synthetic_pipeline(tmp_path: Path) -> None:
    log_path = tmp_path / "synthetic_sotm34"
    start = datetime(2005, 3, 1, 0, 0, 0)
    lines: list[str] = []
    for hour in range(40):
        ts = start + timedelta(hours=hour)
        # Inject a clear alert burst at hour 30 (inside the test half)
        burst = 25 if hour == 30 else 2
        for minute in range(burst):
            stamp = (ts + timedelta(minutes=minute)).strftime("%b %d %H:%M:%S")
            lines.append(
                f"{stamp} bastion snort: [1:483:5] ICMP PING "
                f"[Classification: Misc activity] [Priority: 3]: "
                f"{{ICMP}} 10.0.0.{(minute % 3) + 1} -> 192.168.1.10"
            )
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    alerts = parse_sotm34(log_path)
    grouped, freq = aggregate_by_sid(alerts)
    assert freq == "h"
    assert not grouped.empty

    top_df, top_sids = select_top_sids(alerts, freq, n_sids=5)
    scaler, split = prepare_lstm_split(top_df, top_sids)
    result = train_forecaster(
        split.train_x,
        split.train_y,
        config=TrainingConfig(max_epochs=40, neurons=8, batch_size=16, patience=20, seed=42),
    )

    yhat = predict_forecaster(result.model, split.test_x)
    inv_yhat = scaler.inverse_transform(yhat)
    inv_y = scaler.inverse_transform(split.test_y)
    rmse = compute_rmse(inv_y, inv_yhat)
    assert rmse >= 0.0

    y_hat_df = pd.DataFrame(inv_yhat, columns=pd.Index(top_sids), index=split.test_index)
    y_df = pd.DataFrame(inv_y, columns=pd.Index(top_sids), index=split.test_index)
    anomalies = detect_anomalies(y_df, y_hat_df, freq)
    meta_alerts = aggregate_meta_alerts(alerts, anomalies)
    summary = summarize_meta_alerts(alerts, meta_alerts)

    assert summary.raw_test_alerts == len(alerts) // 2
    assert summary.compression_ratio >= 0.0


def test_notebooks_in_sync() -> None:
    """Verify every paired notebooks/*.py and notebooks/*.ipynb have identical cell sources."""
    py_notebooks = sorted(NOTEBOOK_DIR.glob("*.py"))
    ipynb_notebooks = sorted(NOTEBOOK_DIR.glob("*.ipynb"))

    assert py_notebooks, "Expected paired .py Jupytext notebooks under notebooks/"
    assert [p.stem for p in py_notebooks] == [p.stem for p in ipynb_notebooks]

    for py_path, ipynb_path in zip(py_notebooks, ipynb_notebooks, strict=True):
        py_nb = jupytext.read(py_path)
        ipynb_nb = jupytext.read(ipynb_path)

        py_cells = [(cell["cell_type"], cell["source"]) for cell in py_nb["cells"]]
        ipynb_cells = [(cell["cell_type"], cell["source"]) for cell in ipynb_nb["cells"]]
        assert py_cells == ipynb_cells, (
            f"{py_path.name} and {ipynb_path.name} are out of sync. "
            "Run `uv run jupytext --sync notebooks/*.py`."
        )
```

- [ ] **Step 2: Run `test_notebooks_in_sync` to verify it fails before pairing**

Run: `uv run pytest tests/test_pipeline.py::test_notebooks_in_sync -v`
Expected: FAIL because `notebooks/*.py` do not exist yet.

- [ ] **Step 3: Write the three paired `py:percent` notebook sources**

Write `notebooks/SotM34.py`:
```python
# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # SotM34
# Network capture from The Honeynet Project, Scan of the Month 34, a challenge led by netForensics.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from smart_network_sensor import (
    TrainingConfig,
    aggregate_by_sid,
    aggregate_meta_alerts,
    apply_plot_style,
    compute_rmse,
    detect_anomalies,
    parse_sotm34,
    plot_anomalies,
    plot_prediction_error,
    plot_sid_timeseries,
    plot_training_history,
    predict_forecaster,
    prepare_lstm_split,
    select_top_sids,
    summarize_meta_alerts,
    train_forecaster,
)

apply_plot_style()

# %%
DATA_PATH = Path("../data/sotm34")
N_SIDS = 50
CONFIG = TrainingConfig(max_epochs=2000, neurons=50, patience=100, seed=42)

# %% [markdown]
# ## Data preparation
# Parse syslog-prefixed Snort alerts into a normalized, chronologically sorted DataFrame.

# %%
snort_df = parse_sotm34(DATA_PATH)
snort_df.head()

# %%
snort_df.describe(include="all")

# %% [markdown]
# ## Data modeling
# Aggregate alert counts per SID over time and focus on the top-`N_SIDS` signatures.

# %%
grouped_snort_df, frequency = aggregate_by_sid(snort_df)
plot_sid_timeseries(grouped_snort_df, title="Timeseries per SID (logarithmic scale)")
plt.show()

# %%
top_snort_df, top_sids = select_top_sids(snort_df, frequency, N_SIDS)
plot_sid_timeseries(
    top_snort_df,
    title=f"TOP {len(top_sids)} of timeseries per SID (logarithmic scale)",
)
plt.show()

# %% [markdown]
# ## Prediction
# Forecast aggregated per-SID alert flows using a PyTorch LSTM neural network with early stopping.

# %%
scaler, split = prepare_lstm_split(top_snort_df, top_sids)
split.train_x.shape, split.train_y.shape, split.test_x.shape, split.test_y.shape

# %%
result = train_forecaster(split.train_x, split.train_y, config=CONFIG)
plot_training_history(result)
plt.show()

# %%
yhat = predict_forecaster(result.model, split.test_x)
inv_yhat = scaler.inverse_transform(yhat)
inv_y = scaler.inverse_transform(split.test_y)

rmse = compute_rmse(inv_y, inv_yhat)
print(f"RMSE test: {rmse:.3f} (stopped at epoch {result.epochs_run})")

y_hat_df = pd.DataFrame(inv_yhat, columns=pd.Index(top_sids), index=split.test_index)
y_df = pd.DataFrame(inv_y, columns=pd.Index(top_sids), index=split.test_index)
plot_prediction_error(y_df, y_hat_df)
plt.show()

# %% [markdown]
# ## Anomaly detection

# %%
anomalies = detect_anomalies(y_df, y_hat_df, frequency)
plot_anomalies(y_df, anomalies)
plt.show()

# %% [markdown]
# ## Meta-alerting on anomalies
# Aggregate raw alerts falling within detected anomaly windows into deduplicated meta-alerts.

# %%
meta_alerts = aggregate_meta_alerts(snort_df, anomalies)
meta_alerts.head()

# %%
summary = summarize_meta_alerts(snort_df, meta_alerts)
print(f"Number of alerts without AI: {summary.raw_test_alerts}")
print(f"Number of alerts with AI: {summary.meta_alert_count}")
print(f"Compression ratio: {summary.compression_ratio:.2f}%")
print(f"{summary.spotted_machines} spotted machines, {summary.spotted_ports} spotted ports")
print(f"Most aggressive machines: {summary.most_aggressive_machines}")
print(f"Most targeted machines: {summary.most_targeted_machines}")
```

Write `notebooks/Threatglass.py`:
```python
# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Threatglass
# Network capture from Threatglass, a threat intelligence focused company.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from smart_network_sensor import (
    TrainingConfig,
    aggregate_by_sid,
    aggregate_meta_alerts,
    apply_plot_style,
    compute_rmse,
    detect_anomalies,
    parse_threatglass,
    plot_anomalies,
    plot_prediction_error,
    plot_sid_timeseries,
    plot_training_history,
    predict_forecaster,
    prepare_lstm_split,
    select_top_sids,
    summarize_meta_alerts,
    train_forecaster,
)

apply_plot_style()

# %%
DATA_PATH = Path("../data/threatglass_samples")
N_SIDS = 100
CONFIG = TrainingConfig(max_epochs=2000, neurons=50, patience=100, seed=42)

# %% [markdown]
# ## Data preparation
# Parse Snort fast alerts from the Threatglass capture into a normalized DataFrame.

# %%
snort_df = parse_threatglass(DATA_PATH)
snort_df.head()

# %%
snort_df.describe(include="all")

# %% [markdown]
# ## Data modeling
# Aggregate alert counts per SID over time and focus on the top-`N_SIDS` signatures.

# %%
grouped_snort_df, frequency = aggregate_by_sid(snort_df)
plot_sid_timeseries(grouped_snort_df, title="Timeseries per SID (logarithmic scale)")
plt.show()

# %%
top_snort_df, top_sids = select_top_sids(snort_df, frequency, N_SIDS)
plot_sid_timeseries(
    top_snort_df,
    title=f"TOP {len(top_sids)} of timeseries per SID (logarithmic scale)",
)
plt.show()

# %% [markdown]
# ## Prediction
# Forecast aggregated per-SID alert flows using a PyTorch LSTM neural network with early stopping.

# %%
scaler, split = prepare_lstm_split(top_snort_df, top_sids)
split.train_x.shape, split.train_y.shape, split.test_x.shape, split.test_y.shape

# %%
result = train_forecaster(split.train_x, split.train_y, config=CONFIG)
plot_training_history(result)
plt.show()

# %%
yhat = predict_forecaster(result.model, split.test_x)
inv_yhat = scaler.inverse_transform(yhat)
inv_y = scaler.inverse_transform(split.test_y)

rmse = compute_rmse(inv_y, inv_yhat)
print(f"RMSE test: {rmse:.3f} (stopped at epoch {result.epochs_run})")

y_hat_df = pd.DataFrame(inv_yhat, columns=pd.Index(top_sids), index=split.test_index)
y_df = pd.DataFrame(inv_y, columns=pd.Index(top_sids), index=split.test_index)
plot_prediction_error(y_df, y_hat_df)
plt.show()

# %% [markdown]
# ## Anomaly detection

# %%
anomalies = detect_anomalies(y_df, y_hat_df, frequency)
plot_anomalies(y_df, anomalies)
plt.show()

# %% [markdown]
# ## Meta-alerting on anomalies
# Aggregate raw alerts falling within detected anomaly windows into deduplicated meta-alerts.

# %%
meta_alerts = aggregate_meta_alerts(snort_df, anomalies)
meta_alerts.head()

# %%
summary = summarize_meta_alerts(snort_df, meta_alerts)
print(f"Number of alerts without AI: {summary.raw_test_alerts}")
print(f"Number of alerts with AI: {summary.meta_alert_count}")
print(f"Compression ratio: {summary.compression_ratio:.2f}%")
print(f"{summary.spotted_machines} spotted machines, {summary.spotted_ports} spotted ports")
print(f"Most aggressive machines: {summary.most_aggressive_machines}")
print(f"Most targeted machines: {summary.most_targeted_machines}")
```

Write `notebooks/USMA_CDX_Network.py`:
```python
# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # USMA CDX Network (NSA capture)
# Network capture made by the NSA for the United States Military Academy Cyber Defense training center.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from smart_network_sensor import (
    TrainingConfig,
    aggregate_by_sid,
    aggregate_meta_alerts,
    apply_plot_style,
    compute_rmse,
    detect_anomalies,
    parse_usma_cdx,
    plot_anomalies,
    plot_prediction_error,
    plot_sid_timeseries,
    plot_training_history,
    predict_forecaster,
    prepare_lstm_split,
    select_top_sids,
    summarize_meta_alerts,
    train_forecaster,
)

apply_plot_style()

# %%
DATA_PATH = Path("../data/data_capture_from_NSA")
N_SIDS = 100
CONFIG = TrainingConfig(max_epochs=2000, neurons=50, patience=100, seed=42)

# %% [markdown]
# ## Data preparation
# Reassemble multi-line Snort full-alert blocks into a normalized DataFrame.

# %%
snort_df = parse_usma_cdx(DATA_PATH)
snort_df.head()

# %%
snort_df.describe(include="all")

# %% [markdown]
# ## Data modeling
# Aggregate alert counts per SID over time and focus on the top-`N_SIDS` signatures.

# %%
grouped_snort_df, frequency = aggregate_by_sid(snort_df)
plot_sid_timeseries(grouped_snort_df, title="Timeseries per SID (logarithmic scale)")
plt.show()

# %%
top_snort_df, top_sids = select_top_sids(snort_df, frequency, N_SIDS)
plot_sid_timeseries(
    top_snort_df,
    title=f"TOP {len(top_sids)} of timeseries per SID (logarithmic scale)",
)
plt.show()

# %% [markdown]
# ## Prediction
# Forecast aggregated per-SID alert flows using a PyTorch LSTM neural network with early stopping.

# %%
scaler, split = prepare_lstm_split(top_snort_df, top_sids)
split.train_x.shape, split.train_y.shape, split.test_x.shape, split.test_y.shape

# %%
result = train_forecaster(split.train_x, split.train_y, config=CONFIG)
plot_training_history(result)
plt.show()

# %%
yhat = predict_forecaster(result.model, split.test_x)
inv_yhat = scaler.inverse_transform(yhat)
inv_y = scaler.inverse_transform(split.test_y)

rmse = compute_rmse(inv_y, inv_yhat)
print(f"RMSE test: {rmse:.3f} (stopped at epoch {result.epochs_run})")

y_hat_df = pd.DataFrame(inv_yhat, columns=pd.Index(top_sids), index=split.test_index)
y_df = pd.DataFrame(inv_y, columns=pd.Index(top_sids), index=split.test_index)
plot_prediction_error(y_df, y_hat_df)
plt.show()

# %% [markdown]
# ## Anomaly detection

# %%
anomalies = detect_anomalies(y_df, y_hat_df, frequency)
plot_anomalies(y_df, anomalies)
plt.show()

# %% [markdown]
# ## Meta-alerting on anomalies
# Aggregate raw alerts falling within detected anomaly windows into deduplicated meta-alerts.

# %%
meta_alerts = aggregate_meta_alerts(snort_df, anomalies)
meta_alerts.head()

# %%
summary = summarize_meta_alerts(snort_df, meta_alerts)
print(f"Number of alerts without AI: {summary.raw_test_alerts}")
print(f"Number of alerts with AI: {summary.meta_alert_count}")
print(f"Compression ratio: {summary.compression_ratio:.2f}%")
print(f"{summary.spotted_machines} spotted machines, {summary.spotted_ports} spotted ports")
print(f"Most aggressive machines: {summary.most_aggressive_machines}")
print(f"Most targeted machines: {summary.most_targeted_machines}")
```

- [ ] **Step 4: Generate paired `.ipynb` files, execute all three end-to-end, and sync**

Run:
```bash
uv run ruff format notebooks/*.py
uv run ruff check notebooks/*.py
uv run jupytext --to ipynb notebooks/SotM34.py notebooks/Threatglass.py notebooks/USMA_CDX_Network.py
uv run jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 notebooks/SotM34.ipynb notebooks/Threatglass.ipynb notebooks/USMA_CDX_Network.ipynb
uv run jupytext --sync notebooks/SotM34.py notebooks/Threatglass.py notebooks/USMA_CDX_Network.py
```
Expected:
- All three notebooks execute cleanly with zero errors.
- Printed compression ratios fall in the expected ~96–99% domain range.

- [ ] **Step 5: Verify `pytest`, Ruff, `ty`, and inspect executed outputs**

Run:
```bash
uv run pytest -v
uv run ruff check
uv run ruff format --check
uv run ty check
```
Expected: All tests (including `test_end_to_end_synthetic_pipeline` and `test_notebooks_in_sync`) PASS; Ruff and `ty` exit 0.

- [ ] **Step 6: Commit Task 7**

```bash
git add notebooks/ tests/test_pipeline.py
git commit -m "feat: modernize and re-execute paired Jupytext notebooks with sync test"
```

---

### Task 8: Documentation (`README.md`) & Final Full-Stack Gate Verification

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Update `README.md` for the modernized Python 3.15 + Astral + Jupyter + Jupytext + `prek` workflow**

Write `README.md`:
````markdown
<div align="center">
  <img width="512" src="https://raw.githubusercontent.com/2n3g5c9/smart-network-sensor/master/img/banner.png" alt="smart-network-sensor">
</div>

<p align="center">
    <a href="#%EF%B8%8F-foreword">Foreword</a>
    &nbsp; • &nbsp;
    <a href="#-getting-started">Getting started</a>
    &nbsp; • &nbsp;
    <a href="#-development--notebook-workflow">Development</a>
    &nbsp; • &nbsp;
    <a href="#-techframeworks-used">Tech/frameworks used</a>
    &nbsp; • &nbsp;
    <a href="#-license">License</a>
</p>

<p align="center">
    <img src="https://img.shields.io/github/languages/count/2n3g5c9/smart-network-sensor.svg?style=flat" alt="languages-badge"/>
    <img src="https://img.shields.io/github/license/2n3g5c9/smart-network-sensor" alt="license-badge">
    <img src="https://img.shields.io/github/repo-size/2n3g5c9/smart-network-sensor" alt="repo-size-badge">
    <img src="https://img.shields.io/github/last-commit/2n3g5c9/smart-network-sensor" alt="last-commit-badge">
    <img src="https://img.shields.io/github/issues-raw/2n3g5c9/smart-network-sensor" alt="open-issues-badge">
</p>

## ✍️ Foreword

NIDS sensors can generate a tremendous number of alerts (most often false positives) that are hard to make sense of. Here are analyzed 3 public datasets, resulting in a 96–99% compression ratio over the number of generated alerts using an LSTM time-series forecaster and residual anomaly detection.

<div align="center">
  <img width="650" src="https://raw.githubusercontent.com/2n3g5c9/smart-network-sensor/master/img/example.png" alt="smart-network-sensor example">
</div>

## 🏁 Getting started

### Prerequisites

Install **[uv](https://docs.astral.sh/uv/)**, which automatically provisions **Python 3.15** (pinned in `.python-version`) and manages the project environment and lockfile.

### Installation

Clone the repository and sync dependencies:

```bash
git clone https://github.com/2n3g5c9/smart-network-sensor && cd smart-network-sensor
uv sync
```

### How to use

Launch **JupyterLab** (or classic **Jupyter Notebook**):

```bash
uv run jupyter lab
# or: uv run jupyter notebook
```

Open any notebook under `notebooks/`:
- `notebooks/SotM34.ipynb`
- `notebooks/Threatglass.ipynb`
- `notebooks/USMA_CDX_Network.ipynb`

## 🛠️ Development & notebook workflow

Shared parsing, time-series preparation, PyTorch LSTM forecasting, anomaly detection, meta-alert aggregation, and plotting live in the typed `src/smart_network_sensor/` package (built with `uv_build`).

Notebooks are paired with lightweight `py:percent` scripts via **[Jupytext](https://jupytext.readthedocs.io/)** (`notebooks/*.py` ↔ `notebooks/*.ipynb`) to keep diffs clean and minimize review/LLM token usage while preserving rendered `.ipynb` outputs for GitHub.

### Git hooks (`prek`)

Install the pre-commit hooks with **[prek](https://prek.j178.dev/)**:

```bash
uv run prek install
```

On commit, `prek` verifies `uv.lock`, lints & formats with **Ruff**, syncs paired Jupytext notebooks, and type-checks with **ty**.

### Common commands

```bash
uv run ruff check                 # Lint src/, tests/, and notebooks/*.py
uv run ruff format --check        # Verify formatting
uv run ty check                   # Static type checking (Astral ty)
uv run pytest                     # Unit, synthetic pipeline, and Jupytext sync tests
uv run jupytext --sync notebooks/*.py  # Sync paired .py and .ipynb notebooks
uv run prek run --all-files       # Run all pre-commit gates
```

## 🪄 Tech/frameworks used

- [Python 3.15](https://www.python.org/): Modern typed Python runtime.
- [uv & uv_build](https://docs.astral.sh/uv/): Fast Python version, dependency, lockfile, and package manager from Astral.
- [Ruff](https://docs.astral.sh/ruff/): Rust-powered Python linter and formatter from Astral.
- [ty](https://docs.astral.sh/ty/): Rust-powered static type checker and language server from Astral.
- [prek](https://prek.j178.dev/): Fast Rust git-hook runner gating linting, type checking, lockfile integrity, and Jupytext sync.
- [PyTorch](https://pytorch.org/): Deep learning framework powering the LSTM alert forecaster.
- [JupyterLab](https://jupyter.org/) & [Jupytext](https://jupytext.readthedocs.io/): Interactive notebooks paired with clean `py:percent` Python scripts.
- [Pandas](https://pandas.pydata.org/), [NumPy](https://numpy.org/), [scikit-learn](https://scikit-learn.org/), & [Matplotlib](https://matplotlib.org/): Data analysis, scaling/metrics, and visualization.

## 📃 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
````

- [ ] **Step 2: Run full end-to-end verification suite**

Run:
```bash
uv lock --check
uv sync --locked
prek validate-config prek.toml
prek run --all-files
uv run ruff check
uv run ruff format --check
uv run ty check
uv run pytest -v
git status
```
Expected:
- Every single check passes with exit code 0.
- `prek run --all-files` passes without modifying tracked files.

- [ ] **Step 3: Commit Task 8**

```bash
git add README.md
git commit -m "docs: update README for Python 3.15, uv, Astral toolchain, and Jupytext workflow"
```
