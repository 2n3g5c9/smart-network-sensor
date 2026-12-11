<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./img/banner-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./img/banner-light.svg">
    <img width="544" src="./img/banner-light.svg" alt="Smart(er) Network Sensor: Alert forecasting and episode correlation for NIDS logs">
  </picture>
</div>

<p align="center">
    <a href="#%EF%B8%8F-foreword">Foreword</a>
    &nbsp; • &nbsp;
    <a href="#-getting-started">Getting started</a>
    &nbsp; • &nbsp;
    <a href="#-development">Development</a>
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

NIDS sensors generate a huge number of alerts (mostly false positives) that are hard to make sense of. This repository analyzes three public captures (`SotM34`, `Threatglass`, and `USMA CDX`) using quantile count forecasting, conformal anomaly detection, alert risk scoring, and host-graph episode correlation. Across the three datasets, raw alerts compress into attack episodes by 98.7-99.6% with 100% Priority-1 recall (0.84-0.98 Priority-1 AUROC without the Priority-1 floor).

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./img/example-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="./img/example-light.png">
    <img width="760" src="./img/example-light.png" alt="Correlated attack episodes and escalation breakdown on SotM34">
  </picture>
</div>

## 🏁 Getting started

### Prerequisites

Install **[uv](https://docs.astral.sh/uv/)** (installs **Python 3.15** from `.python-version`) and optionally **[just](https://github.com/casey/just)**.

### Installation

Clone the repository, sync dependencies, and install Git hooks:

```bash
git clone https://github.com/2n3g5c9/smart-network-sensor && cd smart-network-sensor
just setup
# or without just:
uv sync --locked && uv run prek install
```

### How to use

Launch **JupyterLab** (configured via [`.jupyter/`](./.jupyter)):

```bash
just lab
# or without just:
JUPYTER_CONFIG_PATH=.jupyter uv run jupyter lab
```

Open any notebook under `notebooks/`:
- [notebooks/SotM34.ipynb](./notebooks/SotM34.ipynb) ([`.py`](./notebooks/SotM34.py))
- [notebooks/Threatglass.ipynb](./notebooks/Threatglass.ipynb) ([`.py`](./notebooks/Threatglass.py))
- [notebooks/USMA_CDX_Network.ipynb](./notebooks/USMA_CDX_Network.ipynb) ([`.py`](./notebooks/USMA_CDX_Network.py))
- [notebooks/Benchmark_and_Modern_Formats.ipynb](./notebooks/Benchmark_and_Modern_Formats.ipynb) ([`.py`](./notebooks/Benchmark_and_Modern_Formats.py)): cross-dataset comparisons and Suricata EVE / Snort 3 JSON examples

You can also run the CLI directly on a Snort or Suricata log (plain text or `.gz`):

```bash
uv run smart-network-sensor data/examples/suricata_eve.jsonl --format suricata --top 10
```

## 🔧 Development

The package code lives in [`src/smart_network_sensor/`](./src/smart_network_sensor): log parsers (Snort 2, Suricata EVE, Snort 3 `alert_json`), time-series aggregation and scaling, PyTorch forecasters (Huber-quantile with ACI-CQR and LSTM), conformal anomaly detection, risk scoring and episode correlation, reporting, plotting, and the CLI.

Notebooks are paired with `py:percent` Python files via **[Jupytext](https://jupytext.readthedocs.io/)** (`notebooks/*.py` and `notebooks/*.ipynb`) so diffs stay readable while outputs still render on GitHub. Edit either side and sync pairs with `just sync`.

### Git hooks & checks

**[prek](https://prek.j178.dev/)** runs on commit (file checks, `uv lock --check`, Jupytext sync, Ruff lint/format, `ty`, and notebook sync tests) and on push (`pytest -W error` and `uv audit`). Dependencies use a 7-day cooldown (`exclude-newer = "7 days"`) with weekly Dependabot updates.

Common recipes from [`justfile`](./justfile) (run `just` to list all; each wraps `uv run --locked`):

```bash
just setup       # Sync environment and install prek hooks
just lab         # Launch JupyterLab with repo .jupyter/ config
just sync        # Sync paired .py / .ipynb notebooks and format with Ruff
just execute-all # Re-run all notebooks and re-sync pairs
just report      # Export code-free HTML reports into build/reports/
just check       # Run sync-check, ruff, ty, pytest -W error, and uv audit
just hooks       # Run all prek hooks across tracked files
```

## 🪄 Tech/frameworks used

- [Python 3.15](https://www.python.org/)
- [uv](https://docs.astral.sh/uv/), [Ruff](https://docs.astral.sh/ruff/), & [ty](https://docs.astral.sh/ty/): Python packaging, linting/formatting, and type checking.
- [prek](https://prek.j178.dev/): Git hook runner for pre-commit, pre-push, and CI checks.
- [PyTorch](https://pytorch.org/): Huber-quantile and LSTM alert forecasters.
- [JupyterLab](https://jupyter.org/) & [Jupytext](https://jupytext.readthedocs.io/): Notebooks paired with `py:percent` scripts.
- [Polars](https://pola.rs/), [NumPy](https://numpy.org/), [scikit-learn](https://scikit-learn.org/), & [Matplotlib](https://matplotlib.org/): Data processing, scaling/metrics, and plotting.

## 📃 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
