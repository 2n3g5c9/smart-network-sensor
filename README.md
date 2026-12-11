<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./img/banner-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./img/banner-light.svg">
    <img width="544" src="./img/banner-light.svg" alt="Smart(er) Network Sensor: Turning noisy NIDS alerts into correlated attack episodes">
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

NIDS sensors generate large volumes of alerts (mostly false positives) that obscure real incidents. This repository analyzes three public captures (`SotM34`, `Threatglass`, and `USMA CDX`), achieving 98.7–99.6% alert-to-episode compression, 0.84–0.98 bypass-free Priority-1 AUROC, and 100.0% Priority-1 recall via causal signature selection, outage-masked Huber-quantile forecasting with online ACI-CQR calibration, exact pooled conformal detection with direct e-values and sequential CUSUM, periodicity- and fan-aware Risk-Based Alerting, and GraphWeaver hub-guarded MITRE ATT&CK episode correlation.

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./img/example-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="./img/example-light.png">
    <img width="760" src="./img/example-light.png" alt="Correlated attack episodes and escalation breakdown on SotM34">
  </picture>
</div>

## 🏁 Getting started

### Prerequisites

Install **[uv](https://docs.astral.sh/uv/)** (provisions **Python 3.15** from `.python-version`) and optionally **[just](https://github.com/casey/just)**.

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
- [notebooks/Benchmark_and_Modern_Formats.ipynb](./notebooks/Benchmark_and_Modern_Formats.ipynb) ([`.py`](./notebooks/Benchmark_and_Modern_Formats.py)): cross-capture ablations and Suricata EVE / Snort 3 JSON ingestion

Or triage a Snort / Suricata capture (plain text or `.gz`) directly from the terminal:

```bash
uv run smart-network-sensor data/examples/suricata_eve.jsonl --format suricata --top 10
```

## 🔧 Development

Shared parsing (Snort 2, Suricata EVE JSON, Snort 3 `alert_json`), regular-grid time-series framing (`ArcsinhScaler` and causal outage masking), PyTorch Huber-quantile (with ACI-CQR) and LSTM forecasters, pooled conformal anomaly detection (e-values & CUSUM), directed Risk-Based Alerting, GraphWeaver MITRE episode correlation, and plotting live in [`src/smart_network_sensor/`](./src/smart_network_sensor).

Notebooks are paired with `py:percent` scripts via **[Jupytext](https://jupytext.readthedocs.io/)** (`notebooks/*.py` ↔ `notebooks/*.ipynb`) so PR diffs stay readable while rendered outputs remain on GitHub. Edit either file and sync pairs with `just sync`.

### Git hooks & quality checks

**[prek](https://prek.j178.dev/)** runs on commit (syntax/hygiene checks, `uv lock --check`, Jupytext sync, Ruff lint/format, `ty` type-checking, and notebook output checks) and on push (`pytest -W error` and `uv audit`). Dependencies enforce a 7-day cooldown (`exclude-newer = "7 days"`) with weekly Dependabot updates.

Common recipes from [`justfile`](./justfile) (run `just` to list all; each wraps a `uv run --locked ...` command):

```bash
just setup       # Sync locked environment and install prek hooks
just lab         # Launch JupyterLab with repo .jupyter/ config
just sync        # Sync paired .py / .ipynb notebooks and format with Ruff
just execute-all # Re-execute all notebooks headlessly and re-sync pairs
just report      # Export code-free HTML reports into build/reports/
just check       # Run sync-check, ruff, ty, pytest -W error, and uv audit
just hooks       # Run all prek hooks across tracked files
```

## 🪄 Tech/frameworks used

- [Python 3.15](https://www.python.org/)
- [uv](https://docs.astral.sh/uv/), [Ruff](https://docs.astral.sh/ruff/), & [ty](https://docs.astral.sh/ty/): Python packaging, linting/formatting, and static type checking.
- [prek](https://prek.j178.dev/): Git-hook runner for pre-commit, pre-push, and CI gates.
- [PyTorch](https://pytorch.org/): Huber-quantile and LSTM alert forecasters.
- [JupyterLab](https://jupyter.org/) & [Jupytext](https://jupytext.readthedocs.io/): Interactive notebooks paired with `py:percent` scripts.
- [Polars](https://pola.rs/), [NumPy](https://numpy.org/), [scikit-learn](https://scikit-learn.org/), & [Matplotlib](https://matplotlib.org/): Data processing, scaling/metrics, and visualization.

## 📃 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
