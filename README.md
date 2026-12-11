<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./img/banner-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./img/banner-light.svg">
    <img width="544" src="./img/banner-light.svg" alt="Smart(er) Network Sensor — Turning noisy NIDS alerts into correlated attack episodes">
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

NIDS sensors can generate a tremendous number of alerts (most often false positives) that are hard to make sense of. This repository analyzes 3 public captures (`SotM34`, `Threatglass`, and `USMA CDX`), achieving a 98.7–99.9% alert-to-episode compression ratio while retaining 100.0% of critical Priority-1 alerts using leak-free causal signature selection, channel-independent Huber-quantile forecasting, BH-FDR regime-aware conformal anomaly detection, multi-scale risk scoring, and Time-Cosine episode correlation.

<div align="center">
  <img width="650" src="https://raw.githubusercontent.com/2n3g5c9/smart-network-sensor/main/img/example.png" alt="smart-network-sensor example">
</div>

## 🏁 Getting started

### Prerequisites

Install **[uv](https://docs.astral.sh/uv/)**, which automatically provisions **Python 3.15** (pinned in `.python-version`) and manages the project environment and lockfile.

### Installation

Clone the repository, sync dependencies, and install the `prek` Git hooks:

```bash
git clone https://github.com/2n3g5c9/smart-network-sensor && cd smart-network-sensor
just setup
# or without just:
uv sync --locked && uv run prek install
```

### How to use

Launch **JupyterLab** (preconfigured via [`.jupyter/`](./.jupyter) with the **Catppuccin Latte** theme, **`ty` & `ruff` LSP**, format-on-save, cell execution timings, live CPU/RAM usage, and interactive Matplotlib widgets) or **Jupyter Notebook**:

```bash
just lab
# or without just:
JUPYTER_CONFIG_PATH=.jupyter uv run jupyter lab
# classic notebook: just notebook
```

Open any notebook under `notebooks/`:
- [notebooks/SotM34.ipynb](./notebooks/SotM34.ipynb) ([Jupytext `.py`](./notebooks/SotM34.py))
- [notebooks/Threatglass.ipynb](./notebooks/Threatglass.ipynb) ([Jupytext `.py`](./notebooks/Threatglass.py))
- [notebooks/USMA_CDX_Network.ipynb](./notebooks/USMA_CDX_Network.ipynb) ([Jupytext `.py`](./notebooks/USMA_CDX_Network.py))
- [notebooks/Benchmark_and_Modern_Formats.ipynb](./notebooks/Benchmark_and_Modern_Formats.ipynb) ([Jupytext `.py`](./notebooks/Benchmark_and_Modern_Formats.py)): cross-capture forecaster/correlation ablations and Suricata EVE / Snort 3 JSON showcase

## 🔧 Development

Shared parsing (Snort 2 syslog/fast/full, Suricata EVE JSON, and Snort 3 `alert_json`), regular-grid time-series preparation (`ArcsinhScaler`), PyTorch quantile and LSTM forecasting, regime-aware conformal anomaly detection, multi-scale risk scoring, Time-Cosine episode correlation, and plotting live in the typed `src/smart_network_sensor/` package (built with `uv_build`).

Notebooks are paired with lightweight `py:percent` scripts via **[Jupytext](https://jupytext.readthedocs.io/)** (`notebooks/*.py` ↔ `notebooks/*.ipynb`) to keep diffs clean and minimize review/LLM token usage while preserving rendered `.ipynb` outputs for GitHub (`.gitattributes` marks `.ipynb` as generated so PR diffs highlight the compact `.py` files). Edit the `.py` files directly or edit in JupyterLab, and sync pairs with `just sync`.

### Git hooks (`prek`) & supply-chain security

On commit, **[prek](https://prek.j178.dev/)** runs built-in hygiene/security checks (split large-file limits of 500 KiB for code and 5 MiB for notebooks, JSON/TOML/YAML syntax, private-key detection, LF line endings, conflict markers), verifies `uv.lock`, syncs and formats paired Jupytext notebooks (`notebooks/*.py` ↔ `notebooks/*.ipynb`, preserving `.ipynb` outputs), lints/formats with **Ruff**, type-checks with **ty**, and runs the notebook sync & output hygiene gate. On push, `prek` runs `pytest -W error` and `uv audit` for known dependency vulnerabilities. Dependencies also use a 7-day release cooldown (`[tool.uv] exclude-newer = "7 days"`) alongside weekly grouped Dependabot updates.

### Common commands

A [`justfile`](./justfile) provides shortcuts for all workflows (`just` lists every recipe):

```bash
# Common just recipes
just setup       # Sync locked environment and install prek hooks
just lab         # Launch JupyterLab with .jupyter/ LSP & theme config
just sync        # Sync paired .py / .ipynb notebooks and format with Ruff
just execute-all # Re-execute all notebooks headlessly and re-sync pairs
just report      # Export clean code-free HTML reports into build/reports/
just check       # Run sync-check, ruff lint/format, ty, pytest -W error, and uv audit
just hooks       # Run all prek hooks across tracked files

# Equivalent direct commands
uv run ruff check
uv run ruff format --check
uv run ty check
uv run pytest -W error
uv audit --locked --preview-features audit-command
uv run prek run --all-files
```

## 🪄 Tech/frameworks used

- [Python 3.15](https://www.python.org/): Modern typed Python runtime.
- [uv & uv_build](https://docs.astral.sh/uv/): Fast Python version, dependency, lockfile, and package manager from Astral.
- [Ruff](https://docs.astral.sh/ruff/): Rust-powered Python linter and formatter from Astral.
- [ty](https://docs.astral.sh/ty/): Rust-powered static type checker and language server from Astral.
- [prek](https://prek.j178.dev/): Fast Rust git-hook runner gating linting, type checking, lockfile integrity, and Jupytext sync.
- [PyTorch](https://pytorch.org/): Deep learning framework powering the Huber-quantile and LSTM alert forecasters.
- [JupyterLab](https://jupyter.org/) & [Jupytext](https://jupytext.readthedocs.io/): Interactive notebooks paired with clean `py:percent` Python scripts.
- [Polars](https://pola.rs/), [NumPy](https://numpy.org/), [scikit-learn](https://scikit-learn.org/), & [Matplotlib](https://matplotlib.org/): Data analysis, scaling/metrics, and visualization.

## 📃 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
