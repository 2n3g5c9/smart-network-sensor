<div align="center">
  <img width="512" src="https://raw.githubusercontent.com/2n3g5c9/smart-network-sensor/main/img/banner.png" alt="smart-network-sensor">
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

NIDS sensors can generate a tremendous number of alerts (most often false positives) that are hard to make sense of. Here are analyzed 3 public datasets, resulting in a 96–99.7% compression ratio over the number of generated alerts using an LSTM time-series forecaster and residual anomaly detection.

<div align="center">
  <img width="650" src="https://raw.githubusercontent.com/2n3g5c9/smart-network-sensor/main/img/example.png" alt="smart-network-sensor example">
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

## 🔧 Development

Shared parsing, time-series preparation, PyTorch LSTM forecasting, anomaly detection, meta-alert aggregation, and plotting live in the typed `src/smart_network_sensor/` package (built with `uv_build`).

Notebooks are paired with lightweight `py:percent` scripts via **[Jupytext](https://jupytext.readthedocs.io/)** (`notebooks/*.py` ↔ `notebooks/*.ipynb`) to keep diffs clean and minimize review/LLM token usage while preserving rendered `.ipynb` outputs for GitHub. Edit the `.py` files directly and sync them into `.ipynb` with `jupytext --sync`.

### Git hooks (`prek`)

Install the `pre-commit` and `pre-push` hooks with **[prek](https://prek.j178.dev/)**:

```bash
uv run prek install
```

On commit, `prek` runs built-in hygiene/security checks (large-file guard, JSON/TOML/YAML syntax, private-key detection, LF line endings, conflict markers), verifies `uv.lock`, syncs and formats paired Jupytext notebooks (`notebooks/*.py` ↔ `notebooks/*.ipynb`, preserving `.ipynb` outputs), lints/formats with **Ruff**, type-checks with **ty**, and runs the notebook sync & output hygiene gate. On push, `prek` runs the full `pytest -W error` suite.

### Common commands

```bash
uv run ruff check                          # Lint src/, tests/, and notebooks/*.py
uv run ruff format --check                 # Verify formatting
uv run ty check                            # Static type checking (Astral ty)
uv run pytest -W error                     # Unit, synthetic pipeline, and Jupytext sync tests
uv run jupytext --sync notebooks/*.py      # Sync paired .py and .ipynb notebooks
uv run jupyter execute --inplace notebooks/*.ipynb  # Re-execute notebooks headlessly
uv run prek run --all-files                # Run all pre-commit gates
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
