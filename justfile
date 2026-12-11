set shell := ["bash", "-euo", "pipefail", "-c"]
set dotenv-load

# List available recipes
default:
    @just --list --unsorted

# Sync locked environment and install prek Git hooks
[group('setup')]
setup:
    uv sync --locked
    uv run --no-sync prek install

# Upgrade locked dependencies (respecting tool.uv.exclude-newer cooldown)
[group('setup')]
upgrade:
    uv lock --upgrade
    uv sync

# Launch JupyterLab (with repo Catppuccin Latte theme and ty/Ruff LSP config)
[group('notebooks')]
lab:
    JUPYTER_CONFIG_PATH=.jupyter uv run --locked jupyter lab

# Launch Jupyter Notebook (with repo Jupyter config)
[group('notebooks')]
notebook:
    JUPYTER_CONFIG_PATH=.jupyter uv run --locked jupyter notebook

# Sync paired .ipynb and Jupytext .py files and format code cells
[group('notebooks')]
sync:
    uv run --locked jupytext --sync --pipe-fmt py:percent --pipe "ruff format --stdin-filename notebooks/notebook.py -" notebooks/*.py

# Verify paired .ipynb and Jupytext .py files are in sync with clean executed outputs
[group('notebooks')]
sync-check:
    uv run --locked pytest tests/test_pipeline.py -k test_notebooks_in_sync -q

# Pair a new .ipynb notebook with a py:percent Jupytext script
[group('notebooks')]
pair path:
    uv run --locked jupytext --set-formats ipynb,py:percent "{{ path }}"

# Execute a notebook headlessly in-place via nbconvert
[group('notebooks')]
execute path:
    uv run --locked jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 "{{ path }}"

# Execute all notebooks headlessly in-place and re-sync pairs
[group('notebooks')]
execute-all:
    uv run --locked jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 notebooks/*.ipynb
    uv run --locked jupytext --sync notebooks/*.py

# Export clean code-free HTML reports for all notebooks into build/reports/
[group('notebooks')]
report:
    mkdir -p build/reports
    uv run --locked jupyter nbconvert --to html --no-input --output-dir build/reports notebooks/*.ipynb

# Lint Python code and Jupytext notebook scripts with Ruff
[group('quality')]
lint:
    uv run --locked ruff check .

# Format code and sync paired Jupytext notebooks
[group('quality')]
fmt:
    uv run --locked ruff format .
    just sync

# Check Ruff formatting without modifying files
[group('quality')]
fmt-check:
    uv run --locked ruff format --check .

# Run static type-checking across package, tests, and notebooks with ty
[group('quality')]
typecheck:
    uv run --locked ty check

# Run the test suite treating warnings as errors
[group('quality')]
test:
    uv run --locked pytest -W error

# Audit locked dependencies for known vulnerabilities
[group('quality')]
audit:
    uv audit --locked --preview-features audit-command

# Run all prek hooks across tracked files
[group('quality')]
hooks:
    uv run --locked prek run --all-files

# Run the full local CI verification suite
[group('quality')]
check: sync-check lint fmt-check typecheck test audit

# Remove local tool caches and generated scratch directories
[group('maintenance')]
clean:
    rm -rf .ruff_cache .pytest_cache dist build
    find . -path './.venv' -prune -o \( -name '.ipynb_checkpoints' -o -name '.virtual_documents' -o -name '__pycache__' \) -exec rm -rf {} +
