#!/usr/bin/env bash
# Run the NR BG2 baseline plus rank-false/rank-true projected-code optimization.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [[ -z "${PYTHON_BIN:-}" ]]; then
    if [[ -x .venv/bin/python ]]; then
        PYTHON_BIN="$PWD/.venv/bin/python"
    elif [[ -x venv/bin/python ]]; then
        PYTHON_BIN="$PWD/venv/bin/python"
    else
        PYTHON_BIN=python3
    fi
fi
exec "$PYTHON_BIN" -u -m Experiments.nr_benchmark "$@"
