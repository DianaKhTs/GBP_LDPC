#!/usr/bin/env bash
# Repeat the single-rngRun rank experiment in separate Python processes.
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

LaunchRuns() {
    local module="$1"
    shift
    local rngRuns=(1 2 3 4 5 6 7 8 9 10)
    local forwarded=(-u -m "$module")
    local rngRun previous
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --rngRuns)
                shift
                if [[ $# -eq 0 || "$1" == --* ]]; then
                    echo "--rngRuns requires at least one integer" >&2
                    return 2
                fi
                rngRuns=()
                while [[ $# -gt 0 && "$1" != --* ]]; do
                    rngRuns+=("$1")
                    shift
                done
                ;;
            --rngRun|--seed)
                if [[ $# -lt 2 ]]; then
                    echo "--rngRun requires one integer" >&2
                    return 2
                fi
                rngRuns=("$2")
                shift 2
                ;;
            --help|-h)
                echo "Launcher: repeats the experiment for rngRuns 1–10 by default."
                echo "Use --rngRuns 1 2 3 or --rngRun 1 to override; summaries run separately."
                "$PYTHON_BIN" -m "$module" --help
                return
                ;;
            *)
                forwarded+=("$1")
                shift
                ;;
        esac
    done
    if [[ ${#rngRuns[@]} -eq 0 ]]; then
        echo "Provide at least one rngRun" >&2
        return 2
    fi
    local seen=(unused)
    for rngRun in "${rngRuns[@]}"; do
        if [[ ! "$rngRun" =~ ^[0-9]+$ ]]; then
            echo "Runs must be nonnegative integers: $rngRun" >&2
            return 2
        fi
        for previous in "${seen[@]}"; do
            if [[ "$rngRun" == "$previous" ]]; then
                echo "Duplicate rngRun: $rngRun" >&2
                return 2
            fi
        done
        seen+=("$rngRun")
    done
    for rngRun in "${rngRuns[@]}"; do
        echo "Running $module with rngRun $rngRun"
        "$PYTHON_BIN" "${forwarded[@]}" --rngRun "$rngRun"
    done
}

# Wrappers source this file to reuse the same run-list validation and loop.
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    LaunchRuns Experiments.rank_comparison --device cuda --code all \
        --output-dir "$PWD/results/rank_paper_matched" "$@"
fi
