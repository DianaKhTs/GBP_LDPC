#!/usr/bin/env bash
# Run this profile for rngRuns 1-10, sequentially, with the paper search defaults.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/launch_rank_comparison.sh"
LaunchRuns Experiments.rank_unconstrained --device cuda --code all \
    --output-dir "$PWD/results/rank_paper_matched" "$@"
