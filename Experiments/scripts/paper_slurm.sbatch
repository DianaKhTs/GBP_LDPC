#!/usr/bin/env bash
# Submit from the project root: sbatch Experiments/scripts/paper_slurm.sbatch
#SBATCH --job-name=gradient-ldpc
#SBATCH --array=0-4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=48:00:00
#SBATCH --output=paper-%A_%a.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
codes=(ldpc_32_16 ldpc_96_48 ldpc_121_60 ldpc_121_80 ldpc_128_64)
# The environment must already have CUDA-enabled PyTorch and requirements-paper.txt.
# Independent experiments, not distributed gradients for a single code.
bash Experiments/scripts/launch_paper.sh --device cuda --code "${codes[$SLURM_ARRAY_TASK_ID]}"
