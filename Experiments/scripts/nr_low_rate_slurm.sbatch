#!/usr/bin/env bash
# Submit from the project root after setting cluster-specific resource options.
#SBATCH --job-name=nr-low-rate
#SBATCH --array=0-3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=48:00:00
#SBATCH --output=nr-%A_%a.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
cases=(bg2_k96_e288 bg2_k96_e384 bg2_k192_e576 bg2_k192_e768)
bash Experiments/scripts/launch_nr_low_rate.sh --device cuda --case "${cases[$SLURM_ARRAY_TASK_ID]}"
