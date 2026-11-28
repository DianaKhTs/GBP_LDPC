# Gradient-based LDPC design

Run the commands below from the project root using a prepared `venv` with
CUDA-enabled PyTorch and the dependencies in `requirements-paper.txt`.
The validated matrices in `data/paper/` and `data/variable_codes/` must be
present. Run the optimization commands sequentially on one GPU. Complete an
experiment's optimization before constructing its summary, then plot that summary.

## Step 1: optimization and evaluation

### Rank comparison

Runs all five paper-code candidates with rank preservation off and on, for
`rngRun` 1–10. Each run includes the 15-trial hyperparameter search. Training
uses up to 20 steps and 4.9 million samples per step.

```bash
PYTHON_BIN=./venv/bin/python bash Experiments/scripts/launch_rank_comparison.sh \
  --device cuda --code all --appendix-search
```

Saves per-run tables under `results/rank_comparison/rngRun_<id>/` and
per-code/profile tables under `<profile>/<code>/comparison.csv`.

Settings: `configs/rank_comparison.json` and `configs/rank_awgn.json`.
The active experiments share `Experiments/common.py` for matrix loading,
training, hyperparameter search, evaluation, and result exports.
They do not import `paper_reproduction.py` or load published score tables.
See [PAPER_REPRODUCTION.md](PAPER_REPRODUCTION.md) for the code sources,
search interpretation, and reproduction limitations.

### Variable rates/lengths

Runs all nine Array/MacKay configurations for `rngRun` 1–10, with
`preserve_rank=True` only. Each code retains its length, dimension and rate.
Training uses fixed hyperparameters: up to 20 steps and 65,536 samples per
step. QC structure is not enforced during optimization.

```bash
PYTHON_BIN=./venv/bin/python bash Experiments/scripts/launch_variable_rates_lengths.sh \
  --device cuda --code all
```

Saves per-run tables under `results/variable_rates_lengths/rngRun_<id>/` and
per-code tables under `<code>/comparison.csv`.

Settings: `configs/variable_rates_lengths.json`.
See [VARIABLE_RATES_LENGTHS.md](VARIABLE_RATES_LENGTHS.md) for the configurations,
matrix preparation, and experiment details.

## Step 2: construct mean/std tables

Run these after optimization finishes. Each command reads its experiment's
10 run tables and writes a processed CSV with BER/BLER mean and sample standard
deviation. It also saves a combined raw CSV. No plots are generated at this step.

### Rank comparison

```bash
./venv/bin/python -m Experiments.summary \
  results/rank_comparison --kind rank
```

Output: `results/rank_comparison/rank_comparison_summary.csv`.

### Variable rates/lengths

```bash
./venv/bin/python -m Experiments.summary \
  results/variable_rates_lengths --kind variable
```

Output: `results/variable_rates_lengths/variable_rates_lengths_summary.csv`.

## Step 3: plot the processed results

Run these after constructing the summaries. Each code gets BER and BLER PNGs
with mean curves and sample-standard-deviation bars. CUDA is not needed for
summary processing or plotting.

### Rank comparison

```bash
./venv/bin/python -m Experiments.plots \
  results/rank_comparison/rank_comparison_summary.csv \
  --output-dir results/plots/rank_comparison_summary
```

Figures: `results/plots/rank_comparison_summary/<code>/ber.png` and `bler.png`.

### Variable rates/lengths

```bash
./venv/bin/python -m Experiments.plots \
  results/variable_rates_lengths/variable_rates_lengths_summary.csv \
  --output-dir results/plots/variable_rates_lengths_summary
```

Figures: `results/plots/variable_rates_lengths_summary/<code>/ber.png` and `bler.png`.

## Reading the results

The launchers run one Python process per `rngRun`, saving separate tables.
RNG initializations are deterministically derived from the full run, trial,
phase and iteration/SNR identifiers, avoiding reuse between adjacent runs.
Each per-run table is rebuilt from all saved per-code results, so launching
another individual code in the same run directory retains earlier code rows.
`summary.py` constructs combined raw CSVs and processed mean/std tables.
`plots.py` generates PNG figures; summary processing itself creates no plots.

The processed columns `ber_mean`, `ber_std`, `bler_mean`, and `bler_std` use
equal weight per run, grouped by code, model, SNR and BP iteration count.
Rank comparison also groups by rank profile. Standard deviation is the sample
standard deviation (denominator N−1), not a confidence interval. Check
`n_rngRuns=10`, `all_rngRuns_present`, and `all_evaluations_complete` before
reporting results. Missing runs and capped evaluations are flagged.

Rank-changing results from `rank_false` are flagged as rate mismatches.
Hyperparameter trials are selected within each run; they are not averaged as
independent runs. Selection bias remains after averaging. The two suites use
different training budgets and search strategies.

Full launches total 1,500 rank-comparison optimizations and 90 variable-rate
optimizations. If optimization has already finished, run only the summary and
plot commands. Variable-rate outputs require fresh code/run folders; existing
outputs are protected. All pipelines start fresh and save final results only.

## Other options

| Option | Short description |
|---|---|
| `--rngRun 1` | Run one RNG initialization; supported by launchers and Python experiments. |
| `--rngRuns 1 2 3` | Override the launcher's run list. Pass the same list to `summary.py`. |
| `--code <id>` | Run one configured code instead of `all`. |
| `--device cpu` / `cuda:1` | Select CPU or a specific GPU. Full budgets are intended for GPU execution. |
| `--smoke` | Use tiny budgets. Summary input and plot CSV paths must then include `smoke/`. |
| `--output-dir <path>` | Select experiment outputs. Use matching result paths in subsequent stages. For `plots.py`, selects the figure directory. |
| `--config <path>` | Use another experiment configuration. |
| Omit `--appendix-search` | Rank comparison: run one training trial instead of the 15-trial search. |
| `--baseline-only` | Variable-rate experiment only: evaluate initial codes without optimization. |
| `summary.py --output <file>` | Choose another processed CSV filename. |
| Scenario JSON as plot input | Plot one run's BER/BLER and training history instead of across-run statistics. |
| `PYTHON_BIN=<path>` | Select the Python interpreter used by a shell launcher. |
| `--help` | Show the available arguments for a launcher or Python module. |
