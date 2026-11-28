# Variable LDPC rates and lengths

`Experiments/variable_rates_lengths.py` uses the shared loader and experiment
runner in `Experiments/common.py`. Its `RunCase` function only configures rank
preservation and formats this experiment's tables, matrices and plotting JSON.

This extension compares the initial matrix against gradient optimization with
`preserve_rank=True` only. It uses the existing paper tensor
BP formulation for both training and evaluation, without NR processing or LLR
clipping. It does not enforce QC structure, degree distributions or sparsity.

## Prepared configurations

| Identifier | n | k | Actual rate |
|---|---:|---:|---:|
| array_121_60 | 121 | 60 | 0.495868 |
| array_121_70 | 121 | 70 | 0.578512 |
| array_121_80 | 121 | 80 | 0.661157 |
| array_121_90 | 121 | 90 | 0.743802 |
| array_169_96 | 169 | 96 | 0.568047 |
| array_169_108 | 169 | 108 | 0.639053 |
| array_169_120 | 169 | 120 | 0.710059 |
| mackay_204_102 | 204 | 102 | 0.500000 |
| mackay_408_204 | 408 | 204 | 0.500000 |

Source: [RPTU Channel Codes Database](https://rptu.de/channel-codes/ml-simulation-results).
Original ALIST files, NumPy matrices and a URL/SHA-256/rank manifest are bundled
in `data/variable_codes/`. All check rows, including dependent rows, are retained.
Every bit is transmitted: no shortening, puncturing, repetition or rate matching.

The Array cases compare rates at fixed length. The two MacKay cases compare
lengths at exactly rate 1/2. Across Array lengths, rates differ slightly; this
is not a complete factorial design that independently isolates every length,
rate and code-family effect. None of these cases has rate below approximately
1/2; this suite does not cover the previously proposed low-rate NR study.

## Commands

Run from the project root. Verify the bundled codes without downloading:

```bash
./venv/bin/python -m PrepareCodes.prepare_variable_codes --offline
```

Run all nine codes with rank preservation on one GPU:

```bash
bash Experiments/scripts/launch_variable_rates_lengths.sh --device cuda --code all
```

Check the full pipeline with tiny CPU budgets first:

```bash
bash Experiments/scripts/launch_variable_rates_lengths.sh --device cpu --code all --smoke
```

Select one code with `--code array_121_70`. Use `--baseline-only` to skip
optimization. The shell launcher runs ten independent Python processes for
rngRuns 1 through 10; `--rngRuns 1 2 3` overrides that list. The Python module
accepts a single `--rngRun` (default 1). Cases run
sequentially. Only final experiment outputs are saved. Existing case
directories are protected; choose a fresh `--output-dir` for another run.

## Settings and interpretation

`configs/variable_rates_lengths.json` sets a shared starting budget: 20 outer
steps, 65,536 samples per step, batch 32, training BP5, at most 50 line-search
candidates, and training Eb/N0 values 1 through 5 dB. Training uses nonzero
syndrome samples. This is an extension budget, not the paper's 4.9 million
samples per step or an optimized hyperparameter search.

Evaluation uses random valid codewords over BPSK/AWGN, Eb/N0 0 through 6 dB,
BP5 and BP15, batch 64, and both minimum 100,000 frames and 50 erroneous frames.
A one-million-frame cap bounds evaluation; `complete=false` marks a curve
point that did not meet both targets. Zero observed BER is not proof of zero
error probability. BER/BLER are measured over entire transmitted codewords.

Noise variance is computed from actual independent information bits divided by
transmitted length for each matrix. Optimization rejects rank-changing updates,
so each optimized code retains its initial dimension and rate. The runner also
verifies the final rank before evaluation.

## Outputs and plotting

`results/variable_rates_lengths/rngRun_<rngRun>/variable_rates_lengths.csv` collects
that rngRun's code/model/SNR/BP results, including n, k, rate, initial/final ranks, BER,
BLER, error/frame counts, completion status, training time and steps.
Each `rngRun_1/<code>/` folder contains `comparison.csv`, `scenario.json`,
`metadata.json` and `H_rank_true.npy`.
Construct summaries separately after training:

```bash
./venv/bin/python -m Experiments.summary results/variable_rates_lengths --kind variable
```

This creates combined raw `variable_rates_lengths.csv` and summary
`variable_rates_lengths_summary.csv` at the results root. The summary reports equal-weight BER/BLER means and
sample standard deviations across run rngRuns, separately for each code, model,
SNR and BP iteration count. Missing rngRuns, capped evaluations, and any rate
mismatches are flagged; a one-rngRun standard deviation is blank. See the main
README for the full summary-column definitions and commands to rebuild it.
Smoke outputs are placed under `smoke/` separately. Plots are created only
through `Experiments.plots`:

```bash
./venv/bin/python -m Experiments.plots \
  results/variable_rates_lengths/rngRun_1/array_121_70/scenario.json \
  --output-dir results/plots/variable_rates_lengths/array_121_70
```

This plots the initial and rank-preserving optimized codes, plus training history.
