# AWGN reproduction runner

For the separate longer-block, low-rate NR BG2 extension, see
[NR_LOW_RATE.md](NR_LOW_RATE.md) and `Experiments/scripts/launch_nr_low_rate.sh`.

This package targets the five requested LDPC rows of Tables 1/2 in
[arXiv:2406.12900v2](https://arxiv.org/abs/2406.12900v2).
It is an implementation of the reported method/settings, not a claim that the
published BER values have been reproduced. Full-size training has not been run
locally. Rayleigh and burst channels from the article are not part of this AWGN
configuration.

## Matrices

`data/paper/manifest.json` records source URLs, source and matrix SHA-256 hashes,
matrix shapes, ranks, dimensions and edge counts. Original ALISTs and converted
NumPy matrices are both included. ALIST row/column adjacency and degree counts
are cross-checked. No dependent rows are removed.

| Config name | H shape | GF(2) rank | Source |
|---|---|---|---|
| ldpc_32_16 | 16 x 32 | 16 | RPTU CCSDS 32/16 |
| ldpc_96_48 | 48 x 96 | 48 | RPTU TU KL P8 set0 dmin10 code |
| ldpc_121_60 | 66 x 121 | 61 | Author's ECCT Codes_DB |
| ldpc_121_80 | 44 x 121 | 41 | Author's ECCT Codes_DB |
| ldpc_128_64 | 64 x 128 | 64 | RPTU binary image of GF(256) code |

Paper Section 5 cites the Helmling database, but does not uniquely name every
download file. These are sourced candidates, not independently certified exact
files from the optimization experiments. The 121-bit matrices are from a
different paper's repository by the same author. Before expensive training,
compare the original-code scores with `configs/paper_awgn_reference.json`.
The extra `ldpc_96_48_gf64` and `ldpc_96_48_gf256` binary-image candidates are
included to investigate source ambiguity. Small baseline probes ruled them out
as matches for the paper's LDPC(96,48) AWGN row. TU KL is the primary candidate;
the author's separately labeled MacKay code should not be conflated with it.

Sources:

- https://rptu.de/channel-codes/channel-codes-database/more-ldpc-codes
- https://rptu.de/channel-codes/channel-codes-database/non-binary-ldpc
- https://github.com/yoniLc/ECCT/tree/main/Codes_DB

CPU source-identification probes at 3 dB, 10,000 random frames, seed 987:

| Code | Measured -ln(BER), BP5 / BP15 | Paper BP5 / BP15 |
|---|---|---|
| 32/16 | 3.438 / 3.601 | 3.45 / 3.59 |
| 96/48 TU KL | 4.745 / 5.246 | 4.72 / 5.20 |
| 121/60 | 3.340 / 3.545 | 3.33 / 3.53 |
| 121/80 | 4.529 / 4.890 | 4.50 / 4.85 |
| 128/64 | 2.881 / 3.043 | 2.88 / 3.04 |

These finite-sample probes support identification, not full reproduction or
verification at all SNRs. The rejected GF64 and GF256 96-bit binary images gave
BP5 scores 3.275 and 2.772, respectively, unlike the paper's 4.72. Download
filenames in the manifest are authoritative; source dimensions alone are not.

## Environment and launch

Use Python 3.11/3.12 on a GPU server, install CUDA-enabled PyTorch as appropriate
for that server, then install the remaining dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-paper.txt
python -c 'import torch; print(torch.cuda.is_available(), torch.__version__)'
python -m PrepareCodes.prepare_paper_codes --offline
bash Experiments/scripts/launch_paper.sh --device cuda --code ldpc_32_16 --smoke
```

The matrix downloads are already included; `--offline` only validates/converts.
Without `--offline`, missing original ALIST files are downloaded from the
recorded sources. Copy the project sources/configs/data to the server, not the
Mac virtual environment. Rebuild the environment on the server. An existing
environment can be selected with `PYTHON_BIN=/path/to/python`.

First verify the unoptimized baselines (also expensive at high SNR):

```bash
bash Experiments/scripts/launch_paper.sh --device cuda --code all --baseline-only
```

Train/evaluate one code, or all five sequentially on one GPU:

```bash
bash Experiments/scripts/launch_paper.sh --device cuda --code ldpc_32_16
bash Experiments/scripts/launch_paper.sh --device cuda --code all
```

`--device auto` chooses CUDA if available, otherwise CPU. Explicit `cuda` fails
rather than silently running the full budget on CPU. `cuda:1` selects another
GPU. A GPU is not required to test the pipeline:

```bash
bash Experiments/scripts/launch_paper.sh --device cpu --code all --smoke
```

Smoke outputs live under `results/paper_awgn/smoke`, separate from full runs.
Pass `--output-dir /path/to/run` to keep independent runs separate. Each call
starts fresh and saves final experiment outputs. Existing code directories are
protected from overwriting; choose a fresh output directory for another run.
Evaluation prints progress every 100 batches and after each SNR. Repeating a
run with the same RNG initialization is intended to reproduce it on the same
device/software stack; bitwise cross-device identity is not guaranteed.

## Paper settings and resource choices

`configs/paper_awgn.json` contains 20 steps, 4,900,000 accepted training samples
per step, 50 positive thresholds, 5 training BP iterations, SNRs 3..7 dB,
zero-codeword BPSK/AWGN samples and nonzero hard-syndrome filtering. Evaluation
encodes random messages for each specific matrix at both 5 and 15 iterations,
without filtering. Training has no extra rank constraint. If rank changes,
evaluation reports the actual code dimension/rate; training keeps its initial
nominal rate, an explicit implementation choice.

Evaluation requires BOTH at least 100,000 frames AND at least 50 erroneous
frames for each SNR/iteration curve. A configured 1-billion-frame cap prevents
unbounded runs; capped curves are explicitly `complete: false`. At very high
SNR, satisfying the error target can take much longer than training. A zero
observed BER has `negative_log_ber: null`, not infinity or a made-up rate.

Batch size 512 is a resource choice; lower it if memory is insufficient. No
automatic batch resizing occurs because it changes batch-wise SNR sampling and
the numerical optimization trajectory. `sample_cache: cpu` holds the accepted
LLRs once per step on host RAM (about 0.63 GB at n=32, 2.51 GB at n=128), then
transfers minibatches to GPU. `none` regenerates/rejects deterministically for
each candidate and uses less host RAM but more computation. Backpropagation is
per batch, so 4.9 million samples are never simultaneously stored in GPU memory.
No AMP/TF32 is used: sign crossings and products are sensitive to precision.

The paper reports 8 GPUs. This launcher supports a single GPU per independent
code/trial; it does not implement data-parallel gradient reduction for one code.
For five GPUs or an HPC scheduler, use separate processes or the provided Slurm
array (adjust cluster-specific partition/account/time requests first):

```bash
sbatch Experiments/scripts/paper_slurm.sbatch
```

## Appendix A and fidelity limits

The standalone paper runner now performs the 15-trial schedule by default:

```bash
bash Experiments/scripts/launch_paper.sh --device cuda --code ldpc_32_16 --appendix-search
```

The schedule varies lower training SNR (3,4,5), ordinary versus syndrome-filtered
data, and optional signed 1e-7 offsets on zero entries. The main trial is first;
the other variants are seeded, and repeats use different data seeds. The exact
15 combinations/seeds used by the authors are not disclosed, so this is an
explicit reproducible interpretation, not their exact schedule. Offsets are
fixed for an outer step, affect the forward values, and retain STE derivatives.
Candidates in each search always see identical data/offsets.

The selected code minimizes average evaluated BER over configured SNRs at BP-5.
This uses the reported test-SNR selection approach and is not an independent,
unbiased held-out evaluation. Use `--single-trial` to disable the search explicitly; that mode is not expected
to match a hyperparameter-selected table. `--seed 42` selects a reproducible run.
Every code saves the resolved `trial_schedule.json` before evaluation/training,
including all trial seeds and settings. The default selection range is 3..7 dB
(Appendix B). For a Table 1 selection experiment, use `--selection-snrs 4 5 6`.
The article does not establish whether the two tables used the same selected
trial; neither choice can be certified as the authors' exact schedule.

Numerical choices are listed in the config: denominator regularization, atanh
clipping, the binary tie at omega=0, exact-threshold steps, and accepting only
improvements over the unchanged candidate. The source does not fully resolve
these choices; published performance must be checked, not assumed.

## Reproduction launch and verification

From the project root, run the five configured AWGN LDPC experiments:

```bash
./venv/bin/python -m Experiments.paper_reproduction --device cuda
```

This launches 15 training trials per code, not one. Full runs are expensive.
For a pipeline check without a GPU, use a fresh destination:

```bash
./venv/bin/python -m Experiments.paper_reproduction --device cpu --smoke \
  --code ldpc_32_16 --output-dir /tmp/ldpc-paper-check
```

The standalone runner rejects rank preservation. It saves a
`reproduction_report.json` for each code, identifying unresolved fidelity gaps,
rank changes and whether all selected evaluation points reached their stopping
targets. `comparison.csv` includes the paper BER, measured-minus-paper
`delta_negative_log_ber` (positive is better), and `ber_ratio_to_paper`
(below one is better). Zero observed errors leave the logarithmic delta blank;
the zero measured BER/ratio remains an observation, not proof of a zero error
probability. Reference values are rounded table entries, not exact probabilities.

The finite evaluation cap can leave points incomplete. Do not treat a capped
point or a smoke run as a reproduced paper score. The reports do not claim an
exact reproduction: original author matrices, seeds, schedules and some
numerical/convergence conventions remain unavailable. Baseline agreement is a
necessary comparison, not proof that the author matrix is identical.

## Rank-preserving extension

`configs/rank_comparison.json` defines two experiments inheriting the same
independent `configs/rank_awgn.json` configuration: `rank_false` (unconstrained) and `rank_true` (reject any
candidate whose GF(2) rank differs from the initial H). This is a comparison
with an extension; the constrained profile is not the paper's original method.
The active rank experiment uses `Experiments/common.py` for training, search,
evaluation and result exports. It exports measured BER/BLER
only and does not import the standalone reproduction runner or reference scores.

```bash
bash Experiments/scripts/launch_rank_comparison.sh --device cpu --code all --smoke
bash Experiments/scripts/launch_rank_comparison.sh --device cuda --code all
```

The launcher repeats the Python experiment in ten separate processes (rngRuns
1–10) by default. Each process accepts a single `--rngRun`. To override the
launcher's rngRun list and enable the Appendix A search:

```bash
bash Experiments/scripts/launch_rank_comparison.sh --device cuda --code ldpc_32_16 \
  --rngRuns 1 2 3 --appendix-search
```

Outputs are separated as
`results/rank_comparison/rngRun_1/rank_false/<code>/` and
`results/rank_comparison/rngRun_1/rank_true/<code>/` (with an extra `smoke/`
directory for smoke runs). Each `rngRun_<rngRun>/rank_comparison.csv` records initial/final
rank, dimension/rate, timing, BER/BLER and evaluation completeness. Every
constrained result is checked again for rank equality when collecting the CSV.
Construct combined tables and across-rngRun summaries separately:

```bash
./venv/bin/python -m Experiments.summary results/rank_comparison --kind rank
```

This writes `rank_comparison.csv` and `rank_comparison_summary.csv` in the root
results folder, without running training. Experiment scripts do no averaging.

Both profiles use the same rngRuns and numerical budgets, but once their graphs
diverge, syndrome conditioning can accept different noise observations. They
do not necessarily use identical accepted datasets after that point. Rank-changing
unconstrained results have different rates, which must be considered when
interpreting the BER comparison. Existing reproduction files are not modified.

## Outputs and plots

Each code directory contains metadata, baseline evaluation, per-trial final
training histories, final `H_optimized.npy`, a plotting-compatible
`scenario.json`, and `comparison.csv` with measured and published -ln(BER).
`complete` reports whether the evaluation targets were reached. Model selection
and stopping rules are recorded.

Small regression checks (no paper-scale training):

```bash
python -m unittest discover -s tests -v
```

```bash
python -m Experiments.plots results/paper_awgn/ldpc_32_16/scenario.json \
  --output-dir results/paper_awgn/ldpc_32_16/plots
```
