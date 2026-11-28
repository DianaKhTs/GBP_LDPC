# Short low-rate BG2 comparison

This extends the article-reproduction project with a **CRC-free LDPC-layer**
benchmark. It compares NR BG2, a projected representation of the same code,
and gradient optimization of that projected graph with rank checks off/on.
It does not implement a complete NR transport/PHY stack, outer CRC, HARQ,
MCS scheduling, or QC-constrained learning.

## Configurations

`configs/nr_low_rate.json` specifies these four cases. K' counts independent
input bits before fillers; it is not a payload-plus-CRC label in this benchmark.
E is the actual number of BPSK channel symbols/transmitted coded bits.

| Case | K' | E | Actual rate K'/E | Zc | Padded systematic bits | Filler bits |
|---|---|---|---|---|---|---|
| bg2_k96_e288 | 96 | 288 | 1/3 | 16 | 160 | 64 |
| bg2_k96_e384 | 96 | 384 | 1/4 | 16 | 160 | 64 |
| bg2_k192_e576 | 192 | 576 | 1/3 | 32 | 320 | 128 |
| bg2_k192_e768 | 192 | 768 | 1/4 | 32 | 320 | 128 |

The full BG2 matrix is (42Zc,52Zc): 672x832 or 1344x1664. Its nominal
dimension is 10Zc, but fixing filler bits leaves K' free inputs. Lifting
selection uses Kb=6 for K'<=192, hence Zc=16 or 32; Kb is not the padded
dimension multiplier 10.

All four configurations use RV=0, a full circular buffer, and BPSK bit
selection/interleaving (Qm=1). The first 2Zc bits are punctured, filler positions
are skipped, and the first E eligible circular-buffer bits are transmitted.
There is no repetition in these four cases:

| Case | Prefix punctured | Additional punctured | Total punctured | Eligible positions |
|---|---|---|---|---|
| bg2_k96_e288 | 32 | 448 | 480 | 736 |
| bg2_k96_e384 | 32 | 352 | 384 | 736 |
| bg2_k192_e576 | 64 | 896 | 960 | 1472 |
| bg2_k192_e768 | 64 | 704 | 768 | 1472 |

Filler bits are shortened, not counted as punctured or transmitted. The
manifest records all these lengths, source hashes and graph edge counts.

## Compared models

- `nr_bg2`: Original lifted NR graph with systematic encoding, shortening,
  prefix puncturing and RV0 rate matching. Decoder recovery inserts zero LLRs
  at unobserved positions, sums LLRs for repetitions, and fixes fillers to zero.
- `projected_initial`: Eliminate hidden variables from the shortened NR parity
  equations, selecting minimum-weight pivots to limit fill-in. The resulting
  full-rank H has shape (E-K',E). Its transmitted codeword set equals NR's, but
  its Tanner graph and BP behavior differ. This control separates a graph
  representation effect from an optimization effect.
- `rank_false`: Optimize that transmitted-code graph without a rank constraint.
- `rank_true`: Reject every candidate with a rank different from E-K'.

The learned matrices are generic binary matrices, not necessarily QC. An
unconstrained rank change changes the information dimension; every such curve
is marked `matched_rate: false`. Do not claim a matched-rate coding gain from
those curves. Actual dimensions/rates are derived from each matrix, and each
optimized matrix gets its own valid generator.

Sparse fixed-graph evaluation and dense differentiable training are deliberately
different implementations of sum-product BP. Training retains the paper's
regularized tensor extension. Evaluation uses stable division-free exclusive
products, essential for punctured zero LLRs, on **all** comparison graphs.

## Common experimental conditions

All models use AWGN and BPSK, Es=1, and
`noise_variance = 1 / (2 * actual_rate * 10**(EbN0_dB/10))`.
Positive evaluation LLRs mean bit zero. Matching-rate models use the same rate
and noise variance. Independent message and Gaussian streams are seeded
identically. Gaussian noise is sign-aligned with each codeword to provide a
common-random-number coupling independent of the generator basis; conditional
on every codeword it is still independent zero-mean Gaussian channel noise.

Evaluation uses the same flooding sum-product implementation, 5 and 15
iterations, no channel/edge LLR clipping, atanh guards, no early syndrome stopping,
and known-zero filler variables held at the finite positive prior `filler_llr=20`.
This prior applies only to filler bits, not as a limit on other LLRs.
Graph sizes differ, so the
CSV records edges and edges times iterations as a decoder-work proxy. It is
not a measured wall-clock complexity benchmark.

BER and BLER count errors in the E **transmitted coded bits**. BLER is the
fraction of frames with at least one such error. These are not CRC-checked
transport-block BLER or payload BER; punctured information bits are not included
in the BER denominator. No outer CRC is present on any model. A later
transport-block experiment must add the same CRC to all competitors and
distinguish payload rate A/E from LDPC input rate (A+CRC)/E.

Each SNR/iteration curve needs both 100,000 frames and 50 erroneous frames, with
an explicit 10-million-frame cap. Capped curves have `complete: false`.
Evaluation uses unfiltered noise. Training uses the selected nonzero-syndrome
filter with identical samples across candidates, as in the previous pipeline.

The extension's starting budget is 20 steps, 65,536 samples/step, batch 16,
50 candidates and training SNRs -2..3 dB. This is an explicit development/research
budget, **not** the paper's 4.9-million-sample setting. Adjust it in the config
after checking runtime and gradients. The projected graph can become denser
than NR's graph; gradient scaling, short cycles and poor BP performance are
possible limitations to measure, not guaranteed improvements.

## Launch

Sources and prepared matrices are already bundled in `data/nr`. Regenerate and
verify offline after changing a case:

```bash
python -m PrepareCodes.prepare_nr_codes --offline
```

Create a fresh Python environment on the GPU machine, install
`requirements-paper.txt` with a CUDA-enabled PyTorch build, then test:

```bash
bash Experiments/scripts/launch_nr_low_rate.sh --device cpu --case all --smoke
```

Full configured budget, all four cases and both rank profiles, saving tables and JSON results:

```bash
bash Experiments/scripts/launch_nr_low_rate.sh --device cuda --case all
```

Start with only the first case:

```bash
bash Experiments/scripts/launch_nr_low_rate.sh --device cuda --case bg2_k96_e288
```

Use `--baseline-only` to evaluate NR and the projected initial graph before
spending time on optimization. `--output-dir` selects an independent run
directory. Smoke outputs use a separate `smoke/` directory. The launcher starts
fresh runs; use a new `--output-dir` when a case directory already exists.
Single GPU per process; separate cases can be run
independently on different GPUs.

Outputs under `results/nr_low_rate/<case>/` include `metadata.json`,
`scenario.json` (all curves), `comparison.csv`, and rank-profile subfolders with
optimized matrices and plotting scenarios.
Plots are generated separately through `Experiments.plots`. Plot all four models
and both optimization histories for a case:

```bash
python -m Experiments.plots results/nr_low_rate/bg2_k96_e288/scenario.json \
  --output-dir results/nr_low_rate/bg2_k96_e288/plots
```

Plot a profile separately to inspect its training:

```bash
python -m Experiments.plots results/nr_low_rate/bg2_k96_e288/rank_true/scenario.json \
  --output-dir results/nr_low_rate/bg2_k96_e288/rank_true/plots
```

## Sources and verification

Coding rules: [3GPP TS 38.212 v16.14.0, sections 5.2.2, 5.3.2 and 5.4.2](https://www.etsi.org/deliver/etsi_ts/138200_138299/138212/16.14.00_60/ts_138212v161400p.pdf).
The shift table is distributed by
[NVIDIA Sionna](https://github.com/NVlabs/sionna/tree/main/src/sionna/phy/fec/ldpc/codes).
Its license and source/checksums are retained in `data/nr`.
The encoder and projection routines here are local implementations; no third-party
encoder implementation is copied.

Tests cover parity-valid systematic encoding, exact projected code dimension,
bit-selection indices and repetition combining, shift direction, noiseless NR
decoding, an independent message-by-message BP calculation, rate mismatch
flags, and interrupted evaluation recovery. Small CPU runs exercise all cases.
GPU execution and full-budget BER results have not been verified locally.

```bash
python -m unittest discover -s tests -v
```
