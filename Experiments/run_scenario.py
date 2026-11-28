"""Optimize a code, then compare initial/optimized BER and BLER on fresh data.

Defaults are a toy development experiment, not an article reproduction run.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from GradientBP.bp_optimization import OptimizeH
from GradientBP.bp_tensor import TensorBackPropagation
from GradientBP.encoder import ConstructGeneratorMatrix, GenerateCodeword, GF2
from GradientBP.channel_awgn import ModulateBpsk, AwgnChannel, CalculateLLR


def CalculateBer(transmitted, decoded):
    if transmitted.shape != decoded.shape or transmitted.numel() == 0:
        raise ValueError("Expected equal, nonempty codeword tensor shapes")
    return (transmitted != decoded).float().mean().item()


@torch.no_grad()
def EvaluateCode(H, snrVec=(3, 4, 5, 6, 7), frames=1000, batchSz=256,
                 bp_iters=(5, 15), seed=1042):
    """Fixed-frame Monte Carlo evaluation; report counts alongside error rates."""
    if frames < 1 or batchSz < 1 or not bp_iters or min(bp_iters) < 1:
        raise ValueError("Frames, batch size and BP iterations must be positive")
    H = torch.as_tensor(H, dtype=torch.float32, device="cpu")
    if H.ndim != 2 or not ((H == 0) | (H == 1)).all():
        raise ValueError("H must be a binary matrix")
    G = ConstructGeneratorMatrix(H.numpy().astype(np.int64))
    k, n = G.shape
    if not 0 < k < n:
        raise ValueError("Evaluation requires a code rate strictly between zero and one")
    rate = k / n
    results = []
    for snr_index, snrDb in enumerate(snrVec):
        rng = np.random.default_rng(seed + snr_index)
        counts = {iterations: [0, 0] for iterations in bp_iters}
        # Preserve the caller's torch RNG; reuse noise seeds between codes.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + snr_index)
            for start in range(0, frames, batchSz):
                batch = min(batchSz, frames - start)
                messages = GF2(rng.integers(0, 2, size=(batch, k)))
                codewords = GenerateCodeword(G, messages)
                bits = torch.tensor(np.asarray(codewords), dtype=torch.float32)
                symbols = ModulateBpsk(bits)
                received, variance = AwgnChannel(symbols, snrDb, rate)
                llr = CalculateLLR(received, variance)
                for iterations in bp_iters:
                    output = -TensorBackPropagation(-llr, H, numIters=iterations)
                    if not torch.isfinite(output).all():
                        raise RuntimeError("Nonfinite BP output during evaluation")
                    decoded = (output > 0).to(torch.int64)
                    errors = decoded != bits
                    counts[iterations][0] += int(errors.sum())
                    counts[iterations][1] += int(errors.any(dim=1).sum())
        for iterations, (bit_errors, frame_errors) in counts.items():
            results.append(dict(ebn0_db=float(snrDb), bp_iterations=iterations,
                                n=n, k=k, rate=rate, frames=frames,
                                bits=frames * n, bit_errors=bit_errors,
                                frame_errors=frame_errors,
                                ber=bit_errors / (frames * n),
                                bler=frame_errors / frames))
    return results


def RunExperiment(initH=None, snrVec=(3, 4, 5, 6, 7), max_steps=20,
                  samples_per_step=4096, batchSz=256, max_candidates=50,
                  frames=1000, bp_iters=(5, 15), seed=42):
    if initH is None:
        initH = [[1, 1, 0, 1], [0, 1, 1, 1]]
    initH = torch.as_tensor(initH, dtype=torch.float32, device="cpu")
    optimizedH, _, history = OptimizeH(
        initH, max_steps=max_steps, samples_per_step=samples_per_step,
        batchSz=batchSz, bp_iterations=5, max_candidates=max_candidates,
        snrVec=snrVec, seed=seed, preserve_rank=False,
    )
    results = {}
    for label, H in (("initial", initH), ("optimized", optimizedH)):
        results[label] = EvaluateCode(H, snrVec, frames, batchSz, bp_iters, seed + 100000)
    return dict(H_initial=initH.tolist(), H_optimized=optimizedH.tolist(),
                history=history, evaluation=results,
                settings=dict(snrs=list(snrVec), max_steps=max_steps,
                              samples_per_step=samples_per_step, batch_size=batchSz,
                              training_bp_iterations=5, evaluation_bp_iterations=list(bp_iters),
                              max_candidates=max_candidates, frames=frames, seed=seed,
                              preserve_rank=False, nonzero_syndrome_training=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h", type=Path, help="Initial H in .npy format; otherwise use toy 4-bit code")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--samples", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--candidates", type=int, default=50)
    parser.add_argument("--frames", type=int, default=1000)
    parser.add_argument("--snrs", type=float, nargs="+", default=[3, 4, 5, 6, 7])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("results/scenario.json"))
    args = parser.parse_args()
    initH = np.load(args.h, allow_pickle=False) if args.h else None
    print(f"Initial H: {args.h}" if args.h else "Toy 4-bit development experiment", flush=True)
    result = RunExperiment(initH, args.snrs, args.steps, args.samples,
                           args.batch_size, args.candidates, args.frames, seed=args.seed)
    for label, rows in result["evaluation"].items():
        for row in rows:
            print(f"{label}: Eb/N0={row['ebn0_db']:g} dB, "
                  f"BP={row['bp_iterations']}, rate={row['rate']:.4f}, "
                  f"BER={row['ber']:.6g}, BLER={row['bler']:.6g}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print("Saved:", args.output)


if __name__ == "__main__":
    main()
