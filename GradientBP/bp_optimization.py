
import numpy as np
import torch
import torch.nn.functional as F
import time
from GradientBP.binarization import StraightThrough
from GradientBP.bp_tensor import TensorBackPropagation
from GradientBP.randomness import DeriveSeed

def CalculateRank(H):
    """Exact GF(2) rank on a detached CPU copy, without JIT compilation.

    Only the device-to-host copy touches CUDA. All pivoting uses NumPy XOR,
    including for rank-deficient candidates; no floating-point rank tolerance.
    """
    A = H.detach().cpu().numpy()
    if A.ndim != 2 or not ((A == 0) | (A == 1)).all():
        raise ValueError("H must be a binary matrix")
    A = A.astype(np.uint8, copy=True)
    rank = 0
    for column in range(A.shape[1]):
        pivots = np.flatnonzero(A[rank:, column])
        if not len(pivots):
            continue
        pivot = rank + pivots[0]
        A[[rank, pivot]] = A[[pivot, rank]]
        rows = rank + 1 + np.flatnonzero(A[rank + 1:, column])
        A[rows, column:] ^= A[rank, column:]
        rank += 1
        if rank == A.shape[0]:
            break
    return rank


def GenerateTrainLLR(n, rate, samples, batchSz, snrVec, seed, device,
                     H=None, nonzero_syndrome=True, max_draws_per_sample=10000):
    if min(n, samples, batchSz, max_draws_per_sample) < 1 or not snrVec or not 0 < rate < 1:
        raise ValueError("Invalid training sample settings")
    if nonzero_syndrome:
        if H is None:
            raise ValueError("H is required for nonzero-syndrome sampling")
        H = torch.as_tensor(H, device=device).detach().clone()
        if H.ndim != 2 or H.shape[1] != n or not ((H == 0) | (H == 1)).all():
            raise ValueError("H must be a binary matrix with n columns")
        if not H.any():
            raise ValueError("An all-zero H cannot produce nonzero syndromes")
        # CUDA does not support int64 GEMM on all supported PyTorch versions.
        # Binary dot products at these lengths are exact in float32.
        H = H.to(torch.float32)
    generator = torch.Generator(device=device).manual_seed(seed)
    for start in range(0, samples, batchSz):
        count = min(batchSz, samples - start)
        index = int(torch.randint(len(snrVec), (), generator=generator, device=device))
        variance = 1 / (2 * rate * 10 ** (snrVec[index] / 10))
        accepted, remaining, drawn = [], count, 0
        max_draws = count * max_draws_per_sample
        while remaining:
            draw_count = min(batchSz, max_draws - drawn)
            if draw_count <= 0:
                raise RuntimeError("Too few nonzero-syndrome samples; lower SNR or increase max_draws_per_sample")
            noise = torch.randn((draw_count, n), generator=generator, device=device)
            llr = 2 * (-1 + variance ** 0.5 * noise) / variance
            drawn += draw_count
            if nonzero_syndrome:
                hard_bits = (llr > 0).to(torch.float32)
                syndrome = (hard_bits @ H.T) % 2
                llr = llr[(syndrome != 0).any(dim=1)]
            llr = llr[:remaining]
            accepted.append(llr)
            remaining -= len(llr)
        yield torch.cat(accepted, dim=0)


def CalculateLoss(omega, llr, bp_iterations=5, zero_offsets=None):
    H = StraightThrough(omega)
    if zero_offsets is not None:
        # Perturb the forward value only; retain STE derivatives on absent edges.
        H = H + (1 - H.detach()) * zero_offsets
    output = -TensorBackPropagation(-llr, H, numIters=bp_iterations)
    if not torch.isfinite(output).all():
        raise RuntimeError("Nonfinite BP output")
    return F.binary_cross_entropy_with_logits(output, torch.zeros_like(output))


@torch.no_grad()
def CalculateAverageLoss(omega, batches, bp_iterations, loss_fn=None):
    loss_fn = loss_fn or CalculateLoss
    total, count = 0., 0
    for llrVec in batches():
        total += loss_fn(omega, llrVec, bp_iterations).item() * len(llrVec)
        count += len(llrVec)
    return total/count


@torch.no_grad()
def BinaryLineSearch(omega, grad, batches, curAvgLoss, bp_iterations=5, max_candidates=50, required_rank=None, loss_fn=None, candidateFilter=None):
    valid = torch.isfinite(grad) & (grad != 0)
    ratios = torch.full_like(omega, float("inf"))
    ratios[valid] = omega[valid] / grad[valid]
    lambdaVec = torch.sort(ratios[torch.isfinite(ratios) & (ratios > 0)]).values
    bestStep, bestLoss, evaluated = 0., curAvgLoss, 0
    curH = StraightThrough(omega)
    # Keep the first 50 (or configured count) thresholds; tied thresholds
    # describe the same candidate and need only one loss evaluation.
    for threshold in torch.unique_consecutive(lambdaVec[:max_candidates]):
        crossing = valid & (ratios == threshold)
        edgeOmega, edgeGrad = omega[crossing], grad[crossing]
        infinity = torch.full_like(edgeOmega, float("inf"))
        direction = torch.where(edgeGrad > 0, infinity, -infinity)
        # Target the next representable product beyond omega, then round the
        # step upward. Merely adding a fixed epsilon (or one ULP to lambda)
        # need not change step*grad, particularly for subnormal parameters.
        product = torch.nextafter(edgeOmega, direction)
        step = torch.maximum(threshold, (product / edgeGrad).max())
        step = torch.nextafter(step, torch.full_like(step, float("inf")))
        candidate = omega - step * grad
        if not torch.isfinite(candidate).all():
            continue
        H = StraightThrough(candidate)
        if torch.equal(H, curH):
            continue
        if candidateFilter is not None and not candidateFilter(H):
            continue
        if required_rank is not None and CalculateRank(H) != required_rank:
            continue
        loss = CalculateAverageLoss(candidate, batches, bp_iterations, loss_fn)
        evaluated += 1
        if loss < bestLoss:
            bestStep, bestLoss = float(step), loss
    return bestStep, bestLoss, evaluated


def OptimizeH(initH, max_steps=20, samples_per_step=4096, batchSz=256, bp_iterations=5, max_candidates=50, snrVec=(3, 4, 5, 6, 7), seed=42, preserve_rank=False,
              device=None, nonzero_syndrome=True, zero_perturbation=False,
              sample_cache="none", candidateFilter=None, trainableMask=None):
    """Batched Algorithm 2. Optional CPU sample cache trades RAM for faster search.

    Every call starts from initH and returns the final matrix and full history.
    candidateFilter(H) optionally rejects graphs before loss evaluation.
    trainableMask optionally freezes entries (0=frozen, 1=trainable).
    """
    if sample_cache not in ("none", "cpu"):
        raise ValueError("sample_cache must be none or cpu")
    if device is not None:
        initH = torch.as_tensor(initH, dtype=torch.float32, device=device)
    initH = torch.as_tensor(initH, dtype=torch.float32)
    if initH.ndim != 2 or not ((initH == 0) | (initH == 1)).all():
        raise ValueError("initH must be a binary matrix")
    if candidateFilter is not None and not candidateFilter(initH):
        raise ValueError("Initial matrix fails the candidate constraints")
    if trainableMask is not None:
        trainableMask = torch.as_tensor(trainableMask, device=initH.device)
        if trainableMask.shape != initH.shape or not ((trainableMask == 0) | (trainableMask == 1)).all():
            raise ValueError("trainableMask must be binary and match initH")
    if min(samples_per_step, batchSz, bp_iterations, max_candidates) < 1 or max_steps < 0:
        raise ValueError("Invalid sample, batch, iteration, or candidate count")
    if not snrVec:
        raise ValueError("Provide at least one training Eb/N0")
    n = initH.shape[1]
    rank = CalculateRank(initH)
    rate = (n - rank) / n
    if not 0 < rate < 1:
        raise ValueError("Initial code rate must be between 0 and 1")
    omega = (1 - 2 * initH).detach().requires_grad_(True)
    history = []
    cached = None
    for iteration in range(max_steps):
        started = time.perf_counter()
        # Freeze the conditioning matrix once per outer step. Every replay,
        # including candidate evaluation, must use the same accepted samples.
        samplingH = StraightThrough(omega).detach().clone()
        def generated_batches():
            return GenerateTrainLLR(n, rate, samples_per_step, batchSz, snrVec,
                                    DeriveSeed(seed, "training", iteration), omega.device, H=samplingH,
                                    nonzero_syndrome=nonzero_syndrome)
        # Drop the old cache BEFORE constructing its replacement. A full cache
        # can be several GiB; assigning a new list directly keeps both alive.
        cached = None
        cached = [x.cpu() for x in generated_batches()] if sample_cache == "cpu" else None
        def batches():
            if cached is None:
                yield from generated_batches()
            else:
                for x in cached:
                    yield x.to(omega.device)
        offsets = None
        if zero_perturbation:
            generator = torch.Generator(device=omega.device).manual_seed(DeriveSeed(seed, "perturbation", iteration))
            offsets = (2 * torch.randint(2, omega.shape, generator=generator, device=omega.device) - 1) * 1e-7
        def loss_fn(parameters, observations, iterations):
            return CalculateLoss(parameters, observations, iterations, zero_offsets=offsets)
        omega.grad = None
        curAvgLoss = 0.
        for llr in batches():
            loss = loss_fn(omega, llr, bp_iterations)
            weight = len(llr) / samples_per_step
            (loss * weight).backward()
            curAvgLoss += loss.item() * weight
        # Do not retain the final cached batch/graph across outer steps.
        del llr, loss
        grad = omega.grad.detach().clone()
        if not torch.isfinite(grad).all():
            raise RuntimeError("Nonfinite omega grad")
        if trainableMask is not None:
            grad *= trainableMask
        step, bestLoss, evaluated = BinaryLineSearch(
            omega.detach(), grad, batches, curAvgLoss, bp_iterations,
            max_candidates, rank if preserve_rank else None, loss_fn=loss_fn,
            candidateFilter=candidateFilter)
        prevH = StraightThrough(omega).detach().clone()
        with torch.no_grad():
            omega -= step * grad
        newH = StraightThrough(omega).detach()
        new_rank = CalculateRank(newH)
        if preserve_rank and new_rank != rank:
            raise RuntimeError(
                f"Rank-preserving update changed GF(2) rank: {rank} -> {new_rank}")
        record = dict(iteration=iteration + 1, loss_before=curAvgLoss,
                      loss_after=bestLoss, step=step, candidates=evaluated,
                      changed_entries=int((prevH != newH).sum()),
                      rank=new_rank, elapsed_seconds=time.perf_counter() - started)
        history.append(record)
        if step == 0:
            break
    return StraightThrough(omega).detach(), omega.detach(), history


        
