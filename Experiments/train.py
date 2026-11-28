"""Training entry point; the optimization algorithm lives in bp_optimization."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from GradientBP.bp_optimization import CalculateRank, OptimizeH


def Train(initH, rate=None, batch_size=256, optimization_iters=20, bp_iters=5,
          K=50, samples_per_step=4096, snrVec=(3, 4, 5, 6, 7), seed=42,
          preserve_rank=True):
    
    initH = torch.as_tensor(initH, dtype=torch.float32)
    if initH.ndim != 2 or initH.shape[1] == 0:
        raise ValueError("initH must be a nonempty matrix")
    if not ((initH == 0) | (initH == 1)).all():
        raise ValueError("initH must contain only zeros and ones")
    rateActual = (initH.shape[1] - CalculateRank(initH)) / initH.shape[1]
    if rate is not None and not math.isclose(rate, rateActual, rel_tol=1e-6):
        raise ValueError(f"Supplied rate {rate} differs from GF(2) code rate {rateActual}")
    
    optimizedH , _, history = OptimizeH(
        initH, max_steps=optimization_iters, samples_per_step=samples_per_step,
        batchSz=batch_size, bp_iterations=bp_iters, max_candidates=K,
        snrVec=snrVec, seed=seed, preserve_rank=preserve_rank,
    )
    return optimizedH , history

