import torch
import numpy as np

def TensorBackPropagation(llr, H, numIters):

    # llr is the batched LLR matrix, (B, n)
    if numIters < 1:
        raise ValueError("numIters must be greater than 0")
    H = H.to(device=llr.device, dtype=llr.dtype)
    H = H.T.unsqueeze(0)
    C = llr.unsqueeze(-1)
    for t in range(numIters):
        if t == 0:
            Q = C
        else:
            Q = C + (R * H).sum(dim=-1, keepdim=True) - R
        
        tanQ = torch.tanh(Q / 2)
        factors = tanQ * H + (1 - H)
        eps = max(1e-7, torch.finfo(llr.dtype).eps)
        sign = torch.where(tanQ < 0, -torch.ones_like(tanQ), torch.ones_like(tanQ))
        denominator  = torch.where(tanQ.abs() < eps, sign * eps, tanQ)
        checkProduct = factors.prod(dim=1, keepdim=True) / denominator
        limit = 1 - torch.finfo(llr.dtype).eps
        checkProduct = checkProduct.clamp(-limit, limit)
        R = 2 * torch.atanh(checkProduct)
    O = llr + (R * H).sum(dim=-1)
    return O

