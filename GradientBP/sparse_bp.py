"""Sparse fixed-graph flooding sum-product BP for the low-rate comparison.

Uses edge messages and exclusive check products, so punctured zero LLRs do not
cause division by zero. The same decoder/settings evaluate every competitor.
Positive LLRs mean bit zero. This decoder does not differentiate graph edges.
"""
import numpy as np
import torch


class SparseBP:
    """Cache an edge layout for repeated decoding of one parity-check matrix."""

    def __init__(self, H, device="cpu", filler_llr=20.0):
        """Prepare edge indices and padded check neighborhoods.

        Input:
            H (array or tensor): Binary (m,n) parity-check matrix.
            device: CPU/CUDA device for messages and edge indices.
            filler_llr (float): Finite positive prior for known-zero filler bits.
        Returns:
            None. Initializes the reusable decoder layout.
        """
        if isinstance(H, torch.Tensor):
            H = H.detach().cpu().numpy()
        H = np.asarray(H)
        if H.ndim != 2 or not np.isin(H, [0, 1]).all() or not H.any() or not np.isfinite(filler_llr) or filler_llr <= 0:
            raise ValueError("Require nonzero binary H and a finite positive filler prior")
        self.n = H.shape[1]
        self.filler_llr = filler_llr
        checks, variables = np.nonzero(H)
        degrees = H.sum(1).astype(int)
        slots = np.concatenate([np.arange(d) for d in degrees])
        edges = len(variables)
        layout = np.full((len(degrees), int(degrees.max())), edges, dtype=int)
        layout[checks, slots] = np.arange(edges)
        self.variables = torch.tensor(variables, dtype=torch.long, device=device)
        self.checks = torch.tensor(checks, dtype=torch.long, device=device)
        self.slots = torch.tensor(slots, dtype=torch.long, device=device)
        self.layout = torch.tensor(layout, dtype=torch.long, device=device)
        self.edges = edges

    @torch.no_grad()
    def Decode(self, llr, iterations=(5, 15), known_zero=None):
        """ Decode and collect soft outputs at requested iterations.

        Input:
            llr (tensor): (batch,n) channel LLRs, positive for bit zero.
            iterations (sequence[int]): Positive iteration counts to collect.
            known_zero (tensor or None): Length-n bool mask for filler bits.
                These variables are fixed to zero at every message update.
        Returns:
            dict[int,tensor]: Posterior LLRs of shape (batch,n), keyed by
            iteration count. Punctured variables must have input LLR zero.
        """
        if llr.ndim != 2 or llr.shape[1] != self.n or not iterations or min(iterations) < 1:
            raise ValueError("Invalid LLR shape or iteration counts")
        if llr.device != self.variables.device:
            raise ValueError("Decoder layout and LLRs must be on the same device")
        if not torch.isfinite(llr).all():
            raise ValueError("LLRs must be finite")
        channel = llr
        if known_zero is not None:
            known_zero = known_zero.to(device=llr.device, dtype=torch.bool)
            if known_zero.shape != (self.n,):
                raise ValueError("known_zero mask must have length n")
            channel = channel.clone()
            channel[:, known_zero] = self.filler_llr
        batch = len(llr)
        incoming = torch.zeros_like(channel)
        R = channel.new_zeros((batch, self.edges))
        index = self.variables.unsqueeze(0).expand(batch, -1)
        outputs = {}
        limit = 1 - torch.finfo(llr.dtype).eps
        for iteration in range(1, max(iterations) + 1):
            Q = channel[:, self.variables] + incoming[:, self.variables] - R
            if known_zero is not None:
                Q = torch.where(known_zero[self.variables].unsqueeze(0), self.filler_llr, Q)
            values = torch.tanh(Q / 2)
            values = torch.cat((values, values.new_ones((batch, 1))), dim=1)
            factors = values[:, self.layout]
            ones = torch.ones_like(factors[..., :1])
            left = torch.cat((ones, factors[..., :-1].cumprod(-1)), dim=-1)
            right = torch.cat((factors[..., 1:].flip([-1]).cumprod(-1).flip([-1]), ones), dim=-1)
            messages = 2 * torch.atanh((left * right).clamp(-limit, limit))
            R = messages[:, self.checks, self.slots]
            incoming = torch.zeros_like(channel).scatter_add_(1, index, R)
            if iteration in iterations:
                posterior = channel + incoming
                if known_zero is not None:
                    posterior[:, known_zero] = self.filler_llr
                outputs[iteration] = posterior
        return outputs


def RecoverLLR(transmitted_llr, tx_indices, mother_bits, filler_indices, filler_llr=20.0):
    """Undo bit selection and assign shortened/punctured priors.

    Input:
        transmitted_llr (tensor): (batch,E) LLRs, positive for bit zero.
        tx_indices: E selected full-graph indices; repeats are allowed.
        mother_bits (int): Number of variables in the full lifted graph.
        filler_indices: Known-zero systematic positions in that graph.
        filler_llr (float): Finite positive prior used for known-zero filler bits.
    Returns:
        tuple: (mother_llr, known_zero_mask). Repetitions add LLRs,
        punctured/unselected variables receive zero, fillers get +filler_llr.
    """
    if not np.isfinite(filler_llr) or filler_llr <= 0:
        raise ValueError("Filler prior must be finite and positive")
    device = transmitted_llr.device
    tx = torch.as_tensor(tx_indices, dtype=torch.long, device=device)
    filler = torch.as_tensor(filler_indices, dtype=torch.long, device=device)
    if len(tx) != transmitted_llr.shape[1] or (tx < 0).any() or (tx >= mother_bits).any():
        raise ValueError("Invalid rate-match indices")
    if (filler < 0).any() or (filler >= mother_bits).any() or torch.isin(tx, filler).any():
        raise ValueError("Filler indices overlap transmitted bits or exceed graph")
    result = transmitted_llr.new_zeros((len(transmitted_llr), mother_bits))
    result.scatter_add_(1, tx.unsqueeze(0).expand(len(result), -1), transmitted_llr)
    known = torch.zeros(mother_bits, dtype=torch.bool, device=device)
    known[filler] = True
    result[:, known] = filler_llr
    return result, known
