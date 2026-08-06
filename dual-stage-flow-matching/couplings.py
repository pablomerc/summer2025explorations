"""Couplings: how (x0, x1) pairs are formed for the flow-matching loss.

  independent - x0 drawn independently of x1.
  ot          - minibatch exact optimal transport on pairwise L2 cost
                (POT's emd; equivalent to torchcfm's
                ExactOptimalTransportConditionalFlowMatcher with sigma=0).
  phase       - physically paired: x0 built from x1's Fourier phases +
                surrogate amplitudes (see surrogate.SurrogateSampler.phase_paired).
                Exact coupling; no OT needed. Train-time only.
"""

import numpy as np
import ot as pot
import torch


def ot_reassign(x0, x1):
    """Exact minibatch OT: permute x0 so pairs (x0[p], x1) minimize sum L2^2.

    Solves the discrete OT problem between the two uniform empirical measures;
    for equal-size uniform marginals the optimal plan is a permutation.
    """
    b = x0.shape[0]
    with torch.no_grad():
        cost = torch.cdist(x0.reshape(b, -1).float(), x1.reshape(b, -1).float()) ** 2
        cost_np = (cost / cost.max().clamp_min(1e-12)).cpu().numpy().astype(np.float64)
    a = np.full(b, 1.0 / b)
    plan = pot.emd(a, a, cost_np)  # (b, b) doubly-stochastic; permutation here
    src = plan.argmax(axis=0)      # x1[j] <- x0[src[j]]
    return x0[torch.as_tensor(src, device=x0.device)]


def make_pairs(coupling, sampler, x1, generator=None):
    """Return (x0, x1) for a batch of targets x1 under the given coupling."""
    b, n = x1.shape[0], x1.shape[-1]
    if coupling == "phase":
        x0 = sampler.phase_paired(x1, generator)
    else:
        x0 = sampler.sample(b, n, generator)
        if coupling == "ot":
            x0 = ot_reassign(x0, x1)
    return x0, x1
