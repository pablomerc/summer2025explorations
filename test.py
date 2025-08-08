"""
Partial Information Decomposition (PID) for two sources and one target.

This script computes, for each pair of discrete (or discretized) features X1, X2 
and a discrete target Y, the following PID components:
  - Redundancy:    I_min(X1, X2; Y)
  - Unique(X1):    U1 = I(X1; Y) – Redundancy
  - Unique(X2):    U2 = I(X2; Y) – Redundancy
  - Synergy:       S = I({X1, X2}; Y) – (Redundancy + U1 + U2)

It uses empirical frequencies to estimate probabilities. If your features or target 
are continuous, you must bin/discretize them before calling `pid_two_features`. 
"""

import numpy as np
from collections import Counter


def _estimate_joint_counts(arrays):
    """
    Given a list of 1D arrays [A, B, C, ...] of equal length N, 
    return a Counter keyed by tuples (a, b, c, ...) counting joint occurrences.
    """
    N = len(arrays[0])
    assert all(len(a) == N for a in arrays), "All arrays must have the same length"
    joint_counter = Counter()
    for i in range(N):
        key = tuple(arr[i] for arr in arrays)
        joint_counter[key] += 1
    return joint_counter


def _counts_to_probs(counter, total):
    """
    Convert a Counter of counts to a dict of probabilities (value / total).
    """
    return {k: v / total for k, v in counter.items()}


def _marginalize(joint_counter, idx_keep):
    """
    Given a multivariate joint_counter (Counter over tuples),
    marginalize out all indices except those in idx_keep.
    idx_keep: tuple of indices to keep, e.g. (0,2) means keep positions 0 and 2.
    Returns a Counter over tuples restricted to idx_keep.
    """
    marg_counter = Counter()
    for tup, cnt in joint_counter.items():
        key = tuple(tup[i] for i in idx_keep)
        marg_counter[key] += cnt
    return marg_counter


def _pointwise_mi_source_target(joint_xy, joint_y, joint_x, eps=1e-12):
    """
    Compute I(X; Y = y) for each y:
      I(X; Y=y) = sum_{x} p(x|y) * log₂( p(y|x) / p(y) )

    Arguments:
    - joint_xy: dict mapping (x, y) -> p(x, y)
    - joint_y:  dict mapping y -> p(y)
    - joint_x:  dict mapping x -> p(x)

    Returns:
    - I_y: dict mapping y -> I(X; Y=y)
    """
    I_y = {}
    for y, p_y in joint_y.items():
        if p_y <= 0:
            I_y[y] = 0.0
            continue

        sum_val = 0.0
        # For each x such that p(x,y) > 0
        for (x_val, y_val), p_xy in joint_xy.items():
            if y_val != y or p_xy <= 0:
                continue
            # p(x|y) = p(x,y)/p(y)
            p_x_given_y = p_xy / p_y
            # p(y|x) = p(x,y) / p(x)
            p_x = joint_x.get(x_val, 0.0)
            if p_x <= 0:
                continue
            p_y_given_x = p_xy / p_x
            ratio = p_y_given_x / (p_y + eps)
            sum_val += p_x_given_y * np.log2(ratio + eps)
        I_y[y] = sum_val

    return I_y


def mutual_information(joint_xy, joint_x, joint_y, eps=1e-12):
    """
    Compute I(X; Y) = sum_{x,y} p(x,y) * log₂( p(x,y) / (p(x) p(y)) ).

    Arguments:
    - joint_xy: dict mapping (x, y) -> p(x, y)
    - joint_x:  dict mapping x -> p(x)
    - joint_y:  dict mapping y -> p(y)

    Returns:
    - mi: float, the mutual information I(X; Y)
    """
    mi = 0.0
    for (x_val, y_val), p_xy in joint_xy.items():
        if p_xy <= 0:
            continue
        p_x = joint_x.get(x_val, 0.0)
        p_y = joint_y.get(y_val, 0.0)
        if p_x <= 0 or p_y <= 0:
            continue
        mi += p_xy * np.log2(p_xy / (p_x * p_y) + eps)
    return mi


def pid_two_features(X1, X2, Y, normalize=False):
    """
    Compute Partial Information Decomposition for two discrete (or discretized) sources X1, X2
    and one discrete target Y. Returns a dict with keys:
      'I_X1_Y', 'I_X2_Y', 'I_X1X2_Y',
      'Redundancy', 'Unique_X1', 'Unique_X2', 'Synergy'
    (and if normalize=True, also the '_norm' versions).

    Arguments:
    - X1, X2, Y: 1D numpy arrays (or lists) of the same length. They must be discrete (integers or hashable).
                  If continuous, discretize/bin them before calling.
    - normalize:  If True, also returns normalized versions of each term divided by total entropy H(Y).

    Returns:
    - results: dict as described above.
    """
    X1 = np.asarray(X1)
    X2 = np.asarray(X2)
    Y  = np.asarray(Y)
    N = len(Y)
    assert len(X1) == N and len(X2) == N, "All inputs must have the same length."

    # 1) Estimate joint counts p(x1, x2, y)
    counter_x1x2y = _estimate_joint_counts([X1, X2, Y])
    p_x1x2y      = _counts_to_probs(counter_x1x2y, N)

    # 2) Marginals via summing out indices:
    #    - (x1, y): keep indices (0, 2)
    #    - (x2, y): keep indices (1, 2)
    #    - (x1, x2): keep (0, 1)
    #    - (x1): keep (0) from (x1, x2)
    #    - (x2): keep (1) from (x1, x2)
    #    - (y): keep (1) from (x1, y)

    counter_x1y   = _marginalize(counter_x1x2y, idx_keep=(0, 2))
    counter_x2y   = _marginalize(counter_x1x2y, idx_keep=(1, 2))
    counter_x1x2  = _marginalize(counter_x1x2y, idx_keep=(0, 1))
    counter_x1    = _marginalize(counter_x1x2, idx_keep=(0,))
    counter_x2    = _marginalize(counter_x1x2, idx_keep=(1,))
    counter_y     = _marginalize(counter_x1y,   idx_keep=(1,))

    p_x1y   = _counts_to_probs(counter_x1y,   N)
    p_x2y   = _counts_to_probs(counter_x2y,   N)
    p_x1x2  = _counts_to_probs(counter_x1x2,  N)
    p_x1    = _counts_to_probs(counter_x1,    N)
    p_x2    = _counts_to_probs(counter_x2,    N)
    p_y     = _counts_to_probs(counter_y,     N)

    # 3) Compute pairwise mutual informations:
    #    I(X1; Y) and I(X2; Y)
    mi_x1_y = mutual_information(p_x1y, p_x1, p_y)
    mi_x2_y = mutual_information(p_x2y, p_x2, p_y)

    # 4) Compute I({X1, X2}; Y).
    #    We need joint distribution keyed as ((x1,x2), y) instead of (x1, x2, y).
    p_xpair_y = {}
    for (x1_val, x2_val, y_val), p_val in p_x1x2y.items():
        p_xpair_y[((x1_val, x2_val), y_val)] = p_val

    # Now joint_x for the “pair” is p_x1x2, whose keys are (x1, x2).
    # joint_y is p_y as before. So:
    mi_x1x2_y = mutual_information(p_xpair_y, p_x1x2, p_y)

    # 5) For redundancy we need pointwise I(Xi; Y = y).
    I_x1_at_y = _pointwise_mi_source_target(p_x1y, p_y, p_x1)
    I_x2_at_y = _pointwise_mi_source_target(p_x2y, p_y, p_x2)

    # 6) Redundancy (Williams–Beer I_min):
    #    R = ∑_y p(y) * min { I(X1; Y = y), I(X2; Y = y) }
    redundancy = 0.0
    for y_val, p_y_val in p_y.items():
        I1 = I_x1_at_y.get(y_val, 0.0)
        I2 = I_x2_at_y.get(y_val, 0.0)
        redundancy += p_y_val * min(I1, I2)

    # 7) Unique informations
    unique_x1 = mi_x1_y - redundancy
    unique_x2 = mi_x2_y - redundancy

    # 8) Synergy
    synergy = mi_x1x2_y - (redundancy + unique_x1 + unique_x2)

    results = {
        'I_X1_Y':      mi_x1_y,
        'I_X2_Y':      mi_x2_y,
        'I_X1X2_Y':    mi_x1x2_y,
        'Redundancy':  redundancy,
        'Unique_X1':   unique_x1,
        'Unique_X2':   unique_x2,
        'Synergy':     synergy
    }

    if normalize:
        # Compute H(Y)
        H_Y = -sum(p * np.log2(p) for p in p_y.values() if p > 0)
        if H_Y > 0:
            for key in ['I_X1_Y', 'I_X2_Y', 'I_X1X2_Y',
                        'Redundancy', 'Unique_X1', 'Unique_X2', 'Synergy']:
                results[key + '_norm'] = results[key] / H_Y
        else:
            for key in ['I_X1_Y', 'I_X2_Y', 'I_X1X2_Y',
                        'Redundancy', 'Unique_X1', 'Unique_X2', 'Synergy']:
                results[key + '_norm'] = np.nan

    return results


# === Example Usage ===

if __name__ == "__main__":
    # Toy example with two binary features and a binary target.
    # Replace these with your real data arrays.
    X1 = np.array([0, 0, 1, 1, 0, 1, 0, 1])
    X2 = np.array([0, 1, 0, 1, 1, 0, 1, 0])
    Y  = np.array([0, 1, 1, 0, 1, 0, 1, 0])

    pid_res = pid_two_features(X1, X2, Y, normalize=True)
    print("PID Results (normalized by H(Y)):")
    for key, val in pid_res.items():
        print(f"  {key}: {val:.4f}")