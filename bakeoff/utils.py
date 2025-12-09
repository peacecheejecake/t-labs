import numpy as np
import pandas as pd
from typing import Iterator, Tuple

def p_hit(u: float, v: float, mu: float, sigma: float) -> float:
    eps = 1e-12
    if abs(mu) < eps:
        return v / (u + v)
    k1 = 2.0 * mu * v / (sigma ** 2 + eps)
    k2 = -2.0 * mu * u / (sigma ** 2 + eps)
    num = np.exp(k1) - 1.0
    den = np.exp(k1) - np.exp(k2)
    if abs(den) < 1e-12:
        return float(v / (u + v))
    p = num / den
    return float(max(0.0, min(1.0, p)))

def breakeven_p(u: float, v: float, c: float) -> float:
    return (v + c) / (u + v)

def purged_walk_forward_splits(n: int, n_splits: int, embargo: int):
    fold = n // (n_splits + 1)
    for i in range(n_splits):
        train_end = fold * (i + 1)
        test_start = train_end + embargo
        test_end = fold * (i + 2)
        train_idx = np.arange(0, train_end)
        test_idx = np.arange(test_start, min(test_end, n))
        if len(test_idx) == 0:
            continue
        yield train_idx, test_idx
