"""Paired bootstrap over independent batches.

Each resample draws batch indices with replacement ONCE and applies them to every
scenario, so trial pairing (common random numbers) is preserved. Pooled VaR / ES
are recomputed on the resampled pooled losses. The resulting interval measures
Monte Carlo (simulation) noise only, conditional on the fixed portfolio and model
assumptions; it says nothing about model or parameter uncertainty.
"""
from __future__ import annotations

import numpy as np

from .risk import var_es


def bootstrap_tail_stats(losses: dict[str, np.ndarray], el: dict[str, float], level: str,
                         n_boot: int, seed: int) -> dict[str, dict[str, np.ndarray]]:
    """Per scenario arrays (n_boot,) of var, es, ec, mean from paired resamples."""
    names = list(losses)
    n_batches = next(iter(losses.values())).shape[0]
    rng = np.random.default_rng(seed)
    out = {n: {k: np.empty(n_boot) for k in ("var", "es", "ec", "mean")} for n in names}
    for r in range(n_boot):
        idx = rng.integers(0, n_batches, n_batches)   # shared across scenarios
        for n in names:
            pooled = losses[n][idx].ravel()
            t = var_es(pooled, level)
            out[n]["var"][r] = t.var
            out[n]["es"][r] = t.es
            out[n]["ec"][r] = t.var - el[n]
            out[n]["mean"][r] = pooled.mean()
    return out


def percentile_ci(x: np.ndarray, conf: float = 0.95) -> tuple[float, float]:
    lo, hi = np.nanpercentile(x, [100 * (1 - conf) / 2, 100 * (1 + conf) / 2])
    return float(lo), float(hi)
