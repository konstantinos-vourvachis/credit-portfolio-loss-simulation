"""Tail risk measures with explicit quantile / tie / fractional-mass conventions.

Convention (N simulated losses, level a, e.g. 0.99), x_(1) <= ... <= x_(N):
  * Tail mass in trial units:  m = N (1 - a).   whole = floor(m), frac = m - whole.
  * VaR_a = x_(k) with k = ceil(N a) = N - whole  (inverse empirical CDF; the
    smallest loss whose empirical CDF is >= a). Equals numpy method="inverted_cdf".
  * ES_a  = average loss over the worst (1 - a) of probability mass, i.e.
        [ sum of the top `whole` order statistics + frac * x_(N - whole) ] / m.
    The boundary observation x_(N-whole) is VaR itself and enters with the
    fractional weight `frac`. Ties are harmless: only sorted values matter,
    so tied observations straddling the boundary are split by exact mass.
All arithmetic on N*(1-a) uses exact rationals to avoid float floor errors.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np


@dataclass(frozen=True)
class TailMetrics:
    var: float
    es: float


def _tail_split(n: int, level: str | Fraction) -> tuple[int, Fraction, Fraction]:
    a = Fraction(str(level)) if not isinstance(level, Fraction) else level
    if not 0 < a < 1:
        raise ValueError("level must be in (0, 1)")
    m = n * (1 - a)
    whole = math.floor(m)
    return whole, m - whole, m


def var_es(losses, level: str | Fraction = "0.99") -> TailMetrics:
    x = np.asarray(losses, dtype=np.float64).ravel()
    n = x.size
    if n == 0:
        raise ValueError("empty loss sample")
    whole, frac, m = _tail_split(n, level)
    k = n - whole                       # 1-based index of VaR order statistic
    part = np.partition(x, k - 1)       # position k-1 holds x_(k); the rest above is >= it
    var = float(part[k - 1])
    top_sum = float(part[k:].sum())
    es = (top_sum + float(frac) * var) / float(m)
    return TailMetrics(var=var, es=es)


def pct_change(new: float, base: float, min_denominator: float = 1e-9) -> float:
    """(new - base) / base, or NaN when |base| is below the guard."""
    if abs(base) < min_denominator:
        return float("nan")
    return (new - base) / base
