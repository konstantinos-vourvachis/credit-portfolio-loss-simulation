"""One-factor Gaussian default model, batched, with common random numbers (CRN).

Borrower i defaults when  sqrt(rho) Z + sqrt(1-rho) eps_i  <  Phi^-1(PD_i),
Z and eps_i independent N(0,1). rho is the latent *asset* correlation (pairwise
correlation of the latent standardised asset values); it is not a default
correlation. Every scenario in a batch consumes the SAME (Z, eps) draws, so
scenario differences are paired trial by trial.
"""
from __future__ import annotations

from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

from .portfolio import Portfolio

_ND = NormalDist()


@dataclass(frozen=True)
class Scenario:
    name: str
    rho: float
    pd: np.ndarray            # PDs used by this scenario (shared array for fixed-PD scenarios)
    threshold: np.ndarray     # Phi^-1(pd)


def thresholds(pd: np.ndarray) -> np.ndarray:
    t = np.array([_ND.inv_cdf(float(p)) for p in pd])
    t.setflags(write=False)
    return t


def make_scenario(name: str, rho: float, pd: np.ndarray) -> Scenario:
    return Scenario(name, rho, pd, thresholds(pd))


def stressed_pd(pd: np.ndarray, factor: float, cap: float) -> np.ndarray:
    out = np.minimum(pd * factor, cap)
    out.setflags(write=False)
    return out


def simulate_batch(z: np.ndarray, eps: np.ndarray, loss_given_default: np.ndarray,
                   scenarios: list[Scenario]) -> dict[str, np.ndarray]:
    """Portfolio loss per trial for each scenario, given shared draws."""
    out = {}
    buf = np.empty_like(eps)
    for s in scenarios:
        np.multiply(eps, np.sqrt(1.0 - s.rho), out=buf)
        buf += np.sqrt(s.rho) * z[:, None]
        defaults = buf < s.threshold[None, :]
        out[s.name] = defaults.astype(np.float64) @ loss_given_default
    return out


def run_simulation(p: Portfolio, scenarios: list[Scenario], seed: int, n_batches: int,
                   batch_size: int) -> dict[str, np.ndarray]:
    """Returns {scenario: array (n_batches, batch_size)} of portfolio losses (EUR).

    Batch b uses an independent child stream of SeedSequence(seed), so batches are
    statistically independent and the result does not depend on execution order.
    """
    lgd_eur = p.loss_given_default
    children = np.random.SeedSequence(seed).spawn(n_batches)
    res = {s.name: np.empty((n_batches, batch_size)) for s in scenarios}
    for b, child in enumerate(children):
        rng = np.random.default_rng(child)
        z = rng.standard_normal(batch_size)
        eps = rng.standard_normal((batch_size, p.n))
        for name, arr in simulate_batch(z, eps, lgd_eur, scenarios).items():
            res[name][b] = arr
    return res
