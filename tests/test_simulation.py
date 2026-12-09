import numpy as np
import pytest

from credit_loss_sim.portfolio import expected_loss, generate_portfolio
from credit_loss_sim.config import load_run_config
from credit_loss_sim.simulate import make_scenario, run_simulation, stressed_pd

RHOS = (0.0, 0.05, 0.15, 0.30)


def _scenarios(p):
    return [make_scenario(f"rho{r}", r, p.pd) for r in RHOS]


def test_seed_reproducibility(small_portfolio):
    sc = _scenarios(small_portfolio)
    a = run_simulation(small_portfolio, sc, seed=5, n_batches=4, batch_size=500)
    b = run_simulation(small_portfolio, sc, seed=5, n_batches=4, batch_size=500)
    c = run_simulation(small_portfolio, sc, seed=6, n_batches=4, batch_size=500)
    for k in a:
        assert np.array_equal(a[k], b[k])
    assert not np.array_equal(a["rho0.15"], c["rho0.15"])


def test_portfolio_generation_reproducible_and_valid():
    cfg = load_run_config("configs/smoke.toml").portfolio
    p1, p2 = generate_portfolio(cfg), generate_portfolio(cfg)
    assert p1.sha256() == p2.sha256()
    assert p1.n >= 1000
    cfg2 = dict(cfg, seed=cfg["seed"] + 1)
    assert generate_portfolio(cfg2).sha256() != p1.sha256()
    assert set(np.unique(p1.grade)) == {g["grade"] for g in cfg["grades"]}


def test_smoke_and_full_share_the_same_portfolio():
    a = generate_portfolio(load_run_config("configs/smoke.toml").portfolio)
    b = generate_portfolio(load_run_config("configs/full.toml").portfolio)
    assert a.sha256() == b.sha256()


def test_portfolio_invariant_across_correlation_scenarios(small_portfolio):
    p = small_portfolio
    before = p.sha256()
    sc = _scenarios(p)
    # all fixed-PD scenarios use identical thresholds / PDs
    for s in sc[1:]:
        assert np.array_equal(s.threshold, sc[0].threshold)
        assert s.pd is p.pd
    run_simulation(p, sc, seed=1, n_batches=2, batch_size=100)
    assert p.sha256() == before
    with pytest.raises(ValueError):
        p.pd[0] = 0.5                      # arrays are read-only


def test_common_random_numbers_pairing(small_portfolio):
    """Scenario results don't depend on which other scenarios are run; rho=0 vs rho>0 are paired."""
    p = small_portfolio
    full = run_simulation(p, _scenarios(p), seed=3, n_batches=3, batch_size=400)
    alone = run_simulation(p, [make_scenario("rho0.15", 0.15, p.pd)], seed=3, n_batches=3, batch_size=400)
    assert np.array_equal(full["rho0.15"], alone["rho0.15"])


def test_pd_stress_capped_below_one():
    pd = np.array([0.4, 0.9, 0.01])
    s = stressed_pd(pd, 1.5, 0.9999)
    assert np.allclose(s, [0.6, 0.9999, 0.015])
    assert np.all(s < 1)


def _se_var(x):
    """SE of the sample variance from the data's own 4th central moment."""
    n = x.size
    m2 = x.var()
    m4 = np.mean((x - x.mean()) ** 4)
    return np.sqrt((m4 - m2**2) / n)


def test_independent_default_variance_matches_analytic(mid_portfolio):
    """rho=0: Var(L) = sum (EAD*LGD)^2 PD (1-PD). Tolerance: 5 standard errors of the
    sample variance (SE estimated from the sample 4th moment). With a fixed seed this is
    deterministic; a correct simulator exceeds 5 SE with probability ~1e-6."""
    p = mid_portfolio
    res = run_simulation(p, [make_scenario("r0", 0.0, p.pd)], seed=11, n_batches=100, batch_size=1000)
    x = res["r0"].ravel()
    analytic = float(np.sum((p.ead * p.lgd) ** 2 * p.pd * (1 - p.pd)))
    assert abs(x.var(ddof=1) - analytic) < 5 * _se_var(x)


def test_mean_loss_matches_expected_loss_all_rhos(mid_portfolio):
    """Mean loss equals analytic EL for every rho (dependence does not move the mean).
    Tolerance 5 standard errors of the mean (deterministic with fixed seed)."""
    p = mid_portfolio
    sc = _scenarios(p)
    res = run_simulation(p, sc, seed=12, n_batches=100, batch_size=1000)
    el = expected_loss(p.pd, p.ead, p.lgd)
    for s in sc:
        x = res[s.name].ravel()
        se = x.std(ddof=1) / np.sqrt(x.size)
        assert abs(x.mean() - el) < 5 * se, s.name


def test_correlation_fattens_tail_not_mean(mid_portfolio):
    p = mid_portfolio
    sc = _scenarios(p)
    res = run_simulation(p, sc, seed=13, n_batches=100, batch_size=1000)
    sd = [res[s.name].std() for s in sc]
    assert sd == sorted(sd)
