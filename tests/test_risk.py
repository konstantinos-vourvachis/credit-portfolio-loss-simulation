import math

import numpy as np

from credit_loss_sim.portfolio import expected_loss
from credit_loss_sim.risk import pct_change, var_es


def test_expected_loss_hand_worked(small_portfolio):
    # 0.01*100000*0.4 + 0.02*200000*0.5 + 0.05*50000*1.0 + 0.10*400000*0.25
    # = 400 + 2000 + 2500 + 10000 = 14900
    p = small_portfolio
    assert expected_loss(p.pd, p.ead, p.lgd) == 14_900.0


def test_zero_loss_behaviour(small_portfolio):
    p = small_portfolio
    assert expected_loss(p.pd, p.ead, np.zeros(4)) == 0.0
    assert expected_loss(p.pd, np.zeros(4), p.lgd) == 0.0
    t = var_es(np.zeros(1000), "0.99")
    assert t.var == 0.0 and t.es == 0.0
    assert math.isnan(pct_change(5.0, 0.0))          # denominator guard
    assert math.isnan(pct_change(5.0, 1e-12))
    assert pct_change(150.0, 100.0) == 0.5


def test_var_es_tied_sample_fractional_boundary():
    # N=25, level 0.90 -> tail mass m=2.5 trials: whole=2, frac=0.5, k=ceil(22.5)=23.
    # sorted: 20 zeros, then 10 10 10 20 30  (x_(21..25)); x_(23)=10 is a TIED value.
    x = np.array([0.0] * 20 + [10.0, 10.0, 10.0, 20.0, 30.0])
    rng = np.random.default_rng(0)
    rng.shuffle(x)
    t = var_es(x, "0.90")
    assert t.var == 10.0
    # ES = (30 + 20 + 0.5 * x_(23)=10) / 2.5 = 55 / 2.5 = 22
    assert t.es == 22.0
    # agrees with numpy's inverse-CDF quantile convention
    assert t.var == np.quantile(x, 0.90, method="inverted_cdf")


def test_var_es_integer_tail_mass_and_all_tied_tail():
    # N=100, level 0.95 -> exactly 5 trials of tail mass, no fractional part.
    x = np.arange(1.0, 101.0)
    t = var_es(x, "0.95")
    assert t.var == 95.0
    assert t.es == np.mean([96, 97, 98, 99, 100])
    # all observations tied -> VaR = ES = the tied value
    t = var_es(np.full(37, 3.5), "0.99")
    assert t.var == 3.5 and t.es == 3.5


def test_var_es_tail_smaller_than_one_trial():
    # N=10, level 0.95 -> m=0.5 < 1: tail mass sits entirely inside the largest loss.
    t = var_es(np.arange(10.0), "0.95")
    assert t.var == 9.0 and t.es == 9.0


def test_exact_boundary_not_float_fooled():
    # 0.99 * 500000 is not exactly representable in float; exact rational must still give k=495000.
    x = np.arange(1.0, 500_001.0)
    t = var_es(x, "0.99")
    assert t.var == 495_000.0
    assert t.es == np.mean(np.arange(495_001.0, 500_001.0))
    assert t.es >= t.var
