# credit-portfolio-loss-simulation

**Synthetic one-year portfolio experiment.** How much more capital does an internal loss model imply if borrowers become more exposed to a shared economic shock, while every borrower's default probability (PD) stays the same? Everything here uses a generated portfolio; the conclusions apply only to the stated assumptions.

## Result

The block below is generated from `results/full/*.csv|json` by `credit-loss-sim report`; do not edit it by hand. `credit-loss-sim verify` re-renders it and fails if it differs.

<!-- BEGIN HEADLINE -->
_Status: completed full run._

**Headline (full run, synthetic one-year portfolio experiment).** With borrower PDs fixed, raising latent asset correlation from 0% to 15% moves VaR99 from €17.10m to €37.52m: a change of €20.42m (+119.4%), 95% Monte Carlo interval €20.13m to €20.70m (paired batch bootstrap; simulation noise only). Economic capital (VaR99 − analytical EL) moves from €9.49m to €29.91m (+215.2%).

CV bullet: _Simulated 500,000 one-year scenarios per correlation level for a €1.28bn synthetic portfolio and estimated a €20.4m increase in 99th-percentile loss (95% Monte Carlo interval €20.1m to €20.7m; +119%) as asset correlation rose from 0% to 15% with borrower PDs held fixed._

| Scenario | Mean loss | Analytical EL | Mean − EL | SE(mean) | VaR99 | ES99 | Economic capital | EC % of EAD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| rho = 0% | €7.60m | €7.61m | −€0.010m | €0.004m | €17.10m | €18.60m | €9.49m | 0.74% |
| rho = 5% | €7.60m | €7.61m | −€0.012m | €0.007m | €23.34m | €27.24m | €15.73m | 1.23% |
| rho = 15% | €7.60m | €7.61m | −€0.014m | €0.011m | €37.52m | €48.09m | €29.91m | 2.33% |
| rho = 30% | €7.60m | €7.61m | −€0.015m | €0.017m | €58.97m | €82.15m | €51.36m | 4.01% |
| PD ×1.5, rho = 15% | €11.40m | €11.41m | −€0.017m | €0.015m | €50.32m | €62.88m | €38.90m | 3.03% |

Measured runtime of this run: 63.1 s on Linux-6.18.44-fc-v1422-x86_64-with-glibc2.39 (Python 3.11.18, numpy 2.4.6).
<!-- END HEADLINE -->

Committee memo: [`docs/risk_committee_memo.md`](docs/risk_committee_memo.md).

## Model

* **Portfolio** (`configs/portfolio.toml`, `src/credit_loss_sim/portfolio.py`): 2,000 borrowers, fixed seed, seven internal grades (1 best … 7 weakest) with exact grade counts. Borrower PD = grade PD × lognormal noise; EAD (EUR) lognormal; LGD Beta, mean 0.45. Expected loss = Σ PD × EAD × LGD. The same portfolio feeds the smoke and full runs.
* **Dependence** (`simulate.py`): one-factor Gaussian. Borrower *i* defaults when `sqrt(rho)·Z + sqrt(1−rho)·ε_i < Φ⁻¹(PD_i)`, with Z, ε_i independent standard normals. `rho` is the **latent asset correlation**: the correlation between borrowers' latent standardised asset values. It is *not* the correlation of default indicators, which is much smaller. Scenarios: rho = 0%, 5%, 15%, 30%. Portfolio, PD, EAD, LGD are identical across them (arrays are read-only and hashed before/after).
* **Common random numbers.** Each batch draws (Z, ε) once and every scenario reuses them, so differences between scenarios are paired trial by trial. Batches use independent child streams of one `SeedSequence`.
* **Tail measures** (`risk.py`). VaR99 = empirical 99th percentile, the inverse empirical CDF: `x_(ceil(0.99·N))`. ES99 = mean of the worst 1% of loss *mass*; when 1% of N is not an integer the boundary observation gets the fractional weight; ties are handled exactly because only sorted values matter. Tail-mass arithmetic is done in exact rationals. **Economic capital here = VaR99 − analytical expected loss.**
* **Uncertainty.** Paired percentile bootstrap over independent batches: each resample picks batch indices with replacement once and applies them to all scenarios, then pooled VaR/ES are recomputed. The 95% interval measures Monte Carlo noise under fixed assumptions, not model or parameter uncertainty.
* **PD stress** (separate from the correlation experiment): every PD × 1.5, capped at 0.9999, at rho = 15%; reported as separate effects on expected loss and tail loss.

## Commands

```bash
python3.11 -m venv .venv && . .venv/bin/activate      # pins were resolved and tested on Python 3.11
pip install -r requirements.txt && pip install --no-deps -e .

python -m pytest                                        # offline tests, ~2 s

# Smoke run: 20,000 trials/scenario, ~2 s. Pipeline check only; output is gitignored.
python -m credit_loss_sim run --config configs/smoke.toml --out results/smoke

# Full published run: 500,000 trials/scenario, 200 batches, 2,000 bootstrap resamples (~1 min on a laptop)
python -m credit_loss_sim run --config configs/full.toml --out results/full

# Memo, README block and CV bullet from the persisted full-run metrics, then verification
python -m credit_loss_sim report --results results/full
python -m credit_loss_sim verify --results results/full
```

`pip install -e .` also provides the `credit-loss-sim` command. Per-trial loss arrays are written to `artifacts/<run>/losses.npz` (gitignored). Without them `verify` still checks text against metrics but skips recomputing metrics from trials.

## Layout

| Path | Contents |
|---|---|
| `src/credit_loss_sim/` | generator, simulator, risk measures, bootstrap, analysis, plots, report, verify, CLI |
| `configs/` | `portfolio.toml`, `smoke.toml`, `full.toml` (seeds, trials, batch size, quantile level) |
| `results/full/` | `scenario_metrics.csv`, `primary_comparison.csv`, `pd_stress_comparison.csv`, `portfolio.csv`, `portfolio_summary_by_grade.csv`, `exceedance_curve.csv`, `headline_metrics.json`, `run_metadata.json`, `cv_bullet.txt`, `figures/` |
| `docs/risk_committee_memo.md` | concise memo (generated) |
| `tests/` | offline tests (hand-worked EL, zero loss, tied-sample VaR/ES, reproducibility, invariance, variance check, pipeline) |
| `.github/workflows/ci.yml` | tests, smoke run, `verify` on the committed results |

Tests use statistical tolerances of 5 standard errors with fixed seeds (deterministic, and ~1e-6 false-failure probability for a correct simulator); none gate on a single 95% interval.

## Limits that matter

1. **LGD is fixed** and independent of the shock. Real recoveries fall in downturns, so tail loss is understated by an unquantified amount.
2. **One factor, one rho for every borrower.** No sector or region structure, no heterogeneous loadings, so the model cannot say where the shared exposure concentrates.

Also: PDs are fixed and known, one-year horizon, synthetic data, 2,000 names.
