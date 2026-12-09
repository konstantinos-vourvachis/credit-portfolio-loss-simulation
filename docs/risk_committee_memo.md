# Risk-committee memo: capital impact of a larger shared-shock exposure

Status: completed full run.

**Synthetic one-year portfolio experiment. Conclusions apply only to the stated assumptions; nothing here is calibrated to a real book.**

## Question and answer

How much capital would the internal loss model imply if borrowers became more exposed to a shared economic shock, with each borrower's default probability unchanged?

- Raising latent asset correlation (rho) from 0% to 15% raises **VaR99 by €20.42m**, from €17.10m to €37.52m (+119.4%; 1.33% to 2.93% of exposure).
- **Economic capital** (VaR99 − analytical EL) rises by the same €20.42m, from €9.49m to €29.91m (+215.2%; 0.74% to 2.33% of exposure). The euro changes are identical because expected loss is the same in both scenarios; the percentage differs only because the base is smaller.
- 95% Monte Carlo interval for the paired VaR99 change: **€20.13m to €20.70m** (percentage change +117.7% to +121.2%). This interval measures simulation noise under fixed assumptions. It does not cover model, parameter or portfolio uncertainty.
- 99% expected shortfall rises by €29.49m (+158.5%).

## Setup

- Portfolio: 2,000 synthetic borrowers in 7 internal grades, total exposure €1.28bn, exposure-weighted PD 1.35%, analytical expected loss €7.61m (0.59% of exposure). PD, EAD and LGD are identical in every correlation scenario.
- Model: one-factor Gaussian. Borrower i defaults when sqrt(rho)·Z + sqrt(1−rho)·ε_i < Φ⁻¹(PD_i). rho is the latent asset correlation, not the default correlation.
- Simulation: 500,000 trials per scenario in 200 independent batches of 2,500; common random numbers across scenarios; 2,000 paired bootstrap resamples. VaR99 = empirical 99th percentile (inverse empirical CDF); ES99 = mean of the worst 1% of loss mass with fractional boundary weight.

## Results for all four correlation scenarios (and the PD stress)

| Scenario | Mean loss | Analytical EL | Mean − EL | SE(mean) | VaR99 | ES99 | Economic capital | EC % of EAD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| rho = 0% | €7.60m | €7.61m | −€0.010m | €0.004m | €17.10m | €18.60m | €9.49m | 0.74% |
| rho = 5% | €7.60m | €7.61m | −€0.012m | €0.007m | €23.34m | €27.24m | €15.73m | 1.23% |
| rho = 15% | €7.60m | €7.61m | −€0.014m | €0.011m | €37.52m | €48.09m | €29.91m | 2.33% |
| rho = 30% | €7.60m | €7.61m | −€0.015m | €0.017m | €58.97m | €82.15m | €51.36m | 4.01% |
| PD ×1.5, rho = 15% | €11.40m | €11.41m | −€0.017m | €0.015m | €50.32m | €62.88m | €38.90m | 3.03% |

Mean-loss check: Simulated mean loss is within its 95% Monte Carlo interval of analytical EL in 4 of 5 scenarios (largest |z| = 2.45). With several scenarios checked at the 95% level, an occasional miss is expected by chance; the scenarios also share random numbers, so their z-scores are correlated.

![Loss exceedance curves](../results/full/figures/loss_exceedance.png)
![Economic capital](../results/full/figures/economic_capital.png)

## PD stress, kept separate from the correlation experiment

The correlation experiment above holds PDs fixed. The sensitivity below does the opposite: at rho = 15% it multiplies every PD by 1.5 (capped at 0.9999; 0 borrowers hit the cap) and leaves dependence unchanged.

| Measure | Base PD | PD ×1.5 | Change | % change | 95% MC interval of change |
|---|---:|---:|---:|---:|---:|
| Analytical expected loss | €7.61m | €11.41m | €3.80m | +50.0% | €3.80m to €3.80m |
| Simulated mean loss | €7.60m | €11.40m | €3.80m | +50.1% | €3.79m to €3.81m |
| VaR99 | €37.52m | €50.32m | €12.80m | +34.1% | €12.62m to €12.93m |
| ES99 | €48.09m | €62.88m | €14.80m | +30.8% | €14.66m to €14.94m |
| Economic capital (VaR99 - EL) | €29.91m | €38.90m | €8.99m | +30.1% | €8.81m to €9.13m |

Expected loss rises +50.0%, linear in PD by construction. VaR99 rises +34.1%, less than proportionally, and economic capital rises +30.1%, less than proportionally, because the expected-loss part is subtracted from VaR in this exercise's capital definition. The PD stress and the correlation change are different questions and should not be added together from this table.

![PD stress](../results/full/figures/pd_stress.png)

## Two assumptions that materially limit the decision

1. **LGD is fixed and independent of the shock.** Real recoveries typically fall in downturns, so loss given default is positively tied to the same factor that drives defaults. Holding LGD constant therefore most likely understates tail loss; this experiment does not estimate by how much, so the euro figures above should not be read as a downside estimate.
2. **One factor, one rho for every borrower.** Dependence is uniform across sectors, regions and grades. A real book has sector concentrations and heterogeneous factor loadings, so the same average correlation can give a very different tail. The experiment says what happens if the shared exposure rises uniformly, not which borrowers would carry it.

Also note: PDs are treated as known and fixed, the horizon is one year, and the portfolio is synthetic with 2,000 names, so single-name concentration in the tail reflects the synthetic exposure distribution.

## Reproducibility

Config `configs/full.toml` (sha256 `7ef0338a6462…`), simulation seed 20250101, bootstrap seed 424242, portfolio seed 20240601. Full metadata: `results/full/run_metadata.json`. Source for every number: the CSV and JSON files in `results/full/`.
