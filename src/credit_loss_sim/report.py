"""Render the risk-committee memo, README headline block and CV bullet from persisted results.

Every number in the generated text is read from the persisted CSV/JSON files in the
results directory, never recomputed here, so text and metrics cannot drift apart.
`verify.py` re-renders and compares byte for byte.
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

BEGIN, END = "<!-- BEGIN HEADLINE -->", "<!-- END HEADLINE -->"


def _load_csv(path: Path) -> list[dict]:
    rows = []
    for r in csv.DictReader(open(path)):
        row = {}
        for k, v in r.items():
            try:
                row[k] = float(v)
            except ValueError:
                row[k] = {"True": True, "False": False}.get(v, v)
        rows.append(row)
    return rows


def m(x: float, d: int = 2) -> str:
    sign = "−" if round(x / 1e6, d) < 0 else ""
    return f"{sign}€{abs(x) / 1e6:,.{d}f}m"


def bn(x: float) -> str:
    return f"€{x / 1e9:,.2f}bn" if abs(x) >= 1e9 else m(x)


def pc(x: float, d: int = 2) -> str:
    return f"{x * 100:,.{d}f}%"


def spc(x: float, d: int = 1) -> str:
    return f"{x * 100:+,.{d}f}%"


def load(results: Path) -> dict:
    return {
        "meta": json.loads((results / "run_metadata.json").read_text()),
        "head": json.loads((results / "headline_metrics.json").read_text()),
        "scen": _load_csv(results / "scenario_metrics.csv"),
        "prim": _load_csv(results / "primary_comparison.csv"),
        "pdc": _load_csv(results / "pd_stress_comparison.csv"),
        "grades": _load_csv(results / "portfolio_summary_by_grade.csv"),
    }


def cv_bullet(h: dict) -> str:
    return (f"Simulated {h['n_trials_per_scenario']:,} one-year scenarios per correlation level for a "
            f"{bn(h['total_exposure_eur'])} synthetic portfolio and estimated a {m(h['var99_change_eur'], 1)} "
            f"increase in 99th-percentile loss (95% Monte Carlo interval {m(h['var99_change_ci95_lo_eur'], 1)} to "
            f"{m(h['var99_change_ci95_hi_eur'], 1)}; {spc(h['var99_change_pct'], 0)}) as asset correlation rose "
            f"from {h['rho_base']:.0%} to {h['rho_comparison']:.0%} with borrower PDs held fixed.")


def _status(h: dict) -> str:
    if h["run"] == "full":
        return "Status: completed full run."
    return (f"**Status: {h['run'].upper()} RUN. Pipeline check with only {h['n_trials_per_scenario']:,} "
            "trials per scenario. Do not quote or decide on these numbers.**")


def scenario_table_md(d: dict) -> str:
    lines = ["| Scenario | Mean loss | Analytical EL | Mean − EL | SE(mean) | VaR99 | ES99 | Economic capital | EC % of EAD |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in d["scen"]:
        name = (f"rho = {r['rho']:.0%}" if r["pd_scale"] == 1.0
                else f"PD ×{r['pd_scale']:g}, rho = {r['rho']:.0%}")
        lines.append(f"| {name} | {m(r['mean_loss_eur'])} | {m(r['analytical_el_eur'])} | "
                     f"{m(r['mean_minus_el_eur'], 3)} | {m(r['se_mean_eur'], 3)} | {m(r['var99_eur'])} | "
                     f"{m(r['es99_eur'])} | {m(r['ec_eur'])} | {pc(r['ec_pct_exposure'])} |")
    return "\n".join(lines)


def headline_block(d: dict) -> str:
    h, meta = d["head"], d["meta"]
    rt = meta["runtime_seconds"]["total"]
    return "\n".join([
        BEGIN,
        f"_{_status(h)}_",
        "",
        f"**Headline ({h['run']} run, synthetic one-year portfolio experiment).** With borrower PDs fixed, raising "
        f"latent asset correlation from {h['rho_base']:.0%} to {h['rho_comparison']:.0%} moves VaR99 from "
        f"{m(h['var99_base_eur'])} to {m(h['var99_comparison_eur'])}: a change of {m(h['var99_change_eur'])} "
        f"({spc(h['var99_change_pct'])}), 95% Monte Carlo interval {m(h['var99_change_ci95_lo_eur'])} to "
        f"{m(h['var99_change_ci95_hi_eur'])} (paired batch bootstrap; simulation noise only). Economic capital "
        f"(VaR99 − analytical EL) moves from {m(h['ec_base_eur'])} to {m(h['ec_comparison_eur'])} "
        f"({spc(h['ec_change_pct'])}).",
        "",
        f"CV bullet: _{cv_bullet(h)}_",
        "",
        scenario_table_md(d),
        "",
        f"Measured runtime of this run: {rt:,.1f} s on {meta['platform']} "
        f"(Python {meta['package_versions']['python']}, numpy {meta['package_versions']['numpy']}).",
        END,
    ])


def _consistency_sentence(d: dict) -> str:
    fixed = d["scen"]
    inside = sum(1 for r in fixed if r["el_within_mean_ci95"])
    zmax = max(abs(r["z_mean_vs_el"]) for r in fixed)
    base = (f"Simulated mean loss is within its 95% Monte Carlo interval of analytical EL in {inside} of "
            f"{len(fixed)} scenarios (largest |z| = {zmax:.2f}).")
    if inside < len(fixed):
        base += (" With several scenarios checked at the 95% level, an occasional miss is expected by "
                 "chance; the scenarios also share random numbers, so their z-scores are correlated.")
    return base


def _by(rows, key, val):
    return next(r for r in rows if r[key] == val)


def memo(d: dict) -> str:
    h, meta = d["head"], d["meta"]
    tot = _by(d["grades"], "grade", "TOTAL")
    pdc = {r["metric"]: r for r in d["pdc"]}
    pe = _by(d["prim"], "metric", "Economic capital (VaR99 - EL)")
    pes = _by(d["prim"], "metric", "ES99")
    sc = d["scen"]
    s0 = next(r for r in sc if r["rho"] == h["rho_base"] and r["pd_scale"] == 1.0)
    s15 = next(r for r in sc if r["rho"] == h["rho_comparison"] and r["pd_scale"] == 1.0)
    el_p, var_p, ec_p, es_p = (pdc["Analytical expected loss"], pdc["VaR99"],
                               pdc["Economic capital (VaR99 - EL)"], pdc["ES99"])
    tail_vs_el = "less than" if var_p["pct_change"] < el_p["pct_change"] else "more than"
    ec_vs_el = "less than" if ec_p["pct_change"] < el_p["pct_change"] else "more than"
    return f"""# Risk-committee memo: capital impact of a larger shared-shock exposure

{_status(h)}

**Synthetic one-year portfolio experiment. Conclusions apply only to the stated assumptions; nothing here is calibrated to a real book.**

## Question and answer

How much capital would the internal loss model imply if borrowers became more exposed to a shared economic shock, with each borrower's default probability unchanged?

- Raising latent asset correlation (rho) from {h['rho_base']:.0%} to {h['rho_comparison']:.0%} raises **VaR99 by {m(h['var99_change_eur'])}**, from {m(h['var99_base_eur'])} to {m(h['var99_comparison_eur'])} ({spc(h['var99_change_pct'])}; {pc(s0['var99_pct_exposure'])} to {pc(s15['var99_pct_exposure'])} of exposure).
- **Economic capital** (VaR99 − analytical EL) rises by the same {m(h['ec_change_eur'])}, from {m(h['ec_base_eur'])} to {m(h['ec_comparison_eur'])} ({spc(h['ec_change_pct'])}; {pc(s0['ec_pct_exposure'])} to {pc(s15['ec_pct_exposure'])} of exposure). The euro changes are identical because expected loss is the same in both scenarios; the percentage differs only because the base is smaller.
- 95% Monte Carlo interval for the paired VaR99 change: **{m(h['var99_change_ci95_lo_eur'])} to {m(h['var99_change_ci95_hi_eur'])}** (percentage change {spc(h['var99_change_pct_ci95_lo'])} to {spc(h['var99_change_pct_ci95_hi'])}). This interval measures simulation noise under fixed assumptions. It does not cover model, parameter or portfolio uncertainty.
- 99% expected shortfall rises by {m(pes['abs_change_eur'])} ({spc(pes['pct_change'])}).

## Setup

- Portfolio: {int(tot['borrowers']):,} synthetic borrowers in 7 internal grades, total exposure {bn(tot['total_ead_eur'])}, exposure-weighted PD {pc(tot['ew_pd'])}, analytical expected loss {m(tot['expected_loss_eur'])} ({pc(tot['el_pct_of_ead'])} of exposure). PD, EAD and LGD are identical in every correlation scenario.
- Model: one-factor Gaussian. Borrower i defaults when sqrt(rho)·Z + sqrt(1−rho)·ε_i < Φ⁻¹(PD_i). rho is the latent asset correlation, not the default correlation.
- Simulation: {meta['n_trials_per_scenario']:,} trials per scenario in {meta['n_batches']} independent batches of {meta['batch_size']:,}; common random numbers across scenarios; {meta['n_bootstrap_resamples']:,} paired bootstrap resamples. VaR99 = empirical 99th percentile (inverse empirical CDF); ES99 = mean of the worst 1% of loss mass with fractional boundary weight.

## Results for all four correlation scenarios (and the PD stress)

{scenario_table_md(d)}

Mean-loss check: {_consistency_sentence(d)}

![Loss exceedance curves](../results/{h['run']}/figures/loss_exceedance.png)
![Economic capital](../results/{h['run']}/figures/economic_capital.png)

## PD stress, kept separate from the correlation experiment

The correlation experiment above holds PDs fixed. The sensitivity below does the opposite: at rho = {meta['pd_stress']['rho']:.0%} it multiplies every PD by {meta['pd_stress']['factor']:g} (capped at {meta['pd_stress']['cap']}; {meta['pd_stress']['n_borrowers_capped']} borrowers hit the cap) and leaves dependence unchanged.

| Measure | Base PD | PD ×{meta['pd_stress']['factor']:g} | Change | % change | 95% MC interval of change |
|---|---:|---:|---:|---:|---:|
""" + "\n".join(
        f"| {r['metric']} | {m(r['base_eur'])} | {m(r['comparison_eur'])} | {m(r['abs_change_eur'])} | "
        f"{spc(r['pct_change'])} | {m(r['abs_change_ci95_lo_eur'])} to {m(r['abs_change_ci95_hi_eur'])} |"
        for r in d["pdc"]) + f"""

Expected loss rises {spc(el_p['pct_change'])}, linear in PD by construction. VaR99 rises {spc(var_p['pct_change'])}, {tail_vs_el} proportionally, and economic capital rises {spc(ec_p['pct_change'])}, {ec_vs_el} proportionally, because the expected-loss part is subtracted from VaR in this exercise's capital definition. The PD stress and the correlation change are different questions and should not be added together from this table.

![PD stress](../results/{h['run']}/figures/pd_stress.png)

## Two assumptions that materially limit the decision

1. **LGD is fixed and independent of the shock.** Real recoveries typically fall in downturns, so loss given default is positively tied to the same factor that drives defaults. Holding LGD constant therefore most likely understates tail loss; this experiment does not estimate by how much, so the euro figures above should not be read as a downside estimate.
2. **One factor, one rho for every borrower.** Dependence is uniform across sectors, regions and grades. A real book has sector concentrations and heterogeneous factor loadings, so the same average correlation can give a very different tail. The experiment says what happens if the shared exposure rises uniformly, not which borrowers would carry it.

Also note: PDs are treated as known and fixed, the horizon is one year, and the portfolio is synthetic with {int(tot['borrowers']):,} names, so single-name concentration in the tail reflects the synthetic exposure distribution.

## Reproducibility

Config `configs/{h['run']}.toml` (sha256 `{meta['config_sha256'][:12]}…`), simulation seed {meta['simulation_seed']}, bootstrap seed {meta['bootstrap_seed']}, portfolio seed {meta['portfolio_seed']}. Full metadata: `results/{h['run']}/run_metadata.json`. Source for every number: the CSV and JSON files in `results/{h['run']}/`.
"""


def write_reports(results: Path, memo_path: Path, readme_path: Path) -> None:
    d = load(results)
    memo_path.parent.mkdir(parents=True, exist_ok=True)
    memo_path.write_text(memo(d))
    (results / "cv_bullet.txt").write_text(cv_bullet(d["head"]) + "\n")
    txt = readme_path.read_text()
    if BEGIN not in txt or END not in txt:
        raise SystemExit(f"{readme_path} lacks {BEGIN} / {END} markers")
    new = re.sub(re.escape(BEGIN) + r".*?" + re.escape(END), lambda _: headline_block(d), txt,
                 flags=re.S)
    readme_path.write_text(new)
    print(f"wrote {memo_path}, {readme_path} block, {results / 'cv_bullet.txt'}")
