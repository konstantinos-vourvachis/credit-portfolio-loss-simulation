"""Verify reported numbers against persisted metrics.

1. Recompute mean / VaR99 / ES99 / EC from the stored trial arrays with an independent
   implementation (full sort + math.fsum) and compare with scenario_metrics.csv.
   (Skipped, loudly, if the gitignored trial arrays are absent.)
2. Recompute analytical EL from portfolio.csv and compare.
3. Recompute the primary and PD-stress changes from scenario_metrics.csv.
4. Re-render memo, README block and CV bullet and require an exact match with the files.
"""
from __future__ import annotations

import csv
import math
from fractions import Fraction
from pathlib import Path

import numpy as np

from . import report


def _close(a, b, rel=1e-9):
    return math.isclose(a, b, rel_tol=rel, abs_tol=1e-6)


def _indep_var_es(x: np.ndarray, level: str):
    s = np.sort(x)
    n = s.size
    a = Fraction(level)
    mass = n * (1 - a)
    whole = math.floor(mass)
    frac = mass - whole
    var = float(s[math.ceil(n * a) - 1])
    es = (math.fsum(s[n - whole:].tolist()) + float(frac) * float(s[n - whole - 1])) / float(mass)
    return var, es


def verify(results: Path, memo: Path, readme: Path, artifacts: Path) -> int:
    d = report.load(results)
    meta, fails = d["meta"], []

    def check(ok, msg):
        if not ok:
            fails.append(msg)
        print(("PASS " if ok else "FAIL ") + msg)

    # 2. EL from portfolio.csv
    pf = list(csv.DictReader(open(results / "portfolio.csv")))
    pd = np.array([float(r["pd"]) for r in pf]); ead = np.array([float(r["ead_eur"]) for r in pf])
    lgd = np.array([float(r["lgd"]) for r in pf])
    base_rows = [r for r in d["scen"] if r["pd_scale"] == 1.0]
    for r in d["scen"]:
        el = float(np.sum(np.minimum(pd * r["pd_scale"], meta["pd_stress"]["cap"]) * ead * lgd))
        check(_close(el, r["analytical_el_eur"]), f"analytical EL recomputed from portfolio.csv: {r['scenario']}")
    check(_close(float(ead.sum()), _by_total(d)), "total exposure matches grade summary")

    # 1. stored trial arrays
    npz = artifacts / meta["run_name"] / "losses.npz"
    if npz.exists():
        z = np.load(npz)
        for r in d["scen"]:
            x = z[r["scenario"]].ravel()
            var, es = _indep_var_es(x, meta["quantile_level"])
            check(_close(float(x.mean()), r["mean_loss_eur"]), f"mean from trials: {r['scenario']}")
            check(_close(var, r["var99_eur"]) and _close(es, r["es99_eur"]),
                  f"VaR99/ES99 from trials: {r['scenario']}")
            check(_close(var - r["analytical_el_eur"], r["ec_eur"]), f"EC from trials: {r['scenario']}")
    else:
        print(f"SKIP trial-array recomputation: {npz} not present (arrays are gitignored)")

    # 3. changes
    by = {r["scenario"]: r for r in d["scen"]}
    h = d["head"]
    a = next(r for r in base_rows if r["rho"] == h["rho_base"])
    b = next(r for r in base_rows if r["rho"] == h["rho_comparison"])
    check(_close(b["var99_eur"] - a["var99_eur"], h["var99_change_eur"]), "headline VaR99 change = difference of scenario VaRs")
    check(_close((b["var99_eur"] - a["var99_eur"]) / a["var99_eur"], h["var99_change_pct"]), "headline VaR99 % change")
    check(_close(b["ec_eur"] - a["ec_eur"], h["ec_change_eur"]), "headline EC change")
    check(h["var99_change_ci95_lo_eur"] <= h["var99_change_eur"] <= h["var99_change_ci95_hi_eur"],
          "point estimate lies inside its bootstrap interval")
    stress = next(r for r in d["scen"] if r["pd_scale"] != 1.0)
    base15 = next(r for r in base_rows if r["rho"] == meta["pd_stress"]["rho"])
    pv = {r["metric"]: r for r in d["pdc"]}["VaR99"]
    check(_close(stress["var99_eur"] - base15["var99_eur"], pv["abs_change_eur"]), "PD-stress VaR99 change")

    # 4. text re-render
    check(memo.read_text() == report.memo(d), f"{memo} equals re-render from persisted metrics")
    txt = readme.read_text()
    check(report.headline_block(d) in txt, f"{readme} headline block equals re-render from persisted metrics")
    cvf = results / "cv_bullet.txt"
    check(cvf.exists() and cvf.read_text().strip() == report.cv_bullet(h), "cv_bullet.txt equals re-render")
    print(f"\n{len(fails)} failure(s)")
    return 1 if fails else 0


def _by_total(d):
    return next(r for r in d["grades"] if r["grade"] == "TOTAL")["total_ead_eur"]
