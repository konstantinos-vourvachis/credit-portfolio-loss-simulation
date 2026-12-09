"""Turn simulated losses into the published metric tables."""
from __future__ import annotations

import numpy as np

from .bootstrap import percentile_ci
from .risk import pct_change, var_es

METRICS = ("var", "es", "ec")


def scenario_table(losses, scen_meta, el, total_ead, level, boot) -> list[dict]:
    rows = []
    for name, arr in losses.items():
        x = arr.ravel()
        n = x.size
        mean = float(x.mean())
        se = float(x.std(ddof=1) / np.sqrt(n))
        t = var_es(x, level)
        ec = t.var - el[name]
        z = (mean - el[name]) / se if se > 0 else 0.0
        row = {
            "scenario": name, "rho": scen_meta[name]["rho"], "pd_scale": scen_meta[name]["pd_scale"],
            "n_trials": n,
            "mean_loss_eur": mean, "analytical_el_eur": el[name],
            "mean_minus_el_eur": mean - el[name], "se_mean_eur": se, "z_mean_vs_el": z,
            "mean_ci95_lo_eur": mean - 1.96 * se, "mean_ci95_hi_eur": mean + 1.96 * se,
            "el_within_mean_ci95": bool(abs(z) <= 1.96),
            "var99_eur": t.var, "es99_eur": t.es, "ec_eur": ec,
        }
        for k, v in (("mean", mean), ("el", el[name]), ("var99", t.var), ("es99", t.es), ("ec", ec)):
            row[f"{k}_pct_exposure"] = v / total_ead
        for key, label in (("var", "var99"), ("es", "es99"), ("ec", "ec")):
            lo, hi = percentile_ci(boot[name][key])
            row[f"{label}_boot_ci95_lo_eur"], row[f"{label}_boot_ci95_hi_eur"] = lo, hi
        rows.append(row)
    return rows


def _paired_rows(a: str, b: str, rows_by_name, boot, el, labels) -> list[dict]:
    """Change from scenario a (base) to b (comparison), paired CI over resamples."""
    out = []
    for key, label, getter in labels:
        base, new = getter(rows_by_name[a]), getter(rows_by_name[b])
        if key == "el":
            d_boot = np.full_like(boot[a]["var"], el[b] - el[a])
            base_boot = np.full_like(d_boot, el[a])
        else:
            d_boot = boot[b][key] - boot[a][key]
            base_boot = boot[a][key]
        with np.errstate(divide="ignore", invalid="ignore"):
            pct_boot = np.where(np.abs(base_boot) >= 1e-9, d_boot / base_boot, np.nan)
        lo, hi = percentile_ci(d_boot)
        plo, phi = percentile_ci(pct_boot)
        out.append({
            "metric": label, "base_eur": base, "comparison_eur": new,
            "abs_change_eur": new - base, "pct_change": pct_change(new, base),
            "abs_change_ci95_lo_eur": lo, "abs_change_ci95_hi_eur": hi,
            "pct_change_ci95_lo": plo, "pct_change_ci95_hi": phi,
        })
    return out


def primary_comparison(rows, boot, el, a, b):
    by = {r["scenario"]: r for r in rows}
    labels = [("var", "VaR99", lambda r: r["var99_eur"]),
              ("ec", "Economic capital (VaR99 - EL)", lambda r: r["ec_eur"]),
              ("es", "ES99", lambda r: r["es99_eur"])]
    return _paired_rows(a, b, by, boot, el, labels)


def pd_stress_comparison(rows, boot, el, a, b):
    by = {r["scenario"]: r for r in rows}
    labels = [("el", "Analytical expected loss", lambda r: r["analytical_el_eur"]),
              ("mean", "Simulated mean loss", lambda r: r["mean_loss_eur"]),
              ("var", "VaR99", lambda r: r["var99_eur"]),
              ("es", "ES99", lambda r: r["es99_eur"]),
              ("ec", "Economic capital (VaR99 - EL)", lambda r: r["ec_eur"])]
    return _paired_rows(a, b, by, boot, el, labels)


def exceedance_curve(losses, n_points=300, p_min=1e-4):
    """Loss at exceedance probability p (inverse empirical CDF at 1-p), log-spaced p."""
    ps = np.logspace(np.log10(p_min), np.log10(0.5), n_points)
    rows = []
    sorted_ = {n: np.sort(a.ravel()) for n, a in losses.items()}
    for p in ps:
        row = {"exceedance_prob": float(p)}
        for n, s in sorted_.items():
            k = int(np.ceil(s.size * (1.0 - p)))
            row[f"{n}_loss_eur"] = float(s[max(k, 1) - 1])
        rows.append(row)
    return rows
