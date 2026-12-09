"""Command line: run | report | verify."""
from __future__ import annotations

import argparse
import csv
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import __version__, analysis, plots
from .bootstrap import bootstrap_tail_stats
from .config import load_run_config
from .portfolio import (expected_loss, generate_portfolio, summarize_by_grade,
                        write_portfolio_csv)
from .simulate import make_scenario, run_simulation, stressed_pd


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()})


def rho_name(rho: float) -> str:
    return f"rho_{round(rho * 100)}pct"


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return "unavailable"


def package_versions() -> dict:
    import matplotlib
    return {"python": platform.python_version(), "numpy": np.__version__,
            "matplotlib": matplotlib.__version__, "credit_loss_sim": __version__}


def run(cfg_path: str, out_dir: str, artifacts_dir: str = "artifacts") -> dict:
    t_all = time.perf_counter()
    cfg = load_run_config(cfg_path)
    out = Path(out_dir)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    art = Path(artifacts_dir) / cfg.name
    art.mkdir(parents=True, exist_ok=True)

    p = generate_portfolio(cfg.portfolio)
    pf_hash = p.sha256()
    write_portfolio_csv(p, out / "portfolio.csv")
    summary = summarize_by_grade(p)
    write_csv(out / "portfolio_summary_by_grade.csv", summary)

    # Fixed-PD correlation scenarios share ONE pd array; the PD stress is a separate scenario.
    scenarios = [make_scenario(rho_name(r), r, p.pd) for r in cfg.rhos]
    stress_pd = stressed_pd(p.pd, cfg.pd_stress_factor, cfg.pd_stress_cap)
    stress_name = f"pd_x{cfg.pd_stress_factor:g}_{rho_name(cfg.pd_stress_rho)}"
    scenarios.append(make_scenario(stress_name, cfg.pd_stress_rho, stress_pd))
    pds = {s.name: s.pd for s in scenarios}
    el = {n: expected_loss(pd, p.ead, p.lgd) for n, pd in pds.items()}
    meta = {s.name: {"rho": s.rho, "pd_scale": (cfg.pd_stress_factor if s.name == stress_name else 1.0)}
            for s in scenarios}

    t0 = time.perf_counter()
    losses = run_simulation(p, scenarios, cfg.seed, cfg.n_batches, cfg.batch_size)
    t_sim = time.perf_counter() - t0
    assert p.sha256() == pf_hash, "portfolio mutated during simulation"
    np.savez_compressed(art / "losses.npz", **losses)

    t0 = time.perf_counter()
    boot = bootstrap_tail_stats(losses, el, cfg.quantile_level, cfg.n_bootstrap, cfg.bootstrap_seed)
    t_boot = time.perf_counter() - t0

    rows = analysis.scenario_table(losses, meta, el, p.total_ead, cfg.quantile_level, boot)
    write_csv(out / "scenario_metrics.csv", rows)
    base_n, comp_n = rho_name(cfg.primary_rho_base), rho_name(cfg.primary_rho_stress)
    prim = analysis.primary_comparison(rows, boot, el, base_n, comp_n)
    write_csv(out / "primary_comparison.csv", prim)
    pdc_base = rho_name(cfg.pd_stress_rho)
    pdc = analysis.pd_stress_comparison(rows, boot, el, pdc_base, stress_name)
    write_csv(out / "pd_stress_comparison.csv", pdc)
    curve = analysis.exceedance_curve({n: losses[n] for n in (rho_name(r) for r in cfg.rhos)})
    write_csv(out / "exceedance_curve.csv", curve)

    by = {r["scenario"]: r for r in rows}
    label = f"Synthetic one-year portfolio experiment ({cfg.name} run, {cfg.n_trials:,} trials/scenario)"
    fixed = [(rho_name(r), r) for r in cfg.rhos]
    plots.plot_exceedance(curve, fixed, by, cfg.quantile_level, out / "figures/loss_exceedance.png", label)
    plots.plot_capital(fixed, by, p.total_ead, out / "figures/economic_capital.png", label)
    plots.plot_pd_stress(pdc, out / "figures/pd_stress.png", label)

    pv = {r["metric"]: r for r in prim}["VaR99"]
    pe = {r["metric"]: r for r in prim}["Economic capital (VaR99 - EL)"]
    headline = {
        "run": cfg.name, "n_trials_per_scenario": cfg.n_trials, "n_batches": cfg.n_batches,
        "total_exposure_eur": p.total_ead, "n_borrowers": p.n,
        "rho_base": cfg.primary_rho_base, "rho_comparison": cfg.primary_rho_stress,
        "var99_base_eur": pv["base_eur"], "var99_comparison_eur": pv["comparison_eur"],
        "var99_change_eur": pv["abs_change_eur"], "var99_change_pct": pv["pct_change"],
        "var99_change_ci95_lo_eur": pv["abs_change_ci95_lo_eur"],
        "var99_change_ci95_hi_eur": pv["abs_change_ci95_hi_eur"],
        "var99_change_pct_ci95_lo": pv["pct_change_ci95_lo"],
        "var99_change_pct_ci95_hi": pv["pct_change_ci95_hi"],
        "ec_base_eur": pe["base_eur"], "ec_comparison_eur": pe["comparison_eur"],
        "ec_change_eur": pe["abs_change_eur"], "ec_change_pct": pe["pct_change"],
        "ec_change_ci95_lo_eur": pe["abs_change_ci95_lo_eur"],
        "ec_change_ci95_hi_eur": pe["abs_change_ci95_hi_eur"],
    }
    (out / "headline_metrics.json").write_text(json.dumps(headline, indent=2) + "\n")

    t_total = time.perf_counter() - t_all
    metadata = {
        "run_name": cfg.name, "config_path": str(cfg_path), "config_sha256": cfg.config_sha256,
        "portfolio_seed": cfg.portfolio["seed"], "simulation_seed": cfg.seed,
        "bootstrap_seed": cfg.bootstrap_seed, "n_trials_per_scenario": cfg.n_trials,
        "batch_size": cfg.batch_size, "n_batches": cfg.n_batches,
        "n_bootstrap_resamples": cfg.n_bootstrap, "rhos": list(cfg.rhos),
        "pd_stress": {"factor": cfg.pd_stress_factor, "cap": cfg.pd_stress_cap, "rho": cfg.pd_stress_rho,
                      "n_borrowers_capped": int(np.sum(p.pd * cfg.pd_stress_factor > cfg.pd_stress_cap))},
        "rng": "numpy PCG64 via default_rng(SeedSequence(simulation_seed).spawn(n_batches)[b])",
        "common_random_numbers": "every scenario in a batch reuses the same (Z, eps) draws",
        "quantile_convention": ("VaR = x_(ceil(N*a)) (inverse empirical CDF, numpy 'inverted_cdf'); "
                                "ES = mean of worst (1-a) loss MASS, fractional boundary weight on "
                                "x_(N - floor(N(1-a))); exact rational arithmetic; see risk.py"),
        "quantile_level": cfg.quantile_level,
        "confidence_interval_method": "paired percentile bootstrap over independent batches, "
                                      "pooled VaR/ES recomputed per resample, same resample indices "
                                      "for all scenarios; 95% = 2.5th..97.5th percentile",
        "portfolio_sha256": pf_hash,
        "package_versions": package_versions(), "platform": platform.platform(),
        "git_commit": git_commit(), "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "runtime_seconds": {"simulation": round(t_sim, 2), "bootstrap": round(t_boot, 2),
                            "total": round(t_total, 2)},
        "trial_arrays": f"{art / 'losses.npz'} (gitignored)",
    }
    (out / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"[{cfg.name}] done in {t_total:.1f}s -> {out}")
    return headline


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="credit-loss-sim")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="simulate and write metrics + figures")
    r.add_argument("--config", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--artifacts", default="artifacts")
    rp = sub.add_parser("report", help="write memo, README block and CV bullet from persisted results")
    rp.add_argument("--results", required=True)
    rp.add_argument("--memo", default="docs/risk_committee_memo.md")
    rp.add_argument("--readme", default="README.md")
    v = sub.add_parser("verify", help="check reported numbers against persisted metrics")
    v.add_argument("--results", required=True)
    v.add_argument("--memo", default="docs/risk_committee_memo.md")
    v.add_argument("--readme", default="README.md")
    v.add_argument("--artifacts", default="artifacts")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        run(a.config, a.out, a.artifacts)
    elif a.cmd == "report":
        from .report import write_reports
        write_reports(Path(a.results), Path(a.memo), Path(a.readme))
    else:
        from .verify import verify
        return verify(Path(a.results), Path(a.memo), Path(a.readme), Path(a.artifacts))
    return 0


if __name__ == "__main__":
    sys.exit(main())
