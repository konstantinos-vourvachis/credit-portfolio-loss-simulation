"""Figures (matplotlib, headless)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, MUTED, GRID = "#222222", "#666666", "#e3e3e3"
# Ordered magnitude (rho rises) -> single-hue sequential ramp, light->dark.
RAMP = ["#6baed6", "#3182bd", "#08519c", "#08306b"]
STYLES = ["-", "--", "-.", ":"]
STRESS = "#c4572a"
EL_GREY = "#b5b5b5"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.grid(color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED)


def plot_exceedance(curve, fixed_pd_scenarios, rows_by_name, level_text, path, run_label):
    fig, ax = plt.subplots(figsize=(8.2, 5.0), dpi=160)
    for i, (name, rho) in enumerate(fixed_pd_scenarios):
        x = [r[f"{name}_loss_eur"] / 1e6 for r in curve]
        y = [r["exceedance_prob"] for r in curve]
        ax.plot(x, y, color=RAMP[i], ls=STYLES[i], lw=2, label=f"rho = {rho:.0%}")
        v = rows_by_name[name]["var99_eur"] / 1e6
        ax.plot([v], [0.01], "o", color=RAMP[i], ms=7, mec="white", mew=1.5, zorder=5)
    ax.axhline(0.01, color=INK, lw=1, ls=(0, (4, 3)))
    ax.text(ax.get_xlim()[1], 0.0108, "1% exceedance (VaR99 points marked)", ha="right",
            va="bottom", color=INK, fontsize=8.5)
    ax.set_yscale("log")
    ax.set_xlabel("One-year portfolio loss (EUR million)", color=INK)
    ax.set_ylabel("Probability loss exceeds x", color=INK)
    ax.set_title(f"Loss exceedance curves, fixed PDs\n{run_label}", loc="left", color=INK,
                 fontsize=11)
    ax.legend(frameon=False, loc="upper right", labelcolor=INK)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_capital(fixed_pd_scenarios, rows_by_name, total_ead, path, run_label):
    fig, ax = plt.subplots(figsize=(8.2, 5.0), dpi=160)
    xs = range(len(fixed_pd_scenarios))
    for i, (name, rho) in zip(xs, fixed_pd_scenarios):
        r = rows_by_name[name]
        el, ec, var = r["analytical_el_eur"] / 1e6, r["ec_eur"] / 1e6, r["var99_eur"] / 1e6
        ax.bar(i, el, color=EL_GREY, width=0.55, label="Expected loss (analytical)" if i == 0 else None)
        ax.bar(i, ec, bottom=el + 0.0, color=RAMP[i], width=0.55, edgecolor="white", linewidth=1.5,
               label="Economic capital = VaR99 - EL" if i == 0 else None)
        lo = r["var99_boot_ci95_lo_eur"] / 1e6
        hi = r["var99_boot_ci95_hi_eur"] / 1e6
        ax.errorbar(i, var, yerr=[[var - lo], [hi - var]], color=INK, capsize=4, lw=1.2)
        ax.annotate(f"EC €{ec:.1f}m\n({r['ec_pct_exposure']:.2%} of EAD)", (i, hi),
                    textcoords="offset points", xytext=(0, 5), ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([f"rho = {rho:.0%}" for _, rho in fixed_pd_scenarios], color=INK)
    ax.set_ylabel("EUR million", color=INK)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
    ax.set_title(f"Economic capital by asset correlation (bars top = VaR99; whisker = 95% MC interval)\n{run_label}",
                 loc="left", color=INK, fontsize=10)
    ax.legend(frameon=False, loc="upper left", labelcolor=INK)
    _style(ax)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_pd_stress(cmp_rows, path, run_label):
    """Base vs PD-stressed at fixed rho: expected loss vs tail measures, separate panels."""
    by = {r["metric"]: r for r in cmp_rows}
    panels = [("Expected loss\n(analytical)", "Analytical expected loss"),
              ("VaR99", "VaR99"), ("ES99", "ES99")]
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 4.4), dpi=160)
    for ax, (title, key) in zip(axes, panels):
        r = by[key]
        vals = [r["base_eur"] / 1e6, r["comparison_eur"] / 1e6]
        ax.bar([0, 1], vals, color=[RAMP[2], STRESS], width=0.55)
        for i, v in enumerate(vals):
            ax.annotate(f"€{v:.1f}m", (i, v), textcoords="offset points", xytext=(0, 4),
                        ha="center", fontsize=9, color=INK)
        pc = r["pct_change"]
        ax.set_title(f"{title}\n{pc:+.1%}", fontsize=10, color=INK)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["base PD", "PD x1.5"], color=INK)
        ax.set_ylim(0, max(vals) * 1.15)
        _style(ax)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("EUR million", color=INK)
    fig.suptitle(f"PD stress (+50% PD) at rho = 15%: separate effects, EL vs tail\n{run_label}",
                 x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
