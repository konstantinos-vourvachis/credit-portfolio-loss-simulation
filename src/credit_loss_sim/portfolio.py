"""Synthetic portfolio generator and analytical expected loss."""
from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Portfolio:
    grade: np.ndarray   # int, 1 = best
    pd: np.ndarray      # one-year PD
    ead: np.ndarray     # EUR
    lgd: np.ndarray     # fraction

    def __post_init__(self):
        n = len(self.pd)
        if not (len(self.grade) == len(self.ead) == len(self.lgd) == n):
            raise ValueError("portfolio arrays must have equal length")
        if np.any(self.pd <= 0) or np.any(self.pd >= 1):
            raise ValueError("PD must lie strictly in (0, 1)")
        if np.any(self.ead < 0) or np.any(self.lgd < 0) or np.any(self.lgd > 1):
            raise ValueError("EAD must be >= 0 and LGD in [0, 1]")
        for a in (self.grade, self.pd, self.ead, self.lgd):
            a.setflags(write=False)  # fixed across scenarios: enforce immutability

    @property
    def n(self) -> int:
        return len(self.pd)

    @property
    def loss_given_default(self) -> np.ndarray:
        """Euro loss if borrower i defaults: EAD * LGD."""
        return self.ead * self.lgd

    @property
    def total_ead(self) -> float:
        return float(self.ead.sum())

    def sha256(self) -> str:
        h = hashlib.sha256()
        for a in (self.grade, self.pd, self.ead, self.lgd):
            h.update(np.ascontiguousarray(a).tobytes())
        return h.hexdigest()


def expected_loss(pd, ead, lgd) -> float:
    """Analytical expected loss = sum(PD * EAD * LGD)."""
    return float(np.sum(np.asarray(pd) * np.asarray(ead) * np.asarray(lgd)))


def _apportion(shares: list[float], n: int) -> list[int]:
    """Largest-remainder apportionment of n borrowers to grades."""
    raw = [s * n for s in shares]
    counts = [int(x) for x in raw]
    order = sorted(range(len(raw)), key=lambda i: raw[i] - counts[i], reverse=True)
    for i in order[: n - sum(counts)]:
        counts[i] += 1
    return counts


def generate_portfolio(cfg: dict) -> Portfolio:
    """Generate the synthetic portfolio from the `[portfolio]` config table."""
    rng = np.random.default_rng(cfg["seed"])
    grades = cfg["grades"]
    counts = _apportion([g["share"] for g in grades], cfg["n_borrowers"])
    grade = np.concatenate([np.full(c, g["grade"]) for g, c in zip(grades, counts)])
    base_pd = np.concatenate([np.full(c, g["pd"]) for g, c in zip(grades, counts)])
    n = len(grade)
    pn, e, l = cfg["pd_noise"], cfg["ead"], cfg["lgd"]
    pd = np.clip(base_pd * np.exp(rng.normal(0.0, pn["sigma"], n)), pn["pd_min"], pn["pd_max"])
    ead = np.clip(np.exp(np.log(e["median"]) + e["sigma"] * rng.normal(size=n)), e["min"], e["max"])
    lgd = np.clip(rng.beta(l["alpha"], l["beta"], n), l["min"], l["max"])
    return Portfolio(grade.astype(np.int64), pd, ead, lgd)


def summarize_by_grade(p: Portfolio) -> list[dict]:
    """Per-grade summary plus a TOTAL row."""
    rows = []
    for g in [*sorted(set(p.grade.tolist())), None]:
        m = np.ones(p.n, bool) if g is None else p.grade == g
        ead = p.ead[m]
        tot = float(ead.sum())
        el = expected_loss(p.pd[m], ead, p.lgd[m])
        rows.append({
            "grade": "TOTAL" if g is None else g,
            "borrowers": int(m.sum()),
            "total_ead_eur": tot,
            "ead_share": tot / p.total_ead,
            "ew_pd": float(np.sum(p.pd[m] * ead) / tot),
            "ew_lgd": float(np.sum(p.lgd[m] * ead) / tot),
            "expected_loss_eur": el,
            "el_pct_of_ead": el / tot,
        })
    return rows


def write_portfolio_csv(p: Portfolio, path: Path) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["borrower_id", "grade", "pd", "ead_eur", "lgd"])
        for i in range(p.n):
            w.writerow([i + 1, int(p.grade[i]), repr(float(p.pd[i])),
                        repr(float(p.ead[i])), repr(float(p.lgd[i]))])
