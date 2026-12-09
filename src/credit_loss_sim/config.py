"""Configuration loading (TOML, stdlib only)."""
from __future__ import annotations

import hashlib
import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RunConfig:
    name: str
    seed: int
    n_trials: int
    batch_size: int
    rhos: tuple[float, ...]
    primary_rho_base: float
    primary_rho_stress: float
    quantile_level: str
    n_bootstrap: int
    bootstrap_seed: int
    pd_stress_factor: float
    pd_stress_cap: float
    pd_stress_rho: float
    portfolio: dict
    config_sha256: str

    @property
    def n_batches(self) -> int:
        return self.n_trials // self.batch_size


def load_run_config(path: str | Path) -> RunConfig:
    path = Path(path)
    raw_bytes = path.read_bytes()
    run = tomllib.loads(raw_bytes.decode())["run"]
    pf_path = path.parent / run["portfolio_config"]
    pf_bytes = pf_path.read_bytes()
    portfolio = tomllib.loads(pf_bytes.decode())["portfolio"]
    if run["n_trials"] % run["batch_size"] != 0:
        raise ValueError("n_trials must be a multiple of batch_size")
    rhos = tuple(float(r) for r in run["rhos"])
    for r in rhos + (run["pd_stress_rho"],):
        if not 0.0 <= r < 1.0:
            raise ValueError(f"rho must be in [0, 1): {r}")
    for key in ("primary_rho_base", "primary_rho_stress"):
        if run[key] not in rhos:
            raise ValueError(f"{key} must be one of rhos")
    digest = hashlib.sha256(raw_bytes + pf_bytes).hexdigest()
    return RunConfig(
        name=run["name"], seed=int(run["seed"]), n_trials=int(run["n_trials"]),
        batch_size=int(run["batch_size"]), rhos=rhos,
        primary_rho_base=float(run["primary_rho_base"]),
        primary_rho_stress=float(run["primary_rho_stress"]),
        quantile_level=str(run["quantile_level"]),
        n_bootstrap=int(run["n_bootstrap"]), bootstrap_seed=int(run["bootstrap_seed"]),
        pd_stress_factor=float(run["pd_stress_factor"]),
        pd_stress_cap=float(run["pd_stress_cap"]),
        pd_stress_rho=float(run["pd_stress_rho"]),
        portfolio=portfolio, config_sha256=digest,
    )
