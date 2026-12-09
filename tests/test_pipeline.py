import json
import math
import shutil
from pathlib import Path

import numpy as np

from credit_loss_sim.cli import main
from credit_loss_sim.bootstrap import bootstrap_tail_stats
from credit_loss_sim.risk import var_es

CFG = """[run]
name = "tiny"
portfolio_config = "portfolio.toml"
seed = 3
n_trials = 4000
batch_size = 500
rhos = [0.0, 0.05, 0.15, 0.30]
primary_rho_base = 0.0
primary_rho_stress = 0.15
quantile_level = "0.99"
n_bootstrap = 50
bootstrap_seed = 4
pd_stress_factor = 1.5
pd_stress_cap = 0.9999
pd_stress_rho = 0.15
"""


def test_paired_bootstrap_uses_same_batches():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(20, 100))
    # scenario b = a + 5 exactly, paired -> change in any quantile is exactly 5 in every resample
    losses = {"a": base, "b": base + 5.0}
    el = {"a": 0.0, "b": 0.0}
    boot = bootstrap_tail_stats(losses, el, "0.9", 30, seed=1)
    assert np.allclose(boot["b"]["var"] - boot["a"]["var"], 5.0)
    assert np.allclose(boot["b"]["es"] - boot["a"]["es"], 5.0)
    assert np.isclose(var_es(base.ravel(), "0.9").var, np.quantile(base, 0.9, method="inverted_cdf"))


def test_end_to_end_tiny_run_then_report_and_verify(tmp_path, monkeypatch):
    cfgdir = tmp_path / "configs"
    cfgdir.mkdir()
    shutil.copy("configs/portfolio.toml", cfgdir / "portfolio.toml")
    (cfgdir / "tiny.toml").write_text(CFG)
    out, art = tmp_path / "res", tmp_path / "art"
    memo, readme = tmp_path / "memo.md", tmp_path / "README.md"
    readme.write_text("# t\n<!-- BEGIN HEADLINE -->\n<!-- END HEADLINE -->\n")
    assert main(["run", "--config", str(cfgdir / "tiny.toml"), "--out", str(out),
                 "--artifacts", str(art)]) == 0
    for f in ("scenario_metrics.csv", "primary_comparison.csv", "pd_stress_comparison.csv",
              "portfolio_summary_by_grade.csv", "run_metadata.json", "headline_metrics.json",
              "figures/loss_exceedance.png", "figures/economic_capital.png"):
        assert (out / f).exists(), f
    meta = json.loads((out / "run_metadata.json").read_text())
    assert meta["n_batches"] == 8 and meta["runtime_seconds"]["total"] > 0
    assert main(["report", "--results", str(out), "--memo", str(memo), "--readme", str(readme)]) == 0
    assert main(["verify", "--results", str(out), "--memo", str(memo), "--readme", str(readme),
                 "--artifacts", str(art)]) == 0
    # tamper with the memo: verify must fail
    memo.write_text(memo.read_text().replace("€", "€9", 1))
    assert main(["verify", "--results", str(out), "--memo", str(memo), "--readme", str(readme),
                 "--artifacts", str(art)]) != 0
