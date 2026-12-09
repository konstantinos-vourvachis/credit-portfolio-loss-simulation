import numpy as np
import pytest

from credit_loss_sim.portfolio import Portfolio


@pytest.fixture
def small_portfolio():
    """Hand-built 4-borrower portfolio."""
    return Portfolio(
        grade=np.array([1, 2, 3, 4]),
        pd=np.array([0.01, 0.02, 0.05, 0.10]),
        ead=np.array([100_000.0, 200_000.0, 50_000.0, 400_000.0]),
        lgd=np.array([0.40, 0.50, 1.00, 0.25]),
    )


@pytest.fixture
def mid_portfolio():
    """40 borrowers with moderate PDs, for statistical checks."""
    rng = np.random.default_rng(1)
    return Portfolio(
        grade=np.ones(40, dtype=int),
        pd=rng.uniform(0.02, 0.12, 40),
        ead=rng.uniform(1e5, 1e6, 40),
        lgd=rng.uniform(0.2, 0.8, 40),
    )
