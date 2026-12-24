"""Monte-Carlo engine for stochastic processes and first-passage times.

Supports:
* AR(1) / Ornstein-Uhlenbeck (OU) process simulation.
* First-passage time density estimation (inverse-Gaussian anchor).
* Statistical convergence diagnostics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np

__all__ = [
    "MCStats",
    "OUProcess",
    "first_passage_density",
    "inverse_gaussian_cdf",
]


@dataclass
class MCStats:
    """Monte-Carlo statistics for a scalar observable.

    Attributes:
        n: Number of samples.
        mean: Sample mean.
        std: Sample standard deviation.
        se: Standard error of the mean.
        ci_lower, ci_upper: 95% confidence interval.
    """

    n: int
    mean: float
    std: float
    se: float
    ci_lower: float
    ci_upper: float

    @classmethod
    def from_samples(cls, samples: List[float]) -> "MCStats":
        if len(samples) < 2:
            raise ValueError("need at least 2 samples")
        arr = np.array(samples)
        n = len(arr)
        mean = float(np.mean(arr))
        std = float(np.std(arr, ddof=1))
        se = std / math.sqrt(n)
        # 95% CI (approximate, using normal distribution)
        z = 1.96
        return cls(
            n=n,
            mean=mean,
            std=std,
            se=se,
            ci_lower=mean - z * se,
            ci_upper=mean + z * se,
        )


class OUProcess:
    """Ornstein-Uhlenbeck process: dX = θ(μ - X)dt + σdW.

    Discretised via Euler-Maruyama::

        X_{t+dt} = X_t + θ(μ - X_t)dt + σ√dt · Z,   Z ~ N(0,1)

    Attributes:
        theta: Mean-reversion rate.
        mu: Long-term mean.
        sigma: Volatility.
        dt: Time step.
        x0: Initial value.
    """

    def __init__(
        self,
        theta: float = 0.5,
        mu: float = 0.0,
        sigma: float = 0.3,
        dt: float = 0.01,
        x0: float = 0.0,
    ):
        self.theta = theta
        self.mu = mu
        self.sigma = sigma
        self.dt = dt
        self.x0 = x0

    def sample(self, n_steps: int, seed: int | None = None) -> np.ndarray:
        """Simulate ``n_steps`` time steps.

        Returns an array of shape ``(n_steps,)``.
        """
        if seed is not None:
            rng = np.random.default_rng(seed)
        else:
            rng = np.random.default_rng()
        Z = rng.standard_normal(n_steps)
        X = np.empty(n_steps)
        X[0] = self.x0
        for i in range(1, n_steps):
            X[i] = X[i - 1] + self.theta * (self.mu - X[i - 1]) * self.dt + self.sigma * math.sqrt(self.dt) * Z[i]
        return X

    def first_passage_time(self, threshold: float = 1.0, max_time: float = 100.0, seed: int | None = None) -> float:
        """Estimate first-passage time to ``threshold``.

        Returns ``max_time`` if threshold is not crossed.
        """
        n_steps = int(max_time / self.dt)
        X = self.sample(n_steps, seed=seed)
        for i, x in enumerate(X):
            if x >= threshold:
                return i * self.dt
        return max_time


def inverse_gaussian_cdf(t: float, mu: float, lambda_: float) -> float:
    """CDF of the inverse-Gaussian distribution.

    Parameters:
        t: Time value (t > 0).
        mu: Mean parameter.
        lambda_: Shape parameter.

    Returns:
        CDF value.
    """
    if isinstance(t, np.ndarray):
        # Vectorized version
        return np.vectorize(lambda x: _inverse_gaussian_cdf_scalar(x, mu, lambda_))(t)
    return _inverse_gaussian_cdf_scalar(t, mu, lambda_)


def _inverse_gaussian_cdf_scalar(t: float, mu: float, lambda_: float) -> float:
    """Scalar CDF of the inverse-Gaussian distribution."""
    if t <= 0:
        return 0.0
    # Use scipy if available
    try:
        from scipy.stats import invgauss
        return invgauss.cdf(t, mu, scale=lambda_)
    except ImportError:
        # Approximation using the normal distribution for large lambda
        z = (t - mu) / math.sqrt(mu**3 / lambda_)
        return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def first_passage_density(t: float, mu: float, lambda_: float) -> float:
    """Probability density function of the inverse-Gaussian distribution.

    Parameters:
        t: Time value (t > 0).
        mu: Mean parameter.
        lambda_: Shape parameter.

    Returns:
        PDF value.
    """
    if t <= 0:
        return 0.0
    return math.sqrt(lambda_ / (2 * math.pi * t**3)) * math.exp(
        -lambda_ * (t - mu)**2 / (2 * mu**2 * t)
    )
