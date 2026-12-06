"""The NumPy / SciPy / statsmodels side of the cross-language benchmarks.

Every case in the README, timed as the other harnesses time theirs. Prints one
JSON result: `python3 tests/peers/python.py > results/python.json`.
"""

import json
import math
import platform
import time

import numpy as np
import scipy
import statsmodels
import statsmodels.api as sm
from scipy import fft, linalg, optimize, special, stats

TARGET = 0.1
BATCHES = 5


def measure(f):
    """The median batch's time per call, in milliseconds."""
    n = 1
    while True:
        start = time.perf_counter()
        for _ in range(n):
            f()
        elapsed = time.perf_counter() - start
        if elapsed >= TARGET:
            break
        n = max(n * 2, math.ceil(n * TARGET * 1.2 / max(elapsed, 1e-6)))
    times = []
    for _ in range(BATCHES):
        start = time.perf_counter()
        for _ in range(n):
            f()
        times.append((time.perf_counter() - start) * 1000 / n)
    return sorted(times)[BATCHES // 2]


def hash_(k):
    """A deterministic stand-in for uniform noise on [-0.5, 0.5)."""
    x = np.sin(np.asarray(k, dtype=np.float64)) * 43758.5453
    return x - np.floor(x) - 0.5


def matrix(rows, cols, offset=0):
    """Row-major, as `Linalg.make`: entry k (from 1) is hash(k + offset)."""
    return hash_(np.arange(1, rows * cols + 1) + offset).reshape(rows, cols)


points = (np.arange(1000) + 0.5) / 1000
weights = 1 + points


def over(f):
    return lambda: float(np.dot(f(points), weights))


a100 = matrix(100, 100)
b100 = matrix(100, 100, 10_000)
rhs = hash_(np.arange(100) + 20_001)


def spd(n):
    a = matrix(n, n)
    return a.T @ a + n * np.eye(n)


s100 = spd(100)
s50 = spd(50)
tall = matrix(1000, 20)
y1000 = np.cos(np.arange(1000) + 1.0)
i4096 = np.arange(4096)
signal = np.sin(i4096 * 0.37) + np.cos(i4096 * 1.3)
signal4095 = signal[:4095].astype(np.complex128)
values = (hash_(np.arange(1_000_000) + 1) + 0.5) * 100_000
keys = (np.arange(1_000_000) * 7919) % 150
design = 2 * hash_(np.arange(1, 2000 * 5 + 1)).reshape(2000, 5)
design[:, 0] = 1
eta = design @ np.array([0.3, -1, 0.5, 2, -0.25])
binary = (hash_(np.arange(2000) + 50_001) + 0.5 < 1 / (1 + np.exp(-eta))).astype(np.float64)
counts = np.floor(np.exp(0.5 * eta) * (1 + hash_(np.arange(2000) + 60_001)))


def rosenbrock(x):
    return float(np.sum(100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2))


def rosenbrock_gradient(x):
    g = np.zeros_like(x)
    d = x[1:] - x[:-1] ** 2
    g[:-1] += -400 * x[:-1] * d - 2 * (1 - x[:-1])
    g[1:] += 200 * d
    return g


rng = np.random.default_rng(1)
gamma = stats.gamma(5)
t = stats.t(4)

def sampled(f):
    """A sampling case: draws, with no value to cross-check."""

    def run():
        f()

    return run


cases = [
    ("special.logGamma", over(lambda p: special.gammaln(50 * p))),
    ("special.digamma", over(lambda p: special.digamma(50 * p))),
    ("special.erf", over(lambda p: special.erf(4 * p - 2))),
    ("special.gammaP", over(lambda p: special.gammainc(5, 10 * p))),
    ("special.betaI", over(lambda p: special.betainc(2, 3, p))),
    ("special.normalQuantile", over(special.ndtri)),
    ("dist.gamma.cdf", over(lambda p: gamma.cdf(20 * p))),
    ("dist.gamma.quantile", over(gamma.ppf)),
    ("dist.t.cdf", over(lambda p: t.cdf(10 * p - 5))),
    ("dist.t.quantile", over(t.ppf)),
    ("sample.normal", sampled(lambda: rng.standard_normal(10_000))),
    ("sample.gamma(0.5)", sampled(lambda: rng.gamma(0.5, size=10_000))),
    ("sample.gamma(5)", sampled(lambda: rng.gamma(5, size=10_000))),
    ("sample.beta(2,5)", sampled(lambda: rng.beta(2, 5, size=10_000))),
    ("sample.poisson(3)", sampled(lambda: rng.poisson(3, size=10_000))),
    ("sample.binomial(1000,0.3)", sampled(lambda: rng.binomial(1000, 0.3, size=10_000))),
    ("linalg.multiply", lambda: float(np.sum(a100 @ b100))),
    ("linalg.solve", lambda: float(np.sum(linalg.solve(a100, rhs)))),
    ("linalg.cholesky", lambda: float(np.sum(linalg.cholesky(s100, lower=True)))),
    ("linalg.qr", lambda: float(np.sum(np.abs(np.diag(linalg.qr(tall, mode="economic")[1]))))),
    ("linalg.leastSquares", lambda: float(np.sum(linalg.lstsq(tall, y1000)[0]))),
    ("linalg.eigenSymmetric", lambda: float(np.sum(linalg.eigh(s50, eigvals_only=True)))),
    ("fft.real(4096)", lambda: float(abs(fft.rfft(signal)[7]))),
    ("fft.complex(4095)", lambda: float(abs(fft.fft(signal4095)[7]))),
    ("summary.mean", lambda: float(np.mean(values))),
    ("summary.variance", lambda: float(np.var(values, ddof=1))),
    ("summary.median", lambda: float(np.median(values))),
    ("summary.quantiles", lambda: float(np.sum(np.quantile(values, [0.1, 0.5, 0.9])))),
    (
        "summary.groupMean",
        lambda: float(np.sum(np.bincount(keys, values, 150) / np.bincount(keys, minlength=150))),
    ),
    (
        "glm.logistic",
        lambda: float(np.sum(sm.GLM(binary, design, family=sm.families.Binomial()).fit().params)),
    ),
    (
        "glm.poisson",
        lambda: float(np.sum(sm.GLM(counts, design, family=sm.families.Poisson()).fit().params)),
    ),
    (
        "optimise.lbfgs",
        lambda: float(
            np.sum(
                optimize.minimize(
                    rosenbrock, np.zeros(10), jac=rosenbrock_gradient, method="L-BFGS-B"
                ).x
            )
        ),
    ),
]

results = []
for name, f in cases:
    value = f()
    results.append({"case": name, "ms": measure(f), "value": value})

print(
    json.dumps(
        {
            "library": "NumPy / SciPy / statsmodels",
            "version": f"{np.__version__} / {scipy.__version__} / {statsmodels.__version__}"
            f" (Python {platform.python_version()})",
            "results": results,
        }
    )
)
