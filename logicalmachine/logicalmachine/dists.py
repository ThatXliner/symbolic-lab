"""The distributions a number's pedigree can carry, in the standard library only.

Beta for one probability, Dirichlet for an annotated disjunction's heads,
Gamma for a rate, and lognormal for a positive quantity given as an interval.
CDFs use the regularised incomplete beta and gamma functions (continued
fractions evaluated with Lentz's method, as in Numerical Recipes 6.2 and 6.4);
quantiles invert a CDF by bisection.
"""

from __future__ import annotations

import math
import random

Z90 = 1.6448536269514722  # the standard normal's 95th percentile, so lo-hi is a central 90% interval
_TINY = 1e-300
_EPS = 3e-16


def beta_sample(a: float, b: float, rng: random.Random) -> float:
    return rng.betavariate(a, b)


def dirichlet_sample(alphas: list[float], rng: random.Random) -> list[float]:
    gs = [rng.gammavariate(a, 1.0) for a in alphas]
    total = math.fsum(gs)
    return [g / total for g in gs]


def gamma_sample(shape: float, rate: float, rng: random.Random) -> float:
    return rng.gammavariate(shape, 1.0 / rate)


def _continued_fraction(term, first: float, iterations: int = 300) -> float:
    """Evaluate b0 + a1/(b1 + a2/(b2 + ...)) by Lentz's method; term(m) gives (a_m, b_m)."""
    f = first if abs(first) > _TINY else _TINY
    c, d = f, 0.0
    for m in range(1, iterations):
        a, b = term(m)
        d = b + a * d
        d = _TINY if abs(d) < _TINY else d
        c = b + a / c
        c = _TINY if abs(c) < _TINY else c
        d = 1.0 / d
        delta = c * d
        f *= delta
        if abs(delta - 1.0) < _EPS:
            return f
    return f


def beta_cdf(x: float, a: float, b: float) -> float:
    """The regularised incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    if x > (a + 1) / (a + b + 2):
        return 1.0 - beta_cdf(1.0 - x, b, a)
    log_front = a * math.log(x) + b * math.log1p(-x) - math.log(a) - _log_beta(a, b)

    def term(m):
        k = m // 2
        if m % 2:
            return -(a + k) * (a + b + k) * x / ((a + 2 * k) * (a + 2 * k + 1)), 1.0
        return k * (b - k) * x / ((a + 2 * k - 1) * (a + 2 * k)), 1.0

    return math.exp(log_front) / _continued_fraction(term, 1.0)


def _log_beta(a: float, b: float) -> float:
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


def gamma_cdf(x: float, shape: float, rate: float = 1.0) -> float:
    """The regularised lower incomplete gamma function P(shape, rate·x)."""
    z = x * rate
    if z <= 0.0:
        return 0.0
    log_front = shape * math.log(z) - z - math.lgamma(shape)
    if z < shape + 1:
        term, total, k = 1.0 / shape, 1.0 / shape, shape
        while abs(term) > abs(total) * _EPS:
            k += 1
            term *= z / k
            total += term
        return math.exp(log_front) * total

    def cf(m):
        return -m * (m - shape), z + 2 * m + 1 - shape

    return 1.0 - math.exp(log_front) / _continued_fraction(cf, z + 1 - shape)


def quantile(cdf, q: float, lo: float, hi: float, iterations: int = 100) -> float:
    """The x in [lo, hi] with cdf(x) = q, for an increasing cdf."""
    for _ in range(iterations):
        mid = (lo + hi) / 2
        if cdf(mid) < q:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-15:
            break
    return (lo + hi) / 2


def beta_quantile(q: float, a: float, b: float) -> float:
    """Newton's method on the CDF, kept inside a shrinking bisection bracket."""
    lo, hi = 0.0, 1.0
    x = min(max(a / (a + b), 1e-12), 1 - 1e-12)
    log_norm = _log_beta(a, b)
    for _ in range(200):
        err = beta_cdf(x, a, b) - q
        if abs(err) < 1e-14:
            return x
        if err < 0:
            lo = x
        else:
            hi = x
        density = math.exp((a - 1) * math.log(x) + (b - 1) * math.log1p(-x) - log_norm)
        step = x - err / density if density > 0 else math.nan
        x = step if lo < step < hi else (lo + hi) / 2
        if hi - lo < 1e-15:
            break
    return x


def fit_between(lo: float, hi: float, level: float = 0.9) -> tuple[float, float]:
    """The Beta(a, b) whose central `level` interval is [lo, hi]."""
    if not 0.0 < lo < hi < 1.0:
        raise ValueError(f"between needs 0 < low < high < 1, got {lo:g} and {hi:g}")
    tail = (1 - level) / 2

    def at(strength: float) -> tuple[float, float]:
        mean = quantile(lambda m: beta_quantile(tail, m * strength, (1 - m) * strength), lo, 1e-9, 1 - 1e-9, 60)
        return mean * strength, (1 - mean) * strength

    def upper(log_strength: float) -> float:
        a, b = at(math.exp(log_strength))
        return beta_quantile(1 - tail, a, b)

    log_s = quantile(lambda s: -upper(s), -hi, math.log(1e-2), math.log(1e7), 60)
    return at(math.exp(log_s))


def lognormal_from_interval(lo: float, hi: float) -> tuple[float, float]:
    """(mu, sigma) of the lognormal with lo and hi as its 5th and 95th percentiles: Fermi's `a to b` rule."""
    if not 0 < lo < hi:
        raise ValueError(f"an interval needs 0 < low < high, got {lo:g} and {hi:g}")
    return (math.log(lo) + math.log(hi)) / 2, (math.log(hi) - math.log(lo)) / (2 * Z90)


def lognormal_sf(x: float, mu: float, sigma: float) -> float:
    """P(X > x) for a lognormal X."""
    if x <= 0:
        return 1.0
    return 0.5 * math.erfc((math.log(x) - mu) / (sigma * math.sqrt(2)))
