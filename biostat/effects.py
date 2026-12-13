"""Effect sizes and confidence intervals, reported together.

A p-value says whether an effect is distinguishable from zero. It does not say
how large the effect is, and with a large enough sample a trivial effect clears
any threshold. Every function here returns an estimate with an interval, and the
summary helpers refuse to report a p-value without one.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass
class Estimate:
    """A point estimate with an interval and the method that produced it."""

    name: str
    value: float
    ci_low: float
    ci_high: float
    method: str
    n: int

    @property
    def width(self) -> float:
        return self.ci_high - self.ci_low

    @property
    def excludes_null(self) -> bool:
        """Whether the interval excludes the no-effect value for this quantity."""
        null = 1.0 if self.name in {"odds ratio", "risk ratio"} else 0.0
        return not (self.ci_low <= null <= self.ci_high)

    def __str__(self) -> str:
        return (f"{self.name} = {self.value:.3f} "
                f"[{self.ci_low:.3f}, {self.ci_high:.3f}] ({self.method}, n={self.n})")


def _clean(x) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    a = a[np.isfinite(a)]
    return a


def cohens_d(a, b, ci: float = 0.95) -> Estimate:
    """Standardised mean difference with a Hedges correction for small samples.

    The correction matters: at n below about 20 per group, the uncorrected d is
    biased upward by several per cent, which is exactly the regime where people
    most want a standardised effect size.
    """
    a, b = _clean(a), _clean(b)
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        raise ValueError("each group needs at least two finite observations")
    pooled_var = (((na - 1) * a.var(ddof=1)) + ((nb - 1) * b.var(ddof=1))) / (na + nb - 2)
    if pooled_var <= 0:
        raise ValueError("pooled variance is zero; the groups have no spread")
    d = (b.mean() - a.mean()) / np.sqrt(pooled_var)

    # Hedges' g correction.
    df = na + nb - 2
    j = 1 - 3 / (4 * df - 1)
    g = d * j

    se = np.sqrt((na + nb) / (na * nb) + g**2 / (2 * (na + nb)))
    z = stats.norm.ppf(1 - (1 - ci) / 2)
    return Estimate("standardised mean difference", float(g),
                    float(g - z * se), float(g + z * se),
                    f"Hedges' g, {int(ci * 100)}% normal interval", na + nb)


def mean_difference(a, b, ci: float = 0.95) -> Estimate:
    """Difference in means with a Welch interval."""
    a, b = _clean(a), _clean(b)
    if len(a) < 2 or len(b) < 2:
        raise ValueError("each group needs at least two finite observations")
    diff = b.mean() - a.mean()
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    df = se**4 / (
        (a.var(ddof=1) / len(a)) ** 2 / (len(a) - 1)
        + (b.var(ddof=1) / len(b)) ** 2 / (len(b) - 1)
    )
    t = stats.t.ppf(1 - (1 - ci) / 2, df)
    return Estimate("mean difference", float(diff), float(diff - t * se),
                    float(diff + t * se),
                    f"Welch, {int(ci * 100)}% interval", len(a) + len(b))


def odds_ratio(a: int, b: int, c: int, d: int, ci: float = 0.95) -> Estimate:
    """Odds ratio from a 2x2 table with a Haldane-Anscombe correction if needed.

    Table layout: a = exposed cases, b = exposed non-cases, c = unexposed cases,
    d = unexposed non-cases. A zero cell makes the odds ratio undefined; adding
    0.5 to every cell is the standard remedy, and the method string says when it
    was applied so the result is not mistaken for an uncorrected estimate.
    """
    counts = [a, b, c, d]
    if any(v < 0 for v in counts):
        raise ValueError("counts must not be negative")
    if sum(counts) == 0:
        raise ValueError("the table is empty")

    corrected = any(v == 0 for v in counts)
    if corrected:
        a, b, c, d = (v + 0.5 for v in counts)

    or_value = (a * d) / (b * c)
    se = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    z = stats.norm.ppf(1 - (1 - ci) / 2)
    log_or = np.log(or_value)
    method = f"Woolf, {int(ci * 100)}% interval"
    if corrected:
        method += "; Haldane-Anscombe 0.5 applied to a zero cell"
    return Estimate("odds ratio", float(or_value),
                    float(np.exp(log_or - z * se)), float(np.exp(log_or + z * se)),
                    method, int(sum(counts)))


def risk_ratio(a: int, n_exposed: int, c: int, n_unexposed: int,
               ci: float = 0.95) -> Estimate:
    """Risk ratio with a log-transformed interval."""
    if n_exposed <= 0 or n_unexposed <= 0:
        raise ValueError("both groups must have at least one person")
    if a > n_exposed or c > n_unexposed:
        raise ValueError("cases cannot exceed the group size")
    corrected = a == 0 or c == 0
    if corrected:
        a, c = a + 0.5, c + 0.5
        n_exposed, n_unexposed = n_exposed + 1, n_unexposed + 1

    r1, r0 = a / n_exposed, c / n_unexposed
    rr = r1 / r0
    se = np.sqrt(1 / a - 1 / n_exposed + 1 / c - 1 / n_unexposed)
    z = stats.norm.ppf(1 - (1 - ci) / 2)
    method = f"log-transformed, {int(ci * 100)}% interval"
    if corrected:
        method += "; 0.5 added to a zero numerator"
    return Estimate("risk ratio", float(rr),
                    float(np.exp(np.log(rr) - z * se)),
                    float(np.exp(np.log(rr) + z * se)),
                    method, int(n_exposed + n_unexposed))


def proportion_ci(successes: int, n: int, ci: float = 0.95) -> Estimate:
    """Wilson score interval for a proportion.

    Wilson rather than the normal approximation. The normal interval is badly
    wrong near 0 and 1 — it can extend below zero — which is exactly where a
    proportion in a clinical dataset tends to sit.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 <= successes <= n:
        raise ValueError("successes must lie between 0 and n")
    z = stats.norm.ppf(1 - (1 - ci) / 2)
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return Estimate("proportion", float(p), float(max(0.0, centre - half)),
                    float(min(1.0, centre + half)),
                    f"Wilson score, {int(ci * 100)}% interval", n)
