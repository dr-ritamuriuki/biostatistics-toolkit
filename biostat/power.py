"""Power and sample size, and the detectable effect a finished study had.

The most useful of these is the last. Post-hoc power computed from the observed
effect is circular and tells you nothing, but the *minimum detectable effect* at
a given sample size is a property of the design, not of the result, and it is
the honest way to say what a null finding does and does not rule out.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize, stats


@dataclass
class PowerResult:
    """A power calculation with its inputs attached."""

    power: float
    n_per_group: int
    effect_size: float
    alpha: float
    test: str

    def as_dict(self) -> dict[str, object]:
        return {
            "test": self.test,
            "power": round(self.power, 4),
            "n_per_group": self.n_per_group,
            "effect_size": round(self.effect_size, 4),
            "alpha": self.alpha,
        }


def power_two_sample(effect_size: float, n_per_group: int,
                     alpha: float = 0.05) -> PowerResult:
    """Power of a two-sided two-sample t-test for a standardised effect."""
    if n_per_group < 2:
        raise ValueError("need at least two per group")
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between 0 and 1")
    df = 2 * (n_per_group - 1)
    ncp = abs(effect_size) * np.sqrt(n_per_group / 2)
    crit = stats.t.ppf(1 - alpha / 2, df)
    power = stats.nct.sf(crit, df, ncp) + stats.nct.cdf(-crit, df, ncp)
    # The non-central t loses numerical precision at very large non-centrality
    # and returns NaN. Power there is indistinguishable from 1, and returning
    # NaN would propagate silently into a root finder.
    if not np.isfinite(power):
        power = 1.0
    power = float(np.clip(power, 0.0, 1.0))
    return PowerResult(float(power), n_per_group, effect_size, alpha,
                       "two-sample t-test, two-sided")


def sample_size_two_sample(effect_size: float, power: float = 0.80,
                           alpha: float = 0.05, max_n: int = 100_000) -> PowerResult:
    """Smallest n per group reaching the requested power."""
    if effect_size == 0:
        raise ValueError(
            "an effect size of zero needs an infinite sample; state the smallest "
            "effect that would matter instead")
    if not 0 < power < 1:
        raise ValueError("power must lie strictly between 0 and 1")

    lo, hi = 2, 64
    while power_two_sample(effect_size, hi, alpha).power < power:
        hi *= 2
        if hi > max_n:
            raise ValueError(
                f"an effect of {effect_size} needs more than {max_n} per group "
                f"for {power:.0%} power")
    while lo < hi:
        mid = (lo + hi) // 2
        if power_two_sample(effect_size, mid, alpha).power < power:
            lo = mid + 1
        else:
            hi = mid
    return power_two_sample(effect_size, lo, alpha)


def minimum_detectable_effect(n_per_group: int, power: float = 0.80,
                              alpha: float = 0.05) -> float:
    """The smallest standardised effect this design could have found.

    This is what to report alongside a null result. Saying 'we found no
    difference' means little; saying 'this study could not have detected an
    effect smaller than 0.58 standard deviations' is a statement about the
    design that a reader can act on.
    """
    if n_per_group < 2:
        raise ValueError("need at least two per group")

    def gap(d: float) -> float:
        return power_two_sample(d, n_per_group, alpha).power - power

    lo, hi = 1e-4, 6.0
    if gap(hi) < 0:
        raise ValueError("even a very large effect would not reach this power")
    return float(optimize.brentq(gap, lo, hi, xtol=1e-6))


def power_curve(effect_sizes, n_per_group: int, alpha: float = 0.05) -> list[float]:
    return [power_two_sample(d, n_per_group, alpha).power for d in effect_sizes]
