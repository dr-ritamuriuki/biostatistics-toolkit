"""Kaplan-Meier estimation and the log-rank test.

Censoring is the whole point: a participant lost to follow-up at six months is
not a participant who survived six months, and a method that treats them alike
will overstate the event rate. The estimator here handles right censoring, and
the summary reports how much censoring there was, because a curve built mostly
from censored observations is not worth much.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass
class KaplanMeier:
    """A survival curve with pointwise confidence limits."""

    times: np.ndarray
    survival: np.ndarray
    at_risk: np.ndarray
    events: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    n: int
    n_events: int

    @property
    def censored_fraction(self) -> float:
        return 1 - self.n_events / self.n if self.n else 0.0

    def survival_at(self, t: float) -> float:
        """Survival at time t, carrying the last estimate forward."""
        idx = np.searchsorted(self.times, t, side="right") - 1
        return 1.0 if idx < 0 else float(self.survival[idx])

    def median_survival(self) -> float | None:
        """First time survival drops to 0.5 or below, or None if it never does."""
        below = np.flatnonzero(self.survival <= 0.5)
        if below.size == 0:
            return None
        return float(self.times[below[0]])


def kaplan_meier(durations, events, ci: float = 0.95) -> KaplanMeier:
    """Kaplan-Meier estimate with Greenwood standard errors.

    Confidence limits are computed on the log-log scale and transformed back, so
    they cannot stray outside [0, 1] the way a plain normal interval on the
    survival scale does near the tails.
    """
    durations = np.asarray(durations, dtype=float)
    events = np.asarray(events).astype(bool)
    if durations.shape != events.shape:
        raise ValueError("durations and events must be the same length")
    if durations.size == 0:
        raise ValueError("no observations given")
    if np.any(durations < 0):
        raise ValueError("durations must not be negative")

    order = np.argsort(durations)
    durations, events = durations[order], events[order]

    unique_times = np.unique(durations[events])
    if unique_times.size == 0:
        # Everyone censored: survival stays at 1 and the caller should see that.
        return KaplanMeier(np.array([0.0]), np.array([1.0]),
                           np.array([len(durations)]), np.array([0]),
                           np.array([1.0]), np.array([1.0]),
                           len(durations), 0)

    surv, lower, upper = [], [], []
    at_risk_list, event_list = [], []
    s = 1.0
    cum_var = 0.0
    z = stats.norm.ppf(1 - (1 - ci) / 2)

    for t in unique_times:
        n_at_risk = int(np.sum(durations >= t))
        d = int(np.sum((durations == t) & events))
        s *= (1 - d / n_at_risk)
        if n_at_risk - d > 0:
            cum_var += d / (n_at_risk * (n_at_risk - d))

        surv.append(s)
        at_risk_list.append(n_at_risk)
        event_list.append(d)

        if s <= 0 or s >= 1 or cum_var <= 0:
            lower.append(max(0.0, s))
            upper.append(min(1.0, s))
        else:
            # Greenwood on the log-log scale.
            se_loglog = np.sqrt(cum_var) / abs(np.log(s))
            theta = np.exp(z * se_loglog)
            lower.append(float(s ** theta))
            upper.append(float(s ** (1 / theta)))

    return KaplanMeier(
        times=unique_times,
        survival=np.array(surv),
        at_risk=np.array(at_risk_list),
        events=np.array(event_list),
        lower=np.array(lower),
        upper=np.array(upper),
        n=len(durations),
        n_events=int(events.sum()),
    )


@dataclass
class LogRankResult:
    statistic: float
    pvalue: float
    observed: tuple[float, float]
    expected: tuple[float, float]

    def as_dict(self) -> dict[str, float]:
        return {
            "statistic": round(self.statistic, 4),
            "pvalue": round(self.pvalue, 6),
            "observed_group_a": round(self.observed[0], 2),
            "expected_group_a": round(self.expected[0], 2),
            "observed_group_b": round(self.observed[1], 2),
            "expected_group_b": round(self.expected[1], 2),
        }


def log_rank(durations_a, events_a, durations_b, events_b) -> LogRankResult:
    """Two-group log-rank test."""
    da, ea = np.asarray(durations_a, float), np.asarray(events_a).astype(bool)
    db, eb = np.asarray(durations_b, float), np.asarray(events_b).astype(bool)
    if da.size == 0 or db.size == 0:
        raise ValueError("both groups need observations")

    all_times = np.unique(np.concatenate([da[ea], db[eb]]))
    if all_times.size == 0:
        raise ValueError("no events in either group; there is nothing to test")

    o_a = e_a = var = 0.0
    for t in all_times:
        n_a = float(np.sum(da >= t))
        n_b = float(np.sum(db >= t))
        n = n_a + n_b
        d_a = float(np.sum((da == t) & ea))
        d_b = float(np.sum((db == t) & eb))
        d = d_a + d_b
        if n <= 1 or d == 0:
            continue
        o_a += d_a
        e_a += d * n_a / n
        var += d * (n_a / n) * (1 - n_a / n) * (n - d) / (n - 1)

    if var <= 0:
        raise ValueError("the test has no variance; the groups cannot be compared")

    stat = (o_a - e_a) ** 2 / var
    p = float(stats.chi2.sf(stat, df=1))
    total_events = float(np.sum(ea) + np.sum(eb))
    return LogRankResult(float(stat), p, (o_a, total_events - o_a),
                         (e_a, total_events - e_a))
