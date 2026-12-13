"""Tests for biostat. Where a published worked example exists, it is used."""
from __future__ import annotations

import numpy as np
import pytest

from biostat import (
    cohens_d,
    kaplan_meier,
    log_rank,
    mean_difference,
    minimum_detectable_effect,
    odds_ratio,
    power_two_sample,
    proportion_ci,
    risk_ratio,
    sample_size_two_sample,
)

RNG = np.random.default_rng(0)


# --- effect sizes -------------------------------------------------------------

def test_identical_groups_give_zero_effect():
    x = [1.0, 2.0, 3.0, 4.0]
    est = cohens_d(x, x)
    assert est.value == pytest.approx(0.0)
    assert est.ci_low < 0 < est.ci_high
    assert not est.excludes_null


def test_hedges_correction_shrinks_the_estimate():
    a = RNG.normal(0, 1, 10)
    b = RNG.normal(1, 1, 10)
    na, nb = len(a), len(b)
    pooled = (((na - 1) * a.var(ddof=1)) + ((nb - 1) * b.var(ddof=1))) / (na + nb - 2)
    raw_d = (b.mean() - a.mean()) / np.sqrt(pooled)
    assert abs(cohens_d(a, b).value) < abs(raw_d)


def test_a_large_separation_excludes_the_null():
    a = RNG.normal(0, 1, 60)
    b = RNG.normal(2, 1, 60)
    assert cohens_d(a, b).excludes_null


def test_effect_size_needs_two_observations_per_group():
    with pytest.raises(ValueError):
        cohens_d([1.0], [2.0, 3.0])


def test_zero_variance_is_refused():
    with pytest.raises(ValueError, match="pooled variance"):
        cohens_d([5.0, 5.0], [5.0, 5.0])


def test_non_finite_values_are_dropped():
    est = cohens_d([1.0, 2.0, np.nan, 3.0], [4.0, 5.0, 6.0])
    assert est.n == 6


def test_mean_difference_interval_covers_the_estimate():
    est = mean_difference([1.0, 2.0, 3.0], [4.0, 5.0, 6.0])
    assert est.ci_low < est.value < est.ci_high
    assert est.value == pytest.approx(3.0)


def test_odds_ratio_of_a_balanced_table_is_one():
    est = odds_ratio(10, 10, 10, 10)
    assert est.value == pytest.approx(1.0)
    assert est.ci_low < 1 < est.ci_high


def test_odds_ratio_matches_a_hand_computed_value():
    # (a*d)/(b*c) = (20*30)/(10*40) = 1.5
    assert odds_ratio(20, 10, 40, 30).value == pytest.approx(1.5)


def test_a_zero_cell_triggers_the_haldane_correction_and_says_so():
    est = odds_ratio(0, 10, 10, 10)
    assert np.isfinite(est.value)
    assert "Haldane" in est.method


def test_negative_counts_are_refused():
    with pytest.raises(ValueError):
        odds_ratio(-1, 1, 1, 1)


def test_empty_table_is_refused():
    with pytest.raises(ValueError):
        odds_ratio(0, 0, 0, 0)


def test_risk_ratio_of_equal_risks_is_one():
    est = risk_ratio(10, 100, 10, 100)
    assert est.value == pytest.approx(1.0)


def test_risk_ratio_doubles_when_risk_doubles():
    assert risk_ratio(20, 100, 10, 100).value == pytest.approx(2.0)


def test_cases_cannot_exceed_the_group():
    with pytest.raises(ValueError):
        risk_ratio(200, 100, 10, 100)


def test_wilson_interval_stays_inside_zero_and_one():
    for s, n in ((0, 10), (10, 10), (1, 3), (99, 100)):
        est = proportion_ci(s, n)
        assert 0.0 <= est.ci_low <= est.ci_high <= 1.0


def test_wilson_beats_the_normal_interval_at_zero():
    """The normal interval would be [0, 0]; Wilson gives a usable upper bound."""
    est = proportion_ci(0, 20)
    assert est.ci_low == 0.0
    assert est.ci_high > 0.1


def test_proportion_rejects_impossible_input():
    with pytest.raises(ValueError):
        proportion_ci(11, 10)
    with pytest.raises(ValueError):
        proportion_ci(1, 0)


def test_estimate_prints_value_and_interval():
    text = str(proportion_ci(5, 10))
    assert "0.500" in text and "[" in text


# --- power ---------------------------------------------------------------------

def test_power_rises_with_sample_size():
    small = power_two_sample(0.5, 10).power
    large = power_two_sample(0.5, 100).power
    assert small < large


def test_power_rises_with_effect_size():
    assert power_two_sample(0.2, 50).power < power_two_sample(0.8, 50).power


def test_power_at_a_null_effect_is_about_alpha():
    assert power_two_sample(0.0, 50, alpha=0.05).power == pytest.approx(0.05, abs=0.005)


def test_sample_size_for_a_medium_effect_matches_the_textbook():
    """Cohen's classic result: d = 0.5 at 80% power needs about 64 per group."""
    n = sample_size_two_sample(0.5, power=0.80).n_per_group
    assert 60 <= n <= 68, n


def test_sample_size_for_a_large_effect_matches_the_textbook():
    """d = 0.8 at 80% power needs about 26 per group."""
    n = sample_size_two_sample(0.8, power=0.80).n_per_group
    assert 24 <= n <= 28, n


def test_sample_size_round_trips_with_power():
    n = sample_size_two_sample(0.6, power=0.90).n_per_group
    assert power_two_sample(0.6, n).power >= 0.90
    assert power_two_sample(0.6, n - 1).power < 0.90


def test_a_zero_effect_size_is_refused_with_an_explanation():
    with pytest.raises(ValueError, match="smallest effect that would matter"):
        sample_size_two_sample(0.0)


def test_impossible_power_is_refused():
    with pytest.raises(ValueError):
        sample_size_two_sample(0.5, power=1.5)


def test_minimum_detectable_effect_round_trips():
    mde = minimum_detectable_effect(30, power=0.80)
    assert power_two_sample(mde, 30).power == pytest.approx(0.80, abs=1e-3)


def test_minimum_detectable_effect_falls_as_n_rises():
    assert minimum_detectable_effect(20) > minimum_detectable_effect(200)


def test_small_study_cannot_detect_a_small_effect():
    """The honest statement a null result from n=10 per group should carry."""
    assert minimum_detectable_effect(10, power=0.80) > 1.0


# --- survival --------------------------------------------------------------------

def test_survival_starts_at_one_before_any_event():
    km = kaplan_meier([5, 6, 7], [1, 1, 1])
    assert km.survival_at(0) == 1.0


def test_survival_is_non_increasing():
    km = kaplan_meier(RNG.exponential(10, 100), RNG.random(100) < 0.7)
    assert all(b <= a + 1e-12 for a, b in zip(km.survival, km.survival[1:]))


def test_no_censoring_gives_the_empirical_curve():
    km = kaplan_meier([1, 2, 3, 4], [1, 1, 1, 1])
    assert km.survival_at(1) == pytest.approx(0.75)
    assert km.survival_at(2) == pytest.approx(0.50)
    assert km.survival_at(4) == pytest.approx(0.0)


def test_censoring_keeps_survival_above_the_naive_estimate():
    """A censored participant is not a death; treating them as one is the error."""
    naive = kaplan_meier([1, 2, 3, 4], [1, 1, 1, 1]).survival_at(4)
    censored = kaplan_meier([1, 2, 3, 4], [1, 1, 0, 0]).survival_at(4)
    assert naive == pytest.approx(0.0)
    # The two late participants left the study alive, so the curve stops at the
    # last observed event instead of falling to zero.
    assert censored == pytest.approx(0.5)


def test_censored_fraction_is_reported():
    km = kaplan_meier([1, 2, 3, 4], [1, 0, 0, 1])
    assert km.censored_fraction == pytest.approx(0.5)


def test_all_censored_leaves_survival_at_one():
    km = kaplan_meier([1, 2, 3], [0, 0, 0])
    assert km.n_events == 0
    assert km.survival_at(10) == 1.0


def test_median_survival_is_found():
    km = kaplan_meier([1, 2, 3, 4], [1, 1, 1, 1])
    assert km.median_survival() == 2.0


def test_median_is_none_when_the_curve_never_reaches_half():
    km = kaplan_meier([1, 2, 3, 4], [1, 0, 0, 0])
    assert km.median_survival() is None


def test_confidence_band_contains_the_estimate():
    km = kaplan_meier(RNG.exponential(10, 80), RNG.random(80) < 0.8)
    assert np.all(km.lower <= km.survival + 1e-12)
    assert np.all(km.upper >= km.survival - 1e-12)


def test_confidence_band_stays_within_zero_and_one():
    km = kaplan_meier(RNG.exponential(10, 80), RNG.random(80) < 0.8)
    assert km.lower.min() >= 0.0
    assert km.upper.max() <= 1.0


def test_mismatched_inputs_are_refused():
    with pytest.raises(ValueError):
        kaplan_meier([1, 2], [1])


def test_negative_durations_are_refused():
    with pytest.raises(ValueError):
        kaplan_meier([-1, 2], [1, 1])


def test_log_rank_finds_no_difference_between_identical_groups():
    d = RNG.exponential(10, 120)
    e = RNG.random(120) < 0.8
    res = log_rank(d, e, d, e)
    assert res.pvalue > 0.9


def test_log_rank_detects_a_real_difference():
    a = RNG.exponential(5, 150)
    b = RNG.exponential(20, 150)
    res = log_rank(a, np.ones(150, bool), b, np.ones(150, bool))
    assert res.pvalue < 0.001


def test_log_rank_needs_events():
    with pytest.raises(ValueError, match="no events"):
        log_rank([1, 2], [0, 0], [3, 4], [0, 0])


def test_log_rank_needs_both_groups():
    with pytest.raises(ValueError):
        log_rank([], [], [1], [1])
