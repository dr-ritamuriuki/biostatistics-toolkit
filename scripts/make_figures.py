#!/usr/bin/env python3
"""Validate the toolkit against known results and plot the three core ideas."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from biostat import (
    cohens_d,
    kaplan_meier,
    log_rank,
    minimum_detectable_effect,
    power_curve,
    proportion_ci,
    sample_size_two_sample,
)

ROOT = Path(__file__).resolve().parents[1]
FIGDIR = ROOT / "figures"
FIGDIR.mkdir(exist_ok=True)

TEAL, CORAL, BLUE, PURPLE = "#0a8f80", "#e0562f", "#3a63d0", "#8b4bb5"


def coverage_check(n: int = 30, effect: float = 0.5, reps: int = 2000,
                   seed: int = 0) -> float:
    """Does the 95% interval for the effect size actually cover the truth 95% of the time?"""
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(reps):
        a = rng.normal(0.0, 1.0, n)
        b = rng.normal(effect, 1.0, n)
        est = cohens_d(a, b)
        if est.ci_low <= effect <= est.ci_high:
            hits += 1
    return hits / reps


def main() -> None:
    # Figure 1: power curves, with the textbook anchors marked.
    effects = np.linspace(0.05, 1.5, 120)
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    for n, colour in zip((10, 20, 50, 100), (CORAL, PURPLE, BLUE, TEAL)):
        ax.plot(effects, power_curve(effects, n), lw=2.2, color=colour,
                label=f"n = {n} per group")
    ax.axhline(0.80, color="#888", lw=1, ls="--")
    ax.text(0.06, 0.82, "80% power", color="#666", fontsize=9)
    ax.set_xlabel("standardised effect size (Cohen's d)")
    ax.set_ylabel("power")
    ax.set_ylim(0, 1.02)
    ax.set_title("What each design can detect")
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGDIR / "fig1_power.png", dpi=150)
    plt.close(fig)

    # Figure 2: the minimum detectable effect, the number to report with a null.
    ns = np.array([5, 10, 15, 20, 30, 50, 80, 120, 200, 400])
    mdes = [minimum_detectable_effect(int(n)) for n in ns]
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    ax.plot(ns, mdes, "o-", lw=2.2, ms=7, color=TEAL)
    for n, m in zip(ns, mdes):
        if n in (10, 30, 120):
            ax.annotate(f"n={n}: d={m:.2f}", (n, m), textcoords="offset points",
                        xytext=(8, 8), fontsize=9, color="#444")
    ax.set_xscale("log")
    ax.set_xlabel("participants per group")
    ax.set_ylabel("smallest detectable effect (d, 80% power)")
    ax.set_title("What a null result does and does not rule out")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGDIR / "fig2_mde.png", dpi=150)
    plt.close(fig)

    # Figure 3: Kaplan-Meier with censoring, two arms.
    rng = np.random.default_rng(3)
    n = 120
    t_a = rng.exponential(12, n)
    t_b = rng.exponential(22, n)
    cens_a = rng.exponential(30, n)
    cens_b = rng.exponential(30, n)
    da, ea = np.minimum(t_a, cens_a), t_a <= cens_a
    db, eb = np.minimum(t_b, cens_b), t_b <= cens_b

    km_a = kaplan_meier(da, ea)
    km_b = kaplan_meier(db, eb)
    lr = log_rank(da, ea, db, eb)

    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    for km, colour, label in ((km_a, CORAL, "standard of care"),
                              (km_b, TEAL, "intervention")):
        ax.step(np.concatenate([[0], km.times]),
                np.concatenate([[1.0], km.survival]), where="post",
                lw=2.2, color=colour, label=label)
        ax.fill_between(np.concatenate([[0], km.times]),
                        np.concatenate([[1.0], km.lower]),
                        np.concatenate([[1.0], km.upper]),
                        step="post", alpha=0.15, color=colour, linewidth=0)
    ax.axhline(0.5, color="#aaa", lw=1, ls=":")
    ax.set_xlabel("months")
    ax.set_ylabel("survival")
    ax.set_ylim(0, 1.02)
    ax.set_title(f"Kaplan-Meier with 95% bands (log-rank p = {lr.pvalue:.2e})")
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGDIR / "fig3_survival.png", dpi=150)
    plt.close(fig)

    results = {
        "textbook_checks": {
            "n_per_group_for_d_0.5_at_80pct": sample_size_two_sample(0.5).n_per_group,
            "published_value": 64,
            "n_per_group_for_d_0.8_at_80pct": sample_size_two_sample(0.8).n_per_group,
            "published_value_large": 26,
        },
        "interval_coverage": {
            "nominal": 0.95,
            "observed_n30_d0.5": round(coverage_check(30, 0.5), 4),
            "observed_n10_d0.5": round(coverage_check(10, 0.5, seed=1), 4),
            "replicates": 2000,
        },
        "minimum_detectable_effect": {str(int(n)): round(m, 3)
                                      for n, m in zip(ns, mdes)},
        "survival_example": {
            "n_per_arm": n,
            "events_standard": int(km_a.n_events),
            "events_intervention": int(km_b.n_events),
            "censored_fraction_standard": round(km_a.censored_fraction, 4),
            "censored_fraction_intervention": round(km_b.censored_fraction, 4),
            "median_standard": km_a.median_survival(),
            "median_intervention": km_b.median_survival(),
            "log_rank": lr.as_dict(),
        },
        "wilson_at_zero_successes_of_20": {
            "point": proportion_ci(0, 20).value,
            "upper": round(proportion_ci(0, 20).ci_high, 4),
        },
    }
    (ROOT / "results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
