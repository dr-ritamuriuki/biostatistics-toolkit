# biostatistics-toolkit

Effect sizes with intervals, power and sample size, and survival analysis —
built around reporting what a study could and could not have found.

Three principles run through it. Every estimate comes with an interval, because
a p-value says whether an effect is distinguishable from zero and not how large
it is. Every method names itself in its output, so a corrected estimate is never
mistaken for an uncorrected one. And where a conventional choice is known to
behave badly, the better one is the default and the README says why.

## Validated against published values

| Check | This toolkit | Published |
|---|---|---|
| n per group for d = 0.5 at 80% power | **64** | 64 (Cohen) |
| n per group for d = 0.8 at 80% power | **26** | 26 (Cohen) |

Interval coverage, measured rather than assumed — 2,000 simulated studies with a
true effect of d = 0.5, counting how often the 95% interval contained it:

| Design | Nominal | Observed |
|---|---|---|
| n = 30 per group | 95% | **94.6%** |
| n = 10 per group | 95% | **96.5%** |

## The number to report with a null result

Post-hoc power computed from the observed effect is circular and tells you
nothing. The **minimum detectable effect** is a property of the design, not of
the result, and it is the honest way to say what a null finding rules out:

| Participants per group | Smallest detectable effect (d, 80% power) |
|---|---|
| 10 | 1.33 |
| 30 | 0.74 |
| 50 | 0.57 |
| 120 | 0.36 |
| 400 | 0.20 |

"We found no significant difference" from ten per group means almost nothing —
that design could not have detected anything smaller than a 1.33 standard
deviation difference. Saying so is more useful than a p-value.

![Power curves](figures/fig1_power.png)
![Minimum detectable effect](figures/fig2_mde.png)

## Defaults chosen because the conventional option misbehaves

- **Hedges' g, not raw Cohen's d.** Below about 20 per group the uncorrected
  estimate is biased upward by several per cent — exactly the regime where a
  standardised effect size is most wanted.
- **Wilson score intervals for proportions, not the normal approximation.** With
  0 successes out of 20 the normal interval is `[0, 0]`, which asserts certainty
  from no evidence. Wilson gives `[0, 0.161]`.
- **Welch, not Student**, for mean differences. Equal variances are rare.
- **Haldane–Anscombe correction** applied to a zero cell in an odds ratio, with
  the method string saying it was applied.
- **Log-log confidence bands** on Kaplan–Meier curves, so the limits cannot
  stray outside [0, 1] near the tails the way a plain normal band does.

## Survival analysis

Censoring is the whole point: a participant lost to follow-up at six months is
not a participant who died at six months. The estimator handles right censoring
and reports the censored fraction, because a curve built mostly from censored
observations is not worth much.

The worked example compares two arms of 120:

| | Standard of care | Intervention |
|---|---|---|
| Events | 80 | 60 |
| Censored | 33% | 50% |
| Median survival | 9.1 months | 19.5 months |

Log-rank χ² = 16.05, p = 6.2 × 10⁻⁵.

![Survival](figures/fig3_survival.png)

## Install and run

```bash
make install
make test        # 46 tests
make figures
```

```bash
biostat size --effect 0.5                 # 64 per group
biostat mde --n 30                        # 0.736
biostat or 20 10 40 30                    # odds ratio with interval
biostat prop 0 20                         # Wilson interval at zero successes
```

```python
from biostat import cohens_d, kaplan_meier, log_rank, minimum_detectable_effect

est = cohens_d(control, treated)
print(est)                      # value, interval, method, n
print(est.excludes_null)

km = kaplan_meier(durations, events)
print(km.median_survival(), km.censored_fraction)
```

## Limitations

- Two-group comparisons only. No ANOVA, regression adjustment or covariates.
- Power calculations assume equal group sizes and equal variances. Unequal
  allocation needs a different formula.
- Survival analysis covers Kaplan–Meier and the log-rank test. No Cox
  proportional hazards model, no time-varying covariates, no competing risks.
- Right censoring only; left truncation and interval censoring are not handled.
- The log-rank test assumes proportional hazards, and nothing here checks that
  assumption. Crossing survival curves will produce a misleading p-value.

## Licence

MIT. Author: Rita Muriuki ([ORCID 0009-0006-6752-0715](https://orcid.org/0009-0006-6752-0715)).
