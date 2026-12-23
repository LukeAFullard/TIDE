# tide_lite: method statement

This document describes everything tide_lite does, what it assumes, and
how well it performs. It is written for reviewers, for technical
appendices, and for anyone who has to explain a result to a regulator or a
court. For how to *use* the tool, see `USER_GUIDE.md`.

Version: tide_lite 0.7.2.

---

## 1. The question

> Was this period's data unusual compared with the same site's own
> normal years, once the seasonal cycle, any steady long-term trend, and
> ordinary year-to-year variation are allowed for?

**Null hypothesis (H0).** The tested year behaves like a randomly chosen
historical year: same seasonal pattern, same spread, same kind of
year-to-year variation, and (if a trend was detected) the same trend
continued to its date.

Note what the last part means: when a trend is removed, a year that simply
continues the historical trend counts as normal. If the question is
"has the site changed from its historical level?", including any steady
drift, set `detrend_mode="none"` before testing.

**Alternative.** Chosen before looking at the data. `"two-sided"`
(default): the year is unusually high *or* low in at least one bin.
`"greater"` / `"less"`: unusually high only / low only.

**Output.** A p-value for the whole period, the bins (months by default)
responsible, the typical size of the difference in the data's own units
(the median over tested bins of tested value minus expected value), and a
plot. The p-value is the chance that a normal year would look at least
this unusual.

What the test does **not** establish: the *cause* of a difference, or
whether values are acceptable against an external limit or guideline.

## 2. The procedure, step by step

Every step below is in `tide_lite/engine.py` (`fit_historical`,
`test_treatment`). Settings are in `TideConfig`; defaults in brackets.

| # | Step | What happens | Why |
|---|---|---|---|
| 1 | **Bin** | Each calendar year is cut into bins (calendar months, or fixed blocks of `bin_days` days; with fixed blocks, 29 February is dropped so every year has 365 days, and a short leftover at year end joins the last bin). Each bin is summarised by the median (`agg`) of its measurements. | Compare like with like: January with January. Medians resist odd single readings. |
| 2 | **Screen** | A bin in a given year counts as missing if it has fewer than 75% (`min_bin_coverage`) of that bin's usual number of measurements; this applies to the tested period too. Then, in order: bins with data in fewer than half the years are dropped, then years missing more than half their bins (`max_missing_frac`), then bins left with under 3 years, then any year left with no data. Infinite values are refused. Every drop is reported. | A 3-day "month" is far noisier than a 30-day one and must not be compared with it. Too little data cannot define "normal". |
| 3 | **Transform** (optional) | `detrend_mode="log_additive"` works on natural logarithms. | Makes changes proportional (e.g. +20%) for skewed, positive data. |
| 4 | **Trend** | Each year's typical anomaly (median over bins of its departure from that bin's historical median) is tested with Mann-Kendall. If p < `mk_alpha` (0.10), the Sen slope per calendar year is removed from every year. Never done with `detrend_mode="none"`. | A steady long-term drift is not treated as an effect. Anomalies, not raw values, so a year missing its summer does not look like a trend. |
| 5 | **Baseline** | Per bin: the median across years (typical level) and 1.4826 × the median absolute deviation, MAD (typical spread). If a bin's spread is zero (half or more of its values identical, e.g. non-detects), the median spread of the other bins is used and a warning is given. | One odd year barely moves a bin's own level or spread; the 1.4826 factor puts MAD on the scale of a standard deviation. The test as a whole is less robust than this step, because an extreme month also enters the synthetic years of step 8 (section 5). |
| 6 | **Leave-one-year-out** | Each historical year is compared with the median and MAD of the *other* years. | The tested year is compared with a median and spread it did not help estimate; historical years must be too, or they look more ordinary than a new year. |
| 7 | **Split** | Each historical year's departures are split into an **annual level** (mean departure across bins, each weighted by 1/spread², data units: "was it a high year overall?") and a **within-year pattern** (the rest, divided by the spread and corrected for the share each bin had in the level; formula below the table). | Whole-year shifts (wet/dry years) and month-to-month wobble behave differently and are resampled differently. Inverse-variance weights stop the noise of the most variable months from passing for a whole-year shift. `level_weighting="equal"` gives the plain mean used before 0.5.0. |
| 8 | **Null distribution** | `n_bootstrap` (2000) synthetic normal years. Each = a within-year pattern stitched from blocks of consecutive bins, each block taken from a random historical year at exactly the bins it fills (`block_length_bins`, default a quarter of a year; seams at a random position) + one annual level drawn from a Student-t prediction distribution fitted to the historical annual levels, divided by each bin's spread. | Blocks keep the persistence between neighbouring months; drawing from many years gives far more distinct synthetic years than the N real ones. The Student-t step lets a new year's level be more extreme than any seen, as real new years sometimes are, widening for short records and for projecting a trend forward. |
| 9 | **Score** | Each bin of the tested year: score = (value − typical level at its date) / spread, the trend being projected to the tested year's own calendar year. | Same yardstick as the null. |
| 10 | **p-value** | Statistic = largest bin score (largest absolute score for two-sided), over the bins the tested period has data for; the synthetic years are scored over the same bins. p = (number of synthetic years with a statistic at least as large + 1) / (`n_bootstrap` + 1). | One number for the whole period with no inflation from testing many bins. The +1 terms mean the p-value is never 0 and random draws cannot make it too small (Phipson & Smyth 2010). |
| 11 | **Which bins** | A bin is flagged when its own score exceeds the same critical value (single-step max-T). | The period is significant **if and only if** at least one bin is flagged, and the plotted band is exactly that critical value: the plot, the flags and the p-value cannot disagree. |

*Step 7 in full.* For year *y*, with leave-one-year-out departures *d_b* and
spreads *s_b*, weights *w_b* = (1/*s_b*²) / Σ(1/*s*²) over the bins the year
has, the level is *L* = Σ *w_b d_b*. Subtracting a mean that a bin helped
form shrinks what is left of it: for bins with independent noise,
Var(*d_b* − *L*)/*s_b*² = *v_b* = 1 − 2*w_b* + Σ(*w*²*s*²)/*s_b*². The
within-year value is therefore (*d_b* − *L*) / (*s_b* √*v_b*), a
studentised residual, with *v_b* held at 0.25 or more. The weights are
leave-one-out as well: otherwise an unusual month inflates its own spread
and weighs itself down.

The tested period is refused if it spans more than one calendar year
(except in `mode="confidence"`), overlaps the historical years, or is
missing more than `max_missing_frac` of the bins, the same completeness
bar historical years must clear. Missing bins are named in a warning and
never count as evidence either way. A warning is also given if the tested
period is sampled more than twice as often as the history.

**Extreme historical values.** After step 7 the fit names any historical
value so far from the rest that it may be an error, with its date and
original value, in a warning, in `fit.extreme_values` and in `summarize`.
It is only a prompt to check: nothing is removed and no result changes.
Each departure from step 6 is divided by the typical spread of its time of
year (the geometric mean over about 5 months), less the year's median
score. A value is named if this score is beyond a Student-t quantile,
Bonferroni-corrected over all values, *and* it stands apart from the
record's own extremes: with the scores in order of size, it lies above a
break where one is at least 1.75 times the next, among the largest 5%.
Without the second condition the warning came up for half to three quarters
of real river records. Performance is in section 4.

**Optional extras on the same null draws:**
- *Sustained departure* (`run_lengths=[k]`): the largest average score over
  k consecutive bins, which must lean one way. It is more sensitive to a
  moderate multi-month shift, and less sensitive to a one-month spike.
  Windows never span a missing or dropped bin.
- *Several years at once* (`mode="confidence"`): years averaged bin by bin
  and compared with averages of the same number of synthetic years. The
  error in the historical medians is shared by all the averaged years, so
  it is not allowed to shrink with averaging.
- *Several periods*: Holm (1979) correction across events (`sequential_test`),
  or a fixed per-check threshold α/horizon (`MonitoringSeries`).

**Whole-year test** (`whole_year=True`; a separate question, not based on
the null draws). "Was the period as a whole high or low?" Each year is
reduced to one number: the mean of its departures from the seasonal
medians, over the tested months, each weighted by 1/spread. The period's
number is compared with the historical ones by a Student-t prediction
interval, with N−1 degrees of freedom, or N−2 with the extra uncertainty of
the slope if a trend was removed. Years averaged with `mode="confidence"`
count as the mean of that many years.
- Spreads are smoothed over about 5 neighbouring months, and a historical
  year is weighted by the spreads of the *other* years. Without these, the
  historical years are fitted too closely and 6–11% of normal years were
  flagged at 5%.
- The weights are 1/spread, not 1/spread² as in step 7. The latter finds an
  equal shift of all months a little more often, but misses more when the
  variable months shift more, as real shifts often do.
- It works for `test_treatment` only, not for the sequential, cumulative or
  monitoring functions.

## 3. Assumptions

The error rates in section 4 hold when:

1. **The historical years are genuinely "normal"** for the question being
   asked: no treatment, no disturbance, and comparable with each other
   (same site, sampling method, laboratory, units; no step changes).
2. **Years are roughly independent** apart from any straight-line trend.
   Multi-year runs (a several-year drought) reduce the effective number of
   years and make the test flag too often.
3. **Any long-term change is roughly a straight line** over the record
   (in logs, if `log_additive`). Curved or stepped changes are not removed.
4. **Dependence within a year is short-range**, spanning a few bins at
   most, so it is carried by the resampled blocks.
5. **Whole-year shifts are not strongly lopsided or heavy-tailed.** This is
   the method's one distributional assumption, and it applies to the
   single annual level only. Section 4 shows the measured cost when it is
   violated.
6. **Measurements are consistent over time.** Non-detects are converted to
   numbers the same way every year, and the sampling frequency of the
   tested period is similar to the history's (enforced below 75%, warned
   above 200%).
7. **Bin values are not strongly skewed or heavy-tailed, and are recorded
   finely enough** (steps well under half a bin's normal spread). Months may
   differ in spread. Section 4, "Harder conditions", shows the cost
   when they are not. `log_additive` deals with skew in positive data.
8. **The analysis settings were fixed before looking at the tested
   period.** Trying several settings or directions and reporting the best
   invalidates the p-value; use `sensitivity_grid` to show stability.

## 4. Validation: measured error rates

How often does the test flag a year that is genuinely normal? Measured by
simulating a site's history from a known process, fitting it, and testing
brand-new years from the same process (so every flag is a false alarm);
3,000 tests per row, spread over 300 simulated histories. Reproduce with
`python tests/calibration_study.py` (about 10 minutes), which also prints
each figure's standard error.

The simulated site has a seasonal cycle, day-to-day noise that persists
for days, and a random whole-year shift. Its months are nearly independent
of each other, about equally variable and close to symmetric; "Harder
conditions" below covers data that are not. As a yardstick, call one **unit**
the typical year-to-year wobble of a single month's value caused by the
day-to-day noise (its standard deviation). "Moderate" whole-year shifts
have a standard deviation of about 1.35 units; "strong" ones about 3.2
units.

**Precision of these figures.** Each rate has a standard error of about
0.5 percentage points (0.8 for the three-year average), so rates within
about 1 point of 5% are consistent with exactly 5%. The figures are
averages over many histories. The rate for any *one* history varies more,
as for any method that estimates "normal" from a sample: for 9 in 10
simulated histories it was between 0% and 13–17% at a nominal 5% with 10
years of history, and between 0% and 12–14% with 20
(`tests/stress_study.py`, section D).

**False-alarm rate at a nominal 5% (α = 0.05):**

| Historical years | No whole-year shifts | Moderate | Strong |
|---|---|---|---|
| 5 | 4.2% | 3.4% | 2.4% |
| 10 | 3.9% | 3.2% | 4.5% |
| 20 | 4.6% | 4.6% | 4.9% |
| 40 | 3.8% | 4.8% | 4.9% |

| Other conditions (10 and 20 years, moderate shifts unless stated) | At α = 0.05 |
|---|---|
| Heavy-tailed whole-year shifts (strong) | 5.1%, 6.1% |
| Strongly skewed whole-year shifts (strong) | 6.7%, 6.1% |
| Real trend present, next year tested | 3.8%, 5.8% |
| Proportional noise, `log_additive` (mild: monthly values vary by about 6%, skewness about 0.2) | 3.9%, 4.8% |
| One grab sample per month | 3.1%, 4.5% |
| Part year tested (Jan–Jun only) | 4.1%, 4.3% |
| Weekly bins (`bin_days=7`) | 4.1%, 4.3% |
| One-sided (`"greater"`) | 4.6%, 4.4% |
| Sustained test, 3 months | 3.9%, 4.8% |
| Three years averaged (`mode="confidence"`) | 4.3%, 5.6% |

**Summary.** With normally distributed whole-year shifts, the test flagged
**2.4%–5.8% of normal years at a nominal 5%**, **5.9%–10.5% at 10%** and
**0.2%–1.8% at 1%**. With strongly skewed or heavy-tailed whole-year
shifts (assumption 5), it flagged up to **6.7% at 5%** and **3.3% at 1%**.
The test is close to its stated rate at 5% and 10%. At 1% it can flag up
to about 3 times more often than stated on this simulated site, and up to
about 7 times with skewed, heavy-tailed or coarsely rounded data (8 times
with 5 years of history; below),
because the extreme tail of any resampling method is limited by the number
of historical years. So a p-value at or below 0.01 is stronger evidence
than one near 0.05, but should not be quoted as a 1% error rate; use α = 0.05 or 0.10 for formal decisions.

**MonitoringSeries** (chance of *ever* flagging a normal year over a
10-year horizon, 5% budget, so α = 0.005 per check; standard error about
1–1.5 points): 2.3%–8.2% with 10 historical years, 5.7%–7.0% with 20,
5.0%–7.5% with 40; in `tests/stress_study.py`, up to 11.1% with 20. Over the **default 20-year horizon** (α = 0.0025 per
check; `tests/stress_study.py`): 12.0% with 20 historical years and 12.4%
with 40 when there are no whole-year shifts, 3.8% and 4.1% with moderate
ones. The per-check threshold is deep in the tail, so expect up to about
two and a half times the stated budget even with a long record; a shorter
horizon is closer to it.

### Harder conditions

The same question for less tidy data. Reproduce with
`python tests/stress_study.py` (about 6 minutes; add `--level equal` for the
"before 0.5.0" columns). One value per month is
simulated directly; **SD** is one month's own year-to-year standard
deviation. Each cell is 400 histories with 200 normal years each; standard
errors are 0.6 points or less. No whole-year shifts unless stated. The last
column is the same data analysed with `level_weighting="equal"`.

| False-alarm rate, 5, 10 and 20 historical years | At α = 0.05 | At α = 0.01 | At α = 0.05 before 0.5.0 |
|---|---|---|---|
| Tidy data | 5.5%, 4.5%, 4.3% | 2.2%, 1.8%, 1.5% | 5.5%, 4.4%, 4.9% |
| Correlation of 0.8 between neighbouring months | 4.0%, 3.3%, 4.6% | 1.0%, 0.8%, 1.2% | 3.4%, 3.0%, 4.8% |
| Moderate whole-year shifts, correlation between years 0.5 | 4.3%, 4.5%, 5.8% | 1.0%, 1.0%, 1.3% | 3.5%, 4.2%, 6.0% |
| Moderate whole-year shifts, correlation between years 0.7 | 4.4%, 5.9%, 7.0% | 1.0%, 1.5%, 1.7% | 3.7%, 5.6%, 7.3% |
| Spread differs 5 times between months | 5.1%, 4.1%, 4.2% | 1.8%, 1.8%, 1.6% | 2.8%, 1.9%, 1.7% |
| Spread differs 10 times between months | 5.6%, 4.2%, 4.4% | 2.4%, 2.1%, 1.7% | 1.6%, 0.7%, 0.3% |
| Spread differs 5 times, moderate whole-year shifts | 4.0%, 3.9%, 4.3% | 0.9%, 0.8%, 0.9% | 2.7%, 3.4%, 4.0% |
| ... shifts larger in the more variable months | 3.5%, 3.0%, 3.3% | 0.9%, 0.7%, 0.7% | 1.5%, 0.4%, 0.2% |
| Heavy-tailed monthly values (t, 3 d.f.) | 7.5%, 7.2%, 6.9% | 4.0%, 5.1%, 4.4% | 7.3%, 7.0%, 7.4% |
| Log-normal, log SD 0.5, default `additive` | 8.4%, 7.5%, 6.4% | 4.2%, 4.9%, 3.7% | 7.8%, 7.1%, 6.6% |
| Log-normal, log SD 1, default `additive` | 11.9%, 8.7%, 6.8% | 8.4%, 7.1%, 4.4% | 10.0%, 8.0%, 6.9% |
| Log-normal, log SD 1, `log_additive` | 4.1%, 4.0%, 4.4% | 1.1%, 1.6%, 1.6% | 4.1%, 3.9%, 5.0% |
| 40% non-detects set to half the limit, `additive` | 6.3%, 6.6%, 5.7% | 2.8%, 3.9%, 3.1% | 6.2%, 6.7%, 5.9% |
| Rounded to steps of 0.25 SD | 1.5%, 5.1%, 4.3% | 0.5%, 2.3%, 1.6% | 1.9%, 5.7%, 4.7% |
| Rounded to steps of 0.5 SD | 0.3%, 11.6%, 6.8% | 0.1%, 6.1%, 3.3% | 0.4%, 12.8%, 8.1% |
| Rounded to steps of 1 SD | 0.1%, 8.1%, 9.6% | 0.0%, 3.2%, 4.5% | 0.2%, 10.6%, 10.8% |

Running both the main and the sustained test and reporting whichever is
significant flagged 4–6% of normal years on tidy data and up to about 13%
in the harder conditions. Choose one in advance.

**Whole-year test** (`tests/stress_study.py`, sections A and F; standard
errors 0.6 points or less):

| False-alarm rate, 5, 10 and 20 historical years | At α = 0.05 | At α = 0.01 |
|---|---|---|
| Tidy data | 4.9%, 4.7%, 6.4% | 0.9%, 0.8%, 1.5% |
| Moderate whole-year shifts | 6.6%, 5.9%, 5.9% | 1.3%, 1.3%, 1.3% |
| ... correlation between years 0.5 | 8.2%, 8.3%, 7.9% | 1.5%, 2.0%, 1.9% |
| ... correlation between years 0.7 | 9.1%, 10.2%, 10.1% | 1.9%, 2.6%, 2.7% |
| Correlation of 0.8 between neighbouring months | 6.8%, 6.2%, 6.8% | 1.3%, 1.4%, 1.6% |
| Spread differs 5 times between months | 4.8%, 5.5%, 5.6% | 0.9%, 1.3%, 1.2% |
| ... with moderate whole-year shifts | 7.1%, 6.3%, 5.2% | 1.9%, 1.4%, 1.0% |
| Heavy-tailed monthly values (t, 3 d.f.) | 5.6%, 6.3%, 6.1% | 1.5%, 2.0%, 2.1% |
| Log-normal, log SD 1, default `additive` | 6.3%, 5.9%, 5.4% | 2.1%, 2.5%, 2.5% |
| Rounded to steps of 0.5 SD | 4.9%, 5.6%, 5.5% | 0.8%, 1.2%, 1.1% |
| Moderate shifts, 30% of months missing | 7.4%, 6.9%, 5.6% | 1.2%, 1.6%, 1.2% |
| No whole-year shifts, 30% of months missing | 5.6%, 2.9%, 3.1% | 1.9%, 0.5%, 0.5% |
| Moderate shifts, January–June only | 5.8%, 5.8%, 5.7% | 1.1%, 1.3%, 1.2% |
| Moderate shifts, three years averaged | 7.4%, 6.3%, 6.4% | 1.4%, 1.6%, 1.4% |
| Moderate shifts, real trend of 0.2 SD a year | 7.5%, 8.9%, 5.3% | 1.5%, 2.1%, 1.1% |
| Moderate shifts, real trend of 1 SD a year | 8.8%, 5.0%, 5.4% | 1.2%, 0.9%, 1.1% |

It copes better than the main test with skewed or rounded data, because
averaging over months evens those out. Its weak point is persistence:
where high and low years come in runs, a normal year can differ from the
record more than the test allows for. Reporting whichever of this and the
main test is significant flagged 5–16% of normal years. Choose one in
advance.

**Warning about extreme historical values** (`tests/stress_study.py`,
section E; 600 simulated histories per cell, 5, 10, 20 and 40 years):

| Share of records | |
|---|---|
| Record without errors gets a warning: tidy data | 0%, 0%, 0%, 0% |
| ... spread differs 5 times between months | 1%, 1%, 0%, 0% |
| ... spread differs 10 times | 2%, 1%, 1%, 0% |
| ... 30% of months missing | 2%, 1%, 0%, 0% |
| ... log-normal, log SD 1, `log_additive` | 1%, 0%, 1%, 0% |
| ... log-normal, log SD 1, default `additive` | 45%, 34%, 29%, 21% |
| One wrong value named: 5 SD off | 13%, 24%, 24%, 21% |
| ... 8 SD off | 54%, 85%, 90%, 92% |
| ... 12 SD off | 92%, 99%, 100%, 100% |

### Real river records

The same questions for real data: 4,510 records (one site, one indicator,
at least 11 nearly complete years between 2004 and 2025) from the North
Island files of LAWA's river water quality monitoring data. Reproduce with
`tests/lawa_study.py`, which says where to download them.

**False alarms.** Nobody knows which real years were normal. So the years of
each record were put in random order and one was tested against others: any
year is then as likely as any other to stand out, and about 5% should be
flagged. In real order (the last year against those before it) some flags
are real changes. 10 and 20 years of history; standard errors in random
order are 0.5 points or less:

| Years flagged | Main test, α = 0.05 | Whole-year test, α = 0.05 | Either, α = 0.05 | Main test, α = 0.01 |
|---|---|---|---|---|
| Random order, `log_additive` | 7.0%, 6.0% | 5.3%, 5.4% | 10.5%, 9.8% | 4.0%, 3.3% |
| Random order, `additive` | 8.2%, 6.3% | 6.1%, 5.8% | 10.9%, 9.4% | 6.1%, 3.8% |
| Real order, `log_additive` | 7.7%, 5.9% | 6.9%, 5.0% | 12.9%, 9.9% | 4.5%, 3.6% |
| Real order, `additive` | 7.4%, 6.7% | 5.8%, 4.0% | 10.0%, 8.1% | 5.7%, 4.0% |

The rates are a little above those for tidy simulated data, and lower with
logs. As in the simulations, do not quote α = 0.01 for the main test.

**Change that can be found** (300 records other than pH, `log_additive`,
from `estimate_power`): if every month doubled, the main test would find it
25% of the time with 10 years of history and 31% with 20; the whole-year
test 60% and 75%. Whole-year shifts were about a fifth of the normal
variation, so at these sites wet and dry years hide less than in the
"moderate" simulations.

**Extreme-value warning** (up to 600 records per cell, 10 and 20 years). An
error was planted by multiplying one random month, or four:

| | Record gets a warning as it is | ×100 named | ×1000 named | Four months ×1000 named |
|---|---|---|---|---|
| `log_additive` | 13%, 10% | 52%, 56% | 72%, 78% | 61%, 69% |
| `additive` | 49%, 42% | 92%, 93% | 99%, 100% | 99%, 99% |
| pH, `additive` | 10%, 6% | 100%, 100% | 100%, 100% | 100%, 100% |

In the unedited data the warning named a pH of 17, −20.7 and 0 and an
*E. coli* count of 23 million. It cannot notice a record that is wrong
throughout: one held the code −999 for every value. With logs, an error
that is within the record's own normal range (turbidity can vary 100-fold)
cannot be told from a real value.

**Records that are mostly non-detects** (years in random order, 10 shuffles;
records in which one value makes up 30% or more of the measurements, 10 and
20 years of history together). "Identical" is the average share, over the
months, of historical values equal to that month's most common one:

| Years flagged | Whole-year test, α = 0.05, 0.01, 0.001 | Main test, α = 0.05, 0.01 |
|---|---|---|
| 80% or more identical, `log_additive` | 9.1%, 5.3%, 3.0% | 9.9%, 8.3% |
| 80% or more identical, `additive` | 8.5%, 6.4%, 5.2% | 9.7%, 8.2% |
| Fewer, `log_additive` | 5.2%, 1.3%, 0.3% | 7.0%, 3.4% |
| Fewer, `additive` | 6.4%, 3.4%, 1.6% | 8.6%, 6.7% |

From 80% the whole-year test gives a warning. Its smallest p-values are the
problem: 30 to 50 times too many normal years reached 0.001. The main test
is not reliable for such records either; the fit's warning about identical
values applies to it.

Source: LAWA (Land, Air, Water Aotearoa, www.lawa.org.nz) and the regional
and unitary councils and Earth Sciences New Zealand that supplied the data;
published 28 October 2026, CC BY 4.0. Filtered and analysed here; the
sources have not endorsed this analysis.

**Earlier versions.** Versions 0.5.0 to 0.7.2 give the same main-test results.
Versions 0.4.0 and 0.4.1 were close to their stated rate only when months were about equally variable; otherwise they flagged too few
years and missed changes in quiet months (last column above). Version 0.3.0 flagged 3.4%–7.1% at a nominal 5% and
up to 4.2% at a nominal 1%; version 0.2.0 flagged 2.7%–16.1% and up to
12.6%. Results from earlier versions should be re-run (`CHANGELOG.md`).

**Power** (chance of flagging a year that really changed, α = 0.05,
units as above; 1,000 tests per cell):

| Historical years, whole-year shifts | Whole year +2 units | Whole year +4 units | May–Jun +4 units | May–Jun +8 units |
|---|---|---|---|---|
| 10, none | 43% | 93% | 46% | 94% |
| 10, moderate | 13% | 42% | 16% | 60% |
| 20, none | 61% | 100% | 72% | 100% |
| 20, moderate | 20% | 59% | 29% | 89% |

A change that lifts the whole year is hard to tell apart from a naturally
wet or dry year, especially with a short record. Use `estimate_power` on
your own fit for your own numbers.

**What costs power** (`tests/stress_study.py`; 10 and 20 historical years,
α = 0.05). "Annual-mean t" is a much simpler test, a Student-t prediction
interval for the year's unweighted mean, for comparison:

| Change | Main test | Main test before 0.5.0 | Sustained, 3 months | Annual-mean t | Whole-year test |
|---|---|---|---|---|---|
| Whole year +1 SD, no whole-year shifts | 14%, 18% | n/a | 21%, 36% | 85%, 90% | 84%, 89% |
| ... spread differs 5 times (+1 = the average month's SD) | 23%, 36% | n/a | 41%, 75% | 60%, 68% | 85%, 92% |
| ... spread differs 10 times | 38%, 56% | n/a | 74%, 94% | 40%, 49% | 88%, 95% |
| Whole year +2 SD, no whole-year shifts | 45%, 63% | 45%, 65% | 78%, 97% | 100%, 100% | 100%, 100% |
| Whole year +2 SD, moderate whole-year shifts | 14%, 20% | 13%, 20% | 16%, 22% | 24%, 26% | 25%, 28% |
| Whole year +4 SD, no whole-year shifts | 94%, 100% | 90%, 100% | 100%, 100% | 100%, 100% | 100%, 100% |
| ... with one +5 SD outlier in the history | 82%, 94% | 78%, 94% | 99%, 100% | 100%, 100% | 100%, 100% |
| ... with one +8 SD outlier | 59%, 70% | 58%, 73% | 94%, 100% | 100%, 100% | 100%, 100% |
| ... with one +15 SD outlier | 15%, 43% | 17%, 47% | 70%, 93% | 100%, 100% | 100%, 100% |
| July only, +4 of July's own SD, equal spread | 31%, 53% | 30%, 55% | 17%, 31% | 17%, 19% | 18%, 20% |
| ... spread differs 5 times, July the quietest | 29%, 50% | 18%, 34% | 15%, 26% | 6%, 6% | 13%, 13% |
| ... spread differs 10 times, July the quietest | 28%, 55% | 4%, 9% | 14%, 32% | 6%, 6% | 12%, 13% |

The main test looks for the most unusual single month. It is the better
choice for a change in one or a few months. For a modest shift of the
whole year, `whole_year=True` is far more sensitive, provided wet and dry
years are not large at the site. Where they are, a modest shift looks like
an ordinary wet or dry year and no test on one site can find it reliably
(second row for +2 SD).

## 5. Limitations

- **Unusual is not caused.** Without a control site the test cannot
  separate an intervention from a coincident cause (weather, flow, an
  upstream event). Check the obvious alternatives before attributing a
  result.
- **Not significant is not "no change".** It means no change was
  detected. Report power (`estimate_power`) alongside a non-significant
  result; with a short record, only large changes are detectable.
- **Short records.** Below about 10 years only large changes are
  detectable. The false-alarm rate stays near or below the stated rate on
  reasonably symmetric data, because the Student-t step widens the null (with
  skewed data and 5 years it reached 12%), but the method cannot create
  information the record does not hold.
- **Outliers in a short record.** Each historical month appears in about
  1 in N synthetic years. With about 20 years or fewer, one extreme value
  is therefore in 5% or more of them and sets the critical value, which can
  hide a real change (section 4); with 40 years the effect was negligible.
  This is right if such values are part of normal, and wrong if the value
  is an error, so check the values the fit names (section 2). An error of
  about 5 SD or less is usually not named (section 4).
- **Skewed, heavy-tailed or coarsely rounded data.** Too many false alarms,
  most of all at α = 0.01 (section 4). Use `log_additive` for skewed
  positive data. No setting corrects coarse rounding.
- **Whole-year test and runs of high or low years.** If neighbouring years
  tend to be alike it flags 8–10% at a nominal 5%. A real trend too weak to
  be detected has the same effect (up to 9%). With months missing from the
  history and no wet and dry years it is cautious instead (about 3% with 10 years or more).
- **Records that are mostly non-detects.** Where 80% or more of the
  historical values are identical, past years barely differ and a trivial
  change can look highly significant, most of all in the whole-year test,
  which then warns (section 4). Another method, such as comparing the share
  of detects, suits such data better.
- **Projecting a trend.** A removed trend is projected to the tested
  year. The further past the record, the more the answer depends on that
  projection. When the removed trend was not real, the false-alarm rate at
  a nominal 5% was 4–14% one year past the record, 4–23% five years past and
  4–31% ten years past, highest with strong whole-year shifts (warned beyond 5
  years; `tests/stress_study.py`, section D). A real trend that was too weak to detect
  and so not removed makes distant years look unusual, which is correct if
  the question is change from the historical level. Test years close to
  the record where possible, and show the result with `detrend_mode="none"`
  too.
- **Calendar years.** Periods are calendar years (January–December).
  A part year is fine; a water year spanning two calendar years must be
  tested as two parts or as separate events.
- **One site, one variable.** Several variables or sites are separate
  tests; correct across them (e.g. `holm_bonferroni`) rather than
  reporting the smallest p-value.
- **Monte Carlo p-values** vary slightly with the random seed; the
  smallest attainable value is 1/(`n_bootstrap` + 1). Always report the
  seed.

## 6. What is established and what is new

Every component is standard, published statistics:

| Component | Reference |
|---|---|
| Mann-Kendall trend test; Sen's slope | Mann (1945); Kendall (1975); Sen (1968); Hirsch, Slack & Smith (1982); Helsel et al. (2020) |
| Inverse-variance weighted mean; studentised residuals | Cochran (1954); Cook & Weisberg (1982) |
| Median and MAD | Rousseeuw & Croux (1993) |
| Block bootstrap for dependent data | Künsch (1989); Politis & Romano (1992) |
| Blocks matched to the same season | Politis (2001); Dudek, Leśkow, Paparoditis & Politis (2014) |
| Monte Carlo p-value (b+1)/(B+1) | Davison & Hinkley (1997); Phipson & Smyth (2010) |
| Max-T simultaneous test and band | Westfall & Young (1993) |
| Prediction distribution for a new observation | Hahn & Meeker (1991) |
| Holm step-down correction | Holm (1979) |

**Closest established practice.** Comparing a site's new data with its own
history is the idea behind the *intrawell* prediction limits and control
charts of the US EPA Unified Guidance for groundwater monitoring (USEPA
2009). tide_lite asks the same kind of question, but allows for a seasonal
cycle, a trend, whole-year shifts and dependence between months without
assuming the data follow a bell curve, and reports which months differed.

**What is new** is the combination, tailored to "was this year unusual for
this site": the leave-one-year-out scoring of historical years, the
separate treatment of the annual level with a Student-t prediction step,
and the single max-T decision that ties the p-value, the flagged months
and the plotted band together. To our knowledge this combination has not
been published as a single procedure, so it has not been peer-reviewed as
a whole. Instead, this repository provides a reproducible simulation
study with measured error rates under a range of conditions (section 4),
and a test suite (`tests/`) that checks each step.

## 7. Using a result as evidence

A reviewer or opposing expert can reasonably ask the questions below.
tide_lite is designed so that each has a documented answer.

| Question | Answer |
|---|---|
| Is the method testable, and what is its error rate? | Yes: section 4, reproducible with `tests/calibration_study.py` and `tests/stress_study.py`. |
| Are its parts published and peer-reviewed? | Yes, each component (section 6). The combination is not (section 6). |
| Is it standard practice? | The approach follows established intrawell comparison (section 6); the implementation is specific to this package. |
| Were the settings chosen after seeing the answer? | Record settings, alternative and alpha before the analysis (assumption 8). `sensitivity_grid` shows whether other reasonable settings change the answer. |
| Can the number be reproduced? | Yes, exactly: section 8. |
| Were the historical years really normal? | A matter of site knowledge, not statistics (assumption 1). Document why each year was included. |
| Does "significant" prove the activity caused it? | No (section 5). |

Admissibility rules differ between jurisdictions. Have the analysis
reviewed by a qualified statistician when it matters.

## 8. Reproducing a result

A result is fully reproducible from: the input data, the tide_lite
version, every `TideConfig` setting, the mode and alternative, and the
random seed (`rng=`). `summarize(fit, result)` prints all of these plus a
fingerprint of the fit, which changes if any setting or any binned
historical value changes (a raw measurement that leaves its bin's median
unchanged has no effect on the result or the fingerprint). Before 0.4.1
it covered only each bin's median and spread. Two runs with the same inputs and seed give identical
numbers.

## References

- Cochran, W.G. (1954). The combination of estimates from different experiments. *Biometrics* 10(1), 101–129.
- Cook, R.D. & Weisberg, S. (1982). *Residuals and Influence in Regression*. Chapman & Hall.
- Davison, A.C. & Hinkley, D.V. (1997). *Bootstrap Methods and their Application*. Cambridge University Press.
- Dudek, A.E., Leśkow, J., Paparoditis, E. & Politis, D.N. (2014). A generalized block bootstrap for seasonal time series. *Journal of Time Series Analysis* 35(2), 89–114.
- Hahn, G.J. & Meeker, W.Q. (1991). *Statistical Intervals: A Guide for Practitioners*. Wiley.
- Helsel, D.R., Hirsch, R.M., Ryberg, K.R., Archfield, S.A. & Gilroy, E.J. (2020). *Statistical Methods in Water Resources*. USGS Techniques and Methods 4-A3.
- Hirsch, R.M., Slack, J.R. & Smith, R.A. (1982). Techniques of trend analysis for monthly water quality data. *Water Resources Research* 18(1), 107–121.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics* 6(2), 65–70.
- Kendall, M.G. (1975). *Rank Correlation Methods*, 4th ed. Griffin.
- Künsch, H.R. (1989). The jackknife and the bootstrap for general stationary observations. *Annals of Statistics* 17(3), 1217–1241.
- Mann, H.B. (1945). Nonparametric tests against trend. *Econometrica* 13(3), 245–259.
- Phipson, B. & Smyth, G.K. (2010). Permutation p-values should never be zero. *Statistical Applications in Genetics and Molecular Biology* 9(1), Article 39.
- Politis, D.N. (2001). Resampling time series with seasonal components. *Proceedings of the 33rd Symposium on the Interface of Computing Science and Statistics*.
- Politis, D.N. & Romano, J.P. (1992). A circular block-resampling procedure for stationary data. In *Exploring the Limits of Bootstrap*, Wiley, 263–270.
- Rousseeuw, P.J. & Croux, C. (1993). Alternatives to the median absolute deviation. *Journal of the American Statistical Association* 88(424), 1273–1283.
- Sen, P.K. (1968). Estimates of the regression coefficient based on Kendall's tau. *Journal of the American Statistical Association* 63(324), 1379–1389.
- USEPA (2009). *Statistical Analysis of Groundwater Monitoring Data at RCRA Facilities: Unified Guidance*. EPA 530/R-09-007. US Environmental Protection Agency, Office of Resource Conservation and Recovery.
- Westfall, P.H. & Young, S.S. (1993). *Resampling-Based Multiple Testing*. Wiley.
