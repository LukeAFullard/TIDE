# Changelog

## 0.7.2

**Results are unchanged**: the same p-values and fingerprints as 0.7.1.

- **The whole-year test warns when 80% or more of the historical values are
  identical**, usually non-detects. In a screen of real river records one
  such record gave p = 0.0000000001 for a 7% change. `summarize` says so
  too, and so does `estimate_power(..., test="whole_year")`. `fit.identical_share`
  holds the share for each bin.
- METHODS.md section 4 gives the false-alarm rates for such records
  (`tests/lawa_study.py --only D`). The main test is not reliable for them
  either, as the existing warning about identical values says.

## 0.7.1

**Results are unchanged**: the same p-values and fingerprints as 0.7.0.

- **The warning about extreme historical values is stricter.** Tried on real
  river records, it came up for 47–82% of them, too many to be of use. A
  value must now also stand clearly apart from the record's own extremes.
  With `log_additive`, 10–13% of records get a warning (53–73% before), and
  72–78% of planted unit errors (×1000) are still named. Smaller errors are
  named less often than before (METHODS.md section 4).
- **New evidence from real data**: false-alarm rates, power and the warning
  on 4,510 river records (METHODS.md section 4, `tests/lawa_study.py`).

## 0.7.0

**Existing results are unchanged**: the same p-values and fingerprints as
0.6.0. Saved monitoring state from 0.5.0 and 0.6.0 loads as before.

- **New: a test for the year as a whole**,
  `test_treatment(..., whole_year=True)`. The main test looks for the most
  unusual month and often misses a modest shift of every month. With 10
  years of history and no wet and dry years, a shift of 1 SD was found 84%
  of the time (main test 14%). With wet and dry years a modest shift
  remains hard to find. `result.whole_year` holds the p-value, the shift and
  its interval; `summarize` reports it on its own line.
- It flags 4–7% of normal years at a nominal 5%, and up to 10% where
  neighbouring years are alike (METHODS.md section 4).
- `estimate_power(..., test="whole_year")` gives its power.

## 0.6.0

**Results are unchanged**: the same p-values and fingerprints as 0.5.0.
Saved monitoring state from 0.5.0 loads as before.

- **The fit names extreme historical values to check.** In a record of about
  20 years or fewer, one wrong value can hide a real change, and nothing
  said so. Such values are now listed in a warning, in `fit.extreme_values`
  and in `summarize`. Nothing is removed. With 10 years of history it named
  96% of values 8 SD off, and warned about 4% of tidy records (METHODS.md
  section 4).
- The tests run automatically on every pull request, on Python 3.10 with the
  oldest supported versions of each dependency and on 3.12 and 3.14 with the
  latest.

## 0.5.0

**P-values change. Re-run results produced with earlier versions**,
especially where some months are much more variable than others.

### Method change

- **The annual level weights each month by its precision.** It was a plain
  mean over months, so the noise of the most variable months set it. That
  noise was then added to every month of the synthetic years and swamped the
  quiet ones. Each month now counts by 1/spread², and what is left of each
  month is corrected for its own share in the level (METHODS.md section 2,
  step 7). Measured with 10 and 20 years of history:

  | | 0.4.1 | 0.5.0 |
  |---|---|---|
  | Normal years flagged at 5%, months differing 5 times in spread | 1.9%, 1.7% | 4.1%, 4.2% |
  | ... 10 times | 0.7%, 0.3% | 4.2%, 4.4% |
  | Real change found in the quietest month (4 SD), 5 times | 18%, 34% | 29%, 50% |
  | ... 10 times | 4%, 9% | 28%, 55% |

  Where months are about equally variable, error rates and power are nearly
  the same as before. One cost: the sustained test finds somewhat fewer
  single-month changes and moderate whole-year shifts.
- `TideConfig(level_weighting="equal")` gives the previous method exactly,
  with the same fingerprint as 0.4.1.

### Monitoring already under way

State saved before 0.5.0 will not load against a fit with the new default.
To continue that horizon as committed, refit with
`TideConfig(..., level_weighting="equal")`; the error message says so. Or
keep the old file as the record of the checks so far and start a new series.

### Not solved

One extreme value in a record of about 20 years or fewer can still hide a
real change. It acts through the resampled month patterns, not the annual
level. Coarse rounding and strong skew still raise the false-alarm rate.

### Documentation

- All error rates and power figures re-measured; `tests/stress_study.py`
  gains 5-year records, more cases, `--level equal` for comparison, and a
  section on projecting a false trend, whose published false-alarm rates
  were too narrow (4–31% ten years past the record, not 16–29%).

## 0.4.1

Two defects fixed and the documentation corrected after a further audit.
**The method is unchanged**: valid data gives the same p-values as 0.4.0.

### Defects fixed (each has a regression test)

- **Invalid numbers could produce a confident YES.** One infinite value in
  the history, or a historical year left with no usable bins (possible only
  with a high `max_missing_frac`), made the null undefined, and a normal
  year was then reported at the smallest possible p-value. Infinite values
  are now refused, such a year is dropped and reported, and an undefined
  null raises an error.
- **The fit fingerprint missed some changes to the data.** It covered only
  each bin's median and spread, so a historical value that moved neither
  could change the p-value unseen. It now covers every binned value.
  Fingerprints therefore differ from those printed by 0.4.0. Monitoring
  state saved by earlier versions still loads, with a warning, and gets the
  new fingerprint when saved again.

### Documentation

- New `tests/stress_study.py` measures error rates and power on data less
  tidy than the calibration study's: skew, rounding, unequal months,
  outliers, persistence. Results are in `METHODS.md` section 4, with new
  entries in sections 3 and 5.
- Corrected claims: the calibration study's "skewed" case was barely
  skewed; the test as a whole is not robust to outliers; the false-alarm
  rate at a stated 1% can reach about 7%, not 3%, on skewed or rounded
  data; monitoring over the default 20-year horizon, not measured before,
  can reach about 15% for a 5% budget.

## 0.4.0

A further independent audit re-ran the calibration study and tested each
part of the method separately. **Re-run results produced with 0.3.0**:
p-values change slightly. Saved `MonitoringSeries` state from 0.3.0
will not load against a fit with the new default: to continue that
horizon exactly as committed, refit with `TideConfig(...,
pool_window_radius=1)`; otherwise keep the old file as the record of the
checks so far and start a new series. The error message says so, and
saved state now records the tide_lite version. Measured false-alarm rates at a stated 5% went from 3.4%–7.1%
(0.3.0) to 2.6%–6.6%; at a stated 1%, from up to 4.2% to up to 3.3%;
three years averaged (`mode="confidence"`), from 7.5%–8.3% to 4.2%–5.8%.

### Method change

- **Each month is represented once in every synthetic year.** Blocks were
  borrowed from up to one bin either side of the slot they filled
  (`pool_window_radius=1`). They could not reach past January or December,
  so those months' own variability appeared only about 0.6 times per
  synthetic year, and their neighbours' 1.2 times. The default is now
  `pool_window_radius=0`. On identical simulated data this lowered the
  false-alarm rate in every condition tested, at a cost of 0–4 points of
  power.

### Defects fixed (each has a regression test)

- A sustained-departure window could jump over a month dropped from the
  fit (e.g. May, July, August) and be reported as consecutive months.
- A tested period sampled much more often than the history (e.g. daily
  sensor data against monthly grab samples) was compared silently; it now
  warns.
- A removed trend projected far past the record was used silently. When
  the removed trend was not real, false alarms at a nominal 5% reached
  16–29% ten years past the record. It now warns beyond 5 years, and
  `METHODS.md` documents the effect.
- `summarize` printed a p-value at its floor as if exact (`p = 0.0005`);
  it now says `p <= 0.0005`. The answer line now says what "NO" means (no
  departure was detected), names averaged years as an average, and notes
  that a removed trend continuing counts as normal.

### Documentation

- `METHODS.md`: every screening and refusal rule is now listed; error
  rates re-measured on twice as many trials, with their standard errors;
  the US EPA Unified Guidance is cited as the closest established
  practice; new section "Using a result as evidence".
- `tests/calibration_study.py` prints the standard error of each rate.

## 0.3.0

An independent audit re-measured the method's error rates instead of
relying on earlier documentation. It found that 0.2.0 flagged normal years
far more often than stated in common conditions. **Re-run any result
produced with 0.2.0.** Measured false-alarm rates at a stated 5% went from
2.7%–16.1% (0.2.0) to 3.4%–7.1% (0.3.0); at a stated 1%, from up to 12.6%
to up to 4.2%. Details are in `METHODS.md` section 4, and the study that
measures them is `tests/calibration_study.py`.

### Method changes (why the numbers changed)

- **Leave-one-year-out scoring.** Historical years were scored against a
  median and spread that they themselves helped estimate, which made them
  look more ordinary than a genuinely new year. Each is now scored against
  the other years only.
- **Whole-year shifts in the null.** Wet and dry years were averaged away
  when synthetic years were stitched together, so the null was too narrow
  whenever such shifts exist. A separate annual-level step (Student-t
  prediction) now puts them back.
- **One decision for the p-value, the flagged months and the plot.**
  Months are flagged with a single-step max-T rule against the same
  critical value as the overall p-value, replacing Holm across months. The
  two could previously disagree. `plot_envelope` now draws that critical
  value as the band, so the line leaving the band means p ≤ alpha.
- **Sustained test** now requires a consistent direction (the average
  score over the window), so two high months followed by two low ones no
  longer count as a sustained departure.

### Defects fixed (each has a regression test)

- Months missing from the treatment period were still included in the
  null's maximum, making p-values too large (warning said otherwise).
- The trend test used raw yearly medians, so a year missing its summer
  looked like a trend step. It now uses seasonal anomalies.
- The default trend year ignored the treatment data's own date (a 2020
  period on a 2000–2014 trend was projected to 2015). It is now read from
  the dates; `year_index` is no longer required anywhere.
- Confidence mode logged the average instead of averaging the logs (a set
  of typical years scored p=0.005), and projected the trend to one year for
  all averaged years.
- A partially covered bin (e.g. 1 day of a 30-day bin) was compared with
  full bins; normal half-years were flagged about 30% of the time. Bins
  with less than 75% of their usual measurements now count as missing.
- Bins with almost no history could produce the smallest possible p-value.
- Text values such as `<0.5` were silently dropped (biasing records
  upward); they now raise an error.
- A treatment year that was also in the history was compared with itself;
  now an error.
- Sequential events in the same year were not detected; now an error.
- `sensitivity_grid` gave each row different random numbers (so rows
  differed by chance) and stopped entirely on one failing variant.
- Monitoring state could be reloaded against a different fit, silently
  changing the baseline part-way through a horizon.
- `<` and `<=` were used inconsistently for significance; now `p <= alpha`
  everywhere.

### Other changes

- Default bins are calendar months (`bin_days="month"`), which match
  monthly sampling. With fixed-length bins, a short leftover at the end of
  the year is merged into the last bin (30-day bins give 12 bins, not 13).
- New: `alternative="greater"/"less"`, `summarize()`,
  `significance_band()`, `critical_value()`, `fit.fingerprint()`,
  `TideConfig.min_bin_coverage`, `n_bins_for()`.
- The warning about high between-year variance was removed (the method
  now accounts for it); `between_year_var_frac` remains as a diagnostic
  of how hard whole-year changes are to detect.
- Documentation rewritten; `METHODS.md` added.
