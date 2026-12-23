# tide_lite

**Was this period unusual compared with the site's own normal years?**

You have a record of measurements from one site (water quality, air
quality, flows, anything measured through the year) and a period you want
to ask about: the year after a discharge started, a restoration, a
pollution event, or simply this year. tide_lite compares that period with
the site's own history, allowing for:

- **the seasons**: January is only ever compared with January;
- **a steady long-term trend**, if the record has one;
- **ordinary year-to-year variation**, such as wet and dry years;

and it does not assume the data follow a bell curve (but strong skew has a
cost with the default settings; see below).

```python
from tide_lite import fit_historical, test_treatment, summarize, plot_envelope

fit    = fit_historical(history_df, date_col="date", value_col="value")
result = test_treatment(fit, this_year_df, rng=42)      # rng: seed, for reproducibility

print(summarize(fit, result))                           # plain-language answer
plot_envelope(fit, result).figure.savefig("result.png")
```

`summarize` answers in words: whether the period was outside the normal
range, which months, by how much, what caveats apply to your data, and the
exact settings needed to reproduce the result.

## Is this a compliance test?

It answers **"did this site change from its own normal?"** That is the
question behind conditions such as "no significant change from baseline"
or "no more than minor effects". It does **not** check values against a
fixed limit or guideline; compare with the limit directly for that. Two
cautions apply to every result:

- **Unusual is not the same as caused by an activity.** Check other
  explanations (weather, flow, upstream events, changes of method).
- **"Not significant" means "no change detected", not "no change".** A
  short or noisy record can only detect large changes; `estimate_power`
  tells you how large.

## Four ways to use it

| You want to know | Use |
|---|---|
| Was this one period unusual? | `test_treatment` |
| Which of several separate years were unusual? (corrected for testing several) | `sequential_test` |
| After a known event, is its effect still visible, year by year? | `cumulative_test` + `first_recovery` |
| Each new year as it arrives, with an approximate false-alarm budget over many years | `MonitoringSeries` (needs 20+ years of history) |

Also: whether the year as a whole was high or low (`whole_year=True`),
which months (`bin_significant`), a sustained multi-month departure
(`run_lengths=[3]`), one-sided questions such as "higher than normal?"
(`alternative="greater"`), detectable effect size (`estimate_power`), and
stability under other reasonable settings (`sensitivity_grid`).

## How much can you trust it?

Measured by simulation (`tests/calibration_study.py`): with 5–40 years of
history, the test flagged **2.4%–6.7% of genuinely normal years at a
stated 5%**. That covers whole-year shifts, trends, monthly grab samples,
part years and averages of several years. Months that differ 5–10 times in
variability gave 3.0%–5.6% (`tests/stress_study.py`).

On 4,510 real river records ([LAWA](https://www.lawa.org.nz) data for New
Zealand's North Island), with the years put in random order so that about 5%
should be flagged, the main test flagged 6.0%–7.0% with `log_additive` and
6.3%–8.2% without logs; the whole-year test 5.3%–5.4% and 5.8%–6.1%
(`tests/lawa_study.py`).

Real records can be less tidy than simulated ones. The main cautions:

- **Strongly skewed data** analysed without logs: up to 9% flagged at a
  stated 5% (12% with only 5 years of history). Use `detrend_mode="log_additive"` for skewed positive data
  (about 4%).
- **Coarsely rounded data** (steps of half a month's normal spread or
  more): 7–12% flagged with 10–20 years.
- **One extreme value in a history of about 20 years or fewer** can hide a
  real change. The fit warns and names such values; check them for errors.
- **A modest shift of the whole year** is not what the main test is best at;
  it looks for the most unusual month. If that is your question, decide so
  in advance and use `whole_year=True`: with 10 years of history it found a
  shift of 1 SD in every month 84–88% of the time (main test 14–38%) when
  there are no wet and dry years. When there are, neither test can find a
  modest shift. On the real river records above, a doubling of every month
  would be found 60–75% of the time (main test 25–31%). It flags 4–7% of
  normal years at a stated 5%, up to 10% where high and low years come in
  runs and 9% with a weak trend.

Details, assumptions and limitations are in `METHODS.md`, which also sets
out what a reviewer or court is likely to ask about a result (section 7).

## Install and check

```
pip install -e .                  # numpy, pandas, scipy, matplotlib
python examples/run_example.py    # tutorial on synthetic data; writes example plots
python -m pytest tests/ -q        # 84 checks, about 45 seconds
```

## Documents

| File | For |
|---|---|
| `QUICKSTART.md` | A first result in 5 minutes |
| `USER_GUIDE.md` | Preparing data, choosing settings and modes, reading results, troubleshooting |
| `METHODS.md` | Every step of the method, its assumptions, measured error rates, references |
| `CHANGELOG.md` | What changed between versions (re-run results from earlier versions) |
| `examples/run_example.py` | Every feature, end to end, on synthetic data |

## Layout

```
tide_lite/
  engine.py       fit_historical, test_treatment, bins, band, trend tests
  controllers.py  sequential_test, cumulative_test, first_recovery
  monitoring.py   MonitoringSeries
  power.py        estimate_power, sensitivity_grid
  plotting.py     one plot per mode
  report.py       summarize
tests/
  test_engine.py         statistical behaviour of the method
  test_regressions.py    one test per implementation defect found in audits
  test_monitoring.py     MonitoringSeries
  calibration_study.py   the simulation study behind METHODS.md section 4
  stress_study.py        the same for less tidy data (skew, rounding, outliers)
  lawa_study.py          the same on real river records (download needed)
```
