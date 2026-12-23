"""
Regression tests: one per implementation defect found in audits, each named
for the wrong answer it prevents. Every one of these failed on the code as
it was before the fix. Separate from test_engine.py (does the METHOD behave
statistically?) because these check the IMPLEMENTATION never hands back a
confident wrong number. Run with `pytest tests/test_regressions.py -v`.
"""

import os
import sys
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import pytest

import tide_lite.engine as E
from tide_lite import (
    TideConfig, fit_historical, test_treatment, bin_significant, get_envelope,
    holm_bonferroni, sens_slope, estimate_departure_recovery, significance_band,
    SequentialEvent, sequential_test, CumulativeWindow, cumulative_test,
    first_recovery, MonitoringSeries, sensitivity_grid, plot_sequential, summarize,
)
from tests.test_engine import make_year, make_fit, next_year

warnings.simplefilter("ignore", UserWarning)


def _trending_year(rng, year, slope=0.5, start=2000, n_days=365, sd=0.8):
    days = np.arange(1, n_days + 1)
    values = (10.0 + slope * (year - start) + 3.0 * np.sin(2 * np.pi * (days - 60) / 365)
              + rng.normal(0, sd, n_days))
    return pd.DataFrame({"date": pd.date_range(f"{year}-01-01", periods=n_days, freq="D"),
                         "value": values})


def _trending_fit(years, slope=0.5, seed=0, n_bootstrap=200):
    rng = np.random.default_rng(seed)
    hist = pd.concat([_trending_year(rng, y, slope) for y in years], ignore_index=True)
    return fit_historical(hist, "date", "value", TideConfig(n_bootstrap=n_bootstrap)), rng


# ---------------------------------------------------------------------------
# Missing treatment data
# ---------------------------------------------------------------------------

def test_missing_treatment_bins_are_not_significant():
    """Bins with no data once scored at the SMALLEST possible p-value
    (NaN >= null is False for every draw)."""
    fit, rng = make_fit(seed=7, n_years=12, n_bootstrap=500)
    truncated = make_year(rng, next_year(fit))
    truncated = truncated[truncated["date"].dt.month <= 8]   # days <= 243 of 30-day bins:
    with warnings.catch_warnings(record=True) as caught:     # bins 1-8 full, bin 9 has 3 days
        warnings.simplefilter("always")
        r = test_treatment(fit, truncated, rng=rng)
    assert any("No treatment data in bins" in str(w.message) for w in caught)
    assert r.missing_bins.sum() == 4                         # 9 (too thin) + 10-12 (empty)
    assert np.all(np.isnan(r.bin_p_values[r.missing_bins]))
    assert np.all(np.isnan(r.bin_p_adjusted[r.missing_bins]))
    assert not bin_significant(r)[r.missing_bins].any()


def test_null_uses_only_the_bins_the_treatment_has():
    """The warning said the p-value was based on the bins with data, but the
    null's maximum was still taken over ALL bins, a stricter bar than the
    observed statistic faced (a silently wrong, too-large p-value)."""
    fit, rng = make_fit(seed=17, n_years=12, n_bootstrap=400)
    t = make_year(rng, next_year(fit), effect=1.0)
    t = t[t["date"].dt.month <= 8]
    r = test_treatment(fit, t, rng=123)
    x0 = [float(next_year(fit) - fit.first_year)]
    null = E._null_scores(fit, 400, np.random.default_rng(123), x0)
    expected = np.abs(null[:, ~r.missing_bins]).max(axis=1)
    assert np.allclose(r.null_max_stats, expected)


def test_sustained_test_ignores_windows_containing_missing_bins():
    fit, rng = make_fit(seed=8, n_years=12, n_bootstrap=500)
    t = make_year(rng, next_year(fit))
    t = t[t["date"].dt.month <= 8]
    r = test_treatment(fit, t, run_lengths=[3], rng=rng)
    s = r.sustained[3]
    assert np.isfinite(s.test_statistic)
    assert s.p_value > 1.5 / (r.n_reference + 1)
    idx = [list(r.bins).index(b) for b in s.window_bins]
    assert not r.missing_bins[idx].any()


def test_treatment_period_too_sparse_is_rejected():
    fit, rng = make_fit(seed=9, n_years=12, n_bootstrap=200)
    sparse = make_year(rng, next_year(fit))
    sparse = sparse[sparse["date"].dt.month <= 4]            # 8 of 12 bins absent
    with pytest.raises(ValueError, match="missing"):
        test_treatment(fit, sparse, rng=rng)


# ---------------------------------------------------------------------------
# Historical data screening
# ---------------------------------------------------------------------------

def test_bins_with_too_little_history_are_dropped():
    """A bin with data in only a couple of historical years gave a median
    and MAD from 1-2 values (or NaN), which could score a treatment value
    there at the minimum p-value."""
    rng = np.random.default_rng(20)
    years = []
    for i in range(12):
        y = make_year(rng, 2000 + i)
        if i >= 2:
            y = y[y["date"].dt.month != 12]                    # December sampled in 2 years only
        years.append(y)
    fit = fit_historical(pd.concat(years), "date", "value", TideConfig(n_bootstrap=200))
    assert 12 not in fit.bins
    assert any(b == 12 for b, _ in fit.bins_dropped)
    r = test_treatment(fit, make_year(rng, 2012, effect=0.0), rng=1)
    assert len(r.bins) == 11


def test_non_numeric_values_raise():
    """'<0.5' style censored results were silently dropped, biasing the record up."""
    rng = np.random.default_rng(21)
    df = make_year(rng, 2000)
    df["value"] = df["value"].astype(object)
    df.loc[5, "value"] = "<0.5"
    with pytest.raises(ValueError, match="not numbers"):
        fit_historical(df, "date", "value")


def test_partial_bins_are_not_compared_with_full_ones():
    """A treatment period ending on 30 June put ONE day into the 30-day bin
    starting 30 June; a one-day 'median' is far noisier than the 30-day
    medians it was compared with, and normal half-years were flagged ~30% of
    the time at a nominal 5%."""
    fit, rng = make_fit(seed=32, n_years=15, n_bootstrap=300)
    half = make_year(rng, next_year(fit))
    half = half[half["date"].dt.month <= 6]                  # 30 June = day 181 = bin 7
    r = test_treatment(fit, half, rng=1)
    assert r.missing_bins[6] and not r.missing_bins[:6].any()


def test_calendar_month_bins_match_monthly_sampling():
    """Monthly samples on the 1st: 30-day bins leave one bin empty and put two
    samples in another; calendar-month bins (the default) do not."""
    dates = pd.date_range("2001-01-01", periods=12, freq="MS")
    df = pd.DataFrame({"date": dates, "value": np.arange(12.0)})
    by30 = E._bin_and_pivot(df, "date", "value", 30, "median")
    bymonth = E._bin_and_pivot(df, "date", "value", "month", "median")
    assert by30.isna().sum().sum() >= 1
    assert bymonth.notna().all().all()


# ---------------------------------------------------------------------------
# Trend handling
# ---------------------------------------------------------------------------

def test_sens_slope_uses_the_time_axis_it_is_given():
    values = np.array([0.0, 1.0, 2.0, 13.0, 14.0])
    assert abs(sens_slope(values, times=values) - 1.0) < 1e-9
    assert sens_slope(values) > 1.2


def test_trend_slope_is_correct_on_a_gapped_record():
    fit, _ = _trending_fit(list(range(2000, 2005)) + list(range(2010, 2015)))
    assert fit.trend["applied"]
    assert 0.40 < fit.trend["slope_per_year"] < 0.60


def test_missing_months_do_not_create_a_trend():
    """The trend test used each year's RAW median, which moves with which
    months a year has; early years missing summer looked like a step up."""
    rng = np.random.default_rng(22)
    years = []
    for i in range(14):
        y = make_year(rng, 2000 + i, ar_noise_sd=0.2)
        if i < 7:
            y = y[~y["date"].dt.month.isin([6, 7, 8, 9])]      # 4 of 12 months missing
        years.append(y)
    fit = fit_historical(pd.concat(years), "date", "value", TideConfig(n_bootstrap=100))
    assert not fit.trend["applied"], f"spurious trend {fit.trend}"


def test_default_year_index_comes_from_the_data_dates():
    """The default used to be 'one year after the record' whatever the data's
    date, so a 2020 period on a 2000-2014 trend was projected to 2015."""
    fit, rng = _trending_fit(range(2000, 2015))
    r = test_treatment(fit, _trending_year(rng, 2020), rng=1)
    assert r.treatment_year_index == 20
    assert r.p_value > 0.05
    assert abs(r.effect_size_trend_adjusted) < 1.0


def test_year_index_for_converts_calendar_years():
    fit, _ = _trending_fit(list(range(2000, 2005)) + list(range(2010, 2015)), seed=1)
    assert fit.year_index_for(2015) == 15 and fit.year_index_for(2000) == 0


def test_treatment_year_inside_the_history_is_rejected():
    fit, rng = make_fit(seed=23, n_years=10)
    with pytest.raises(ValueError, match="also in the historical record"):
        test_treatment(fit, make_year(rng, fit.years_used[3]), rng=1)


def test_envelope_and_effect_size_agree_with_the_p_value_under_a_trend():
    fit, rng = _trending_fit(range(2000, 2015), slope=0.6, seed=4, n_bootstrap=400)
    assert fit.trend["applied"]
    r = test_treatment(fit, _trending_year(rng, 2015, slope=0.6), rng=rng)
    assert r.p_value > 0.05
    band = significance_band(fit, r, 0.05)
    assert not np.any((r.treatment_curve > band["upper"]) | (r.treatment_curve < band["lower"]))
    env = get_envelope(fit, year_index=r.treatment_year_index, rng=rng)
    outside = np.sum((r.treatment_curve > env["upper"]) | (r.treatment_curve < env["lower"]))
    assert outside <= 4
    assert abs(r.effect_size_trend_adjusted) < 1.0
    assert abs(r.effect_size) < 0.6 * len(fit.years_used)


def test_envelope_is_unshifted_when_no_trend_was_applied():
    fit, _ = make_fit(seed=14, n_years=10, n_bootstrap=200)
    assert not fit.trend["applied"]
    a = get_envelope(fit, year_index=None, rng=np.random.default_rng(5))
    b = get_envelope(fit, year_index=99, rng=np.random.default_rng(5))
    assert np.allclose(a["median_curve"], b["median_curve"]) and b["trend_shift"] == 0.0
    with pytest.raises(ValueError):
        get_envelope(fit, method="bootstrapp")


# ---------------------------------------------------------------------------
# Confidence mode (several years averaged)
# ---------------------------------------------------------------------------

def test_confidence_mode_averages_in_log_space():
    """Years were averaged in raw units, then logged: log(mean) > mean(log),
    so a set of perfectly typical years looked systematically high."""
    rng = np.random.default_rng(24)
    hist = pd.concat([make_year(rng, 2000 + i) for i in range(12)], ignore_index=True)
    fit = fit_historical(hist, "date", "value", TideConfig(detrend_mode="log_additive", n_bootstrap=200))
    typical = np.exp(fit.median_curve)
    rows = []
    for year, factor in ((2013, np.e ** 0.5), (2014, np.e ** -0.5)):
        dates = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")
        rows.append(pd.DataFrame({"date": dates, "value": typical[dates.month - 1] * factor}))
    r = test_treatment(fit, pd.concat(rows), mode="confidence", rng=1)
    assert np.allclose(r.treatment_curve, typical, rtol=1e-9)
    assert np.allclose(r.bin_scores, 0.0, atol=1e-9)


def test_confidence_mode_projects_the_trend_to_each_year():
    fit, rng = _trending_fit(range(2000, 2015), seed=25)
    both = pd.concat([_trending_year(rng, 2015), _trending_year(rng, 2016)])
    r = test_treatment(fit, both, mode="confidence", rng=1)
    assert r.treatment_year_index == 15.5
    assert abs(r.effect_size_trend_adjusted) < 0.6
    with pytest.raises(ValueError):
        test_treatment(fit, both, mode="confidence", treatment_year_index=15)


# ---------------------------------------------------------------------------
# Options and thresholds
# ---------------------------------------------------------------------------

def test_misspelled_options_are_rejected():
    fit, rng = make_fit(seed=10, n_years=10, n_bootstrap=100)
    year = make_year(rng, next_year(fit))
    for bad in ("predicton", "Prediction", "confidance"):
        with pytest.raises(ValueError):
            test_treatment(fit, year, mode=bad)
    with pytest.raises(ValueError):
        test_treatment(fit, year, alternative="two_sided")
    for kwargs in ({"detrend_mode": "log"}, {"agg": "avg"}, {"bin_days": 0}, {"bin_days": "week"},
                   {"n_bootstrap": 0}, {"max_missing_frac": 1.0}, {"mk_alpha": 0.0},
                   {"pool_window_radius": -1}):
        with pytest.raises(ValueError):
            TideConfig(**kwargs)


def test_holm_bonferroni_rejects_nan_and_bad_alpha():
    for alpha in (0.0, 1.0, -0.1, 1.5):
        with pytest.raises(ValueError):
            holm_bonferroni(np.array([0.01, 0.2]), alpha=alpha)
    with pytest.raises(ValueError):
        holm_bonferroni(np.array([0.01, np.nan]))


def test_one_significance_rule_everywhere():
    """p exactly equal to alpha is significant in every code path (it was
    `<` in some and `<=` in others)."""
    assert E._le(100 / 2000, 0.05)
    assert list(holm_bonferroni(np.array([0.05]), 0.05)) == [True]


def test_first_recovery_rejects_a_vacuous_rule():
    fit, rng = make_fit(seed=11, n_years=10, n_bootstrap=200)
    rows = cumulative_test(fit, [CumulativeWindow("w0", make_year(rng, next_year(fit), effect=6.0))], rng=rng)
    assert rows[0].significant
    with pytest.raises(ValueError):
        first_recovery(rows, consecutive_required=0)


def test_bin_significant_warns_when_nothing_could_be_flagged():
    fit, rng = make_fit(seed=12, n_years=10, n_bootstrap=15)   # min p = 1/16 > 0.05
    r = test_treatment(fit, make_year(rng, next_year(fit), effect=8.0), rng=rng)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert not bin_significant(r, alpha=0.05).any()
    assert any("Nothing can be flagged" in str(w.message) for w in caught)


def test_monitoring_rejects_a_horizon_it_could_never_flag():
    fit, _ = make_fit(seed=13, n_years=25, n_bootstrap=300)
    with pytest.raises(ValueError, match="cannot flag anything"):
        MonitoringSeries(fit, alpha_total=0.05, n_years_horizon=100)
    for bad in ({"alpha_total": 0.0}, {"alpha_total": 1.0}, {"n_years_horizon": 0}):
        with pytest.raises(ValueError):
            MonitoringSeries(fit, **bad)


# ---------------------------------------------------------------------------
# Controllers, sensitivity grid, monitoring state
# ---------------------------------------------------------------------------

def test_sequential_rejects_overlapping_events():
    fit, rng = make_fit(seed=26, n_years=10, n_bootstrap=100)
    y = make_year(rng, next_year(fit))
    with pytest.raises(ValueError, match="overlap"):
        sequential_test(fit, [SequentialEvent("a", y), SequentialEvent("b", y.copy())])


def test_controllers_are_reproducible_from_a_seed():
    fit, rng = make_fit(seed=15, n_years=10, n_bootstrap=200)
    year = make_year(rng, next_year(fit), effect=0.3)
    ev = [SequentialEvent("a", year)]
    assert sequential_test(fit, ev, rng=42)[0].result.p_value == sequential_test(fit, ev, rng=42)[0].result.p_value
    w = [CumulativeWindow("a", year)]
    assert cumulative_test(fit, w, rng=7)[0].result.p_value == cumulative_test(fit, w, rng=7)[0].result.p_value
    assert len({sequential_test(fit, ev, rng=s)[0].result.p_value for s in range(1, 6)}) > 1


def test_sensitivity_grid_uses_common_random_numbers_and_survives_errors():
    """Each variant used to draw fresh random numbers, so rows differed by
    Monte Carlo noise even when the setting made no difference; and one
    impossible variant crashed the whole grid."""
    rng = np.random.default_rng(27)
    hist = pd.concat([make_year(rng, 2000 + i) for i in range(10)], ignore_index=True)
    hist.loc[hist["date"] < "2000-02-01", "value"] = 0.0      # a month of zeros: no logs
    treat = make_year(rng, 2010, effect=0.5)
    grid = sensitivity_grid(hist, treat, "date", "value", TideConfig(n_bootstrap=300),
                            {"agg": ["median"], "detrend_mode": ["log_additive"]}, rng=5)
    assert grid.loc[0, "p_value"] == grid.loc[1, "p_value"]   # same setting, same seed
    assert "strictly positive" in grid.loc[2, "error"]


def test_monitoring_refuses_a_different_fit_on_reload(tmp_path):
    fit, rng = make_fit(seed=28, n_years=20, n_bootstrap=2000)
    series = MonitoringSeries(fit, alpha_total=0.05, n_years_horizon=5)
    series.check(make_year(rng, next_year(fit)), rng=1)
    path = tmp_path / "state.json"
    series.save(str(path))
    assert len(MonitoringSeries.load(fit, str(path)).checks) == 1
    other, _ = make_fit(seed=29, n_years=20, n_bootstrap=2000)
    with pytest.raises(ValueError, match="different historical fit"):
        MonitoringSeries.load(other, str(path))
    with pytest.raises(ValueError, match="already been checked"):
        series.check(make_year(rng, next_year(fit)), rng=2)


def test_monitoring_state_from_0_3_explains_how_to_continue(tmp_path):
    """0.3.0 state (no version, fitted with its default pool_window_radius=1)
    was refused with 'same data and TideConfig', which the user HAD used:
    only the default had changed, and the message did not say so."""
    rng = np.random.default_rng(30)
    hist = pd.concat([make_year(rng, 2000 + i) for i in range(20)], ignore_index=True)
    old_fit = fit_historical(hist, "date", "value", TideConfig(
        n_bootstrap=2000, pool_window_radius=1, level_weighting="equal"))
    series = MonitoringSeries(old_fit, alpha_total=0.05, n_years_horizon=5)
    series.check(make_year(rng, 2020), rng=1)
    state = series.to_dict()
    assert state["tide_lite_version"]
    del state["tide_lite_version"]                     # as 0.3.0 saved it
    path = tmp_path / "state.json"
    path.write_text(__import__("json").dumps(state))
    new_fit = fit_historical(hist, "date", "value", TideConfig(n_bootstrap=2000))
    with pytest.raises(ValueError, match=r'TideConfig\(\.\.\., pool_window_radius=1, level_weighting="equal"\)'):
        MonitoringSeries.load(new_fit, str(path))
    assert len(MonitoringSeries.load(old_fit, str(path)).checks) == 1


# ---------------------------------------------------------------------------
# Diagnostics, departure extent, plotting, report
# ---------------------------------------------------------------------------

def test_between_year_var_frac_separates_the_regimes():
    def frac(year_sd):
        rng = np.random.default_rng(900)
        hist = pd.concat([make_year(rng, 2000 + i, year_sd=year_sd) for i in range(15)], ignore_index=True)
        return fit_historical(hist, "date", "value", TideConfig(n_bootstrap=100)).between_year_var_frac
    assert frac(0.0) < 0.3
    assert frac(1.2) > 0.6


def test_departure_recovery_flags_recovery_into_missing_data():
    fit, rng = make_fit(seed=16, n_years=20, n_bootstrap=400)
    t = make_year(rng, next_year(fit))
    day = t["date"].dt.dayofyear
    t.loc[(day >= 121) & (day <= 240), "value"] += 4.0
    t = t[t["date"].dt.month <= 9]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = test_treatment(fit, t, run_lengths=[3], rng=rng)
        dr = estimate_departure_recovery(r, run_length=3)
    if dr.recovered and np.isnan(r.bin_p_values[list(r.bins).index(dr.recovered_at_bin)]):
        assert any("no treatment data" in str(w.message) for w in caught)


def test_plot_sequential_handles_a_missing_last_bin():
    import matplotlib
    matplotlib.use("Agg")
    fit, rng = make_fit(seed=30, n_years=10, n_bootstrap=100)
    t = make_year(rng, next_year(fit))
    t = t[t["date"].dt.month <= 10]
    ax = plot_sequential(fit, sequential_test(fit, [SequentialEvent("a", t)], rng=1))
    assert ax is not None


def test_summary_states_the_answer_and_how_to_reproduce_it():
    fit, rng = make_fit(seed=31, n_years=12, n_bootstrap=200)
    r = test_treatment(fit, make_year(rng, next_year(fit), effect=4.0), rng=42)
    text = summarize(fit, r)
    assert "Answer: YES" in text and "rng=42" in text and fit.fingerprint() in text


def test_summary_never_reports_the_floor_p_value_as_exact():
    """At the smallest attainable p-value the true p-value may be smaller;
    'p = 0.004975' read as exact, and 'NO' alone was easily read as 'complied'."""
    fit, rng = make_fit(seed=31, n_years=12, n_bootstrap=200)
    r = test_treatment(fit, make_year(rng, next_year(fit), effect=8.0), rng=42)
    assert r.p_value == 1 / 201
    assert "p <= 0.005" in summarize(fit, r)
    r0 = test_treatment(fit, make_year(rng, next_year(fit, 1)), rng=42)
    if r0.p_value > 0.05:
        assert "no departure from the site's normal range was detected" in summarize(fit, r0)


# ---------------------------------------------------------------------------
# Null distribution
# ---------------------------------------------------------------------------

def test_every_bin_is_represented_once_in_each_synthetic_year():
    """With blocks borrowed from +/-1 neighbouring bin (the old default), the
    first and last bins of the year appeared only ~0.6 times per synthetic
    year, so their own variability was under-represented in the null."""
    fit, _ = make_fit(seed=5, n_years=12, n_bootstrap=100, bin_days="month")
    nb = len(fit.bins)
    fit.within_year = np.tile(np.arange(nb, dtype=float), (fit.within_year.shape[0], 1))
    out = E._stitch_within_year(fit, 3000, np.random.default_rng(0))
    assert np.array_equal(out, np.tile(np.arange(nb, dtype=float), (3000, 1)))


# ---------------------------------------------------------------------------
# Sampling design
# ---------------------------------------------------------------------------

def test_sustained_window_never_spans_a_dropped_bin():
    """With June never sampled, a 3-bin window could be May-Jul-Aug and be
    reported as three consecutive months."""
    rng = np.random.default_rng(7)
    hist = pd.concat([make_year(rng, 2000 + i) for i in range(12)], ignore_index=True)
    hist = hist[hist["date"].dt.month != 6]
    fit = fit_historical(hist, "date", "value", TideConfig(n_bootstrap=200))
    t = make_year(rng, 2013)
    t.loc[t["date"].dt.month.isin([5, 7, 8]), "value"] += 6.0   # high May, Jul, Aug
    t = t[t["date"].dt.month != 6]
    r = test_treatment(fit, t, run_lengths=[3], rng=1)
    w = r.sustained[3].window_bins
    assert w[-1] - w[0] == 2, f"window {w} is not three consecutive months"


def test_projecting_a_trend_far_beyond_the_record_warns():
    """A removed trend projected 10 years past the record was used silently;
    when the trend was not real, false alarms reached 16-29% at a nominal 5%."""
    fit, rng = _trending_fit(range(2000, 2015))
    assert fit.trend["applied"]
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        test_treatment(fit, _trending_year(rng, 2016), rng=1)
        assert not any("projected" in str(x.message) for x in w)
        test_treatment(fit, _trending_year(rng, 2024), rng=1)
    assert any("projected 10 years beyond" in str(x.message) for x in w)


def test_denser_treatment_sampling_than_history_warns():
    """Daily data tested against a history of monthly grab samples was
    compared silently; its monthly medians vary far less than one grab."""
    rng = np.random.default_rng(8)
    hist = pd.concat([make_year(rng, 2000 + i) for i in range(12)], ignore_index=True)
    grab = hist.groupby([hist["date"].dt.year, hist["date"].dt.month]).head(1)
    fit = fit_historical(grab, "date", "value", TideConfig(n_bootstrap=100))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        test_treatment(fit, make_year(rng, 2013), rng=1)
    assert any("more than twice the usual number" in str(x.message) for x in w)


# ---------------------------------------------------------------------------
# Invalid numbers and the fingerprint (0.4.1)
# ---------------------------------------------------------------------------

def _monthly(matrix, first_year=2000):
    """One value per month from a (years, 12) array; NaN = not sampled."""
    rows = [(pd.Timestamp(first_year + i, m + 1, 15), v)
            for i, row in enumerate(matrix) for m, v in enumerate(row)]
    return pd.DataFrame(rows, columns=["date", "value"]).dropna()


@pytest.mark.parametrize("bad", [np.inf, -np.inf])
def test_infinite_values_raise(bad):
    """One infinite value in the history made the null NaN, and an ordinary
    year was then reported at the smallest possible p-value."""
    rng = np.random.default_rng(40)
    hist, year = 10 + rng.normal(size=(15, 12)), 10 + rng.normal(size=(1, 12))
    fit = fit_historical(_monthly(hist), "date", "value", TideConfig(n_bootstrap=200))
    hist[3, 2] = bad
    with pytest.raises(ValueError, match="infinite"):
        fit_historical(_monthly(hist), "date", "value", TideConfig(n_bootstrap=200))
    year[0, 2] = bad
    with pytest.raises(ValueError, match="infinite"):
        test_treatment(fit, _monthly(year, 2015), rng=1)


def test_year_left_without_bins_is_dropped():
    """A year whose only month was dropped from the fit stayed in with an
    undefined annual level: the null was NaN and p the smallest possible."""
    rng = np.random.default_rng(41)
    hist, year = 10 + rng.normal(size=(15, 12)), 10 + rng.normal(size=(1, 12))
    hist[:, 1] = np.nan
    hist[3] = np.nan
    hist[3:5, 1] = 5.0                      # February: 2 years only, all that 2003 has
    config = TideConfig(n_bootstrap=200, max_missing_frac=0.95)
    fit = fit_historical(_monthly(hist), "date", "value", config)
    assert 2003 not in fit.years_used
    assert (2003, "no data in the remaining bins") in fit.years_dropped
    p = test_treatment(fit, _monthly(year, 2015), rng=1).p_value
    reference = _monthly(hist)
    reference = reference[reference["date"].dt.year != 2003]
    same = fit_historical(reference, "date", "value", config)
    assert p == test_treatment(same, _monthly(year, 2015), rng=1).p_value


def test_an_undefined_null_is_never_a_small_p_value():
    fit, rng = make_fit(seed=42, n_years=12, n_bootstrap=200)
    fit.level_sd = float("nan")
    with pytest.raises(ValueError, match="could not be computed"):
        test_treatment(fit, make_year(rng, next_year(fit)), rng=1)


def _fits_differing_in_one_extreme():
    rng = np.random.default_rng(43)
    hist = 10 + rng.normal(size=(20, 12))
    changed = hist.copy()
    changed[np.argmax(hist[:, 4]), 4] += 30       # moves neither median nor MAD
    config = TideConfig(detrend_mode="none")
    return [fit_historical(_monthly(h), "date", "value", config) for h in (hist, changed)]


def test_fingerprint_sees_every_historical_value():
    """The fingerprint hashed only medians and MADs, so making an extreme
    value more extreme left it unchanged although the null changed."""
    a, b = _fits_differing_in_one_extreme()
    assert np.array_equal(a.median_curve, b.median_curve) and np.array_equal(a.mad, b.mad)
    assert a.level_sd != b.level_sd
    assert a.fingerprint() != b.fingerprint()
    assert a.fingerprint() == _fits_differing_in_one_extreme()[0].fingerprint()


def test_monitoring_state_from_0_4_0_still_loads():
    """0.4.0 saved the older fingerprint. Nothing about the test changed, so
    that state must load (with a warning) and be upgraded when saved."""
    fit, changed = _fits_differing_in_one_extreme()
    state = MonitoringSeries(fit, n_years_horizon=5).to_dict()
    old = {**state, "tide_lite_version": "0.4.0",
           "fit_fingerprint": fit._fingerprint_before_0_4_1()}
    with pytest.warns(UserWarning, match="saved by tide_lite 0.4.0 or earlier"):
        series = MonitoringSeries.from_dict(fit, old)
    assert series.to_dict()["fit_fingerprint"] == fit.fingerprint()
    with pytest.raises(ValueError, match="different historical fit"):
        MonitoringSeries.from_dict(changed, state)
    # The older fingerprint is only accepted from versions that wrote it.
    with pytest.raises(ValueError, match="different historical fit"):
        MonitoringSeries.from_dict(fit, {**old, "tide_lite_version": "0.4.1"})


# ---------------------------------------------------------------------------
# Precision-weighted annual level (0.5.0)
# ---------------------------------------------------------------------------

def test_split_by_precision_matches_the_formula():
    """Weighted mean and studentised remainder, checked by hand and against
    simulated independent bins; missing bins must carry no weight."""
    spread = np.array([1.0, 2.0, 4.0])
    levels, within = E._split_by_precision(np.array([[1.0, 2.0, np.nan]]), spread[None])
    assert np.isclose(levels[0], (1.0 + 2.0 / 4) / (1 + 1 / 4))        # = 1.2
    # Two bins, weights 0.8 and 0.2: Var factors 1-1.6+0.8 = 0.2 -> held at 0.25, and
    # 1-0.4+0.8/4 = 0.8.
    assert np.allclose(within[0, :2], [-0.2 / np.sqrt(0.25), 0.8 / 2 / np.sqrt(0.8)])
    assert np.isnan(within[0, 2])
    spread = np.geomspace(0.3, 3, 12)
    dev = np.random.default_rng(0).normal(size=(40000, 12)) * spread
    _, within = E._split_by_precision(dev, np.broadcast_to(spread, dev.shape))
    assert np.allclose(within.std(axis=0), 1.0, atol=0.02)


def test_quiet_months_are_not_swamped_by_variable_ones():
    """With a plain mean, the noise of the most variable months set the annual
    level and was added to every month: a clear change in a quiet month was
    missed and normal years were almost never flagged."""
    sd = np.exp(np.log(10) / 2 * np.cos(2 * np.pi * np.arange(12) / 12))      # July quietest
    flagged = {"equal": 0, "precision": 0}
    for seed in range(40):
        rng = np.random.default_rng(seed)
        hist = _monthly(10 + rng.normal(size=(20, 12)) * sd)
        year = 10 + rng.normal(size=(1, 12)) * sd
        year[0, 6] += 4.5 * sd[6]
        for how in flagged:
            fit = fit_historical(hist, "date", "value",
                                 TideConfig(n_bootstrap=500, level_weighting=how))
            result = test_treatment(fit, _monthly(year, 2020), rng=1)
            flagged[how] += bool(bin_significant(result)[6])
    assert flagged["precision"] >= flagged["equal"] + 12, flagged


def test_equal_weighting_reproduces_0_4_1():
    """Monitoring committed to before 0.5.0 must be able to finish unchanged:
    same p-value and same fingerprint, both recorded with 0.4.1."""
    rng = np.random.default_rng(44)
    hist = _monthly(10 + rng.normal(size=(15, 12)))
    year = _monthly(11 + rng.normal(size=(1, 12)), 2015)
    fit = fit_historical(hist, "date", "value", TideConfig(level_weighting="equal"))
    assert fit.fingerprint() == "bf7a88b0c491258a"
    assert np.isclose(test_treatment(fit, year, rng=1).p_value, 0.06746626686656672)
    state = {**MonitoringSeries(fit, n_years_horizon=5).to_dict(), "tide_lite_version": "0.4.1"}
    assert MonitoringSeries.from_dict(fit, state).remaining == 5
    new = fit_historical(hist, "date", "value", TideConfig())
    assert new.fingerprint() != fit.fingerprint()
    with pytest.raises(ValueError, match=r'refit with TideConfig\(\.\.\., level_weighting="equal"\)'):
        MonitoringSeries.from_dict(new, state)


# ---------------------------------------------------------------------------
# Extreme historical values (0.6.0)
# ---------------------------------------------------------------------------

def test_extreme_historical_value_is_named():
    """One wrong value in a short record can hide a real change, and nothing
    said so. It must be named with its date and original value, also when
    the fit works in logs, and be repeated in the summary."""
    rng = np.random.default_rng(45)
    hist = 10 + rng.normal(size=(12, 12))
    config = TideConfig(n_bootstrap=200)
    with warnings.catch_warnings():
        warnings.simplefilter("error")                   # an ordinary record: no warning
        assert fit_historical(_monthly(hist), "date", "value", config).extreme_values == []
    hist[7, 2] = 100.0                                   # decimal point slipped, Mar 2007
    for mode in ("additive", "log_additive"):
        with pytest.warns(UserWarning, match=r"1 historical value.*Mar 2007 \(100\)"):
            fit = fit_historical(_monthly(hist), "date", "value",
                                 TideConfig(n_bootstrap=200, detrend_mode=mode))
        assert [c[:3] for c in fit.extreme_values] == [(2007, 3, 100.0)]
    result = test_treatment(fit, _monthly(10 + rng.normal(size=(1, 12)), 2012), rng=1)
    assert "to check for errors: Mar 2007 (100)" in summarize(fit, result)


def test_extreme_values_respect_quiet_months_and_gaps():
    """An error in a quiet month is small beside the variable months, and a
    record with gaps must not make ordinary values look extreme."""
    sd = np.exp(np.log(5) / 2 * np.cos(2 * np.pi * np.arange(12) / 12))       # July quietest
    caught = warned = 0
    for seed in range(40):
        rng = np.random.default_rng(seed)
        hist = 10 + rng.normal(size=(20, 12)) * sd
        hist[rng.random(hist.shape) < 0.2] = np.nan
        config = TideConfig(n_bootstrap=100)
        warned += bool(fit_historical(_monthly(hist), "date", "value", config).extreme_values)
        hist[5, 6] = 10 + 10 * sd[6]
        found = fit_historical(_monthly(hist), "date", "value", config).extreme_values
        caught += (2005, 7) in [c[:2] for c in found]
    assert caught >= 34 and warned <= 8, (caught, warned)


def test_extreme_value_warning_ignores_ordinary_extremes():
    """Real records have many genuine extremes. The first version of the rule
    warned on 47-82% of real river records, too many to be of use."""
    warned = 0
    for seed in range(60):
        rng = np.random.default_rng(seed)
        hist = 10 + rng.standard_t(4, size=(20, 12))             # heavy tails, no errors
        fit = fit_historical(_monthly(hist), "date", "value", TideConfig(n_bootstrap=100))
        warned += bool(fit.extreme_values)
    assert warned <= 15, warned


def test_several_errors_do_not_hide_each_other():
    """Errors must stand apart from the rest, but two or more of similar size,
    such as a repeated "no data" code, do not stand apart from each other."""
    rng = np.random.default_rng(51)
    hist = 10 + rng.normal(size=(15, 12))
    bad = [(1, 3), (4, 8), (7, 0), (11, 5)]
    for year, month in bad:
        hist[year, month] = -999.0
    fit = fit_historical(_monthly(hist), "date", "value", TideConfig(n_bootstrap=100))
    assert {c[:2] for c in fit.extreme_values} == {(2000 + y, m + 1) for y, m in bad}


def test_extreme_values_work_with_any_number_of_bins():
    rng = np.random.default_rng(46)
    for bin_days in (365, 180, 90, 7):
        fit = fit_historical(pd.concat([make_year(rng, 2000 + i) for i in range(8)]), "date",
                             "value", TideConfig(bin_days=bin_days, n_bootstrap=100))
        assert isinstance(fit.extreme_values, list)


# ---------------------------------------------------------------------------
# Whole-year test (0.7.0)
# ---------------------------------------------------------------------------

def _whole(fit, year, **kw):
    return test_treatment(fit, _monthly(np.atleast_2d(year), 2012), rng=1, whole_year=True, **kw)


def test_whole_year_test_finds_what_the_main_test_misses():
    """Asking for it must not change the main result, and it must see a modest
    shift of every month that no single month shows."""
    found_main = found_whole = 0
    for seed in range(40):                       # power differs a lot between histories
        rng = np.random.default_rng(seed)
        fit = fit_historical(_monthly(10 + rng.normal(size=(12, 12))), "date", "value",
                             TideConfig(n_bootstrap=500))
        year = 11 + rng.normal(size=12)                          # every month +1 SD
        r = _whole(fit, year)
        plain = test_treatment(fit, _monthly(year[None], 2012), rng=1)
        assert plain.p_value == r.p_value and plain.whole_year is None
        found_main += r.p_value <= 0.05
        found_whole += r.whole_year.p_value <= 0.05
    assert found_whole >= 30 and found_main <= 15, (found_whole, found_main)
    assert "Whole-year test" in summarize(fit, r) and "Two tests were run" in summarize(fit, r)
    assert "Whole-year test" not in summarize(fit, plain)


@pytest.mark.parametrize("missing, lowest", [(0.0, 0.03), (0.25, 0.015)])
def test_whole_year_false_alarm_rate(missing, lowest):
    """Weights taken from each month's own spread flagged about 10% of normal
    years at a nominal 5%. Months here differ 5 times in spread. With gaps the
    rate is about 3%: past years with fewer months have noisier levels."""
    sd = np.exp(np.log(5) / 2 * np.cos(2 * np.pi * np.arange(12) / 12))
    flagged = []
    for seed in range(250):
        rng = np.random.default_rng(seed)
        hist = 10 + rng.normal(size=(10, 12)) * sd
        hist[rng.random(hist.shape) < missing] = np.nan
        fit = fit_historical(_monthly(hist), "date", "value", TideConfig(n_bootstrap=100))
        flagged += [E._whole_year_test(fit, (10 + rng.normal(size=12) * sd)[fit.bins - 1],
                                       [10.0], "two-sided").p_value <= 0.05 for _ in range(20)
                    ] if not fit.trend["applied"] else []
    assert lowest <= np.mean(flagged) <= 0.075, np.mean(flagged)


def test_whole_year_interval_direction_and_units():
    rng = np.random.default_rng(48)
    hist, year = 10 + rng.normal(size=(12, 12)), 10.8 + rng.normal(size=12)
    config = TideConfig(n_bootstrap=100, detrend_mode="none")
    fit = fit_historical(_monthly(hist), "date", "value", config)
    w = _whole(fit, year).whole_year
    # the interval touches 0 exactly at alpha = p
    assert min(abs(x) for x in w.interval(w.p_value)) < 1e-9 * w.standard_error + 1e-12
    up, down = (_whole(fit, year, alternative=a).whole_year.p_value for a in ("greater", "less"))
    assert np.isclose(up + down, 1) and np.isclose(2 * min(up, down), w.p_value)
    # other units: same p-value, shift in the new units
    other = fit_historical(_monthly(1000 * hist - 5), "date", "value", config)
    v = _whole(other, 1000 * year - 5).whole_year
    assert np.isclose(v.p_value, w.p_value) and np.isclose(v.difference, 1000 * w.difference)


def test_whole_year_test_uses_only_the_tested_months():
    """A part year must be compared with the same months of past years."""
    rng = np.random.default_rng(49)
    hist = 10 + rng.normal(size=(12, 12))
    hist[:, 6:] += 5 * rng.normal(size=12)[:, None]              # July-December: huge year shifts
    fit = fit_historical(_monthly(hist), "date", "value",
                         TideConfig(n_bootstrap=100, detrend_mode="none"))
    year = 12 + rng.normal(size=12)
    part = np.where(np.arange(12) < 6, year, np.nan)
    assert _whole(fit, part).whole_year.p_value < 0.01 < _whole(fit, year).whole_year.p_value


def test_whole_year_test_refuses_a_record_that_does_not_vary():
    """Zero year-to-year variation gives p = 0 for any change at all."""
    fit = fit_historical(_monthly(np.tile(np.arange(12.0), (6, 1))), "date", "value",
                         TideConfig(n_bootstrap=100))
    with pytest.raises(ValueError, match="whole-year test cannot be computed"):
        _whole(fit, np.arange(12.0) + 1)


def test_whole_year_test_warns_when_most_values_are_identical():
    """A real record with 98% non-detects gave p = 1e-10 for a 7% change."""
    from tide_lite import estimate_power
    rng = np.random.default_rng(52)
    config = TideConfig(n_bootstrap=100)

    def record(share):
        x = np.where(rng.random((13, 12)) < share, 0.01, 0.01 + 0.002 * rng.random((13, 12)))
        return fit_historical(_monthly(x[:12]), "date", "value", config), x[12]

    fit, year = record(0.95)
    with pytest.warns(UserWarning, match="whole-year p-value and interval are not reliable"):
        r = _whole(fit, year)
    assert "Do not rely on the whole-year test" in summarize(fit, r)
    with pytest.warns(UserWarning, match="not reliable"):
        estimate_power(fit, [0.001], test="whole_year")
    # Only this test needs it, and not at 60% identical, where the rates were fine.
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*not reliable.*")
        test_treatment(fit, _monthly(year[None], 2012), rng=1)
        fit, year = record(0.5)
        assert "Do not rely" not in summarize(fit, _whole(fit, year))


def test_identical_values_are_counted_before_a_trend_is_removed():
    """Removing a trend makes identical values differ."""
    hist = np.full((12, 12), 0.01)
    hist[:, :7] += 0.001 * np.arange(12)[:, None]                # 7 months rise, 5 never change
    fit = fit_historical(_monthly(hist), "date", "value", TideConfig(n_bootstrap=100))
    assert fit.trend["applied"]
    assert np.allclose(fit.identical_share, [1 / 12] * 7 + [1.0] * 5)


def test_whole_year_power_matches_the_test():
    from tide_lite import estimate_power
    rng = np.random.default_rng(50)
    fit = fit_historical(_monthly(10 + rng.normal(size=(12, 12))), "date", "value",
                         TideConfig(n_bootstrap=100, detrend_mode="none"))
    power = estimate_power(fit, [0.0, 0.5, 1.0], test="whole_year")
    assert np.isclose(power[0.0], 0.05) and power[0.0] < power[0.5] < power[1.0]
    # The power formula, checked by drawing whole records from the fitted model.
    _, _, se, df = E._whole_year_reference(fit, np.ones(12, bool), [12.0])
    t = (rng.normal(size=100_000) + 0.5 / se) / np.sqrt(rng.chisquare(df, 100_000) / df)
    assert np.isclose(np.mean(2 * E.student_t.sf(np.abs(t), df) <= 0.05), power[0.5], atol=0.01)
    one_sided = estimate_power(fit, [0.5], test="whole_year", alternative="greater")
    assert one_sided[0.5] > power[0.5]
    with pytest.raises(ValueError, match="test must be"):
        estimate_power(fit, [1.0], test="annual")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
