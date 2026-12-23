"""
Stress study: how does the test behave on data LESS tidy than the simulated
site in calibration_study.py? This is the evidence behind the "Harder
conditions" tables in METHODS.md section 4. Not part of the pytest suite:

    python tests/stress_study.py             # all sections, ~6 min on 4 cores
    python tests/stress_study.py --only B    # one section
    python tests/stress_study.py --level equal   # the method before 0.5.0, same data

calibration_study.py simulates daily data whose monthly medians are nearly
independent, equally variable and close to symmetric. Here one value per
month is simulated directly, so each of those can be changed. Everything is
in units of SD: one month's own year-to-year standard deviation.

For speed, each simulated history is fitted once, its null is drawn once
and many fresh normal "next years" are scored against it. check_harness()
confirms this gives exactly the p-values test_treatment gives.
"""

import argparse
import os
import sys
import time
import warnings
import zlib
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tide_lite import TideConfig, fit_historical, test_treatment  # noqa: E402
from tide_lite.engine import _null_scores, _whole_year_reference, _window_scores  # noqa: E402

SEASON = 20 + 5 * np.sin(2 * np.pi * (np.arange(12) - 2) / 12)
ALPHA = 0.05 * (1 + 1e-9)
MODERATE = 1.35          # SD of a moderate whole-year shift, as in METHODS.md
QUIET = 6                # July: the least variable month when `ratio` > 1


def month_sd(ratio):
    """Monthly SDs whose largest is `ratio` times the smallest (geometric mean 1)."""
    return np.exp(np.log(ratio) / 2 * np.cos(2 * np.pi * np.arange(12) / 12))


def to_df(matrix, first_year=2000):
    rows = [(pd.Timestamp(first_year + i, m + 1, 15), v)
            for i, row in enumerate(matrix) for m, v in enumerate(row)]
    return pd.DataFrame(rows, columns=["date", "value"]).dropna()


def ar1(rng, n, k, rho):
    """A path of n steps, then k independent continuations one step long."""
    s = np.sqrt(1 - rho ** 2)
    path = [rng.normal()]
    for _ in range(n - 1):
        path.append(rho * path[-1] + s * rng.normal())
    return np.array(path), rho * path[-1] + s * rng.normal(size=k)


def simulate(rng, n, k, year_sd=0.0, year_rho=0.0, month_rho=0.0, ratio=1.0, scaled=False, t3=False,
             log_sd=None, round_to=None, censor=None, outlier=None):
    """History (n, 12) and k independent versions of the following year (k, 12).
    scaled=True makes a whole-year shift larger in the more variable months."""
    if month_rho:                      # persistence from month to month, across years
        path, first = ar1(rng, 12 * n, k, month_rho)
        hist, new = path.reshape(n, 12), np.empty((k, 12))
        new[:, 0] = first
        for m in range(1, 12):
            new[:, m] = month_rho * new[:, m - 1] + np.sqrt(1 - month_rho ** 2) * rng.normal(size=k)
    elif t3:
        hist, new = (rng.standard_t(3, (r, 12)) / np.sqrt(3) for r in (n, k))
    else:
        hist, new = rng.normal(size=(n, 12)), rng.normal(size=(k, 12))
    level_h, level_n = ar1(rng, n, k, year_rho)
    size = month_sd(ratio) if scaled else 1.0
    hist = hist * month_sd(ratio) + year_sd * level_h[:, None] * size
    new = new * month_sd(ratio) + year_sd * level_n[:, None] * size
    if log_sd:
        hist, new = (SEASON / 5 * np.exp(log_sd * x) for x in (hist, new))
    else:
        hist, new = SEASON + hist, SEASON + new
    if censor:                         # non-detects reported as half the detection limit
        limit = np.quantile(hist, censor)
        hist, new = (np.where(x < limit, limit / 2, x) for x in (hist, new))
    if round_to:
        hist, new = (np.round(x / round_to) * round_to for x in (hist, new))
    if outlier:
        hist.flat[rng.integers(hist.size)] += outlier
    return hist, new


def p_values(fit, years, offset, rng):
    """(main, sustained-3) p-values of each row of `years`, one shared null."""
    work = np.log(years) if fit.trend["log_space"] else years
    if fit.trend["applied"]:
        work = work - fit.trend["slope_per_year"] * offset
    z = (work[:, fit.bins - 1] - fit.median_curve) / fit.mad
    B = fit.config.n_bootstrap
    null = _null_scores(fit, B, rng, [float(offset)])
    out = []
    for obs, ref in ((np.abs(z).max(1), np.abs(null).max(1)),
                     tuple(_window_scores(x, 3, "two-sided", fit.bins).max(1) for x in (z, null))):
        out.append((B - np.searchsorted(np.sort(ref), obs, "left") + 1) / (B + 1))
    return out


def whole_year_p(fit, years, offsets, months=12):
    """Whole-year test p-value of each row of `years`, using the first `months`
    months. A row may be an average of several years, given by their offsets."""
    work = np.log(years) if fit.trend["log_space"] else years
    if fit.trend["applied"]:
        work = work - fit.trend["slope_per_year"] * np.mean(offsets)
    tested = fit.bins <= months
    w, mean, se, df = _whole_year_reference(fit, tested, offsets)
    level = (work[:, fit.bins - 1] - fit.median_curve)[:, tested] @ w
    return 2 * student_t.sf(np.abs(level - mean) / se, df)


def check_harness():
    warnings.simplefilter("ignore", UserWarning)          # a part year is tested on purpose
    for seed in range(4):
        hist, new = simulate(np.random.default_rng(seed), 15, 3, year_sd=MODERATE)
        hist = hist + 0.2 * (seed % 2) * np.arange(15)[:, None]
        fit = fit_historical(to_df(hist), "date", "value")
        main, sustained = p_values(fit, new, 15, np.random.default_rng(9))
        for row, p, ps in zip(new, main, sustained):
            r = test_treatment(fit, to_df(row[None], 2015), run_lengths=[3], rng=9, whole_year=True)
            assert np.isclose(p, r.p_value) and np.isclose(ps, r.sustained[3].p_value)
            assert np.isclose(whole_year_p(fit, row[None], [15])[0], r.whole_year.p_value)
            r = test_treatment(fit, to_df(row[None, :6], 2015), rng=9, whole_year=True)
            assert np.isclose(whole_year_p(fit, row[None], [15], 6)[0], r.whole_year.p_value)


def one_history(args):
    seed, n, kw, cfg, effect = args
    warnings.simplefilter("ignore")
    rng = np.random.default_rng(seed)
    hist, new = simulate(rng, n, 200, **kw)
    new = new + effect
    fit = fit_historical(to_df(hist), "date", "value", TideConfig(**cfg))
    main, sustained = p_values(fit, new, n, rng)
    # Comparison: Student-t prediction interval for the mean of the year.
    typical = np.median(hist, axis=0)
    past, now = (hist - typical).mean(1), (new - typical).mean(1)
    t = np.abs(now - past.mean()) / (past.std(ddof=1) * np.sqrt(1 + 1 / n))
    whole = whole_year_p(fit, new, [n])
    return [np.mean(main <= ALPHA), np.mean(main <= 0.01 * (1 + 1e-9)), np.mean(sustained <= ALPHA),
            np.mean((main <= ALPHA) | (sustained <= ALPHA)),
            np.mean(2 * student_t.sf(t, n - 1) <= 0.05),
            np.mean(whole <= 0.05), np.mean(whole <= 0.01),
            np.mean((main <= ALPHA) | (whole <= 0.05))]


def one_whole_year(args):
    """False-alarm rate of the whole-year test at 5% and 1%, in conditions
    section A does not cover."""
    seed, n, kw, slope, missing, months, n_new = args
    warnings.simplefilter("ignore")
    rng = np.random.default_rng(seed)
    hist, new = simulate(rng, n, 200 * n_new, **kw)
    offsets = [n + j for j in range(n_new)]
    hist = hist + slope * np.arange(n)[:, None]
    new = new.reshape(200, n_new, 12).mean(axis=1) + slope * np.mean(offsets)
    hist[rng.random(hist.shape) < missing] = np.nan
    fit = fit_historical(to_df(hist), "date", "value")
    if not np.isin(np.arange(1, months + 1), fit.bins).all():
        return [np.nan, np.nan]
    p = whole_year_p(fit, new, offsets, months)
    return [np.mean(p <= 0.05), np.mean(p <= 0.01)]


def one_monitoring_history(args):
    """Share of 20 series, each `horizon` normal years, with at least one flag."""
    seed, n, horizon, year_sd, level = args
    warnings.simplefilter("ignore")
    rng = np.random.default_rng(seed)
    hist, _ = simulate(rng, n, 1, year_sd=year_sd)
    fit = fit_historical(to_df(hist), "date", "value", TideConfig(n_bootstrap=4000, level_weighting=level))
    flagged = np.zeros(20, dtype=bool)
    for j in range(horizon):
        _, new = simulate(rng, 2, 20, year_sd=year_sd)
        flagged |= p_values(fit, new, n + j, rng)[0] <= 0.05 / horizon * (1 + 1e-9)
    return flagged.mean()


def one_false_trend(args):
    """False-alarm rate of one trendless history: 1 year past it, and, if a
    (false) trend was removed, with that trend projected 1, 5 and 10 years."""
    seed, n, year_sd, level = args
    warnings.simplefilter("ignore")
    rng = np.random.default_rng(seed)
    hist, new = simulate(rng, n, 100, year_sd=year_sd)
    fit = fit_historical(to_df(hist), "date", "value", TideConfig(level_weighting=level))
    rates = [np.mean(p_values(fit, new, n - 1 + ahead, rng)[0] <= ALPHA) for ahead in (1, 5, 10)]
    return [rates[0]] + (rates if fit.trend["applied"] else [np.nan] * 3)


def one_extreme(args):
    """(any value flagged, the planted error flagged) for one history."""
    seed, n, kw, cfg, size, missing = args
    warnings.simplefilter("ignore")
    rng = np.random.default_rng(seed)
    hist, _ = simulate(rng, n, 1, **kw)
    year, month = rng.integers(n), rng.integers(12)
    gaps = rng.random(hist.shape) < missing
    gaps[year, month] = False
    hist[year, month] += size * month_sd(kw.get("ratio", 1.0))[month]
    hist[gaps] = np.nan
    fit = fit_historical(to_df(hist), "date", "value", TideConfig(**cfg))
    found = [(y - 2000, b - 1) for y, b, _, _ in fit.extreme_values]
    return bool(found), (year, month) in found


def seed_for(*key):
    return zlib.crc32(repr(key).encode()) * 10_000


def table(pool, cases, n_fits, columns, level, lengths=(10, 20)):
    for name, kw, cfg, effect in cases:
        cells, cfg = [], {**cfg, "level_weighting": level}
        for n in lengths:
            base = seed_for(name, n)
            x = np.array(pool.map(one_history, [(base + s, n, kw, cfg, effect) for s in range(n_fits)],
                                  chunksize=10))
            se = x[:, 0].std(ddof=1) / np.sqrt(n_fits)
            cells.append(" ".join(f"{x[:, c].mean():6.3f}" for c in columns) + f"  (SE {se:.3f})")
        print(f"   {name:40s} " + "  |  ".join(cells), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="ABCDEF", help="sections to run, e.g. --only B")
    ap.add_argument("--level", default="precision", choices=("precision", "equal"),
                    help="TideConfig.level_weighting; 'equal' is the method before 0.5.0")
    args = ap.parse_args()
    t0 = time.time()
    check_harness()
    log = {"detrend_mode": "log_additive"}
    quiet = np.zeros(12)
    with Pool(min(4, os.cpu_count() or 1)) as pool:
        if "A" in args.only:
            print("A. False alarms, 400 histories x 200 normal years per cell; 5 | 10 | 20 years")
            print("   columns: main test at 5%, at 1%, sustained (3) at 5%, EITHER at 5%,")
            print("   whole-year test at 5%, at 1%, EITHER whole-year or main at 5%")
            table(pool, [
                ("tidy data", {}, {}, 0),
                ("tidy data, moderate year shifts", {"year_sd": MODERATE}, {}, 0),
                ("month-to-month correlation 0.8", {"month_rho": 0.8}, {}, 0),
                ("year shifts, correlation 0.5", {"year_sd": MODERATE, "year_rho": 0.5}, {}, 0),
                ("year shifts, correlation 0.7", {"year_sd": MODERATE, "year_rho": 0.7}, {}, 0),
                ("monthly spread varies 5x", {"ratio": 5}, {}, 0),
                ("monthly spread varies 10x", {"ratio": 10}, {}, 0),
                ("spread 5x, moderate year shifts", {"ratio": 5, "year_sd": MODERATE}, {}, 0),
                ("spread 5x, shifts larger where variable", {"ratio": 5, "year_sd": MODERATE, "scaled": True}, {}, 0),
                ("heavy-tailed months (t3)", {"t3": True}, {}, 0),
                ("log-normal (log SD 0.5), additive", {"log_sd": 0.5}, {}, 0),
                ("log-normal (log SD 1), additive", {"log_sd": 1.0}, {}, 0),
                ("log-normal (log SD 1), log_additive", {"log_sd": 1.0}, log, 0),
                ("40% non-detects, additive", {"log_sd": 0.5, "censor": 0.4}, {}, 0),
                ("rounded to 0.25 SD", {"round_to": 0.25}, {}, 0),
                ("rounded to 0.5 SD", {"round_to": 0.5}, {}, 0),
                ("rounded to 1 SD", {"round_to": 1.0}, {}, 0),
            ], 400, (0, 1, 2, 3, 5, 6, 7), args.level, (5, 10, 20))
        if "B" in args.only:
            print("\nB. Power at 5%, 200 histories x 200 changed years per cell; 10 years | 20 years")
            print("   columns: main test, sustained (3), Student-t on the annual mean, whole-year test")
            cases = [(f"whole year +{e} SD, {'moderate' if y else 'no'} year shifts",
                      {"year_sd": y}, {}, e) for e in (2, 4) for y in (0.0, MODERATE)]
            cases += [(f"whole year +4 SD, one +{o} SD outlier", {"outlier": o}, {}, 4) for o in (5, 8, 15)]
            for ratio in (1, 5, 10):
                effect = quiet.copy()
                effect[QUIET] = 4 * month_sd(ratio)[QUIET]
                cases.append((f"whole year +1 SD, spread varies {ratio}x", {"ratio": ratio}, {}, 1))
                cases.append((f"July +4 of its SD, spread varies {ratio}x", {"ratio": ratio}, {}, effect))
            table(pool, cases, 200, (0, 2, 4, 5), args.level)
        if "C" in args.only:
            print("\nC. MonitoringSeries: chance of EVER flagging a normal year, 5% budget, n_bootstrap=4000")
            for horizon in (10, 20):
                for n in (20, 40):
                    for y in (0.0, MODERATE):
                        base = seed_for("monitor", horizon, n, y)
                        x = np.array(pool.map(one_monitoring_history,
                                              [(base + s, n, horizon, y, args.level) for s in range(200)], chunksize=5))
                        print(f"   horizon {horizon}, {n} years of history, year_sd={y:4.2f}:  {x.mean():.3f}"
                              f"  (SE {x.std(ddof=1) / np.sqrt(len(x)):.3f})", flush=True)
        if "D" in args.only:
            print("\nD. False alarms at 5% in 1000 histories with NO trend: spread between histories, and")
            print("   the rate 1 | 5 | 10 years past the record where a trend was removed anyway")
            for n in (10, 20):
                for y in (0.0, MODERATE, 3.2):
                    x = np.array(pool.map(one_false_trend, [(s, n, y, args.level) for s in range(1000)],
                                          chunksize=10))
                    lo, hi = np.quantile(x[:, 0], [0.05, 0.95])
                    print(f"   {n} years, year_sd={y:4.2f}:  9 in 10 histories {lo:.3f}-{hi:.3f};  false trend in "
                          f"{np.mean(~np.isnan(x[:, 1])):.0%}:  "
                          + " | ".join(f"{r:.3f}" for r in np.nanmean(x[:, 1:], axis=0)), flush=True)
        if "E" in args.only:
            print("\nE. Warning about extreme historical values, 600 histories per cell; 5 | 10 | 20 | 40 years")
            unequal = {"ratio": 5}
            for name, kw, cfg, size, missing in [
                    ("ordinary records warned: tidy", {}, {}, 0, 0),
                    ("   moderate year shifts", {"year_sd": MODERATE}, {}, 0, 0),
                    ("   spread varies 5x", unequal, {}, 0, 0),
                    ("   spread varies 10x", {"ratio": 10}, {}, 0, 0),
                    ("   30% of months missing", {}, {}, 0, 0.3),
                    ("   log-normal (log SD 1), log_additive", {"log_sd": 1.0}, log, 0, 0),
                    ("   log-normal (log SD 1), additive", {"log_sd": 1.0}, {}, 0, 0),
                    ("planted error caught: 5 SD", {}, {}, 5, 0), ("   8 SD", {}, {}, 8, 0),
                    ("   12 SD", {}, {}, 12, 0), ("   8 SD, spread varies 5x", unequal, {}, 8, 0)]:
                cells = []
                for n in (5, 10, 20, 40):
                    base = seed_for("extreme", name, n)
                    x = np.array(pool.map(one_extreme, [(base + s, n, kw, cfg, size, missing)
                                                        for s in range(600)], chunksize=20))
                    cells.append(f"{x[:, 1 if size else 0].mean():4.0%}")
                print(f"   {name:42s} " + " | ".join(cells), flush=True)
        if "F" in args.only:
            print("\nF. Whole-year test, false alarms at 5% and 1%, 600 histories x 200 normal periods per")
            print("   cell; 5 | 10 | 20 years. Moderate year shifts unless stated.")
            for name, slope, missing, months, n_new, year_sd in [
                    ("complete data", 0, 0, 12, 1, MODERATE),
                    ("30% of months missing", 0, 0.3, 12, 1, MODERATE),
                    ("30% missing, no year shifts", 0, 0.3, 12, 1, 0.0),
                    ("January-June only", 0, 0, 6, 1, MODERATE),
                    ("one month only", 0, 0, 1, 1, MODERATE),
                    ("three years averaged", 0, 0, 12, 3, MODERATE),
                    ("real trend, 0.2 SD a year", 0.2, 0, 12, 1, MODERATE),
                    ("real trend, 1 SD a year", 1.0, 0, 12, 1, MODERATE)]:
                cells = []
                for n in (5, 10, 20):
                    base = seed_for("whole", name, n)
                    x = np.array(pool.map(one_whole_year, [(base + s, n, {"year_sd": year_sd}, slope, missing,
                                                            months, n_new) for s in range(600)], chunksize=20))
                    cells.append(" ".join(f"{r:.3f}" for r in np.nanmean(x, axis=0)))
                print(f"   {name:28s} " + "  |  ".join(cells), flush=True)
    print(f"\n({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
