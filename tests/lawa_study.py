"""
Real-data study: how does tide_lite behave on real river water quality
records? This is the evidence behind the "Real river records" part of
METHODS.md section 4. Not part of the pytest suite.

The data are not in this repository. Download the "River Water Quality
Monitoring Data" workbooks from https://www.lawa.org.nz/download-data
(LAWA, Land Air Water Aotearoa, and the contributing agencies; CC BY 4.0),
then:

    pip install python-calamine
    python tests/lawa_study.py path/to/workbook1.xlsx path/to/workbook2.xlsx ...

About 25 minutes on 4 cores for the three North Island workbooks;
--series 500 uses a random 500 records for a quick look, --only A one section.

A record is one site and one indicator with at least 11 years that have data
in 10 or more months. Non-detects are left at the detection limit; negative
values and pH outside 2-12 are removed, except in section B.

A. False alarms. Nobody knows which real years were "normal", so the years of
   each record are put in random order and one is tested against others: any
   year is then as likely as any other to stand out, and about 5% should be
   flagged. Averaged over 3 random orders of each record. "real order" tests the last year against those before it, where
   some flags are real changes.
B. How often the fit warns about extreme values, and how often it names an
   error planted in a random month.
C. Chance of finding a doubling of every month, from estimate_power.
D. False alarms as in A (10 random orders), for records where one value makes
   up 30% or more of the measurements, mostly non-detects. Split by the share
   of identical values that sets off the whole-year test's warning.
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

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tide_lite import TideConfig, estimate_power, fit_historical, test_treatment  # noqa: E402
from tide_lite.engine import MAX_IDENTICAL_SHARE  # noqa: E402

ALPHA = 0.05 * (1 + 1e-9)
PLANTED = {"x100": 100, "x1000": 1000, "4 months x1000": 1000}


def read(path):
    d = pd.read_excel(path, sheet_name=1, engine="calamine",
                      usecols=["LAWASiteID", "Indicator", "SampleDateTime", "Value"])
    d["value"] = pd.to_numeric(d["Value"], errors="coerce")
    d["date"] = pd.to_datetime(d["SampleDateTime"], errors="coerce")
    return d.dropna(subset=["value", "date"])[["LAWASiteID", "Indicator", "date", "value"]]


def records(d):
    """{(indicator, site): (data, years with 10 or more months of data)}"""
    d = d.assign(year=d["date"].dt.year, month=d["date"].dt.month)
    out = {}
    for key, g in d.groupby(["Indicator", "LAWASiteID"]):
        months = g.groupby("year")["month"].nunique()
        years = months.index[months >= 10].to_numpy()
        if len(years) >= 11:
            out[key] = g[["date", "value", "year", "month"]], years
    return out


def ready(g, log):
    """Zeros cannot be logged: raise them to the smallest positive value."""
    return g.assign(value=g["value"].where(g["value"] > 0, g["value"][g["value"] > 0].min())) if log else g


def config(log, n_bootstrap):
    return TideConfig(detrend_mode="log_additive" if log else "additive", n_bootstrap=n_bootstrap)


def one_test(job):
    key, (g, years), n, log, shuffled = job       # shuffled: 0 = real order, else which shuffle
    warnings.simplefilter("ignore")
    rng = np.random.default_rng(zlib.crc32(repr((key, n, shuffled)).encode()))
    picked = rng.permutation(years)[:n + 1] if shuffled else years[-(n + 1):]
    parts = []
    for i, year in enumerate(picked):
        x = ready(g, log)[g["year"] == year]
        dates = pd.to_datetime(dict(year=2000 + i if shuffled else year, month=x["month"],
                                    day=np.minimum(x["date"].dt.day, 28)))
        parts.append(pd.DataFrame({"date": dates.to_numpy(), "value": x["value"].to_numpy()}))
    try:
        fit = fit_historical(pd.concat(parts[:n]), "date", "value", config(log, 1000))
        r = test_treatment(fit, parts[n], rng=int(rng.integers(1 << 31)), whole_year=True)
    except ValueError:                    # e.g. a record that does not vary at all
        return key[1], np.nan, np.nan, np.nan, np.nan
    return (key[1], r.p_value, r.whole_year.p_value, fit.between_year_var_frac,
            fit.identical_share.mean())


def one_warning(job):
    """[any value named?] + [planted error named?] for the last n years."""
    key, (g, years), n, log = job
    warnings.simplefilter("ignore")
    rng = np.random.default_rng(zlib.crc32(repr((key, n, "plant")).encode()))
    g = ready(g[g["year"].isin(years[-n:])], log)
    cells = g[["year", "month"]].drop_duplicates().to_numpy()
    out = []
    for name in (None, *PLANTED):
        h, bad = g, []
        if name:
            bad = [tuple(c) for c in rng.permutation(cells)[:4 if name.startswith("4") else 1]]
            hit = pd.Series(list(zip(g["year"], g["month"])), index=g.index).isin(bad)
            h = g.assign(value=g["value"].where(~hit, g["value"] * PLANTED[name]))
        named = {e[:2] for e in fit_historical(h, "date", "value", config(log, 100)).extreme_values}
        out.append(np.mean([b in named for b in bad]) if name else bool(named))
    return out


def one_power(job):
    _, (g, years), n, log = job
    warnings.simplefilter("ignore")
    fit = fit_historical(ready(g[g["year"].isin(years[-n:])], log), "date", "value", config(log, 1000))
    double = [float(np.log(2))]
    return [*estimate_power(fit, double, n_simulations=200, rng=1).values(),
            *estimate_power(fit, double, test="whole_year").values()]


def rate(p, site):
    """Share flagged and its standard error, treating each site as one unit."""
    ok = ~np.isnan(p)
    g = pd.DataFrame({"hit": p[ok] <= ALPHA, "site": site[ok]}).groupby("site")["hit"].agg(["sum", "size"])
    r = g["sum"].sum() / g["size"].sum()
    return f"{r:5.1%} (SE {np.sqrt(((g['sum'] - r * g['size']) ** 2).sum()) / g['size'].sum():.1%})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("workbooks", nargs="+")
    ap.add_argument("--series", type=int, help="use this many records, chosen at random")
    ap.add_argument("--only", default="ABCD", help="sections to run, e.g. --only B")
    args = ap.parse_args()
    t0 = time.time()
    with Pool(min(4, os.cpu_count() or 1)) as pool:
        raw = pd.concat(pool.map(read, args.workbooks), ignore_index=True)
        ph = raw["Indicator"] == "pH"
        clean = records(raw[(raw["value"] >= 0) & (~ph | raw["value"].between(2, 12))])
        rng = np.random.default_rng(0)
        order = [list(clean)[i] for i in rng.permutation(len(clean))][:args.series]
        print(f"{len(raw)} values, {len(clean)} records, {len(order)} used ({time.time() - t0:.0f} s)")

        def pick(n, is_ph=None, most=None):
            return [k for k in order if len(clean[k][1]) >= n and is_ph in (None, k[0] == "pH")][:most]

        if "A" in args.only:
            print("\nA. Flagged at 5%: main test | whole-year test | either")
            for shuffles in ((1, 2, 3), (0,)):
                for log in (True, False):
                    for n in (10, 20):
                        keys = pick(n + 1, False if log else None)
                        x = pool.map(one_test, [(k, clean[k], n, log, s) for k in keys for s in shuffles], chunksize=8)
                        site = np.array([r[0] for r in x])
                        p = np.array([r[1:] for r in x], dtype=float)
                        print(f"   {'random order' if shuffles[0] else 'real order':12s} "
                              f"{'log_additive' if log else 'additive':12s} {n} years, {len(keys)} records:  "
                              f"{rate(p[:, 0], site)} | {rate(p[:, 1], site)} | {rate(p[:, :2].min(1), site)};  "
                              f"at 1%: {np.nanmean(p[:, 0] <= 0.01):.1%} | {np.nanmean(p[:, 1] <= 0.01):.1%};  "
                              f"year share of variation {np.nanmedian(p[:, 2]):.2f}", flush=True)

        if "B" in args.only:
            print("\nB. Records with a warning | planted error named: " + " | ".join(PLANTED))
            for name, is_ph, log in (("log_additive", False, True), ("additive", False, False), ("pH, additive", True, False)):
                for n in (10, 20):
                    jobs = [(k, clean[k], n, log) for k in pick(n, is_ph, 600)]
                    x = np.mean(pool.map(one_warning, jobs, chunksize=8), axis=0)
                    print(f"   {name:12s} {n} years, {len(jobs)} records:  " + " | ".join(f"{v:.0%}" for v in x), flush=True)

        if "C" in args.only:
            print("\nC. Chance of finding a doubling, log_additive: main test | whole-year test")
            for n in (10, 20):
                jobs = [(k, clean[k], n, True) for k in pick(n, False, 300)]
                print(f"   {n} years, {len(jobs)} records:  "
                      + " | ".join(f"{v:.0%}" for v in np.mean(pool.map(one_power, jobs, chunksize=4), axis=0)), flush=True)
        if "D" in args.only:
            print("\nD. Whole-year test flagged at 5% | 1% | 0.1%;  main test at 5% | 1%")
            for log in (True, False):
                jobs = [(k, clean[k], n, log, s) for n in (10, 20) for k in pick(n + 1, False)
                        if clean[k][0]["value"].value_counts(normalize=True).iloc[0] >= 0.3
                        for s in range(1, 11)]
                x = pool.map(one_test, jobs, chunksize=8)
                site = np.array([r[0] for r in x])
                p = np.array([r[1:] for r in x], dtype=float)
                for name, m in ((f"{MAX_IDENTICAL_SHARE:.0%} or more identical", p[:, 3] >= MAX_IDENTICAL_SHARE),
                                ("fewer", p[:, 3] < MAX_IDENTICAL_SHARE)):
                    q = p[m]
                    print(f"   {'log_additive' if log else 'additive':12s} {name:21s} {len(q)} tests, "
                          f"{len(set(site[m]))} sites:  {rate(q[:, 1], site[m])} | {np.mean(q[:, 1] <= 0.01):.1%} | "
                          f"{np.mean(q[:, 1] <= 0.001):.1%};  {np.mean(q[:, 0] <= ALPHA):.1%} | "
                          f"{np.mean(q[:, 0] <= 0.01 * (1 + 1e-9)):.1%}", flush=True)
    print(f"\n({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
