"""
tide_lite -- plain-language summary of one result, including everything
needed to reproduce it.
"""

from __future__ import annotations

from dataclasses import asdict

from .engine import (MAX_IDENTICAL_SHARE, MONTHS, TideFit, TideResult, bin_significant,
                     _identical_share, _le)


def _bin_names(fit: TideFit, bins) -> str:
    bins = [int(b) for b in bins]
    if fit.config.bin_days == "month":
        return ", ".join(MONTHS[b - 1] for b in bins)
    return ", ".join(f"bin {b}" for b in bins)


def summarize(fit: TideFit, result: TideResult, alpha: float = 0.05) -> str:
    """A short plain-language report of `result`: what was compared, the
    answer, which bins drove it, the size of the difference, the caveats
    that apply to this data, and the settings needed to reproduce it."""
    from . import __version__
    sig = _le(result.p_value, alpha)
    years = result.treatment_years or []
    direction = {"two-sided": "higher or lower than", "greater": "higher than",
                 "less": "lower than"}[result.alternative]
    first, last = fit.years_used[0], fit.years_used[-1]
    period = ", ".join(map(str, years))
    if result.mode == "confidence":
        period = f"the average of {period}"
    floor = 1.0 / (result.n_reference + 1)
    if result.p_value <= floor * (1 + 1e-9):
        p_text = (f"p <= {floor:.2g}, the smallest value {result.n_reference} "
                  f"synthetic years can give")
    else:
        p_text = f"p = {result.p_value:.4g}"
    answer = ("YES: the period was outside the site's normal range" if sig else
              "NO: no departure from the site's normal range was detected")
    out = [
        f"Question: were {period} values {direction} the site's "
        f"normal range ({len(fit.years_used)} historical years, {first}-{last})?",
        f"Answer: {answer} at alpha={alpha} "
        f"({p_text}; {'at most' if sig else 'more than'} alpha).",
    ]
    flagged = bin_significant(result, alpha)
    if sig:
        out.append(f"Bins outside the normal range: {_bin_names(fit, fit.bins[flagged])}.")
    tested = ~result.missing_bins
    out.append(
        f"Typical difference from the historical level: {result.effect_size_trend_adjusted:+.4g} "
        f"(units of {fit.value_col!r}; median over {int(tested.sum())} tested bins"
        + (", after allowing for the historical trend)" if fit.trend["applied"] else ")")
        + "."
    )
    if result.whole_year is not None:
        w = result.whole_year
        lo, hi = w.interval(alpha)
        found = ("YES: the period as a whole was outside the normal range"
                 if _le(w.p_value, alpha) else "NO: no shift of the period as a whole was detected")
        unit = "natural-log units, 0.1 is about +10%" if fit.trend["log_space"] else f"units of {fit.value_col!r}"
        out.append(f"Whole-year test (a separate question): {found} at alpha={alpha} (p = {w.p_value:.4g}). "
                   f"Shift {w.difference:+.4g}, two-sided {1 - alpha:.0%} interval {lo:+.4g} to {hi:+.4g} ({unit}).")
    if result.missing_bins.any():
        out.append(f"Not tested (no data): {_bin_names(fit, fit.bins[result.missing_bins])}.")

    notes = []
    if not sig:
        notes.append("Not significant means no difference was detected, not that none "
                     "exists; check estimate_power for the size of change this record can detect.")
    if result.whole_year is not None:
        notes.append("Two tests were run. Report the one chosen before looking at the data; "
                     "picking whichever is significant raises the false-alarm rate.")
        share = _identical_share(fit, ~result.missing_bins)
        if share >= MAX_IDENTICAL_SHARE:
            notes.append(f"Do not rely on the whole-year test here: about {share:.0%} of the "
                         f"historical values are identical (usually non-detects).")
    if fit.trend["applied"]:
        unit = "log units" if fit.trend["log_space"] else f"{fit.value_col}"
        notes.append(f"A historical trend of {fit.trend['slope_per_year']:+.3g} {unit}/year was "
                     f"removed (Mann-Kendall p={fit.trend['mk_p']:.3f}) and projected to the tested year, "
                     f"so the trend continuing counts as normal. If the question is change from "
                     f"the historical level itself, use detrend_mode='none'.")
    if len(fit.years_used) < 10:
        notes.append(f"Only {len(fit.years_used)} historical years: only large changes are detectable.")
    if fit.between_year_var_frac >= 0.5:
        notes.append(f"{fit.between_year_var_frac:.0%} of normal variation is whole-year shifts "
                     f"(wet/dry years), so a change affecting the whole year is hard to "
                     f"tell apart from an unusual year.")
    if fit.extreme_values:
        notes.append(f"Extreme historical values, to check for errors: {fit.describe_extremes()}. "
                     f"In a short record one such value can hide a real change.")
    if fit.years_dropped:
        notes.append(f"Historical years left out: {fit.years_dropped}.")
    if fit.bins_dropped:
        notes.append(f"Bins left out: {fit.bins_dropped}.")
    notes.append("Unusual is not the same as caused by a particular activity; "
                 "check other explanations (flow, rainfall, method changes).")
    out += ["Notes:"] + [f"  - {n}" for n in notes]

    settings = ", ".join(f"{k}={v!r}" for k, v in asdict(fit.config).items())
    out.append(
        f"Reproduce with: tide_lite {__version__}; TideConfig({settings}); "
        f"mode={result.mode!r}, alternative={result.alternative!r}, "
        f"rng={result.seed if result.seed is not None else 'NOT SEEDED'}; "
        f"fit fingerprint {fit.fingerprint()}."
    )
    return "\n".join(out)
