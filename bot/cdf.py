"""Numeric/discrete CDF construction for the Metaculus forecast API.

Pure-Python port of the logic in Metaculus' official template
(main_with_no_framework.py, NumericDistribution): percentiles -> CDF on the
question's (linear or log) scale -> standardized CDF that the API accepts.
"""
from __future__ import annotations

import math

DEFAULT_CDF_SIZE = 201
MAX_NUMERIC_PMF_VALUE = 0.2


def max_pmf(cdf_size: int, wiggle: bool = True) -> float:
    cap = MAX_NUMERIC_PMF_VALUE * ((DEFAULT_CDF_SIZE - 1) / (cdf_size - 1))
    return cap * 0.95 if wiggle else cap


def nominal_to_loc(v: float, lo: float, hi: float, zp: float | None) -> float:
    if zp is None:
        return (v - lo) / (hi - lo)
    d = (hi - zp) / (lo - zp)
    if v == zp:
        v += 1e-10
    arg = (v - lo) * (d - 1) + (hi - lo)
    arg = max(arg, 1e-300)
    return (math.log(arg) - math.log(hi - lo)) / math.log(d)


def loc_to_nominal(loc: float, lo: float, hi: float, zp: float | None) -> float:
    if zp is None:
        return lo + (hi - lo) * loc
    d = (hi - zp) / (lo - zp)
    return lo + (hi - lo) * (d ** loc - 1) / (d - 1)


def _clean(percentiles: dict[float, float], lo, hi, zp) -> list[tuple[float, float]]:
    """Sort, drop junk, force strictly increasing values (in percent units)."""
    pts = sorted((float(p), float(v)) for p, v in percentiles.items()
                 if 0 < p < 1 and v is not None and math.isfinite(v))
    if len(pts) < 2:
        raise ValueError("need at least 2 percentiles")
    span = abs(hi - lo)
    out: list[tuple[float, float]] = []
    for p, v in pts:
        if zp is not None and v <= zp:
            v = zp + 1e-9 * span
        if out and v <= out[-1][1]:
            v = out[-1][1] + 1e-6 * span
        out.append((p * 100, v))
    return out


def _with_bounds(pts, lo, hi, open_lo, open_hi):
    d = dict(pts)
    span = abs(hi - lo)
    buf = 1 if span > 100 else 0.01 * span
    for p, v in list(d.items()):
        if not open_lo and v <= lo + buf:
            d[p] = lo + buf
        if not open_hi and v >= hi - buf:
            d[p] = hi - buf
    pmax, pmin = max(d), min(d)
    if open_hi:
        if hi > d[pmax]:
            d[100 - 0.5 * (100 - pmax)] = hi
    else:
        d[100] = hi
    if open_lo:
        if lo < d[pmin]:
            d[0.5 * pmin] = lo
    else:
        d[0] = lo
    items = sorted(d.items())
    # keep values non-decreasing after the bound adjustments
    fixed = []
    for p, v in items:
        if fixed and v < fixed[-1][1]:
            v = fixed[-1][1]
        fixed.append((p / 100, v))
    return fixed


def _interp(mapping: list[tuple[float, float]], x: float) -> float:
    if x <= mapping[0][0]:
        return mapping[0][1]
    if x >= mapping[-1][0]:
        return mapping[-1][1]
    for (x0, y0), (x1, y1) in zip(mapping, mapping[1:]):
        if x0 - 1e-10 <= x <= x1 + 1e-10:
            if x1 - x0 < 1e-15:
                return y1
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return mapping[-1][1]


def standardize(cdf: list[float], open_lo: bool, open_hi: bool) -> list[float]:
    n = len(cdf)
    lower_to = 0.0 if open_lo else cdf[0]
    upper_to = 1.0 if open_hi else cdf[-1]
    mass = upper_to - lower_to
    if mass <= 0:
        mass = 1.0
    out = []
    for i, F in enumerate(cdf):
        loc = i / (n - 1)
        r = (F - lower_to) / mass
        if open_lo and open_hi:
            out.append(0.988 * r + 0.01 * loc + 0.001)
        elif open_lo:
            out.append(0.989 * r + 0.01 * loc + 0.001)
        elif open_hi:
            out.append(0.989 * r + 0.01 * loc)
        else:
            out.append(0.99 * r + 0.01 * loc)
    cdf = out
    pmf = [cdf[0]] + [cdf[i] - cdf[i - 1] for i in range(1, n)] + [1 - cdf[-1]]
    cap = max_pmf(n)

    def capped(scale):
        return [pmf[0]] + [min(cap, scale * x) for x in pmf[1:-1]] + [pmf[-1]]

    lo_s = hi_s = scale = 1.0
    while sum(capped(hi_s)) < 1.0:
        hi_s *= 1.2
    for _ in range(100):
        scale = 0.5 * (lo_s + hi_s)
        s = sum(capped(scale))
        if s < 1.0:
            lo_s = scale
        else:
            hi_s = scale
        if s == 1.0 or hi_s - lo_s < 2e-5:
            break
    pmf = capped(scale)
    inner = sum(pmf[1:-1])
    k = (cdf[-1] - cdf[0]) / inner
    pmf = [pmf[0]] + [x * k for x in pmf[1:-1]] + [pmf[-1]]
    res, acc = [], 0.0
    for x in pmf[:-1]:
        acc += x
        res.append(round(acc, 10))
    return res


def build_cdf(percentiles: dict[float, float], *, lo: float, hi: float,
              zp: float | None, open_lo: bool, open_hi: bool,
              cdf_size: int = DEFAULT_CDF_SIZE) -> list[float]:
    """percentiles: {0.1: value, 0.5: value, ...} -> standardized CDF list."""
    pts = _clean(percentiles, lo, hi, zp)
    bounded = _with_bounds(pts, lo, hi, open_lo, open_hi)
    mapping = [(nominal_to_loc(v, lo, hi, zp), p) for p, v in bounded]
    # make locations strictly increasing for interpolation
    clean_map = []
    for x, y in mapping:
        if clean_map and x <= clean_map[-1][0]:
            x = clean_map[-1][0] + 1e-12
        clean_map.append((x, y))
    raw = [_interp(clean_map, i / (cdf_size - 1)) for i in range(cdf_size)]
    return standardize(raw, open_lo, open_hi)


def validate_cdf(cdf: list[float], open_lo: bool, open_hi: bool) -> list[str]:
    """Return a list of problems (empty == OK) per the API's documented rules."""
    errs = []
    n = len(cdf)
    min_step = 0.01 / (n - 1)
    for i in range(1, n):
        if cdf[i] - cdf[i - 1] < min_step - 1e-9:
            errs.append(f"step {i} too small: {cdf[i] - cdf[i - 1]:.6g}")
            break
        if cdf[i] - cdf[i - 1] > max_pmf(n, wiggle=False) + 1e-9:
            errs.append(f"step {i} too large: {cdf[i] - cdf[i - 1]:.6g}")
            break
    if open_lo and cdf[0] < 0.001 - 1e-12:
        errs.append("open lower bound needs cdf[0] >= 0.001")
    if not open_lo and abs(cdf[0]) > 1e-9:
        errs.append("closed lower bound needs cdf[0] == 0")
    if open_hi and cdf[-1] > 0.999 + 1e-12:
        errs.append("open upper bound needs cdf[-1] <= 0.999")
    if not open_hi and abs(cdf[-1] - 1) > 1e-9:
        errs.append("closed upper bound needs cdf[-1] == 1")
    return errs
