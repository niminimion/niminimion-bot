"""Parse LLM outputs and combine several independent forecasts into one."""
from __future__ import annotations

import math
import re
import statistics

NUM = r"[-+]?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?"

# ---------- parsing ----------

def _num(s: str) -> float:
    return float(s.replace(",", ""))


def _plain(text: str) -> str:
    """Drop Markdown emphasis and table bars, and turn typographic minus signs into '-'."""
    text = re.sub(r"[*`$|]", "", text or "")
    return text.replace("\u2212", "-").replace("\u2013", "-").replace("\u202f", "").replace("\u00a0", " ")


def parse_binary(text: str) -> float | None:
    """Last 'Probability: NN%' in the text, as a fraction."""
    text = _plain(text)
    hits = re.findall(r"probability\s*[:=]\s*(" + NUM + r")\s*%", text, re.I)
    if not hits:
        hits = re.findall(r"(" + NUM + r")\s*%", text)
    if not hits:
        return None
    p = _num(hits[-1]) / 100
    return p if 0 <= p <= 1 else None


def parse_multiple_choice(text: str, options: list[str]) -> list[float] | None:
    """Expects lines 'Option_1: 30%' ... in the given order (last block wins)."""
    text = _plain(text)
    vals = {}
    for m in re.finditer(r"option[_\s]*(\d+)\s*[:=]\s*(" + NUM + r")\s*%?", text, re.I):
        vals[int(m.group(1))] = _num(m.group(2))
    probs = [vals.get(i + 1) for i in range(len(options))]
    if any(p is None for p in probs):
        return None
    s = sum(probs)
    if s <= 0:
        return None
    return [p / s for p in probs]


def parse_percentiles(text: str, wanted: list[int]) -> dict[float, float] | None:
    """Expects lines 'Percentile 10: 123.4' (last occurrence of each wins)."""
    text = _plain(text)
    vals = {}
    for m in re.finditer(r"(?:percentile\s*(\d+)|(\d+)\s*(?:st|nd|rd|th)\s+percentile)(?:\s*\([^)\n]*\))?"
                         r"\s*[:=]\s*(" + NUM + r")", text, re.I):
        vals[int(m.group(1) or m.group(2))] = _num(m.group(3))
    if not all(w in vals for w in wanted):
        return None
    out = {w / 100: vals[w] for w in wanted}
    seq = [out[k] for k in sorted(out)]
    if any(b < a for a, b in zip(seq, seq[1:])):
        return None
    return out

# ---------- aggregation ----------

def _logit(p):
    return math.log(p / (1 - p))


def _sigmoid(x):
    return 1 / (1 + math.exp(-x))


def combine_binary(ps: list[float], extremize: float = 1.0,
                   floor: float = 0.015) -> float:
    """Trimmed mean of log-odds (drop min and max when n>=5), then clamp."""
    ps = [min(max(p, 0.001), 0.999) for p in ps]
    xs = sorted(_logit(p) for p in ps)
    if len(xs) >= 5:
        xs = xs[1:-1]
    p = _sigmoid(extremize * statistics.fmean(xs))
    return round(min(max(p, floor), 1 - floor), 4)


def combine_multiple_choice(runs: list[list[float]], floor: float = 0.01) -> list[float]:
    k = len(runs[0])
    avg = [statistics.fmean(r[i] for r in runs) for i in range(k)]
    avg = [max(a, floor) for a in avg]
    s = sum(avg)
    avg = [round(a / s, 4) for a in avg]
    avg[avg.index(max(avg))] += round(1 - sum(avg), 4)  # exact sum to 1
    return avg


def combine_percentiles(runs: list[dict[float, float]]) -> dict[float, float]:
    """Quantile averaging: mean value at each percentile across runs."""
    keys = sorted(runs[0])
    out = {k: statistics.fmean(r[k] for r in runs) for k in keys}
    seq = [out[k] for k in keys]
    for i in range(1, len(seq)):
        if seq[i] <= seq[i - 1]:
            seq[i] = seq[i - 1] + abs(seq[i - 1]) * 1e-9 + 1e-12
    return dict(zip(keys, seq))
