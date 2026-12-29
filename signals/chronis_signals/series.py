"""One feature, one person, one forward pass. Everything at cutoff t uses days 0..t only.
Plain Python floats and math.fsum: no BLAS and no SIMD kernel enters a result."""
import math
from typing import NamedTuple

H = 7
MIN_DAYS, MIN_PRESENT = 14, 10          # below this: no forecast
ALPHAS = (0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4)
PHI_MAX, SHRINK, FORGET = 0.95, 4, 0.995
MIN_TARGET = 3                          # present days a past 7-day window needs to count as a past error


class Cut(NamedTuple):
    t: int
    own: float      # own average + weekday effect
    last7: float
    carry: float    # carry-over + weekday
    slow: float     # slow level + weekday
    usual: float    # own average
    last14: float
    last28: float
    share14: float  # share of present days among the last 14
    sd: float       # sd of the present days so far
    recent: int     # present days among the last 7


def _mean(v):
    return math.fsum(v) / len(v)


def cuts(x, p, weekday0, ahead=None):
    """Yield a Cut for every cutoff that has enough days.
    ahead(t) -> the steps h in 1..7 the forecast is for. Default: all seven (the product form).
    It exists only so the harness can repeat the reference, which used the future presence mask."""
    lev, se, seen, first = [0.0] * len(ALPHAS), [1e-9] * len(ALPHAS), 0, True
    days, vals = [], []                 # present days so far
    for t in range(len(x)):
        if p[t]:
            v = x[t]
            if first:
                lev, first = [v] * len(ALPHAS), False
            if seen:
                se = [s * FORGET + (v - l) ** 2 for s, l in zip(se, lev)]
            lev = [l + a * (v - l) for a, l in zip(ALPHAS, lev)]
            seen += 1
            days.append(t)
            vals.append(v)
        n = t + 1
        if n < MIN_DAYS or len(vals) < MIN_PRESENT:
            continue
        mu = _mean(vals)
        groups = [[] for _ in range(7)]
        for d, v in zip(days, vals):
            groups[(d + weekday0) % 7].append(v)
        eff = [(_mean(g) - mu) * len(g) / (len(g) + SHRINK) if g else 0.0 for g in groups]
        centre = _mean(eff)
        eff = [e - centre for e in eff]
        steps = range(1, H + 1) if ahead is None else ahead(t)
        if not steps:
            continue
        we = _mean([eff[(t + h + weekday0) % 7] for h in steps])
        r = [v - mu - eff[(d + weekday0) % 7] for d, v in zip(days, vals)]
        pairs = [r[i] * r[i - 1] for i in range(1, len(r)) if days[i] == days[i - 1] + 1]
        var = math.fsum(a * a for a in r) / len(r)
        phi = min(max(_mean(pairs) / max(var, 1e-9), 0.0), PHI_MAX) if pairs else 0.0
        gap = t - days[-1]
        carry = mu + we + r[-1] * _mean([phi ** (h + gap) for h in steps])

        def window(width, need):
            w = []
            for d, v in zip(reversed(days), reversed(vals)):
                if d <= t - width:
                    break
                w.append(v)
            return (_mean(w) if len(w) >= need else mu), len(w)

        last7, recent = window(7, 2)
        last14, n14 = window(14, 2)
        last28, _ = window(28, 5)
        sd = math.sqrt(math.fsum((v - mu) ** 2 for v in vals) / len(vals))
        best = min(range(len(ALPHAS)), key=se.__getitem__)
        yield Cut(t, mu + we, last7, carry, lev[best] + we, mu, last14, last28 + we, n14 / min(n, 14), sd, recent)


def target(x, p, t):
    """Mean of the present days among t+1..t+7, or None. Looks ahead: for scoring and for errors already in the past."""
    if t + H >= len(x):
        return None
    v = [x[i] for i in range(t + 1, t + H + 1) if p[i]]
    return _mean(v) if len(v) >= MIN_TARGET else None


def team_value(cut, extra=()):
    return _mean([cut.own, cut.last7, cut.carry, cut.slow, *extra])


def scales(x, p, rows, c, n0):
    """rows: [(Cut, forecast)] in cutoff order. The range scale s_t of each row: the series' own past errors, blended with c*sd."""
    out, done, sq = [], 0, []
    for cut, _ in rows:
        while done < len(rows) and rows[done][0].t + H <= cut.t:    # all 7 target days have passed
            past, pred = rows[done]
            y = target(x, p, past.t)
            if y is not None:
                sq.append((y - pred) ** 2)
            done += 1
        out.append(math.sqrt((n0 * (c * cut.sd) ** 2 + math.fsum(sq)) / (n0 + len(sq))))
    return out
