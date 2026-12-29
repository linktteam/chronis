"""forecast_council: the plain average of four simple forecasters, an 80% range, and when to speak."""
import math
import numpy as np
from . import constants as K
from .series import MIN_DAYS, MIN_PRESENT, cuts, scales, team_value
from .types import FeatureForecast, Forecast, Reason, Withheld

MAX_ABS = 1e12          # larger magnitudes are not daily signals


def _check(values, present, weekday0, today):
    """(list of columns, mask, today) or None. Only days 0..today are read, so later days cannot change anything."""
    if not isinstance(weekday0, (int, np.integer)) or isinstance(weekday0, bool) or not 0 <= weekday0 <= 6:
        return None
    try:
        v, p = np.asarray(values), np.asarray(present)
    except (ValueError, TypeError):
        return None
    if v.dtype.kind not in "fiu" or p.dtype != bool or v.ndim != 2 or p.ndim != 1:
        return None
    if len(v) != len(p) or len(p) == 0 or v.shape[1] == 0:
        return None
    if today is None:
        today = len(p) - 1
    if not isinstance(today, (int, np.integer)) or isinstance(today, bool) or not 0 <= today < len(p):
        return None
    v, p = v[: today + 1].astype(float), p[: today + 1]
    if np.isinf(v).any() or np.isnan(v[p]).any() or (np.abs(v[p]) > MAX_ABS).any():
        return None
    return [v[:, j].tolist() for j in range(v.shape[1])], p.tolist(), int(today)


def _one(x, p, weekday0, today):
    seen = [a for a, q in zip(x, p) if q]
    if max(seen) - min(seen) <= 1e-9 * max(1.0, max(map(abs, seen))):
        return Withheld(Reason.NO_VARIATION)
    rows = [(c, team_value(c)) for c in cuts(x, p, weekday0)]
    cut, value = rows[-1]
    half = K.Z * scales(x, p, rows, K.C, K.N0)[-1]
    direction = None
    if K.SENTENCE_ON and cut.recent >= K.MIN_RECENT:
        if value - K.SPEAK_M * half > cut.usual:
            direction = "more"
        elif value + K.SPEAK_M * half < cut.usual:
            direction = "less"
    return FeatureForecast(value, value - half, value + half, cut.usual, direction)


def forecast(values, present, weekday0, today=None):
    """values: days x features. present: one bool per day. weekday0: weekday of day 0 (Monday = 0).
    today: index of the last day to use (default: the last row). Forecasts the mean of the next 7 days."""
    checked = _check(values, present, weekday0, today)
    if checked is None:
        return Withheld(Reason.BAD_INPUT)
    cols, p, today = checked
    if len(p) < MIN_DAYS or sum(p) < MIN_PRESENT:
        return Withheld(Reason.NOT_ENOUGH_DAYS)
    return Forecast(today, tuple(_one(x, p, int(weekday0), today) for x in cols))
