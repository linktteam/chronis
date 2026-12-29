import numpy as np
import pytest
from chronis_signals import FeatureForecast, Forecast, Reason, Withheld, forecast
from chronis_signals.series import cuts, team_value
from made_up import person


def reference_members(x, p, dow, t):
    """The reviewer's four members at one cutoff, written with numpy as in council4_uni, product form (all 7 days)."""
    al = np.array([.02, .05, .1, .15, .2, .3, .4])
    lev, se, seen = np.full(7, x[p][0]), np.full(7, 1e-9), 0
    for u in range(t + 1):
        if p[u]:
            if seen:
                se = se * 0.995 + (x[u] - lev) ** 2
            lev = lev + al * (x[u] - lev)
            seen += 1
    n = t + 1
    pp, past = p[:n], x[:n]
    mu = past[pp].mean()
    d = (np.arange(n) + dow) % 7
    eff = np.zeros(7)
    for k in range(7):
        s = pp & (d == k)
        if s.sum():
            eff[k] = (past[s].mean() - mu) * s.sum() / (s.sum() + 4)
    eff -= eff.mean()
    we = eff[(np.arange(n, n + 7) + dow) % 7].mean()
    l7 = past[max(0, n - 7):][pp[max(0, n - 7):]]
    R = np.where(pp, past - mu - eff[d], 0.0)
    o = pp[1:] & pp[:-1]
    phi = np.clip((R[1:][o] * R[:-1][o]).mean() / max((R[pp] ** 2).mean(), 1e-9), 0, .95) if o.any() else 0
    hs = np.arange(1, 8) + n - 1 - np.flatnonzero(pp)[-1]
    return [mu + we, l7.mean() if len(l7) >= 2 else mu, mu + we + R[np.flatnonzero(pp)[-1]] * (phi ** hs).mean(),
            lev[se.argmin()] + we]


@pytest.mark.parametrize("seed", range(6))
def test_members_match_reference(seed):
    X, p = person(seed, missing=0.3)
    x = np.where(p, X[:, 0], 0.0)
    got = {c.t: c for c in cuts(x.tolist(), p.tolist(), seed % 7)}
    for t, c in got.items():
        assert [c.own, c.last7, c.carry, c.slow] == pytest.approx(reference_members(x, p, seed % 7, t), rel=1e-12), t


def test_value_is_plain_average():
    X, p = person(1)
    out = forecast(X, p, 2)
    last = list(cuts(np.where(p, X[:, 1], 0.0).tolist(), p.tolist(), 2))[-1]
    assert out.features[1].value == pytest.approx((last.own + last.last7 + last.carry + last.slow) / 4, rel=1e-14)
    assert team_value(last) == out.features[1].value


def test_typed_result():
    X, p = person(2)
    out = forecast(X, p, 0)
    assert isinstance(out, Forecast) and out.today == len(p) - 1 and len(out.features) == 3
    for f in out.features:
        assert isinstance(f, FeatureForecast) and f.low < f.value < f.high and f.direction in ("more", "less", None)
        assert all(np.isfinite([f.value, f.low, f.high, f.usual]))
    assert out.features[0].usual == pytest.approx(X[p, 0].mean(), rel=1e-12)


def bad(X, p):
    a = X.copy(); a[np.flatnonzero(p)[3], 1] = np.nan
    b = X.copy(); b[np.flatnonzero(~p)[0], 0] = np.inf
    c = X.copy(); c[np.flatnonzero(p)[3], 0] = 1e13
    return {"nan on present day": (a, p, 0), "infinity on absent day": (b, p, 0), "huge": (c, p, 0),
            "one dimension": (X[:, 0], p, 0), "length": (X, p[:-1], 0), "mask not bool": (X, p.astype(int), 0),
            "no features": (X[:, :0], p, 0), "empty": (X[:0], p[:0], 0), "weekday 7": (X, p, 7), "weekday -1": (X, p, -1),
            "weekday float": (X, p, 1.0), "weekday bool": (X, p, True), "text": (X.astype(str), p, 0),
            "ragged": ([[1.0], [1.0, 2.0]], [True, True], 0), "mask two dims": (X, X > 0, 0)}


@pytest.mark.parametrize("case", list(bad(*person(3))))
def test_bad_input_gives_no_number(case):
    assert forecast(*bad(*person(3))[case]) == Withheld(Reason.BAD_INPUT), case


@pytest.mark.parametrize("today", [-1, 120, 3.0, True])
def test_bad_today(today):
    X, p = person(3)
    assert forecast(X, p, 0, today=today) == Withheld(Reason.BAD_INPUT)


def test_nan_on_absent_day_is_ignored():
    X, p = person(4)
    Y = X.copy(); Y[~p] = -5.0
    assert forecast(X, p, 1) == forecast(Y, p, 1)


def test_too_few_days():
    X, p = person(5, missing=0.0)
    assert forecast(X[:13], p[:13], 0) == Withheld(Reason.NOT_ENOUGH_DAYS)
    assert isinstance(forecast(X[:14], p[:14], 0), Forecast)
    q = p[:40].copy(); q[9:] = False
    assert forecast(X[:40], q, 0) == Withheld(Reason.NOT_ENOUGH_DAYS)
    q[9] = True
    assert isinstance(forecast(X[:40], q, 0), Forecast)


def test_constant_feature_gives_no_number():
    X, p = person(6)
    X[p, 1] = 4.2
    out = forecast(X, p, 0)
    assert out.features[1] == Withheld(Reason.NO_VARIATION)
    assert isinstance(out.features[0], FeatureForecast)


@pytest.mark.parametrize("today", [13, 30, 77])
def test_never_looks_ahead(today):
    X, p = person(7)
    before = forecast(X, p, 3, today=today)
    Y, q = X.copy(), p.copy()
    Y[today + 1:] = 1000.0 + np.arange(len(p) - today - 1)[:, None]
    q[today + 1:] = ~q[today + 1:]
    Y[today + 1] = np.inf
    assert forecast(Y, q, 3, today=today) == before
    assert forecast(X[: today + 1], p[: today + 1], 3) == before


def test_same_input_same_output_and_input_untouched():
    X, p = person(8)
    X0, p0 = X.copy(), p.copy()
    assert forecast(X, p, 0) == forecast(X, p, 0)
    np.testing.assert_array_equal(X, X0)
    np.testing.assert_array_equal(p, p0)
