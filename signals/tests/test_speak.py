import numpy as np
import pytest
from chronis_signals import constants as K, forecast
from made_up import person


@pytest.fixture(autouse=True)
def sentence_on(monkeypatch):
    """the rule is tested with the switch on; the shipped switch is off (test_shipped_switch_is_off)"""
    monkeypatch.setattr(K, "SENTENCE_ON", True)


def step(level, seed=1, T=60, last=7):
    """flat noisy days, then `last` days shifted by `level`"""
    g = np.random.default_rng([seed, 5])
    x = 10 + g.normal(size=(T, 1))
    x[-last:] += level
    return x, np.ones(T, bool)


@pytest.mark.parametrize("level,word", [(8.0, "more"), (-8.0, "less"), (0.0, None)])
def test_direction(level, word):
    x, p = step(level)
    assert forecast(x, p, 0).features[0].direction == word


def test_silent_with_few_recent_days():
    x, p = step(8.0)
    p[-7:] = False
    p[-3:] = True
    assert forecast(x, p, 0).features[0].direction is None
    p[-4] = True
    assert forecast(x, p, 0).features[0].direction == "more"


def test_speaks_only_outside_the_stricter_range():
    seen = 0
    for seed in range(600):
        X, p = person(seed, T=60, F=1, ar=0.85, missing=0.1)
        f = forecast(X, p, 0).features[0]
        half = (f.high - f.low) / 2
        recent = p[-7:].sum() >= K.MIN_RECENT
        want = "more" if recent and f.value - K.SPEAK_M * half > f.usual else \
               "less" if recent and f.value + K.SPEAK_M * half < f.usual else None
        assert f.direction == want
        seen += abs(f.value - f.usual) > half and f.direction is None     # outside 80% range, still silent
    assert K.SPEAK_M > 1 and seen > 0 or K.SPEAK_M == 1


@pytest.mark.parametrize("seed", range(5))
def test_harness_speaks_like_the_module(seed):
    import lib, marks, studies
    X, p = person(seed, T=80, F=1, ar=0.8, missing=0.3)
    x = np.where(p, X[:, 0], 0.0)
    r = lib.one_series(studies.Series("steps", x.tolist(), p.tolist(), 2))
    value, half = marks.arrays(r, "four", dict(c=K.C, n0=K.N0, z=K.Z))
    more, less = marks.speak_mask(r, value, half, K.SPEAK_M)
    for i, t in enumerate(r["t"].astype(int)):
        if lib.cases(r)[i]:
            f = forecast(X, p, 2, today=t).features[0]
            assert f.direction == ("more" if more[i] else "less" if less[i] else None), t
            assert f.value == pytest.approx(value[i], rel=1e-12)
