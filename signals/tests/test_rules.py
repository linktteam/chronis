"""One test per rule that the other files do not pin down on their own."""
import ast
import json
import math
import os
import pathlib
import subprocess
import sys
import numpy as np
import pytest
from chronis_signals import constants as K, forecast
from chronis_signals.series import cuts, scales, team_value
from made_up import person

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_shipped_switch_is_off():
    assert K.SENTENCE_ON is False
    g = np.random.default_rng(1)
    x = 10 + g.normal(size=(60, 1))
    x[-7:] += 8
    assert forecast(x, np.ones(60, bool), 0).features[0].direction is None


def test_frozen_constants():
    assert (K.C, K.N0, K.Z, K.SPEAK_M, K.MIN_RECENT) == (0.7, 112, 1.0907, 1.5, 4)


@pytest.mark.parametrize("seed", range(5))
def test_masked_form_matches_reference(seed):
    """Part A: with the future mask the weekday effects no longer cancel."""
    X, p = person(seed, missing=0.35, weekend=4.0)
    x = np.where(p, X[:, 0], 0.0)
    ahead = lambda t: [h for h in range(1, 8) if t + h < len(p) and p[t + h]]
    for c in cuts(x.tolist(), p.tolist(), 3, ahead):
        t, n = c.t, c.t + 1
        pp, past = p[:n], x[:n]
        mu = past[pp].mean()
        d = (np.arange(n) + 3) % 7
        eff = np.zeros(7)
        for k in range(7):
            s = pp & (d == k)
            if s.sum():
                eff[k] = (past[s].mean() - mu) * s.sum() / (s.sum() + 4)
        eff -= eff.mean()
        steps = np.array(ahead(t))
        we = eff[(t + steps + 3) % 7].mean()
        R = np.where(pp, past - mu - eff[d], 0.0)
        o = pp[1:] & pp[:-1]
        phi = np.clip((R[1:][o] * R[:-1][o]).mean() / max((R[pp] ** 2).mean(), 1e-9), 0, .95)
        last = np.flatnonzero(pp)[-1]
        carry = mu + we + R[last] * (phi ** (steps + t - last)).mean()
        l28 = past[max(0, n - 28):][pp[max(0, n - 28):]]
        l14 = past[max(0, n - 14):][pp[max(0, n - 14):]]
        assert (c.own, c.carry) == pytest.approx((mu + we, carry), rel=1e-12)
        assert c.last28 == pytest.approx((l28.mean() if len(l28) >= 5 else mu) + we, rel=1e-12)
        assert c.last14 == pytest.approx(l14.mean() if len(l14) >= 2 else mu, rel=1e-12)
        assert c.share14 == pytest.approx(pp[-14:].mean())
        assert c.sd == pytest.approx(past[pp].std(), rel=1e-12)


def test_weekday_label_of_day_0_changes_nothing():
    """weekday0 only names the groups: the days ahead are renamed with them, with or without missing days ahead."""
    X, p = person(2, weekend=5.0)
    x = np.where(p, X[:, 0], 0.0).tolist()
    a = forecast(X, p, 0).features[0]
    part = list(cuts(x, p.tolist(), 0, lambda t: [1, 2, 3]))[-1]
    for dow in range(1, 7):
        assert forecast(X, p, dow).features[0].value == pytest.approx(a.value, rel=1e-12)
        assert list(cuts(x, p.tolist(), dow, lambda t: [1, 2, 3]))[-1].own == pytest.approx(part.own, rel=1e-12)


def test_carry_over_is_capped():
    x = np.arange(60, dtype=float)                      # a pure ramp: lag-one product over variance is near 1
    got = list(cuts(x.tolist(), [True] * 60, 0))[-1]
    d = np.arange(60) % 7
    eff = np.array([(x[d == k].mean() - x.mean()) * (d == k).sum() / ((d == k).sum() + 4) for k in range(7)])
    eff -= eff.mean()
    R = x - x.mean() - eff[d]
    assert (R[1:] * R[:-1]).mean() / (R ** 2).mean() > 0.95
    assert got.carry == pytest.approx(got.own + R[-1] * np.mean(0.95 ** np.arange(1, 8)), rel=1e-12)


def brute_scales(x, p, rows, c, n0):
    out = []
    for cut, _ in rows:
        sq = []
        for q, v in rows:
            days = [x[i] for i in range(q.t + 1, q.t + 8) if i < len(x) and p[i]]
            if q.t + 7 <= cut.t and len(days) >= 3:
                sq.append((sum(days) / len(days) - v) ** 2)
        out.append(math.sqrt((n0 * (c * cut.sd) ** 2 + sum(sq)) / (n0 + len(sq))))
    return out


@pytest.mark.parametrize("seed", range(4))
def test_past_errors_need_three_days(seed):
    X, p = person(seed, T=90, missing=0.6)
    x, p = np.where(p, X[:, 0], 0.0).tolist(), p.tolist()
    rows = [(c, team_value(c)) for c in cuts(x, p, 1)]
    assert rows and scales(x, p, rows, 0.7, 14) == pytest.approx(brute_scales(x, p, rows, 0.7, 14), rel=1e-12)


def test_modules_touch_nothing_outside():
    allowed = {"math", "numpy", "dataclasses", "enum", "typing"}
    for f in (ROOT / "chronis_signals").glob("*.py"):
        for n in ast.walk(ast.parse(f.read_text())):
            if isinstance(n, ast.Import):
                assert {a.name for a in n.names} <= allowed, f
            if isinstance(n, ast.ImportFrom) and n.level == 0:
                assert n.module in allowed, f
            if isinstance(n, ast.Name):
                assert n.id not in ("open", "eval", "exec", "__import__", "globals"), f
            assert not isinstance(n, ast.Global), f


DIGEST = """
import sys, hashlib; sys.path[:0] = [sys.argv[1], sys.argv[1] + '/tests']
from chronis_signals import forecast
from made_up import person
h = hashlib.sha256()
for s in range(8):
    X, p = person(s, T=200, F=4)
    for f in forecast(X, p, s % 7).features:
        h.update(repr((f.value.hex(), f.low.hex(), f.high.hex(), f.usual.hex())).encode())
print(h.hexdigest())
"""


def test_same_bits_under_other_processor_kernels():
    out = set()
    for extra in ({"OPENBLAS_CORETYPE": "Haswell"}, {"OPENBLAS_CORETYPE": "SkylakeX"},
                  {"NPY_DISABLE_CPU_FEATURES": "AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL"}):
        r = subprocess.run([sys.executable, "-c", DIGEST, str(ROOT)], env={**os.environ, **extra}, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        out.add(r.stdout)
    assert len(out) == 1


def test_harness_marks_on_made_up_series():
    """right / spoken / judgeable, recomputed by hand"""
    import lib, marks, studies
    cal = dict(c=K.C, n0=K.N0, z=K.Z)
    people = []
    for seed in range(12):
        X, p = person(seed, T=90, F=2, ar=0.9, missing=0.2)
        people.append([lib.one_series(studies.Series("steps" if j == 0 else "hr", np.where(p, X[:, j], 0.0).tolist(), p.tolist(), 1))
                       for j in range(2)])
    got = marks.study(people, "four", cal, 1.0)
    said = right = act = speakers = inside = total = 0
    for person_ in people:
        mine = 0
        for r in person_:
            value, half = marks.arrays(r, "four", cal)
            for i in range(len(value)):
                if not (np.isfinite(r["y"][i]) and r["t"][i] >= 13 and r["sd"][i] > 1e-9):
                    continue
                total += 1
                inside += abs(r["y"][i] - value[i]) <= half[i]
                if r["recent"][i] >= 4 and abs(value[i] - r["usual"][i]) > half[i]:
                    mine += 1
                    ok = (r["y"][i] - r["usual"][i]) * (value[i] - r["usual"][i]) > 0
                    right += ok
                    act += r["activity"]
        said += mine
        speakers += mine > 0
    assert (got["spoken"], got["right"], got["activity_spoken"], got["people_spoken_to"]) == (said, right, act, speakers)
    assert said > 30 and right < said and got["judgeable"] == (speakers >= 5)
    assert got["coverage"] == pytest.approx(inside / total)
    few = marks.study(people[:4], "four", cal, 1.0)
    assert few["spoken"] >= 30 and few["people_spoken_to"] < 5 and few["judgeable"] is False


def test_recorded_verdicts_follow_from_the_recorded_numbers():
    r = json.loads((ROOT / "evidence" / "confirmation.json").read_text())
    rows = {n: s[f"m={r['speak_m']}"] for n, s in r["studies"].items()}
    assert set(rows) == {"nh_conf", "norway_conf", "barka", "lifesnaps", "california"}
    assert r["mark_B"]["met"] == all(0.75 <= v["coverage"] <= 0.85 for v in rows.values()) == False
    judged = [v for v in rows.values() if v["spoken"] >= 30 and v["people_spoken_to"] >= 5]
    act = sum(v["activity_right"] for v in rows.values()) / sum(v["activity_spoken"] for v in rows.values())
    assert r["mark_C"]["met"] == (len(judged) >= 3 and all(v["right_share"] >= 0.85 for v in judged) and act >= 0.85) == False
