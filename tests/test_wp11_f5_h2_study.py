"""WP11 F5 H2 study and evaluation helpers (criteria Part 3f): planted cells, K-rule candidates, the success rule, the short-stretch rates, delays and the pack KL."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "integration_report", "wp11", "scripts"))
import f5_h2_eval as E  # noqa: E402
import f5_h2_pack as HP  # noqa: E402
import f5_h2_study as S  # noqa: E402


def _runs(lab):
    return [(a, e, v) for a, e, v in E.runs(lab)]


# ---------------------------------------------------------------- planted cells
def test_cells_and_constants_are_the_declared_ones():
    assert S.CELLS == ("i", "ii2", "ii3", "ii4", "iii", "iv") and S.PLANTED_K == {"i": 3, "ii2": 2, "ii3": 3, "ii4": 4, "iii": 3, "iv": 3}
    assert (S.N_DAYS, S.T_TRAIN, S.K_RANGE, S.N_INIT, S.N_ITER) == (150, 120, (2, 3, 4, 5, 6), 10, 100)
    assert S.CYCLE_MEANS == (24.0, 12.0, 8.0) and S.CYCLE_LOGSD == 0.3 and (S.EQ_MEAN, S.EQ_LOGSD) == (14.0, 0.35) and S.CLIP == (7, 45)
    assert S.STRETCH_LEN == (3, 6) and S.STRETCH_BLOCK == 30 and S.STRETCH_HOST_MIN == 20
    assert S.STRATUM_SEP == {"hard": (0.5, 0.8), "medium": (0.8, 1.3), "easy": (1.3, 2.0)}
    assert len(S.all_jobs()) == 3 * 108 + 2 * 36


@pytest.mark.parametrize("cell", ["i", "ii2", "ii3", "ii4", "iii"])
def test_planted_phases_respect_the_clip_except_the_censored_ends(cell):
    for user in (12001, 12010, 12018):
        lab, st = S.planted_labels(cell, user)
        assert lab.shape == (150,) and st == [] and set(lab.tolist()) <= set(range(S.PLANTED_K[cell]))
        r = _runs(lab)
        assert all(7 <= e - a <= 45 for a, e, _ in r[1:-1])
        assert all(r[i][2] != r[i + 1][2] for i in range(len(r) - 1))


def test_first_phase_is_left_censored():
    firsts = [E.runs(S.planted_labels(c, u)[0])[0] for c in ("i", "ii3") for u in range(12001, 12019)]
    assert any(e - a < 7 for a, e, _ in firsts)


def test_cell_i_is_an_ordered_cycle_with_unequal_dwells():
    lens = {0: [], 1: [], 2: []}
    for user in range(12001, 12019):
        lab, _ = S.planted_labels("i", user)
        r = _runs(lab)
        assert all(r[i + 1][2] == (r[i][2] + 1) % 3 for i in range(len(r) - 1))
        for a, e, v in r[1:-1]:
            lens[v].append(e - a)
    m = [np.mean(lens[k]) for k in range(3)]
    assert m[0] > m[1] > m[2] and abs(m[0] - 24) < 4 and abs(m[2] - 8) < 2


def test_cell_ii_order_is_random_not_a_cycle():
    succ = []
    for user in range(12001, 12019):
        r = _runs(S.planted_labels("ii3", user)[0])
        succ += [(r[i + 1][2] - r[i][2]) % 3 for i in range(len(r) - 1)]
    assert 0.3 < np.mean(np.asarray(succ) == 1) < 0.7


def test_cell_iv_inserts_short_stretches_inside_long_phases():
    base_cell = S.planted_labels("ii3", 12005)[0]
    n = 0
    for user in range(12001, 12019):
        lab, st = S.planted_labels("iv", user)
        for s, L, r, host in st:
            n += 1
            assert 3 <= L <= 6 and r != host and np.all(lab[s:s + L] == r) and lab[s - 1] == host and lab[s + L] == host
            assert (s // 30) == ((s + L - 1) // 30)                          # inside one 30-day block
        base = lab.copy()
        for s, L, r, host in st:
            base[s:s + L] = host
        for s, L, r, host in st:
            a, e, _ = next(x for x in E.runs(base) if x[0] <= s < x[1])
            assert e - a >= 20 and a + 3 <= s and s + L <= e - 3              # the host phase is at least 20 days, the stretch 3 days from its ends
        assert len({s // 30 for s, *_ in st}) == len(st)                     # at most one per block
    assert n >= 15 and base_cell.shape == (150,)


def test_make_data_uses_the_labels_and_hetero_spec():
    d = S.make_data("iii", 12003, "hard")
    lab, _ = S.planted_labels("iii", 12003)
    assert np.array_equal(d["labels"], lab) and d["X"].shape == (150, 7)
    assert np.all(np.isnan(d["X"][d["day_missing"]])) and not np.isnan(d["X"][~d["day_missing"]]).any()
    assert 0.5 <= d["sep"] <= 0.8 and d["ar"] == 0.0 and d["hetero"]
    x = d["X"][:120][~d["day_missing"][:120]]
    assert np.allclose(x.mean(axis=0), 0, atol=1e-9)                        # scaler from the training days exactly (filled cells are 0)
    d2 = S.make_data("ii3", 12003, "hard")
    assert d2["ar"] == 0.4 and not d2["hetero"]


# ---------------------------------------------------------------- scoring
def test_map_strict_is_one_to_one_and_macro_f1_covers_all_planted_regimes():
    reg = np.array([0] * 10 + [1] * 10 + [2] * 10 + [3] * 10)
    pred = np.array([5] * 10 + [7] * 10 + [7] * 10 + [9] * 10)
    m, mp = E.map_strict(pred, reg, [0, 1, 2, 3])
    assert len(set(mp.values())) == len(mp) == 3 and m[0] == 0 and m[-1] == 3
    f = E.macro_f1(m, reg, [0, 1, 2, 3])
    assert np.isclose(f, (1 + 2 / 3 + 0 + 1) / 4)
    assert E.macro_f1(reg, reg, [0, 1, 2, 3]) == 1.0
    m2, mp2 = E.map_strict([5] * 5 + [6] * 5 + [7] * 30, [0] * 10 + [1] * 30, [0, 1])
    assert mp2 == {5: 0, 7: 1} and np.all(m2[5:10] == -1)                  # one-to-one: the second label of regime 0 maps to no regime
    mask = np.ones(40, bool)
    mask[:10] = False
    assert np.isclose(E.macro_f1(m, reg, [0, 1, 2, 3], mask), (2 / 3 + 0 + 1) / 3)


def test_stretch_rates_false_phase_and_daily_detection():
    phase = np.array([0] * 40)
    daily = np.array([0] * 40)
    daily[10:13] = 2
    st = [(10, 4, 2, 0), (30, 6, 1, 0), (115, 6, 1, 0)]                      # the last one ends after the fitted rows: not counted
    r = E.stretch_rates(phase, daily, st, t_max=40)
    assert r == dict(n=2, false_phase=0, daily_detect=1)
    phase2 = phase.copy()
    phase2[29:37] = 1                                                        # a phase over the second stretch
    assert E.stretch_rates(phase2, daily, st, t_max=40)["false_phase"] == 1
    phase3 = phase.copy()
    phase3[33:40] = 1                                                        # covers 3 of 6 days: exactly half counts
    assert E.stretch_rates(phase3, daily, st, t_max=40)["false_phase"] == 1
    phase4 = phase.copy()
    phase4[34:41] = 1                                                        # 2 of 6: not
    assert E.stretch_rates(phase4[:40], daily, st, t_max=40)["false_phase"] == 0


def _pk(bics, icls=None, helds=None):
    out = {}
    for i, K in enumerate((2, 3, 4)):
        out[str(K)] = dict(ok=True, bic=bics[i], icl=(icls or bics)[i], heldout=(helds or [0, 0, 0])[i], heldout_finite=True)
    return out


def test_select_k_rules():
    pk = _pk([10, 5, 7], [10, 12, 11], [-3, -2, -1])
    assert E.select_k(pk, "K1") == 3 and E.select_k(pk, "BIC") == 3 and E.select_k(pk, "K2") == 2 and E.select_k(pk, "K3") == 4
    pk["3"]["ok"] = False
    assert E.select_k(pk, "K1") == 4
    pk["4"]["heldout_finite"] = False
    assert E.select_k(pk, "K3") == 2
    assert E.select_k(_pk([5, 5, 7]), "K1") == 2                            # ties to the smaller K


def _rows(cell, correct, f1, strata=("hard", "medium", "easy"), rates=None):
    return [dict(user=12001 + i, stratum=strata[i % 3], cell=cell, k=3, correct=c, f1=f, f1_daily=None, rates=rates if cell == "iv" else None)
            for i, (c, f) in enumerate(zip(correct, f1))]


def _table(correct, f1, rates=None):
    return {c: _rows(c, correct, f1, rates=rates) for c in E.CELLS}


def test_choose_rule_eligibility_and_tie_to_the_simpler():
    ref = _table([True] * 6, [0.5] * 6)
    rb = {"K1": _table([True] * 5 + [False], [0.5] * 6), "K2": _table([True] * 6, [0.5] * 6), "K3": _table([True] * 6, [0.5] * 6)}
    rule, el = E.choose_rule(rb, ref)
    assert rule == "K2" and el["K1"]["eligible"] and el["K1"]["max_loss"] == 1 and el["K2"]["total"] == 36
    rb["K2"] = _table([True] * 3 + [False] * 3, [0.5] * 6)
    rb["K3"] = _table([True] * 4 + [False] * 2, [0.5] * 6)
    rule, el = E.choose_rule(rb, ref)
    assert rule == "K1" and not el["K2"]["eligible"] and not el["K3"]["eligible"]
    rb["K1"] = _table([True] * 4 + [False] * 2, [0.5] * 6)
    assert E.choose_rule(rb, ref)[0] is None


def test_success_rule_conditions():
    good_rates = dict(n=3, false_phase=0, daily_detect=3)
    ref = _table([True, True, True, True, True, True], [0.6, 0.8, 0.95] * 2, rates=good_rates)
    var = _table([True, True, True, True, True, True], [0.7, 0.8, 0.95] * 2, rates=good_rates)
    s = E.success(var, ref)
    assert s["c1"]["ok"] and s["c2"]["ok"] and s["c3"]["ok"] and s["c4"]["ok"] and s["all_ok"]
    assert np.isclose(s["c1"]["mean_diff"], 0.1) and s["c1"]["n"] == 12
    var_small = _table([True] * 6, [0.61, 0.8, 0.95] * 2, rates=good_rates)
    assert not E.success(var_small, ref)["c1"]["ok"]                        # gain below +0.02
    var_k = _table([False, True, True, True, True, True], [0.7, 0.8, 0.95] * 2, rates=good_rates)
    s = E.success(var_k, ref)
    assert not s["c1"]["ok"] and s["c2"]["ok"]                              # hard K fewer than C1's fails (1); a loss of 1 per cell passes (2)
    var_k2 = _table([False, True, True, False, True, True], [0.7, 0.8, 0.95] * 2, rates=good_rates)
    assert not E.success(var_k2, ref)["c2"]["ok"]                           # a loss of 2 in a cell fails (2)
    var_e = _table([True] * 6, [0.7, 0.8, 0.92] * 2, rates=good_rates)
    assert not E.success(var_e, ref)["c3"]["ok"]                           # easy F1 lower by 0.03
    bad = _table([True] * 6, [0.7, 0.8, 0.95] * 2, rates=dict(n=3, false_phase=1, daily_detect=3))
    assert not E.success(bad, ref)["c4"]["ok"]                              # 6 of 18 = 0.33 > 0.20
    low = _table([True] * 6, [0.7, 0.8, 0.95] * 2, rates=dict(n=3, false_phase=0, daily_detect=1))
    assert not E.success(low, ref)["c4"]["ok"]                              # 6 of 18 < 0.50


def test_wilson_and_bootstrap():
    lo, hi = E.wilson(0, 10)
    assert lo == 0.0 and 0.27 < hi < 0.29
    m, lo, hi = E.boot_mean_ci([0.1] * 5)
    assert m == lo == hi == pytest.approx(0.1)


# ---------------------------------------------------------------- pack helpers
def test_delays_per_planted_change():
    reg = np.array([0] * 5 + [1] * 5 + [2] * 5)
    pres = np.ones(15, bool)
    m = np.array([0] * 7 + [1] * 3 + [0] * 5)
    assert HP.delays(m, reg, pres) == [2, None]
    pres[5] = False                                                          # the change is seen at the next present row
    assert HP.delays(np.array([0] * 6 + [1] * 4 + [2] * 5), reg, pres) == [0, 0]
    pres = np.ones(15, bool)
    pres[6] = False                                                          # delays are in days, not present rows
    assert HP.delays(np.array([0] * 7 + [1] * 3 + [2] * 5), reg, pres) == [2, 0]


def test_planted_kl_with_pooled_covariance():
    rng = np.random.default_rng(0)
    reg = np.repeat([0, 1, 2], 400)
    X = rng.normal(size=(1200, 2))
    X[reg == 1, 0] += 2.0
    X[reg == 2, 0] += 5.0
    kl = HP.planted_kl(X, reg, np.ones(1200, bool))
    assert 1.6 < kl < 2.4                                                    # 0.5 * 2^2 = 2


def test_score_layers_reports_both_layers():
    reg = np.array([0] * 20 + [1] * 20 + [2] * 20)
    fit = dict(phase=[2] * 20 + [0] * 20 + [1] * 20, daily=[2] * 22 + [0] * 18 + [1] * 20, states=[0] * 60)       # fitted labels are not the regime numbers
    s = HP.score_layers(fit, reg, np.ones(60, bool))
    assert s["f1"] == 1.0 and np.isclose(s["daily_acc"], 58 / 60) and s["delay_phase"] == [0, 0] and s["delay_daily"] == [2, 0]
    s2 = HP.score_layers(dict(states=fit["phase"]), reg, np.ones(60, bool))
    assert "daily_acc" not in s2 and s2["f1"] == 1.0
