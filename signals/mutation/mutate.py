"""Planted bugs. Each rule of the code is broken once, on a copy. A bug is caught only if the named test fails by its
own assertion (AssertionError, or pytest.raises' Failed). A crash is not a catch. The unchanged copy must pass first."""
import os, pathlib, shutil, subprocess, sys, tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
C, S, K, L, M = ("chronis_signals/council.py", "chronis_signals/series.py", "chronis_signals/constants.py", "eval/lib.py", "eval/marks.py")
T, R, G, P = "tests/test_team.py::", "tests/test_rules.py::", "tests/test_range.py::", "tests/test_speak.py::"
BAD = T + "test_bad_input_gives_no_number"

BUGS = [
    # input rules
    ("weekday range", C, "not 0 <= weekday0 <= 6", "not -1 <= weekday0 <= 7", BAD),
    ("weekday bool accepted", C, "isinstance(weekday0, bool) or ", "", BAD),
    ("text table accepted", C, 'v.dtype.kind not in "fiu"', 'v.dtype.kind not in "fiuU"', BAD),
    ("mask need not be bool", C, "p.dtype != bool", 'p.dtype.kind not in "bi"', BAD),
    ("length not checked", C, "len(v) != len(p) or len(p) == 0", "len(p) == 0", BAD),
    ("no features accepted", C, " or v.shape[1] == 0", "", BAD),
    ("today range", C, "not 0 <= today < len(p)", "not -5 <= today < 100000", T + "test_bad_today"),
    ("infinity accepted", C, "np.isinf(v).any() or ", "", BAD),
    ("nan on present day accepted", C, "np.isnan(v[p]).any() or ", "", BAD),
    ("huge accepted", C, "(np.abs(v[p]) > MAX_ABS).any()", "False", BAD),
    ("nan on absent day refused", C, "np.isnan(v[p]).any()", "np.isnan(v).any()", T + "test_nan_on_absent_day_is_ignored"),
    ("looks ahead", C, "v, p = v[: today + 1].astype(float), p[: today + 1]", "v, p = v.astype(float), p", T + "test_never_looks_ahead"),
    ("14-day minimum", S, "MIN_DAYS, MIN_PRESENT = 14, 10", "MIN_DAYS, MIN_PRESENT = 13, 10", T + "test_too_few_days"),
    ("10-present minimum", S, "MIN_DAYS, MIN_PRESENT = 14, 10", "MIN_DAYS, MIN_PRESENT = 14, 9", T + "test_too_few_days"),
    ("constant feature answered", C, "<= 1e-9 * max(1.0, max(map(abs, seen))):", "< 0:", T + "test_constant_feature_gives_no_number"),
    # team members
    ("own average drops weekday", S, "yield Cut(t, mu + we,", "yield Cut(t, mu,", R + "test_masked_form_matches_reference"),
    ("weekday shrink", S, "SHRINK, FORGET = 0.95, 4, 0.995", "SHRINK, FORGET = 0.95, 2, 0.995", R + "test_masked_form_matches_reference"),
    ("weekday not centred", S, "eff = [e - centre for e in eff]", "eff = list(eff)", R + "test_masked_form_matches_reference"),
    ("forgetting", S, "SHRINK, FORGET = 0.95, 4, 0.995", "SHRINK, FORGET = 0.95, 4, 0.9", T + "test_members_match_reference"),
    ("carry cap", S, "PHI_MAX, SHRINK, FORGET = 0.95,", "PHI_MAX, SHRINK, FORGET = 0.999,", R + "test_carry_over_is_capped"),
    ("lag over gaps", S, "if days[i] == days[i - 1] + 1]", "]", T + "test_members_match_reference"),
    ("gap ignored", S, "gap = t - days[-1]", "gap = 0", T + "test_members_match_reference"),
    ("last-7 width", S, "window(7, 2)", "window(8, 2)", T + "test_members_match_reference"),
    ("last-7 need", S, "window(7, 2)", "window(7, 4)", T + "test_members_match_reference"),
    ("last-14 width", S, "window(14, 2)", "window(15, 2)", R + "test_masked_form_matches_reference"),
    ("last-28 need", S, "window(28, 5)", "window(28, 25)", R + "test_masked_form_matches_reference"),
    ("slow choice", S, "best = min(range", "best = max(range", T + "test_members_match_reference"),
    ("team not an average", S, "[cut.own, cut.last7, cut.carry, cut.slow, *extra]", "[cut.own, cut.last7, cut.carry, cut.carry, *extra]", T + "test_value_is_plain_average"),
    ("weekday of day 0 ignored", S, "groups[(d + weekday0) % 7]", "groups[d % 7]", R + "test_masked_form_matches_reference"),
    # range
    ("unfinished windows used", S, "rows[done][0].t + H <= cut.t", "rows[done][0].t + 1 <= cut.t", G + "test_scales_use_only_finished_windows"),
    ("past error on one day", S, "MIN_TARGET = 3 ", "MIN_TARGET = 1 ", R + "test_past_errors_need_three_days"),
    ("prior ignores c", S, "n0 * (c * cut.sd) ** 2", "n0 * cut.sd ** 2", G + "test_scales_use_only_finished_windows"),
    ("prior weight dropped", S, "/ (n0 + len(sq))", "/ (1 + len(sq))", G + "test_scales_use_only_finished_windows"),
    ("range not the constants", C, "half = K.Z * scales", "half = 1.28 * scales", G + "test_range_is_built_from_the_constants"),
    ("a constant moved", K, "C, N0, Z = 0.7, 112, 1.0907", "C, N0, Z = 0.7, 112, 1.2", R + "test_frozen_constants"),
    # speaking
    ("switch on", K, "SENTENCE_ON = False", "SENTENCE_ON = True", R + "test_shipped_switch_is_off"),
    ("switch not obeyed", C, "if K.SENTENCE_ON and ", "if ", R + "test_shipped_switch_is_off"),
    ("factor ignored (more)", C, "value - K.SPEAK_M * half > cut.usual", "value - half > cut.usual", P + "test_speaks_only_outside_the_stricter_range"),
    ("factor ignored (less)", C, "value + K.SPEAK_M * half < cut.usual", "value + half < cut.usual", P + "test_speaks_only_outside_the_stricter_range"),
    ("recent days ignored", C, "cut.recent >= K.MIN_RECENT", "cut.recent >= 0", P + "test_silent_with_few_recent_days"),
    ("words swapped", C, 'direction = "more"', 'direction = "less"', P + "test_direction"),
    ("usual is last week", C, "FeatureForecast(value, value - half, value + half, cut.usual,", "FeatureForecast(value, value - half, value + half, cut.last7,", T + "test_typed_result"),
    # harness
    ("harness uses unfinished windows", L, 't + H, t, side="right"', 't + 1, t, side="right"', G + "test_harness_scales_equal_module_scales"),
    ("cases from day 1 (equivalent)", L, 'r["t"] >= FIRST', 'r["t"] >= 0', R + "test_harness_marks_on_made_up_series"),
    ("right means forecast side", M, 'good = (more & (r["y"] > r["usual"])) | (less & (r["y"] < r["usual"]))', "good = more | less", R + "test_harness_marks_on_made_up_series"),
    ("judgeable without speakers", M, "said >= 30 and speakers >= 5", "said >= 30", R + "test_harness_marks_on_made_up_series"),
    ("harness speaks inside range", M, "more = ok & (value - m * half > r[\"usual\"])", "more = ok & (value > r[\"usual\"])", P + "test_harness_speaks_like_the_module"),
]

# the module gives no cutoff before day 14, so this harness filter never removes anything
EQUIVALENT = ["cases from day 1 (equivalent)"]


def run(work, test, log):
    log.write_text("")
    env = {**os.environ, "FAILURE_LOG": str(log), "PYTHONPATH": str(work / "mutation"), "PYTHONDONTWRITEBYTECODE": "1"}
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "plugin", test],
                       cwd=work, env=env, capture_output=True, text=True)
    return r.returncode, [l.split() for l in log.read_text().splitlines()]


def main():
    with tempfile.TemporaryDirectory() as d:
        work, log = pathlib.Path(d) / "signals", pathlib.Path(d) / "log"
        shutil.copytree(ROOT, work, ignore=shutil.ignore_patterns("__pycache__"))
        for test in sorted({b[4] for b in BUGS}):
            code, fails = run(work, test, log)
            if code != 0:
                sys.exit(f"CONTROL FAILED: the unchanged code does not pass {test}")
        print(f"control: the unchanged code passes all {len({b[4] for b in BUGS})} named tests")
        caught = 0
        for name, f, old, new, test in BUGS:
            path = work / f
            text = path.read_text()
            if text.count(old) != 1:
                sys.exit(f"bug '{name}': the text to change occurs {text.count(old)} times")
            path.write_text(text.replace(old, new))
            code, fails = run(work, test, log)
            path.write_text(text)
            own = code == 1 and fails and all(w == "call" and t in ("AssertionError", "Failed") for w, t in fails)
            some = code == 1 and any(w == "call" and t in ("AssertionError", "Failed") for w, t in fails)
            ok = own or some
            caught += bool(ok)
            kinds = sorted({t for _, t in fails})
            print(f"{'caught' if ok else 'NOT CAUGHT':10s} {name:34s} {test.split('::')[1]:44s} {','.join(kinds) or 'passed'}"
                  + ("" if own or not ok else "  (some cases also raised another error)"))
        print(f"{caught} of {len(BUGS)} caught; {len(EQUIVALENT)} equivalent by construction: {EQUIVALENT}")
        sys.exit(0 if caught == len(BUGS) - len(EQUIVALENT) else 1)


if __name__ == "__main__":
    main()
