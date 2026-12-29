"""The marks of Parts B and C on one study, computed from lib.collect output."""
import numpy as np
import lib
from chronis_signals import constants as K


def teams(r, member=None):
    return r["four"] if member is None else (4 * r["four"] + r[member]) / 5


def arrays(r, key, cal):
    value = r[key]
    half = cal["z"] * lib.scale(r, value, cal["c"], cal["n0"])
    return value, half


def speak_mask(r, value, half, m, min_recent=None):
    ok = lib.cases(r) & (r["recent"] >= (K.MIN_RECENT if min_recent is None else min_recent))
    more = ok & (value - m * half > r["usual"])
    less = ok & (value + m * half < r["usual"])
    return more, less


def boot(rows, seed=7, B=10000):
    """rows: (numerator, denominator) per person. 95% interval of the pooled ratio, people resampled."""
    a = np.array(rows, float)
    i = np.random.default_rng(seed).integers(0, len(a), (B, len(a)))
    num, den = a[i, 0].sum(1), a[i, 1].sum(1)
    return [round(float(v), 4) for v in np.quantile(num[den > 0] / den[den > 0], [.025, .975])]


def study(people, key, cal, m=1.0):
    cover, cover30, width, per_cover, spoke, rates = [], [], [], [], [], []
    act = [0, 0]
    for person in people:
        inside, ncase, right, said, decisions, series_rates = 0, 0, 0, 0, 0, []
        for r in person:
            value, half = arrays(r, key, cal)
            case = lib.cases(r)
            hit = np.abs(r["y"] - value) <= half
            cover.extend(hit[case])
            cover30.extend(hit[case & (r["t"] >= 29)])
            width.extend(2 * half[case] / r["sd_series"])
            inside += int(hit[case].sum())
            ncase += int(case.sum())
            more, less = speak_mask(r, value, half, m)
            good = (more & (r["y"] > r["usual"])) | (less & (r["y"] < r["usual"]))
            s = int((more | less).sum())
            said += s
            right += int(good.sum())
            if case.any():
                series_rates.append(s / case.sum() * 30.44 / 7)
            if r["activity"]:
                act[0] += int(good.sum())
                act[1] += s
        if ncase:
            per_cover.append(inside / ncase)
            spoke.append((right, said))
            rates.append(np.mean(series_rates))
    said = sum(s for _, s in spoke)
    right = sum(g for g, _ in spoke)
    speakers = sum(s > 0 for _, s in spoke)
    return dict(people=len(per_cover), coverage=float(np.mean(cover)), coverage_per_person=float(np.mean(per_cover)),
                coverage_from_day30=float(np.mean(cover30)), width_sd=float(np.mean(width)), spoken=said, right=right,
                right_share=right / said if said else None, interval=boot(spoke) if said else None,
                people_spoken_to=speakers, per_month=float(np.mean(rates)), judgeable=said >= 30 and speakers >= 5,
                activity_right=act[0], activity_spoken=act[1])
