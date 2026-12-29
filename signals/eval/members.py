"""Part D candidates (CRITERIA_JOB1.md section 6): pooled linear ridge (D1) and the same with squares and products (D2)."""
import numpy as np
import lib

LAMBDAS = (1.0, 10.0, 100.0, 1000.0)


def inputs(r, degree):
    r = {**r, "sd": np.where(r["sd"] > 1e-9, r["sd"], 1.0)}       # cases without variation are masked by lib.cases
    base = np.stack([(r[k] - r["own"]) / r["sd"] for k in ("four", "last7", "last14", "last28", "slow")] + [r["share14"]], 1)
    if degree == 1:
        return base
    k = base.shape[1]
    return np.concatenate([base] + [base[:, i:i + 1] * base[:, i:] for i in range(k)], 1)


def stack(persons, degree):
    """design matrix, target and person index over all training cases"""
    X, y, who = [], [], []
    for i, person in enumerate(persons):
        for r in person:
            m = lib.cases(r)
            X.append(inputs(r, degree)[m])
            y.append((r["y"] - r["own"])[m] / r["sd"][m])
            who.append(np.full(int(m.sum()), i))
    return np.concatenate(X), np.concatenate(y), np.concatenate(who)


def ridge(X, y, lam):
    """intercept not penalised"""
    mx, my = X.mean(0), y.mean()
    A = X - mx
    w = np.linalg.solve(A.T @ A + lam * np.eye(X.shape[1]), A.T @ (y - my))
    return w, float(my - mx @ w)


def train(persons, degree):
    """ridge strength by 5 inner folds of the training people"""
    X, y, who = stack(persons, degree)
    score = []
    for lam in LAMBDAS:
        err = 0.0
        for f in range(5):
            tr, te = who % 5 != f, who % 5 == f
            w, b = ridge(X[tr], y[tr], lam)
            err += float(((X[te] @ w + b - y[te]) ** 2).sum())
        score.append(err)
    lam = LAMBDAS[int(np.argmin(score))]
    w, b = ridge(X, y, lam)
    return dict(degree=degree, lam=lam, w=[float(v) for v in w], b=b)


def add(person, model, name):
    """give every series of one person the member's forecast"""
    w = np.array(model["w"])
    for r in person:
        sd = np.where(r["sd"] > 1e-9, r["sd"], 1.0)
        r[name] = r["own"] + sd * (inputs({**r, "sd": sd}, model["degree"]) @ w + model["b"])


def person_error(person, key):
    return float(np.mean([np.mean(((r["y"] - r[key]) ** 2)[lib.cases(r)]) / r["sd_series"] ** 2 for r in person if lib.cases(r).any()]))


def usable(person):
    return any(lib.cases(r).any() for r in person)


def gain(persons, name, seed=7, B=10000):
    """relative error fall of the five-member team against the four, with a 95% person bootstrap of the absolute gain"""
    base, new = [], []
    for person in persons:
        if not usable(person):
            continue
        for r in person:
            r["five_" + name] = (4 * r["four"] + r[name]) / 5
        base.append(person_error(person, "four"))
        new.append(person_error(person, "five_" + name))
    d = np.array(base) - np.array(new)
    i = np.random.default_rng(seed).integers(0, len(d), (B, len(d)))
    return dict(people=len(d), base=float(np.mean(base)), new=float(np.mean(new)), fall=float(d.mean() / np.mean(base)),
                interval=[float(v) for v in np.quantile(d[i].mean(1), [.025, .975])])
