"""Made-up days. Independent normals and a plain AR loop: no multivariate_normal, so the same people on every processor."""
import numpy as np


def person(seed, T=120, F=3, missing=0.15, ar=0.4, weekend=1.0):
    g = np.random.default_rng([seed, 2612])
    z = g.normal(size=(T, F))
    x = np.empty((T, F))
    x[0] = z[0]
    for t in range(1, T):
        x[t] = ar * x[t - 1] + np.sqrt(1 - ar**2) * z[t]
    x = 10 + x + weekend * ((np.arange(T) % 7) >= 5)[:, None]
    p = g.random(T) >= missing
    p[:5] = True
    return np.where(p[:, None], x, np.nan), p
