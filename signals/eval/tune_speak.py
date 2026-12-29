"""Part C on tuning people: the handoff rule (m = 1), and the pre-declared stricter factors only if it is below 87%."""
import paths  # noqa: F401
import lib, marks, studies
from chronis_signals import constants as K

if __name__ == "__main__":
    cal = dict(c=K.C, n0=K.N0, z=K.Z)
    for name in studies.TUNING:
        data = lib.collect(name)
        for m in (1.0, 1.25, 1.5):
            r = marks.study(data, "four", cal, m)
            print(name, "m", m, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
