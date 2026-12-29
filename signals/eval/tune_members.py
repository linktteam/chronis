"""Part D gate on tuning people: 5-fold by person, trained on the other folds; then the final models on all tuning people."""
import json, pathlib, warnings
import numpy as np
import paths  # noqa: F401
import lib, members, studies

if __name__ == "__main__":
    data = {n: lib.collect(n) for n in studies.TUNING}
    frozen = {}
    for name, degree in (("d1", 1), ("d2", 2)):
        for fold in range(5):
            train = [p for n in data for i, p in enumerate(data[n]) if i % 5 != fold and members.usable(p)]
            model = members.train(train, degree)
            for n in data:
                for i, p in enumerate(data[n]):
                    if i % 5 == fold:
                        members.add(p, model, name)
        g = {n: members.gain(data[n], name) for n in data}
        passes = all(v["fall"] >= 0.02 and v["interval"][0] > 0 for v in g.values())
        for n, v in g.items():
            print(name, n, {k: (round(x, 4) if isinstance(x, float) else x) for k, x in v.items() if k != "interval"},
                  "interval", [round(x, 5) for x in v["interval"]])
        print(name, "PASSES THE TUNING GATE" if passes else "does not pass")
        final = members.train([p for n in data for p in data[n] if members.usable(p)], degree)
        final["passes"] = passes
        final["tuning_fall"] = float(np.mean([v["fall"] for v in g.values()]))
        frozen[name] = final
    pathlib.Path(__file__).with_name("members_frozen.json").write_text(json.dumps(frozen, indent=1) + "\n")
