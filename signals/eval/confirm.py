"""The ONE confirmation run of job 1 (CRITERIA_JOB1.md sections 4-7). Refuses to run twice or on uncommitted code.
python confirm.py            the real run, on the confirmation people
python confirm.py rehearse   the same code on the tuning people, writes nothing"""
import json, pathlib, subprocess, sys
import paths  # noqa: F401
import lib, marks, members, studies
from chronis_signals import constants as K

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE.parent / "evidence" / "confirmation.json"

if __name__ == "__main__":
    rehearse = sys.argv[1:] == ["rehearse"]
    names = studies.TUNING if rehearse else studies.CONFIRM
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip()
    if not rehearse:
        dirty = subprocess.check_output(["git", "status", "--porcelain", ".."], cwd=HERE, text=True).strip()
        if dirty:
            sys.exit("commit first:\n" + dirty)
        if OUT.exists():
            sys.exit(f"already run once: {OUT}")
    frozen = json.loads((HERE / "members_frozen.json").read_text())
    passed = [k for k, v in frozen.items() if v["passes"]]
    cal = dict(c=K.C, n0=K.N0, z=K.Z)
    res = dict(commit=head, calibration=cal, speak_m=K.SPEAK_M, members_tried=passed, studies={})
    for name in names:
        data = lib.collect(name)
        s = {f"m={m}": marks.study(data, "four", cal, m) for m in (1.0, 1.25, 1.5)}
        for d in passed:        # calibration for a five-member team would be needed; none passed, so this stays empty
            for person in data:
                members.add(person, frozen[d], d)
            s["member_" + d] = members.gain(data, d)
        res["studies"][name] = s
    main = f"m={K.SPEAK_M}"
    rows = {n: s[main] for n, s in res["studies"].items()}
    judged = [n for n, r in rows.items() if r["judgeable"]]
    act = [sum(r["activity_right"] for r in rows.values()), sum(r["activity_spoken"] for r in rows.values())]
    res["mark_B"] = dict(inside={n: 0.75 <= r["coverage"] <= 0.85 for n, r in rows.items()})
    res["mark_B"]["met"] = all(res["mark_B"]["inside"].values())
    res["mark_C"] = dict(judgeable=judged, at_85={n: rows[n]["right_share"] >= 0.85 for n in judged}, activity=act,
                         activity_share=act[0] / act[1] if act[1] else None)
    res["mark_C"]["met"] = bool(len(judged) >= 3 and all(res["mark_C"]["at_85"].values()) and act[1] and act[0] / act[1] >= 0.85)
    text = json.dumps(res, indent=1)
    if rehearse:
        print(text[:1500], "\n... mark_B", res["mark_B"]["met"], "mark_C", res["mark_C"]["met"])
    else:
        OUT.parent.mkdir(exist_ok=True)
        OUT.write_text(text + "\n")
        print(text)
