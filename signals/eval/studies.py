"""Loads the pack's daily tables (CHRONIS_DATA) into {person: [Series]}. Credits for the data: ../CREDITS.md."""
import hashlib, os, pathlib
from typing import NamedTuple
import numpy as np
import pandas as pd

DATA = pathlib.Path(os.environ.get("CHRONIS_DATA", "data"))
NH = ["steps", "very", "light", "hr", "hrsd", "bed", "wake", "asleep"]
ACTIVITY = {"steps", "very", "light", "s", "m", "e", "active", "s_steps", "s_very", "lightly_active_minutes", "cal_active"}
TUNING = ("nh_dev", "norway_tune")
CONFIRM = ("nh_conf", "norway_conf", "barka", "lifesnaps", "california")


class Series(NamedTuple):
    name: str
    x: list
    p: list
    dow: int


def _series(name, x, p, dow):
    x = np.where(p, x, 0.0)
    return Series(name, x.tolist(), p.tolist(), int(dow))


def _nethealth(which):
    def hours(s):
        q = s.str.split(":", expand=True).astype(float)
        return q[0] + q[1] / 60
    a = pd.read_csv(DATA / "nethealth" / f"{which}_FitbitActivity.csv")
    s = pd.read_csv(DATA / "nethealth" / f"{which}_FitbitSleep.csv").dropna(subset=["timetobed", "timeoutofbed"])
    s = s.sort_values("bedtimedur").groupby(["egoid", "dataDate"], as_index=False).last()
    b = hours(s.timetobed)
    s["bed"] = np.where(b >= 18, b - 18, b + 6)
    s["wake"] = hours(s.timeoutofbed)
    d = a.merge(s[["egoid", "dataDate", "bed", "wake", "minsasleep"]], left_on=["egoid", "datadate"],
                right_on=["egoid", "dataDate"], how="left").drop_duplicates(["egoid", "datadate"])
    t = pd.DataFrame(dict(id=d.egoid, date=pd.to_datetime(d.datadate), steps=np.sqrt(d.steps), very=np.sqrt(d.veryactiveminutes),
                          light=d.lightlyactiveminutes, hr=d.meanrate, hrsd=d.sdrate, bed=d.bed, wake=d.wake, asleep=d.minsasleep))
    t.loc[~(d.complypercent >= 70).to_numpy(), NH] = np.nan
    t.loc[t[NH].isna().any(axis=1), NH] = np.nan
    out = {}
    for who, g in t.sort_values(["id", "date"]).groupby("id"):
        g, best = g.set_index("date"), None
        for year in (2015, 2016, 2017, 2018):
            start = pd.Timestamp(f"{year}-09-01")
            X = g[NH].reindex(pd.date_range(start, periods=300)).to_numpy(float)
            p = ~np.isnan(X).any(1)
            if p.sum() >= 200 and p[:60].sum() >= 30 and (best is None or p.sum() > best[1].sum()):
                best = (X, p, start.dayofweek)
        if best:
            X, p, dow = best
            out[int(who)] = [_series(n, X[:, j], p, dow) for j, n in enumerate(NH)]
    return out


def _dense(t, cols, datecol, floor):
    t = t.copy()
    t["_d"] = pd.to_datetime(t[datecol]).dt.normalize()
    t = t.drop_duplicates("_d").set_index("_d").sort_index()
    ix = pd.date_range(t.index.min(), t.index.max())
    v = t.reindex(ix)
    out = [_series(c, v[c].to_numpy(float), v[c].notna().to_numpy(), ix[0].dayofweek) for c in cols]
    return [s for s in out if sum(s.p) >= floor]


def _table(t, idcol, cols, datecol, floor=45):
    out = {i: _dense(g, cols, datecol, floor) for i, g in t.groupby(idcol)}
    return {i: v for i, v in out.items() if v}


def _norway(buckets):
    d = pd.read_csv(DATA / "norway" / "open_daily.csv", sep="\t")
    for c in ("Steps", "AEE", "MPA", "VPA"):
        d[c] = pd.to_numeric(d[c].astype(str).str.replace(",", "."))
    d["date"] = pd.to_datetime(d.Date, format="%d.%m.%Y")
    d = d.groupby(["ID", "date"], as_index=False).max(numeric_only=True)
    ok = d.Steps >= 150
    d["s"] = np.sqrt(d.Steps.where(ok))
    d["m"] = np.sqrt((d.MPA + d.VPA).where(ok))
    d["e"] = np.sqrt(d.AEE.where(ok))
    keep = [int(hashlib.sha256(f"chronis-no-2026:{i}".encode()).hexdigest(), 16) % 10 in buckets for i in d.ID]
    return _table(d[keep], "ID", ["s", "m", "e"], "date")


def _barka():
    b = pd.read_csv(DATA / "barka" / "day_table.csv", parse_dates=["day"])
    out, cols = {}, ["steps", "active", "hr", "hrsd", "asleep"]
    for who, d in b.groupby("fakeId"):
        d = d.set_index("day").sort_index()
        ix = pd.date_range(d.index.min(), d.index.max())
        d = d.reindex(ix)
        X = np.column_stack([np.sqrt(d.steps), np.sqrt(d.active), d.hr, d.hrsd, d.asleep]).astype(float)
        p = ((d.worn >= 1000) & ~np.isnan(X).any(1)).to_numpy()
        if p.sum() >= 30:
            out[who] = [_series(n, X[:, j], p, ix[0].dayofweek) for j, n in enumerate(cols)]
    return out


def load(name):
    if name in ("nh_dev", "nh_conf"):
        return _nethealth(name[3:])
    if name == "norway_tune":
        return _norway({0, 1, 2})
    if name == "norway_conf":
        return _norway({3, 4})
    if name == "norway_all":
        return _norway({0, 1, 2, 3, 4})
    if name == "barka":
        return _barka()
    if name == "lifesnaps":
        t = pd.read_csv(DATA / "lifesnaps" / "daily.csv")
        t["s_steps"] = np.sqrt(t.steps.where(t.steps > 0))
        t["s_very"] = np.sqrt(t.very_active_minutes)
        return _table(t, "id", ["s_steps", "s_very", "lightly_active_minutes", "resting_hr", "minutesAsleep"], "date")
    if name == "california":
        t = pd.read_csv(DATA / "california" / "daily.csv")
        t["s_steps"] = np.sqrt(t.steps.where(t.steps > 0))
        return _table(t, "person", ["s_steps", "cal_active", "total", "hr_average", "bedtime_start_midnight_delta",
                                    "bedtime_end_midnight_delta"], "d")
    raise ValueError(name)
