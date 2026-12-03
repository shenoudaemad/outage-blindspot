"""Turn raw REMIT revisions into (snapshot -> actual end) training rows.

A snapshot is one published revision of an outage notice while the event is still Active.
Target: hours between the end time declared in that snapshot and the actual end (the end time
of the notice's final revision, status Inactive). Dismissed notices are dropped.
"""
import numpy as np, pandas as pd, pathlib

DATA = pathlib.Path(__file__).resolve().parent.parent / "data" / "remit_unplanned.jsonl.gz"
CAT = ["fuelType", "cause", "messageHeading", "biddingZone"]
NUM = ["lead_h", "elapsed_h", "declared_dur_h", "revision", "n_end_changes", "n_extensions",
       "last_shift_h", "cum_shift_h", "frac_unavail", "normalCapacity", "hour", "dow", "since_last_rev_h"]
FEATURES = NUM + CAT + ["unit_rate", "unit_n"]

def load(path=DATA):
    d = pd.read_json(path, lines=True, convert_dates=False)
    for c in ["publishTime", "eventStartTime", "eventEndTime"]:
        d[c] = pd.to_datetime(d[c], utc=True, errors="coerce")
    d = d.dropna(subset=["eventStartTime", "eventEndTime", "publishTime"])
    return d.sort_values(["mrid", "revisionNumber"]).reset_index(drop=True)

def _hours(a, b):
    return (a - b).dt.total_seconds() / 3600.0

def build_snapshots(d, closed_only=True):
    """Rows for every Active revision. When closed_only, keep notices whose final revision is Inactive."""
    last = d.groupby("mrid").tail(1).set_index("mrid")
    d = d.copy()
    d["final_status"] = d.mrid.map(last.eventStatus)
    d["actual_end"] = d.mrid.map(last.eventEndTime)
    if closed_only:
        d = d[d.final_status == "Inactive"]
    g = d.groupby("mrid")
    d["prev_end"] = g.eventEndTime.shift(1)
    d["prev_pub"] = g.publishTime.shift(1)
    d["shift_h"] = _hours(d.eventEndTime, d.prev_end).fillna(0.0)
    d["changed"] = (d.shift_h.abs() > 1 / 60).astype(int)
    d["ext"] = (d.shift_h > 1 / 60).astype(int)
    d["n_end_changes"] = g.changed.cumsum() if False else d.groupby("mrid").changed.cumsum()
    d["n_extensions"] = d.groupby("mrid").ext.cumsum()
    d["cum_shift_h"] = d.groupby("mrid").shift_h.cumsum()
    d["last_shift_h"] = d.shift_h
    d["revision"] = d.groupby("mrid").cumcount() + 1
    d["lead_h"] = _hours(d.eventEndTime, d.publishTime)
    d["elapsed_h"] = _hours(d.publishTime, d.eventStartTime)
    d["declared_dur_h"] = _hours(d.eventEndTime, d.eventStartTime)
    d["since_last_rev_h"] = _hours(d.publishTime, d.prev_pub).fillna(0.0)
    d["frac_unavail"] = (d.unavailableCapacity / d.normalCapacity.replace(0, np.nan)).clip(0, 1.5)
    d["hour"] = d.publishTime.dt.hour
    d["dow"] = d.publishTime.dt.dayofweek
    d = d[d.eventStatus == "Active"].copy()
    d["y_h"] = _hours(d.actual_end, d.eventEndTime)          # >0 means the plant returned later than declared
    d["first_pub"] = d.mrid.map(d.groupby("mrid").publishTime.min())
    d["unit"] = d.affectedUnit.fillna(d.assetId).fillna("unknown")
    return d.reset_index(drop=True)

class UnitEncoder:
    """Per-unit share of past snapshots that overran by >2h, shrunk toward the global rate (training window only)."""
    def __init__(self, train, k=5.0):
        h = train.assign(o=(train.y_h > 2).astype(float)).groupby("unit").o.agg(["mean", "count"])
        self.mean, self.count = h["mean"].to_dict(), h["count"].to_dict()
        self.prior, self.k = float((train.y_h > 2).mean()), k
    def __call__(self, df):
        m = df.unit.map(self.mean); n = df.unit.map(self.count).fillna(0)
        rate = (m.fillna(self.prior) * n + self.prior * self.k) / (n + self.k)
        return rate.values, n.values

def unit_history(train, test=None):
    return UnitEncoder(train)

def design(df, enc, cats=None):
    X = df[NUM].copy().astype(float)
    r, n = enc(df)
    X["unit_rate"], X["unit_n"] = r, n
    for c in CAT:
        X[c] = df[c].astype("category") if cats is None else pd.Categorical(df[c], categories=cats[c])
    return X[FEATURES]

def category_levels(df):
    return {c: sorted(df[c].dropna().astype(str).unique().tolist()) for c in CAT}
