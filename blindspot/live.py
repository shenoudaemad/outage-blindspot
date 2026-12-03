"""Score currently open unplanned outages from the live Elexon REMIT feed."""
import datetime as dt, numpy as np, pandas as pd, json, pathlib
from . import ingest, features as F, model as M

ROOT = pathlib.Path(__file__).resolve().parent.parent

def fetch_recent(days=45):
    end = dt.datetime.utcnow().replace(hour=0, minute=0, second=0, microsecond=0) + dt.timedelta(days=1)
    rows = []
    import concurrent.futures as cf
    with cf.ThreadPoolExecutor(8) as ex:
        for _, r in ex.map(ingest.fetch_day, [end - dt.timedelta(days=i + 1) for i in range(days)]):
            if r: rows += r
    if not rows: raise RuntimeError("no data from Elexon")
    p = ROOT / "data" / "live_cache.jsonl"
    with open(p, "w") as f:
        for x in rows: f.write(json.dumps(x) + "\n")
    return p

def score_open(model, path=None, now=None):
    d = F.load(path or ROOT / "data" / "live_cache.jsonl")
    s = F.build_snapshots(d, closed_only=False)
    last = s.sort_values(["mrid", "revisionNumber"]).groupby("mrid").tail(1)
    last = last[last.final_status == "Active"].copy()
    now = now or pd.Timestamp.now(tz="UTC")
    last = last[(last.eventEndTime > now)].copy()
    p = model.predict(last)
    out = last.reset_index(drop=True).join(p.reset_index(drop=True))
    out["pred_end_q10"] = out.eventEndTime + pd.to_timedelta(out.q10, unit="h")
    out["pred_end_q50"] = out.eventEndTime + pd.to_timedelta(out.q50, unit="h")
    out["pred_end_q90"] = out.eventEndTime + pd.to_timedelta(out.q90, unit="h")
    out["flag"] = np.where(out.p_late >= 0.3, "LATE RISK", np.where(out.p_early >= 0.5, "LIKELY EARLY", ""))
    return out.sort_values("p_late", ascending=False)
