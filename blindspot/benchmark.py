"""Open benchmark: how wrong is a declared outage end time, and can a model do better?

Time split: train on notices that closed before CUTOFF, test on notices first published on/after CUTOFF.
"""
import json, sys, pathlib, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from . import features as F, model as M

ROOT = pathlib.Path(__file__).resolve().parent.parent
CUTOFF = pd.Timestamp("2026-06-01", tz="UTC")

def pinball(y, q, tau): d = y - q; return float(np.mean(np.maximum(tau * d, (tau - 1) * d)))

def run(verbose=True):
    d = F.load(); s = F.build_snapshots(d)
    train = s[s.actual_end < CUTOFF]; test = s[s.first_pub >= CUTOFF]
    train = M.cap_per_event(train); test = M.cap_per_event(test, seed=1)
    m = M.Forecaster().fit(train)
    p = m.predict(test)
    y = test.y_h.values
    # baselines: (a) trust the declared end (offset 0); (b) climatology: global training quantiles of y
    clim = {q: float(np.quantile(train.y_h, q)) for q in M.QS}
    res = {"cutoff": str(CUTOFF.date()), "n_train_snapshots": int(len(train)), "n_train_events": int(train.mrid.nunique()),
           "n_test_snapshots": int(len(test)), "n_test_events": int(test.mrid.nunique())}
    def block(pred_med, lo, hi, name):
        return {"mae_h": float(np.mean(np.abs(y - pred_med))), "median_abs_err_h": float(np.median(np.abs(y - pred_med))),
                "within_1h": float(np.mean(np.abs(y - pred_med) <= 1)), "within_6h": float(np.mean(np.abs(y - pred_med) <= 6)),
                "coverage80": None if lo is None else float(np.mean((y >= lo) & (y <= hi))),
                "median_width80_h": None if lo is None else float(np.median(hi - lo))}
    res["declared_end"] = block(np.zeros_like(y), None, None, "declared")
    res["climatology"] = block(np.full_like(y, clim[0.5]), np.full_like(y, clim[0.1]), np.full_like(y, clim[0.9]), "clim")
    res["model"] = block(p.q50.values, p.q10.values, p.q90.values, "model")
    res["pinball_median_h"] = {"declared_end": pinball(y, 0, .5), "climatology": pinball(y, clim[.5], .5), "model": pinball(y, p.q50.values, .5)}
    late = (y > M.LATE_H).astype(int); early = (y < -M.LATE_H).astype(int)
    res["late_alert"] = {"base_rate": float(late.mean()), "auc": float(roc_auc_score(late, p.p_late)), "avg_precision": float(average_precision_score(late, p.p_late))}
    res["early_alert"] = {"base_rate": float(early.mean()), "auc": float(roc_auc_score(early, p.p_early)), "avg_precision": float(average_precision_score(early, p.p_early))}
    # what an operator gets at a few alert thresholds
    thr = []
    for t in (0.3, 0.5, 0.7):
        a = p.p_late.values >= t
        thr.append({"threshold": t, "alerted_share": float(a.mean()), "precision": float(late[a].mean()) if a.any() else None, "recall": float(a[late == 1].mean()) if late.sum() else None})
    res["late_alert_thresholds"] = thr
    # by how far ahead the declared end is
    b = pd.cut(test.lead_h, [-1e9, 0, 6, 24, 72, 1e9], labels=["already past", "<6h", "6-24h", "1-3d", ">3d"])
    rows = []
    for k in b.cat.categories:
        i = (b == k).values
        if i.sum() < 20: continue
        rows.append({"declared_end_in": k, "n": int(i.sum()), "declared_mae_h": float(np.mean(np.abs(y[i]))), "model_mae_h": float(np.mean(np.abs(y[i] - p.q50.values[i]))),
                     "declared_within_1h": float(np.mean(np.abs(y[i]) <= 1)), "late_share": float(late[i].mean())})
    res["by_lead_time"] = rows
    res["note"] = "Only notices that were later closed (final status Inactive) have a known actual end; still-open notices are excluded, so long outages are under-represented."
    (ROOT / "docs").mkdir(exist_ok=True)
    json.dump(res, open(ROOT / "docs" / "benchmark.json", "w"), indent=2)
    # final model trained on all closed notices for the app
    full = M.cap_per_event(s)
    M.save(M.Forecaster().fit(full), ROOT / "data" / "model.pkl")
    test.assign(**{c: p[c].values for c in p.columns}).to_pickle(ROOT / "data" / "test_scored.pkl")
    s.to_pickle(ROOT / "data" / "snapshots.pkl")
    if verbose: print(json.dumps(res, indent=1))
    return res

if __name__ == "__main__": run()
