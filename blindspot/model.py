"""Quantile + alert models for the actual end of an outage, trained on past notice revisions."""
import numpy as np, pandas as pd, pickle, pathlib
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from . import features as F

QS = (0.1, 0.5, 0.9)
LATE_H = 2.0

def slog(y): return np.sign(y) * np.log1p(np.abs(y))
def sexp(t): return np.sign(t) * np.expm1(np.abs(t))

def cap_per_event(df, k=10, seed=0):
    """Long-running notices are revised hundreds of times: keep at most k random snapshots each."""
    rng = np.random.default_rng(seed)
    idx = []
    for _, g in df.groupby("mrid").indices.items():
        idx += list(g if len(g) <= k else rng.choice(g, k, replace=False))
    return df.iloc[sorted(idx)].reset_index(drop=True)

class Forecaster:
    def fit(self, train):
        self.enc = F.unit_history(train, None)
        self.cats = F.category_levels(train)
        X = F.design(train, self.enc, self.cats)
        t = slog(train.y_h.values)
        kw = dict(max_iter=250, learning_rate=0.06, max_leaf_nodes=24, min_samples_leaf=30,
                  l2_regularization=1.0, categorical_features="from_dtype", random_state=0)
        self.q = {q: HistGradientBoostingRegressor(loss="quantile", quantile=q, **kw).fit(X, t) for q in QS}
        self.late = HistGradientBoostingClassifier(**kw).fit(X, (train.y_h > LATE_H).astype(int))
        self.early = HistGradientBoostingClassifier(**kw).fit(X, (train.y_h < -LATE_H).astype(int))
        return self

    def predict(self, df):
        X = F.design(df, self.enc, self.cats)
        out = {f"q{int(q*100)}": sexp(m.predict(X)) for q, m in self.q.items()}
        # keep quantiles ordered
        lo, md, hi = out["q10"], out["q50"], out["q90"]
        out["q10"], out["q50"], out["q90"] = np.minimum(lo, md), md, np.maximum(hi, md)
        out["p_late"] = self.late.predict_proba(X)[:, 1]
        out["p_early"] = self.early.predict_proba(X)[:, 1]
        return pd.DataFrame(out, index=df.index)

def save(m, path): pickle.dump(m, open(path, "wb"))
def load(path): return pickle.load(open(path, "rb"))
