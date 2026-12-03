import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C = {"decl": "#d9534f", "model": "#1f77b4", "act": "#2ca02c", "grey": "#888"}

def error_hist(snap):
    y = snap.y_h.clip(-48, 48)
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.hist(y, bins=np.arange(-48, 49, 1), color=C["decl"], alpha=.85)
    ax.axvline(0, color="k", lw=1)
    ax.set_xlabel("actual end minus declared end (hours, clipped to ±48)")
    ax.set_ylabel("notice revisions")
    ax.set_title("How wrong is a declared outage end time? (GB REMIT)")
    ax.text(0.98, 0.95, f"|error| ≤ 1h: {np.mean(snap.y_h.abs() <= 1):.0%}\nlater by > 2h: {np.mean(snap.y_h > 2):.0%}\nearlier by > 2h: {np.mean(snap.y_h < -2):.0%}",
            transform=ax.transAxes, va="top", ha="right", fontsize=10, bbox=dict(fc="white", ec="#ccc"))
    fig.tight_layout(); return fig

def timeline(scored, mrid):
    g = scored[scored.mrid == mrid].sort_values("publishTime")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.step(g.publishTime, g.eventEndTime, where="post", color=C["decl"], label="declared end (as published)")
    ax.plot(g.publishTime, g.eventEndTime + pd.to_timedelta(g.q50, unit="h"), "o-", color=C["model"], ms=4, label="model median")
    ax.fill_between(g.publishTime, g.eventEndTime + pd.to_timedelta(g.q10, unit="h"), g.eventEndTime + pd.to_timedelta(g.q90, unit="h"), color=C["model"], alpha=.2, label="model 80% band")
    ax.axhline(g.actual_end.iloc[0], color=C["act"], lw=2, label="actual end")
    ax.set_xlabel("notice published"); ax.set_ylabel("end time"); ax.legend(fontsize=8, loc="best")
    ax.set_title(f"{g.unit.iloc[0]}  |  {g.fuelType.iloc[0]}  |  {len(g)} revisions")
    fig.autofmt_xdate(); fig.tight_layout(); return fig

def by_lead(rows):
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7.5, 3.8)); x = np.arange(len(df)); w = .38
    ax.bar(x - w/2, df.declared_mae_h, w, color=C["decl"], label="declared end"); ax.bar(x + w/2, df.model_mae_h, w, color=C["model"], label="model median")
    ax.set_xticks(x); ax.set_xticklabels([f"{a}\n(n={n})" for a, n in zip(df.declared_end_in, df.n)])
    ax.set_yscale("symlog"); ax.set_ylabel("mean abs error (hours, log)"); ax.set_title("Error by how far away the declared end is"); ax.legend()
    fig.tight_layout(); return fig

def live_bands(df, n=12):
    d = df.head(n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(d) + 1.4))
    h = lambda t, r: (t - r.eventEndTime).total_seconds() / 3600
    for i, (_, r) in enumerate(d.iterrows()):
        ax.plot([h(r.pred_end_q10, r), h(r.pred_end_q90, r)], [i, i], color=C["model"], lw=6, alpha=.35, solid_capstyle="butt")
        ax.plot(h(r.pred_end_q50, r), i, "o", color=C["model"])
    ax.axvline(0, color=C["decl"], lw=2, label="declared end")
    ax.set_yticks(range(len(d))); ax.set_yticklabels([f"{u}  (P late {p:.0%})" for u, p in zip(d.unit, d.p_late)], fontsize=8)
    ax.plot([], [], "o", color=C["model"], label="predicted median, band = 80% range"); ax.legend(fontsize=8, loc="lower right")
    ax.set_xlabel("hours after the declared end (negative = returns earlier)"); ax.set_xscale("symlog", linthresh=12)
    ax.set_title("Open outages ranked by late-return risk"); fig.tight_layout(); return fig
