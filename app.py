"""Outage Blindspot: calibrated return-to-service forecasts for GB power plant outages."""
import json, pathlib, sys, traceback
import pandas as pd, gradio as gr
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from blindspot import model as M, plots, live

ROOT = pathlib.Path(__file__).parent
def _load():
    return (json.load(open(ROOT / "docs" / "benchmark.json")), M.load(ROOT / "data" / "model.pkl"),
            pd.read_pickle(ROOT / "data" / "snapshots.pkl"), pd.read_pickle(ROOT / "data" / "test_scored.pkl"))
try:
    bench, model, snap, scored = _load()
except Exception:  # different scikit-learn/pandas version than the bundled files: rebuild them (takes ~10 s)
    from blindspot import benchmark
    benchmark.run(verbose=False)
    bench, model, snap, scored = _load()

def pct(x): return f"{x:.0%}"

def headline():
    b = bench; m, d, c = b["model"], b["declared_end"], b["climatology"]
    return f"""### Benchmark (time split: train before {b['cutoff']}, test after; {b['n_test_events']} unseen outage notices, {b['n_test_snapshots']} revisions)
| | declared end | model |
|---|---|---|
| mean abs error (h) | {d['mae_h']:.1f} | **{m['mae_h']:.1f}** |
| within 6h of the real end | {pct(d['within_6h'])} | **{pct(m['within_6h'])}** |
| 80% interval coverage (target 80%) | n/a | {pct(m['coverage80'])} (median width {m['median_width80_h']:.1f}h vs {c['median_width80_h']:.1f}h for a no-feature baseline at {pct(c['coverage80'])}) |
| "returns >2h later than declared" alert, AUC | n/a | {b['late_alert']['auc']:.2f} (base rate {pct(b['late_alert']['base_rate'])}) |
| "returns >2h earlier than declared" alert, AUC | n/a | {b['early_alert']['auc']:.2f} (base rate {pct(b['early_alert']['base_rate'])}) |

{b['note']}"""

def run_live(max_rows, refresh):
    try:
        if refresh or not (ROOT / "data" / "live_cache.jsonl").exists():
            live.fetch_recent(45)
        out = live.score_open(model)
    except Exception as e:
        return None, None, f"Could not fetch live data: {e}"
    t = out.head(int(max_rows))
    tab = pd.DataFrame({
        "unit": t.unit, "fuel": t.fuelType, "declared end (UTC)": t.eventEndTime.dt.strftime("%Y-%m-%d %H:%M"),
        "predicted end, median": t.pred_end_q50.dt.strftime("%Y-%m-%d %H:%M"),
        "80% range": t.pred_end_q10.dt.strftime("%m-%d %H:%M") + " to " + t.pred_end_q90.dt.strftime("%m-%d %H:%M"),
        "P late >2h": t.p_late.round(2), "P early >2h": t.p_early.round(2), "flag": t.flag})
    msg = f"{len(out)} open unplanned outages with a future declared end; {(out.flag=='LATE RISK').sum()} flagged LATE RISK, {(out.flag=='LIKELY EARLY').sum()} LIKELY EARLY. Source: live Elexon BMRS REMIT feed."
    return tab, plots.live_bands(out), msg

def explore(mrid):
    if not mrid: return None, ""
    return plots.timeline(scored, mrid), "Red: end time as published at each revision. Blue: model median and 80% band computed only from what was known at that revision. Green: when the unit really returned."

_g = scored.groupby("mrid").agg(unit=("unit", "first"), n=("y_h", "size"), start=("eventStartTime", "first"), err=("y_h", lambda x: x.abs().max()), first_decl=("eventEndTime", "min"), actual=("actual_end", "first"))
_g = _g[_g.n >= 6].sort_values("err", ascending=False).head(60)
choices = [(f"{r.unit} | started {r.start:%Y-%m-%d} | {int(r.n)} revisions | declared end missed by up to {r.err:.0f}h", k) for k, r in _g.iterrows()]

with gr.Blocks(title="Outage Blindspot") as demo:
    gr.Markdown("# Outage Blindspot\nWhen will a tripped power plant really come back? Plants publish a declared end time for forced outages, and it is often wrong. This tool measures that gap on open GB REMIT data and forecasts the real return time with an uncertainty range.")
    with gr.Tabs():
        with gr.Tab("Live check"):
            with gr.Row():
                n = gr.Slider(5, 40, value=15, step=1, label="rows")
                refresh = gr.Checkbox(value=True, label="fetch fresh data from Elexon (about 30 s)")
                go = gr.Button("Score open outages", variant="primary")
            msg = gr.Markdown(); table = gr.Dataframe(wrap=True); fig = gr.Plot()
            go.click(run_live, [n, refresh], [table, fig, msg])
        with gr.Tab("Replay a past outage"):
            dd = gr.Dropdown(choices, value=choices[0][1], label="outage notice from the test period (largest misses first)")
            cap = gr.Markdown(); pl = gr.Plot()
            dd.change(explore, dd, [pl, cap]); demo.load(explore, dd, [pl, cap])
        with gr.Tab("Benchmark"):
            gr.Markdown(headline())
            with gr.Row():
                gr.Plot(plots.error_hist(snap)); gr.Plot(plots.by_lead(bench["by_lead_time"]))
            gr.Markdown("Late-alert operating points (test set): " + "; ".join(
                f"threshold {t['threshold']}: alerts {pct(t['alerted_share'])} of revisions, precision {pct(t['precision'] or 0)}, recall {pct(t['recall'] or 0)}" for t in bench["late_alert_thresholds"]))
        with gr.Tab("About"):
            gr.Markdown((ROOT / "docs" / "ABOUT.md").read_text() if (ROOT / "docs" / "ABOUT.md").exists() else "See README.")

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)
