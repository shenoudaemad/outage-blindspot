# Outage Blindspot

**When will a tripped power plant really come back?** When a plant trips, its operator publishes a *declared end time* for the outage. The market, the grid operator and every trader plan around that number, and it is often wrong. Between the trip and the real return there is a blind window. This project measures how wrong declared end times are on open data, and forecasts the real return time with an uncertainty range.

![Live check](docs/img/01_live_check.png)

## What it does

- **Ingests** every revision of every unplanned production outage notice from the open Elexon BMRS REMIT feed (Great Britain, no account or key needed): 54,817 revisions of 16,011 notices, Dec 2024 to Dec 2026.
- **Measures** the gap between what a notice declared and when the unit actually returned.
- **Forecasts** the real end time from what was known at each revision: median plus 10% and 90% quantiles, and two alerts (returns more than 2h *later* than declared, more than 2h *earlier*).
- **Scores live**: pulls the last 45 days from Elexon, finds open outages and ranks them by late-return risk.
- **Replays** past outages revision by revision to show what the model would have said at the time.
- **Benchmarks** itself on a strict time split. The numbers below are what a rerun of `python -m blindspot.benchmark` gives.

## Findings (GB REMIT, closed unplanned notices)

Across all 16,401 revisions of closed notices, the declared end time is within 1 hour of the real end in **43%** of cases. In **30%** the plant returns more than 2 hours *later* than declared, and in **21%** more than 2 hours *earlier*. Some outages run for weeks or months past the declared end.

Held-out test (train on notices closed before 2026-06-01, test on 1,096 notices first published after, 3,724 revisions):

| | declared end | model |
|---|---|---|
| mean absolute error | 14.6 h | **13.0 h** |
| within 6 h of the real end | 72.6% | **83.4%** |
| 80% interval coverage | n/a | 79.0% (median width **5.1 h**; a no-feature baseline gets 77.6% at 20.7 h wide) |
| "returns >2h late" alert | n/a | AUC 0.81 (base rate 9.2%), average precision 0.29 |
| "returns >2h early" alert | n/a | AUC 0.92 (base rate 29.5%), average precision 0.82 |

Be realistic about these results. The point forecast beats the declared end by about 11% on mean error and the interval is about 4x tighter than a no-feature interval at the same coverage. The "late" alert has low precision (35% at its 0.5 threshold, 15% recall), so treat it as a ranking signal, not an alarm. Most of the model's value is on outages whose declared end is 6 to 24 hours away. For declared ends under 6 hours it adds nothing over the declared end (mean error 2.29 h vs 2.28 h). Details in `docs/benchmark.json`.

## Limits

- Only notices that were later closed (final status *Inactive*) have a known actual end. Open and very long outages are under-represented, which makes both the declared end and the model look better than they would on all outages.
- The actual end is what the operator reported in the final revision, not metered output.
- Great Britain only. The same method fits any market with revisioned outage notices (ENTSO-E, EEX), but that is not done here.
- A few units dominate the volume (wind and gas sites revise often). Snapshots are capped at 10 per notice for training and testing.

## Is it new?

Honest answer: not proven. I looked for prior work and found nothing open that forecasts the real end time of an outage from its declared end and revision history with calibrated uncertainty. Related work: RemitScan checks REMIT disclosures against ENTSO-E records with rules ([remitscan.eu](https://www.remitscan.eu/)); Kpler sells a closed "availability" model that adjusts for underreporting ([methodology](https://help.kpler.com/en/articles/14077541-availability-forecasts-methodology)); open fleet-level unavailability statistics exist ([arXiv 2203.02439](https://arxiv.org/pdf/2203.02439)); a QCD paper detects line outages from market data ([arXiv 2601.13605](https://arxiv.org/abs/2601.13605)). Treat this as "the first open, benchmarked version we could find", not a claim to be first.

## Run it

Windows: unzip the release, double-click `run_app.bat`, open http://127.0.0.1:7860.
Mac/Linux: `./run_app.sh`. Needs Python 3.9+. First run installs the dependencies.

```
pip install -r requirements.txt
python -m blindspot.ingest 2024-12-01 2026-12-03 data/remit_unplanned.jsonl.gz   # re-download the data (about 6 minutes)
python -m blindspot.benchmark                                                    # retrain and rebuild docs/benchmark.json
python app.py
```

## Method

Each published revision of an active notice is a snapshot. Target: actual end minus the end declared in that snapshot, in hours. Features use only what was known at publication: time to declared end, time since start, revision count, how often and by how much the end has already moved, capacity share, fuel, cause, bidding zone, hour and weekday, and a per-unit history of overruns computed on training data only. Models: gradient-boosted quantile regressors on a signed-log target, plus two gradient-boosted classifiers.

## Gallery

| | |
|---|---|
| ![Replay: offshore wind farm, 1,565 h miss](docs/img/02_replay_wind_farm_1565h_miss.png) | ![Replay: gas unit](docs/img/03_replay_gas_unit_a.png) |
| ![Replay: gas unit](docs/img/04_replay_gas_unit_b.png) | ![Replay: gas unit](docs/img/05_replay_gas_unit_c.png) |
| ![Benchmark tab](docs/img/06_benchmark.png) | ![About tab](docs/img/07_about.png) |

Data: Elexon BMRS REMIT dataset, [data.elexon.co.uk](https://data.elexon.co.uk/bmrs/api/v1/datasets/REMIT). MIT license.
