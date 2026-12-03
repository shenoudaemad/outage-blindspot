"""Download GB REMIT outage notices (every revision) from the open Elexon BMRS API. No account needed."""
import gzip, json, sys, time, datetime as dt, pathlib, urllib.request, concurrent.futures as cf
API = "https://data.elexon.co.uk/bmrs/api/v1/datasets/REMIT"
OUT = pathlib.Path(__file__).resolve().parent.parent / "data"

def fetch_day(day):
    a = day.strftime("%Y-%m-%dT00:00Z"); b = (day + dt.timedelta(days=1)).strftime("%Y-%m-%dT00:00Z")
    url = f"{API}?publishDateTimeFrom={a}&publishDateTimeTo={b}&format=json"
    for k in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "outage-blindspot"}), timeout=60) as r:
                rows = json.load(r)["data"]
            keep = []
            for x in rows:
                if x.get("eventType") != "Production unavailability" or x.get("unavailabilityType") != "Unplanned":
                    continue
                x.pop("outageProfile", None)
                keep.append(x)
            return day, keep
        except Exception as e:
            time.sleep(2 * (k + 1))
    return day, None

def main(start, end, out=None):
    s = dt.datetime.fromisoformat(start); e = dt.datetime.fromisoformat(end)
    days = [s + dt.timedelta(days=i) for i in range((e - s).days)]
    rows, bad = [], []
    with cf.ThreadPoolExecutor(8) as ex:
        for day, r in ex.map(fetch_day, days):
            if r is None: bad.append(day.date().isoformat())
            else: rows += r
    out = pathlib.Path(out or OUT / "remit_unplanned.jsonl.gz")
    out.parent.mkdir(exist_ok=True)
    with (gzip.open(out, "wt") if str(out).endswith(".gz") else open(out, "w")) as f:
        for x in rows: f.write(json.dumps(x) + "\n")
    print(f"{len(rows)} revisions, {len(days)-len(bad)}/{len(days)} days ok, failed: {bad[:10]}")

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "2024-12-01", sys.argv[2] if len(sys.argv) > 2 else "2026-12-03", sys.argv[3] if len(sys.argv) > 3 else None)
