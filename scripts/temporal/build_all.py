"""
Build every tile-year cube in temporal_v0/manifest.json.

  1. pre-download shared inputs (gridMET yearly files, SNODAS daily archives) so workers only read caches
  2. build tile-years with a pool of worker subprocesses (one build_tile_year.py process each)
  3. re-run tile-years that had failed stages (transient network errors), up to --passes times

Resumable: a tile-year is skipped when its *_summary.json exists with the current builder version
and no failed stages. Progress is written to temporal_v0/build_status.json.
"""
import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import build_tile_year as b  # noqa: E402

OUT = b.STORAGE / "temporal_v0"
LOGS = OUT / "logs"


def log(msg):
    print(f"[{pd.Timestamp.now():%m-%d %H:%M:%S}] {msg}", flush=True)


def summary_of(entry):
    p = OUT / entry["split"] / f"{entry['name']}_summary.json"
    if not p.exists():
        return None
    try:
        return json.load(open(p))
    except Exception:
        return None


def state_of(entry):
    s = summary_of(entry)
    if s is None or s.get("version") != b.BUILDER_VERSION:
        return "todo"
    if s.get("errors"):
        return "partial"
    return "done"


def predownload(entries, threads):
    wys = sorted({e["wy"] for e in entries})
    years = sorted({y for wy in wys for y in (wy - 1, wy)})
    jobs = [(p, y) for y in years for p in b.GRIDMET_VARS]
    log(f"gridMET: ensuring {len(jobs)} yearly files")
    with ThreadPoolExecutor(3) as ex:
        for f in as_completed([ex.submit(b.ensure_gridmet_file, p, y) for p, y in jobs]):
            try:
                f.result()
            except Exception as exc:
                log(f"  gridMET download failed: {exc}")
    days = [d for wy in wys for d in pd.date_range(f"{wy - 1}-10-01", periods=b.N_BINS * b.BIN_DAYS, freq="D")]
    todo = [d for d in days if not (b.SNODAS_CACHE / f"SNODAS_{d:%Y%m%d}.tar").exists()]
    log(f"SNODAS: {len(days)} days needed, {len(todo)} to download")
    n_fail = 0
    with ThreadPoolExecutor(threads) as ex:
        for i, f in enumerate(as_completed([ex.submit(b.ensure_snodas_tar, d) for d in todo])):
            try:
                f.result()
            except Exception:
                n_fail += 1
            if i % 200 == 0:
                log(f"  SNODAS {i}/{len(todo)}")
    missing = len(list(b.SNODAS_CACHE.glob("*.missing")))
    log(f"SNODAS done: {n_fail} failed downloads, {missing} days not available on NSIDC")


def run_one(entry):
    t0 = time.time()
    cmd = [sys.executable, "-u", str(Path(__file__).parent / "build_tile_year.py"),
           "--tile-id", str(entry["tile_id"]), "--split", entry["split"], "--site", entry["site"],
           "--bounds", *[str(v) for v in entry["bounds"]], "--epsg", str(entry["epsg"]), "--wy", str(entry["wy"])]
    with open(LOGS / f"{entry['name']}.log", "w") as lf:
        try:
            rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, timeout=3600).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    return entry, rc, time.time() - t0


def write_status(entries, t_start, note=""):
    states = [state_of(e) for e in entries]
    sizes = [(summary_of(e) or {}).get("compressed_mb") or 0 for e in entries]
    status = {
        "updated": str(pd.Timestamp.now()), "elapsed_h": round((time.time() - t_start) / 3600, 2), "note": note,
        "total": len(entries), "done": states.count("done"), "partial": states.count("partial"),
        "todo": states.count("todo"), "compressed_gb": round(sum(sizes) / 1000, 2),
        "partial_tile_years": {e["name"]: sorted((summary_of(e) or {}).get("errors", {})) for e, s in zip(entries, states) if s == "partial"},
    }
    json.dump(status, open(OUT / "build_status.json", "w"), indent=1)
    return status


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--skip-predownload", action="store_true")
    a = ap.parse_args()
    LOGS.mkdir(parents=True, exist_ok=True)
    entries = json.load(open(OUT / "manifest.json"))
    # biggest water years first so the most valuable data lands first
    entries.sort(key=lambda e: (-e["wy"], e["zone"], e["tile_id"]))
    if a.limit:
        entries = entries[: a.limit]
    t_start = time.time()
    log(f"{len(entries)} tile-years in manifest")
    if not a.skip_predownload:
        predownload(entries, threads=6)
    for p in range(a.passes):
        todo = [e for e in entries if state_of(e) != "done"]
        log(f"pass {p + 1}/{a.passes}: {len(todo)} tile-years to build")
        if not todo:
            break
        with ThreadPoolExecutor(a.workers) as ex:
            for i, f in enumerate(as_completed([ex.submit(run_one, e) for e in todo])):
                entry, rc, dt = f.result()
                st = write_status(entries, t_start, note=f"pass {p + 1}")
                log(f"  [{i + 1}/{len(todo)}] {entry['name']}: {state_of(entry)} (rc={rc}, {dt:.0f} s) "
                    f"| done {st['done']}/{st['total']} partial {st['partial']} | {st['compressed_gb']} GB")
        if p < a.passes - 1 and any(state_of(e) != "done" for e in entries):
            time.sleep(300)  # let transient outages clear before retrying
    st = write_status(entries, t_start, note="finished")
    log(f"FINISHED: {json.dumps({k: v for k, v in st.items() if k != 'partial_tile_years'})}")


if __name__ == "__main__":
    main()
