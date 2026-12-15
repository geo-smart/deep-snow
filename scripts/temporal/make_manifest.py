"""
Build the tile-year manifest for the temporal dataset.

The 32 km tile shapefiles used by notebooks/dataset_prep/subset.ipynb are not on disk, so tile
bounds and train/val/test membership are recovered from the coordinates of the existing
subsets_v4 windows and data/test_tiles files. Tiles form a regular 32 km grid per UTM zone.

Writes temporal_v0/manifest.json (one entry per tile-year) and temporal_v0/v4_flights.json
(the flights used by the existing single-date dataset).
"""
import json
import re
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from glob import glob
from pathlib import Path

import h5py
import pandas as pd
import rasterio

REPO_ROOT = Path(__file__).resolve().parents[2]
STORAGE = Path("/mnt/storage/brencher/repos/deep-snow/data")
ASO_ZIP = STORAGE / "ASO_50m_SD_cleaned.zip"
OUT = STORAGE / "temporal_v0"
TILE = 32000
N_BINS, BIN_DAYS = 22, 14
PAT = re.compile(r"(ASO_50M_SD_(.+)_(\d{8})_clean)_tile(\d+)(?:_s\d+)?\.nc")


def read_xy(path):
    try:
        with h5py.File(path, "r") as f:
            x, y = f["x"][:], f["y"][:]
    except OSError:  # a few files are not HDF5-backed
        import xarray as xr
        with xr.open_dataset(path) as ds:
            x, y = ds.x.values, ds.y.values
    return path, float(x.min()), float(x.max()), float(y.min()), float(y.max())


def main():
    zf = zipfile.ZipFile(ASO_ZIP)
    flights = {}  # stem -> dict
    for n in zf.namelist():
        if n.endswith(".tif"):
            stem = Path(n).stem
            zone = int(re.search(r"/utm(\d+)n/", n).group(1))
            with rasterio.open(f"/vsizip/{ASO_ZIP}/{n}") as src:
                b = src.bounds
            m = re.match(r"ASO_50M_SD_(.+)_(\d{8})_clean", stem)
            flights[stem] = {"zone": zone, "site": m.group(1), "date": m.group(2), "bounds": [b.left, b.bottom, b.right, b.top]}
    print("flights in zip:", len(flights))

    files = []
    for split in ("train", "val", "test"):
        files += [(split, p) for p in glob(str(STORAGE / "subsets_v4" / split / "*.nc"))]
    test_tile_files = glob(str(REPO_ROOT / "data" / "test_tiles" / "*.nc"))
    with ProcessPoolExecutor(16) as ex:
        xy = dict((r[0], r[1:]) for r in ex.map(read_xy, [p for _, p in files] + test_tile_files, chunksize=200))

    # Flights are not all on the same 50 m lattice (sub-pixel to ~1 px offsets), so window origins
    # jitter around the true tile lattice. Estimate the lattice phase per zone robustly:
    #   1. phase mod 6400 m (the window pitch) = mode of window origins rounded to 50 m
    #   2. resolve the 5x5 ambiguity (32 km tile = 5 windows) by requiring that every tile's windows
    #      (assigned by window centre) fall inside a single 32 km cell
    by_zone = defaultdict(list)
    for split, p in files:
        m = PAT.match(Path(p).name)
        by_zone[flights[m.group(1)]["zone"]].append((int(m.group(4)), xy[p]))
    WIN = 6400
    phase = {}
    for zone, rows in sorted(by_zone.items()):
        mx = Counter(round(((x0 - 25) % WIN) / 50) * 50 % WIN for _, (x0, x1, y0, y1) in rows).most_common(1)[0][0]
        my = Counter(round(((y0 - 25) % WIN) / 50) * 50 % WIN for _, (x0, x1, y0, y1) in rows).most_common(1)[0][0]
        best = None
        for kx in range(5):
            for ky in range(5):
                px, py = mx + kx * WIN, my + ky * WIN
                cells = defaultdict(set)
                for tid, (x0, x1, y0, y1) in rows:
                    cells[tid].add((((x0 + x1) / 2 - px) // TILE, ((y0 + y1) / 2 - py) // TILE))
                bad = sum(len(c) > 1 for c in cells.values())
                if best is None or bad < best[0]:
                    best = (bad, px, py)
        phase[zone] = (best[1], best[2])
        print(f"zone {zone}: phase {phase[zone]}, tiles spanning >1 cell: {best[0]} of {len(set(t for t, _ in rows))}")

    def cell(zone, x0, x1, y0, y1):
        px, py = phase[zone]
        c = (((x0 + x1) / 2 - px) // TILE, ((y0 + y1) / 2 - py) // TILE)
        return c, c

    tiles = defaultdict(lambda: {"splits": Counter(), "cells": Counter(), "sites": Counter()})
    v4_flights = set()
    straddle = 0
    for split, p in files:
        m = PAT.match(Path(p).name)
        stem, site, tid = m.group(1), m.group(2), int(m.group(4))
        v4_flights.add(stem)
        zone = flights[stem]["zone"]
        c0, c1 = cell(zone, *xy[p])
        straddle += c0 != c1
        t = tiles[(zone, tid)]
        t["splits"][split] += 1
        t["cells"][c0] += 1
        t["sites"][site] += 1
    for p in test_tile_files:
        m = PAT.match(Path(p).name)
        stem, site, tid = m.group(1), m.group(2), int(m.group(4))
        zone = flights[stem]["zone"]
        x0, x1, y0, y1 = xy[p]
        c0, _ = cell(zone, x0, x1, y0, y1)
        t = tiles[(zone, tid)]
        t["splits"]["test"] += 0  # membership check only
        t["cells"][c0] += 1
        t["sites"][site] += 1
        t.setdefault("in_test_tiles", True)
    print("windows straddling a cell boundary:", straddle)

    problems = []
    cell_owner = {}
    tile_list = []
    for (zone, tid), t in sorted(tiles.items()):
        splits = [s for s, n in t["splits"].items() if n > 0]
        if t.get("in_test_tiles") and not splits:
            splits = ["test"]
        if len(splits) != 1 or len(t["cells"]) != 1:
            problems.append((zone, tid, dict(t["splits"]), dict(t["cells"])))
            continue
        (cx, cy) = next(iter(t["cells"]))
        if (zone, cx, cy) in cell_owner:
            problems.append((zone, tid, "cell shared with tile", cell_owner[(zone, cx, cy)]))
            continue
        cell_owner[(zone, cx, cy)] = tid
        px, py = phase[zone]
        xmin, ymin = px + cx * TILE, py + cy * TILE
        tile_list.append({"zone": zone, "tile_id": tid, "split": splits[0], "epsg": 32600 + zone,
                          "bounds": [xmin, ymin, xmin + TILE, ymin + TILE],
                          "site": t["sites"].most_common(1)[0][0],
                          "in_test_tiles": bool(t.get("in_test_tiles", False))})
    print("tiles:", len(tile_list), Counter(t["split"] for t in tile_list), "problems:", len(problems))
    for p in problems[:20]:
        print("  PROBLEM", p)

    # tile-years: any flight whose raster bbox intersects the tile, dated inside the water-year window
    entries, dropped_dates, used = [], set(), set()
    for t in tile_list:
        b = t["bounds"]
        by_wy = defaultdict(list)
        for stem, f in flights.items():
            if f["zone"] != t["zone"]:
                continue
            fb = f["bounds"]
            if fb[2] <= b[0] or fb[0] >= b[2] or fb[3] <= b[1] or fb[1] >= b[3]:
                continue
            d = pd.Timestamp(f["date"])
            wy = d.year + 1 if d.month >= 10 else d.year
            start = pd.Timestamp(f"{wy - 1}-10-01")
            if not (start <= d < start + pd.Timedelta(days=N_BINS * BIN_DAYS)):
                dropped_dates.add(stem)
                continue
            by_wy[wy].append(stem)
        for wy, stems in sorted(by_wy.items()):
            used.update(stems)
            entries.append({**t, "wy": wy, "candidate_flights": sorted(stems),
                            "name": f"{t['site']}_utm{t['zone']}n_tile{t['tile_id']}_wy{wy}"})
    print("tile-years:", len(entries), Counter(e["split"] for e in entries))
    print("tile-years per water year:", dict(sorted(Counter(e["wy"] for e in entries).items())))
    print("flights used:", len(used), "| flights outside Oct 1 - Aug 4 window:", sorted(dropped_dates - used))
    print("flights touching no known tile:", sorted(set(flights) - used - dropped_dates))
    print("v4 flights:", len(v4_flights), "| used flights not in v4:", len(used - v4_flights))

    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(entries, open(OUT / "manifest.json", "w"), indent=1)
    json.dump(sorted(v4_flights), open(OUT / "v4_flights.json", "w"), indent=1)
    json.dump({"problems": [str(p) for p in problems], "phase": {str(k): v for k, v in phase.items()}},
              open(OUT / "manifest_report.json", "w"), indent=1)


if __name__ == "__main__":
    main()
