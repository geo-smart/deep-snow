#!/usr/bin/env python
"""
Permutation importance of the inputs of the released single deep-snow model, on the test
tile-flights and pixels scored by compare_released_vs_temporal.py (taken from a scored run's
released_vs_temporal_flights.csv; same grid alignment and validity mask).

For each input, its normalized field is replaced by the same input from another tile-flight on a
different tile (so static inputs such as elevation always change), the model is rerun on the whole
640 px tile, and RMSE against the tile's lidar is recomputed over the valid pixels. The increase
over the unpermuted RMSE measures how much the model relies on the input. Averaged over --repeats
random assignments of partners. Day of water year is not permuted (decision 2026-11-28; it cannot be
permuted for the temporal models, where it is identical in every cube).

Writes runs/released_single/permutation_importance_features_test.json.
Usage: python permutation_importance_released.py [--flights-from f3_trainval_widest_last]
"""
import argparse
import csv
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import xarray as xr

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).parent), str(REPO), str(REPO / "scripts" / "experiments")]
import deep_snow.dataset  # noqa: E402
import deep_snow.models  # noqa: E402
from deep_snow.resources import get_default_single_model_path  # noqa: E402
from train_common import INPUT_CHANNELS_BASE, SELECTED_CHANNELS_BASE  # noqa: E402
import temporal_dataset as td  # noqa: E402

TEST_TILES_DIR = REPO / "data" / "test_tiles"
SKIP = ["dowy"]
# data-source categories, matched to categories() in permutation_importance.py
CATEGORIES = {"SNODAS": ["snodas_sd"], "Sentinel-2": ["blue", "swir1", "ndsi"], "Sentinel-1": ["delta_cr"],
              "Elevation": ["elevation"], "Terrain derivatives": ["northness", "slope", "curvature"], "Forest cover": ["fcf"],
              "Terrain and forest (all)": ["elevation", "northness", "slope", "curvature", "fcf"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flights-from", default="f3_trainval_widest_last")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--categories", action="store_true", help="permute data-source categories, all channels of one together")
    a = ap.parse_args()
    dev = "cuda"
    rows = list(csv.DictReader(open(td.ROOT / "runs" / a.flights_from / "released_vs_temporal_flights.csv")))
    td.CROP = td.TILE
    ds = td.TemporalCubes("test", "grid")
    cube_idx = {p.name[:-5]: i for i, p in enumerate(ds.paths)}
    norm = deep_snow.dataset.norm_dict["aso_sd"]
    X, Y, V, tiles = [], [], [], []
    tmp_dir = Path(tempfile.mkdtemp(prefix="permreleased"))
    for r in rows:
        g = ds._group(cube_idx[r["cube"]])
        f = [str(n) for n in g["flight_name"][:]].index(r["flight"])
        yt, xt = g["y"][:], g["x"][:]
        raw = xr.open_dataset(TEST_TILES_DIR / f"{r['flight']}_tile{r['tile']}.nc")
        kx = int(round((xt[0] - float(raw.x.values[0])) / float(raw.x.values[1] - raw.x.values[0])))
        ky = int(round((yt[0] - float(raw.y.values[0])) / float(raw.y.values[1] - raw.y.values[0])))
        sx, sy = max(kx, 0), max(ky, 0)
        cropped = raw.isel(x=slice(sx, sx + 640), y=slice(sy, sy + 640)).load(); raw.close()
        cx, cy = sx - kx, sy - ky
        aso_c = g["aso_sd"][f]
        fin = np.zeros((640, 640), bool); fin[:640 - cy, :640 - cx] = (aso_c != td.I16_NODATA)[cy:, cx:]
        valid = ((cropped["aso_gap_map"] + cropped["rtc_gap_map"] + cropped["s2_gap_map"]).values == 0) & fin
        assert valid.sum() == int(r["n"]), (r["flight"], valid.sum(), r["n"])
        fp = tmp_dir / f"{r['flight']}_tile{r['tile']}.nc"
        cropped.to_netcdf(fp); cropped.close()
        bds = deep_snow.dataset.Datasetv2([str(fp)], SELECTED_CHANNELS_BASE, norm=True, augment=False, cache_data=False)
        data = dict(zip(SELECTED_CHANNELS_BASE, bds[0]))
        fp.unlink()
        X.append(torch.cat([data[c] for c in INPUT_CHANNELS_BASE], dim=0).half())
        Y.append(deep_snow.dataset.undo_norm(data["aso_sd"], norm).squeeze().float())
        V.append(torch.from_numpy(valid)); tiles.append(r["tile"])
    tmp_dir.rmdir()
    X, Y, V = torch.stack(X), torch.stack(Y), torch.stack(V)
    N = len(X); tiles = np.array(tiles)
    print(f"{N} tile-flights on {len(set(tiles))} tiles, {int(V.sum())} valid pixels", flush=True)

    model = deep_snow.models.ResDepth(n_input_channels=len(INPUT_CHANNELS_BASE), depth=5).to(dev)
    model.load_state_dict(torch.load(get_default_single_model_path(), weights_only=True)); model.eval()

    def rmse(ch=None, partner=None):
        se = 0.0
        for i in range(0, N, 8):
            x = X[i:i + 8].float()
            if ch is not None:
                x[:, ch] = X[partner[i:i + 8]][:, ch].float()
            with torch.no_grad():
                p = deep_snow.dataset.undo_norm(model(x.to(dev)), norm).squeeze(1).clamp(min=0).cpu()
            se += (((p - Y[i:i + 8]) ** 2)[V[i:i + 8]]).double().sum().item()
        return (se / V.sum().item()) ** 0.5

    base = rmse()
    print(f"released single model: test RMSE {base:.3f} m", flush=True)
    rng = np.random.default_rng(0)
    partners = [np.array([rng.choice(np.flatnonzero(tiles != t)) for t in tiles]) for _ in range(a.repeats)]
    out = {}
    G = ({k: [INPUT_CHANNELS_BASE.index(c) for c in v] for k, v in CATEGORIES.items()} if a.categories
         else {n: [i] for i, n in enumerate(INPUT_CHANNELS_BASE) if n not in SKIP})
    for name, ch in G.items():
        vals = [rmse(ch, pt) for pt in partners]
        out[name] = dict(mean=float(np.mean(vals)), std=float(np.std(vals)), runs=vals)
        print(f"  {name:26s} {np.mean(vals):.3f}  (+{np.mean(vals) - base:.3f}, sd {np.std(vals):.3f})", flush=True)
    d = td.ROOT / "runs" / "released_single"; d.mkdir(exist_ok=True)
    json.dump({"base": base, "permuted": out, "n_tile_flights": N, "pixels": int(V.sum()), "repeats": a.repeats,
               "flights_from": a.flights_from}, open(d / f"permutation_importance_{'categories' if a.categories else 'features'}_test.json", "w"), indent=1)
    print("\nsorted:")
    for k, v in sorted(out.items(), key=lambda kv: -kv[1]["mean"]):
        print(f"  {k:26s} +{v['mean'] - base:.3f}")


if __name__ == "__main__":
    main()
