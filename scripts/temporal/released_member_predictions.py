#!/usr/bin/env python
"""
Residuals (predicted - lidar) of each of the five released deep-snow models on the test
tile-flights and pixels scored by compare_released_vs_temporal.py, in the pixel order of that
script's residuals.npz (rows of released_vs_temporal_flights.csv, valid pixels of each in raster
order), so they can be combined with the temporal runs' saved residuals.

Writes runs/released_single/member_residuals_test.npz: members (5, n_pixels) float16, names.
Usage: python released_member_predictions.py [--flights-from f3_trainval_widest_last]
"""
import argparse
import csv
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
from deep_snow.resources import get_default_model_paths, get_default_single_model_path  # noqa: E402
from train_common import INPUT_CHANNELS_BASE, SELECTED_CHANNELS_BASE  # noqa: E402
import temporal_dataset as td  # noqa: E402

TEST_TILES_DIR = REPO / "data" / "test_tiles"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flights-from", default="f3_trainval_widest_last")
    a = ap.parse_args()
    dev = "cuda"
    paths = [Path(p) for p in get_default_model_paths()]
    models = []
    for mp in paths:
        m = deep_snow.models.ResDepth(n_input_channels=len(INPUT_CHANNELS_BASE), depth=5).to(dev)
        m.load_state_dict(torch.load(mp, weights_only=True)); m.eval(); models.append(m)
    single = Path(get_default_single_model_path()).name
    print("members:", [p.name[:40] for p in paths], "| single model is member", [p.name for p in paths].index(single), flush=True)
    rows = list(csv.DictReader(open(td.ROOT / "runs" / a.flights_from / "released_vs_temporal_flights.csv")))
    td.CROP = td.TILE
    ds = td.TemporalCubes("test", "grid")
    cube_idx = {p.name[:-5]: i for i, p in enumerate(ds.paths)}
    norm = deep_snow.dataset.norm_dict["aso_sd"]
    out = [[] for _ in models]
    tmp_dir = Path(tempfile.mkdtemp(prefix="relmembers"))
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
        data = {k: t[None] for k, t in zip(SELECTED_CHANNELS_BASE, bds[0])}
        fp.unlink()
        inputs = torch.cat([data[c] for c in INPUT_CHANNELS_BASE], dim=1).to(dev)
        aso = deep_snow.dataset.undo_norm(data["aso_sd"], norm).squeeze().numpy()[valid]
        for i, m in enumerate(models):
            with torch.no_grad():
                pr = deep_snow.dataset.undo_norm(m(inputs), norm).cpu().squeeze().numpy()
            out[i].append((np.clip(pr, 0, None)[valid] - aso).astype("float16"))
    tmp_dir.rmdir()
    members = np.stack([np.concatenate(o) for o in out])
    d = td.ROOT / "runs" / "released_single"; d.mkdir(exist_ok=True)
    np.savez(d / "member_residuals_test.npz", members=members, names=np.array([p.name for p in paths]),
             single=[p.name for p in paths].index(single))
    for i, m in enumerate(members):
        print(f"  member {i}: RMSE {np.sqrt(np.mean(m.astype('f8') ** 2)):.3f} m", flush=True)
    print(f"  mean of 5: RMSE {np.sqrt(np.mean(members.astype('f8').mean(0) ** 2)):.3f} m; {members.shape[1]} pixels")


if __name__ == "__main__":
    main()
