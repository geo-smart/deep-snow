"""Whole-tile predictions of a trained temporal model on the test cubes.

Runs the model over each full 640 x 640 px test tile (all 22 steps at once), scores every
flight against lidar, writes per-flight metrics to <run>/test_flights.csv and draws a figure of
example flights: lidar reference | prediction at the flight's step | SNODAS input | error.

Usage: python make_test_tile_figure.py --run run01 --out OUT.png [--n 6]
"""
import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import temporal_dataset as td  # noqa: E402
from temporal_model import TemporalUNet, build_model  # noqa: E402


def stats(p, y):
    d = p - y
    return dict(n=int(d.size), rmse=float(np.sqrt((d ** 2).mean())), bias=float(d.mean()),
                mae=float(np.abs(d).mean()), se=float((d ** 2).sum()), sy=float(y.sum()), sy2=float((y ** 2).sum()),
                sd=float(d.sum()))


def pooled(rows, key=""):
    n = sum(r[key + "n"] for r in rows)
    se, sy, sy2, sd = (sum(r[key + k] for r in rows) for k in ("se", "sy", "sy2", "sd"))
    var = sy2 / n - (sy / n) ** 2
    return dict(n=n, rmse=(se / n) ** 0.5, bias=sd / n, r2=1 - (se / n) / var)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=6)
    a = ap.parse_args()

    run = td.ROOT / "runs" / a.run
    ck = torch.load(run / "best.pt", map_location="cuda")
    td.NORM = ck["args"].get("norm", "v1")  # input normalization scheme the model was trained with
    model = build_model(len(ck["channels"]), ck["args"], keep=ck.get("keep")).cuda().eval()
    model.load_state_dict(ck["model"])
    print(f"{a.run}: best checkpoint from epoch {ck['epoch'] + 1}", flush=True)

    td.CROP = td.TILE  # load whole tiles
    ds = td.TemporalCubes(a.split, "grid")
    sd_ch = td.CHANNELS.index("snodas_sd")
    rows, keep = [], {}
    for ci, path in enumerate(ds.paths):
        x, _, _ = ds.load_crop(ci, 0, 0)
        # four overlapping 384 px windows, keeping each one's 320 px quadrant (64 px of context at
        # the seams); a whole tile at once needs about 13 GB of GPU memory
        pred = np.zeros((td.T, td.TILE, td.TILE), "float32")
        for wy, qy in ((slice(0, 384), slice(0, 320)), (slice(256, 640), slice(320, 640))):
            for wx, qx in ((slice(0, 384), slice(0, 320)), (slice(256, 640), slice(320, 640))):
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    p = model(x[None, :, :, wy, wx].cuda())[0].float().clamp(0, 1).cpu().numpy()
                pred[:, qy, qx] = p[:, qy.start - wy.start:qy.stop - wy.start, qx.start - wx.start:qx.stop - wx.start]
        pred *= td.SD_MAX
        snodas = td.snodas_depth_m(x[:, sd_ch]).numpy()
        g = ds._group(ci)
        aso, steps = g["aso_sd"][:], g["flight_step"][:]
        names, in_v4 = g["flight_name"][:], g["flight_in_v4"][:]
        for f, s in enumerate(steps):
            valid = aso[f] != td.I16_NODATA
            if not (0 <= s < td.T) or valid.sum() < 1000:
                continue
            y = aso[f][valid] * 0.01
            r = dict(cube=path.name[:-5], flight=str(names[f]), step=int(s), in_v4=int(in_v4[f]),
                     coverage=float(valid.mean()), mean_depth=float(y.mean()))
            r.update(stats(pred[s][valid], y))
            r.update({"snodas_" + k: v for k, v in stats(snodas[s][valid], y).items()})
            rows.append(r)
            keep[(r["cube"], r["flight"])] = (np.where(valid, aso[f] * 0.01, np.nan), pred[s], snodas[s])
        print(f"  {ci + 1}/{len(ds.paths)} {path.name}", flush=True)

    with open(run / f"{a.split}_flights.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    for label, sel in (("all flights", rows), ("original-233 flights", [r for r in rows if r["in_v4"]])):
        m, s = pooled(sel), pooled(sel, "snodas_")
        print(f"{label}: {len(sel)} tile-flights, {m['n'] / 1e6:.1f} M px | model RMSE {m['rmse']:.3f} bias {m['bias']:+.3f} "
              f"R2 {m['r2']:.3f} | SNODAS RMSE {s['rmse']:.3f} bias {s['bias']:+.3f} R2 {s['r2']:.3f}")

    # examples: well-covered flights with real snow, one per site, spread over the season
    cand = sorted((r for r in rows if r["coverage"] > 0.6 and r["mean_depth"] > 0.3), key=lambda r: -r["coverage"])
    chosen, sites = [], set()
    for r in cand:
        site = r["flight"].split("_")[3]
        if site not in sites:
            chosen.append(r); sites.add(site)
    chosen = sorted(chosen[: a.n], key=lambda r: r["step"])

    fig, axes = plt.subplots(len(chosen), 4, figsize=(13, 3.25 * len(chosen)), squeeze=False)
    titles = ["Airborne lidar (reference)", "Temporal model prediction", "SNODAS (model input)", "Prediction − lidar"]
    blues = plt.get_cmap("Blues").copy(); blues.set_bad("#d9d9d9")
    rdbu = plt.get_cmap("RdBu").copy(); rdbu.set_bad("#d9d9d9")
    for i, r in enumerate(chosen):
        lidar, pred, snodas = keep[(r["cube"], r["flight"])]
        vmax = max(float(np.nanpercentile(lidar, 99.5)), 0.5)
        emax = max(float(np.nanpercentile(np.abs(pred - lidar), 99)), 0.3)
        panels = [lidar, pred, snodas, pred - lidar]
        for j, (ax, p) in enumerate(zip(axes[i], panels)):
            im = ax.imshow(p, cmap=rdbu if j == 3 else blues, vmin=-emax if j == 3 else 0, vmax=emax if j == 3 else vmax,
                           interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#888888"); sp.set_linewidth(0.6)
            if i == 0:
                ax.set_title(titles[j], fontsize=11, color="#222222")
            if j in (2, 3):
                cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
                cb.set_label("error (m)" if j == 3 else "snow depth (m)", fontsize=9)
                cb.ax.tick_params(labelsize=8); cb.outline.set_linewidth(0.4)
        parts = r["flight"].split("_")
        date = f"{parts[4][:4]}-{parts[4][4:6]}-{parts[4][6:]}"
        axes[i, 0].set_ylabel(f"{parts[3]}\n{date}", fontsize=10, color="#222222")
        axes[i, 3].set_xlabel(f"RMSE {r['rmse']:.2f} m, bias {r['bias']:+.2f} m   (SNODAS RMSE {r['snodas_rmse']:.2f} m)",
                              fontsize=9, color="#444444")
    fig.suptitle(f"{a.run} on held-out test tiles (32 km, 50 m); grey = no lidar", fontsize=12, y=1.0)
    fig.tight_layout()
    fig.savefig(a.out, dpi=110, bbox_inches="tight")
    print("saved", a.out)
    for r in chosen:
        print(f"  {r['flight']} {r['cube']} step {r['step']} cov {r['coverage']:.2f} rmse {r['rmse']:.3f} bias {r['bias']:+.3f} snodas {r['snodas_rmse']:.3f}")


if __name__ == "__main__":
    main()
