#!/usr/bin/env python
"""
Training statistics for normalization scheme v2 (temporal_dataset.NORM = "v2").

Stage 1: mean and standard deviation of every continuous input channel, in physical units after
the square root for accumulated amounts, over the valid pixels of --crops random training crops
(drawn as in training; all 22 steps; 50 m channels on every second pixel, 1 km channels at the
cells under the crop). Stage 2: mean and standard deviation of every filter-bank output, computed
from the standardized inputs of --bank-crops random training crops.
Writes <root>/norm_v2_stats.json. Usage: python compute_norm_stats.py
"""
import argparse
import json

import numpy as np
import torch

import temporal_dataset as td
from temporal_dataset import CF, CHANNELS, COARSE_CH, CROP, DOWY, MASKS, ROOT, TILE, TemporalCubes, worker_init
from temporal_model import FilterBank

NAMES = [c for c in CHANNELS if c not in MASKS and c != "dowy" and c not in td.SDD_CH]


class Moments(TemporalCubes):
    """Per crop: (sum, sum of squares, count) of every continuous channel over its valid values."""

    def __getitem__(self, i):
        ci, _, cy, cx = (int(v) for v in self.cells[self.rng.integers(len(self.cells))])
        jy, jx = self.rng.integers(-48, 49, 2)
        y0 = int(np.clip(cy * CF + CF // 2 - CROP // 2 + jy, 0, TILE - CROP))
        x0 = int(np.clip(cx * CF + CF // 2 - CROP // 2 + jx, 0, TILE - CROP))
        g = self._group(ci)
        vals = td.fine_physical(g, (slice(y0, y0 + CROP, 2), slice(x0, x0 + CROP, 2)))
        if ci not in self._coarse:
            self._coarse[ci] = td.coarse_physical(td.raw_coarse_bins(g))
        cy0, cy1, cx0, cx1 = y0 // CF, (y0 + CROP - 1) // CF, x0 // CF, (x0 + CROP - 1) // CF
        for k in COARSE_CH:
            vals[k] = self._coarse[ci][k][:, cy0:cy1 + 1, cx0:cx1 + 1]
        out = np.zeros((len(NAMES), 3))
        for j, k in enumerate(NAMES):
            v = np.asarray(vals[k], "float64"); v = v[np.isfinite(v)]
            out[j] = v.sum(), (v * v).sum(), v.size
        return torch.from_numpy(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", type=int, default=2000)
    ap.add_argument("--bank-crops", type=int, default=400)
    a = ap.parse_args()
    kw = dict(batch_size=8, num_workers=16, worker_init_fn=worker_init)

    tot = np.zeros((len(NAMES), 3))
    for b in torch.utils.data.DataLoader(Moments("train", "random", a.crops, seed=2024), **kw):
        tot += b.sum(0).numpy()
    stats = {"scheme": "v2", "crops": a.crops, "sqrt": sorted(td.SQRT_V2), "channels": {}, "n_valid": {}}
    for j, k in enumerate(NAMES):
        s, s2, n = tot[j]
        m = s / n
        stats["channels"][k] = [float(m), float(np.sqrt(max(s2 / n - m * m, 0)))]
        stats["n_valid"][k] = int(n)
    stats["channels"]["dowy"] = [float(DOWY.mean()), float(DOWY.std())]
    from compute_sdd import training_stats
    stats["channels"].update(training_stats())
    json.dump(stats, open(ROOT / "norm_v2_stats.json", "w"), indent=1)
    print("stage 1 done: channel statistics", flush=True)
    for k, (m, sd) in stats["channels"].items():
        print(f"  {k:18s} mean {m:10.4f}  sd {sd:10.4f}  {'sqrt' if k in td.SQRT_V2 else ''}")

    td.NORM, td._STATS = "v2", None
    bank = FilterBank(CHANNELS, gradients=True).cuda()
    s = torch.zeros(bank.n_out, dtype=torch.float64, device="cuda"); s2 = s.clone(); n = 0
    for b in torch.utils.data.DataLoader(TemporalCubes("train", "random", a.bank_crops, seed=2025), **kw):
        o = bank(b["x"].cuda().flatten(0, 1)).double()
        s += o.sum((0, 2, 3)); s2 += (o * o).sum((0, 2, 3)); n += o.shape[0] * o.shape[2] * o.shape[3]
    m = s / n
    stats["bank"] = {"mean": m.tolist(), "sd": (s2 / n - m * m).clamp_min(0).sqrt().tolist(), "crops": a.bank_crops}
    json.dump(stats, open(ROOT / "norm_v2_stats.json", "w"), indent=1)
    sd = np.array(stats["bank"]["sd"])
    print(f"stage 2 done: {bank.n_out} filter-bank outputs, sd range {sd[sd > 1e-6].min():.3f}-{sd.max():.3f}, constant outputs: {(sd <= 1e-6).sum()}")
    print("NORM STATS DONE", flush=True)


if __name__ == "__main__":
    main()
