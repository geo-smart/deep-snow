"""PyTorch dataset for the temporal_v0 cubes (one Zarr store per 32 km tile and water year).

A sample is a 128 px crop followed through all 22 fourteen-day steps:
  x      (T, C, H, W) float32  normalized inputs, missing values = 0 (see CHANNELS)
  y      (T, H, W)    float32  lidar snow depth / 12 m, 0 where there is no label
  mask   (T, H, W)    bool     True where a flight gives a valid label at that step
Coarse (1 km) inputs are reduced to per-step features here and upsampled bilinearly to 50 m.
Step k features use days up to the end of bin k only, so a causal model stays causal.

Run this file to (re)build the sample index:  python temporal_dataset.py --build-index
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import zarr

ROOT = Path("/mnt/storage/brencher/repos/deep-snow/data/temporal_v0")
T, BIN_DAYS, TILE, CROP, CF = 22, 14, 640, 128, 20  # CF: fine pixels per coarse cell
I16_NODATA = -32768
SD_MAX = 12.0  # m, target and SNODAS depth scale (baseline norm_dict)

# min-max ranges shared with the single-date baseline (deep_snow.dataset.norm_dict)
RANGE = {"vv": (-23, 6), "vh": (-28, -5), "elevation": (-87, 4422), "slope": (0, 90),
         "curvature": (-4, 4), "tpi": (-24, 28)}
# divisors for the new per-step inputs; "sqrt" entries are divided then square-rooted (skewed).
# Values are close to the 99th percentile of the training split (compute_stats() writes
# coarse_stats_train.json); nothing is clipped above, so rarer extremes simply exceed 1.
SCALE = {"snodas_swe": 2.0, "tmean": 20.0, "pdd": 400.0, "cum_pdd": 4000.0, "pr": 400.0, "cum_pr": 3000.0,
         "sf": 250.0, "cum_sf": 1800.0, "srad": 400.0, "prism": 3000.0}
SQRT = {"pr", "cum_pr", "sf", "cum_sf", "prism"}
SNOW_TEMP_C = 1.0  # precipitation on days with mean temperature below this counts as snowfall
# Sentinel-2 scene classes treated as unusable: nodata, defective, cloud shadow, cloud (medium, high), cirrus
SCL_BAD = np.array([0, 1, 3, 8, 9, 10], dtype="uint8")
S2_BANDS = ["blue", "green", "red", "nir", "swir1", "swir2"]

# Normalization scheme, set once per process before any data is loaded (training: --norm; scoring
# scripts: from the checkpoint's args).
#   "v1": fixed ranges and divisors (RANGE, SCALE above), reflectance clipped at 1.
#   "v2": physical units -> square root for accumulated non-negative amounts (SQRT_V2) -> every
#         continuous channel standardized with the training mean and standard deviation
#         (norm_v2_stats.json, written by compute_norm_stats.py); validity masks stay 0/1; missing
#         values are 0 (the training mean) after standardizing. Nothing is clipped.
NORM = "v1"
SQRT_V2 = {"pr", "cum_pr", "sf", "cum_sf", "prism", "pdd", "cum_pdd", "snodas_sd", "snodas_swe"}
MASKS = {"s1_valid", "s2_valid"}
_STATS = None


def norm_stats():
    """{"channels": {name: [mean, sd]}, "bank": {"mean": [...], "sd": [...]}} for scheme v2."""
    global _STATS
    if _STATS is None:
        _STATS = json.load(open(ROOT / "norm_v2_stats.json"))
    return _STATS


def standardize(a, name):
    """Scheme v2: (value - training mean) / training sd, missing (NaN) -> 0."""
    m, sd = norm_stats()["channels"][name]
    return np.nan_to_num((a - m) / sd, nan=0.0).astype("float32")


def snodas_depth_m(x):
    """SNODAS depth in metres from the snodas_sd input channel, under the active scheme."""
    if NORM == "v1":
        return x * SD_MAX
    m, sd = norm_stats()["channels"]["snodas_sd"]
    return (x * sd + m).clamp_min(0) ** 2


COARSE_CH = ["snodas_sd", "snodas_swe", "tmean", "pdd", "cum_pdd", "pr", "cum_pr", "sf", "cum_sf",
             "srad", "modis_sc", "modis_valid_frac", "prism"]
CHANNELS = (["s1_vv", "s1_vh", "s1_valid", "s1_snowoff_vv", "s1_snowoff_vh"]
            + [f"s2_{b}" for b in S2_BANDS] + ["s2_ndsi", "s2_ndvi", "s2_valid"]
            + ["elevation", "slope", "northness", "eastness", "curvature", "tpi", "fcf"]
            + COARSE_CH + ["dowy"]
            # snow disappearance date climatology (compute_sdd.py): median and between-year NMAD,
            # MOD10A1 water years 2001-2015, 500 m. Appended last so earlier channel indices do not move.
            + ["sdd_median", "sdd_nmad"])
SDD_CH = ["sdd_median", "sdd_nmad"]
SDD_SCALE_V1 = {"sdd_median": 365.0, "sdd_nmad": 60.0}  # scheme v1 divisors (days)


def minmax(a, key):
    lo, hi = RANGE[key]
    return np.clip((a - lo) / (hi - lo), 0, 1)


# ------------------------------------------------------------------------------------ coarse
def raw_coarse_bins(g):
    """Per-step coarse features in physical units, dict name -> (T, 32, 32) float32 (NaN = missing)."""
    def daily(name, scale, nodata=I16_NODATA):
        a = g[name][:]
        return np.where(a == nodata, np.nan, a.astype("float32") * scale)

    sd, swe = daily("snodas_sd", 0.001), daily("snodas_swe", 0.001)
    tmean = (daily("tmmn", 0.1) + daily("tmmx", 0.1)) / 2 - 273.15
    pr, srad = daily("pr", 0.1), daily("srad", 0.1)
    sf = np.where(tmean < SNOW_TEMP_C, pr, 0.0)
    pdd = np.clip(tmean, 0, None)
    mod = g["modis_ndsi_sc"][:]
    mod = np.where(mod == 255, np.nan, mod.astype("float32"))

    def bins(a):
        return a[: T * BIN_DAYS].reshape(T, BIN_DAYS, *a.shape[1:])

    with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("ignore")
        out = {
            "snodas_sd": np.nanmean(bins(sd), 1), "snodas_swe": np.nanmean(bins(swe), 1),
            "tmean": np.nanmean(bins(tmean), 1), "pdd": np.nansum(bins(pdd), 1),
            "pr": np.nansum(bins(pr), 1), "sf": np.nansum(bins(sf), 1),
            "srad": np.nanmean(bins(srad), 1), "modis_sc": np.nanmean(bins(mod), 1),
            "modis_valid_frac": np.isfinite(bins(mod)).mean(1),
        }
    for k in ("pdd", "pr", "sf"):
        out["cum_" + k] = np.cumsum(out[k], 0)
    if "prism_ppt_annual" in g:
        p = g["prism_ppt_annual"][:]
        p = np.where(p == 65535, np.nan, p.astype("float32"))
    else:
        p = np.full(sd.shape[1:], np.nan, "float32")
    out["prism"] = np.broadcast_to(p, (T,) + p.shape)
    return {k: np.asarray(v, "float32") for k, v in out.items()}


def norm_coarse(raw):
    """(T, len(COARSE_CH), 34, 34): normalized, NaN -> 0, replicate-padded by one cell."""
    chans = []
    for k in COARSE_CH:
        a = raw[k]
        if k == "snodas_sd":
            a = np.clip(a / SD_MAX, 0, 1)
        elif k == "modis_sc":
            a = a / 100.0
        elif k == "modis_valid_frac":
            pass
        else:
            a = a / SCALE[k]
            if k in SQRT:
                a = np.sqrt(np.clip(a, 0, None))
        chans.append(np.nan_to_num(a, nan=0.0))
    a = np.stack(chans, 1).astype("float32")
    return np.pad(a, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="edge")


def coarse_physical(raw):
    """Scheme v2, before standardizing: {name: (T, 32, 32)} in physical units, NaN = missing, with
    the square root applied to accumulated non-negative amounts."""
    out = {}
    for k in COARSE_CH:
        a = raw[k].astype("float32")
        out[k] = np.sqrt(np.clip(a, 0, None)) if k in SQRT_V2 else a
    return out


def norm_coarse_v2(raw):
    """As norm_coarse, for scheme v2."""
    phys = coarse_physical(raw)
    a = np.stack([standardize(phys[k], k) for k in COARSE_CH], 1)
    return np.pad(a, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="edge")


def fine_physical(g, sl):
    """Scheme v2, before standardizing: the 50 m channels of a window in physical units, NaN =
    missing. Sentinel-1 in dB, Sentinel-2 as surface reflectance (offset removed, not clipped above),
    elevation in m, slope in degrees. Returns {name: (T, H, W) or (H, W)}."""
    ch = {}
    h, w = (len(range(*s.indices(TILE))) for s in sl)
    if "s1_vv" in g:
        vv, vh = g["s1_vv"][(slice(None),) + sl], g["s1_vh"][(slice(None),) + sl]
        ok = (vv != I16_NODATA) & (vh != I16_NODATA)
        ch["s1_vv"], ch["s1_vh"], ch["s1_valid"] = np.where(ok, vv * 0.01, np.nan), np.where(ok, vh * 0.01, np.nan), ok
    else:
        ch["s1_vv"] = ch["s1_vh"] = np.full((T, h, w), np.nan, "float32")
        ch["s1_valid"] = np.zeros((T, h, w), bool)
    for pol in ("vv", "vh"):
        if f"s1_snowoff_{pol}" in g:
            a = g[f"s1_snowoff_{pol}"][sl]
            ch[f"s1_snowoff_{pol}"] = np.where(a != I16_NODATA, a * 0.01, np.nan)
        else:
            ch[f"s1_snowoff_{pol}"] = np.full((h, w), np.nan, "float32")
    if "s2" in g:
        dn = g["s2"][(slice(None), slice(None)) + sl].astype("float32")
        scl = g["s2_scl"][(slice(None),) + sl]
        ok = (dn[:, 0] > 0) & ~np.isin(scl, SCL_BAD)
        off = np.where(np.nan_to_num(g["s2_baseline"][:], nan=0) >= 4.0, 1000.0, 0.0).astype("float32")
        refl = np.clip((dn - off[:, None, None, None]) / 10000.0, 0, None)  # reflectance cannot be negative
        refl = np.where(ok[:, None], refl, np.nan)
        b = dict(zip(S2_BANDS, refl.transpose(1, 0, 2, 3)))
        for k, v in b.items():
            ch[f"s2_{k}"] = v
        ch["s2_ndsi"] = (b["green"] - b["swir1"]) / (b["green"] + b["swir1"] + 1e-6)
        ch["s2_ndvi"] = (b["nir"] - b["red"]) / (b["nir"] + b["red"] + 1e-6)
        ch["s2_valid"] = ok
    else:
        for k in S2_BANDS + ["ndsi", "ndvi"]:
            ch[f"s2_{k}"] = np.full((T, h, w), np.nan, "float32")
        ch["s2_valid"] = np.zeros((T, h, w), bool)
    for k in ("elevation", "slope", "curvature", "tpi", "fcf"):
        ch[k] = g[k][sl].astype("float32")
    asp = np.deg2rad(g["aspect"][sl])
    ch["northness"], ch["eastness"] = np.cos(asp), np.sin(asp)
    return ch


DOWY = (np.arange(T, dtype="float32") * BIN_DAYS + BIN_DAYS / 2) / 365.0


# ------------------------------------------------------------------------------------ index
def _index_one(path):
    g = zarr.open_consolidated(str(path), mode="r")
    valid = g["aso_sd"][:] != I16_NODATA  # (F, 640, 640)
    steps = g["flight_step"][:]
    ok = (steps >= 0) & (steps < T)
    frac = valid.reshape(len(valid), TILE // CF, CF, TILE // CF, CF).mean((2, 4))
    f, cy, cx = np.nonzero((frac >= 0.25) & ok[:, None, None])
    anyv = valid[ok].any(0) if ok.any() else np.zeros((TILE, TILE), bool)
    n = TILE // CROP
    grid = [(i * CROP, j * CROP) for i in range(n) for j in range(n)
            if anyv[i * CROP:(i + 1) * CROP, j * CROP:(j + 1) * CROP].any()]
    return np.stack([f, cy, cx], 1).astype("int32"), np.array(grid, "int32").reshape(-1, 2)


def build_index(root=ROOT):
    for split in ("train", "val", "test"):
        paths = sorted((root / split).glob("*.zarr"))
        with Pool(16) as pool:
            res = pool.map(_index_one, paths)
        cells = np.concatenate([np.c_[np.full(len(c), i), c] for i, (c, _) in enumerate(res)])
        grid = np.concatenate([np.c_[np.full(len(gr), i), gr] for i, (_, gr) in enumerate(res)])
        np.savez(root / f"index_{split}.npz", names=np.array([p.name for p in paths]),
                 cells=cells.astype("int32"), grid=grid.astype("int32"))
        print(f"{split}: {len(paths)} cubes, {len(cells)} labelled (flight, 1 km cell) pairs, "
              f"{len(grid)} grid crops", flush=True)


def compute_stats(root=ROOT):
    """Percentiles of the unnormalized per-step coarse features over the training split."""
    paths = sorted((root / "train").glob("*.zarr"))
    acc = {}
    for p in paths:
        for k, v in raw_coarse_bins(zarr.open_consolidated(str(p), mode="r")).items():
            acc.setdefault(k, []).append(v[:, ::2, ::2].ravel() if k != "prism" else v[0].ravel())
    out = {}
    for k, v in acc.items():
        v = np.concatenate(v)
        v = v[np.isfinite(v)]
        out[k] = {f"p{q}": round(float(np.percentile(v, q)), 2) for q in (1, 50, 95, 99, 99.9, 100)}
        print(k, out[k], flush=True)
    json.dump(out, open(root / "coarse_stats_train.json", "w"), indent=1)


# ------------------------------------------------------------------------------------ dataset
class TemporalCubes(torch.utils.data.Dataset):
    """mode='random': n_samples random crops centred near labelled cells (training).
    mode='grid': every non-overlapping 128 px crop that contains a label (validation/test)."""

    def __init__(self, split, mode="random", n_samples=3000, root=ROOT, seed=0, augment=False, deep_frac=0.0):
        # split may join several with "+", e.g. "train+val": their cubes are concatenated
        self.paths, cells, grid = [], [], []
        for sp in split.split("+"):
            idx = np.load(root / f"index_{sp}.npz")
            c, g = idx["cells"].copy(), idx["grid"].copy()
            c[:, 0] += len(self.paths); g[:, 0] += len(self.paths)
            cells.append(c); grid.append(g)
            self.paths += [root / sp / n for n in idx["names"]]
        self.cells, self.grid = np.concatenate(cells), np.concatenate(grid)
        self.mode, self.n_samples, self.seed = mode, n_samples, seed
        self.augment = augment and mode == "random"  # random flips and 90-degree rotations (training only)
        self._groups, self._coarse, self._sdd = {}, {}, {}
        self.rng = np.random.default_rng(seed)
        # Deep-snow sampling (training): a share `deep_frac` of the crops is centred on labelled cells whose
        # mean lidar depth is in the top 10% of the split's labelled cells; the rest are drawn as usual.
        self.deep_frac, self.deep = deep_frac if mode == "random" else 0.0, None
        if self.deep_frac > 0:
            d = np.concatenate([np.load(root / f"index_{sp}_depth.npz")["depth"] for sp in split.split("+")])
            assert len(d) == len(self.cells)
            self.deep_threshold = float(np.percentile(d, 90))
            self.deep = np.flatnonzero(d >= self.deep_threshold)

    def __len__(self):
        return self.n_samples if self.mode == "random" else len(self.grid)

    def _group(self, ci):
        if ci not in self._groups:
            self._groups[ci] = zarr.open_consolidated(str(self.paths[ci]), mode="r")
        return self._groups[ci]

    def _coarse_feats(self, ci):
        if ci not in self._coarse:
            self._coarse[ci] = (norm_coarse if NORM == "v1" else norm_coarse_v2)(raw_coarse_bins(self._group(ci)))
        return self._coarse[ci]

    def _sdd_crop(self, ci, y0, x0):
        """Snow disappearance date layers for a crop: 500 m cells under the crop plus a one-cell margin,
        upsampled x10 (bilinear). Missing cells (water, areas without MODIS history) take the training mean."""
        self._sdd = self.__dict__.get("_sdd", {})  # some scripts build the loader without __init__
        if ci not in self._sdd:
            z = np.load(ROOT / "sdd" / (self.paths[ci].name.split("_", 1)[1].rsplit("_wy", 1)[0] + ".npz"))
            st = norm_stats()["channels"]
            a = []
            for k in SDD_CH:
                v = np.where(np.isfinite(z[k]), z[k], st[k][0]).astype("float32")
                a.append(v / SDD_SCALE_V1[k] if NORM == "v1" else (v - st[k][0]) / st[k][1])
            self._sdd[ci] = np.pad(np.stack(a), ((0, 0), (1, 1), (1, 1)), mode="edge")
        f = TILE // 64
        cy0, cy1, cx0, cx1 = y0 // f, (y0 + CROP - 1) // f, x0 // f, (x0 + CROP - 1) // f
        win = torch.from_numpy(self._sdd[ci][None, :, cy0:cy1 + 3, cx0:cx1 + 3])
        up = F.interpolate(win, scale_factor=f, mode="bilinear", align_corners=False)[0]
        oy, ox = y0 % f + f, x0 % f + f
        return {k: up[j, oy:oy + CROP, ox:ox + CROP].numpy() for j, k in enumerate(SDD_CH)}

    def __getitem__(self, i):
        if self.mode == "random":
            if self.deep is not None and self.rng.random() < self.deep_frac:
                row = self.deep[self.rng.integers(len(self.deep))]
            else:
                row = self.rng.integers(len(self.cells))
            ci, _, cy, cx = self.cells[row]
            jy, jx = self.rng.integers(-48, 49, 2)
            y0 = int(np.clip(cy * CF + CF // 2 - CROP // 2 + jy, 0, TILE - CROP))
            x0 = int(np.clip(cx * CF + CF // 2 - CROP // 2 + jx, 0, TILE - CROP))
        else:
            ci, y0, x0 = (int(v) for v in self.grid[i])
        x, y, mask = self.load_crop(int(ci), y0, x0)
        if self.augment:
            # The same transform for every channel, the label and its mask. Values are not changed:
            # northness and eastness keep the true compass direction, so direction must be read from
            # those channels and not from the shape of the terrain in the image (as in the released
            # model's loader, deep_snow.dataset).
            k, flip = int(self.rng.integers(4)), bool(self.rng.integers(2))
            x, y, mask = (torch.rot90(t, k, (-2, -1)) for t in (x, y, mask))
            if flip:
                x, y, mask = (torch.flip(t, (-1,)) for t in (x, y, mask))
            x, y, mask = x.contiguous(), y.contiguous(), mask.contiguous()
        return {"x": x, "y": y, "mask": mask, "cube": int(ci), "y0": y0, "x0": x0}

    def load_crop(self, ci, y0, x0):
        g = self._group(ci)
        sl = (slice(y0, y0 + CROP), slice(x0, x0 + CROP))
        ch = {}
        if NORM != "v1":
            ch = {k: (v.astype("float32") if k in MASKS else standardize(v, k)) for k, v in fine_physical(g, sl).items()}
        else:
            ch = self._fine_v1(g, sl)

        ch.update(self._sdd_crop(ci, y0, x0))
        # coarse per-step features: take the cells under the crop plus a one-cell margin, upsample x20
        cf = self._coarse_feats(ci)
        return self._assemble(g, ch, cf, sl, y0, x0)

    def _fine_v1(self, g, sl):
        ch = {}
        # Sentinel-1 (absent from the nine WY2016 cubes whose scenes have no VH)
        if "s1_vv" in g:
            vv, vh = g["s1_vv"][(slice(None),) + sl], g["s1_vh"][(slice(None),) + sl]
            ok = (vv != I16_NODATA) & (vh != I16_NODATA)
            ch["s1_vv"] = np.where(ok, minmax(vv * 0.01, "vv"), 0)
            ch["s1_vh"] = np.where(ok, minmax(vh * 0.01, "vh"), 0)
            ch["s1_valid"] = ok
        else:
            ch["s1_vv"] = ch["s1_vh"] = ch["s1_valid"] = np.zeros((T, CROP, CROP), "float32")
        for pol in ("vv", "vh"):
            if f"s1_snowoff_{pol}" in g:
                a = g[f"s1_snowoff_{pol}"][sl]
                ch[f"s1_snowoff_{pol}"] = np.where(a != I16_NODATA, minmax(a * 0.01, pol), 0)
            else:
                ch[f"s1_snowoff_{pol}"] = np.zeros((CROP, CROP), "float32")

        # Sentinel-2: remove the +1000 offset of processing baseline >= 4.0, mask with the scene classes
        if "s2" in g:
            dn = g["s2"][(slice(None), slice(None)) + sl].astype("float32")  # (T, 6, H, W)
            scl = g["s2_scl"][(slice(None),) + sl]
            ok = (dn[:, 0] > 0) & ~np.isin(scl, SCL_BAD)
            off = np.where(np.nan_to_num(g["s2_baseline"][:], nan=0) >= 4.0, 1000.0, 0.0).astype("float32")
            refl = np.clip((dn - off[:, None, None, None]) / 10000.0, 0, 1) * ok[:, None]
            b = dict(zip(S2_BANDS, refl.transpose(1, 0, 2, 3)))
            for k, v in b.items():
                ch[f"s2_{k}"] = v
            ch["s2_ndsi"] = (b["green"] - b["swir1"]) / (b["green"] + b["swir1"] + 1e-6) * ok
            ch["s2_ndvi"] = (b["nir"] - b["red"]) / (b["nir"] + b["red"] + 1e-6) * ok
            ch["s2_valid"] = ok
        else:
            for k in S2_BANDS + ["ndsi", "ndvi", "valid"]:
                ch[f"s2_{k}"] = np.zeros((T, CROP, CROP), "float32")

        # terrain
        for k in ("elevation", "slope", "curvature", "tpi"):
            ch[k] = np.nan_to_num(minmax(g[k][sl], k), nan=0.0)
        asp = np.deg2rad(g["aspect"][sl])
        ch["northness"], ch["eastness"] = np.nan_to_num(np.cos(asp)), np.nan_to_num(np.sin(asp))
        ch["fcf"] = np.nan_to_num(g["fcf"][sl], nan=0.0)
        return ch

    def _assemble(self, g, ch, cf, sl, y0, x0):
        cy0, cy1, cx0, cx1 = y0 // CF, (y0 + CROP - 1) // CF, x0 // CF, (x0 + CROP - 1) // CF
        win = torch.from_numpy(cf[:, :, cy0:cy1 + 3, cx0:cx1 + 3])
        up = F.interpolate(win, scale_factor=CF, mode="bilinear", align_corners=False)
        oy, ox = y0 % CF + CF, x0 % CF + CF
        up = up[:, :, oy:oy + CROP, ox:ox + CROP]  # (T, Cc, H, W)

        dowy = DOWY if NORM == "v1" else standardize(DOWY, "dowy")
        planes = []
        for name in CHANNELS:
            if name in COARSE_CH:
                planes.append(up[:, COARSE_CH.index(name)])
            elif name == "dowy":
                planes.append(torch.from_numpy(dowy)[:, None, None].expand(T, CROP, CROP))
            else:
                a = torch.from_numpy(np.ascontiguousarray(ch[name], dtype="float32"))
                planes.append(a if a.ndim == 3 else a.expand(T, CROP, CROP))
        x = torch.stack(planes, 1)

        # labels: every flight of the cube, placed on its step (flights sharing a step are averaged)
        aso = g["aso_sd"][(slice(None),) + sl]
        steps = g["flight_step"][:]
        ysum = np.zeros((T, CROP, CROP), "float32")
        cnt = np.zeros((T, CROP, CROP), "float32")
        for f, s in enumerate(steps):
            if 0 <= s < T:
                v = aso[f] != I16_NODATA
                ysum[s] += np.where(v, np.clip(aso[f] * 0.01 / SD_MAX, 0, 1), 0)
                cnt[s] += v
        y = torch.from_numpy(ysum / np.maximum(cnt, 1))
        return x, y, torch.from_numpy(cnt > 0)


def worker_init(worker_id):
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = np.random.default_rng([info.dataset.seed, worker_id, info.seed % (2 ** 31)])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-index", action="store_true")
    ap.add_argument("--stats", action="store_true")
    a = ap.parse_args()
    if a.build_index:
        build_index()
    if a.stats:
        compute_stats()
