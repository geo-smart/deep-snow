"""Lidar, scalar-baseline prediction and GAN prediction for one area of a test tile, in a square
2 x 2 layout (fourth cell: colour bar and each model's error in the window).

Models are those of the October 2026 single-date experiments (scripts/experiments/, results in
chats/05_results_gan.md): baseline = ResDepth with masked MSE
(weights/baseline_v4_ResDepth_prior_pred_sd_experiment_256epochs), GAN = same network trained with
an added adversarial term, first version (weights/gan_ResDepth_experiment_500epochs). Both are run
on the whole 640 px test tile as in scripts/experiments/evaluate_test_tiles.py.

Default window: the lake and cirque area of manuscript Fig. 3 (Tuolumne tile 53, 2022-04-29),
rows 465-534 and columns 474-546 of the test tile (= rows 464-533 of the temporal cube).

  python make_gan_triplet_figure.py
"""
import argparse, sys, tempfile
from pathlib import Path
import numpy as np, torch, xarray as xr, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path("/mnt/working/brencher/repos/deep-snow")
sys.path[:0] = [str(REPO), str(REPO / "scripts" / "experiments")]
import deep_snow.dataset, deep_snow.models  # noqa: E402
from train_common import INPUT_CHANNELS_BASE, SELECTED_CHANNELS_BASE  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--tile", default="ASO_50M_SD_Tuolumne_20220429_clean_tile53")
p.add_argument("--crop", default="465,534,474,546", help="y0,y1,x0,x1 in test-tile pixels")
p.add_argument("--vmax", type=float, default=3.0)
p.add_argument("--baseline", default=str(REPO / "weights/baseline_v4_ResDepth_prior_pred_sd_experiment_256epochs"))
p.add_argument("--gan", default=str(REPO / "weights/gan_ResDepth_experiment_500epochs"))
p.add_argument("--out", default=str(REPO / "chats/agu_figures"))
a = p.parse_args()

raw = xr.open_dataset(REPO / "data" / "test_tiles" / f"{a.tile}.nc")
cropped = raw.isel(x=slice(0, 640), y=slice(0, 640)).load(); raw.close()
valid = (cropped["aso_gap_map"] + cropped["rtc_gap_map"] + cropped["s2_gap_map"]).values == 0
with tempfile.TemporaryDirectory() as tmp:
    fp = Path(tmp) / f"{a.tile}.nc"; cropped.to_netcdf(fp)       # the dataset reads the date from the file name
    ds = deep_snow.dataset.Datasetv2([str(fp)], SELECTED_CHANNELS_BASE, norm=True, augment=False, cache_data=False)
    data = {k: t[None] for k, t in zip(SELECTED_CHANNELS_BASE, ds[0])}
inputs = torch.cat([data[c] for c in INPUT_CHANNELS_BASE], dim=1).cuda()
norm = deep_snow.dataset.norm_dict["aso_sd"]
lidar = deep_snow.dataset.undo_norm(data["aso_sd"], norm).squeeze().numpy()
preds = {}
for name, w in (("baseline", a.baseline), ("gan", a.gan)):
    m = deep_snow.models.ResDepth(n_input_channels=len(INPUT_CHANNELS_BASE), depth=5).cuda()
    m.load_state_dict(torch.load(w, weights_only=True)); m.eval()
    with torch.no_grad():
        preds[name] = np.clip(deep_snow.dataset.undo_norm(m(inputs), norm).cpu().squeeze().numpy(), 0, None)

y0, y1, x0, x1 = (int(v) for v in a.crop.split(","))
sl = (slice(y0, y1), slice(x0, x1))
v = valid[sl]; L = np.where(v, lidar[sl], np.nan)
P = {k: np.where(v, q[sl], np.nan) for k, q in preds.items()}
snow = v & (lidar[sl] > 0)
tex = lambda z: float(np.nanmean(np.abs(np.diff(z, axis=1)))) / 2 + float(np.nanmean(np.abs(np.diff(z, axis=0)))) / 2
stats = {}
for k, q in P.items():
    e = (q - L)[snow]
    stats[k] = dict(mae=float(np.abs(e).mean()), rmse=float(np.sqrt((e ** 2).mean())), bias=float(e.mean()), texture=tex(q) / tex(L))
    print(k, {s: round(x, 3) for s, x in stats[k].items()})
tv = valid & (lidar > 0)
for k, q in preds.items():
    print("whole tile", k, "MAE %.3f" % np.abs(q - lidar)[tv].mean())

FS, FSS = 17, 14
cm = plt.get_cmap("Blues").copy(); cm.set_bad("#d9d9d9")
H, W = L.shape
fig, axes = plt.subplots(2, 2, figsize=(9.6, 9.6 * H / W + 0.5))
panels = [(axes[0, 0], L, "Airborne lidar"), (axes[1, 0], P["baseline"], "Baseline prediction"), (axes[1, 1], P["gan"], "GAN prediction")]
for ax, im, lab in panels:
    h = ax.imshow(im, cmap=cm, vmin=0, vmax=a.vmax, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title(lab, fontsize=FS, loc="left", pad=6)
    for sp in ax.spines.values():
        sp.set_color("#888888")
ax = axes[0, 0]
bx0, by = 0.05 * W, 0.955 * H
ax.plot([bx0, bx0 + 10], [by, by], color="#1a1a1a", lw=4, solid_capstyle="butt")
ax.text(bx0 + 5, by - 0.022 * H, "500 m", ha="center", va="bottom", fontsize=FSS, color="#1a1a1a",
        bbox=dict(facecolor="white", alpha=0.7, edgecolor="none", pad=1.5))
ax = axes[0, 1]; ax.axis("off")
fig.tight_layout(w_pad=1.2, h_pad=1.6)
q = ax.get_position()
cax = fig.add_axes([q.x0 + 0.02, q.y0 + q.height * 0.70, q.width - 0.06, q.height * 0.07])
cb = fig.colorbar(h, cax=cax, orientation="horizontal", extend="max"); cb.set_label("Snow depth (m)", fontsize=FS); cb.ax.tick_params(labelsize=FSS)
ax.text(0.04, 0.34, "Mean absolute error", transform=ax.transAxes, fontsize=FS, va="bottom", color="#1a1a1a")
ax.text(0.04, 0.20, f"Baseline: {stats['baseline']['mae']:.2f} m", transform=ax.transAxes, fontsize=FS, va="bottom", color="#1a1a1a")
ax.text(0.04, 0.06, f"GAN: {stats['gan']['mae']:.2f} m", transform=ax.transAxes, fontsize=FS, va="bottom", color="#1a1a1a")
name = f"gan_triplet_{a.tile.replace('ASO_50M_SD_', '').replace('_clean', '')}"
for ext in ("png", "pdf"):
    fig.savefig(f"{a.out}/{name}.{ext}", dpi=300, bbox_inches="tight")
print("wrote", f"{a.out}/{name}.png")
