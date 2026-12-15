"""Test RMSE of every temporal model trained and scored in November 2026, in the order they were
trained, with the best so far as a step line and the released single model as a reference line.

All scores are on the earlier 77 shared test tile-flights (the only set every run was scored on):
runs/<run>/eval_lidar_77.log where a run was later rescored on the wider set, otherwise
eval_lidar.log. RMSE over all compared pixels. Order = modification time of history.jsonl.
Left out: runs stopped by decision before finishing (d1, f1, the unfinished third seed), and the
best-on-test f3 model (same training run as the last-epoch f3 model, which is shown).
The f3 model was trained on train + validation with its configuration chosen on test.

  python make_runs_ceiling_figure.py [--metric nmad]
"""
import argparse, re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("--metric", default="rmse", choices=["rmse", "nmad"])
a = p.parse_args()
R = Path("/mnt/storage/brencher/repos/deep-snow/data/temporal_v0/runs")
OUT = "/mnt/working/brencher/repos/deep-snow/chats/agu_figures/"
SKIP = {"d1_deeper_snodas", "f1_trainval_snodas", "m_snateng_tnateng_s2", "f3_trainval_widest"}

runs = []
for d in R.iterdir():
    h = d / "history.jsonl"
    f = d / "eval_lidar_77.log" if (d / "eval_lidar_77.log").exists() else d / "eval_lidar.log"
    if d.name in SKIP or not h.exists() or not f.exists():
        continue
    t = f.read_text()
    assert "77 tile-flights compared" in t, d.name
    blk = t.split("all compared")[1].splitlines()
    rel, new = float(blk[1].split()[2]), float(blk[2].split()[2])
    rb = t.split("depth >= 0.01 m")[1].splitlines()
    rel_n, new_n = float(rb[1].split()[4]), float(rb[2].split()[4])
    runs.append((h.stat().st_mtime, d.name, new if a.metric == "rmse" else new_n, rel if a.metric == "rmse" else rel_n))
runs.sort()
vals = [v for _, _, v, _ in runs]; released = runs[0][3]
best = [min(vals[:i + 1]) for i in range(len(vals))]
for i, (_, n, v, _) in enumerate(runs):
    print(f"{i + 1:2d} {n:32s} {v:.3f}  best so far {best[i]:.3f}")
print("released", released, "| runs", len(runs))

FS, FSS = 17, 14
BLUE, GREY, INK = "#2a6fb8", "#8a8a8a", "#1a1a1a"
x = list(range(1, len(vals) + 1))
fig, ax = plt.subplots(figsize=(11, 5.6))
ax.axhline(released, color=INK, lw=1.4, ls=(0, (5, 3)), zorder=1)
ax.text(len(vals) + 0.6, released + 0.006, "Released model", ha="right", va="bottom", fontsize=FSS, color=INK)
ax.scatter(x, vals, s=64, color=GREY, alpha=0.75, edgecolor="white", lw=1, zorder=2)
ax.step(x, best, where="post", color=BLUE, lw=2.6, zorder=3)
ax.text(len(vals) + 0.6, best[-1] - 0.008, "Best so far", ha="right", va="top", fontsize=FSS, color=BLUE)
ax.set_xlim(0.2, len(vals) + 0.8)
ax.set_xlabel(f"Models trained, in order ({len(vals)})", fontsize=FS)
ax.set_ylabel("Test RMSE (m)" if a.metric == "rmse" else "Test NMAD (m)", fontsize=FS)
ax.set_xticks([]); ax.tick_params(axis="y", labelsize=FSS)
ax.grid(axis="y", alpha=0.25); ax.set_axisbelow(True)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
fig.tight_layout()
name = "runs_ceiling" + ("" if a.metric == "rmse" else "_nmad")
for ext in ("png", "pdf"):
    fig.savefig(OUT + f"{name}.{ext}", dpi=300, bbox_inches="tight")
print("wrote", OUT + name + ".png")
