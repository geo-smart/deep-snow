#!/usr/bin/env python
"""Status of the overnight queue (run_overnight_1124.sh): text summary and chats/overnight_status.png."""
import json
import subprocess
import sys
import time
from pathlib import Path

RUNS = Path("/mnt/storage/brencher/repos/deep-snow/data/temporal_v0/runs")
FIG = Path("/mnt/working/brencher/repos/deep-snow/chats/overnight_status.png")
QUEUE = [("r2_deep_drop8", 200, "w1 size, 8 inputs dropped, deep-snow sampling"),
         ("x1_widest", 200, "released widths (64-512), 8 inputs dropped"),
         ("f3_trainval_widest", 120, "x1 config on train+val, scored on TEST cubes"),
         ("n1_trainval_widest_nosnodas", 120, "f3 without SNODAS, weather inputs restored, scored on TEST cubes")]
REFS = [("w1_wider_snodas", "w1 (48-384 filters), best 0.328 m", "0.45"), ("c2_full_snodas", "c2 (32-256 filters), best 0.344 m", "0.75")]
PATIENCE = 20
# models shown in the test-score panel: run folder, label, colour (same colours as the curves)
SCORED = [("c2_full_snodas", "c2 (32-256)", "0.75"), ("w1_wider_snodas", "w1 (48-384)", "0.45"),
          ("r2_deep_drop8", "r2 (w1 + deep-snow sampling)", "#1f6fb5"), ("x1_widest", "x1 (64-512)", "#c8501e"),
          ("f3_trainval_widest", "f3, best epoch on test", "#3a8f5c"), ("f3_trainval_widest_last", "f3, last epoch", "#8fc9a5"),
          ("n1_trainval_widest_nosnodas", "n1 (no SNODAS), best epoch on test", "#7b52ab"), ("n1_trainval_widest_nosnodas_last", "n1 (no SNODAS), last epoch", "#b9a3d6")]


def test_rmse(name, who="temporal"):
    """Pooled RMSE on the shared test tile-flights, from the run's eval_lidar.log (None if not scored)."""
    p = RUNS / name / "eval_lidar.log"
    if not p.exists() or "all compared" not in p.read_text():
        return None
    for line in p.read_text().split("all compared")[1].splitlines()[1:3]:
        if line.split()[:1] == [who]:
            return float(line.split()[2])
    return None


def hist(name):
    p = RUNS / name / "history.jsonl"
    return [json.loads(l) for l in open(p)] if p.exists() else []


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 4, figsize=(21, 4.6), gridspec_kw={"width_ratios": [1, 1, 1, 1.05]})
    bars = [("released single model", test_rmse("c2_full_snodas", "released"), "0.88")]
    bars += [(label, test_rmse(name), c) for name, label, c in SCORED]
    bars = [b for b in bars if b[1] is not None]
    bx = ax[3]; ax = ax[:3]
    y = range(len(bars))[::-1]
    bx.hlines(list(y), 0.40, [b[1] for b in bars], color="0.85", lw=1)  # dots, not bars: the axis does not start at zero
    bx.scatter([b[1] for b in bars], list(y), s=90, color=[b[2] for b in bars], edgecolor="0.3", lw=0.6, zorder=3)
    for yi, (label, v, _) in zip(y, bars):
        bx.text(v + 0.005, yi, f"{v:.3f}", va="center", fontsize=9)
    bx.set_yticks(list(y)); bx.set_yticklabels([b[0] for b in bars], fontsize=9)
    bx.set_xlim(0.39, 0.49); bx.set_ylim(-0.6, len(bars) - 0.4); bx.grid(axis="x", alpha=0.2); bx.set_xlabel("test RMSE, 157 shared tile-flights (m)")
    bx.tick_params(axis="y", length=0)
    for sp in ("top", "right"):
        bx.spines[sp].set_visible(False)
    keys = (("val_rmse_m", 1), ("val_bias_m", 1), ("train_loss", 1e3))
    for name, label, c in REFS:
        h = hist(name)
        for a, (k, f) in zip(ax, keys):
            a.plot([e["epoch"] for e in h], [e[k] * f for e in h], color=c, lw=1.2, label=label)
    for (name, _, label), c in zip(QUEUE, ("#1f6fb5", "#c8501e", "#3a8f5c")):
        h = hist(name)
        if h:
            for a, (k, f) in zip(ax, keys):
                a.plot([e["epoch"] for e in h], [e[k] * f for e in h], color=c, lw=2, label=label)
            b = min(h, key=lambda e: e["val_loss"])
            ax[0].plot(b["epoch"], b["val_rmse_m"], "o", color=c, ms=5)
    ax[0].set_ylim(0.31, 0.50); ax[0].set_ylabel("RMSE on the scored cubes (m); dot = best epoch")
    ax[1].set_ylim(-0.10, 0.06); ax[1].axhline(0, color="k", lw=0.5); ax[1].set_ylabel("mean bias on the scored cubes (m)")
    ax[2].set_ylabel("training loss x 1000"); ax[2].set_yscale("log")
    for a in ax:
        a.set_xlabel("epoch"); a.set_xlim(0, 200); a.grid(alpha=0.2)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    ax[0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"Updated {time.strftime('%b %d %H:%M')}. f3 is scored on the TEST cubes each epoch, the others on validation, so its curves "
                 "are not comparable with theirs. r2's training loss is on deeper crops.", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG, dpi=120)


def main():
    if "--plot-only" in sys.argv:
        return plot()
    alive = subprocess.run("pgrep -f 'run_f[3]|run_n[1]'", shell=True, capture_output=True).stdout.strip() != b""
    training = subprocess.run("pgrep -af 'train_temporal.py --nam[e]' | head -n 1", shell=True, capture_output=True, text=True).stdout
    gpu = subprocess.run("nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader", shell=True, capture_output=True, text=True).stdout.strip()
    print(f"{time.strftime('%a %b %d %H:%M')}   queue {'RUNNING' if alive else 'NOT running'}   GPU: {gpu}")
    print("reference: w1_wider_snodas (starting model) best validation RMSE 0.328 m at epoch 112 of 120; c2_full_snodas 0.344 m")
    print(f"r2 stopped early (20 epochs without a new validation minimum); x1 was resumed on 11-27 with that rule off.")
    print("x1 was stopped by decision at epoch 160 (best epoch 149).")
    print("f3 and n1 are scored on the TEST cubes every epoch (not comparable with the validation numbers of the others).")
    d = RUNS / "x1_widest" / "DEEP_DECISION"
    print(f"x1 decision: {d.read_text().strip()}\n" if d.exists() else "x1 decision on deep-snow sampling: made when r2 finishes\n")
    remaining = 0.0
    for name, epochs, label in QUEUE:
        h = hist(name); log = (RUNS / name / "train.log").read_text() if (RUNS / name / "train.log").exists() else ""
        per = (sum(e["epoch_s"] for e in h[-5:]) / len(h[-5:]) + 15) if h else (600 if name.startswith(("x1", "f3")) else 340)
        if "FINISHED" in log:
            state = "finished" + (" (stopped early)" if "EARLY STOP" in log else "")
        elif "ABORT" in log:
            state = "ABORTED (non-finite loss)"
        elif f"--name {name} " in training:
            state = "training"; remaining += (epochs - len(h)) * per + 400
        elif (RUNS / name / "SKIP").exists():
            state = "skipped"
        else:
            state = "waiting" if alive else "not run"; remaining += ((epochs - len(h)) * per + 400) if alive else 0
        print(f"{name:15s} {label:46s} {state}")
        if h:
            b = min(h, key=lambda e: e["val_loss"]); e = h[-1]
            raw = next((x for x in reversed(h) if "raw_val_rmse_m" in x), None)
            print(f"    epoch {e['epoch']}/{epochs}   train loss {e['train_loss'] * 1e3:.2f}e-3   validation RMSE {e['val_rmse_m']:.3f} m, bias {e['val_bias_m']:+.3f} m"
                  f"   best so far {b['val_rmse_m']:.3f} m (epoch {b['epoch']}, {e['epoch'] - b['epoch']} epochs ago)")
            if raw:
                print(f"    un-averaged weights at epoch {raw['epoch']}: validation RMSE {raw['raw_val_rmse_m']:.3f} m")
        if state == "training":
            print(f"    this run should finish about {time.strftime('%a %H:%M', time.localtime(time.time() + (epochs - len(h)) * per + 400))}")
        for f, key in (("eval_lidar.log", "pixels with lidar depth >"),):
            p = RUNS / name / f
            if state.startswith(("finished", "skipped")) and p.exists() and key in p.read_text():
                t = p.read_text().split(key)[1].splitlines()[1:3]
                print("    test snow pixels:  " + "  |  ".join(x.strip() for x in t))
    if remaining:
        print(f"\nwhole queue should finish about {time.strftime('%a %H:%M', time.localtime(time.time() + remaining))}")
    print(f"figure: {FIG}")
    plot()


if __name__ == "__main__":
    main()
