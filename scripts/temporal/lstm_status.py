#!/usr/bin/env python
"""Progress plot of the ConvLSTM run (l1_widest_lstm) against the GRU reference trained on the same
training cubes (x1_widest; note its 200-epoch schedule, against 120 here). Both are scored on the
validation cubes each epoch, so the curves are comparable. Writes chats/lstm_status.png.

  python lstm_status.py            # once
  python lstm_status.py --loop     # every 5 minutes until run_l1.sh has finished
"""
import json, subprocess, sys, time
from pathlib import Path

RUNS = Path("/mnt/storage/brencher/repos/deep-snow/data/temporal_v0/runs")
FIG = Path("/mnt/working/brencher/repos/deep-snow/chats/lstm_status.png")
SHOW = [("x1_widest", "GRU, 200-epoch schedule (x1)", "0.55", 1.4), ("l0_widest_gru", "GRU, 120 epochs (l0)", "#1f6fb5", 2.0),
        ("l1_widest_lstm", "LSTM, 120 epochs (l1)", "#c8501e", 2.2)]


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    keys = (("val_rmse_m", 1), ("val_bias_m", 1), ("train_loss", 1e3))
    note = []
    for name, label, c, lw in SHOW:
        p = RUNS / name / "history.jsonl"
        h = [json.loads(l) for l in open(p)] if p.exists() else []
        if not h:
            continue
        for a, (k, f) in zip(ax, keys):
            a.plot([e["epoch"] for e in h], [e[k] * f for e in h], color=c, lw=lw, label=label)
        b = min(h, key=lambda e: e["val_loss"])
        ax[0].plot(b["epoch"], b["val_rmse_m"], "o", color=c, ms=5)
        note.append(f"{name}: epoch {h[-1]['epoch']}, best validation RMSE {b['val_rmse_m']:.3f} m (epoch {b['epoch']})")
    ax[0].set_ylim(0.32, 0.46); ax[0].set_ylabel("validation RMSE (m); dot = best epoch")
    ax[1].set_ylim(-0.10, 0.06); ax[1].axhline(0, color="k", lw=0.5); ax[1].set_ylabel("validation mean bias (m)")
    ax[2].set_ylabel("training loss x 1000"); ax[2].set_yscale("log")
    for a in ax:
        a.set_xlabel("epoch"); a.set_xlim(0, 200); a.grid(alpha=0.2)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    ax[0].legend(frameon=False, fontsize=9)
    fig.suptitle(f"Updated {time.strftime('%b %d %H:%M')}.  " + ";  ".join(note), fontsize=9)
    fig.tight_layout(); fig.savefig(FIG, dpi=120)


if __name__ == "__main__":
    plot()
    while "--loop" in sys.argv and subprocess.run("pgrep -f 'run_l[1].sh'", shell=True, capture_output=True).stdout.strip():
        time.sleep(300); plot()
    plot()
