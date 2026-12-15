#!/usr/bin/env python
"""Progress plot of the ConvLSTM versions of the two final models against the ConvGRU originals. All four are
trained on train+val with the same 120-epoch schedule and seed, and scored on the TEST cubes each epoch, so the
curves are directly comparable. Solid = with SNODAS (f3 / l2), dashed = without (n1 / l3); blue = GRU, orange = LSTM.
Writes chats/lstm_final_status.png.

  python lstm_final_status.py            # once
  python lstm_final_status.py --loop     # every 5 minutes until run_l2.sh has finished
"""
import json, subprocess, sys, time
from pathlib import Path

RUNS = Path("/mnt/storage/brencher/repos/deep-snow/data/temporal_v0/runs")
FIG = Path("/mnt/working/brencher/repos/deep-snow/chats/lstm_final_status.png")
GRU, LSTM = "#1f6fb5", "#c8501e"
SHOW = [("f3_trainval_widest", "GRU, with SNODAS (f3)", GRU, "-", 1.6),
        ("l2_trainval_widest_lstm", "LSTM, with SNODAS (l2)", LSTM, "-", 2.2),
        ("n1_trainval_widest_nosnodas", "GRU, no SNODAS (n1)", GRU, "--", 1.6),
        ("l3_trainval_widest_nosnodas_lstm", "LSTM, no SNODAS (l3)", LSTM, "--", 2.2)]


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 5.0))
    keys = (("val_rmse_m", 1), ("val_bias_m", 1), ("train_loss", 1e3))
    note = []
    for name, label, c, ls, lw in SHOW:
        p = RUNS / name / "history.jsonl"
        h = [json.loads(l) for l in open(p)] if p.exists() else []
        if not h:
            continue
        for a, (k, f) in zip(ax, keys):
            a.plot([e["epoch"] for e in h], [e[k] * f for e in h], color=c, ls=ls, lw=lw, label=label)
        b = min(h, key=lambda e: e["val_loss"])
        ax[0].plot(b["epoch"], b["val_rmse_m"], "o", color=c, ms=5)
        note.append(f"{label}: epoch {h[-1]['epoch']}, last {h[-1]['val_rmse_m']:.3f} m, best {b['val_rmse_m']:.3f} m (epoch {b['epoch']})")
    ax[0].set_ylim(0.39, 0.52); ax[0].set_ylabel("RMSE on the test cubes (m); dot = best epoch")
    ax[1].set_ylim(-0.14, 0.04); ax[1].axhline(0, color="k", lw=0.5); ax[1].set_ylabel("mean bias on the test cubes (m)")
    ax[2].set_ylabel("training loss x 1000"); ax[2].set_yscale("log")
    for a in ax:
        a.set_xlabel("epoch"); a.set_xlim(0, 120); a.grid(alpha=0.2)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    ax[0].legend(frameon=False, fontsize=9)
    fig.suptitle(f"Updated {time.strftime('%b %d %H:%M')}.  " + ";  ".join(note[:2]) + "\n" + ";  ".join(note[2:]), fontsize=9)
    fig.tight_layout(); fig.savefig(FIG, dpi=120)


if __name__ == "__main__":
    plot()
    while "--loop" in sys.argv and subprocess.run("pgrep -f 'run_l[2].sh'", shell=True, capture_output=True).stdout.strip():
        time.sleep(300); plot()
    plot()
