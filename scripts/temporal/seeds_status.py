#!/usr/bin/env python
"""Progress plot of the repeat seeds of the final configurations (run_seeds.sh) against the seed-0 runs. All are
trained on train+val with the same 120-epoch schedule and scored on the TEST cubes each epoch.
Blue = GRU with SNODAS (f3), orange = LSTM without SNODAS (l3); thin grey-toned reference: GRU without SNODAS (n1).
Solid = seed 0, dashed = seed 1, dotted = seed 2. Writes chats/seeds_status.png.

  python seeds_status.py
"""
import json, subprocess, sys, time
from pathlib import Path

RUNS = Path("/mnt/storage/brencher/repos/deep-snow/data/temporal_v0/runs")
FIG = Path("/mnt/working/brencher/repos/deep-snow/chats/seeds_status.png")
GRU, LSTM = "#1f6fb5", "#c8501e"
SHOW = [("f3_trainval_widest", "f3 (GRU, SNODAS), seed 0", GRU, "-", 1.6),
        ("f3_trainval_widest_s1", "f3, seed 1", GRU, "--", 2.2),
        ("f3_trainval_widest_s2", "f3, seed 2", GRU, ":", 2.2),
        ("l3_trainval_widest_nosnodas_lstm", "l3 (LSTM, no SNODAS), seed 0", LSTM, "-", 1.6),
        ("l3_trainval_widest_nosnodas_lstm_s1", "l3, seed 1", LSTM, "--", 2.2),
        ("n1_trainval_widest_nosnodas", "n1 (GRU, no SNODAS), seed 0", "#8a8a8a", "-", 1.2)]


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
    fig.suptitle(f"Updated {time.strftime('%b %d %H:%M')}.  " + "\n".join(";  ".join(note[k:k + 2]) for k in range(0, len(note), 2)), fontsize=9)
    fig.tight_layout(); fig.savefig(FIG, dpi=120)


if __name__ == "__main__":
    plot()
