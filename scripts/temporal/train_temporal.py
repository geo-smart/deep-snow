"""Train the causal spatio-temporal U-Net on temporal_v0 cubes.

Loss: MSE on depth / 12 m, only at steps and pixels with a lidar label (same units as the
single-date baseline's loss). Validation runs over every labelled 128 px grid crop of the val
cubes and also reports metres-space metrics and SNODAS scored on the same pixels.

Outputs go to <root>/runs/<name>/: train.log (stdout), history.jsonl, last.pt, best.pt.
Run detached, e.g.
  setsid nohup python -u train_temporal.py --name run01 > /dev/null 2>&1 &
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import temporal_dataset as td  # noqa: E402
from temporal_dataset import CHANNELS, ROOT, SCALE, SD_MAX, TemporalCubes, worker_init  # noqa: E402
from temporal_model import TERRAIN_DERIVATIVES, build_model  # noqa: E402


class Sums:
    """Running sums for RMSE, bias, MAE and R2 of prediction p against truth y (metres)."""

    def __init__(self):
        self.n = self.e = self.ae = self.e2 = self.y = self.y2 = 0.0

    def add(self, p, y):
        d = (p - y).double()
        y = y.double()
        self.n += d.numel(); self.e += d.sum().item(); self.ae += d.abs().sum().item()
        self.e2 += (d * d).sum().item(); self.y += y.sum().item(); self.y2 += (y * y).sum().item()

    def result(self, prefix):
        n = max(self.n, 1)
        var = self.y2 / n - (self.y / n) ** 2
        return {f"{prefix}rmse_m": (self.e2 / n) ** 0.5, f"{prefix}bias_m": self.e / n,
                f"{prefix}mae_m": self.ae / n, f"{prefix}r2": 1 - (self.e2 / n) / max(var, 1e-12)}


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    m_all, m_v4free, snodas = Sums(), Sums(), Sums()
    sd_ch = CHANNELS.index("snodas_sd")
    se = n = 0.0
    for b in loader:
        x, y, mask = b["x"].to(device), b["y"].to(device), b["mask"].to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(x)
        pred = pred.float()
        se += ((pred - y) ** 2)[mask].sum().item(); n += mask.sum().item()
        m_all.add(pred.clamp(0, 1)[mask] * SD_MAX, y[mask] * SD_MAX)
        snodas.add(td.snodas_depth_m(x[:, :, sd_ch][mask]), y[mask] * SD_MAX)
    out = {"val_loss": se / max(n, 1), "val_pixels": n}
    out.update(m_all.result("val_")); out.update(snodas.result("snodas_"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--samples-per-epoch", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--no-temporal", action="store_true", help="drop the GRUs: single-step ablation")
    ap.add_argument("--drop", default="", help="comma-separated input channels or groups to leave out: "
                    "snodas (depth, SWE), cum (water-year-to-date precipitation, snowfall, degree-days), or channel names")
    lv = ["none", "eng", "nat", "nateng"]
    ap.add_argument("--spatial", choices=lv, help="experiment-matrix level for spatial context; sets --pixel, --bank and "
                    "whether terrain derivatives are inputs")
    ap.add_argument("--temporal", choices=lv, help="experiment-matrix level for temporal context; sets --no-temporal and "
                    "whether running totals and SNODAS are inputs")
    ap.add_argument("--bank", action="store_true", help="add the fixed multi-scale window statistics (FilterBank) as inputs")
    ap.add_argument("--pixel", action="store_true", help="per-pixel model (1x1 convolutions): no spatial context, no memory")
    ap.add_argument("--increment", action="store_true", help="predict change in depth per step; depth = running total")
    ap.add_argument("--augment", action="store_true", help="random flips and 90-degree rotations of training crops; "
                    "also leaves the elevation-gradient outputs out of the filter bank")
    ap.add_argument("--ema", type=float, default=0.0, help="decay of a running average of the weights (e.g. 0.999); the averaged "
                    "model is the one validated and saved as best.pt. 0 turns it off")
    ap.add_argument("--sdd", action="store_true", help="add the snow disappearance date climatology (median and NMAD) as inputs")
    ap.add_argument("--norm", choices=["v1", "v2"], default="v1", help="input normalization scheme (temporal_dataset.NORM): "
                    "v1 fixed ranges; v2 physical units, square root for accumulated amounts, standardized")
    ap.add_argument("--widths", default="32,64,128,256", help="filters per U-Net level, finest first; a fifth entry adds a level")
    ap.add_argument("--train-split", default="train", help='training cubes; "train+val" folds the validation cubes in')
    ap.add_argument("--val-split", default="val", help="cubes scored after every epoch; the best epoch on them is saved as best.pt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--memory", choices=["gru", "lstm"], default="gru", help="recurrent cell that carries state between steps "
                    "(convolutional GRU or LSTM; see temporal_model.py)")
    ap.add_argument("--deep-frac", type=float, default=0.0, help="share of training crops centred on the deepest 10%% of "
                    "labelled 1 km cells (by mean lidar depth); needs index_<split>_depth.npz from compute_cell_depth.py")
    ap.add_argument("--patience", type=int, default=0, help="stop when the validation loss has not reached a new minimum "
                    "for this many epochs (0: run all epochs). The learning-rate schedule still spans --epochs.")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="tiny run to check the pipeline")
    a = ap.parse_args()

    drops = set(d for d in a.drop.split(",") if d)
    if a.spatial:
        a.pixel, a.bank = a.spatial in ("none", "eng"), a.spatial in ("eng", "nateng")
        if a.spatial in ("none", "nat"):
            drops.add("terrain")
    if a.temporal:
        a.no_temporal = a.temporal in ("none", "eng")
        if a.temporal in ("none", "nat"):
            drops |= {"snodas", "cum"}
    if not a.sdd:
        drops.add("sdd")
    a.drop = ",".join(sorted(drops))

    run = ROOT / "runs" / a.name
    run.mkdir(parents=True, exist_ok=True)
    logf = open(run / "train.log", "a")

    def log(msg):
        line = f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True); logf.write(line + "\n"); logf.flush()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    device = "cuda"
    torch.backends.cudnn.benchmark = True
    if a.smoke:
        a.epochs, a.samples_per_epoch = 1, 64

    td.NORM = a.norm
    train = TemporalCubes(a.train_split, "random", a.samples_per_epoch, seed=a.seed, augment=a.augment, deep_frac=a.deep_frac)
    val = TemporalCubes(a.val_split, "grid")
    if a.smoke:
        val.grid = val.grid[:32]
    kw = dict(num_workers=a.workers, pin_memory=True, persistent_workers=True, worker_init_fn=worker_init)
    train_loader = torch.utils.data.DataLoader(train, batch_size=a.batch, drop_last=True, **kw)
    val_loader = torch.utils.data.DataLoader(val, batch_size=a.batch, **kw)

    groups = {"snodas": ["snodas_sd", "snodas_swe"], "cum": ["cum_pdd", "cum_pr", "cum_sf"], "terrain": TERRAIN_DERIVATIVES,
              "sdd": td.SDD_CH}
    dropped = [c for d in a.drop.split(",") if d for c in groups.get(d, [d])]
    assert all(c in CHANNELS for c in dropped), dropped
    keep = [i for i, c in enumerate(CHANNELS) if c not in dropped] if dropped else None
    model = build_model(len(CHANNELS), vars(a), keep=keep).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    steps_per_epoch = len(train_loader)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * steps_per_epoch,
                                                pct_start=0.05, anneal_strategy="cos")
    ema = copy.deepcopy(model).requires_grad_(False) if a.ema > 0 else None
    n_updates = 0
    start, best = 0, float("inf")
    best_epoch = 0
    if a.resume and (run / "last.pt").exists():
        ck = torch.load(run / "last.pt", map_location=device)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        if ema is not None:
            ema.load_state_dict(ck["ema"]); n_updates = ck["n_updates"]
        start, best = ck["epoch"] + 1, ck["best"]
        hh = [json.loads(l) for l in open(run / "history.jsonl")]
        best_epoch = min(hh, key=lambda e: e["val_loss"])["epoch"]
        log(f"resumed from epoch {start}")
    log(f"args={vars(a)}")
    log(f"dropped inputs: {dropped or 'none'}")
    if a.deep_frac > 0:
        log(f"deep-snow sampling: {a.deep_frac:.0%} of crops from the {len(train.deep)} cells with mean lidar depth >= {train.deep_threshold:.2f} m")
    log(f"model {type(model).__name__}, memory={not a.no_temporal}, filter bank={a.bank}")
    log(f"{len(keep) if keep else len(CHANNELS)} channels, {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters, "
        f"{len(train.paths)} train cubes, {len(val)} val crops from {len(val.paths)} cubes")

    for epoch in range(start, a.epochs):
        model.train(); t0 = time.time(); losses = []
        for i, b in enumerate(train_loader):
            x, y, mask = (b[k].to(device, non_blocking=True) for k in ("x", "y", "mask"))
            if mask.sum() == 0:
                sched.step(); continue
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(x)
            loss = ((pred.float() - y) ** 2)[mask].mean()
            if not torch.isfinite(loss):
                log(f"ABORT: non-finite training loss at epoch {epoch + 1} batch {i}")
                sys.exit(2)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            if ema is not None:
                n_updates += 1
                d = min(a.ema, (1 + n_updates) / (10 + n_updates))  # shorter memory during the first updates
                with torch.no_grad():
                    for pe, pm in zip(ema.parameters(), model.parameters()):
                        pe.lerp_(pm, 1 - d)
            losses.append(loss.item())
            if i % 50 == 0:
                log(f"  epoch {epoch + 1}/{a.epochs} batch {i}/{steps_per_epoch} loss={loss.item():.5f}")
        t_train = time.time() - t0
        rec = {"epoch": epoch + 1, "train_loss": float(np.mean(losses)), "lr": sched.get_last_lr()[0],
               "train_s": round(t_train)}
        rec.update(evaluate(ema if ema is not None else model, val_loader, device))
        if ema is not None and ((epoch + 1) % 5 == 0 or epoch == 0):  # the un-averaged weights, as a check on the averaging
            raw = evaluate(model, val_loader, device)
            rec["raw_val_loss"], rec["raw_val_rmse_m"] = raw["val_loss"], raw["val_rmse_m"]
        rec["epoch_s"] = round(time.time() - t0)
        rec["gpu_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 1)
        log(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in rec.items()}))
        with open(run / "history.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        ck = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": epoch,
              "best": min(best, rec["val_loss"]), "args": vars(a), "channels": CHANNELS, "scale": SCALE, "keep": keep, "dropped": dropped}
        if ema is not None:
            ck["ema"], ck["n_updates"] = ema.state_dict(), n_updates
        torch.save(ck, run / "last.pt")
        if rec["val_loss"] < best:
            best, best_epoch = rec["val_loss"], epoch + 1
            if ema is not None:  # best.pt holds the averaged weights under "model", so scoring scripts need no change
                ck = {**ck, "model": ema.state_dict(), "raw_model": model.state_dict()}
                del ck["ema"]
            torch.save(ck, run / "best.pt")
        if a.patience and epoch + 1 - best_epoch >= a.patience:
            log(f"EARLY STOP at epoch {epoch + 1}: no new validation minimum since epoch {best_epoch}")
            break
    # final.pt: the last epoch, with no selection on the scored split (averaged weights under "model" when --ema is on)
    ck = torch.load(run / "last.pt", map_location="cpu")
    if "ema" in ck:
        ck["raw_model"], ck["model"] = ck["model"], ck.pop("ema")
    torch.save(ck, run / "final.pt")
    log(f"FINISHED best val_loss={best:.5f}")


if __name__ == "__main__":
    main()
