#!/usr/bin/env python
"""XGBoost in place of the per-pixel network (PixelNet) of the experiment matrix, to check that the matrix's
conclusions do not depend on the per-pixel learner. Tree models are what much of the snow ML literature uses.

Each tree model gets exactly what the matching matrix cell got: the same input channels under the same (v1)
normalization, and for --spatial eng the same fixed window statistics (FilterBank) computed on the same 128 px
training crops. No memory: only temporal levels none and eng exist for a tree.
  --spatial none --temporal none   as m_snone_tnone (no context)
  --spatial eng  --temporal eng    as m_seng_teng (engineered spatial and temporal context, the usual way trees are used)

Training rows: --crops random training crops (drawn as for the networks, seed 0, no augmentation); from every
labelled step of a crop, --px labelled pixels at random. Validation rows: every validation grid crop, --px
pixels per labelled step; used for early stopping only. Target: lidar depth in metres, squared error.
Hyperparameters are common defaults, not tuned.

Writes runs/<name>/xgb.json, xgb_meta.json, train.log. Score with compare_released_vs_temporal.py --run <name>.
  python train_xgb.py --name x_snone_tnone --spatial none --temporal none
"""
import argparse, json, time
import numpy as np, torch
import temporal_dataset as td
from temporal_model import TERRAIN_DERIVATIVES
from tree_model import N_FULL, features, make_bank, xgb

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--spatial", choices=["none", "eng"], required=True)
ap.add_argument("--temporal", choices=["none", "eng"], required=True)
ap.add_argument("--crops", type=int, default=12000)
ap.add_argument("--px", type=int, default=600)
ap.add_argument("--rounds", type=int, default=4000)
ap.add_argument("--depth", type=int, default=8)
ap.add_argument("--eta", type=float, default=0.05)
a = ap.parse_args()
run = td.ROOT / "runs" / a.name; run.mkdir(parents=True, exist_ok=True)
logf = open(run / "train.log", "a")


def log(m):
    line = f"[{time.strftime('%m-%d %H:%M:%S')}] {m}"; print(line, flush=True); logf.write(line + "\n"); logf.flush()


td.NORM = "v1"
CH = td.CHANNELS
dropped = (TERRAIN_DERIVATIVES if a.spatial == "none" else []) + (["snodas_sd", "snodas_swe", "cum_pdd", "cum_pr", "cum_sf"] if a.temporal == "none" else [])
keep = [i for i, c in enumerate(CH[:N_FULL]) if c not in dropped] if dropped else None
meta = dict(keep=keep, bank=a.spatial == "eng", args=vars(a))
bank = make_bank(meta, "cuda")
names = [CH[i] for i in (keep if keep is not None else range(N_FULL))] + ([f"bank{i}" for i in range(bank.n_out)] if bank is not None else [])
log(f"args={vars(a)}"); log(f"{len(names)} features: {len(names) - (bank.n_out if bank is not None else 0)} channels + {bank.n_out if bank is not None else 0} window statistics")


def rows(split, mode, n, seed):
    ds = td.TemporalCubes(split, mode, n, seed=seed)
    dl = torch.utils.data.DataLoader(ds, batch_size=8, num_workers=12, worker_init_fn=td.worker_init)
    g = torch.Generator().manual_seed(seed)
    X, Y = [], []
    for batch in dl:
        x, y, mask = batch["x"], batch["y"], batch["mask"]
        b, t = torch.nonzero(mask.flatten(2).any(2), as_tuple=True)       # labelled (crop, step) pairs
        if len(b) == 0:
            continue
        f = features(x[b, t].cuda().float(), meta, bank).flatten(2)        # (n, F, H*W)
        for j in range(len(b)):
            idx = torch.nonzero(mask[b[j], t[j]].flatten(), as_tuple=True)[0]
            idx = idx[torch.randperm(len(idx), generator=g)[:a.px]]
            X.append(f[j][:, idx.cuda()].T.cpu().numpy()); Y.append(y[b[j], t[j]].flatten()[idx].numpy() * td.SD_MAX)
    return np.concatenate(X), np.concatenate(Y)


t0 = time.time()
Xtr, ytr = rows("train", "random", a.crops, 0); log(f"train rows {Xtr.shape}, mean depth {ytr.mean():.3f} m ({time.time() - t0:.0f} s)")
Xva, yva = rows("val", "grid", 0, 1); log(f"val rows {Xva.shape}, mean depth {yva.mean():.3f} m")
dtr = xgb.QuantileDMatrix(Xtr, ytr, feature_names=names, max_bin=256, nthread=32)
dva = xgb.QuantileDMatrix(Xva, yva, feature_names=names, ref=dtr, nthread=32)
params = dict(objective="reg:squarederror", tree_method="hist", max_depth=a.depth, eta=a.eta, subsample=0.8, colsample_bytree=0.8,
              min_child_weight=20, nthread=32, eval_metric="rmse", seed=0)


class Log(xgb.callback.TrainingCallback):
    def after_iteration(self, model, epoch, evals_log):
        if epoch % 100 == 0:
            log(f"  round {epoch}: train RMSE {evals_log['train']['rmse'][-1]:.4f}  val RMSE {evals_log['val']['rmse'][-1]:.4f} m")
        return False


bst = xgb.train(params, dtr, a.rounds, evals=[(dtr, "train"), (dva, "val")], early_stopping_rounds=100, verbose_eval=False, callbacks=[Log()])
meta.update(best_iteration=int(bst.best_iteration), val_rmse=float(bst.best_score), features=names, params=params)
bst.save_model(str(run / "xgb.json")); json.dump(meta, open(run / "xgb_meta.json", "w"))
gain = bst.get_score(importance_type="total_gain"); tot = sum(gain.values())
log("top features by share of total gain: " + ", ".join(f"{k} {v / tot:.1%}" for k, v in sorted(gain.items(), key=lambda kv: -kv[1])[:12]))
log(f"FINISHED best round {bst.best_iteration}, val RMSE {bst.best_score:.4f} m ({time.time() - t0:.0f} s)")
