"""Boosted-tree (XGBoost) stand-in for PixelNet in the experiment matrix: a per-pixel model with no learned
spatial context and no memory, given exactly the inputs of the matching matrix cell (same channels, same v1
normalization, same FilterBank outputs for the engineered-spatial level). See train_xgb.py.

XGBoost lives outside the conda environment (pip --target, no dependencies), in <root>/pylibs. Its build does
not see the GPU on this machine, so training and prediction run on the CPU.
"""
import json, sys
import numpy as np, torch
import temporal_dataset as td
sys.path.append(str(td.ROOT / "pylibs"))
import xgboost as xgb  # noqa: E402
from temporal_model import FilterBank  # noqa: E402

N_FULL = 35   # channels of the experiment-matrix models (before the snow disappearance date was added)


def features(x, meta, bank):
    """x: (N, C_full, H, W) normalized inputs of single steps -> (N, n_features, H, W), as PixelNet._inputs."""
    f = x[:, meta["keep"]] if meta["keep"] is not None else x[:, :N_FULL]
    return torch.cat([f, bank(x).to(f.dtype)], 1) if bank is not None else f


def make_bank(meta, device="cpu"):
    return FilterBank(td.CHANNELS, gradients=True, standardize=False).to(device) if meta["bank"] else None


class TreeModel:
    """Same call interface as the networks for compare_released_vs_temporal.py: (1, T, C, H, W) -> (1, T, H, W)
    depth / SD_MAX. Only the steps in .steps are predicted (others are zero), to save time."""

    def __init__(self, run):
        self.meta = json.load(open(run / "xgb_meta.json"))
        self.booster = xgb.Booster(); self.booster.load_model(str(run / "xgb.json"))
        self.booster.set_param({"nthread": 32})
        self.bank, self.steps = None, None

    def to(self, dev):
        self.dev = dev; self.bank = make_bank(self.meta, dev); return self

    def eval(self):
        return self

    def __call__(self, x):
        _, T, _, H, W = x.shape
        out = torch.zeros((1, T, H, W), dtype=torch.float32)
        for t in (range(T) if self.steps is None else sorted(self.steps)):
            f = features(x[0, t:t + 1].float(), self.meta, self.bank)[0]
            p = self.booster.inplace_predict(f.flatten(1).T.cpu().numpy(), iteration_range=(0, self.meta["best_iteration"] + 1))
            out[0, t] = torch.from_numpy(np.asarray(p, "float32").reshape(H, W)) / td.SD_MAX
        return out.to(x.device)
