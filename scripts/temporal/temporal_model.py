"""Models for the temporal_v0 experiments. Every model maps (B, T, C, H, W) inputs to (B, T, H, W)
depth and is always fed the full channel stack; it selects its own inputs (`keep`), so training
and evaluation code is the same for all of them.

Two design axes, four levels each (see docs/decisions/experiment-matrix.md):

  spatial context    none        PixelNet, no terrain derivatives
                     engineered  PixelNet + terrain derivatives + FilterBank (fixed window statistics)
                     natural     TemporalUNet (CNN), no terrain derivatives
                     both        TemporalUNet + terrain derivatives + FilterBank
  temporal context   none        current step only: no running totals, no SNODAS, no memory
                     engineered  running totals + SNODAS as inputs
                     natural     memory (GRU) across steps, no totals, no SNODAS
                     both        memory + totals + SNODAS

Memory is causal everywhere: the output at step k depends only on steps <= k.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

TERRAIN_DERIVATIVES = ["slope", "northness", "eastness", "curvature", "tpi"]


def block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.ReLU(inplace=True),
    )


class ConvGRU(nn.Module):
    """Convolutional GRU run forward over the steps. kernel=1 makes it a per-pixel GRU."""

    def __init__(self, ch, kernel=3):
        super().__init__()
        self.gates = nn.Conv2d(2 * ch, 2 * ch, kernel, padding=kernel // 2)
        self.cand = nn.Conv2d(2 * ch, ch, kernel, padding=kernel // 2)

    def forward(self, x):  # (B, T, C, H, W) -> same shape, hidden state after each step
        h = torch.zeros_like(x[:, 0])
        out = []
        for t in range(x.shape[1]):
            xt = x[:, t]
            z, r = torch.sigmoid(self.gates(torch.cat([xt, h], 1))).chunk(2, 1)
            n = torch.tanh(self.cand(torch.cat([xt, r * h], 1)))
            h = (1 - z) * h + z * n
            out.append(h)
        return torch.stack(out, 1)


class ConvLSTM(nn.Module):
    """Convolutional LSTM run forward over the steps; drop-in alternative to ConvGRU (same input and
    output shapes; the output is the hidden state h after each step). Unlike the GRU's state, which
    is a bounded blend of old and new, the cell state c is updated additively (c = f * c + i * g)
    and is unbounded, so it can act as a running total. The forget-gate bias starts at 1
    (remember by default). kernel=1 makes it a per-pixel LSTM."""

    def __init__(self, ch, kernel=3):
        super().__init__()
        self.ch = ch
        self.gates = nn.Conv2d(2 * ch, 4 * ch, kernel, padding=kernel // 2)   # input, forget, output, candidate
        with torch.no_grad():
            self.gates.bias[ch:2 * ch].fill_(1.0)

    def forward(self, x):  # (B, T, C, H, W) -> same shape
        h = torch.zeros_like(x[:, 0]); c = torch.zeros_like(h)
        out = []
        for t in range(x.shape[1]):
            i, f, o, g = self.gates(torch.cat([x[:, t], h], 1)).chunk(4, 1)
            c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
            h = torch.sigmoid(o) * torch.tanh(c)
            out.append(h)
        return torch.stack(out, 1)


MEMORY = {"gru": ConvGRU, "lstm": ConvLSTM}


class FilterBank(nn.Module):
    """Engineered neighbourhood features: fixed (not learned) window statistics of selected inputs.

    For each base channel and each window (150 m, 450 m, 1 km, 2 km at 50 m pixels): mean and
    standard deviation. For elevation also: elevation minus window mean (TPI at that scale) and the
    east-west and north-south gradients of the window-mean elevation (a simple exposure measure).
    Windows are truncated at the edge of the array the model is given, as a CNN's context is.
    """
    BASE = ["elevation", "slope", "northness", "eastness", "fcf", "s2_blue", "s2_swir1", "s2_ndsi",
            "s2_valid", "s1_vv", "s1_vh", "s1_valid"]
    SCALES = (3, 9, 21, 41)

    def __init__(self, channels, gradients=True, standardize=False):
        super().__init__()
        self.register_buffer("idx", torch.as_tensor([channels.index(c) for c in self.BASE], dtype=torch.long))
        # gradients=False leaves out the two elevation-gradient outputs per window. They are computed
        # from the image, so under flip/rotation augmentation their sign no longer means east or north.
        self.gradients = gradients
        self.n_out = len(self.BASE) * len(self.SCALES) * 2 + len(self.SCALES) * (3 if gradients else 1)
        # standardize=True (normalization scheme v2): every output is standardized with its training
        # mean and standard deviation; outputs that are constant in training are set to zero.
        self.standardize = standardize
        if standardize:
            from temporal_dataset import norm_stats
            st = norm_stats()["bank"]
            per = len(self.BASE) * 2 + 3                       # statistics are stored for all outputs, per window
            sel = [i for i in range(per * len(self.SCALES)) if gradients or i % per < per - 2]
            mu, sd = torch.tensor(st["mean"])[sel], torch.tensor(st["sd"])[sel]
            inv = torch.where(sd > 1e-6, 1 / sd.clamp_min(1e-6), torch.zeros_like(sd))
            # window statistics of the validity masks are left as they are, like the masks themselves
            nb = len(self.BASE)
            is_mask = torch.tensor([i % per < 2 * nb and self.BASE[(i % per) % nb].endswith("_valid") for i in sel])
            mu, inv = torch.where(is_mask, torch.zeros_like(mu), mu), torch.where(is_mask, torch.ones_like(inv), inv)
            self.register_buffer("mu", mu.view(1, -1, 1, 1).float())
            self.register_buffer("inv", inv.view(1, -1, 1, 1).float())

    @torch.no_grad()
    def forward(self, f):  # (N, C_full, H, W) -> (N, n_out, H, W)
        b = f[:, self.idx].float()
        out = []
        for k in self.SCALES:
            mean = F.avg_pool2d(b, k, 1, k // 2, count_include_pad=False)
            var = F.avg_pool2d(b * b, k, 1, k // 2, count_include_pad=False) - mean * mean
            std = var.clamp_min(0).add(1e-8).sqrt()
            std[:, 0] *= 20  # elevation is normalized over a 4.5 km range: bring its local statistics to order 1
            me = mean[:, :1]
            out += [mean, std, (b[:, :1] - me) * 20]
            if self.gradients:
                pad = F.pad(me, (1, 1, 1, 1), mode="replicate")
                out += [(pad[:, :, 1:-1, 2:] - pad[:, :, 1:-1, :-2]) * 25, (pad[:, :, 2:, 1:-1] - pad[:, :, :-2, 1:-1]) * 25]
        out = torch.cat(out, 1)
        return (out - self.mu) * self.inv if self.standardize else out


class _Inputs(nn.Module):
    """Shared input handling: channel selection and the optional filter bank."""

    def _setup_inputs(self, n_channels, keep, bank):
        if keep is not None:
            self.register_buffer("keep", torch.as_tensor(list(keep), dtype=torch.long))
        else:
            self.keep = None
        self.bank = bank
        self.n_full = n_channels  # channels the model was built for; later-added channels are ignored
        return (len(keep) if keep is not None else n_channels) + (bank.n_out if bank is not None else 0)

    def _inputs(self, f):  # f: (N, C_full, H, W)
        x = f[:, self.keep] if self.keep is not None else f[:, :self.n_full]
        if self.bank is not None:
            x = torch.cat([x, self.bank(f).to(x.dtype)], 1)
        return x


class TemporalUNet(_Inputs):
    """U-Net applied to every step with shared weights (four levels by default; one level per entry
    of widths). With temporal=True, convolutional GRUs carry state forward at up to three levels
    below full resolution (100, 200 and 400 m); deeper levels have no memory of their own. increment=True makes the network predict
    the change in depth per step, the output being the running total from zero, clipped at zero."""

    def __init__(self, in_ch, widths=(32, 64, 128, 256), temporal=True, increment=False, keep=None, bank=None, memory="gru"):
        super().__init__()
        self.increment = increment
        in_ch = self._setup_inputs(in_ch, keep, bank)
        w = widths
        self.enc = nn.ModuleList([block(in_ch, w[0])] + [block(w[i - 1], w[i]) for i in range(1, len(w))])
        self.gru = nn.ModuleList([MEMORY[memory](c) for c in w[1:4]]) if temporal else None   # named gru for old checkpoints; may hold LSTMs
        self.dec = nn.ModuleList([block(w[i] + w[i + 1], w[i]) for i in range(len(w) - 1)])
        self.head = nn.Conv2d(w[0], 1, 1)
        if increment:
            # start near "no change": summing 22 untrained outputs otherwise gives a huge initial loss.
            # The small positive bias keeps the running total off the zero clip.
            with torch.no_grad():
                self.head.weight.mul_(0.1)
                self.head.bias.fill_(0.005)

    def forward(self, x):
        B, T = x.shape[:2]
        f = self._inputs(x.flatten(0, 1))
        feats = []
        for i, enc in enumerate(self.enc):
            f = enc(f if i == 0 else F.max_pool2d(f, 2))
            if 0 < i <= 3 and self.gru is not None:
                ft = f.unflatten(0, (B, T))
                f = (ft + self.gru[i - 1](ft)).flatten(0, 1)
            feats.append(f)
        d = feats[-1]
        for i in range(len(feats) - 2, -1, -1):
            d = F.interpolate(d, scale_factor=2, mode="bilinear", align_corners=False)
            d = self.dec[i](torch.cat([d, feats[i]], 1))
        out = self.head(d).squeeze(1).unflatten(0, (B, T))
        if not self.increment:
            return out
        depth, steps = torch.zeros_like(out[:, 0]), []
        for t in range(T):
            # hard clip at zero in the forward pass, identity in the backward pass (straight-through);
            # with a plain clip the model collapsed to "no snow" everywhere and could not recover
            total = depth + out[:, t]
            depth = total + (F.relu(total) - total).detach()
            steps.append(depth)
        return torch.stack(steps, 1)


class PixelNet(_Inputs):
    """No learned spatial context: every pixel is predicted from its own input values (1 x 1
    convolutions, i.e. the same small network at every pixel). With temporal=True a per-pixel GRU
    carries state forward through the steps, so a pixel remembers only its own history.
    Coarse inputs (SNODAS, weather, MODIS) are upsampled 1 km fields, so a pixel still sees context
    coarser than about 1 km."""

    def __init__(self, in_ch, width=160, temporal=False, keep=None, bank=None, memory="gru"):
        super().__init__()
        in_ch = self._setup_inputs(in_ch, keep, bank)

        def mlp(cin):
            return nn.Sequential(nn.Conv2d(cin, width, 1), nn.ReLU(inplace=True), nn.Conv2d(width, width, 1), nn.ReLU(inplace=True))

        self.pre, self.post = mlp(in_ch), mlp(width)
        self.gru = MEMORY[memory](width, kernel=1) if temporal else None
        self.head = nn.Conv2d(width, 1, 1)

    def forward(self, x):
        B, T = x.shape[:2]
        f = self.pre(self._inputs(x.flatten(0, 1)))
        if self.gru is not None:
            ft = f.unflatten(0, (B, T))
            f = (ft + self.gru(ft)).flatten(0, 1)
        return self.head(self.post(f)).squeeze(1).unflatten(0, (B, T))


def build_model(n_channels, args, keep=None):
    """Model for a training-args dict (as stored in checkpoints under "args")."""
    bank = None
    if args.get("bank", False):
        from temporal_dataset import CHANNELS
        bank = FilterBank(CHANNELS, gradients=not args.get("augment", False), standardize=args.get("norm", "v1") == "v2")
    temporal = not args["no_temporal"]
    memory = args.get("memory") or "gru"   # checkpoints from before 2026-12-01 have no entry: GRU
    if args.get("pixel", False):
        return PixelNet(n_channels, temporal=temporal, keep=keep, bank=bank, memory=memory)
    widths = tuple(int(v) for v in str(args.get("widths") or "32,64,128,256").split(","))
    return TemporalUNet(n_channels, widths=widths, temporal=temporal, increment=args.get("increment", False), keep=keep, bank=bank, memory=memory)
