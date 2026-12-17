"""Datasets, models (paper's LSTM / BiLSTM / SBULSTM + proposed improvement) and training."""
import numpy as np, torch, torch.nn as nn, time
import sim

DEV = "cuda" if torch.cuda.is_available() else "cpu"

# ------------------------------------------------------------------ data
def _gen_one(ci, c, G, snr, nsym, seed, use_vtrm, pre, lh, K, ctx, clock_ppm, offset):
    rng = np.random.default_rng(seed)
    lab = rng.integers(0, 4, nsym)
    y, off, L, (pr, lead) = sim.simulate_frame(lab, G, c, snr + offset, rng)
    if clock_ppm:
        y = sim.clock_offset(y, clock_ppm, off)
    if use_vtrm:
        y, _ = sim.vtrm_frame(y, pr, lead, pre, lh, K)
    seg = y[off: off + nsym * L]
    y = y / (np.sqrt(np.mean(seg ** 2)) + 1e-12)                      # AGC per frame
    return sim.symbol_windows(y, off, L, nsym, ctx=ctx), lab, ci, snr

def gen_dataset(cirs, G, snrs, frames_per, nsym, rng, use_vtrm=False, pre=480, lh=480 + 2400, K=30,
                ctx=1, clock_ppm=0.0, snr_range=None, n_jobs=-1):
    """Simulate frames of `nsym` symbols through every CIR in `cirs`.
    snrs: paper-axis SNRs (physical full-band SNR = paper SNR + SNR_OFFSET).
    snr_range=(lo,hi): instead draw each frame's SNR uniformly (multi-SNR training).
    Returns X (n, (1+2ctx)*L) float32 windows, labels y, channel index, SNR."""
    from joblib import Parallel, delayed
    jobs = []
    for ci, c in enumerate(cirs):
        for s in snrs:
            for _ in range(frames_per):
                snr = float(rng.uniform(*snr_range)) if snr_range else float(s)
                jobs.append((ci, c, G, snr, nsym, int(rng.integers(1 << 31)), use_vtrm, pre, lh, K, ctx,
                             clock_ppm, SNR_OFFSET))
    res = Parallel(n_jobs=n_jobs, batch_size=8)(delayed(_gen_one)(*j) for j in jobs)
    X = np.concatenate([r[0] for r in res]); Y = np.concatenate([r[1] for r in res])
    C = np.concatenate([np.full(nsym, r[2]) for r in res]); S = np.concatenate([np.full(nsym, r[3]) for r in res])
    return X, Y, C, S

SNR_OFFSET = 0.0

# ------------------------------------------------------------------ paper models
class ChipSeq(nn.Module):
    """Input layer: the symbol's time-domain waveform as a sequence of chips (G steps x 24 samples)."""
    def __init__(self, L, ctx):
        super().__init__(); self.L, self.ctx = L, ctx
    def forward(self, x):
        x = x[:, self.ctx * self.L:(self.ctx + 1) * self.L]       # centre symbol only
        return x.reshape(x.shape[0], -1, sim.SPC)

class LSTMNet(nn.Module):           # Model 1
    def __init__(self, L, ctx=1, h=20):
        super().__init__(); self.inp = ChipSeq(L, ctx)
        self.rnn = nn.LSTM(sim.SPC, h, batch_first=True); self.fc = nn.Linear(h, 4)
    def forward(self, x):
        o, _ = self.rnn(self.inp(x)); return self.fc(o[:, -1])

class BiLSTMNet(nn.Module):         # Model 2
    def __init__(self, L, ctx=1, h=20):
        super().__init__(); self.inp = ChipSeq(L, ctx)
        self.rnn = nn.LSTM(sim.SPC, h, batch_first=True, bidirectional=True); self.fc = nn.Linear(2 * h, 4)
    def forward(self, x):
        o, _ = self.rnn(self.inp(x)); h = self.rnn.hidden_size
        return self.fc(torch.cat([o[:, -1, :h], o[:, 0, h:]], 1))   # y_t = psi(h_fwd_T, h_bwd_1)

class SBULSTMNet(nn.Module):        # Model 3: BiLSTM(20) -> LSTM(10)
    def __init__(self, L, ctx=1, h1=20, h2=10):
        super().__init__(); self.inp = ChipSeq(L, ctx)
        self.bi = nn.LSTM(sim.SPC, h1, batch_first=True, bidirectional=True)
        self.uni = nn.LSTM(2 * h1, h2, batch_first=True); self.fc = nn.Linear(h2, 4)
    def forward(self, x):
        o, _ = self.bi(self.inp(x)); o, _ = self.uni(o); return self.fc(o[:, -1])

# ------------------------------------------------------------------ proposed model
class CtxCNNBiLSTM(nn.Module):
    """Proposed receiver: context-aware learned-RAKE CNN-BiLSTM.
    (1) Front end: conv over one chip (24 samples), stride half a chip -> learned carrier/chip matched filters.
    (2) Correlator: conv whose kernel spans one whole symbol (2G half-chip steps) with `nc` filters ->
        learned code correlators, evaluated at every delay inside the [prev | cur | next] context window.
    (3) The correlator outputs for delays -pre_steps ... +2G steps (i.e. multipath fingers arriving up to one
        symbol late) form a short sequence; a BiLSTM combines the fingers (like RAKE combining) and also sees
        the neighbouring symbols' correlations, so it can cancel inter-symbol interference.
    (4) Attention pooling over delays -> FC -> 4 classes."""
    def __init__(self, L, ctx=1, ch=32, nc=64, h=32, pre_steps=8):
        super().__init__(); self.L, self.ctx = L, ctx
        self.S = 2 * (L // sim.SPC)                                   # half-chip steps per symbol
        self.pre = pre_steps if ctx else 0
        self.front = nn.Sequential(nn.Conv1d(1, ch, sim.SPC, stride=sim.SPC // 2, padding=sim.SPC // 2 - 1),
                                   nn.BatchNorm1d(ch), nn.ReLU())
        self.corr = nn.Sequential(nn.Conv1d(ch, nc, self.S), nn.BatchNorm1d(nc), nn.ReLU())
        self.rnn = nn.LSTM(nc, h, batch_first=True, bidirectional=True)
        self.att = nn.Linear(2 * h, 1)
        self.fc = nn.Sequential(nn.Linear(2 * h, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 4))
    def forward(self, x):
        z = self.front(x[:, None, :])[..., : (1 + 2 * self.ctx) * self.S]     # (B, ch, T)
        c = self.corr(z)                                                        # (B, nc, T - S + 1): delay axis
        s0 = self.ctx * self.S                                                  # delay 0 = current symbol start
        hi = s0 + self.S if self.ctx else 1
        seq = c[:, :, s0 - self.pre: hi].transpose(1, 2)                        # delays -pre .. +S
        o, _ = self.rnn(seq)
        w = torch.softmax(self.att(o), 1)
        return self.fc((w * o).sum(1))

MODELS = {"LSTM": LSTMNet, "BiLSTM": BiLSTMNet, "SBULSTM": SBULSTMNet, "Proposed": CtxCNNBiLSTM}

# ------------------------------------------------------------------ training
def train(model, X, y, epochs=30, bs=256, lr=3e-3, val_frac=0.1, seed=0, aug_shift=0, verbose=True):
    torch.manual_seed(seed)
    n = len(X); idx = np.random.default_rng(seed).permutation(n); nv = int(n * val_frac)
    vi, ti = idx[:nv], idx[nv:]
    Xt = torch.tensor(X); yt = torch.tensor(y, dtype=torch.long)
    model = model.to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * (len(ti) // bs + 1))
    lossf = nn.CrossEntropyLoss(); best = (1e9, None); t0 = time.time()
    for ep in range(epochs):
        model.train(); perm = np.random.permutation(ti)
        for b in range(0, len(perm), bs):
            j = perm[b:b + bs]; xb = Xt[j].to(DEV); yb = yt[j].to(DEV)
            if aug_shift:   # random timing jitter (sync error / clock drift robustness)
                k = int(np.random.randint(-aug_shift, aug_shift + 1)); xb = torch.roll(xb, k, 1)
            opt.zero_grad(); loss = lossf(model(xb), yb); loss.backward(); opt.step(); sched.step()
        vl, va = evaluate(model, X[vi], y[vi], return_loss=True)
        if vl < best[0]:
            best = (vl, {k: v.detach().clone() for k, v in model.state_dict().items()})
        if verbose and (ep % 5 == 4 or ep == epochs - 1):
            print(f"  ep {ep+1:3d}  val loss {vl:.4f}  val acc {va:.4f}  ({time.time()-t0:.0f}s)")
    model.load_state_dict(best[1])
    return model

@torch.no_grad()
def predict(model, X, bs=2048):
    model.eval(); out = []
    for b in range(0, len(X), bs):
        out.append(model(torch.tensor(X[b:b + bs]).to(DEV)).float().cpu())
    return torch.cat(out)

def evaluate(model, X, y, return_loss=False):
    lo = predict(model, X)
    acc = (lo.argmax(1).numpy() == y).mean()
    if return_loss:
        return nn.functional.cross_entropy(lo, torch.tensor(y, dtype=torch.long)).item(), acc
    return acc

def ber_by_snr(model, X, y, S):
    p = predict(model, X).argmax(1).numpy()
    return {float(s): sim.ber(y[S == s], p[S == s]) for s in np.unique(S)}


def kfold_cv(make_model, X, y, k=10, **kw):
    """Paper Sec. 2.4: K-fold CV estimate of generalisation error (mean val. error over folds)."""
    idx = np.random.default_rng(0).permutation(len(X)); folds = np.array_split(idx, k); errs = []
    for i in range(k):
        va = folds[i]; tr = np.concatenate([folds[j] for j in range(k) if j != i])
        m = train(make_model(), X[tr], y[tr], val_frac=0.05, verbose=False, **kw)
        errs.append(1 - evaluate(m, X[va], y[va]))
    return float(np.mean(errs)), errs


def kfold_cv(make_model, X, y, k=10, **kw):
    """Paper Sec. 2.4: K-fold CV estimate of generalisation error (mean val. error over folds)."""
    idx = np.random.default_rng(0).permutation(len(X)); folds = np.array_split(idx, k); errs = []
    for i in range(k):
        va = folds[i]; tr = np.concatenate([folds[j] for j in range(k) if j != i])
        m = train(make_model(), X[tr], y[tr], val_frac=0.05, verbose=False, **kw)
        errs.append(1 - evaluate(m, X[va], y[va]))
    return float(np.mean(errs)), errs
