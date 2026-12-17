"""Core simulation for Qiao et al. 2022 (Applied Acoustics 192:108742) reimplementation.
M-ary SS transmitter, BELLHOP channels, conventional correlation receiver, OMP + VTRM."""
import os, subprocess, numpy as np

FS = 48000          # sampling rate (Table 3)
FC = 6000           # carrier (Table 3)
TC = 0.5e-3         # chip duration (Table 3)
SPC = int(round(FS * TC))   # samples per chip = 24

# ---------------------------------------------------------------- m-sequences
def mseq(taps, n):
    """Fibonacci LFSR m-sequence (+/-1) of length 2^n-1. taps: feedback exponents incl. n."""
    reg = [1] * n
    out = []
    for _ in range(2 ** n - 1):
        out.append(reg[-1])
        fb = 0
        for t in taps:
            fb ^= reg[t - 1]
        reg = [fb] + reg[:-1]
    return 1 - 2 * np.array(out, dtype=float)

# preferred pairs (good auto/cross correlation) -> "two n-bit shift registers"
PAIRS = {31: ([5, 3], [5, 4, 3, 2]), 63: ([6, 5], [6, 1])}

def codes(G):
    n = int(np.log2(G + 1))
    a, b = PAIRS[G]
    return np.stack([mseq(a, n), mseq(b, n)])

def chip_pulse(alpha=0.5):
    from scipy.signal.windows import tukey
    return tukey(SPC, alpha)

def baseband_codes(G):
    """c_k(t): chip sequences shaped by a Tukey window, shape (2, G*SPC)."""
    c = codes(G)
    w = chip_pulse()
    return (c[:, :, None] * w[None, None, :]).reshape(2, -1)

# ---------------------------------------------------------------- transmitter
def modulate(labels, G, t0=0):
    """labels in {0..3}: bit a2 = label//2 selects code, bit a1 = label%2 sets sign.
    Returns passband signal (continuous carrier)."""
    cb = baseband_codes(G)
    L = cb.shape[1]
    a1 = 2 * (labels % 2) - 1.0
    a2 = labels // 2
    bb = (a1[:, None] * cb[a2]).reshape(-1)
    t = (np.arange(bb.size) + t0) / FS
    return bb * np.cos(2 * np.pi * FC * t), L

def bits_from_labels(lab):
    return np.stack([lab % 2, lab // 2], 1)

def ber(true_lab, pred_lab):
    return np.mean(bits_from_labels(true_lab) != bits_from_labels(pred_lab))

# ---------------------------------------------------------------- BELLHOP
SSP_SCS = [(0, 1540.0), (20, 1539.5), (30, 1536.0), (50, 1530.0), (70, 1527.0), (90, 1526.0)]

def write_env(path, sd, rd, rkm, depth=90.0, ssp=SSP_SCS, bottom=(1550.0, 1.5, 0.8)):
    f = lambda v: " ".join(f"{x:.3f}" for x in v) + " /"
    with open(path + ".env", "w") as fh:
        fh.write("'UWA'\n6000.0\n1\n'SVWT'\n")
        fh.write(f"0 0.0 {depth:.1f}\n")
        for z, c in ssp:
            fh.write(f"{z:.1f} {c:.2f} /\n")
        fh.write("'A' 0.0\n")
        fh.write(f"{depth:.1f} {bottom[0]:.1f} 0.0 {bottom[1]:.2f} {bottom[2]:.2f} 0.0 /\n")
        fh.write(f"{len(sd)}\n{f(sd)}\n{len(rd)}\n{f(rd)}\n{len(rkm)}\n{f(rkm)}\n")
        fh.write("'A'\n0\n-50.0 50.0 /\n")
        fh.write(f"0.0 {depth + 5:.1f} {max(rkm) + 0.2:.2f}\n")

def read_arr(path, ns, nr, nrr):
    tok = open(path + ".arr").read().split()
    i = 0
    def nxt():
        nonlocal i
        v = tok[i]; i += 1; return v
    nxt()            # '2D'
    nxt()            # freq
    for n in (ns, nr, nrr):
        k = int(nxt()); i += k
    out = {}
    for s in range(ns):
        nxt()        # max narr
        for r in range(nr):
            for q in range(nrr):
                na = int(nxt())
                arr = []
                for _ in range(na):
                    v = [float(nxt().replace("D", "E")) for _ in range(8)]
                    arr.append(v[:3])     # amp, phase(deg), delay
                out[(s, r, q)] = np.array(arr).reshape(-1, 3)
    return out

def run_bellhop(exe, workdir, sd, rd, rkm, name="grid", **kw):
    os.makedirs(workdir, exist_ok=True)
    p = os.path.join(workdir, name)
    write_env(p, sd, rd, rkm, **kw)
    subprocess.run([exe, p], check=True, stdout=subprocess.DEVNULL)
    arr = read_arr(p, len(sd), len(rd), len(rkm))
    chans = []
    for (s, r, q), a in arr.items():
        if len(a) == 0:
            continue
        chans.append(dict(sd=sd[s], rd=rd[r], r=rkm[q], amp=a[:, 0], ph=np.deg2rad(a[:, 1]), tau=a[:, 2]))
    return chans

# ---------------------------------------------------------------- channel application
def make_cir(ch, max_spread=0.05, rel_floor=1e-3, sync_thr=0.07):
    """Receiver synchronises (symbol timing + carrier phase) on the FIRST arrival whose amplitude
    exceeds sync_thr x strongest arrival -- the 'main path' s0 of Eq. (2). Delays are referenced to it.
    Arrivals within max_spread s and above rel_floor of the strongest are kept; unit energy."""
    amp, ph, tau = ch["amp"], ch["ph"], ch["tau"]
    cand = np.where(amp >= sync_thr * amp.max())[0]
    k = cand[np.argmin(tau[cand])]
    tau = tau - tau[k]
    keep = (amp > rel_floor * amp.max()) & (np.abs(tau) < max_spread)
    keep[k] = True
    p0 = ph[k]
    amp, ph, tau = amp[keep], ph[keep] - p0, tau[keep]
    amp = amp / np.sqrt(np.sum(amp ** 2))
    return dict(amp=amp, ph=ph, tau=tau)

def apply_channel(x, cir, pre=None, extra_scale=1.0):
    """Exact fractional-delay passband multipath: H(f)=sum A_l e^{j phi_l sgn f} e^{-j2pi f tau_l}.
    Output is advanced so that the main path (tau=0) lands at sample `pre` offset (pre = max precursor)."""
    tmin = min(cir["tau"].min(), 0.0)
    tmax = cir["tau"].max()
    lead = int(np.ceil(-tmin * FS)) + 8
    n = x.size + lead + int(np.ceil(tmax * FS)) + 16
    nfft = 1 << int(np.ceil(np.log2(n)))
    X = np.fft.rfft(x, nfft)
    f = np.fft.rfftfreq(nfft, 1 / FS)
    H = np.zeros_like(f, dtype=complex)
    for A, p, t in zip(cir["amp"], cir["ph"], cir["tau"]):
        H += A * np.exp(1j * p) * np.exp(-2j * np.pi * f * (t * extra_scale + lead / FS))
    y = np.fft.irfft(X * H, nfft)[:n]
    return y, lead      # main path of x[0] is at y[lead]

def awgn(y, snr_db, ref_power, rng):
    """Noise power set relative to the received signal power ref_power (full band)."""
    s2 = ref_power / 10 ** (snr_db / 10)
    return y + rng.normal(0, np.sqrt(s2), y.size)

# ---------------------------------------------------------------- frame builder
def lfm(T=0.1, f0=4000, f1=8000):
    t = np.arange(int(T * FS)) / FS
    from scipy.signal.windows import tukey
    return np.cos(2 * np.pi * (f0 * t + (f1 - f0) / (2 * T) * t ** 2)) * tukey(t.size, 0.05)

def simulate_frame(labels, G, cir, snr_db, rng, probe=True, extra_scale=1.0):
    """Tx: [LFM probe][gap 0.2 s][symbols]. Returns rx, index of first symbol (main path), L, probe info."""
    s, L = modulate(labels, G)
    pr = lfm()
    gap = np.zeros(int(0.2 * FS))
    x = np.concatenate([pr, gap, s]) if probe else s
    y, lead = apply_channel(x, cir, extra_scale=extra_scale)
    p_sig = np.mean(s ** 2)                  # tx symbol power (channel is unit energy)
    y = awgn(y, snr_db, p_sig, rng)
    off = lead + (pr.size + gap.size if probe else 0)
    return y, off, L, (pr, lead)

def symbol_windows(y, off, L, nsym, ctx=0):
    """Cut per-symbol windows [k*L - ctx*L, (k+1)*L + ctx*L) relative to off."""
    W = L * (1 + 2 * ctx)
    pad = np.pad(y, (ctx * L, ctx * L + W))
    idx = off + np.arange(nsym)[:, None] * L + np.arange(W)[None, :]
    return pad[idx].astype(np.float32)

# ---------------------------------------------------------------- conventional receiver
def conventional_demod(win, G):
    """Coherent de-carrier + de-spread (Eqs. 3-6): Z_k = sum r(t) c_k(t) cos(2 pi fc t).
    Window already synchronised to the main path; carrier phase locked to it."""
    cb = baseband_codes(G)
    L = cb.shape[1]
    t = np.arange(L) / FS
    ref = cb * np.cos(2 * np.pi * FC * t)[None]
    # carrier phase of symbol k starts at k*L samples: since L*FC/FS = G*SPC*FC/FS = G*3 integer, phase continuous
    Z = win[:, :L] @ ref.T                     # (nsym, 2)
    k = np.argmax(np.abs(Z), 1)
    sgn = (Z[np.arange(len(Z)), k] > 0).astype(int)
    return 2 * k + sgn

# ---------------------------------------------------------------- OMP + VTRM
def omp_cir(rx_probe, probe, Lh, K):
    """OMP estimate of a real passband CIR (sample resolution) from received probe.
    rx_probe: received samples aligned so that tau=0 ->index 0 of probe, includes tail >= Lh."""
    from numpy.fft import rfft, irfft
    N = probe.size + Lh
    r = rx_probe[:N]
    nfft = 1 << int(np.ceil(np.log2(2 * N)))
    P = rfft(probe, nfft)
    corr = lambda v: irfft(rfft(v, nfft) * np.conj(P), nfft)[:Lh]
    pe = np.sum(probe ** 2)
    res = r.copy()
    S = []
    h = np.zeros(Lh)
    for _ in range(K):
        c = corr(res)
        c[S] = 0
        j = int(np.argmax(np.abs(c)))
        S.append(j)
        A = np.zeros((N, len(S)))
        for m, d in enumerate(S):
            A[d:d + probe.size, m] = probe[:N - d] if d + probe.size > N else probe
        coef, *_ = np.linalg.lstsq(A, r, rcond=None)
        res = r - A @ coef
    h[S] = coef
    return h

def vtrm(y, h_est, pre):
    """Virtual time reversal: convolve rx with time-reversed estimated CIR.
    h_est indexed from -pre samples (precursors). Output aligned so main focus stays at same index."""
    from scipy.signal import fftconvolve
    g = h_est[::-1]
    z = fftconvolve(y, g)
    shift = h_est.size - 1 - pre
    z = z[shift: shift + y.size]
    return z / (np.sqrt(np.sum(h_est ** 2)) + 1e-12)

def probe_segment(y, lead, pre, n):
    """Samples y[lead-pre : lead-pre+n] with zero padding."""
    yp = np.pad(y, (pre, n))
    return yp[lead: lead + n]

def vtrm_frame(y, pr, lead, pre, lh, K):
    h = omp_cir(probe_segment(y, lead, pre, pr.size + lh), pr, lh, K)
    return vtrm(y, h, pre), h

def clock_offset(y, ppm, anchor):
    """Receiver ADC clock off by `ppm` relative to the transmitter: sample k of the receiver
    reads the true waveform at anchor + (k-anchor)*(1+ppm*1e-6). Sync is perfect at `anchor`
    (the frame's sync head); timing error then accumulates along the frame (paper Sec. 4.2)."""
    n = np.arange(y.size, dtype=float)
    t = anchor + (n - anchor) * (1 + ppm * 1e-6)
    return np.interp(t, n, y, left=0, right=0)
