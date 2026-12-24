"""sleep_surrogate: seconds-long theory check for sleep-time feedback mirroring, before any HH run.

What is happening, in plain words:
  Take the readout weights Q that the exact-copy run actually learned (300k words). Start feedback B random
  (as strong as Q). In "sleep", hidden cells fire independent noise x, output cells respond y = f(Q x + b) with a
  spiking-like rate curve f, and each feedback synapse learns  dB = eta*(y - ybar)*x - lam*B.
  We measure how well B points along Q (cosine) versus number of sleep samples, and compare with the
  prediction cos ~ 1/sqrt(1 + H/N_eff), N_eff = 1/lam (number of samples the synapse effectively averages).
"""
import numpy as np, sys
d = np.load(sys.argv[1]); Q = (d['Qp'] - d['Qm'])[2:]; b = (d['bp'] - d['bm'])[2:]
V, H = Q.shape; rng = np.random.default_rng(0)
u = np.linspace(0, 1, 64); th = 0.14 + 20 * u ** 0.42
def f(z):  # approximate 64-cell staggered-threshold L5 population rate (spikes per 30 ms)
    ic = 1.85 - th[None, None, :] + 4.5 * z[:, :, None]
    return np.where(ic > 1.3, 25 * np.sqrt(np.clip(ic - 1.3, 0, None)), 0).sum(-1)
def cos(A, B): return float((A * B).sum() / np.sqrt((A ** 2).sum() * (B ** 2).sum()))
sig = 0.3
x = rng.normal(0, sig, (256, H)); y = f(x @ Q.T + b)
print(f"V={V} H={H} | Q rms {np.sqrt((Q**2).mean()):.4f} | output cells active in sleep: {(y.mean(0) > 0).mean():.2%} | rows with slope>0: {(y.std(0)>0).mean():.2%}")
for Neff in (500, 2000, 8000):
    lam = 1.0 / Neff
    B = rng.normal(0, np.sqrt((Q ** 2).mean()), Q.shape); ybar = f(b[None, :] * np.ones((1, V)))[0]
    eta = None; out = []
    for t in range(0, 6 * Neff, 32):
        x = rng.normal(0, sig, (32, H)); y = f(x @ Q.T + b)
        ybar = 0.95 * ybar + 0.05 * y.mean(0)
        hebb = ((y - ybar).T @ x) / 32
        if eta is None:  # scale so the mirrored part has the same size as Q (direction is what matters)
            eta = lam * np.sqrt((Q ** 2).mean()) / (np.sqrt((hebb ** 2).mean()) / np.sqrt(1 + H / 32))
        B = B + eta * hebb * 32 - lam * 32 * B if False else B * (1 - lam) ** 32 + eta * hebb * 32
        if (t // 32) % max(1, (Neff // 32)) == 0: out.append((t + 32, round(cos(B, Q), 3)))
    print(f"N_eff={Neff:5d}: cos(B,Q) over samples {out[:8]} | predicted steady {1/np.sqrt(1+H/Neff):.3f}")
