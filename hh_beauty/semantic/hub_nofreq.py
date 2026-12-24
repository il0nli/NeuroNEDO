"""WHAT IS HAPPENING: same spiking hub and seeds (20-22) as the last test, but very common context words are no longer weakened. The
non-spiking calculation says that weakening hurts. Run with HUB_FMIN=1."""
import os, numpy as np
from multiprocessing import Pool
import hub_fix_birth as X, hub_net as H
if __name__ == "__main__":
    assert H.FMIN == 1.; X.M.HERE = os.path.join(X.M.HERE, "nofreq"); os.makedirs(X.M.HERE, exist_ok=True); o = {}
    with Pool(6) as P:
        for a, t, f, d, r in P.imap_unordered(X.go, [(.2, 8., n, sd) for n in (80000, 16000) for sd in (20, 21, 22)], chunksize=1): print(f"{a[2] // 1000}k seed {a[3]}: synapses {t:.3f}, fired {f:.3f}, dims {d:.0f}, {r[0]:.2f} Hz, {r[1]:.1f} burst, busiest {r[2]:.2f}", flush=True); o.setdefault(a[2], []).append((t, f))
    for n, v in sorted(o.items()): print(f"MEAN {n // 1000}k: synapses {np.mean(v, 0)[0]:.3f}+-{np.std(v, 0)[0]:.3f}, fired {np.mean(v, 0)[1]:.3f}  (with weakening: {'0.747 / 0.667' if n == 16000 else '0.769 / 0.753'})")
