"""WHAT IS HAPPENING: predicts, without spikes, what a bigger hub should score under the triplet rule with left context only, and how
many cells each context word should contact. Sets the expectation before the long spiking run."""
import numpy as np, itertools
from multiprocessing import Pool
import step2_calc as S, meaning_arm as M
B = {}; C = {}
def run(j):
    n, nt, g, ntr, sd = j
    if ntr not in B: B[ntr] = M.Bench(ntr)
    if (n, nt) not in C:
        old = S.src; assert old.count("np.zeros((4, V, 10), np.int64)") == 1 and old.count("np.random.permutation(N)[:10]") == 1
        S.src = old.replace("np.zeros((4, V, 10), np.int64)", f"np.zeros((4, V, {nt}), np.int64)").replace("np.random.permutation(N)[:10]", f"np.random.permutation(N)[:{nt}]"); C[n, nt] = S.build(n, "tri"); S.src = old
    b = B[ntr]; D, Sx = C[n, nt]["train"](b.tr, b.V, 0, g, 0., 0., 0., False, sd); return j[:4], b.t2(D), b.t2(Sx)
if __name__ == "__main__":
    G = [(n, nt, g, ntr, sd) for (n, nt), g, ntr, sd in itertools.product(((256, 10), (512, 20), (1024, 10), (1024, 20), (1024, 40)), (2., 8.), (16000, 80000), (0, 1, 2))]; o = {}
    with Pool(10) as P:
        for k, a, f in P.imap_unordered(run, G, chunksize=1): o.setdefault(k, []).append((a, f))
    for k in sorted(o): m = np.mean(o[k], 0); print(f"{k[0]:4d} cells, {k[1]:2d} contacts per context word, gain {k[2]:g}, {k[3] // 1000}k: synapses {m[0]:.3f}, fired {m[1]:.3f}")
