"""WHAT IS HAPPENING: finds strengths at which the spiking hub is neither silent nor runaway, and checks if it learns the toy language
(8 classes x 10 words; words of a class share contexts). Toy data only; no real text is used here."""
import sys, os, itertools, numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hub_net as H, meaning_arm as M
def toy(L, sd=0):
    r = np.random.default_rng(0); Pm = r.dirichlet(np.full(8, .3), 8); r = np.random.default_rng(100 + sd); c = 0; s = []
    for _ in range(L): c = r.choice(8, p=Pm[c]); s.append(c * 10 + r.integers(10))
    return np.array(s, np.int64)
cl = np.arange(80) // 10; iu = np.triu_indices(80, 1); same = cl[iu[0]] == cl[iu[1]]
def auc(X): v = M.cos(X)[iu]; return M.auc(v[same], v[~same])
def go(a):
    over, L, sd = a; over = dict(over); wie, ntag = over.pop("wie", .0165), over.pop("ntag", 10); sp = bool(over.pop("split_pos", 0)); prm = dict(H.PRM, **over); W, Wie, tag, ibg = H.birth(80, sd, ntag, prm, sp); Wie[:] = wie; s = toy(L, sd); T = H.table(); P = tuple(float(x) for x in prm.values()); tr = []
    for k in range(0, L, 1000): o, pv, vm = H.run(s[k:k + 1000], 80, W, Wie, tag, ibg, T, P, True, True, k); tr.append(auc(W))
    return a[0], sd, o.mean() / .15, (o >= 5).sum(1).mean(), ((o > 0) & (o < 5)).sum(1).mean(), pv.mean(), tr, (o > 0).mean(0).max(), M.pr(W), W, Wie, tag, ibg, prm
if __name__ == "__main__":
    G = [tuple(dict(budget=b, wa1=w, wa2=w / 2, wie=i, ntag=n, lr=l).items()) for b, w, i, n, l in itertools.product((5., 10., 15.), (.18, .24), (.0005, .003), (10, 20), (.25, 1.))]
    with Pool(11) as P: R = P.map(go, [(g, 4000, 0) for g in G], chunksize=1)
    print("strengths | hub Hz | cells bursting | cells 1-4 spikes | PV Hz | busiest cell | AUC after 1k..4k words")
    for r in sorted(R, key=lambda r: -r[6][-1]): print(" ".join(f"{k}={v:g}" for k, v in r[0]), f"| {r[2]:5.2f} | {r[3]:5.1f} | {r[4]:5.1f} | {r[5]:5.1f} | {r[7]:.2f} |", " ".join(f"{x:.3f}" for x in r[6]), flush=True)
