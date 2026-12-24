"""WHAT IS HAPPENING: retrains the spiking hub on TinyStories with near-equal synapses at birth and several learning rates. Chooses on
16k words (seeds 10-11), then tests the choice on new seeds (20-22) at 16k and 80k words."""
import os, json, itertools, numpy as np
from multiprocessing import Pool
import hub_net as H, meaning_arm as M
over = json.load(open(os.path.join(M.HERE, "hub_params.json"))); wie = over.pop("wie"); ntag = over.pop("ntag"); BB = {}
def go(a):
    spread, lr, ntr, sd = a
    if ntr not in BB: BB[ntr] = M.Bench(ntr)
    B = BB[ntr]; prm = dict(H.PRM, **over); prm["lr"] = lr; W, Wie, tag, ibg = H.birth(B.V, sd, ntag, prm, spread=spread); Wie[:] = wie; W0 = W.copy(); T = H.table(); P = tuple(float(x) for x in prm.values()); F = np.zeros((B.V, H.NE)); n = np.zeros(B.V); rt = []
    for k in range(0, ntr, 2000):
        s = B.tr[k:k + 2000]; o, pv, vm = H.run(s, B.V, W, Wie, tag, ibg, T, P, True, True, k); rt.append(((o.mean() / .15), (o >= 5).sum(1).mean(), (o > 0).mean(0).max()))
        if k >= ntr // 2: np.add.at(F, s, o); np.add.at(n, s, 1)
    F /= np.maximum(n, 1)[:, None]; np.savez(os.path.join(M.HERE, f"hubfix_{ntr // 1000}k_sp{spread:g}_lr{lr:g}_s{sd}.npz"), W=W, fired=F, W0=W0, Wie=Wie, ibg=ibg, tag=tag, vocab=np.array(B.vocab), busiest=rt[-1][2])
    return a, B.t2(W), B.t2(F), M.pr((F > 0)[B.el] * 1.), rt[-1]
if __name__ == "__main__":
    show = lambda a, t, f, d, r: print(f"spread {a[0]:g} rate {a[1]:g} | {a[2] // 1000}k seed {a[3]} | links: synapses {t:.3f}, cells fired {f:.3f} | dims {d:.0f} | hub {r[0]:.2f} Hz, {r[1]:.1f} burst, busiest {r[2]:.2f}", flush=True)
    G = list(itertools.product((1., .5, .2), (2., 4., 8.), (16000,), (10, 11))); res = {}
    with Pool(10) as P:
        for r in P.imap_unordered(go, G, chunksize=1): show(*r); res.setdefault(r[0][:2], []).append(r[1])
        best = max(res, key=lambda k: np.mean(res[k])); print("means:", {k: round(float(np.mean(v)), 3) for k, v in sorted(res.items())}); print("picked spread, rate:", best, flush=True)
        json.dump(dict(spread=best[0], lr=best[1]), open(os.path.join(M.HERE, "hub_birth_pick.json"), "w")); out = {}
        for r in P.imap_unordered(go, [(*best, ntr, sd) for ntr in (80000, 16000) for sd in (20, 21, 22)], chunksize=1): show(*r); out.setdefault(r[0][2], []).append(r[1:4])
    for ntr, v in sorted(out.items()): m, s = np.mean(v, 0), np.std(v, 0); print(f"TEST {ntr // 1000}k new seeds: synapses {m[0]:.3f}+-{s[0]:.3f} | cells fired {m[1]:.3f} | dims {m[2]:.0f}")
    print("B1 at 16k (>= 0.76):", "PASS" if np.mean([v[0] for v in out[16000]]) >= .76 else "FAIL")
