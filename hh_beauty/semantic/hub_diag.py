"""WHAT IS HAPPENING: why does the spiking hub trail the matching rate hub? Uses saved networks only. Checks (1) how much of each word's
random birth wiring survives learning, (2) whether removing that leftover reveals better links, (3) whether rarely seen words are worse."""
import os, json, numpy as np, meaning_arm as M, hub_net as H
over = json.load(open(os.path.join(M.HERE, "hub_params.json"))); over.pop("wie"); ntag = over.pop("ntag"); prm = dict(H.PRM, **over)
for sc, ntr in (("16k", 16000), ("80k", 80000)):
    B = M.Bench(ntr); cnt = np.bincount(B.tr, minlength=B.V); e = B.el; ef = cnt[e]; a, b = np.array(B.iu[0]), np.array(B.iu[1]); lo = np.minimum(ef[a], ef[b])[B.hid]
    for sd in range(3):
        z = np.load(os.path.join(M.HERE, f"hub_{sc}_s{sd}.npz")); W = z["W"]; W0 = H.birth(B.V, sd, ntag, prm)[0]; r = np.array([np.corrcoef(W[w], W0[w])[0, 1] for w in e]); D = W - W0
        v = M.cos(W)[np.ix_(e, e)][B.iu][B.hid]; vd = M.cos(D)[np.ix_(e, e)][B.iu][B.hid]; q = np.quantile(lo, [1 / 3, 2 / 3]); t = [M.auc(x[m & B.pos], x[m & B.neg]) for x in (v, vd) for m in (lo <= q[0], (lo > q[0]) & (lo <= q[1]), lo > q[1])]
        rk = np.argsort(np.argsort(ef)); print(f"{sc} seed {sd} | T2 synapses {B.t2(W):.3f}, learned change only {B.t2(D):.3f} | similarity to birth wiring: median {np.median(r):.2f}, rare third {np.median(r[rk < len(e) / 3]):.2f}, common third {np.median(r[rk > 2 * len(e) / 3]):.2f} | "
              f"T2 by rarer word of pair (rare/mid/common): synapses {t[0]:.2f}/{t[1]:.2f}/{t[2]:.2f}, change only {t[3]:.2f}/{t[4]:.2f}/{t[5]:.2f}", flush=True)
