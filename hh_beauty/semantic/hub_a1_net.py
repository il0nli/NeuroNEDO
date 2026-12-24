"""WHAT IS HAPPENING: test A1 inside the trained network. After toy learning we present (1) word + context, (2) word alone,
(3) context alone, on copies of the network with learning off for the probe only, and count spikes per cell. Repeated for weaker context."""
import json, os, numpy as np
from multiprocessing import Pool
import hub_net as H
from hub_toy_scan import go, toy
if __name__ == "__main__":
    best = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "hub_params.json"))); T = H.table(); WA = (.14, .16, .18, .20, .24)
    with Pool(10) as P: R = P.map(go, [(tuple(dict(best, wa1=w, wa2=w / 2).items()), 16000, sd) for w in WA for sd in (11, 12)], chunksize=1)
    print("context strength | toy AUC | cells/word with >=5 spikes: both, word alone, context alone | most spikes by any cell (99th pct of words): word alone, context alone | share of words where context alone gives any cell >1 spike; word alone any cell >3")
    for r in R:
        W, Wie, tag, ibg, prm = r[9:]; s = toy(400, 99); p = tuple(float(x) for x in prm.values()); o = {}
        for nm, w, c in (("both", W, True), ("word", W, False), ("ctx", W * 0, True)): o[nm] = H.run(s, 80, w.copy(), Wie.copy(), tag, ibg.copy(), T, p, False, c, 0)[0][5:]
        b = [(o[k] >= 5).sum(1).mean() for k in ("both", "word", "ctx")]; mx = {k: o[k].max(1) for k in o}
        print(f"{prm['wa1']:.2f} seed {r[1]} | {r[6][-1]:.3f} | {b[0]:.2f}, {b[1]:.2f}, {b[2]:.2f} | {np.percentile(mx['word'], 99):.0f}, {np.percentile(mx['ctx'], 99):.0f} | {np.mean(mx['ctx'] > 1):.2f}; {np.mean(mx['word'] > 3):.2f}", flush=True)
