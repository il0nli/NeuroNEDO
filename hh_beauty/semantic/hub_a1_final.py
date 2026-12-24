"""WHAT IS HAPPENING: each cell samples one context position only, with moderate context and a stronger calcium spike. We
re-measure toy learning and test A1 (word + context / word alone / context alone) in the trained network."""
import json, os, itertools, numpy as np
from multiprocessing import Pool
import hub_net as H
from hub_toy_scan import go, toy
if __name__ == "__main__":
    best = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "hub_params.json"))); T = H.table()
    G = list(itertools.product((.12, .10), (.2, .4, .8), (.15, .18, .21)))
    with Pool(11) as P: R = P.map(go, [(tuple(dict(best, wa1=w, wa2=w, gsa=t, gca=b, split_pos=1).items()), 16000, 11) for t, b, w in G], chunksize=1)
    print("coupling, calcium, context strength | toy AUC | hub Hz | mean excitability (start 1.05, max 1.40), share at max | bursts per word both/word/context | words where context alone gives a cell >1 spike; word alone >3 | mean spikes per word, context alone", flush=True)
    for r in R:
        W, Wie, tag, ibg, prm = r[9:]; s = toy(400, 99); p = tuple(float(x) for x in prm.values()); o = {}
        for nm, w, c in (("both", W, True), ("word", W, False), ("ctx", W * 0, True)): o[nm] = H.run(s, 80, w.copy(), Wie.copy(), tag, ibg.copy(), T, p, False, c, 0)[0][5:]
        b = [(o[k] >= 5).sum(1).mean() for k in ("both", "word", "ctx")]
        print(f"{prm['gsa']:.2f} {prm['gca']:.1f} {prm['wa1']:.2f} | {r[6][-1]:.3f} | {r[2]:.2f} | {ibg.mean():.2f}, {np.mean(ibg >= 1.399):.2f} | {b[0]:.2f}/{b[1]:.2f}/{b[2]:.2f} | {np.mean(o['ctx'].max(1) > 1):.2f}; {np.mean(o['word'].max(1) > 3):.2f} | {o['ctx'].sum(1).mean():.1f} (both: {o['both'].sum(1).mean():.1f})", flush=True)
