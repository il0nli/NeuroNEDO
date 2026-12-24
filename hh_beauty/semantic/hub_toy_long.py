"""WHAT IS HAPPENING: longer toy runs of the spiking hub (16,000 words). Stage 1 picks learning rate and starting inhibition on seed 0.
Stage 2 tests the pick on fresh seeds 1-5 (new wiring and new text) against A3/A4, next to crippled versions."""
import sys, os, json, itertools, numpy as np
from multiprocessing import Pool
from hub_toy_scan import go
if __name__ == "__main__":
    base = dict(budget=5., wa1=.24, wa2=.12, ntag=10)
    show = lambda nm, r: print(f"{nm:44s} seed {r[1]} | {r[2]:4.2f} Hz, {r[3]:4.1f} burst, {r[4]:4.1f} weak, PV {r[5]:4.1f} Hz, busiest {r[7]:.2f}, dims {r[8]:4.1f} | AUC at 2k,4k,8k,12k,16k: " + " ".join(f"{r[6][k]:.3f}" for k in (1, 3, 7, 11, 15)), flush=True)
    with Pool(11) as P:
        G = [tuple(dict(base, lr=l, wie=w, budget=b).items()) for l, w, b in itertools.product((1., 2., 4.), (.0002, .0005), (5., 10.))]; R = P.map(go, [(g, 16000, 0) for g in G], chunksize=1)
        for r in sorted(R, key=lambda r: -r[6][-1]): show(" ".join(f"{k}={v:g}" for k, v in r[0] if k in ("lr", "wie", "budget")), r)
        best = dict(max(R, key=lambda r: r[6][-1])[0]); json.dump(best, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "hub_params.json"), "w")); print("picked", best)
        V = {"intact": {}, "no calcium spike": dict(gca=0.), "L5-strength calcium spike": dict(gca=.006), "no context": dict(wa1=0., wa2=0.), "no inhibitory learning": dict(eta_inh=0.)}
        R = P.map(go, [(tuple(dict(best, **v).items()), 16000, sd) for v in V.values() for sd in range(1, 6)], chunksize=1)
        for i, nm in enumerate(V):
            rs = R[5 * i:5 * i + 5]
            for r in rs: show(nm, r)
            print(f"   MEAN {nm}: AUC {np.mean([r[6][-1] for r in rs]):.3f} (min {min(r[6][-1] for r in rs):.3f}), hub {np.mean([r[2] for r in rs]):.2f} Hz")
        q = R[:5]; print(f"A3 stability: {'PASS' if all(.5 <= r[2] <= 10 for r in q) else 'FAIL'} | A4 toy AUC >= 0.90 on average: {'PASS' if np.mean([r[6][-1] for r in q]) >= .9 else 'FAIL'}")
