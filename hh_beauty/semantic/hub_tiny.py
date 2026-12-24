"""WHAT IS HAPPENING: the spiking hub (256 pyramidal + 64 PV HH cells) reads TinyStories once, learning as it goes. Settings come from
the toy language; nothing is tuned here. Saves each word's synapses onto the hub and the cells it actually fired.
Usage: python semantic/hub_tiny.py 16k|80k seed"""
import sys, os, json, time, numpy as np
import hub_net as H, meaning_arm as M
sc, sd = sys.argv[1], int(sys.argv[2]); ntr = 16000 if sc == "16k" else 80000; over = json.load(open(os.path.join(M.HERE, "hub_params.json"))); wie, ntag = over.pop("wie"), over.pop("ntag")
tr, _, _, vocab = M.load(ntr); V = len(vocab); prm = dict(H.PRM, **over); W, Wie, tag, ibg = H.birth(V, sd, ntag, prm); Wie[:] = wie; T = H.table(); P = tuple(float(x) for x in prm.values())
F = np.zeros((V, H.NE)); n = np.zeros(V); t0 = time.time()
for a in range(0, ntr, 2000):
    s = tr[a:a + 2000]; o, pv, vm = H.run(s, V, W, Wie, tag, ibg, T, P, True, True, a)
    if a >= ntr // 2: np.add.at(F, s, o); np.add.at(n, s, 1)
    print(f"{a + len(s):6d} words | hub {o.mean() / .15:.2f} Hz | {(o >= 5).sum(1).mean():.1f} cells burst | PV {pv.mean():.1f} Hz | busiest cell active in {(o > 0).mean(0).max():.2f} of words | {time.time() - t0:.0f} s", flush=True)
np.savez(os.path.join(M.HERE, f"hub_{sc}_s{sd}.npz"), W=W, fired=F / np.maximum(n, 1)[:, None], n=n, Wie=Wie, ibg=ibg, tag=tag, busiest=(o > 0).mean(0).max(), vocab=np.array(vocab)); print("saved")
