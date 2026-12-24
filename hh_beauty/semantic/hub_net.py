"""WHAT IS HAPPENING: step 2 spiking hub, network (docs/SPEC_spiking_hub_step2.md).
- 256 pyramidal HH cells (soma + basal + apical dendrite, apical calcium spike) and 64 PV cells, 0.1 ms steps, 150 ms per word.
- The word drives basal dendrites through learned synapses (triplet rule, fixed total per word). The two previous words drive apical
  dendrites through wiring fixed at birth. PV cells inhibit the soma, and that inhibition learns too (Vogels rule).
Usage: python semantic/hub_net.py toy [words]"""
import os, sys, time, numpy as np
from numba import njit
NE, NP, DT, SLOT = 256, 64, .1, 1500
FMIN = float(os.environ.get('HUB_FMIN', .6))                          # how far very common context words are weakened (1 = not at all)
VG = np.linspace(-100., 80., 3601)                                   # 0.05 mV lookup table
def _x(x): x = np.where(np.abs(x) < 1e-7, 1e-7, x); return x / (1 - np.exp(-x))
def table():
    V = VG; e = lambda a, b, f=1.: (a / (a + b), 1 - np.exp(-DT * f * (a + b))); T = np.zeros((len(V), 14)); VT = -55.
    T[:, 0], T[:, 1] = e(1.28 * _x((V - VT - 13) * .25), 1.4 * _x(-(V - VT - 40) * .2))
    T[:, 2], T[:, 3] = e(.128 * np.exp(-(V - VT - 17) / 18), 4 / (1 + np.exp(-(V - VT - 40) * .2)))
    T[:, 4], T[:, 5] = e(.16 * _x((V - VT - 15) * .2), .5 * np.exp(-(V - VT - 10) / 40))
    T[:, 6] = 1 / (1 + np.exp(-(V + 35) * .1)); T[:, 7] = 1 - np.exp(-DT * (3.3 * np.exp((V + 35) * .05) + np.exp(-(V + 35) * .05)) / 600)
    T[:, 8] = 1 / (1 + np.exp(-.062 * V) / 3.57); a, b = _x(.1 * (V + 35)), 4 * np.exp(-(V + 60) / 18); T[:, 9] = a / (a + b)
    T[:, 10], T[:, 11] = e(.07 * np.exp(-(V + 58) / 20), 1 / (np.exp(-.1 * (V + 28)) + 1), 5.)
    T[:, 12], T[:, 13] = e(.1 * _x(.1 * (V + 34)), .125 * np.exp(-(V + 44) / 80), 5.)
    return T
@njit(cache=False, fastmath=True)
def run_ctx(seq, ctx, V, W, Wie, tag, ibg, T, P, learn, context, seed):
    """P: wa1, wa2, gca, w_ei, lr, budget, cap, eta_inh, target_hz, eta_home, gsa (soma<-apical coupling). Returns spikes per word slot, PV rate per word, max apical V"""
    np.random.seed(seed); wa1, wa2, gca, wei, lr, bud, cap, ei, hz, eh, gsa = P; dt = DT
    Vs = np.full(NE, -70.); Vb = Vs.copy(); Va = Vs.copy(); m = np.zeros(NE); h = np.ones(NE); n = np.zeros(NE); pM = np.full(NE, .03); gA = np.zeros(NE); gN = np.zeros(NE); aA = np.zeros(NE); aN = np.zeros(NE)
    gG = np.zeros(NE); bap = np.zeros(NE); mc = np.zeros(NE); hc = np.ones(NE); o1 = np.zeros(NE); o2 = np.zeros(NE); xe = np.zeros(NE)
    U = np.full(NP, -65.); ph = np.full(NP, .8); pn = np.full(NP, .1); pg = np.zeros(NP); xp = np.zeros(NP); cnt = np.ones(V); L = len(seq); out = np.zeros((L, NE), np.int16); pvr = np.zeros(L); r1 = 0.
    dA, dNb, dNa, dG, db, dmc = np.exp(-dt / 5), np.exp(-dt / 35), np.exp(-dt / 80), np.exp(-dt / 10), np.exp(-dt / 12), 1 - np.exp(-dt / 3)
    d1, dm1, d2, dx = np.exp(-dt / 16.8), np.exp(-dt / 33.7), np.exp(-dt / 114), np.exp(-dt / 20); alpha = 2 * hz * .020; vmax = -99.
    for w in range(L):
        c = seq[w]; cnt[c] += 1
        for s in range(SLOT):
            if s >= 800 and s < 1300 and s % 100 == 0:               # word burst: 5 spikes at 100 Hz from 80 ms
                for i in range(NE): gA[i] += W[c, i]; gN[i] += .5 * W[c, i]
                if learn:
                    for i in range(NE): W[c, i] = max(W[c, i] - lr * 7.1e-3 * o1[i], 0.)
                r1 += 1
            if context and s >= 780 and s < 1180 and (s - 780) % 100 == 0:
                for p in range(2):
                    k = ctx[w, p]
                    if k >= 0:
                        f = min(1., max(FMIN, 1 / np.sqrt(V * cnt[k] / (w + V)))); g = (wa1 if p == 0 else wa2) * f
                        for q in range(tag.shape[2]): i = tag[p, k, q]; aA[i] += .5 * g; aN[i] += g
            r1 *= d1; nE = 0
            for i in range(NE):
                x = (min(max(Vs[i], -99.9), 79.9) + 100) * 20; a = int(x); f = x - a; R = T[a]; Q = T[a + 1]
                m[i] += (R[0] + f * (Q[0] - R[0]) - m[i]) * (R[1] + f * (Q[1] - R[1])); h[i] += (R[2] + f * (Q[2] - R[2]) - h[i]) * (R[3] + f * (Q[3] - R[3]))
                n[i] += (R[4] + f * (Q[4] - R[4]) - n[i]) * (R[5] + f * (Q[5] - R[5])); pM[i] += (R[6] + f * (Q[6] - R[6]) - pM[i]) * (R[7] + f * (Q[7] - R[7]))
                gn, gk = 50 * m[i] ** 3 * h[i], 5 * n[i] ** 4 + .07 * pM[i]; g = gn + gk + .24 + gsa + gG[i]
                Vi = (gn * 50 - 90 * gk - 7. + .14 * Vb[i] + gsa * Va[i] + ibg[i] - 75 * gG[i]) / g; Vn = Vi + (Vs[i] - Vi) * np.exp(-dt * g)
                gA[i] *= dA; gN[i] *= dNb; aA[i] *= dA; aN[i] *= dNa; gG[i] *= dG; bap[i] *= db; o1[i] *= dm1; o2[i] *= d2; xe[i] *= dx
                up = Va[i] > -38; mc[i] += dmc * (1 / (1 + np.exp(-(Va[i] + 38) / 3.5)) - mc[i]); hc[i] += dt / (45. if up else 180.) * ((0. if up else 1.) - hc[i]); gc = gca * mc[i] * hc[i] * bap[i]
                e = gA[i] + gN[i] * T[int((min(max(Vb[i], -99.9), 79.9) + 100) * 20), 8]; g = .24 + e; Vi = (-8.4 + .12 * Vs[i]) / g; Vb[i] = Vi + (Vb[i] - Vi) * np.exp(-dt * g)
                e = aA[i] + aN[i] * T[int((min(max(Va[i], -99.9), 79.9) + 100) * 20), 8]; g = .24 + e + gc; Vi = (-8.4 + .12 * Vs[i] + gc * 120) / g; Va[i] = Vi + (Va[i] - Vi) * np.exp(-dt * g)
                if Vs[i] < 0 and Vn >= 0:
                    bap[i] += .65 * (1 - bap[i]); out[w, i] += 1; nE += 1
                    if learn:
                        W[c, i] = min(W[c, i] + lr * 6.5e-3 * r1 * o2[i], cap)
                        for j in range(NP): Wie[j, i] += ei * xp[j]
                    o1[i] += 1; o2[i] += 1; xe[i] += 1
                Vs[i] = Vn
                if Va[i] > vmax: vmax = Va[i]
            for j in range(NP):
                x = (min(max(U[j], -99.9), 79.9) + 100) * 20; a = int(x); R = T[a]; pg[j] = pg[j] * dA + wei * nE; xp[j] *= dx
                ph[j] += (R[10] - ph[j]) * R[11]; pn[j] += (R[12] - pn[j]) * R[13]; gn, gk = 35 * R[9] ** 3 * ph[j], 9 * pn[j] ** 4; g = gn + gk + .1 + pg[j]
                Vi = (gn * 55 - 90 * gk - 6.5 + .14) / g; Vn = Vi + (U[j] - Vi) * np.exp(-dt * g)
                if U[j] < 0 and Vn >= 0:
                    pvr[w] += 1 / NP / .15; xp[j] += 1
                    for i in range(NE): gG[i] += Wie[j, i]
                    if learn:
                        for i in range(NE): Wie[j, i] = min(max(Wie[j, i] + ei * (xe[i] - alpha), 0.), .1)
                U[j] = Vn
        if learn:
            W[c] *= bud / W[c].sum()
            for i in range(NE): ibg[i] = min(max(ibg[i] + eh * (hz * .15 - out[w, i]), 0.), 1.4)
    return out, pvr, vmax
def before(seq):                                                      # context = the one and two words before
    return np.stack([np.r_[-1, seq[:-1]], np.r_[-1, -1, seq[:-2]]], 1).astype(np.int64)
def run(seq, *a): return run_ctx(seq, before(seq), *a)
PRM = dict(wa1=.18, wa2=.10, gca=.2, w_ei=.004, lr=.25, budget=5., cap=.35, eta_inh=1e-5, target_hz=2.5, eta_home=2e-4, gsa=.12)
def birth(V, seed, ntag=10, prm=PRM, split_pos=False, spread=1.):
    r = np.random.default_rng(seed); W = r.lognormal(0, spread, (V, NE)); W = np.minimum(W * prm["budget"] / W.sum(1, keepdims=True), prm["cap"]); pos = r.permutation(NE) if split_pos else None   # split_pos: each cell samples one context position only, set at birth
    tag = np.array([[(r.permutation(pos[p * NE // 2:(p + 1) * NE // 2]) if split_pos else r.permutation(NE))[:ntag] for _ in range(V)] for p in range(2)])
    return W, np.full((NP, NE), .0165), tag, np.full(NE, 1.05)
if __name__ == "__main__":
    import meaning_arm as M
    L = int(sys.argv[2]) if len(sys.argv) > 2 else 6000; r = np.random.default_rng(0); Pm = r.dirichlet(np.full(8, .3), 8); c = 0; s = []
    for _ in range(L): c = r.choice(8, p=Pm[c]); s.append(c * 10 + r.integers(10))
    s = np.array(s, np.int64); cl = np.arange(80) // 10; iu = np.triu_indices(80, 1); same = cl[iu[0]] == cl[iu[1]]; W, Wie, tag, ibg = birth(80, 0); T = table(); P = tuple(float(x) for x in PRM.values())
    auc = lambda X: M.auc(M.cos(X)[iu][same], M.cos(X)[iu][~same]); print(f"before learning: same-class AUC {auc(W):.3f}", flush=True); t0 = time.time()
    for a in range(0, L, 500):
        o, pv, vm = run(s[a:a + 500], 80, W, Wie, tag, ibg, T, P, True, True, a); b = (o >= 5).sum(1).mean(); few = ((o >= 1) & (o <= 4)).sum(1).mean()
        print(f"words {a + 500:5d} | hub rate {o.mean() / .15:5.2f} Hz | per word: {b:5.1f} cells burst (>=5), {few:5.1f} fire 1-4 | PV {pv.mean():5.1f} Hz | apical peak {vm:4.0f} mV | biggest weight {W.max():.2f}, cells holding half a word's weight {np.mean([(np.cumsum(np.sort(x)[::-1]) < x.sum() / 2).sum() + 1 for x in W]):.0f} | AUC {auc(W):.3f} | {time.time() - t0:.0f} s", flush=True)
