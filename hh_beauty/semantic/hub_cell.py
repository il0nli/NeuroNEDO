"""WHAT IS HAPPENING: step 2, test A1/A5 on single cells (docs/SPEC_spiking_hub_step2.md).
- One pyramidal cell with a soma, a basal dendrite (gets the word) and an apical dendrite (gets the context).
- The apical dendrite fires a calcium spike only if it is depolarised by context AND the soma has just spiked.
- We want: word + context = a burst of at least 5 fast spikes; word alone = at most 3; context alone = at most 1.
- We compare the intact cell with one lacking the calcium spike and one receiving both inputs on the basal dendrite."""
import numpy as np
from numba import njit, prange
GNA, GK, GL, GLD, GM, TMAX, ENA, EK, EL, VT = 50., 5., .10, .12, .07, 600., 50., -90., -70., -55.
GDS = .12; GSB, GSA = .14, .12; IBG = 1.05                         # dendrite<-soma, soma<-basal, soma<-apical, background current
@njit(cache=False)
def v1(x): return 1 + .5 * x + x * x / 12 if abs(x) < 1e-5 else x / (1 - np.exp(-x))
@njit(cache=False)
def v2(x): return 1 - .5 * x + x * x / 12 if abs(x) < 1e-5 else x / (np.exp(x) - 1)
@njit(cache=False)
def mg(V): return 1 / (1 + np.exp(-.062 * V) / 3.57)
@njit(cache=False)
def cell(wb, wa, gca, split, dt, ibg):
    """word: 5 volleys at 100 Hz from 80 ms; context: 4 volleys at 50 Hz, 10-70 ms, plus its NMDA tail. Returns spikes before/after word onset, burst rate, peak apical V"""
    Vs = Vb = Va = EL; m = 0.; h = 1.; n = 0.; pM = .03; gAb = gNb = gAa = gNa = 0.; bap = mc = 0.; hc = 1.; pre = post = 0; t0 = t1 = -1.; pk = -99.; last = -1.
    settle = 200.; T = settle + 150.; dA, dNb, dNa, db = np.exp(-dt / 5), np.exp(-dt / 35), np.exp(-dt / 80), np.exp(-dt / 12)
    for s in range(int(T / dt)):
        t = s * dt - settle
        for k in range(5):
            if abs(t - (80 + 10 * k)) < dt / 2: gAb += wb; gNb += .5 * wb
        for k in range(4):
            if abs(t - (10 + 20 * k)) < dt / 2:
                if split: gAa += .5 * wa; gNa += wa
                else: gAb += .5 * wa; gNb += wa
        V = Vs; am = 1.28 * v1((V - VT - 13) * .25); bm = 1.4 * v2((V - VT - 40) * .2); ah = .128 * np.exp(-(V - VT - 17) / 18); bh = 4 / (1 + np.exp(-(V - VT - 40) * .2))
        an = .16 * v1((V - VT - 15) * .2); bn = .5 * np.exp(-(V - VT - 10) / 40); pi = 1 / (1 + np.exp(-(V + 35) * .1)); tm = TMAX / (3.3 * np.exp((V + 35) * .05) + np.exp(-(V + 35) * .05))
        m += (am / (am + bm) - m) * (1 - np.exp(-dt * (am + bm))); h += (ah / (ah + bh) - h) * (1 - np.exp(-dt * (ah + bh))); n += (an / (an + bn) - n) * (1 - np.exp(-dt * (an + bn))); pM += (pi - pM) * (1 - np.exp(-dt / tm))
        gn, gk, gm = GNA * m ** 3 * h, GK * n ** 4, GM * pM; g = gn + gk + gm + GL + GSB + GSA
        Vi = (gn * ENA + (gk + gm) * EK + GL * EL + GSB * Vb + GSA * Va + ibg) / g; Vn = Vi + (Vs - Vi) * np.exp(-dt * g)
        gAb *= dA; gNb *= dNb; gAa *= dA; gNa *= dNa; bap *= db
        mi = 1 / (1 + np.exp(-(Va + 38) / 3.5)); mc += (1 - np.exp(-dt / 3)) * (mi - mc); hi = 0. if Va > -38 else 1.; hc += dt / (45. if Va > -38 else 180.) * (hi - hc)   # L5 kernel's kinetics
        gc = gca * mc * hc * bap; e = gAb + gNb * mg(Vb); g = GLD + GDS + e; Vi = (GLD * EL + GDS * Vs) / g; Vb = Vi + (Vb - Vi) * np.exp(-dt * g)
        e = gAa + gNa * mg(Va); g = GLD + GDS + e + gc; Vi = (GLD * EL + GDS * Vs + gc * 120) / g; Va = Vi + (Va - Vi) * np.exp(-dt * g)
        if Vs < 0 <= Vn and t > -20:
            bap += .65 * (1 - bap)
            if t < 80: pre += 1
            else:
                post += 1
                if t0 < 0: t0 = t
                if post <= 5: t1 = t
        Vs = Vn
        if t > 0: pk = max(pk, Va)
    hz = 1000 * (min(post, 5) - 1) / (t1 - t0) if post >= 2 else 0.
    return pre, post, hz, pk
@njit(parallel=True, cache=False)
def grid(WB, WA, gca, split, dt, ibg):
    out = np.zeros((len(WB), len(WA), 4))
    for i in prange(len(WB)):
        for j in range(len(WA)):
            a, b, c, d = cell(WB[i], WA[j], gca, split, dt, ibg); out[i, j, 0] = a; out[i, j, 1] = b; out[i, j, 2] = c; out[i, j, 3] = d
    return out
if __name__ == "__main__":
    WB = np.r_[0., np.geomspace(.005, .5, 40)]; WA = np.r_[0., np.geomspace(.005, 1., 40)]
    def ok(G): w = G[1:, :1]; c = G[:1, 1:]; b = G[1:, 1:]; return (b[..., 1] >= 5) & (b[..., 2] >= 80) & (w[..., 0] + w[..., 1] <= 3) & (c[..., 0] + c[..., 1] <= 1) & (b[..., 0] <= 1)
    G0 = grid(WB, WA, 0., True, .1, IBG); print("resting cell, no input, spikes:", G0[0, 0, :2], "| word-alone spikes over strengths:", G0[1:, 0, 1].astype(int).tolist())
    print("context-alone spikes over strengths:", (G0[0, 1:, 0] + G0[0, 1:, 1]).astype(int).tolist())
    for ibg in (IBG, .5, 0.):
        for nm, gca, sp in [(f"intact, calcium {g}", g, True) for g in (.006, .02, .05, .1, .2, .4)] + [("(a) no calcium spike", 0., True), ("(b) both on basal, no calcium", 0., False)]:
            G = grid(WB, WA, gca, sp, .1, ibg); o = ok(G); G2 = ok(grid(WB, WA, gca, sp, .025, ibg)); b = G[1:, 1:]
            fast = b[..., 2][(b[..., 1] >= 5)]; print(f"background {ibg:4.2f} | {nm:30s} meets A1 on {100 * o.mean():5.1f}% of grid (finer 0.025 ms step {100 * G2.mean():5.1f}%) | fastest burst with >=5 spikes {fast.max() if len(fast) else 0:.0f} Hz", flush=True)
