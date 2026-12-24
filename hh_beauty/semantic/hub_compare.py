"""WHAT IS HAPPENING: scores the spiking hub on TinyStories next to everything we already have.
Part 1: the hub's word codes on the step 1 measures (cross-context links, unseen word pairs, perplexity with a Kneser-Ney word arm).
Part 2: two-arm result on Exp 24's own 2,500 evaluation words, scored exactly as Exp 24 scores itself: its spiking word arm alone,
the same without its old semantic hub, and each with a second arm added. Mixing weight is fitted on one half and scored on the other.
Usage: python semantic/hub_compare.py 16k|80k"""
import sys, os, glob, json, numpy as np
import meaning_arm as M
from meaning_arm_kn import kn, grade
sc = sys.argv[1]; ntr = 16000 if sc == "16k" else 80000; B = M.Bench(ntr); V = B.V; best = json.load(open(os.path.join(M.HERE, "meaning_arm_params.json"))); f = lambda n: os.path.join(M.HERE, n); codes = {}
add = lambda nm, D, k: codes.setdefault(nm, []).append((D, M.keep(D, k) * (D > 0)))
for p in sorted(glob.glob(f(os.environ.get("HUB_GLOB", "hub_{sc}_s*.npz").format(sc=sc)))): z = np.load(p); assert list(z["vocab"]) == B.vocab; add("SPIKING HUB 256 (synapses)", z["W"], 13); codes.setdefault("SPIKING HUB 256 (cells fired)", []).append((z["fired"], (z["fired"] > 0) * 1.)); print(p[-12:], "busiest cell", z["busiest"].round(2))
import step2_calc as S2
r256 = S2.build(256, "tri"); 
for sd in range(3): D, S = r256["train"](B.tr, V, 0, 2., 0., 0., 0., False, sd); codes.setdefault("rate hub 256, left context", []).append((D, S)); D, S = M.train(B.tr, V, 0, *best["F"], True, sd); codes.setdefault("rate hub 1024, both sides", []).append((D, S)); add("random codes 256", np.random.default_rng(sd).random((V, 256)), 13)
add("ATL-96 (Exp 24)", np.load(f(f"atl96_{sc}.npz"))["W_sens"], 5); add("exact statistics", M.ppmi(M.ctx(B.tr, V)), 51)
K = kn(B.tr, V); pw = K[B.pt[:-2], B.p1, B.x].astype(float); te = ~B.fit; pr = te & B.probe; lw = np.log(pw)
def nxt(X): Cc = X.T @ B.C1; Pc = (Cc + 1e-9) / (Cc + 1e-9).sum(1, keepdims=True); return X @ Pc
def G(D, S):                                             # words with no code (never seen in the window) fall back to all cells equally
    X = np.maximum(D, 0) * S; t = X.sum(1, keepdims=True); return np.where(t > 0, X / np.where(t > 0, t, 1), 1 / X.shape[1])
print(f"[{sc}] PART 1 | Kneser-Ney alone PPL {np.exp(-lw[te].mean()):.2f}\n  {'codes':32s} links T2 | dims | gain on unseen pairs | PPL"); PM = {}
for nm, cs in codes.items():
    o = []
    for D, S in cs:
        P = nxt(G(D, S)); PM.setdefault(nm, []).append(P); pm = P[B.p1, B.x]; L = max(np.arange(0, .61, .01), key=lambda l: np.log((1 - l) * pw + l * pm)[B.fit].mean()); lp = np.log((1 - L) * pw + L * pm); o.append((B.t2(D), M.pr(S[B.el]), (lp - lw)[pr].mean(), np.exp(-lp[te].mean())))
    m, s = np.mean(o, 0), np.std(o, 0); print(f"  {nm:32s} {m[0]:.3f}+-{s[0]:.3f} | {m[1]:5.1f} | {m[2]:+.3f} | {m[3]:.2f}", flush=True)
PM["plain bigram"] = [nxt(np.eye(V))]
print(f"[{sc}] PART 2 | Exp 24's evaluation words, its own scoring"); base = {}
for arm, fn in (("Exp 24 full", "full"), ("Exp 24 without its old hub", "silence_nohub")):
    z = np.load(f(f"exp24_{sc}_{fn}.npz")); ev = z["eval_ids"].astype(int); rs = np.maximum(z["rs"][:, 1:], 0) + .015; A = rs / rs.sum(1, keepdims=True); t = np.array([i for i in range(1, len(ev)) if ev[i] > 1]); x = ev[t] - 1; h = t < len(ev) // 2
    assert all(np.isfinite(P).all() for Ps in PM.values() for P in Ps)
    def sco(Q): q = Q[np.arange(len(t)), x]; rk = 1 + (Q > q[:, None]).sum(1) + .5 * ((Q == q[:, None]).sum(1) - 1); return rk, -np.log(q)
    rk, nl = sco(A[t]); print(f"  {arm:30s} alone{'':30s} T1 {100 * (rk <= 1).mean():5.2f}% T5 {100 * (rk <= 5).mean():5.2f}% PPL {np.exp(nl.mean()):.2f}")
    for nm in ("SPIKING HUB 256 (synapses)", "SPIKING HUB 256 (cells fired)", "rate hub 1024, both sides", "ATL-96 (Exp 24)", "random codes 256", "plain bigram", "exact statistics"):
        out = []; Ls = []
        for P in PM[nm]:
            H = P[ev[t - 1]][:, 1:]; H = H / H.sum(1, keepdims=True); R = np.zeros(len(t)); N = np.zeros(len(t))
            for a, b in ((h, ~h), (~h, h)): L = max(np.arange(0, 1., .02), key=lambda l: np.log((1 - l) * A[t][a, x[a]] + l * H[a, x[a]]).mean()); r, n = sco((1 - L) * A[t] + L * H); R[b], N[b] = r[b], n[b]; Ls.append(L)
            out.append((100 * (R <= 1).mean(), 100 * (R <= 5).mean(), np.exp(N.mean())))
        m = np.mean(out, 0); print(f"  {arm:30s} + {nm:33s} T1 {m[0]:5.2f}% T5 {m[1]:5.2f}% PPL {m[2]:.2f} (mix {np.mean(Ls):.2f})", flush=True)
