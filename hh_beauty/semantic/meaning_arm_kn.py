"""WHAT IS HAPPENING: step 1 follow-up (amendment 2). Re-scores the same word codes against a strong word arm (Kneser-Ney trigram),
with cells firing either all-or-none or at graded rates. Usage: python semantic/meaning_arm_kn.py 16k|80k"""
import sys, json, os, numpy as np
from multiprocessing import Pool
import meaning_arm as M
def kn(tr, V, d=.75):
    C3 = np.zeros((V, V, V), np.float32); np.add.at(C3, (tr[:-2], tr[1:-1], tr[2:]), 1); C2 = C3.sum(0)
    cu = (C2 > 0).sum(0).astype(float); U = .99 * cu / cu.sum() + .01 / V                       # continuation unigram
    cb = (C3 > 0).sum(0).astype(float); n = cb.sum(1, keepdims=True)                           # continuation bigram
    B = np.where(n > 0, np.maximum(cb - d, 0) / np.maximum(n, 1) + d * (cb > 0).sum(1, keepdims=True) / np.maximum(n, 1) * U, U)
    n3 = C3.sum(2, keepdims=True); return np.where(n3 > 0, np.maximum(C3 - d, 0) / np.maximum(n3, 1) + d * (C3 > 0).sum(2, keepdims=True) / np.maximum(n3, 1) * B[None], B[None])
def grade(D, S): X = np.maximum(D, 0) * S; z = X.sum(1) == 0; X[z] = S[z]; return X / X.sum(1, keepdims=True)
if __name__ == "__main__":
    sc = sys.argv[1]; ntr = 16000 if sc == "16k" else 80000; B = M.Bench(ntr); best = json.load(open(os.path.join(M.HERE, "meaning_arm_params.json")))
    K = kn(B.tr, B.V); assert np.allclose(K.sum(2), 1, atol=1e-3); pw = K[B.pt[:-2], B.p1, B.x].astype(float); te = ~B.fit; pr = te & B.probe; lw = np.log(pw); LP = {}
    print(f"[{sc}] Kneser-Ney word arm alone: PPL {np.exp(-lw[te].mean()):.3f}, probe logP {lw[pr].mean():.3f} ({pr.sum()} probe positions)")
    def score(X):
        Cc = X.T @ B.C1; Pc = (Cc + 1e-9) / (Cc + 1e-9).sum(1, keepdims=True); pm = (X @ Pc)[B.p1, B.x]
        L = max(np.arange(0, .61, .01), key=lambda l: np.log((1 - l) * pw + l * pm)[B.fit].mean()); return np.log((1 - L) * pw + L * pm), L
    codes = {}; add = lambda nm, D, k: codes.setdefault(nm, []).append((D, M.keep(D, k)))
    add("exact statistics", M.ppmi(M.ctx(B.tr, B.V)), 51); add("true similarity (cheat)", B.truthX, 51)
    add("ATL-96", np.load(os.path.join(M.HERE, f"atl96_{sc}.npz"))["W_sens"], 5)
    for sd in range(5): add("random codes", np.random.default_rng(sd).random((B.V, M.N)), 51)
    with Pool(8, M._init, (ntr,)) as P:
        for k, _, sd, D, S in P.map(M._run, [(k, best[k], True, sd) for k in "FJ" for sd in range(5)], chunksize=1): codes.setdefault(k, []).append((D, S))
    codes["plain bigram, no sharing"] = [(np.eye(B.V), np.eye(B.V))]
    for ro in ("binary", "graded"):
        print(f" readout: {ro}")
        for nm, cs in codes.items():
            o = [score(grade(D, S) if ro == "graded" else S / S.sum(1, keepdims=True)) for D, S in cs]; lp = np.mean([a for a, _ in o], 0); LP[ro, nm] = lp
            print(f"  {nm:26s} L {np.mean([l for _, l in o]):.2f} | probe gain {(lp - lw)[pr].mean():+.3f} | PPL {np.exp(-lp[te].mean()):.3f}", flush=True)
    rng = np.random.default_rng(1)
    def boot(d): b = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]); return f"{'PASS' if d.mean() > 0 and (b <= 0).mean() < .05 else 'FAIL'} ({d.mean():+.4f} nats, p {(b <= 0).mean():.4f})"
    F, J, Rn = (LP["graded", k] for k in ("F", "J", "random codes"))
    print("H1 F > word arm on probe:", boot((F - lw)[pr])); print("H2 F > random codes on probe:", boot((F - Rn)[pr])); print("H3 F > word arm overall:", boot((F - lw)[te]))
    print("reported: J > F on probe:", boot((J - F)[pr]), "| J > F overall:", boot((J - F)[te]), "| F > random overall:", boot((F - Rn)[te]))
