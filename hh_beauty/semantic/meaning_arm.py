"""WHAT IS HAPPENING: meaning arm, step 1 (docs/SPEC_meaning_arm_step1.md).
- A sheet of 1024 rate cells learns a code for each word while reading text once.
- Context predicts which cells should fire (apical); the word drives its own cells (basal); cells that get both burst, and bursts
  move the word's synapses onto them. Words that fit the same contexts therefore end up on the same cells.
- We compare predictions fixed at birth (F), fixed wiring from learned states (S), learned predictions (J, the JEPA arm), and J
  without the anti-collapse parts (N).
Usage: python semantic/meaning_arm.py toy | tune | test 16k|80k"""
import sys, re, json, os, time, numpy as np
from collections import Counter
from multiprocessing import Pool
from numba import njit
from scipy.stats import rankdata
HERE = os.path.dirname(os.path.abspath(__file__)); CORPUS = os.path.join(HERE, "..", "data", "tinystories", "TinyStories-valid.txt")
N, KA, VOC = 1024, 51, 256; NPROBE = 200_000

@njit(cache=False)
def topk(u, k):
    return np.argsort(-u)[:k]

@njit(cache=False)
def unit(x):
    n = np.sqrt((x * x).sum()); return x / n if n > 0 else x

@njit(cache=False)
def drive(A, B0, c0, w):                                  # normalised basal drive of word w
    n = np.sqrt((A[w] * A[w]).sum())
    return B0[w] if n == 0 else c0 * B0[w] + A[w] / n

@njit(cache=False)
def train(tr, V, variant, g, leak, c0, m, right, seed):   # variant 0 F, 1 S, 2 J, 3 N (J without anti-collapse parts)
    np.random.seed(seed); anti = variant != 3
    B0 = np.zeros((V, N)); tag = np.zeros((4, V, 10), np.int64); W0 = np.zeros((4, N, 2), np.int64)
    for w in range(V): B0[w, np.random.permutation(N)[:KA]] = 1 / np.sqrt(KA)
    for p in range(4):
        for w in range(V): tag[p, w] = np.random.permutation(N)[:10]
        for i in range(N): W0[p, i] = np.random.permutation(N)[:2]
    W = np.zeros((4, N, N)) if variant >= 2 else np.zeros((4, 1, 1))
    A = np.zeros((V, N)); th = np.zeros(N); rate = np.full(N, KA / N); avg = np.zeros((4, N)); cnt = np.ones(V)
    for t in range(len(tr)):
        cnt[tr[t]] += 1
        for p in range(4):                                # 0: -2, 1: -1, 2: +1, 3: +2 (position of the context word)
            if p >= 2 and not right: continue
            d = 2 if p in (0, 3) else 1
            if t - d < 0: continue
            if p < 2: w, c = tr[t], tr[t - d]             # current word learns from the word before
            else: w, c = tr[t - d], tr[t]                 # still-tagged earlier word learns from the word after
            a = np.zeros(N); cc = topk(drive(A, B0, c0, c) - th, KA) if variant >= 1 else tag[p, c]
            if variant == 0:
                for j in tag[p, c]: a[j] += 1.0
            else:
                for i in cc:
                    for j in W0[p, i]: a[j] += 1.0
            a = unit(a)
            if variant >= 2:
                aL = np.zeros(N)
                for i in cc: aL += W[p, i]
                a = unit((1 - m) * a + m * unit(np.maximum(aL, 0.0)))
            win = topk(drive(A, B0, c0, w) - th + g * a, KA)
            sc = 1 / np.sqrt(V * cnt[c] / (t + V)) if anti else 1.0
            b = np.zeros(N)
            for i in win: b[i] = sc * a[i]
            A[w] *= 1 - leak; A[w] += b
            if anti: A[w] -= avg[p]; avg[p] += (b - avg[p]) / min(t + 1.0, 2000.0)
            if variant >= 2:
                y = np.zeros(N); y[topk(drive(A, B0, c0, w) - th, KA)] = 1.0   # target = word-driven state, never the prediction itself
                if anti: y -= rate
                for i in cc: W[p, i] += 0.02 * (y - W[p, i])
            if p == 1:
                f = np.zeros(N); f[win] = 1.0; rate += 0.001 * (f - rate)
                if anti: th += 1e-4 * (f - KA / N)
    D = np.zeros((V, N)); S = np.zeros((V, N))
    for w in range(V): D[w] = drive(A, B0, c0, w); S[w, topk(D[w] - th, KA)] = 1.0
    return D, S
VAR = {"F": 0, "S": 1, "J": 2, "N": 3}

def load(ntr):
    raw = open(CORPUS, encoding="utf-8").read(); toks = []   # same tokenizer and vocabulary as exp01.load_tinystories
    for st in [s.strip() for s in raw[:600_000].split("<|endoftext|>") if s.strip()]:
        w = re.findall(r"[a-z]+", st.lower())
        if len(w) < 40: continue
        toks.extend(w); toks.append("<eos>")
        if len(toks) >= ntr + 2500: break
    toks = toks[:ntr + 2500]; vocab = ["<unk>", "<eos>"] + [w for w, _ in Counter(t for t in toks if t != "<eos>").most_common(VOC - 2)]
    w2i = {w: i for i, w in enumerate(vocab)}; tr = np.array([w2i.get(t, 0) for t in toks[:ntr]], np.int64); out = []
    for st in raw[600_000:].split("<|endoftext|>"):
        w = re.findall(r"[a-z]+", st.lower())
        if len(w) >= 40: out.extend(w2i.get(x, 0) for x in w); out.append(1)
    R = np.array(out, np.int64); return tr, R[:-NPROBE], R[-NPROBE:], vocab

def ctx(s, V):
    C = np.zeros((V, 4, V))
    for k, o in enumerate((-2, -1, 1, 2)):
        a, b = (s[:-o], s[o:]) if o > 0 else (s[-o:], s[:o]); np.add.at(C, (a, k, b), 1.0)
    return C.reshape(V, -1)
def ppmi(C):
    n = C.sum()
    with np.errstate(divide="ignore", invalid="ignore"): M = np.log(C * n / (C.sum(1, keepdims=True) * C.sum(0, keepdims=True)))
    return np.where(np.isfinite(M) & (M > 0), M, 0.0)
def cos(X): X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12); return X @ X.T
def keep(X, k): S = np.zeros_like(X); np.put_along_axis(S, np.argsort(-X, 1)[:, :k], 1.0, 1); return S
def auc(a, b): r = rankdata(np.r_[a, b]); return (r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))
def pr(S): e = np.linalg.eigvalsh(np.cov(S.T)) if S.shape[0] > S.shape[1] else np.linalg.eigvalsh(np.cov(S)); e = np.maximum(e, 0); return e.sum() ** 2 / (e ** 2).sum()

class Bench:
    def __init__(s, ntr):
        s.tr, ref, s.pt, s.vocab = load(ntr); V = s.V = len(s.vocab); tr = s.tr; s.truthX = ppmi(ctx(ref, V)); s.truth = cos(s.truthX)
        cnt = np.bincount(tr, minlength=V); s.el = np.nonzero((cnt >= 20) & (np.arange(V) >= 2))[0]; co = np.zeros((V, V))
        for o in range(1, 6): np.add.at(co, (tr[:-o], tr[o:]), 1); np.add.at(co, (tr[o:], tr[:-o]), 1)
        s.iu = np.triu_indices(len(s.el), 1); ix = np.ix_(s.el, s.el); s.hid = co[ix][s.iu] == 0; th = s.truth[ix][s.iu][s.hid]
        s.pos, s.neg = th >= np.quantile(th, .9), th <= np.quantile(th, .5)
        s.C1 = np.zeros((V, V)); np.add.at(s.C1, (tr[:-1], tr[1:]), 1); T = s.truth.copy(); np.fill_diagonal(T, -9); nb = np.argsort(-T, 1)[:, :5]
        p1, x = s.pt[1:-1], s.pt[2:]; p2 = s.pt[:-2]; seen = s.C1 > 0
        s.x, s.p1 = x, p1; s.probe = (p1 >= 2) & (x >= 2) & ~seen[p1, x] & seen[nb[p1], x[:, None]].any(1)
        C2 = np.zeros((V, V, V), np.float32); np.add.at(C2, (tr[:-2], tr[1:-1], tr[2:]), 1); U = (cnt + 1.0) / (cnt + 1).sum()
        n1 = s.C1.sum(1); pb = n1[p1] / (n1[p1] + 5) * s.C1[p1, x] / np.maximum(n1[p1], 1) + 5 / (n1[p1] + 5) * U[x]
        n2 = C2.sum(2)[p2, p1]; s.pw = n2 / (n2 + 5) * C2[p2, p1, x] / np.maximum(n2, 1) + 5 / (n2 + 5) * pb
        s.h = len(x) // 2; s.fit = np.arange(len(x)) < s.h
    def t2(s, X): v = cos(X)[np.ix_(s.el, s.el)][s.iu][s.hid]; return auc(v[s.pos], v[s.neg])
    def next_lp(s, S):
        Cc = S.T @ s.C1; Pc = (Cc + 1e-9) / (Cc + 1e-9).sum(1, keepdims=True); pm = ((S @ Pc) / S.sum(1, keepdims=True))[s.p1, s.x]
        L = max(np.arange(0, .96, .05), key=lambda l: np.log((1 - l) * s.pw + l * pm)[s.fit].mean())
        return np.log((1 - L) * s.pw + L * pm), L
    def report(s, name, D, S):
        lp, L = s.next_lp(S); te = ~s.fit; lw = np.log(s.pw)
        r = dict(t2=s.t2(D), t2_fired=s.t2(S), pr=pr(S[s.el]), maxshare=float(S[s.el].mean(0).max()), L=float(L), probe_gain=float((lp - lw)[te & s.probe].mean()),
                 ppl=float(np.exp(-lp[te].mean())))
        print(f"  {name:26s} T2 {r['t2']:.3f} (fired {r['t2_fired']:.3f}) | dims {r['pr']:6.1f} | busiest cell {r['maxshare']:.2f} | mix L {L:.2f} | probe gain {r['probe_gain']:+.3f} nats | PPL {r['ppl']:.2f}", flush=True)
        return r, lp

def toy():
    r = np.random.default_rng(0); P = r.dirichlet(np.full(8, .3), 8); c = 0; s = []
    for _ in range(16000): c = r.choice(8, p=P[c]); s.append(c * 10 + r.integers(10))
    s = np.array(s, np.int64); cl = np.arange(80) // 10; iu = np.triu_indices(80, 1); same = cl[iu[0]] == cl[iu[1]]
    for k in VAR:
        D, S = train(s, 80, VAR[k], 2.0, 0.003, 0.3, 0.6, True, 0); v = cos(D)[iu]; print(f"  toy {k}: same-class AUC {auc(v[same], v[~same]):.3f} | dims {pr(S):.1f}", flush=True)

BT = None
def _init(ntr): global BT; BT = Bench(ntr)
def _tune(a): k, g, l, c0, m = a; D, S = train(BT.tr, BT.V, VAR[k], g, l, c0, m, True, 100); return k, g, l, c0, m, BT.t2(D)
def _run(a):
    k, p, right, sd = a; D, S = train(BT.tr, BT.V, VAR[k], p[0], p[1], p[2], p[3], right, sd); return k, right, sd, D, S

if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "toy": toy()
    if mode == "tune":
        jobs = [(k, g, l, c0, m) for k in "FSJ" for g in (.5, 2., 8.) for l in (0., .003, .01) for c0 in (0., .3, 1.) for m in ((.3, .6, 1.) if k == "J" else (0.,))]
        with Pool(11, _init, (16000,)) as P: res = P.map(_tune, jobs, chunksize=1)
        best = {}
        for k in "FSJ":
            rs = sorted([r for r in res if r[0] == k], key=lambda r: -r[5]); best[k] = rs[0][1:5]
            print(f"{k}: best T2 {rs[0][5]:.3f} at g,leak,c0,m={rs[0][1:5]} | median {np.median([r[5] for r in rs]):.3f} | next {[(r[1:5], round(r[5], 3)) for r in rs[1:4]]}", flush=True)
        best["N"] = best["J"]; json.dump(best, open(os.path.join(HERE, "meaning_arm_params.json"), "w"))
    if mode == "test":
        sc = sys.argv[2]; best = json.load(open(os.path.join(HERE, "meaning_arm_params.json"))); B = Bench(16000 if sc == "16k" else 80000); te = ~B.fit
        print(f"[{sc}] probe positions, scoring half: {(te & B.probe).sum()} of {te.sum()} | word arm alone PPL {np.exp(-np.log(B.pw[te]).mean()):.2f}, on probe logP {np.log(B.pw[te & B.probe]).mean():.3f}")
        Xa = ppmi(ctx(B.tr, B.V)); B.report("exact train statistics", Xa, keep(Xa, KA)); B.report("true similarity (cheat)", B.truthX, keep(B.truthX, KA))
        rn = np.random.default_rng(0).random((B.V, N)); B.report("random codes", rn - .5, keep(rn, KA))
        z = np.load(os.path.join(HERE, f"atl96_{sc}.npz")); assert list(z["vocab"]) == B.vocab; B.report("ATL-96 (Exp 24)", z["W_sens"], keep(z["W_sens"], 5))
        jobs = [(k, best[k], True, sd) for k in "FSJN" for sd in range(5)] + [(k, best[k], False, sd) for k in "FJ" for sd in range(5)]
        with Pool(8, _init, (16000 if sc == "16k" else 80000,)) as P: out = P.map(_run, jobs, chunksize=1)
        R, LP = {}, {}
        for k, right, sd, D, S in out:
            nm = k + ("" if right else " left-only"); r, lp = B.report(f"{nm} seed {sd}", D, S); R.setdefault(nm, []).append(r); LP.setdefault(nm, []).append(lp)
        print("MEANS"); 
        for nm in R: print(f"  {nm:12s} " + " | ".join(f"{q} {np.mean([r[q] for r in R[nm]]):.3f}+-{np.std([r[q] for r in R[nm]]):.3f}" for q in ("t2", "t2_fired", "pr", "maxshare", "probe_gain", "ppl")))
        rng = np.random.default_rng(1); sel = te & B.probe; lw = np.log(B.pw)
        def boot(d): b = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]); return d.mean(), float((b <= 0).mean())
        MF, MJ = np.mean(LP["F"], 0), np.mean(LP["J"], 0); dj = [a["t2"] - b["t2"] for a, b in zip(R["J"], R["F"])]
        pF, pJ = (np.mean([r["pr"] for r in R[k]]) for k in "FJ"); d, p = boot((MJ - MF)[sel]); dF, pFw = boot((MF - lw)[sel]); dJ, pJw = boot((MJ - lw)[sel]); pw = np.exp(-lw[te].mean())
        print(f"M1 no collapse: {'PASS' if pJ >= .5 * pF else 'FAIL'} (dims J {pJ:.1f} vs F {pF:.1f})")
        print(f"M2 links: {'PASS' if np.mean(dj) >= .01 and sum(x > 0 for x in dj) >= 4 else 'FAIL'} (J-F {np.mean(dj):+.3f}; per seed {[round(float(x), 3) for x in dj]})")
        print(f"M3 payoff: {'PASS' if d > 0 and p < .05 else 'FAIL'} (J-F {d:+.4f} nats, p {p:.4f}) | vs word arm: F {dF:+.3f} (p {pFw:.4f}), J {dJ:+.3f} (p {pJw:.4f})")
        print(f"M4 no harm: F {'PASS' if np.mean([r['ppl'] for r in R['F']]) <= pw else 'FAIL'}, J {'PASS' if np.mean([r['ppl'] for r in R['J']]) <= pw else 'FAIL'} (word arm {pw:.2f})")
