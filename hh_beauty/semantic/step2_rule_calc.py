"""WHAT IS HAPPENING: a bigger hub does not help under the triplet rule but does under the idealised rule. Which ingredient makes the
difference? We add them one at a time to the triplet version (non-spiking hub, synapses kept >= 0 unless stated):
  f = bursts are smaller when the context word is very common;  s = each cell's average weight change is subtracted whenever a word is
  active ("minus chance": a cell that bursts for everything loses synapses);  neg = weights may go below zero (not biological)."""
import numpy as np, itertools
from multiprocessing import Pool
import step2_calc as S, meaning_arm as M
B = {}; C = {}
def build(n, nt, f, s, neg):
    src = S.src.replace("N, KA, VOC = 1024, 51, 256", f"N, KA, VOC = {n}, {round(n * .05)}, 256").replace("np.zeros((4, V, 10), np.int64)", f"np.zeros((4, V, {nt}), np.int64)").replace("np.random.permutation(N)[:10]", f"np.random.permutation(N)[:{nt}]")
    assert src.count(S.OLD) == 1
    src = src.replace(S.OLD, f"""            sc = 1 / np.sqrt(V * cnt[c] / (t + V)); win = topk(drive(A, B0, c0, w) - th + g * a, KA); b = np.zeros(N)
            for i in win: b[i] = {S.dw(5)} * {'sc' if f else '1.0'} if a[i] > 0 else {S.dw(2)}
            A[w] *= 1 - leak; A[w] += b {'- avg[p]' if s else ''}
            {'' if neg else 'A[w] = np.maximum(A[w], 0.0)'}
            avg[p] += (b - avg[p]) / min(t + 1.0, 2000.0)
"""); d = {}; exec(compile(src, "r", "exec"), d); return d
def run(j):
    n, nt, rule, right, ntr, sd = j
    if ntr not in B: B[ntr] = M.Bench(ntr)
    if j[:3] not in C: C[j[:3]] = build(n, nt, *rule)
    b = B[ntr]; D, F = C[j[:3]]["train"](b.tr, b.V, 0, 2., 0., 0., 0., right, sd); return j[:5], b.t2(D), b.t2(F)
if __name__ == "__main__":
    R = {"triplet": (0, 0, 0), "+ f": (1, 0, 0), "+ s": (0, 1, 0), "+ f + s": (1, 1, 0), "+ f + s + neg": (1, 1, 1)}
    G = [(n, nt, R[k], rt, ntr, sd) for (n, nt), k, rt, ntr, sd in itertools.product(((256, 10), (1024, 10), (1024, 40)), R, (False, True), (16000, 80000), (0, 1))]; o = {}; inv = {v: k for k, v in R.items()}
    with Pool(11) as P:
        for k, a, f in P.imap_unordered(run, G, chunksize=1): o.setdefault(k, []).append((a, f))
    print("cells, contacts, rule | left 16k, 80k | both sides 16k, 80k  (synapses / cells fired)")
    for (n, nt), k in itertools.product(((256, 10), (1024, 10), (1024, 40)), R): print(f"{n:4d} {nt:2d} {k:14s} | " + " | ".join(", ".join("{:.3f}/{:.3f}".format(*np.mean(o[n, nt, R[k], rt, ntr], 0)) for ntr in (16000, 80000)) for rt in (False, True)))
