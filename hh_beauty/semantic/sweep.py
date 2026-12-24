"""WHAT IS HAPPENING: forward-sweep surrogate (docs/SPEC_semantic_step0.md, addendum).
- Each word owns a column of K cells, and which cell fires depends on what came before, so "a" after "bought" and "a" after
  "flew" are different cells.
- Hebbian links from cell to next cell are learned on the train text.
- At eval, activity spreads forward 3 steps at once from the current word, with inhibition keeping the 64 strongest cells. We
  check whether the true words at t+1, t+2, t+3 are pre-activated, and whether the sweep's paths mix branches ("flew a dog").
Usage: python semantic/sweep.py 16k|80k"""
import sys, numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "src")
from experiments.exp01_stm_ltm_plasticity import load_tinystories
SCALE = sys.argv[1] if len(sys.argv) > 1 else "16k"; NTR = 16000 if SCALE == "16k" else 80000; NEV = 2500; KW = 64; STEPS = 3
ids, vocab, w2i = load_tinystories(max_tokens=NTR + NEV, vocab_size=256); V = len(vocab); tr, ev = ids[:NTR].astype(int), ids[NTR:].astype(int)
POS = np.arange(1, len(ev) - STEPS)                       # eval positions t with t-1 and t+3 inside eval

def train_cells(K):
    T = np.zeros((V * K, V * K), np.float32); use = np.zeros(V * K); prev = None
    for w in tr:
        cells = np.arange(w * K, w * K + K)
        if prev is not None and T[prev, cells].max() > 0: c = cells[np.argmax(T[prev, cells])]
        else: c = cells[np.argmin(use[cells])]           # nothing predicted: recruit this word's least-used cell
        if prev is not None: T[prev, c] += 1.0           # Hebbian: previous cell -> current cell
        use[c] += 1; prev = c
    return T, use

def eval_states(K, T, use):
    S = np.zeros((len(ev), V * K), np.float32); a = None
    for t, w in enumerate(ev):
        cells = np.arange(w * K, w * K + K); s = np.zeros(V * K, np.float32)
        p = (a @ T)[cells] if a is not None else np.zeros(K)
        if p.max() > 0: s[cells] = p / p.sum()           # predicted cells of the arriving word become active
        else:                                            # no prediction: whole column bursts (used cells)
            u = cells[use[cells] > 0] if (use[cells] > 0).any() else cells; s[u] = 1.0 / len(u)
        S[t] = s; a = s
    return S

def kwta(X, k):
    if X.shape[1] <= k: return X
    thr = -np.partition(-X, k - 1, axis=1)[:, k - 1:k]; X = np.where(X >= thr, X, 0.0); return X / (X.sum(1, keepdims=True) + 1e-12)

def ranks(scores, true):                                 # 1-based rank of the true word, ties count against
    return (scores > scores[np.arange(len(true)), true][:, None]).sum(1) + 1

def sweep(K):
    T, use = train_cells(K); Tn = T / (T.sum(1, keepdims=True) + 1e-12); S = eval_states(K, T, use)
    X = S[POS]; R = {}
    for k in range(1, STEPS + 1):
        X = kwta(X @ Tn, KW); W = X.reshape(len(POS), V, K).sum(2); R[k] = ranks(W, ev[POS + k])
    # branch mixing: beam over cells, top 10 distinct 3-word paths, share never seen as a 4-gram in train
    succ = np.argsort(-Tn, 1)[:, :10]; mix = []
    for t in POS[::5]:
        s = S[t]; beam = [(s[c], (c,)) for c in np.argsort(-s)[:10] if s[c] > 0]
        for _ in range(STEPS):
            nb = [(p * Tn[path[-1], c], path + (c,)) for p, path in beam for c in succ[path[-1]] if Tn[path[-1], c] > 0]
            beam = sorted(nb, key=lambda z: -z[0])[:30]
        seen_paths, out = set(), []
        for p, path in beam:
            wp = tuple(c // K for c in path[1:])
            if wp not in seen_paths: seen_paths.add(wp); out.append(wp)
            if len(out) == 10: break
        mix += [(ev[t],) + wp not in G4 for wp in out]
    return R, float(np.mean(mix)), int((use > 0).sum())

def count_baseline():
    R = {}
    for k in range(1, STEPS + 1):
        a, b, x = tr[:-k - 1], tr[1:-k], tr[k + 1:]
        C2 = np.zeros((V, V, V), np.float32); np.add.at(C2, (a, b, x), 1)
        C1 = np.zeros((V, V), np.float32); np.add.at(C1, (tr[:-k], tr[k:]), 1); U = np.bincount(tr, minlength=V) + 1.0; U /= U.sum()
        pa, pb = ev[POS - 1], ev[POS]; c2 = C2[pa, pb]; c1 = C1[pb]; n2 = c2.sum(1, keepdims=True); n1 = c1.sum(1, keepdims=True)
        p1 = n1 / (n1 + 5) * c1 / np.maximum(n1, 1) + 5 / (n1 + 5) * U; P = n2 / (n2 + 5) * c2 / np.maximum(n2, 1) + 5 / (n2 + 5) * p1
        R[k] = ranks(P, ev[POS + k])
    return R

G4 = set(zip(tr[:-3].tolist(), tr[1:-2].tolist(), tr[2:-1].tolist(), tr[3:].tolist()))
if __name__ == "__main__":
    rng = np.random.default_rng(0); res = {}
    def line(name, R, mix=None, extra=""):
        print(f"  {name:22s} " + " | ".join(f"t+{k}: R@10 {np.mean(R[k] <= 10):.3f} MRR {np.mean(1 / R[k]):.3f}" for k in R) +
              (f" | branch mixing {mix:.3f}" if mix is not None else "") + extra, flush=True)
    print(f"[{SCALE}] eval positions {len(POS)} | 64-cell inhibition | branch mixing on every 5th position")
    RB = count_baseline(); line("count baseline", RB)
    for K in (1, 4, 16):
        R, mix, used = sweep(K); res[K] = (R, mix); line(f"context cells K={K}", R, mix, f" | cells used {used}")
    def boot_p(d):                                        # one-sided: P(mean improvement <= 0)
        m = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]); return float((m <= 0).mean())
    p = {k: boot_p((res[16][0][k] <= 10).astype(float) - (res[1][0][k] <= 10)) for k in (2, 3)}
    w1 = all(np.mean(res[16][0][k] <= 10) > np.mean(res[1][0][k] <= 10) and p[k] < 0.05 for k in (2, 3))
    best = max((4, 16), key=lambda K: np.mean([np.mean(res[K][0][k] <= 10) for k in (2, 3)]))
    gap = {k: np.mean(RB[k] <= 10) - np.mean(res[best][0][k] <= 10) for k in (2, 3)}
    print(f"[{SCALE}] W1 context cells beat word-level spreading at t+2,t+3: {'PASS' if w1 else 'FAIL'} (bootstrap p {p[2]:.4f}, {p[3]:.4f})")
    print(f"[{SCALE}] W2 best K={best} within 0.05 of counting: {'PASS' if all(g <= 0.05 for g in gap.values()) else 'FAIL'} (gap t+2 {gap[2]:+.3f}, t+3 {gap[3]:+.3f})")
    print(f"[{SCALE}] W3 branch mixing K={best} <= half of K=1: {'PASS' if res[best][1] <= 0.5 * res[1][1] else 'FAIL'} ({res[best][1]:.3f} vs {res[1][1]:.3f})")
