"""WHAT IS HAPPENING: semantic hub step 0 (docs/SPEC_semantic_step0.md).
- Defines "true" word similarity from 3.7M words of reference text that no model sees.
- Scores word-code matrices on three tests: similarity fidelity (T1), linking word pairs that never co-occur but share contexts (T2,
  the key test), and nearest neighbours (T3).
- Codes compared: the direct-statistics ceiling, simple Hebbian surrogate hubs (raw vs covariance, 96 vs 1024 units), Exp 24's
  ATL-96, and random codes.
Usage: python semantic/step0.py 16k|80k"""
import sys, re, numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "src")
from experiments.exp01_stm_ltm_plasticity import load_tinystories, CORPUS_PATH
def spearman(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b)); return float(np.corrcoef(ra, rb)[0, 1])
SCALE = sys.argv[1] if len(sys.argv) > 1 else "16k"; NTR = 16000 if SCALE == "16k" else 80000; NEV = 2500; POS = (-2, -1, 1, 2)
ids, vocab, w2i = load_tinystories(max_tokens=NTR + NEV, vocab_size=256); V = len(vocab); tr, ev = ids[:NTR], ids[NTR:]

def ref_ids():
    raw = open(CORPUS_PATH, encoding="utf-8").read()[600_000:]; out = []
    for st in raw.split("<|endoftext|>"):
        w = re.findall(r"[a-z]+", st.lower())
        if len(w) >= 40: out.extend(w2i.get(x, 0) for x in w); out.append(1)
    return np.array(out, dtype=np.int64)

def ctx_counts(s):
    C = np.zeros((V, len(POS), V))
    for k, o in enumerate(POS):
        a, b = (s[:-o], s[o:]) if o > 0 else (s[-o:], s[:o])
        np.add.at(C, (a, k, b), 1.0)
    return C.reshape(V, -1)

def ppmi(C):
    N = C.sum(); pw = C.sum(1, keepdims=True) / N; pc = C.sum(0, keepdims=True) / N
    with np.errstate(divide="ignore", invalid="ignore"): M = np.log((C / N) / (pw * pc))
    return np.where(np.isfinite(M) & (M > 0), M, 0.0)

def cos(X):
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12); return X @ X.T

def ri(C, d, cov, seed):
    r = np.random.default_rng(seed); T = np.zeros((len(POS) * V, d))
    for row in range(len(POS) * V):
        ix = r.choice(d, 10, replace=False); T[row, ix] = r.choice([-1.0, 1.0], 10)
    if not cov: return C @ T                                   # Hebbian: sum of neighbours' tags
    f = C.sum(0) + 1.0; nw = C.sum(1, keepdims=True); E = nw * (f / f.sum())[None, :]
    return ((C - E) / np.sqrt(f)[None, :]) @ T                 # co-activation minus chance, presynaptic frequency normalised

if __name__ == "__main__":
    R = ref_ids(); truth = cos(ppmi(ctx_counts(R))); Ctr = ctx_counts(tr)
    cnt = np.bincount(tr, minlength=V); elig = np.nonzero((cnt >= 20) & (np.arange(V) >= 2))[0]; E = len(elig)
    co = np.zeros((V, V))
    for o in range(1, 6): np.add.at(co, (tr[:-o], tr[o:]), 1); np.add.at(co, (tr[o:], tr[:-o]), 1)
    iu = np.triu_indices(E, 1); tv = truth[np.ix_(elig, elig)][iu]; hid = co[np.ix_(elig, elig)][iu] == 0
    th = tv[hid]; pos_m = th >= np.quantile(th, 0.9); neg_m = th <= np.quantile(th, 0.5)
    tt = truth[np.ix_(elig, elig)].copy(); np.fill_diagonal(tt, -9); top10 = np.argsort(-tt, 1)[:, :10]
    # payoff probe set
    seen = set(zip(tr[:-1].tolist(), tr[1:].tolist())); tn = truth.copy(); np.fill_diagonal(tn, -9); nb5 = np.argsort(-tn, 1)[:, :5]
    probe = [t for t in range(1, len(ev)) if ev[t - 1] >= 2 and ev[t] >= 2 and (ev[t - 1], ev[t]) not in seen and any((u, ev[t]) in seen for u in nb5[ev[t - 1]])]
    unseen = sum(1 for t in range(1, len(ev)) if (ev[t - 1], ev[t]) not in seen)
    print(f"[{SCALE}] reference text {len(R):,} tokens | eligible words {E} | eligible pairs {len(tv):,}, hidden (never within 5 tokens) {hid.sum():,} "
          f"| payoff probe set: {len(probe)} eval positions ({unseen} unseen bigrams in eval)")
    def score(name, X):
        S = cos(X)[np.ix_(elig, elig)]; sv = S[iu]; sh = sv[hid]; a, b = sh[pos_m], sh[neg_m]
        auc = (np.argsort(np.argsort(np.r_[a, b]))[:len(a)].sum() - len(a) * (len(a) - 1) / 2) / (len(a) * len(b))
        S2 = S.copy(); np.fill_diagonal(S2, -9); t5 = np.argsort(-S2, 1)[:, :5]
        ov = np.mean([len(set(t5[k]) & set(top10[k])) / 5 for k in range(E)])
        print(f"  {name:38s} T1 rho {spearman(sv, tv):+.3f} | T2 cross-context AUC {auc:.3f} | T3 top-5 in true top-10 {ov:.3f}", flush=True)
        return auc
    res = {"A direct statistics (ceiling)": score("A direct statistics (ceiling)", ppmi(Ctr))}
    for d in (96, 1024):
        for cov in (False, True):
            k = f"{'C covariance' if cov else 'B raw'} Hebbian surrogate d={d}"
            res[k] = score(k, ri(Ctr, d, cov, 0))
    try:
        z = np.load(f"semantic/atl96_{SCALE}.npz"); assert list(z["vocab"]) == list(vocab); res["D ATL-96"] = score("D ATL-96 (Exp 24, trained)", z["W_sens"])
    except FileNotFoundError: print("  D ATL-96: dump not ready yet")
    res["E random"] = score("E random codes (floor)", np.random.default_rng(0).normal(size=(V, 96)))
    best = max(v for k, v in res.items() if "surrogate" in k)
    print(f"[{SCALE}] best surrogate T2 AUC {best:.3f} -> hub can work on this data: {'YES' if best >= 0.70 else 'NO'}" +
          (f" | ATL-96 {res['D ATL-96']:.3f}: {'already does it' if res['D ATL-96'] >= best - 0.05 else 'upgrade justified'}" if "D ATL-96" in res else ""))
