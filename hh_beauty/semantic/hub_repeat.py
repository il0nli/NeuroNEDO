"""WHAT IS HAPPENING: does repetition help the spiking hub keep its word links? The same 16k words are read once, with each sentence
five times in a row, or as the whole text five times over, and compared with 80k words of new text. Each at three learning rates,
because repetition only adds up if one encounter does not overwrite the last. A second hub learns from the words that follow.
Usage: HUB_FMIN=1 python semantic/hub_repeat.py"""
import os, re, sys, json, numpy as np
from multiprocessing import Pool
import hub_net as H, meaning_arm as M
over = json.load(open(os.path.join(M.HERE, "hub_params.json"))); wie = over.pop("wie"); ntag = over.pop("ntag"); Z = {}
def setup():
    if Z: return
    B = M.Bench(16000); w2i = {w: i for i, w in enumerate(B.vocab)}; toks, end = [], []          # same token stream as load(), plus sentence ends
    for st in [s.strip() for s in open(M.CORPUS, encoding="utf-8").read()[:600_000].split("<|endoftext|>") if s.strip()]:
        t = re.findall(r"[a-z]+|[.!?]", st.lower()); w = [x for x in t if x not in ".!?"]
        if len(w) < 40: continue
        for x in t:
            if x in ".!?":
                if end: end[-1] = True
            else: toks.append(w2i.get(x, 0)); end.append(False)
        toks.append(1); end.append(True)
        if len(toks) >= 82500: break
    full = np.array(toks[:80000], np.int64); end = np.array(end[:80000]); assert (full[:16000] == B.tr).all()
    bef = H.before(full); aft = np.stack([np.r_[full[1:], -1], np.r_[full[2:], -1, -1]], 1).astype(np.int64); co = np.zeros((B.V, B.V), bool)
    for o in range(1, 6): co[full[:-o], full[o:]] = True; co[full[o:], full[:-o]] = True
    ix = np.ix_(B.el, B.el); B.hid = ~co[ix][B.iu]; th = B.truth[ix][B.iu][B.hid]; B.pos, B.neg = th >= np.quantile(th, .9), th <= np.quantile(th, .5)
    T = B.truth[ix].copy(); np.fill_diagonal(T, -9); Z.update(B=B, full=full, bef=bef, aft=aft, top10=np.argsort(-T, 1)[:, :10], cuts=np.split(np.arange(16000), np.nonzero(end[:15999])[0] + 1))
def order(kind):
    if kind == "once": return np.arange(16000)
    if kind == "new text": return np.arange(80000)
    if kind == "spaced x5": return np.tile(np.arange(16000), 5)
    return np.concatenate([np.tile(c, 5) for c in Z["cuts"]])
def measures(X):
    B = Z["B"]; S = M.cos(X)[np.ix_(B.el, B.el)]; np.fill_diagonal(S, -9); t5 = np.argsort(-S, 1)[:, :5]; nn = np.mean([len(set(a) & set(b)) / 5 for a, b in zip(t5, Z["top10"])]); return B.t2(X), nn
def go(a):
    kind, lr, side, sd = a; setup(); B = Z["B"]; V = B.V; ix = order(kind); s = Z["full"][ix]; ctx = Z["bef" if side == "before" else "aft"][ix]; prm = dict(H.PRM, **over); prm["lr"] = lr
    W, Wie, tag, ibg = H.birth(V, sd + (0 if side == "before" else 500), ntag, prm, spread=.2); Wie[:] = wie; T = H.table(); P = tuple(float(x) for x in prm.values()); tr, snap, n = [], [], np.zeros(V); rt = None
    for k in range(0, len(s), 2000):
        q = s[k:k + 2000]; o, pv, vm = H.run_ctx(q, ctx[k:k + 2000], V, W, Wie, tag, ibg, T, P, True, True, k); np.add.at(n, q, 1); snap.append((n.copy(), np.argsort(-W, 1)[:, :13])); rt = (o.mean() / .15, (o > 0).mean(0).max())
        if (k + 2000) % 16000 == 0: tr.append(B.t2(W))
    ov = []                                                                # memory: overlap of the 13 strongest synapses after 15-25 further encounters
    for i in range(len(snap)):
        for j in range(i + 1, min(i + 12, len(snap))):
            d = snap[j][0] - snap[i][0]; ov += [len(set(snap[i][1][w]) & set(snap[j][1][w])) / 13 for w in B.el if 15 <= d[w] <= 25 and snap[i][0][w] >= 10]
    np.savez(os.path.join(M.HERE, "repeat", f"{kind.replace(' ', '_')}_lr{lr:g}_{side}_s{sd}.npz"), W=W, vocab=np.array(B.vocab)); return a, W, measures(W), tr, float(np.mean(ov)) if ov else np.nan, rt
def gain(X):
    B = Z["B"]; S = M.keep(X, 13 * X.shape[1] // 256); G = X * S; G = G / G.sum(1, keepdims=True); Cc = G.T @ B.C1; Pc = (Cc + 1e-9) / (Cc + 1e-9).sum(1, keepdims=True); pm = (G @ Pc)[B.p1, B.x]; pw = Z["pw"]; te = ~B.fit
    L = max(np.arange(0, .61, .01), key=lambda l: np.log((1 - l) * pw + l * pm)[B.fit].mean()); return (np.log((1 - L) * pw + L * pm) - np.log(pw))[te & B.probe].mean()
if __name__ == "__main__":
    assert H.FMIN == 1.; os.makedirs(os.path.join(M.HERE, "repeat"), exist_ok=True); setup(); B = Z["B"]; from meaning_arm_kn import kn
    Z["pw"] = kn(B.tr, B.V)[B.pt[:-2], B.p1, B.x].astype(float); K = ("once", "massed x5", "spaced x5", "new text"); LR = (8., 2., .5); SD = (30, 31); W = {}; R = {}
    print(f"sentences {len(Z['cuts'])}, hidden pairs {B.hid.sum()} | same words for all arms; ATL-96 trained on 16k: links {measures(np.load(os.path.join(M.HERE, 'atl96_16k.npz'))['W_sens'])[0]:.3f}, neighbours {measures(np.load(os.path.join(M.HERE, 'atl96_16k.npz'))['W_sens'])[1]:.3f}", flush=True)
    jobs = sorted([(k, l, sid, sd) for k in K for l in LR for sid in ("before", "after") for sd in SD], key=lambda j: j[0] == "once")
    with Pool(11) as P:
        for a, w, m, tr, ov, rt in P.imap_unordered(go, jobs, chunksize=1): W[a] = w; R[a] = (m, ov); print(f"{a[0]:10s} rate {a[1]:g} {a[2]:6s} seed {a[3]} | links {m[0]:.3f}, neighbours {m[1]:.3f} | memory {ov:.2f} | {rt[0]:.2f} Hz, busiest {rt[1]:.2f} | links after each 16k: " + " ".join(f"{x:.3f}" for x in tr), flush=True)
    unit = lambda X: X / np.linalg.norm(X, axis=1, keepdims=True); S = {}
    print("\nSUMMARY (2 seeds)  schedule, rate | before-word hub: links, neighbours, unseen-pair gain, memory | after-word hub: links | both joined: links, neighbours, gain")
    for k in K:
        for l in LR:
            b = [R[k, l, "before", s] for s in SD]; J = [np.hstack([unit(W[k, l, "before", s]), unit(W[k, l, "after", s])]) for s in SD]; mj = [measures(x) for x in J]; S[k, l] = ([x[0][0] for x in b], [x[0] for x in mj], np.nanmean([x[1] for x in b]))
            print(f"{k:10s} {l:4g} | {np.mean(S[k, l][0]):.3f} {np.mean([x[0][1] for x in b]):.3f} {np.mean([gain(W[k, l, 'before', s]) for s in SD]):+.3f} {S[k, l][2]:.2f} | {np.mean([R[k, l, 'after', s][0][0] for s in SD]):.3f} | {np.mean(S[k, l][1]):.3f} {np.mean([x[1] for x in mj]):.3f} {np.mean([gain(x) for x in J]):+.3f}", flush=True)
    r = np.random.default_rng(0).random((B.V, 256)); print(f"random codes: unseen-pair gain {gain(r):+.3f} | exact statistics {gain(np.pad(M.ppmi(M.ctx(B.tr, B.V)), ((0, 0), (0, 0)))):+.3f}")
    o = max(LR, key=lambda l: np.mean(S["once", l][0])); rp = max([(k, l) for k in K[1:3] for l in LR], key=lambda q: np.mean(S[q][0])); d = np.array(S[rp][0]) - S["once", o][0]; sp = [np.mean(S["spaced x5", l][0]) - np.mean(S["massed x5", l][0]) for l in LR]
    print(f"R1 repetition helps: {'PASS' if (d >= .02).all() else 'FAIL'} (best {rp} vs once at rate {o:g}: {d.round(3)})\nR2 spaced beats massed: {'PASS' if np.mean(sp) >= .01 else 'FAIL'} (by rate {dict(zip(LR, np.round(sp, 3)))})")
    print(f"R3 overwriting: {'PASS' if S['new text', 8.][2] < .5 < 1 and S['new text', .5][2] > S['new text', 8.][2] else 'FAIL'} (memory on new text at rates 8, 2, 0.5: {[round(float(S['new text', l][2]), 2) for l in LR]})")
    b = max(S, key=lambda q: np.mean(S[q][0])); d = np.array(S[b][1]) - S[b][0]; print(f"R4 after-word hub adds: {'PASS' if (d >= .02).all() else 'FAIL'} (at {b}: {d.round(3)})")
