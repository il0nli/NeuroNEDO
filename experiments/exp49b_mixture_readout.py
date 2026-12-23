"""Exp 49b readout M (pre-registered in docs/EVIDENCE.md): draw one whole candidate per sample from the L5 output.

Reads the L5 output-pool spikes saved by `exp49_embedding_cortex.py --save-ps`. For each position the candidate score is
Exp 49's nearest-word score (mean L5 firing over the candidate's target pattern). A draw picks one candidate in
proportion to p_k, then reads its pool pattern through the Exp 49 sampler, exactly as the reference predictors do.
  M-cal   254 words, p ∝ exp(beta * s), beta = argmin cross-entropy on the calibration slice (training words)
  M-lin   254 words, p ∝ max(s, 0) + 0.015 (Exp 49's LinPPL distribution), no free parameter
  M-code  64 online-k-means prototypes of the training targets (no word identity), beta set as for M-cal

  python compat/run.py experiments/exp49b_mixture_readout.py [--ps results/exp49b_ps_16k.npz]
"""
import argparse
import json

import numpy as np

from experiments.exp01_stm_ltm_plasticity import load_tinystories
from hh_cortex_lm.embeddings import load_vectors
from hh_cortex_lm.next_embedding_eval import (
    N_SPECIAL, PoolCode, sample_from_word_probs, score_predictor, scored_positions, standardised_vectors,
)

BETAS = np.logspace(-2, 4, 81)
K_PROTO = 64


def candidate_scores(ps: np.ndarray, patterns: np.ndarray) -> np.ndarray:
    """(n, cells) L5 spikes x (K, cells) candidate target patterns -> (n, K) mean firing over each target pattern."""
    return (ps.astype(np.float64) @ patterns.T) / np.maximum(patterns.sum(axis=1), 1e-12)[None, :]


def softmax_rows(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


def fit_beta(s: np.ndarray, truth: np.ndarray) -> tuple[float, list]:
    """Temperature minimising the truth's cross-entropy (scan of BETAS); returns it and the whole scan."""
    scan = []
    for b in BETAS:
        z = b * s
        lse = np.log(np.exp(z - z.max(axis=1, keepdims=True)).sum(axis=1)) + z.max(axis=1)
        scan.append(float(np.mean(lse - z[np.arange(len(s)), truth])))
    return float(BETAS[int(np.argmin(scan))]), scan


def online_kmeans(train_ids: np.ndarray, z: np.ndarray, k: int) -> np.ndarray:
    """MacQueen k-means over the stream of real training targets z(w_t), in order; init = the first k distinct ones."""
    stream = [int(w) for w in train_ids if w >= N_SPECIAL]
    init, seen = [], set()
    for w in stream:
        if w not in seen:
            seen.add(w); init.append(w)
        if len(init) == k:
            break
    c = z[init].astype(np.float64).copy()
    n = np.ones(k)
    for w in stream:
        x = z[w]
        j = int(np.argmin(((c - x) ** 2).sum(axis=1)))
        n[j] += 1
        c[j] += (x - c[j]) / n[j]
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ps", default="results/exp49b_ps_16k.npz")
    ap.add_argument("--out", default="results/exp49b_mixture_readout_16k.json")
    ap.add_argument("--n-train", type=int, default=16000)
    args = ap.parse_args()

    d = np.load(args.ps)
    eval_ps, eval_ids, calib_ps, calib_ids = d["eval_ps"], d["eval_ids"], d["calib_ps"], d["calib_ids"]
    ids, vocab, _ = load_tinystories(max_tokens=18500, vocab_size=256)
    train_ids = np.asarray(ids)[:args.n_train]
    z = standardised_vectors(load_vectors(vocab))
    code = PoolCode()
    bw = json.load(open("assets/exp49_bandwidths_16k.json"))["bandwidths"]
    ref = json.load(open("results/exp49_reference_fuse_16k.json"))["results"]

    Tw = code.encode(z[N_SPECIAL:]).reshape(len(z) - N_SPECIAL, -1)        # (254, 3200) word target patterns
    tc, te = scored_positions(calib_ids), scored_positions(eval_ids)
    s_cal = candidate_scores(calib_ps[tc], Tw)
    out = dict(experiment="Exp49b_mixture_readout_16k", ps_file=args.ps, n_calib_positions=len(tc),
               n_eval_positions=len(te), references={k: ref[k]["fuse1_mean"] for k in ("unigram", "bigram", "trigram", "code_floor")})

    # L5's raw pattern coherence (secondary): its best cosine with any single word's target pattern
    P = eval_ps[te].astype(np.float64)
    cos = (P @ Tw.T) / np.maximum(np.linalg.norm(P, axis=1)[:, None] * np.linalg.norm(Tw, axis=1)[None, :], 1e-12)
    out["l5_raw_coherence"] = float(cos.max(axis=1).mean())

    arms = {}
    beta_w, scan_w = fit_beta(s_cal, calib_ids[tc] - N_SPECIAL)
    arms["M-cal"] = dict(kind="words", probs=lambda s: softmax_rows(beta_w * s), beta=beta_w,
                         calib_ce=min(scan_w), cand=z[N_SPECIAL:])
    arms["M-lin"] = dict(kind="words", probs=lambda s: (lambda r: r / r.sum(axis=1, keepdims=True))(np.maximum(s, 0.0) + 0.015),
                         cand=z[N_SPECIAL:])
    C = online_kmeans(train_ids, z, K_PROTO)
    Tc = code.encode(C).reshape(K_PROTO, -1)
    near = lambda ids_: np.argmin(((z[ids_][:, None, :] - C[None]) ** 2).sum(axis=2), axis=1)
    beta_c, scan_c = fit_beta(candidate_scores(calib_ps[tc], Tc), near(calib_ids[tc]))
    arms["M-code"] = dict(kind="proto", probs=lambda s: softmax_rows(beta_c * s), beta=beta_c, calib_ce=min(scan_c),
                          cand=C, patterns=Tc)

    for name, a in arms.items():
        pat = a.get("patterns", Tw)
        cand = a["cand"]

        def draw(t, ctx, rng, a=a, pat=pat, cand=cand):
            p = a["probs"](candidate_scores(eval_ps[t], pat))
            return sample_from_word_probs(p, cand, code, rng)

        r = score_predictor(draw, eval_ids, z, bw, code)
        sd = r["fuse1_sd"]
        res = dict(fuse1_mean=r["fuse1_mean"], fuse1_sd=sd, runs=r["runs"], n_positions=r["n_positions"],
                   c1_mark=ref["unigram"]["fuse1_mean"] - 2 * sd, c2_mark=ref["bigram"]["fuse1_mean"] - 2 * sd)
        res["c1_pass"] = bool(r["fuse1_mean"] < res["c1_mark"])
        res["c2_pass"] = bool(r["fuse1_mean"] < res["c2_mark"])
        if "beta" in a:
            res.update(beta=a["beta"], calib_cross_entropy=a["calib_ce"])
        out[name] = res
        print(f"  {name:7s} FUSE1 = {r['fuse1_mean']:+.6f} ± {sd:.6f} | C1 (< {res['c1_mark']:+.6f}) "
              f"{'PASS' if res['c1_pass'] else 'FAIL'} | C2 (< {res['c2_mark']:+.6f}) {'PASS' if res['c2_pass'] else 'FAIL'}"
              + (f" | beta = {a['beta']:.3g}" if "beta" in a else ""), flush=True)
    print(f"  L5 raw pattern coherence (best cosine with one word): {out['l5_raw_coherence']:.3f}")
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
