"""Experiment 49 scoring: fixed MMD-FUSE₁ bandwidths and reference scores (pre-registered in docs/EVIDENCE.md).

Writes (or, if it exists, checks) assets/exp49_bandwidths_<scale>.json, then scores the reference predictors
(code_floor, trigram, bigram, unigram) on the evaluation split Exp 24 uses, and writes
results/exp49_reference_fuse_<scale>.json. Deterministic: rerunning reproduces every number.

  PYTHONPATH=.:src python -u experiments/exp49_reference_scores.py --scale 16k
"""

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

from experiments.exp01_stm_ltm_plasticity import load_tinystories
from hh_cortex_lm.embeddings import load_vectors
from hh_cortex_lm.next_embedding_eval import (
    NgramSampler, PoolCode, make_bandwidths, sample_from_word_probs, score_predictor, standardised_vectors,
)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", choices=("16k", "80k"), default="16k")
    args = ap.parse_args()
    n_train = 80000 if args.scale == "80k" else 16000
    n_eval = 2500
    ids, vocab, _ = load_tinystories(max_tokens=n_train + n_eval, vocab_size=256)  # the same split as Exp 24
    ids = np.asarray(ids)
    train_ids, eval_ids = ids[:n_train], ids[n_train:]
    z = standardised_vectors(load_vectors(vocab))
    code = PoolCode()

    bw_path = os.path.join(ROOT, "assets", f"exp49_bandwidths_{args.scale}.json")
    bw = make_bandwidths(train_ids, z)
    if os.path.exists(bw_path):
        with open(bw_path) as f:
            saved = json.load(f)
        if not np.allclose(saved["bandwidths"], bw["bandwidths"], rtol=1e-12, atol=0):
            sys.exit(f"{bw_path} does not match the bandwidths recomputed from training data")
        bw = saved
    else:
        with open(bw_path, "w") as f:
            json.dump(bw, f, indent=2)
    with open(bw_path, "rb") as f:
        bw_sha = hashlib.sha256(f.read()).hexdigest()
    print(f"bandwidths ({bw_path}, sha256 {bw_sha[:12]}): {np.round(bw['bandwidths'], 3).tolist()}")

    out_path = os.path.join(ROOT, "results", f"exp49_reference_fuse_{args.scale}.json")
    if os.path.exists(out_path):
        sys.exit(f"{out_path} already exists; move it first")

    def word_predictor(probs_fn):
        return lambda t, ctx, rng: sample_from_word_probs(probs_fn(t, ctx), z, code, rng)

    def floor_probs(t, ctx):
        p = np.zeros((len(t), len(vocab)))
        p[np.arange(len(t)), eval_ids[t]] = 1.0
        return p

    predictors = {"code_floor": floor_probs}
    for name, order in (("trigram", 3), ("bigram", 2), ("unigram", 1)):
        s = NgramSampler(train_ids, order, len(vocab))
        predictors[name] = lambda t, ctx, s=s: s.probs(ctx)

    results = {}
    for name, fn in predictors.items():
        t0 = time.perf_counter()
        r = score_predictor(word_predictor(fn), eval_ids, z, bw["bandwidths"], code)
        results[name] = r
        print(f"  {name:10s} FUSE1 = {r['fuse1_mean']:.6f} ± {r['fuse1_sd']:.6f}  "
              f"p = {[round(x['p_value'], 4) for x in r['runs']]}  ({r['n_positions']} positions, {time.perf_counter() - t0:.0f}s)")

    order = ["code_floor", "trigram", "bigram", "unigram"]
    s5 = all(results[a]["fuse1_mean"] < results[b]["fuse1_mean"] for a, b in zip(order, order[1:]))
    print(f"S5 (code_floor < trigram < bigram < unigram): {'PASS' if s5 else 'FAIL'}")
    with open(out_path, "w") as f:
        json.dump(dict(
            experiment=f"Exp49_reference_scores_{args.scale}", n_train=n_train, n_eval=n_eval,
            pool_code=dict(n_cells=code.n_cells, span=code.span, width=code.width, floor=code.floor),
            bandwidth_file=os.path.relpath(bw_path, ROOT).replace(os.sep, "/"), bandwidth_sha256=bw_sha,
            n_perm=2000, draw_seeds=[0, 1, 2, 3, 4], truth_readout_seeds="10000 + draw seed", test_seeds="1000 + draw seed", paired=True,
            revision="rev1: truth read through the same pool code (docs/EVIDENCE.md)",
            s5_pass=s5, results=results,
        ), f, indent=2)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
