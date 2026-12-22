"""Exp 49, exploratory (not pre-registered): score the bigram/trigram/unigram predictors read out as a superposed pool pattern (as the network
must), instead of drawing one word per sample. Same bandwidths, positions, seeds and sampler as the references.

  PYTHONPATH=.:src python experiments/exp49_superposed_readout.py
"""
import json, time, numpy as np
from experiments.exp01_stm_ltm_plasticity import load_tinystories
from hh_cortex_lm.embeddings import load_vectors
from hh_cortex_lm.next_embedding_eval import NgramSampler, PoolCode, score_predictor, standardised_vectors
ids, vocab, _ = load_tinystories(max_tokens=18500, vocab_size=256); ids = np.asarray(ids)
tr, ev = ids[:16000], ids[16000:]
z = standardised_vectors(load_vectors(vocab)); code = PoolCode()
bw = json.load(open("assets/exp49_bandwidths_16k.json"))["bandwidths"]
T = code.encode(z)                       # (256, 50, 64); rows 0, 1 are 0-vectors' patterns
T[:2] = 0.0
out = {}
for name, order in (("trigram", 3), ("bigram", 2), ("unigram", 1)):
    s = NgramSampler(tr, order, len(vocab))
    draw = lambda t, ctx, rng, s=s: code.sample(np.einsum("nw,wdc->ndc", s.probs(ctx), T), rng)
    t0 = time.time(); r = score_predictor(draw, ev, z, bw, code)
    out[name] = dict(fuse1_mean=r["fuse1_mean"], fuse1_sd=r["fuse1_sd"])
    print(f"{name:8s} superposed-pattern readout: FUSE1 = {r['fuse1_mean']:+.6f} ± {r['fuse1_sd']:.6f}  ({time.time()-t0:.0f}s)", flush=True)
json.dump(out, open("results/exp49_superposed_readout_16k.json", "w"), indent=2)
