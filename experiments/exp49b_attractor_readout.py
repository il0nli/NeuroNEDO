"""Exp 49b readout A (pre-registered in docs/EVIDENCE.md): an HH output attractor area reading L5's output pools.

Stages (run in order; GPU, serially):
  train   learn the recurrent weights from the training split's teaching stream alone (ACh gain 0), check A0
  check   A1a completion / A1b coherence / A1c stability on synthetic inputs from training words, for one recall config
  calib   score recall configs by FUSE1 on the calibration slice (last 2,000 training words' L5 output)
  eval    score one recall config on the evaluation split (read once), C1A / C2A

  python compat/run.py experiments/exp49b_attractor_readout.py train
  python compat/run.py experiments/exp49b_attractor_readout.py check --cfg '{"g_in": 0.02, ...}'
"""
import argparse
import json
import os
import time

import numpy as np

from experiments.exp01_stm_ltm_plasticity import load_tinystories
from hh_cortex_lm.embeddings import load_vectors
from hh_cortex_lm.next_embedding_eval import N_SPECIAL, PoolCode, score_predictor, scored_positions, standardised_vectors
from hh_cortex_lm.output_attractor import NC_A, NE_A, NP_A, OutputAttractor

W_PATH = "results/exp49b_attractor_W_16k.npz"
PS_PATH = "results/exp49b_ps_16k.npz"
LEARN_KEYS = ("eta", "y_ref", "g_teach")
TEACH_SPIKES_PER_WORD = 1193.1   # results/exp49b_attractor_train_16k.log (A0, last 1,000 training words)
CODE = PoolCode()


def setup():
    ids, vocab, _ = load_tinystories(max_tokens=18500, vocab_size=256)
    ids = np.asarray(ids)
    z = standardised_vectors(load_vectors(vocab))
    T = np.zeros((len(z), NE_A), dtype=np.float32)
    T[N_SPECIAL:] = CODE.encode(z[N_SPECIAL:]).reshape(len(z) - N_SPECIAL, -1)
    bw = json.load(open("assets/exp49_bandwidths_16k.json"))["bandwidths"]
    return ids[:16000], vocab, z, T, bw


def cosine_rows(A, B):
    """(n, c) x (k, c) -> (n, k) cosines (0 where a row is silent)."""
    num = A.astype(np.float64) @ B.astype(np.float64).T
    den = np.linalg.norm(A, axis=1)[:, None] * np.linalg.norm(B, axis=1)[None, :]
    return np.where(den > 0, num / np.maximum(den, 1e-12), 0.0)


def coherence(pat, T):
    """Mean best cosine of each read pattern with any single word's target pattern."""
    return float(cosine_rows(pat, T[N_SPECIAL:]).max(axis=1).mean())


def decode(pat, T):
    """Exp 49 nearest-word decoder: mean firing over each word's target pattern."""
    Tw = T[N_SPECIAL:]
    return N_SPECIAL + np.argmax((pat @ Tw.T) / Tw.sum(axis=1)[None, :], axis=1)


def load_area(cfg, n_rep):
    d = np.load(W_PATH)
    learn_cfg = json.loads(str(d["cfg"]))
    area = OutputAttractor(n_rep=n_rep, **{k: v for k, v in {**learn_cfg, **cfg}.items() if k not in ("g_teach", "g_in")})
    area.W = d["W"].astype(np.float32)
    return area


def l5_scale(ps, ids, T):
    """Mean L5 output spike count on the cells of the actual word's pattern (T > 0.5), calibration slice."""
    t = scored_positions(ids)
    m = T[ids[t]] > 0.5
    return float(ps[t][m].mean())


def stage_train(args):
    train_ids, vocab, z, T, _ = setup()
    cfg = dict(eta=0.02, y_ref=6.0, g_teach=0.10); cfg.update(json.loads(args.cfg or "{}"))
    area = OutputAttractor(n_rep=1, eta=cfg["eta"], y_ref=cfg["y_ref"])
    n = args.n_train or len(train_ids)
    drive = cfg["g_teach"] * T[train_ids[:n]]
    t0 = time.time()
    c_all, _ = area.run(drive, learn=True, ach=0.0)
    el = time.time() - t0
    real = np.nonzero(train_ids[:n] >= N_SPECIAL)[0][-1000:]
    cos = cosine_rows(c_all[0][real], T[train_ids[real]])
    a0 = float(np.diag(cos).mean())
    W = area.W.reshape(NE_A, NE_A)
    rep = dict(stage="train", cfg=cfg, n_words=n, seconds=round(el, 1), a0_mean_cosine=round(a0, 4), a0_pass=a0 >= 0.8,
               spikes_per_word=float(c_all[0][real].sum(axis=1).mean()), w_mean=float(W.mean()), w_max=float(W.max()),
               w_row_sum_mean=float(W.sum(axis=0).mean()), overflow=area.overflow)
    print(json.dumps(rep, indent=1), flush=True)
    if not args.dry:
        np.savez_compressed(W_PATH, W=area.W, cfg=json.dumps(cfg))
    return rep


def run_recall(area, cfg, x):
    """x: (W, 3200) input in L5 spike-count units -> (n_rep, W, 3200) readout-window counts."""
    _, c_read = area.run(cfg["g_in"] * x, learn=False, ach=1.0)
    return c_read


def stage_check(args):
    train_ids, vocab, z, T, _ = setup()
    cfg = json.loads(args.cfg)
    d = np.load(PS_PATH)
    kappa = l5_scale(d["calib_ps"], d["calib_ids"], T)
    rng = np.random.default_rng(4901)
    freq = np.bincount(train_ids[train_ids >= N_SPECIAL], minlength=len(T))
    top = np.argsort(-freq)[:100]
    # A1a: half the pattern, a random half of the pools silenced
    xa = np.zeros((len(top), NE_A), dtype=np.float32)
    for k, w in enumerate(top):
        keep = np.repeat(rng.random(NP_A) < 0.5, NC_A)
        xa[k] = 0.5 * kappa * T[w] * keep
    # A1b: equal blends of two frequent words with pattern cosine < 0.5
    C = cosine_rows(T[top], T[top])
    pairs = []
    while len(pairs) < 100:
        a, b = rng.choice(len(top), 2, replace=False)
        if C[a, b] < 0.5:
            pairs.append((top[a], top[b]))
    xb = np.array([0.5 * kappa * (T[a] + T[b]) for a, b in pairs], dtype=np.float32)
    area = load_area(cfg, n_rep=1)
    ra = run_recall(area, cfg, xa)[0]
    rb = run_recall(area, cfg, xb)[0]
    a1a = float((decode(ra, T) == top).mean())
    a1b = coherence(rb, T)
    blend_coh = coherence(xb, T)
    picks = decode(rb, T)
    pick_ab = float(np.mean([p in (a, b) for p, (a, b) in zip(picks, pairs)]))
    # A1c: pool activity on the calibration slice's real L5 input, against teaching levels
    xc = d["calib_ps"][:500]
    rc = run_recall(area, cfg, xc)[0].reshape(-1, NP_A, NC_A).sum(axis=2)
    teach = TEACH_SPIKES_PER_WORD / NP_A    # teaching level per pool (A0 run: spikes per word under teaching)
    pool_live = (rc > 0).mean(axis=0)
    rep = dict(stage="check", cfg=cfg, kappa=kappa, a1a_completion=a1a, a1a_pass=a1a >= 0.7,
               a1b_coherence=a1b, a1b_blend_input_coherence=blend_coh, a1b_pass=a1b >= 0.85, a1b_picks_a_or_b=pick_ab,
               a1c_min_pool_live=float(pool_live.min()), a1c_max_pool_spikes=float(rc.mean(axis=0).max()),
               teach_spikes_per_pool=float(teach), overflow=area.overflow)
    rep["a1c_pass"] = bool(pool_live.min() >= 0.5 and rc.mean(axis=0).max() <= 4.0 * teach)
    rep["all_pass"] = bool(rep["a1a_pass"] and rep["a1b_pass"] and rep["a1c_pass"])
    print(json.dumps(rep), flush=True)
    with open(args.log or "results/exp49b_attractor_checks_16k.jsonl", "a") as f:
        f.write(json.dumps(rep) + "\n")
    return rep


def fuse_of(area_reads, ids, z, bw):
    """FUSE1 over the scored positions of `ids`; draw seed s reads replicate s."""
    pat = area_reads.reshape(area_reads.shape[0], area_reads.shape[1], NP_A, NC_A).astype(np.float64)

    def draw(t, ctx, rng, calls=[0]):
        r = calls[0] % pat.shape[0]; calls[0] += 1
        return CODE.sample(pat[r][t], rng)

    return score_predictor(draw, ids, z, bw, CODE)


def stage_calib(args):
    train_ids, vocab, z, T, bw = setup()
    d = np.load(PS_PATH)
    cps, cids = d["calib_ps"], d["calib_ids"]
    log = args.log or "results/exp49b_attractor_calib_16k.jsonl"
    for line in args.cfgs:
        cfg = json.loads(line)
        area = load_area(cfg, n_rep=5)
        t0 = time.time()
        rd = run_recall(area, cfg, cps)
        r = fuse_of(rd, cids, z, bw)
        t = scored_positions(cids)
        rec = dict(cfg=cfg, fuse1_mean=r["fuse1_mean"], fuse1_sd=r["fuse1_sd"],
                   coherence=coherence(rd[0][t], T), spikes_per_word=float(rd[0][t].sum(axis=1).mean()),
                   silent_pool_pct=float(100 * (rd[0][t].reshape(-1, NP_A, NC_A).sum(axis=2) == 0).mean()),
                   overflow=area.overflow, seconds=round(time.time() - t0, 1))
        print(json.dumps(rec), flush=True)
        with open(log, "a") as f:
            f.write(json.dumps(rec) + "\n")


def stage_eval(args):
    train_ids, vocab, z, T, bw = setup()
    cfg = json.loads(args.cfg)
    d = np.load(PS_PATH)
    eps, eids = d["eval_ps"], d["eval_ids"]
    ref = json.load(open("results/exp49_reference_fuse_16k.json"))["results"]
    area = load_area(cfg, n_rep=5)
    rd = run_recall(area, cfg, eps)
    r = fuse_of(rd, eids, z, bw)
    t = scored_positions(eids)
    sd = r["fuse1_sd"]
    out = dict(experiment="Exp49b_attractor_readout_16k", cfg=cfg, fuse1_mean=r["fuse1_mean"], fuse1_sd=sd, runs=r["runs"],
               n_positions=r["n_positions"], c1_mark=ref["unigram"]["fuse1_mean"] - 2 * sd,
               c2_mark=ref["bigram"]["fuse1_mean"] - 2 * sd, coherence=coherence(rd[0][t], T),
               l5_raw_coherence=coherence(eps[t], T), overflow=area.overflow,
               top1_decoded=float((decode(rd[0][t], T) == eids[t]).mean()))
    out["c1_pass"] = bool(out["fuse1_mean"] < out["c1_mark"])
    out["c2_pass"] = bool(out["fuse1_mean"] < out["c2_mark"])
    print(json.dumps({k: v for k, v in out.items() if k != "runs"}, indent=1))
    with open(args.out or "results/exp49b_attractor_readout_16k.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("train", "check", "calib", "eval"))
    ap.add_argument("--cfg")
    ap.add_argument("--cfgs", nargs="*", default=[])
    ap.add_argument("--n-train", type=int)
    ap.add_argument("--dry", action="store_true", help="train without saving the weights")
    ap.add_argument("--log"); ap.add_argument("--out")
    a = ap.parse_args()
    dict(train=stage_train, check=stage_check, calib=stage_calib, eval=stage_eval)[a.stage](a)
