"""Exp 49 embedding mode: what the cortex sees and is taught when word identity is gone (pre-registered in docs/EVIDENCE.md).

Input   each word's standardised GloVe 50d vector -> 50 x 16 Gaussian input pools (800 cells, summing to 1)
        -> the HH feature layer (feature_layer.py) -> code a_t: channel 0 = <unk> (or a word that drove no feature cell),
        1 = <eos>, 2..255 = feature-cell spike counts scaled to sum to 1. Key: 0, 1, or 2 + the most active feature cell.
Output  L5 minicolumns 0..49 = the 50 GloVe dimensions, each a pool of 64 cells (the Exp 49 scoring PoolCode); the
        teaching current of each cell is its tuning to the actual word's value. Minicolumns 50..63 are not taught.
Signals reward p_true = cosine(predicted output pattern, actual pattern); replay partner = the feature layer's response
        (without learning or advancing its state) to the predicted embedding, read from the output pools.
"""

import json
import os

import numpy as np

from .embeddings import load_vectors
from .feature_layer import FeatureLayer, NE_F
from .next_embedding_eval import PoolCode, score_predictor, scored_positions, standardised_vectors

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
N_DIM = 50
N_POOL_MC = 50          # L5 minicolumns used as output pools
NE_MC_L5 = 64
N_LTM_E = 64 * 64
IN_CODE = PoolCode(n_cells=16, span=2.5, width=0.5, floor=0.05)
OUT_CODE = PoolCode()   # 64 cells, span 2.5, width 1, floor 0.05 (the scoring code)


def population_vector(pattern: np.ndarray, code: PoolCode = OUT_CODE) -> np.ndarray:
    """(n, d, cells) non-negative activity -> (n, d) activity-weighted mean of the cells' centres (0 if silent)."""
    tot = pattern.sum(axis=-1)
    num = (pattern * code.centres).sum(axis=-1)
    return np.where(tot > 0, num / np.where(tot > 0, tot, 1.0), 0.0)


class GloveCodec:
    def __init__(self, vocab, train_ids, seed: int = 56, scale: str = "16k", **feature_params):
        self.vocab = list(vocab)
        self.z = standardised_vectors(load_vectors(self.vocab))          # (256, 50); rows 0, 1 are 0
        a = IN_CODE.encode(self.z).reshape(len(self.z), -1)
        a[:2] = 0.0
        self.a_in = (a / np.maximum(a.sum(axis=1, keepdims=True), 1e-12)).astype(np.float32)
        self.a_in[:2] = 0.0
        tgt = np.zeros((len(self.z), N_LTM_E), dtype=np.float32)
        tgt[2:, :N_POOL_MC * NE_MC_L5] = OUT_CODE.encode(self.z[2:]).reshape(len(self.z) - 2, -1)
        self.T = tgt
        self.feature = FeatureLayer(seed=seed, **feature_params)
        with open(os.path.join(ROOT, "assets", f"exp49_bandwidths_{scale}.json")) as f:
            self.bandwidths = json.load(f)["bandwidths"]
        self.n_silent = 0
        self.n_real = 0

    # --- input -------------------------------------------------------------------------------------------------
    def reset_state(self):
        self.feature.reset_state()

    def _codes_from_counts(self, ids, cnt):
        ids = np.asarray(ids, dtype=np.int32)
        codes = np.zeros((len(ids), 256), dtype=np.float32)
        keys = np.zeros(len(ids), dtype=np.int32)
        tot = cnt.sum(axis=1)
        real = ids > 1
        live = real & (tot > 0)
        codes[live, 2:2 + NE_F] = cnt[live] / tot[live, None]
        keys[live] = 2 + np.argmax(cnt[live], axis=1)
        codes[ids == 1, 1] = 1.0
        keys[ids == 1] = 1
        dead = (ids == 0) | (real & (tot <= 0))       # <unk>, or a word that drove no feature cell: "no input"
        codes[dead, 0] = 1.0
        return keys, codes, int(real.sum()), int((real & (tot <= 0)).sum())

    def encode(self, word_ids, do_learn: bool):
        ids = np.asarray(word_ids, dtype=np.int32)
        cnt, _ = self.feature.run(self.a_in[ids], learn=do_learn)
        keys, codes, n_real, n_silent = self._codes_from_counts(ids, cnt)
        self.n_real += n_real; self.n_silent += n_silent
        return keys, codes

    def probe_codes(self, word_ids):
        """Codes of words presented now, without learning or advancing the feature layer (diagnostics, replay)."""
        ids = np.asarray(word_ids, dtype=np.int32)
        cnt, _ = self.feature.run(self.a_in[ids], learn=False, keep_state=False)
        return self._codes_from_counts(ids, cnt)[:2]

    def key_name(self, key: int, vocab) -> str:
        return "<unk>" if key == 0 else "<eos>" if key == 1 else f"f{key - 2}"

    @staticmethod
    def flat_background(mc_ibg, p_ltm, ne_mc, ni_mc, seed: int = 4949):
        out = np.array(mc_ibg, dtype=np.float32).copy()
        rng = np.random.default_rng(seed)
        for g in range(p_ltm):
            o = g * (ne_mc + ni_mc)
            out[o:o + ne_mc] = rng.normal(0.0, 0.02, size=ne_mc).astype(np.float32)
        return out

    # --- output ------------------------------------------------------------------------------------------------
    def targets(self, word_ids):
        return self.T[np.asarray(word_ids, dtype=np.int32)]

    def pool_pattern(self, ps_np):
        return ps_np[:, :N_POOL_MC * NE_MC_L5].reshape(len(ps_np), N_DIM, NE_MC_L5)

    def scores(self, ps_np):
        """(W, 256) nearest-word scores: the mean firing over each word's target pattern (tuning-weighted)."""
        P = ps_np[:, :N_POOL_MC * NE_MC_L5].astype(np.float32)
        Tp = self.T[:, :N_POOL_MC * NE_MC_L5]
        return (P @ Tp.T) / np.maximum(Tp.sum(axis=1), 1e-6)[None, :]

    def reward_signals(self, ps_np, word_ids, keys):
        ids = np.asarray(word_ids, dtype=np.int32)
        P = ps_np[:, :N_POOL_MC * NE_MC_L5]
        Tt = self.T[ids, :N_POOL_MC * NE_MC_L5]
        den = np.linalg.norm(P, axis=1) * np.linalg.norm(Tt, axis=1)
        p_true = np.where(den > 0, (P * Tt).sum(axis=1) / np.maximum(den, 1e-12), 0.0).astype(np.float32)
        return None, p_true

    def replay_pairs(self, ps_np, rs, word_ids, keys, c_cur, eat_gains):
        """Pairs (prediction, observation) where the network predicted something clearly different from what came.
        As in identity mode: the observation is a real word, gated in (gain >= 0.25), the prediction is confident
        (at least one spike in most output pools) and different (pattern cosine below 0.5)."""
        ids = np.asarray(word_ids, dtype=np.int32)
        _, p_true = self.reward_signals(ps_np, ids, keys)
        pat = self.pool_pattern(ps_np)
        live_pools = (pat.sum(axis=-1) > 0).mean(axis=1)
        sel = np.nonzero((ids > 1) & (keys > 1) & (eat_gains >= 0.25) & (live_pools >= 0.5) & (p_true < 0.5))[0]
        if len(sel) == 0:
            return None
        z_hat = population_vector(pat[sel])
        a = IN_CODE.encode(z_hat).reshape(len(sel), -1)
        a = (a / np.maximum(a.sum(axis=1, keepdims=True), 1e-12)).astype(np.float32)
        cnt, _ = self.feature.run(a, learn=False, keep_state=False)
        tot = cnt.sum(axis=1)
        ok = tot > 0
        if not ok.any():
            return None
        code_a = np.zeros((int(ok.sum()), 256), dtype=np.float32)
        code_a[:, 2:2 + NE_F] = cnt[ok] / tot[ok, None]
        return code_a, c_cur[sel[ok]].astype(np.float32), np.asarray(eat_gains, dtype=np.float32)[sel[ok]]

    # --- evaluation --------------------------------------------------------------------------------------------
    def embedding_scores(self, ps_all, eval_ids) -> dict:
        """MMD-FUSE1 (5 draws, pre-registered bandwidths) with samples read from the L5 output pools' spikes,
        plus the output code's own Top-1 / LinPPL ceilings (a perfect pattern decoded the same way)."""
        eval_ids = np.asarray(eval_ids)
        pat = self.pool_pattern(ps_all).astype(np.float64)

        def draw(t, ctx, rng):
            return OUT_CODE.sample(pat[t], rng)

        r = score_predictor(draw, eval_ids, self.z, self.bandwidths, OUT_CODE)
        t = scored_positions(eval_ids)
        live = (pat[t].sum(axis=-1) > 0).mean()
        ceil = self.scores(self.T[eval_ids[t]])
        sc = ceil.copy(); sc[:, 0] = -1e9
        tgt = eval_ids[t]
        tv = sc[np.arange(len(t)), tgt][:, None]
        rk = 1.0 + (sc[:, 1:] > tv).sum(axis=1) + 0.5 * np.maximum(0, (sc[:, 1:] == tv).sum(axis=1) - 1)
        rv = np.maximum(ceil[:, 1:], 0.0) + 0.015
        nll = -np.log(rv[np.arange(len(t)), tgt - 1] / rv.sum(axis=1))
        return dict(
            fuse1_mean=r["fuse1_mean"], fuse1_sd=r["fuse1_sd"], fuse1_runs=r["runs"], fuse1_positions=r["n_positions"],
            output_pools_live_pct=round(100.0 * float(live), 1),
            code_ceiling_top1=round(100.0 * float((rk <= 1.0).mean()), 2),
            code_ceiling_lin_ppl=round(float(np.exp(nll.mean())), 2),
            feature_silent_word_pct=round(100.0 * self.n_silent / max(1, self.n_real), 2),
        )
