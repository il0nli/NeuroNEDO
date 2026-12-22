"""Scoring next-embedding prediction with MMD-FUSE₁ (Exp 49). Definitions are pre-registered in docs/EVIDENCE.md.

Each scored position t gives a pair of 150-d vectors sharing a context:
    X_t = [z(w_{t-2}), z(w_{t-1}), ŷ_t]   (ŷ_t: one draw from the predictor, read through the output pool code)
    Y_t = [z(w_{t-2}), z(w_{t-1}), y_t]   (y_t: an independent draw from the actual next word's pool pattern)
Both next parts go through the same readout, so a predictor that is exactly right has the same distribution as Y.
and the score is FUSE₁(X, Y) with Gaussian kernels whose bandwidths are fixed from training data. Lower is better.
"""

from dataclasses import dataclass

import numpy as np

from .mmd_fuse import mmd_fuse1_test, select_bandwidths

N_SPECIAL = 2  # <unk>, <eos>


def standardised_vectors(vectors: np.ndarray) -> np.ndarray:
    """(n_words + 2, d): vocabulary vectors standardised per dimension over the vocabulary; <unk>/<eos> rows are 0."""
    v = np.asarray(vectors, dtype=np.float64)
    z = np.zeros((len(v) + N_SPECIAL, v.shape[1]))
    z[N_SPECIAL:] = (v - v.mean(axis=0)) / v.std(axis=0)
    return z


@dataclass(frozen=True)
class PoolCode:
    """Each dimension is a pool of `n_cells` cells with Gaussian tuning; centres evenly spaced over ±`span`."""

    n_cells: int = 64
    span: float = 2.5
    width: float = 1.0    # tuning SD, in centre spacings
    floor: float = 0.05   # activations below this are 0

    @property
    def centres(self) -> np.ndarray:
        return np.linspace(-self.span, self.span, self.n_cells)

    @property
    def spacing(self) -> float:
        return 2.0 * self.span / (self.n_cells - 1)

    def encode(self, z: np.ndarray) -> np.ndarray:
        """(..., d) values -> (..., d, n_cells) activations; values outside ±span are clipped to the edge."""
        x = np.clip(np.asarray(z, dtype=np.float64), -self.span, self.span)[..., None]
        a = np.exp(-((x - self.centres) ** 2) / (2.0 * (self.width * self.spacing) ** 2))
        a[a < self.floor] = 0.0
        return a

    def sample(self, pattern: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """(n, d, n_cells) non-negative activity -> (n, d): per dimension pick a cell in proportion to its activity,
        then a value uniformly within half a spacing of its centre. A pool with no activity gives 0 (the mean)."""
        p = np.asarray(pattern, dtype=np.float64)
        tot = p.sum(axis=-1, keepdims=True)
        silent = tot[..., 0] <= 0
        cdf = np.cumsum(np.where(tot > 0, p / np.where(tot > 0, tot, 1.0), 0.0), axis=-1)
        u = rng.random(p.shape[:-1])
        cell = np.minimum((cdf < u[..., None]).sum(axis=-1), self.n_cells - 1)
        val = self.centres[cell] + (rng.random(p.shape[:-1]) - 0.5) * self.spacing
        val[silent] = 0.0
        return val


def scored_positions(ids: np.ndarray) -> np.ndarray:
    """Evaluation positions whose target is a real word (not <unk> or <eos>), skipping position 0."""
    ids = np.asarray(ids)
    t = np.arange(1, len(ids))
    return t[ids[t] >= N_SPECIAL]


def context_ids(ids: np.ndarray, t: np.ndarray) -> np.ndarray:
    """(len(t), 2) ids of w_{t-2}, w_{t-1}; -1 (zero vector) before the start, across a story boundary, or at <eos>."""
    ids = np.asarray(ids)
    out = np.full((len(t), 2), -1, dtype=np.int64)
    for j, lag in enumerate((2, 1)):
        s = t - lag
        ok = s >= 0
        out[ok, j] = ids[s[ok]]
    out[(out[:, 1] == 1), 0] = -1        # w_{t-1} is <eos>: nothing before it belongs to this story
    out[out == 1] = -1
    return out


def joint(z: np.ndarray, ctx: np.ndarray, nxt: np.ndarray) -> np.ndarray:
    """[z(w_{t-2}), z(w_{t-1}), next] with -1 or <unk> context giving the zero vector."""
    zc = np.vstack([z, np.zeros((1, z.shape[1]))])     # index -1 -> the appended zero row
    zc[0] = 0.0
    return np.hstack([zc[ctx[:, 0]], zc[ctx[:, 1]], nxt])


class NgramSampler:
    """Maximum-likelihood next-word distribution over real words from training counts, backing off to lower orders."""

    def __init__(self, train_ids: np.ndarray, order: int, vocab_size: int):
        assert order in (1, 2, 3)
        self.order, self.V = order, vocab_size
        tr = np.asarray(train_ids)
        real = lambda a: a >= N_SPECIAL
        self.uni = np.bincount(tr[real(tr)], minlength=vocab_size).astype(np.float64)
        self.bi, self.tri = {}, {}
        for i in range(1, len(tr)):
            if real(tr[i]):
                self.bi.setdefault(int(tr[i - 1]), np.zeros(vocab_size))[tr[i]] += 1
                if i >= 2 and tr[i - 1] != 1:
                    self.tri.setdefault((int(tr[i - 2]), int(tr[i - 1])), np.zeros(vocab_size))[tr[i]] += 1

    def probs(self, ctx: np.ndarray) -> np.ndarray:
        """(len(ctx), vocab) next-word probabilities for context ids (w_{t-2}, w_{t-1}); -1 means none."""
        out = np.empty((len(ctx), self.V))
        for i, (a, b) in enumerate(ctx):
            c = None
            if self.order == 3 and a >= 0 and b >= 0:
                c = self.tri.get((int(a), int(b)))
            if c is None and self.order >= 2:
                c = self.bi.get(int(b) if b >= 0 else 1)   # no previous word in this story: as after <eos>
            if c is None or c.sum() == 0:
                c = self.uni
            out[i] = c / c.sum()
        return out


def sample_from_word_probs(probs: np.ndarray, z: np.ndarray, code: PoolCode, rng: np.random.Generator) -> np.ndarray:
    """Draw a word per row, then a next-embedding value through the pool code (the readout every predictor shares)."""
    cdf = np.cumsum(probs, axis=1)
    w = np.minimum((cdf < rng.random((len(probs), 1))).sum(axis=1), probs.shape[1] - 1)
    return code.sample(code.encode(z[w]), rng)


def make_bandwidths(train_ids, z, n_sample: int = 2000, seed: int = 49, n_bandwidths: int = 10) -> dict:
    """Bandwidths from `n_sample` training positions' Y vectors (fixed seed), with provenance."""
    t = scored_positions(train_ids)
    pick = np.sort(np.random.default_rng(seed).choice(t, size=min(n_sample, len(t)), replace=False))
    Yt = joint(z, context_ids(train_ids, pick), z[np.asarray(train_ids)[pick]])
    bw = select_bandwidths(Yt, n_bandwidths)
    return dict(bandwidths=bw.tolist(), n_sample=len(pick), seed=seed, rule="linspace(q05/2, 2*q95) of pairwise distances")


def score_predictor(draw, eval_ids, z, bandwidths, code: PoolCode, seeds=(0, 1, 2, 3, 4), n_perm: int = 2000) -> dict:
    """`draw(t, ctx, rng)` -> (len(t), d) predicted next embeddings. Returns FUSE₁ per seed and its mean ± SD.

    For draw seed s, the truth's readout uses seed 10000 + s, the same for every predictor."""
    t = scored_positions(eval_ids)
    ctx = context_ids(eval_ids, t)
    target_pattern = code.encode(z[np.asarray(eval_ids)[t]])
    runs = []
    for s in seeds:
        Y = joint(z, ctx, code.sample(target_pattern, np.random.default_rng(10000 + s)))
        X = joint(z, ctx, draw(t, ctx, np.random.default_rng(s)))
        r = mmd_fuse1_test(X, Y, bandwidths, n_perm=n_perm, seed=1000 + s, paired=True)
        runs.append(dict(seed=s, fuse1=r["fuse1"], p_value=r["p_value"], mmd2=r["mmd2"]))
    f = np.array([r["fuse1"] for r in runs])
    return dict(fuse1_mean=float(f.mean()), fuse1_sd=float(f.std(ddof=1)) if len(f) > 1 else 0.0,
                n_positions=len(t), runs=runs)
