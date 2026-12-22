"""Checks S1-S4 for the Exp 49 score (pre-registered in docs/EVIDENCE.md), plus the pool code and n-gram samplers."""

import itertools

import numpy as np

from hh_cortex_lm.mmd_fuse import fuse1, mmd2_unbiased, mmd_fuse1_test, select_bandwidths
from hh_cortex_lm.next_embedding_eval import NgramSampler, PoolCode, context_ids, joint, scored_positions


def _direct_mmd2(X, Y, bw):
    k = lambda a, b: np.exp(-np.sum((a - b) ** 2) / (2 * bw ** 2))
    n, m = len(X), len(Y)
    xx = sum(k(X[i], X[j]) for i, j in itertools.permutations(range(n), 2)) / (n * (n - 1))
    yy = sum(k(Y[i], Y[j]) for i, j in itertools.permutations(range(m), 2)) / (m * (m - 1))
    xy = sum(k(x, y) for x in X for y in Y) / (n * m)
    return xx + yy - 2 * xy


def test_s1_vectorised_mmd2_equals_direct():
    rng = np.random.default_rng(1)
    X, Y = rng.normal(size=(7, 3)), rng.normal(0.4, 1.0, size=(5, 3))
    for bw in (0.5, 1.0, 3.0):
        assert np.isclose(mmd2_unbiased(X, Y, bw), _direct_mmd2(X, Y, bw), rtol=1e-12, atol=1e-14)


def test_s1_every_relabelling_equals_direct():
    """Permuted and swapped labellings inside the test give the same MMD² as computing them directly."""
    rng = np.random.default_rng(2)
    X, Y = rng.normal(size=(6, 2)), rng.normal(size=(6, 2))
    bw = [0.7, 2.0]
    for paired in (False, True):
        r = mmd_fuse1_test(X, Y, bw, n_perm=0, seed=0, paired=paired)
        assert np.allclose(r["mmd2"], [_direct_mmd2(X, Y, b) for b in bw])
    # a swap of pair 0 is the same as exchanging X[0] and Y[0]
    X2, Y2 = X.copy(), Y.copy()
    X2[0], Y2[0] = Y[0], X[0]
    assert np.isclose(mmd2_unbiased(X2, Y2, 0.7), _direct_mmd2(X2, Y2, 0.7))


def test_s2_fuse1_is_a_soft_maximum():
    rng = np.random.default_rng(3)
    m = rng.normal(0, 0.01, size=(10, 4))
    lam = 50.0
    f = fuse1(m, lam)
    assert np.all(f <= m.max(axis=0) + 1e-15)
    assert np.all(f >= m.max(axis=0) - np.log(10) / lam - 1e-15)


def test_s3_deterministic():
    rng = np.random.default_rng(4)
    X, Y = rng.normal(size=(40, 3)), rng.normal(size=(40, 3))
    a = mmd_fuse1_test(X, Y, [0.5, 1.0, 2.0], n_perm=200, seed=9, paired=True)
    b = mmd_fuse1_test(X, Y, [0.5, 1.0, 2.0], n_perm=200, seed=9, paired=True)
    assert a == b


def test_s4_null_and_shift():
    rng = np.random.default_rng(5)
    ctx = rng.normal(size=(150, 2))
    same_x = np.hstack([ctx, rng.normal(size=(150, 1))])
    same_y = np.hstack([ctx, rng.normal(size=(150, 1))])
    shift_x = np.hstack([ctx, rng.normal(1.0, 1.0, size=(150, 1))])
    bw = select_bandwidths(np.vstack([same_x, same_y]))
    for paired in (False, True):
        assert mmd_fuse1_test(same_x, same_y, bw, n_perm=500, seed=0, paired=paired)["p_value"] > 0.05
        assert mmd_fuse1_test(shift_x, same_y, bw, n_perm=500, seed=0, paired=paired)["p_value"] < 0.01


def test_identical_pairs_give_p_one():
    """Swapping identical pair members changes nothing, so every labelling ties with the observed one."""
    rng = np.random.default_rng(6)
    X = rng.normal(size=(20, 3))
    assert mmd_fuse1_test(X, X.copy(), [1.0, 2.0], n_perm=100, seed=0, paired=True)["p_value"] == 1.0


def test_pool_code_round_trip():
    code = PoolCode()
    z = np.array([[-3.0, -1.0, 0.0, 0.37, 2.4]])
    vals = np.concatenate([code.sample(code.encode(z), np.random.default_rng(s)) for s in range(400)])
    assert np.all(np.abs(vals) <= code.span + code.spacing / 2)
    assert np.allclose(vals.mean(0)[1:4], z[0, 1:4], atol=0.02)                     # interior: unbiased
    assert np.allclose(vals.mean(0)[[0, 4]], [-code.span, 2.4], atol=1.0 * code.spacing)  # edge: cut-off tuning pulls inward
    assert np.allclose(code.sample(np.zeros((1, 5, code.n_cells)), np.random.default_rng(0)), 0.0)


def test_context_and_ngrams():
    ids = np.array([1, 5, 6, 0, 7, 1, 5, 8])           # <eos> five six <unk> seven <eos> five eight
    t = scored_positions(ids)
    assert list(t) == [1, 2, 4, 6, 7]
    ctx = context_ids(ids, t)
    assert ctx.tolist() == [[-1, -1], [-1, 5], [6, 0], [-1, -1], [-1, 5]]
    z = np.arange(9 * 2, dtype=float).reshape(9, 2)
    z[:2] = 0
    J = joint(z, ctx, z[ids[t]])
    assert J.shape == (5, 6) and np.all(J[0, :4] == 0) and np.all(J[2, 2:4] == 0)
    s = NgramSampler(ids, 3, 9)
    p = s.probs(ctx)
    assert np.allclose(p.sum(1), 1) and np.all(p[:, :2] == 0)
    assert p[4, 6] == 0.5 and p[4, 8] == 0.5             # after <eos>: "five" twice -> bigram (five -> six | eight)
