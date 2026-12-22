"""MMD-FUSE₁: the unnormalised MMD-FUSE two-sample statistic, with fixed Gaussian kernels, and its randomisation test.

Biggs, Schrab & Gretton (NeurIPS 2023), "MMD-FUSE: Learning and Combining Kernels for Two-Sample Testing Without Data
Splitting":

    FUSE₁ = (1/λ) · log( (1/r) Σ_k exp(λ · MMD²_k) ),   λ = √(n(n−1)),   n = the smaller sample size,

with MMD²_k the unbiased estimate (within-sample diagonal terms left out) for kernel k. It is a soft maximum over kernels:
max_k MMD²_k − log(r)/λ ≤ FUSE₁ ≤ max_k MMD²_k.

Differences from the reference implementation (github.com/antoninschrab/mmdfuse), all deliberate:
- the unnormalised FUSE₁ (the code implements the normalised FUSE_N, which divides each MMD² by a variance term);
- Gaussian kernels only, with bandwidths given by the caller and fixed in advance, so that different predictors are
  scored with the same kernels (the reference code picks bandwidths from each test's pooled sample);
- `paired=True`: for samples that come in pairs (X_i, Y_i) sharing a context, the randomisation swaps the two members of
  each pair instead of permuting all labels.
"""

import numpy as np

__all__ = ["select_bandwidths", "mmd2_unbiased", "fuse1", "mmd_fuse1_test"]


def _sq_dists(Z: np.ndarray) -> np.ndarray:
    sq = np.einsum("ij,ij->i", Z, Z)
    D = sq[:, None] + sq[None, :] - 2.0 * (Z @ Z.T)
    np.maximum(D, 0.0, out=D)
    np.fill_diagonal(D, 0.0)
    return D


def select_bandwidths(sample: np.ndarray, n_bandwidths: int = 10) -> np.ndarray:
    """`n_bandwidths` values evenly spaced from half the 5th to twice the 95th percentile of pairwise distances."""
    d = np.sqrt(_sq_dists(np.asarray(sample, dtype=np.float64))[np.triu_indices(len(sample), 1)])
    return np.linspace(0.5 * np.quantile(d, 0.05), 2.0 * np.quantile(d, 0.95), n_bandwidths)


def _mmd2_columns(K: np.ndarray, A: np.ndarray, n: int, m: int) -> np.ndarray:
    """Unbiased MMD² for every labelling in A (N, B): column b marks the points labelled X. K has a zero diagonal."""
    KA = K @ A
    aKa = np.einsum("ij,ij->j", A, KA)           # sum over X pairs (i != j because the diagonal is zero)
    aKb = np.einsum("ij,ij->j", 1.0 - A, KA)     # sum over (Y, X) pairs
    bKb = K.sum() - 2.0 * aKb - aKa              # 1ᵀK1 = aKa + 2 aKb + bKb
    return aKa / (n * (n - 1)) + bKb / (m * (m - 1)) - 2.0 * aKb / (n * m)


def mmd2_unbiased(X: np.ndarray, Y: np.ndarray, bandwidth: float) -> float:
    """Unbiased MMD² between X and Y for one Gaussian kernel."""
    Z = np.vstack([X, Y]).astype(np.float64)
    K = np.exp(-_sq_dists(Z) / (2.0 * bandwidth ** 2))
    np.fill_diagonal(K, 0.0)
    a = np.zeros((len(Z), 1))
    a[: len(X)] = 1.0
    return float(_mmd2_columns(K, a, len(X), len(Y))[0])


def fuse1(mmd2: np.ndarray, lam: float) -> np.ndarray:
    """FUSE₁ from MMD² values with kernels along axis 0, as a numerically stable log-mean-exp."""
    x = lam * np.asarray(mmd2, dtype=np.float64)
    top = x.max(axis=0)
    return (top + np.log(np.mean(np.exp(x - top), axis=0))) / lam


def mmd_fuse1_test(X, Y, bandwidths, n_perm: int = 2000, seed: int = 0, paired: bool = False) -> dict:
    """FUSE₁ of X against Y, and its randomisation p-value.

    The observed labelling is included among the `n_perm + 1` labellings; p = fraction with FUSE₁ >= the observed value
    (to within rounding: 1e-10 of the largest |FUSE₁|).
    """
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    n, m = len(X), len(Y)
    assert n >= 2 and m >= 2 and X.shape[1] == Y.shape[1]
    bandwidths = np.asarray(bandwidths, dtype=np.float64)
    rng = np.random.default_rng(seed)

    A = np.zeros((n + m, n_perm + 1))
    A[:n, 0] = 1.0                                   # column 0: the observed labelling
    if paired:
        assert n == m, "paired samples must have equal size"
        swap = rng.random((n, n_perm)) < 0.5
        A[:n, 1:] = ~swap
        A[n:, 1:] = swap
    else:
        for b in range(1, n_perm + 1):
            A[rng.permutation(n + m)[:n], b] = 1.0

    D = _sq_dists(np.vstack([X, Y]))
    mmd2 = np.empty((len(bandwidths), n_perm + 1))
    for k, bw in enumerate(bandwidths):
        K = np.exp(-D / (2.0 * bw ** 2))
        np.fill_diagonal(K, 0.0)
        mmd2[k] = _mmd2_columns(K, A, n, m)

    nmin = min(n, m)
    lam = float(np.sqrt(nmin * (nmin - 1)))
    stats = fuse1(mmd2, lam)
    tol = 1e-10 * float(np.abs(stats).max())     # labellings that give the same data differ only by rounding
    return dict(
        fuse1=float(stats[0]), p_value=float(np.mean(stats >= stats[0] - tol)), mmd2=mmd2[:, 0].tolist(),
        bandwidths=bandwidths.tolist(), lam=lam, n=n, m=m, n_perm=n_perm, seed=seed, paired=paired,
    )
