"""Exp 49b readout M helpers (CPU)."""
import numpy as np

from experiments.exp49b_mixture_readout import BETAS, candidate_scores, fit_beta, online_kmeans, softmax_rows


def test_fit_beta_recovers_temperature():
    rng = np.random.default_rng(0)
    s = rng.normal(size=(4000, 20))
    p = softmax_rows(3.0 * s)
    truth = np.array([rng.choice(20, p=r) for r in p])
    beta, scan = fit_beta(s, truth)
    assert len(scan) == len(BETAS)
    assert 2.0 < beta < 4.5


def test_candidate_scores_is_mean_firing_over_pattern():
    pat = np.array([[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 2.0, 2.0]])
    ps = np.array([[4.0, 2.0, 0.0, 6.0]])
    assert np.allclose(candidate_scores(ps, pat), [[3.0, 3.0]])


def test_online_kmeans_separates_clusters():
    z = np.zeros((2 + 6, 2))
    z[2:5] = [[-5, 0], [-5.1, 0], [-4.9, 0]]
    z[5:8] = [[5, 0], [5.1, 0], [4.9, 0]]
    ids = np.array([2, 5, 3, 6, 4, 7, 1, 0] * 20)
    c = online_kmeans(ids, z, 2)
    assert np.allclose(sorted(c[:, 0]), [-5, 5], atol=0.2)
