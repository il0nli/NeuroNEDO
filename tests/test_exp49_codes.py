"""Exp 49 code construction: keys and codes from feature-cell counts, L4's peak-relative read, output readout."""

import numpy as np

from hh_cortex_lm.embedding_codec import GloveCodec, IN_CODE, OUT_CODE, population_vector


def _bare_codec():
    return object.__new__(GloveCodec)   # _codes_from_counts needs no state


def test_codes_flags_keys_and_sum_to_one():
    ids = np.array([0, 1, 5, 9, 7])
    cnt = np.zeros((5, 254), dtype=np.float32)
    cnt[2, [3, 10]] = [1, 3]       # real word: key = 2 + most active cell
    cnt[4, 0] = 2                  # real word
    # ids[3] = 9 drove no cell: treated as "no input"
    keys, codes, n_real, n_silent = _bare_codec()._codes_from_counts(ids, cnt)
    assert keys.tolist() == [0, 1, 2 + 10, 0, 2 + 0]
    assert codes[0, 0] == 1 and codes[0].sum() == 1          # <unk>
    assert codes[1, 1] == 1 and codes[1].sum() == 1          # <eos>
    assert np.isclose(codes[2].sum(), 1) and np.isclose(codes[2, 2 + 10], 0.75)
    assert codes[3, 0] == 1 and codes[3].sum() == 1          # silent word -> no-input channel
    assert (n_real, n_silent) == (3, 1)
    assert (codes >= 0).all()


def test_l4_relative_read_is_exact_for_one_hot_and_peaks_at_one():
    from experiments.exp49_embedding_cortex import rel_code
    c = np.zeros((4, 256), dtype=np.float32)
    c[np.arange(3), [3, 0, 255]] = 1.0
    r = rel_code(c)
    assert np.array_equal(r.view(np.uint32), c.view(np.uint32))   # bit for bit, including the all-zero row
    g = np.zeros((1, 256), dtype=np.float32); g[0, [4, 9, 20]] = [0.2, 0.5, 0.3]
    assert np.isclose(rel_code(g).max(), 1.0) and np.isclose(rel_code(g)[0, 4], 0.4)


def test_population_vector_recovers_value_and_silent_pool_is_zero():
    z = np.array([[-1.3, 0.0, 2.1]])
    pat = OUT_CODE.encode(z)
    pat[0, 1] = 0.0                                             # a silent pool
    v = population_vector(pat)
    assert abs(v[0, 0] - (-1.3)) < 0.05 and v[0, 1] == 0.0 and abs(v[0, 2] - 2.1) < 0.1


def test_input_pools_are_narrow():
    a = IN_CODE.encode(np.array([0.3]))[0]
    assert 1 <= (a > 0).sum() <= 3
