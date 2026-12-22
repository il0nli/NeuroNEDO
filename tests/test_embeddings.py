import numpy as np
import pytest

from experiments.exp01_stm_ltm_plasticity import load_tinystories
from hh_cortex_lm.embeddings import concept_synapses, load_vectors
from hh_cortex_lm.hierarchical_atl import NE_H, HierarchicalATL96


@pytest.fixture(scope="module")
def corpus():
    return load_tinystories(max_tokens=18500, vocab_size=256)


@pytest.fixture(scope="module")
def table(corpus):
    return concept_synapses(load_vectors(corpus[1]))


def _run(hub, ids, do_learn=True):
    ids = np.asarray(ids)
    p1 = np.r_[-1, ids[:-1]]
    p2 = np.r_[-1, -1, ids[:-2]]
    return hub.run_chunk(ids, p1, p2, np.zeros((len(ids), 256), np.float32), np.ones(len(ids)), do_learn=do_learn)


def test_table_obeys_dale_budget_and_cap(table):
    assert (table >= 0).all() and not table[:2].any()
    np.testing.assert_allclose(table[2:].sum(1), 0.96, atol=1e-5)
    assert ((table[2:] > 0).sum(1) == 6).all() and table.max() <= 0.24 + 1e-6


def test_shuffle_moves_every_row_and_changes_nothing_else(corpus, table):
    sh = concept_synapses(load_vectors(corpus[1]), shuffle=True)
    assert (np.abs(sh[2:] - table[2:]).sum(1) > 0).mean() > 0.98  # near-synonyms may share a row
    np.testing.assert_array_equal(np.sort(sh[2:], axis=0), np.sort(table[2:], axis=0))


def test_unknown_word_is_an_error():
    with pytest.raises(KeyError):
        load_vectors(["<unk>", "<eos>", "zzqx"])


def test_fixed_table_survives_learning_and_replay_while_predictor_learns(corpus, table):
    hub = HierarchicalATL96(sens_table=table, sens_fixed=True)
    c2c = np.array(hub.W_c2c)
    _run(hub, corpus[0][:64])
    hub.run_ripple_replay(np.array([5, 9]), np.array([7, 12]))
    np.testing.assert_array_equal(np.array(hub.W_sens).reshape(-1, NE_H), table)
    assert (np.array(hub.W_c2c) != c2c).any()


def test_init_table_is_learned_from(corpus, table):
    hub = HierarchicalATL96(sens_table=table)
    np.testing.assert_array_equal(np.array(hub.W_sens).reshape(-1, NE_H), table)
    _run(hub, corpus[0][:64])
    assert (np.array(hub.W_sens).reshape(-1, NE_H) != table).any()
