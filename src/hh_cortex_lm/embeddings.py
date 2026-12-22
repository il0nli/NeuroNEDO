"""Pretrained word vectors as word -> concept synapses for the ATL-96 hub (`HierarchicalATL96.W_sens`).

Signed dense vectors cannot be used as synapses directly (Dale's law), so each of the 96 concept cells is given a
preferred direction (a spherical k-means centroid of the vocabulary's vectors) and each word connects to its `k` best
matching cells. Fan-out (6) and summed weight (0.96) equal the hub's own random initialisation, so arms differ only in
which cells a word reaches and how its fixed budget is shared.

Vectors: GloVe 6B 50d (Pennington et al. 2014, Public Domain Dedication and License), reduced to the word types in the
first 82,500 TinyStories tokens.
"""

from pathlib import Path

import numpy as np

GLOVE_PATH = Path(__file__).resolve().parents[2] / "assets" / "glove6b50d_tinystories.txt"
N_SPECIAL = 2  # <unk>, <eos>: no sensory synapses, as in the hub's own initialisation


def load_vectors(vocab: list[str], path: Path = GLOVE_PATH) -> np.ndarray:
    """(len(vocab) - 2, d) vectors for vocab[2:]. Raises if any word has no vector."""
    want = set(vocab[N_SPECIAL:])
    table = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            word, _, rest = line.partition(" ")
            if word in want:
                table[word] = np.array(rest.split(), dtype=np.float64)
    missing = sorted(want - table.keys())
    if missing:
        raise KeyError(f"no pretrained vector for {missing}")
    return np.stack([table[w] for w in vocab[N_SPECIAL:]])


def _unit(a: np.ndarray) -> np.ndarray:
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)


def _capped_budget(row: np.ndarray, budget: float, cap: float) -> np.ndarray:
    """Scale a non-negative row to sum to `budget` with no entry above `cap`."""
    out = np.zeros_like(row)
    free = row > 0
    assert free.sum() * cap >= budget
    while True:
        scaled = row * (budget - out[~free].sum()) / row[free].sum()
        over = free & (scaled > cap)
        if not over.any():
            out[free] = scaled[free]
            return out
        out[over] = cap
        free &= ~over


def concept_synapses(
    vectors: np.ndarray, n_concept: int = 96, k: int = 6, budget: float = 0.96, cap: float = 0.24,
    seed: int = 25, shuffle: bool = False,
) -> np.ndarray:
    """(n_words + 2, n_concept) non-negative synapses, first two rows zero.

    `shuffle=True` is the control: the same rows, each given to a different word.
    """
    rng = np.random.default_rng(seed)
    x = _unit(vectors - vectors.mean(axis=0))
    cells = x[rng.choice(len(x), n_concept, replace=False)]
    for _ in range(30):
        owner = np.argmax(x @ cells.T, axis=1)
        cells = _unit(np.stack([x[owner == j].sum(axis=0) if (owner == j).any() else cells[j] for j in range(n_concept)]))
    match = x @ cells.T
    W = np.zeros((len(x) + N_SPECIAL, n_concept), dtype=np.float32)
    for w, m in enumerate(match):
        top = np.argsort(-m)[:k]
        row = np.zeros(n_concept)
        row[top] = np.maximum(m[top], 1e-3)
        W[w + N_SPECIAL] = _capped_budget(row, budget, cap)
    if shuffle:
        order = rng.permutation(len(x)) + N_SPECIAL  # one cycle through all words, so none keeps its own row
        W[order] = W[np.roll(order, 1)]
    return W


def channel_activities(vectors: np.ndarray) -> np.ndarray:
    """(n_words + 2, 2 * d) fixed input-channel activities, first two rows zero: an ON and an OFF channel per dimension.

    Vectors are centred on the vocabulary mean (GloVe shares a large common direction), split into ON = max(x, 0) and
    OFF = max(-x, 0) so every activity is a non-negative rate, and scaled so each word's activities sum to 1: every
    word then delivers the same total drive through any channel -> concept synapses of fixed row budget.
    """
    x = vectors - vectors.mean(axis=0)
    act = np.concatenate([np.maximum(x, 0.0), np.maximum(-x, 0.0)], axis=1)
    act /= act.sum(axis=1, keepdims=True)
    out = np.zeros((len(x) + N_SPECIAL, act.shape[1]), dtype=np.float32)
    out[N_SPECIAL:] = act
    return out
