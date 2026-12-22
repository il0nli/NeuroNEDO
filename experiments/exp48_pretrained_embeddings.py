"""Experiment 48: Exp 24 with the hub's word -> concept synapses taken from pretrained word vectors.

Exp 24's own code is run unmodified; only the table given to `HierarchicalATL96` changes. Arms:
  learned        Exp 24 as published (random table, learned online)
  glove_init     GloVe table as the starting point, then learned online
  glove_fixed    GloVe table, never updated
  shuffled_fixed same table with rows assigned to the wrong words, never updated (control for glove_fixed)
  glove_channels (Exp 48b) GloVe as 100 fixed ON/OFF input channels; the channel -> concept synapses are learned

Usage (one arm per process, run arms one after another):
  PYTHONPATH=.:src python -u experiments/exp48_pretrained_embeddings.py --arm glove_fixed --scale 16k
"""

import argparse
import functools
import json
import os
import sys

import experiments.exp24_lateral_segregated_cortex as exp24
from experiments.exp01_stm_ltm_plasticity import load_tinystories
from hh_cortex_lm.embeddings import channel_activities, concept_synapses, load_vectors
from hh_cortex_lm.hierarchical_atl import HierarchicalATL96

ARMS = {  # name: (use GloVe, shuffled, fixed)
    "learned": (False, False, False),
    "glove_init": (True, False, False),
    "glove_fixed": (True, False, True),
    "shuffled_fixed": (True, True, True),
    "glove_channels": (True, False, False),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=ARMS, required=True)
    ap.add_argument("--scale", choices=("16k", "80k"), default="16k")
    args = ap.parse_args()
    glove, shuffled, fixed = ARMS[args.arm]

    dst = f"results/step2_exp48_{args.arm}_{args.scale}.json"
    if os.path.exists(dst):
        sys.exit(f"{dst} already exists; move it first")

    if glove:
        n_tokens = (80000 if args.scale == "80k" else 16000) + 2500  # must match exp24, which fixes the vocabulary
        _, vocab, _ = load_tinystories(max_tokens=n_tokens, vocab_size=256)
        if args.arm == "glove_channels":
            hub_args = dict(sens_channels=channel_activities(load_vectors(vocab)))
        else:
            hub_args = dict(sens_table=concept_synapses(load_vectors(vocab), shuffle=shuffled), sens_fixed=fixed)
        exp24.HierarchicalATL96 = functools.partial(HierarchicalATL96, **hub_args)
    print(f"EXP 48 arm = {args.arm}")
    # exp24.main() writes to a fixed path that holds the committed Exp 24 result: send that one write to ours instead
    src, tmp = f"results/step2_exp24_lateral_seg_{args.scale}.json", dst + ".tmp"
    exp24.open = lambda path, *a, **k: open(tmp if path == src else path, *a, **k)
    sys.argv = [sys.argv[0], "--scale", args.scale, "--save-weights", f"results/exp48_weights_{args.arm}_{args.scale}.npz"]
    exp24.main()

    with open(tmp) as f:
        out = json.load(f)
    out.update(experiment=f"Exp48_{args.arm}_{args.scale}", arm=args.arm)
    with open(dst, "w") as f:
        json.dump(out, f, indent=2)
    os.remove(tmp)
    print(f"Saved {dst}")


if __name__ == "__main__":
    main()
