"""symmetry_check: seconds-long test of the prediction that identical birth weights never break symmetry.

What is happening, in plain words: build the model with every synapse identical (and, for contrast, identical strength
but random wiring), train it on 6k words, and measure how different the 1536 hidden cells' weights are from each other.
Zero spread = every hidden cell is a copy of every other one.
"""
import sys, numpy as np, mlx.core as mx
from experiments.exp37_scale_v1024_prose import load_scaled_splits
from hh_cortex_lm.p43w_cortex import P43Cortex
sp = load_scaled_splits(6000, 2000, vocab_size=1024)
for wired in (False, True):
    m = P43Cortex(vocab_size=1024, hidden_dim=512, feat_dim=128, seed=32); m.online_every = 0
    m.fb_mode = 'kp'; m.bw_mode = 'kp'; m.setup_const(0.5, wired)
    m.train_stream(sp['train_ids'], n_readers=32, log_every=0, n_steps=300, echo_sc=0.45, eps_pv=0.04, lr_q=0.042, lr_w=0.038,
                   lr_e=0.038, lr_qs=0.015, lr_rec=0.015, q_cap=2.5, vleak=350000.0)
    Wb = np.array(m.Wbp - m.Wbm); Q = np.array(m.Qp - m.Qm)
    print(f"{'wired   ' if wired else 'identical'}: spread across hidden cells of input weights {Wb.std(axis=0).mean():.2e}, "
          f"of readout weights {Q.std(axis=1).mean():.2e} | weight size {np.abs(Wb).mean():.2e}")
