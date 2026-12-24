"""WHAT IS HAPPENING: lists which words the spiking hub (80k words, seed 20) places closest to each other."""
import os, numpy as np, meaning_arm as M
z = np.load(os.path.join(M.HERE, "nofreq", "hubfix_80k_sp0.2_lr8_s20.npz")); v = list(z["vocab"]); C = M.cos(z["W"]); np.fill_diagonal(C, -9); C[:, :2] = -9
for w in ("dog", "girl", "she", "lily", "mom", "ran", "saw", "happy", "big", "park", "ball", "said", "in", "his"):
    if w in v: print(f"{w:6s} -> " + ", ".join(v[i] for i in np.argsort(-C[v.index(w)])[:5]))
