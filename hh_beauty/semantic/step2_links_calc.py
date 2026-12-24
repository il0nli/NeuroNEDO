"""WHAT IS HAPPENING: would hub->hub links become directional (this word -> next word) under the slice-validated triplet rule, at the
model's word timing? The earlier word's cells fire at a given rate until the next word arrives; the next word's cells then burst
5 spikes at 100 Hz. Prints weight change (% of baseline) per word pair, forward and backward."""
import numpy as np, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step2_calc import tri
nxt = .005 + np.arange(5) * .01
for gap in (0, 20, 50, 100):
    for hz in (20, 40, 80):
        old = np.arange(-.060 - gap / 1000, 1e-9 - gap / 1000, 1 / hz)
        print(f"earlier cells at {hz} Hz for 60 ms, silent {gap:3d} ms before the next word: forward {100 * tri(old, nxt):+.2f} | backward {100 * tri(nxt, old):+.2f}")
