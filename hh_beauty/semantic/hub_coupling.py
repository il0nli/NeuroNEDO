"""WHAT IS HAPPENING: context alone should prime a cell, not fire it. In real cells the apical tuft is electrically remote from the soma.
We vary that coupling (and the calcium spike strength) in the single cell at the excitability the network settles at (1.40), and ask:
how weak a word synapse can still give a burst with context, while context alone gives at most 1 spike?"""
import os, itertools, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); src = open(os.path.join(HERE, "hub_cell.py")).read().split("if __name__")[0]
src = src.replace("if abs(t - (10 + 20 * k)) < dt / 2:", "if abs(t - (78 + 10 * k)) < dt / 2:")                     # context arrives with the word
a = "g = GLD + GDS + e + gc; Vi = (GLD * EL + GDS * Vs + gc * 120) / g; Va"; assert src.count(a) == 1
src = src.replace(a, "g = GLD + GDA + e + gc; Vi = (GLD * EL + GDA * Vs + gc * 120) / g; Va")
WB, WA = np.r_[0., np.geomspace(.01, .6, 50)], np.r_[0., np.geomspace(.02, 1.5, 50)]
print("soma<-apical, apical<-soma, calcium | grid meeting A1 | weakest usable word synapse | context strength there | apical peak, spikes (both) at that point")
for gsa, gda, gca in itertools.product((.12, .08, .05, .03), (.12, .06), (.2, .4, .8)):
    if gda > gsa * 1.01 and gda == .12 and gsa < .08: pass
    H = {}; exec(compile(src.replace("GSB, GSA = .14, .12", f"GSB, GSA, GDA = .14, {gsa}, {gda}"), "c", "exec"), H); G = H["grid"](WB, WA, gca, True, .1, 1.40)
    w, c, b = G[1:, :1], G[:1, 1:], G[1:, 1:]; o = (b[..., 1] >= 5) & (b[..., 2] >= 80) & (w[..., 0] + w[..., 1] <= 3) & (c[..., 0] + c[..., 1] <= 1) & (b[..., 0] <= 1)
    if not o.any(): print(f"{gsa:.2f} {gda:.2f} {gca:.1f} | never"); continue
    i = np.nonzero(o.any(1))[0][0]; j = np.nonzero(o[i])[0]; j = j[len(j) // 2]; print(f"{gsa:.2f} {gda:.2f} {gca:.1f} | {100 * o.mean():4.1f}% | {WB[i + 1]:.3f} | {WA[j + 1]:.2f} | {b[i, j, 3]:.0f} mV, {b[i, j, 1]:.0f}", flush=True)
