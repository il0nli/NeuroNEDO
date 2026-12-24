"""WHAT IS HAPPENING: maps where the split-dendrite cell works (test A1), picks the centre of that range, and checks that the
apical calcium spike looks physiological there and needs a somatic spike."""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hub_cell as H
WB, WA = np.r_[0., np.geomspace(.05, 1., 61)], np.r_[0., np.geomspace(.01, 1., 61)]
def ok(G): w = G[1:, :1]; c = G[:1, 1:]; b = G[1:, 1:]; return (b[..., 1] >= 5) & (b[..., 2] >= 80) & (w[..., 0] + w[..., 1] <= 3) & (c[..., 0] + c[..., 1] <= 1) & (b[..., 0] <= 1)
def inner(o):                                                        # grid steps to the nearest failing point: margin on both strengths
    P = np.pad(o, 1); d = np.zeros(o.shape, int); k = 0
    while P.any(): k += 1; d[P[1:-1, 1:-1]] = k; Q = P.copy(); Q[1:] &= P[:-1]; Q[:-1] &= P[1:]; Q[:, 1:] &= P[:, :-1]; Q[:, :-1] &= P[:, 1:]; P = Q
    return d
for ibg in (1.05, .5):
    for nm, g, sp in (("no calcium", 0., True), ("L5 strength 0.006", .006, True), ("0.1", .1, True), ("0.2", .2, True), ("0.4", .4, True), ("0.8", .8, True), ("both on basal", 0., False)):
        G = H.grid(WB, WA, g, sp, .1, ibg); o = ok(G); d = inner(o)
        if not o.any(): print(f"bg {ibg} {nm:18s}: never works"); continue
        i, j = np.unravel_index(d.argmax(), d.shape); b = G[i + 1, j + 1]; w = G[i + 1, 0]; c = G[0, j + 1]
        wr = WA[1:][o.any(0)]; br = WB[1:][o.any(1)]
        print(f"bg {ibg} {nm:18s}: {100 * o.mean():4.1f}% | word strength {br.min():.2f}-{br.max():.2f}, context {wr.min():.2f}-{wr.max():.2f} | centre word {WB[i+1]:.3f} context {WA[j+1]:.3f}, margin {d.max()} steps | "
              f"spikes word {w[1]:.0f}, context {c[0]+c[1]:.0f}, both {b[1]:.0f} at {b[2]:.0f} Hz | apical peak word {w[3]:.0f}, context {c[3]:.0f}, both {b[3]:.0f} mV")
