"""WHAT IS HAPPENING: seconds-to-minutes calculations that set the step 2 spec (no spiking simulation yet).
(1) What the slice-validated triplet rule does for the spike patterns a word slot would produce.
(2) The rate hub at smaller sizes, with left context only or both sides.
(3) The rate hub with the idealised "minus chance" rule swapped for the triplet rule: no correction, or with chance removed by
    inhibition before spiking."""
import sys, os, numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
TP, TM, TY, A3P, A2M = .0168, .0337, .114, 6.5e-3, 7.1e-3       # Pfister & Gerstner 2006, visual cortex, minimal triplet
def tri(pre, post):
    ev = sorted([(t, 0) for t in pre] + [(t, 1) for t in post]); r1 = o1 = o2 = w = 0.0; last = None
    for t, k in ev:
        if last is not None: g = t - last; r1 *= np.exp(-g / TP); o1 *= np.exp(-g / TM); o2 *= np.exp(-g / TY)
        last = t
        if k == 0: w -= o1 * A2M; r1 += 1
        else: w += r1 * A3P * o2; o1 += 1; o2 += 1
    return w
PRE = np.arange(5) * .010
def dw(n, hz=100., off=.005): return tri(PRE, off + np.arange(n) / hz)
src = open(os.path.join(HERE, "meaning_arm.py")).read().split("VAR = {")[0].replace("__file__", repr(os.path.join(HERE, "x.py")))
OLD = src[src.index("            win = topk(drive(A, B0, c0, w) - th + g * a, KA)"):src.index("            if variant >= 2:\n                y = ")]
def build(n, rule):
    s = src.replace("N, KA, VOC = 1024, 51, 256", f"N, KA, VOC = {n}, {round(n * .05)}, 256")
    if rule != "cov":
        sub = "a - 0.0" if rule == "tri" else "sc * a - avg[p]"                                  # "tri_inh": inhibition cancels each cell's mean drive first
        s = s.replace(OLD, f"""            sc = 1 / np.sqrt(V * cnt[c] / (t + V)); net = {sub}
            win = topk(drive(A, B0, c0, w) - th + g * net, KA); b = np.zeros(N)
            for i in win: b[i] = {dw(5)} if net[i] > 0 else {dw(2)}
            A[w] *= 1 - leak; A[w] = np.maximum(A[w] + b, 0.0)
            avg[p] += (sc * a - avg[p]) / min(t + 1.0, 2000.0)
""")
    d = {}; exec(compile(s, f"{n}{rule}", "exec"), d); return d
CACHE = {}; B = {}
def init():
    import meaning_arm as M
    for k in (16000, 80000): B[k] = M.Bench(k)
def run(j):
    n, rule, ntr, right, p, sd = j; b = B[ntr]
    if (n, rule) not in CACHE: CACHE[n, rule] = build(n, rule)
    D, S = CACHE[n, rule]["train"](b.tr, b.V, 0, *p, 0.0, right, sd); return j, b.t2(D), b.t2(S)
if __name__ == "__main__":
    print("(1) triplet rule, 5 word spikes at 100 Hz; weight change (% of baseline) by hub-cell spikes in the slot")
    print("   hub spikes at 100 Hz: " + " | ".join(f"{n}: {100 * dw(n):+.2f}" for n in range(6)))
    print(f"   one stray hub spike 10 ms before the word: {100 * tri(PRE, [-.01]):+.2f} | hub burst one word later (150 ms): {100 * tri(PRE, .15 + np.arange(5) * .01):+.3f}")
    jobs = [(n, "cov", ntr, r, (.5, .003, 0.), sd) for n in (256, 512, 1024) for ntr in (16000, 80000) for r in (True, False) for sd in range(3)]
    jobs += [(256, rl, ntr, False, (g, l, 0.), sd) for rl in ("tri", "tri_inh") for ntr in (16000, 80000) for g in (.5, 2., 8.) for l in (0., .003, .01) for sd in range(3)]
    out = {}
    with Pool(8, init) as P:
        for j, a, f in P.imap_unordered(run, jobs, chunksize=1): out.setdefault(j[:5], []).append((a, f))
    print("(2)+(3) cross-context links T2 (graded weights / fired code), mean of 3 seeds")
    for k in sorted(out, key=str): m = np.mean(out[k], 0); print(f"   N={k[0]:4d} {k[1]:8s} {k[2] // 1000}k {'both sides' if k[3] else 'left only '} g={k[4][0]} leak={k[4][1]}: {m[0]:.3f} / {m[1]:.3f}")
