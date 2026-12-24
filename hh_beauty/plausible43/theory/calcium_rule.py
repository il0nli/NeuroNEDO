"""calcium_rule: seconds-long single-synapse test of calcium-controlled plasticity, before touching the language model.

What is happening, in plain words:
  Postsynaptic cell = the model's Hodgkin-Huxley soma + a short cable: a proximal dendrite segment (where the spine sits,
  strongly coupled to the soma, so the back-propagating spike invades it) and a larger distal segment behind it (it
  charges during the spike and slowly discharges back -> the slow after-depolarisation tail real dendrites show).
  The synapse has NMDA receptors: a presynaptic spike binds glutamate (unbinds over ~70 ms); the channel opens only while
  glutamate is bound AND the spine is depolarised enough to expel the magnesium plug (Jahr-Stevens block). Its current
  depolarises the spine further (more unblock) - a regenerative, supralinear coincidence switch. Its calcium enters the
  spine; a few voltage-gated calcium channels add a little during the spike. Spine calcium rises with diminishing
  increases (influx x (1 - Ca)), drains with ~30 ms time constant.
  The weight changes all the time by Omega(Ca): 0 at zero calcium, negative in a middle band, positive near the top.

  Part 1 measures peak calcium for each firing order with no thresholds involved, over a sweep of NMDA conductance:
  does the mechanism itself order them  alone < post-then-pre < pre-then-post?
  Part 2 sets the two thresholds between the measured levels and runs a pairing protocol over -100..+100 ms timing.
"""
import sys, numpy as np
sys.path.insert(0, ".")
from hh_cortex_lm.neurons import pyr_rates, PYR_PARAMS as P

DT = 0.025
G_SP, G_PD = 8.0, 0.3           # soma->proximal (strong: active dendrites carry the spike) and proximal<->distal coupling
C_SH = 0.01                     # spine head: tiny capacitance (fast), joined to the proximal dendrite by a thin neck
C_DIST = 6.0                    # distal segment is larger (more capacitance), so it discharges slowly
G_L = 0.1                       # dendritic leak
TAU_GLU, E_CA, TAU_CA = 70.0, 130.0, 30.0
K_CA_NMDA, K_CA_VGCC = 0.0006, 0.0006   # spike-evoked spine calcium ~ synaptic NMDA calcium (Yuste & Denk 1995)


def mg_block(V):
    return 1.0 / (1.0 + (1.0 / 3.57) * np.exp(-0.062 * V))


def run(pre_times, post_times, T, g_nmda, theta=None, g_neck=0.1):
    """Batch over arrays: pre_times/post_times are lists (per batch item) of spike times; g_nmda array per item."""
    B = len(g_nmda); n = int(T / DT); g_nmda = np.asarray(g_nmda, float)
    Vs = np.full(B, -70.0); Vp = Vs.copy(); Vq = Vs.copy(); Vh = Vs.copy(); g_neck = np.broadcast_to(np.asarray(g_neck, float), (B,))
    am, bm, ah, bh, an, bn, pinf, _ = pyr_rates(np.array([-70.0]))
    m = np.full(B, am[0] / (am[0] + bm[0])); h = np.full(B, ah[0] / (ah[0] + bh[0])); nn = np.full(B, an[0] / (an[0] + bn[0])); p = np.full(B, pinf[0])
    glu = np.zeros(B); ca = np.zeros(B); w = np.zeros(B); peak = np.zeros(B)
    pre_k = np.zeros((n, B), bool); pulse = np.zeros((n, B))
    for b in range(B):
        for t in pre_times[b]: pre_k[int(t / DT), b] = True
        for t in post_times[b]: pulse[int(t / DT): int((t + 2.0) / DT), b] = 40.0
    vp_tr = np.zeros((n, B))
    for k in range(n):
        glu = np.where(pre_k[k], glu + 0.6 * (1 - glu), glu) * np.exp(-DT / TAU_GLU)
        am, bm, ah, bh, an, bn, pinf, taum = pyr_rates(Vs)
        m += (am / (am + bm) - m) * -np.expm1(-DT * (am + bm)); h += (ah / (ah + bh) - h) * -np.expm1(-DT * (ah + bh))
        nn += (an / (an + bn) - nn) * -np.expm1(-DT * (an + bn)); p += (pinf - p) * -np.expm1(-DT / taum)
        I_ion = P.g_Na * m**3 * h * (Vs - P.E_Na) + P.g_K * nn**4 * (Vs - P.E_K) + P.g_M * p * (Vs - P.E_K) + P.g_L_s * (Vs - P.E_L)
        Bk = mg_block(Vh)
        I_nmda = g_nmda * glu * Bk * (0.0 - Vh)                       # NMDA current depolarises the spine head
        dVs = (pulse[k] - I_ion + P.g_sd * (Vp - Vs)) / P.C_m
        dVp = (-G_L * (Vp - P.E_L) + G_SP * (Vs - Vp) + G_PD * (Vq - Vp)) / P.C_m
        dVq = (-G_L * (Vq - P.E_L) + G_PD * (Vp - Vq)) / C_DIST
        dVh = (g_neck * (Vp - Vh) + I_nmda) / C_SH
        sub = 4
        for _ in range(sub):                                          # spine head is fast: substeps for stability
            Vh = Vh + (DT / sub) * (g_neck * (Vp - Vh) + g_nmda * glu * mg_block(Vh) * (0.0 - Vh)) / C_SH
        Vs, Vp, Vq = Vs + DT * dVs, Vp + DT * dVp, Vq + DT * dVq
        Bk = mg_block(Vh)
        influx = K_CA_NMDA * g_nmda * glu * Bk * np.maximum(0, E_CA - Vh) + K_CA_VGCC * np.maximum(0, Vh + 30) * np.maximum(0, E_CA - Vh) / 100
        ca += DT * influx * (1 - ca) - DT * ca / TAU_CA
        peak = np.maximum(peak, ca); vp_tr[k] = Vh
        if theta is not None:
            td, tp = theta
            omega = 1 / (1 + np.exp(-(ca - tp) / 0.005)) - 0.45 / (1 + np.exp(-(ca - td) / 0.005))
            w += DT * omega
    return peak, w, vp_tr


if __name__ == "__main__":
    gs = [(gn, nk) for nk in (0.03, 0.1, 0.3) for gn in (0.02, 0.05, 0.1, 0.2, 0.4)]
    names = ["pre alone", "post alone", "post->pre -10", "pre->post +10"]
    pre = {"pre alone": [50.0], "post alone": [], "post->pre -10": [60.0], "pre->post +10": [50.0]}
    post = {"pre alone": [], "post alone": [50.0], "post->pre -10": [50.0], "pre->post +10": [60.0]}
    items = [(g, nm) for g in gs for nm in names]
    peak, _, vp = run([pre[nm] for g, nm in items], [post[nm] for g, nm in items], 300.0, [g[0] for g, nm in items], g_neck=[g[1] for g, nm in items])
    i_post = names.index("post alone"); k50 = int(50 / 0.025)
    print("spine-head voltage after a lone post spike: " + ", ".join(f"+{d} ms {vp[k50 + int(d / 0.025), i_post]:.0f} mV" for d in (1, 5, 10, 20, 40)))
    best = None
    for gi, g in enumerate(gs):
        pk = dict(zip(names, peak[gi * 4:(gi + 1) * 4]))
        lo = max(pk["pre alone"], pk["post alone"]); mid = pk["post->pre -10"]; hi = pk["pre->post +10"]
        ok = hi > 1.3 * mid and mid > 1.3 * lo
        print(f"Part 1  g_NMDA {g[0]:4.2f} neck {g[1]:4.2f}: pre alone {pk['pre alone']:.3f} | post alone {pk['post alone']:.3f} | post->pre {mid:.3f} | pre->post {hi:.3f}  -> separated low<mid<high: {ok}")
        if ok and best is None: best = (g, lo, mid, hi)
    if best is None:
        print("no conductance separates the three levels; stop here"); sys.exit()
    g, lo, mid, hi = best
    theta = ((lo + mid) / 2, (mid + hi) / 2)
    print(f"Part 2  g_NMDA {g[0]} neck {g[1]}: depression above Ca {theta[0]:.3f}, potentiation above {theta[1]:.3f}")
    ds = [-100, -50, -30, -20, -10, -5, 5, 10, 20, 30, 50, 100]
    pre_l = [[50.0 + 400.0 * j for j in range(3)] for d in ds]; post_l = [[t + d for t in pr] for pr, d in zip(pre_l, ds)]
    _, w, _ = run(pre_l, post_l, 3 * 400.0 + 200.0, [g[0]] * len(ds), theta=theta, g_neck=g[1])
    for d, wi in zip(ds, w):
        print(f"        pairing dt {d:+4d} ms (post - pre): weight change per pair {wi / 3:+7.2f}")
