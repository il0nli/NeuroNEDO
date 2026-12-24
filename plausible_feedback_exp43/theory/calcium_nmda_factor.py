"""calcium_nmda_factor: calcium-controlled plasticity with an NMDA factor that tracks the compartment's voltage,
tested with the standard slice-physiology protocols. Seconds-to-minutes on CPU; nothing here touches the language model.

What is happening, in plain words:
  The postsynaptic neuron is the model's own Hodgkin-Huxley compartment (single membrane, no spines). One synapse onto it:
   - Presynaptic side: each pre spike releases transmitter (release grows with residual presynaptic calcium, which builds
     up with each spike and decays over ~20 s - the basis of post-tetanic potentiation, PTP). Released glutamate binds
     NMDA receptors and unbinds over ~70 ms; it also opens AMPA receptors (scaled by the synapse's weight w), which
     depolarise the compartment for a few ms.
   - NMDA factor N: how unblocked the NMDA channels are. It follows the compartment's voltage through the Mg2+ block
     curve, rising fast when the voltage rises and relaxing over ~15 ms.
   - Calcium: influx = glutamate bound x N (with diminishing increases as calcium fills), drains over ~25 ms.
   - Weight: changes all the time by Omega(Ca) - zero at low calcium, depression in a middle band, potentiation at the
     top, potentiation ~2x faster than depression (CaMKII vs calcineurin).
  Why order matters: glutamate outlasts N. Pre then post: N peaks while glutamate is still bound -> high calcium.
  Post then pre: N has partly decayed when glutamate arrives -> intermediate. Either alone -> low.

  Tests: (1) calcium levels by firing order (no thresholds), then thresholds set between them;
         (2) STDP: 60 pairings at 1 Hz over timing -100..+100 ms;  (3) LTP: 100 Hz tetanus, 1 s;
         (4) LTD: 1 Hz x 900 pulses (strong stimulation);  (5) frequency dependence, 100 pulses at 1..100 Hz;
         (6) PTP: test pulses every 5 s after a tetanus, with NMDA receptors blocked (as with APV in slices) and not.
"""
import sys, numpy as np
sys.path.insert(0, ".")
from hh_cortex_lm.neurons import pyr_rates, PYR_PARAMS as P

DT = 0.025
TAU_GLU, TAU_N_UP, TAU_N_DOWN, TAU_CA, TAU_AMPA = 70.0, 1.0, 15.0, 25.0, 5.0
TAU_PRE_CA, PRE_CA_STEP, PTP_GAIN = 20000.0, 0.02, 1.5     # residual presynaptic calcium: 20 s decay
K_VGCC = 0.002                                               # spike calcium ~half of synaptic NMDA calcium (Koester & Sakmann 1998)
K_CA = 0.25                                                  # calcium influx per (glutamate x N) per ms
G_P, G_D = 2.0, 1.0                                          # potentiation / depression rates (Omega amplitudes)


def mg_block(V):
    return 1.0 / (1.0 + (1.0 / 3.57) * np.exp(-0.062 * V))


def sim(pre, post, T, stim=1.0, theta=None, eta=0.0, w0=None, nmda_on=1.0, pre_ca0=None, record=False, ca_trace=False, hold=0.0):
    """Batched single synapse. pre/post: lists (per item) of spike times (ms); post spikes evoked by 2 ms pulses.
    stim: AMPA drive scale (how many coactive fibres the stimulation recruits). Returns dict of results."""
    Bn = len(pre); n = int(T / DT)
    stim = np.broadcast_to(np.asarray(stim, float), (Bn,)); nmda_on = np.broadcast_to(np.asarray(nmda_on, float), (Bn,))
    V = np.full(Bn, -70.0)
    am, bm, ah, bh, an, bn, pinf, _ = pyr_rates(np.array([-70.0]))
    m = np.full(Bn, am[0] / (am[0] + bm[0])); h = np.full(Bn, ah[0] / (ah[0] + bh[0])); nn = np.full(Bn, an[0] / (an[0] + bn[0])); p = np.full(Bn, pinf[0])
    glu = np.zeros(Bn); N = np.full(Bn, mg_block(-70.0)); ca = np.zeros(Bn); gA = np.zeros(Bn)
    w = np.ones(Bn) if w0 is None else np.array(w0, float)
    pre_ca = np.zeros(Bn) if pre_ca0 is None else np.array(pre_ca0, float)
    pre_k = {}
    for b in range(Bn):
        for t in pre[b]: pre_k.setdefault(int(t / DT), []).append(b)
    pulse = np.zeros((n, Bn), np.float32)
    for b in range(Bn):
        for t in post[b]: pulse[int(t / DT): int((t + 2.0) / DT), b] = 40.0
    peak = np.zeros(Bn); epsp = {} if record else None
    tr = np.zeros((n, Bn), np.float32) if ca_trace else None
    for k in range(n):
        if k in pre_k:
            idx = pre_k[k]
            rel = 0.5 * (1.0 + PTP_GAIN * pre_ca[idx])                      # release grows with residual pre calcium
            glu[idx] = glu[idx] + rel * (1.0 - glu[idx])
            gA[idx] += 0.25 * stim[idx] * w[idx] * rel
            pre_ca[idx] += PRE_CA_STEP * (1.0 - pre_ca[idx])
            if record:
                for b in idx: epsp.setdefault(b, []).append((k * DT, float(w[b] * rel[list(idx).index(b)])))
        glu *= np.exp(-DT / TAU_GLU); gA *= np.exp(-DT / TAU_AMPA); pre_ca *= np.exp(-DT / TAU_PRE_CA)
        am, bm, ah, bh, an, bn, pinf, taum = pyr_rates(V)
        m += (am / (am + bm) - m) * -np.expm1(-DT * (am + bm)); h += (ah / (ah + bh) - h) * -np.expm1(-DT * (ah + bh))
        nn += (an / (an + bn) - nn) * -np.expm1(-DT * (an + bn)); p += (pinf - p) * -np.expm1(-DT / taum)
        I_ion = P.g_Na * m**3 * h * (V - P.E_Na) + P.g_K * nn**4 * (V - P.E_K) + P.g_M * p * (V - P.E_K) + P.g_L_s * (V - P.E_L)
        Bv = mg_block(V)
        N += (Bv - N) * DT / np.where(Bv > N, TAU_N_UP, TAU_N_DOWN)          # fast rise, slow relaxation
        I_syn = gA * (0.0 - V) + 0.05 * stim * nmda_on * glu * N * (0.0 - V)
        V = V + DT * (pulse[k] + hold - I_ion + I_syn) / P.C_m   # hold: steady postsynaptic current (clamp-like depolarisation)
        influx = K_CA * nmda_on * glu * N + K_VGCC * np.maximum(0.0, V + 20.0)   # NMDA (needs glutamate x unblock) + spike VGCC
        ca += DT * influx * (1.0 - ca) - DT * ca / TAU_CA
        peak = np.maximum(peak, ca)
        if ca_trace: tr[k] = ca
        if theta is not None:
            td, tp = theta
            sw = 0.03 * td                                             # steep steps; Omega(0) subtracted so it is exactly 0
            omega = G_P / (1 + np.exp(-(ca - tp) / sw)) - G_D / (1 + np.exp(-(ca - td) / sw))
            omega -= G_P / (1 + np.exp(tp / sw)) - G_D / (1 + np.exp(td / sw))
            w = w + DT * eta * omega
    return dict(peak=peak, w=w, pre_ca=pre_ca, epsp=epsp, ca=tr)


if __name__ == "__main__":
    # (1) calcium by firing order, no thresholds involved
    cases = {"pre alone": ([50.0], []), "post alone": ([], [50.0]), "post->pre -10 ms": ([60.0], [50.0]), "pre->post +10 ms": ([50.0], [60.0])}
    r = sim([c[0] for c in cases.values()], [c[1] for c in cases.values()], 400.0)
    pk = dict(zip(cases, r["peak"]))
    for nm, v in pk.items(): print(f"(1) peak calcium  {nm:18s} {v:.3f}")
    lo = max(pk["pre alone"], pk["post alone"]); mid = pk["post->pre -10 ms"]; hi = pk["pre->post +10 ms"]
    print(f"    ordered low < intermediate < high: {hi > mid > lo}  (ratios mid/low {mid / max(lo, 1e-9):.2f}, high/mid {hi / mid:.2f})")
    theta = ((lo + mid) / 2, (mid + hi) / 2)
    print(f"    thresholds set between the measured levels: depression above {theta[0]:.3f}, potentiation above {theta[1]:.3f}")
    ETA = 0.002   # weight change per ms per unit Omega

    # (2) STDP: pairs at 1 Hz are independent (everything drains within ~400 ms), so one pair x 60
    ds = [-100, -50, -30, -20, -10, -5, 5, 10, 20, 30, 50, 100]
    r = sim([[100.0] for d in ds], [[100.0 + d] for d in ds], 600.0, theta=theta, eta=ETA)
    print("(2) STDP, 60 pairings at 1 Hz, weight change in % (post - pre):")
    print("    " + "  ".join(f"{d:+d}ms {100 * 60 * (wi - 1):+5.1f}%" for d, wi in zip(ds, r["w"])))
    r0 = sim([[100.0], []], [[], [100.0]], 600.0, theta=theta, eta=ETA)
    print(f"    controls (60 x): pre alone {100 * 60 * (r0['w'][0] - 1):+.1f}%, post alone {100 * 60 * (r0['w'][1] - 1):+.1f}%")

    # (3) LTP: 100 Hz tetanus for 1 s with strong stimulation; (4) LTD: 1 Hz x 900 strong pulses (independent pulses)
    tet = [100.0 + 10.0 * i for i in range(100)]
    r = sim([tet, tet], [[], []], 1600.0, stim=[4.0, 4.0], theta=theta, eta=ETA, nmda_on=[1.0, 0.0])
    print(f"(3) LTP: 100 Hz x 1 s tetanus -> weight {100 * (r['w'][0] - 1):+.1f}%  (with NMDA blocked: {100 * (r['w'][1] - 1):+.1f}%)")
    r = sim([[100.0]], [[]], 1000.0, stim=4.0, theta=theta, eta=ETA)
    print(f"(4) LTD: 1 Hz x 900 pulses -> weight {100 * 900 * (r['w'][0] - 1):+.1f}%")

    # (5) frequency dependence: 100 pulses at each frequency
    fs = [1, 5, 10, 20, 50, 100]
    out = []
    for f in fs:
        if f <= 2:
            r = sim([[100.0]], [[]], 1000.0 / f, stim=4.0, theta=theta, eta=ETA); out.append(100 * 100 * (r['w'][0] - 1))
        else:
            tr = [100.0 + 1000.0 / f * i for i in range(100)]
            r = sim([tr], [[]], tr[-1] + 500.0, stim=4.0, theta=theta, eta=ETA); out.append(100 * (r['w'][0] - 1))
    print("(5) 100 pulses at frequency f -> weight change:  " + "  ".join(f"{f} Hz {o:+.1f}%" for f, o in zip(fs, out)))

    # (6) PTP: after a 100 Hz x 1 s tetanus, EPSP size (weight x release) at test pulses every 5 s, NMDA blocked vs not
    rt = sim([tet, tet], [[], []], 1600.0, stim=[4.0, 4.0], theta=theta, eta=ETA, nmda_on=[1.0, 0.0])
    base = 0.5
    print("(6) PTP: EPSP size after the tetanus relative to baseline (weight x release / baseline):")
    for lab, b in (("NMDA on ", 0), ("NMDA off", 1)):
        w_after, pc = rt["w"][b], rt["pre_ca"][b]
        vals = []
        for t in (5, 15, 30, 60, 120):
            pc_t = pc * np.exp(-(t * 1000.0) / TAU_PRE_CA)
            vals.append(f"{t:3d}s {w_after * 0.5 * (1 + PTP_GAIN * pc_t) / base:.2f}")
        print(f"    {lab}: " + "  ".join(vals))
