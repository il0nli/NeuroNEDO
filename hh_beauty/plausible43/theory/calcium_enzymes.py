"""calcium_enzymes: calcium-controlled plasticity, fast electrophysiology + slow biochemistry, run through slice protocols.

What is happening, in plain words:
  FAST part (calcium_nmda_factor.sim): the model's Hodgkin-Huxley compartment with one synapse. A pre spike binds
  glutamate (~70 ms) and opens AMPA; the NMDA factor N follows the compartment's voltage through the Mg2+ block (fast
  rise, ~15 ms relaxation); calcium influx = glutamate x N (+ a little through voltage-gated channels during a spike),
  with diminishing increases, draining over ~25 ms. This gives each event's calcium waveform.
  SLOW part (here): two enzymes read the synapse's calcium all the time.
    - Kinase K (CaMKII-like, potentiation): switches on only at high calcium, fast; stays on for seconds.
    - Phosphatase C (calcineurin-like, depression): switches on at moderate (and high) calcium, slowly; stays seconds.
    - Each saturates (activity <= 1). Each slowly inactivates while active (time constant ~1 min), so a process that
      keeps running has an effect that rises, saturates, then slowly diminishes.
    - Weight: dw/dt = eta * (2*K_eff*(w_max - w) - C_eff*(w - w_min)) - saturating at its ceiling and floor.
  With no calcium both enzymes decay away, so there is no lasting drive at rest.
  Protocols: calcium by firing order; STDP (60 pairs at 1 Hz); LTP (100 Hz x 1 s); LTD (1 Hz x 900); frequency
  dependence (100 pulses at 1-100 Hz); PTP (test pulses after a tetanus, NMDA blocked vs not); and a clamp test of the
  saturate-then-diminish behaviour.
"""
import sys, numpy as np
sys.path.insert(0, "theory"); sys.path.insert(0, ".")
import calcium_nmda_factor as F

DTS = 0.25                     # ms, slow-part step during calcium events (fast traces are downsampled 10x)
A_K, A_C = 0.1, 0.004          # per ms activation rates: kinase fast, phosphatase slow
TAU_K, TAU_C = 60000.0, 60000.0  # ms, how long each stays active after calcium is gone (CaMKII ~1 min, Lee et al. 2009)
TAU_X = 120000.0               # ms, slow inactivation of an active enzyme
G_P, G_D = 2.0, 1.0            # potentiation twice as strong as depression
W_MIN, W_MAX, ETA = 0.0, 3.0, 2.0e-6
BAND_ONLY = [False]


class Synapse:
    def __init__(self, theta):
        self.td, self.tp = theta; self.sw = 0.005 * self.td   # sharp thresholds
        self.K = self.C = self.XK = self.XC = 0.0; self.w = 1.0

    def _gate(self, ca, th):
        g = 1.0 / (1.0 + np.exp(-(ca - th) / self.sw)); g0 = 1.0 / (1.0 + np.exp(th / self.sw))
        return np.maximum(0.0, g - g0)

    def run_trace(self, ca):
        """ca: calcium samples every DTS ms."""
        for c in ca:
            sp = self._gate(c, self.tp); sd = self._gate(c, self.td)
            self.K += DTS * (A_K * sp * (1 - self.K) - self.K / TAU_K)
            sd_band = sd * (1.0 - sp) if BAND_ONLY[0] else sd                  # phosphatase on in the middle band only
            self.C += DTS * (A_C * sd_band * (1 - self.C) - self.C / TAU_C)
            self._slow(DTS)

    def _slow(self, dt):
        self.XK += dt * (self.K - self.XK) / TAU_X; self.XC += dt * (self.C - self.XC) / TAU_X
        ke, ce = self.K * (1 - self.XK), self.C * (1 - self.XC)
        self.w += dt * ETA * (G_P * ke * (W_MAX - self.w) - G_D * ce * (self.w - W_MIN))

    def gap(self, ms, step=5.0):
        for _ in range(int(ms / step)):
            self.K -= step * self.K / TAU_K; self.C -= step * self.C / TAU_C; self._slow(step)


def trace(pre, post, T, stim=1.0, nmda_on=1.0):
    r = F.sim([pre], [post], T, stim=stim, nmda_on=nmda_on, ca_trace=True)
    return r["ca"][::10, 0].astype(float), r


def protocol(theta, ca, period_ms, n, after_ms=60000.0):
    s = Synapse(theta); L = len(ca) * DTS
    for _ in range(n):
        s.run_trace(ca); s.gap(max(0.0, period_ms - L))
    s.gap(after_ms)
    return s


if __name__ == "__main__":
    # firing-order calcium, thresholds between the measured levels (stim 1 = a single fibre)
    lv = {}
    for nm, pre, post in (("pre alone", [100.0], []), ("post alone", [], [100.0]), ("post->pre -10", [110.0], [100.0]), ("pre->post +10", [100.0], [110.0])):
        lv[nm] = trace(pre, post, 500.0)[0].max()
    print("calcium peaks: " + ", ".join(f"{k} {v:.3f}" for k, v in lv.items()))
    lo = max(lv["pre alone"], lv["post alone"]); mid, hi = lv["post->pre -10"], lv["pre->post +10"]
    theta = (1.1 * lo, (mid + hi) / 2)     # depression: anything clearly above a lone input; potentiation: midway mid-high
    print(f"ordered low < mid < high: {hi > mid > lo}; thresholds: depression above {theta[0]:.3f}, potentiation above {theta[1]:.3f}")

    print("STDP, 60 pairs at 1 Hz, weight 60 s after (post - pre timing):")
    row = []
    for d in (-100, -50, -30, -20, -10, -5, 5, 10, 20, 30, 50, 100):
        ca, _ = trace([100.0], [100.0 + d], 600.0); row.append(f"{d:+d}ms {100 * (protocol(theta, ca, 1000.0, 60).w - 1):+.1f}%")
    print("   " + "  ".join(row))
    for nm, pre, post in (("pre alone x60", [100.0], []), ("post alone x60", [], [100.0])):
        ca, _ = trace(pre, post, 600.0); print(f"   control {nm}: {100 * (protocol(theta, ca, 1000.0, 60).w - 1):+.1f}%")

    # stimulation intensity calibrated as in slice work: the strength at which ONE pulse gives mid-band calcium
    grid = np.round(np.arange(1.0, 3.01, 0.1), 2); pks = [trace([100.0], [], 600.0, stim=g)[0].max() for g in grid]
    print("single-pulse calcium vs stimulation: " + " ".join(f"{g}:{p:.2f}" for g, p in zip(grid, pks)))
    inband = [g for g, p in zip(grid, pks) if theta[0] < p < theta[1]]
    STIM = max(inband) if inband else 1.0
    print(f"stimulation intensity {STIM:.2f} (single-pulse calcium {trace([100.0], [], 600.0, stim=STIM)[0].max():.3f}, band {theta[0]:.3f}-{theta[1]:.3f})")
    tet = [100.0 + 10.0 * i for i in range(100)]
    for lab, nm_on in (("", 1.0), (" (NMDA blocked)", 0.0)):
        ca, r = trace(tet, [], 1600.0, stim=STIM, nmda_on=nm_on)
        s = protocol(theta, ca, 1600.0, 1, after_ms=60000.0)
        print(f"LTP: 100 Hz x 1 s{lab}: weight 60 s after {100 * (s.w - 1):+.1f}%")
    ca, _ = trace([100.0], [], 600.0, stim=STIM)
    print(f"LTD: 1 Hz x 900 pulses: weight 60 s after {100 * (protocol(theta, ca, 1000.0, 900).w - 1):+.1f}%  (single-pulse calcium peak {ca.max():.3f})")

    print("frequency dependence, 100 pulses:")
    row = []
    for f in (1, 5, 10, 20, 50, 100):
        if f == 1:
            s = protocol(theta, ca, 1000.0, 100)
        else:
            tr = [100.0 + 1000.0 / f * i for i in range(100)]
            caf, _ = trace(tr, [], tr[-1] + 400.0, stim=STIM); s = protocol(theta, caf, 0.0, 1)
        row.append(f"{f} Hz {100 * (s.w - 1):+.1f}%")
    print("   " + "  ".join(row))

    print("PTP: EPSP size (weight x release, relative to baseline) after a 100 Hz x 1 s tetanus:")
    for lab, nm_on in (("NMDA on ", 1.0), ("NMDA off", 0.0)):
        ca, r = trace(tet, [], 1600.0, stim=STIM, nmda_on=nm_on)
        s = Synapse(theta); s.run_trace(ca); pc = r["pre_ca"][0]; out = []; t_prev = 0.0
        for t in (5, 15, 30, 60, 120):
            s.gap(t * 1000.0 - t_prev); t_prev = t * 1000.0
            out.append(f"{t:3d}s {s.w * (1 + F.PTP_GAIN * pc * np.exp(-t * 1000.0 / F.TAU_PRE_CA)):.2f}")
        print(f"   {lab}: " + "  ".join(out))

    print("saturate-then-diminish: calcium held constant; the process's effect (enzyme activity x (1 - inactivation)):")
    for lab, c in (("high calcium (potentiating)", 0.9), ("intermediate calcium (depressing)", (theta[0] + theta[1]) / 2)):
        s = Synapse(theta); out = []; t = 0.0
        for T in (0.1, 1, 10, 60, 180, 600):
            s.run_trace(np.full(int((T * 1000.0 - t) / DTS), c)); t = T * 1000.0
            ke, ce = s.K * (1 - s.XK), s.C * (1 - s.XC)
            out.append(f"{T:g}s K {ke:.2f} C {ce:.2f} w {s.w:.2f}")
        print(f"   {lab}: " + " | ".join(out))
