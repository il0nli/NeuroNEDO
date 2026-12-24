"""calcium_balanced: fixes for the two failure modes the audit found, then re-test. CPU only.

What is happening, in plain words:
  Fix 1 - additive weight change with hard limits: each enzyme pushes the weight at its own rate
          (dw = eta * (2*kinase - g_d*phosphatase)), and the weight simply stops at 0 or 3. Before, the change was
          pulled toward a balance point (ceiling - w vs w - floor), so ANY calcium activity dragged w toward ~2.
  Fix 2 - balance: the depression strength g_d is set once so that 5 minutes of random, uncorrelated pre and post
          firing (5 Hz each) gives zero net drift. Only timing structure should leave a lasting change.
  Then: background drift at 2/5/10 Hz, postsynaptic rate dependence, threshold fragility, and the lab protocols
  (STDP, tetanic LTP with/without NMDA, pairing LTD).
"""
import sys, numpy as np
sys.path.insert(0, "theory"); sys.path.insert(0, ".")
import calcium_nmda_factor as F
import calcium_enzymes as E
from calcium_audit import trace, poisson

TH = (0.173, 0.352)
G_D_BAL = [1.0]
ETA_ADD = 2 * E.ETA


def _slow_additive(self, dt):
    self.XK += dt * (self.K - self.XK) / E.TAU_X; self.XC += dt * (self.C - self.XC) / E.TAU_X
    ke, ce = self.K * (1 - self.XK), self.C * (1 - self.XC)
    self.int_k = getattr(self, "int_k", 0.0) + dt * ke; self.int_c = getattr(self, "int_c", 0.0) + dt * ce
    self.w = min(E.W_MAX, max(E.W_MIN, self.w + dt * ETA_ADD * (E.G_P * ke - G_D_BAL[0] * ce)))


E.Synapse._slow = _slow_additive


def poisson_run(pre_hz, post_hz, minutes, theta=TH, seed=0):
    rg = np.random.default_rng(seed); s = E.Synapse(theta)
    for _ in range(int(minutes * 6)):
        pre = poisson(pre_hz, 10000.0, rg) if pre_hz > 0 else []; post = poisson(post_hz, 10000.0, rg) if post_hz > 0 else []
        s.run_trace(trace(pre, post, 10000.0, w0=s.w))
    return s


def protocol(ca, period, n, theta=TH):
    s = E.Synapse(theta)
    for _ in range(n): s.run_trace(ca); s.gap(max(0.0, period - len(ca) * E.DTS))
    s.gap(60000.0); return s.w


if __name__ == "__main__":
    E.BAND_ONLY[0] = True     # phosphatase switches on only between thetas (user spec: depression at intermediate calcium)
    s = poisson_run(5, 5, 5.0, seed=11)
    G_D_BAL[0] = 1.2 * E.G_P * s.int_k / max(s.int_c, 1e-12)   # 1.2x: random firing slowly depresses
    print(f"balance: over 5 min random 5 Hz firing, kinase activity {s.int_k:.0f}, phosphatase {s.int_c:.0f} -> depression strength g_d = {G_D_BAL[0]:.2f} (1.2 x balance)")
    print("drift, 5 min random independent pre & post (new seeds): " + " | ".join(f"{hz} Hz: w {poisson_run(hz, hz, 5.0, seed=hz).w:.3f}" for hz in (2, 5, 10)))
    print("rate dependence, random pre 5 Hz, 3 min: " + " | ".join(f"post {hz} Hz: w {poisson_run(5, hz, 3.0, seed=40 + hz).w:.3f}" for hz in (0, 2, 10, 30)))
    for f in (0.85, 1.0, 1.15):
        th = (TH[0] * f, TH[1] * f)
        a = protocol(trace([100.0], [110.0], 600.0), 1000.0, 60, th); b = protocol(trace([110.0], [100.0], 600.0), 1000.0, 60, th)
        print(f"thresholds x{f}: STDP +10 ms {100 * (a - 1):+.0f}%  -10 ms {100 * (b - 1):+.0f}%")
    print("STDP (60 pairs at 1 Hz): " + "  ".join(f"{d:+d}ms {100 * (protocol(trace([100.0], [100.0 + d], 600.0), 1000.0, 60) - 1):+.0f}%" for d in (-50, -20, -10, -5, 5, 10, 20, 50)))
    tet = [100.0 + 10.0 * i for i in range(100)]
    for lab, nm in (("", 1.0), (" NMDA blocked", 0.0)):
        ca = F.sim([tet], [[]], 1600.0, stim=1.0, nmda_on=nm, ca_trace=True)["ca"][::10, 0].astype(float)
        print(f"LTP 100 Hz x 1 s{lab}: {100 * (protocol(ca, 1600.0, 1) - 1):+.1f}%")
    ca = F.sim([[300.0]], [[]], 800.0, ca_trace=True, hold=0.3)["ca"][::10, 0].astype(float)
    print(f"pairing LTD (1 Hz x 900, mild depolarisation): {100 * (protocol(ca, 1000.0, 900) - 1):+.1f}%")
