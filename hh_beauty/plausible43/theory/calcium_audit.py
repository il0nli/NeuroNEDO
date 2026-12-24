"""calcium_audit: look for failure modes in the calcium plasticity model before using it in a network. CPU, minutes.

What is happening, in plain words:
  Same fast model (HH compartment, glutamate, voltage-tracking NMDA factor, calcium) and slow model (potentiating and
  depressing enzymes that saturate and slowly inactivate, bounded weight). Seven checks:
   1 time step: calcium peaks at dt 0.025 vs 0.0125 ms must agree (no numerical artefact).
   2 threshold fragility: STDP signs at +10 / -10 ms with both thresholds moved -15% / +15%.
   3 runaway: the weight scales the AMPA current; repeated pre->post pairing from different starting weights must
     saturate at the ceiling, not explode, and a strong synapse must not potentiate itself from pre alone.
   4 background drift: 5 min of independent random (Poisson) pre and post firing at 2, 5, 10 Hz - how far does w drift?
   5 rate dependence: random pre at 5 Hz with the post cell firing at different random rates.
   6 silent synapse: w = 0 (no AMPA) - can pairing still potentiate it (NMDA calcium needs no AMPA)?
   7 inactivation recovery: after 10 min of saturating drive, rest 10 min, then pair again - does LTP come back?
"""
import sys, numpy as np
sys.path.insert(0, "theory"); sys.path.insert(0, ".")
import calcium_nmda_factor as F
import calcium_enzymes as E

TH = (0.173, 0.352)
rng = np.random.default_rng(0)


def trace(pre, post, T, w0=1.0, stim=1.0):
    r = F.sim([pre], [post], T, stim=stim, w0=[w0], ca_trace=True)
    return r["ca"][::10, 0].astype(float)


def stdp_change(d, theta=TH, w0=1.0, n=60):
    ca = trace([100.0], [100.0 + d], 600.0, w0=w0)
    s = E.Synapse(theta); s.w = w0
    for _ in range(n): s.run_trace(ca); s.gap(1000.0 - len(ca) * E.DTS)
    s.gap(60000.0); return s.w


def poisson(rate_hz, T, rng):
    t, out = 0.0, []
    while True:
        t += rng.exponential(1000.0 / rate_hz)
        if t >= T: return out
        out.append(t)


if __name__ == "__main__":
    # 1 time step
    old = F.DT
    pk = {}
    for dt in (0.025, 0.0125):
        F.DT = dt
        r = F.sim([[100.0], [100.0], [110.0]], [[], [110.0], [100.0]], 500.0)
        pk[dt] = r["peak"]
    F.DT = old
    print("1 time step: peaks (pre alone, pre->post, post->pre) at dt .025 " + " ".join(f"{x:.3f}" for x in pk[0.025])
          + " | dt .0125 " + " ".join(f"{x:.3f}" for x in pk[0.0125]))

    # 2 threshold fragility
    row = []
    for f in (0.85, 1.0, 1.15):
        th = (TH[0] * f, TH[1] * f)
        row.append(f"x{f}: +10ms {100 * (stdp_change(10, th) - 1):+.0f}% -10ms {100 * (stdp_change(-10, th) - 1):+.0f}%")
    print("2 thresholds scaled: " + " | ".join(row))

    # 3 runaway: STDP pairing from different starting weights; and pre alone on a strong synapse
    row = [f"w0 {w0}: -> {stdp_change(10, w0=w0, n=300):.2f}" for w0 in (0.5, 1.0, 2.0, 2.8)]
    print("3 runaway, 300 pre->post pairings: " + " | ".join(row))
    row = []
    for w0 in (1.0, 2.0, 3.0):
        ca = trace([100.0], [], 600.0, w0=w0)
        s = E.Synapse(TH); s.w = w0
        for _ in range(300): s.run_trace(ca); s.gap(1000.0 - len(ca) * E.DTS)
        row.append(f"w0 {w0}: pulse Ca {ca.max():.2f} -> w {s.w:.2f}")
    print("  pre alone x300 on strong synapses: " + " | ".join(row))

    # 4 background drift and 5 rate dependence (5 min of Poisson firing; fast model run in 10 s chunks)
    def poisson_run(pre_hz, post_hz, minutes=5.0, w0=1.0, seed=0):
        rg = np.random.default_rng(seed); s = E.Synapse(TH); s.w = w0
        for chunk in range(int(minutes * 6)):
            pre = poisson(pre_hz, 10000.0, rg) if pre_hz > 0 else []; post = poisson(post_hz, 10000.0, rg) if post_hz > 0 else []
            ca = trace(pre, post, 10000.0, w0=s.w); s.run_trace(ca)
        return s.w
    row = [f"{hz} Hz both: w {poisson_run(hz, hz):.3f}" for hz in (2, 5, 10)]
    print("4 background drift, 5 min independent random pre & post: " + " | ".join(row))
    row = [f"post {hz} Hz: w {poisson_run(5, hz, minutes=3.0):.3f}" for hz in (0, 2, 10, 30)]
    print("5 rate dependence, random pre 5 Hz, 3 min: " + " | ".join(row))

    # 6 silent synapse
    print(f"6 silent synapse (w0 = 0), 60 pre->post pairings: w -> {stdp_change(10, w0=0.0):.3f}")

    # 7 inactivation recovery
    s = E.Synapse(TH); s.run_trace(np.full(int(600000 / E.DTS), 0.9))
    ke = s.K * (1 - s.XK)
    s.gap(600000.0)
    ca = trace([100.0], [110.0], 600.0); w_before = s.w
    for _ in range(60): s.run_trace(ca); s.gap(1000.0 - len(ca) * E.DTS)
    print(f"7 recovery: kinase effect after 10 min saturation {ke:.2f}; after 10 min rest + 60 pairings: weight {w_before:.2f} -> {s.w:.2f}"
          f" (kinase effect {s.K * (1 - s.XK):.2f})")
