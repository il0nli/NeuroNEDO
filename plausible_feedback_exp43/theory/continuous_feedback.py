"""continuous_feedback: seconds-long single-cell test, CPU only, before building anything.

What is happening, in plain words:
  The model's hidden cell is a push-pull pair of Hodgkin-Huxley units (an "up" unit driven by +drive, a "down" unit by
  -drive; output = up spikes - down spikes, two twins each), counted over a 30 ms window.
  Their echo measures the learning signal with two side simulations started from rest: drive + nudge/2 vs drive - nudge/2.
  The proposed version uses ONE continuous simulation: 30 ms of forward drive (the prediction window), then the feedback
  current is added on top for the next window, with no reset; the learning signal = late firing - early firing.
  We check how well the continuous signal matches the echo across many drives and nudges (correlation), how big its
  bias is when there is no feedback at all (adaptation/onset), and whether a longer late window or more twins helps.
"""
import numpy as np, time, sys
sys.path.insert(0, '.')
from hh_cortex_lm.neurons import pyr_rates, PYR_PARAMS as P

DT = 0.025
def gates_inf(V):
    am, bm, ah, bh, an, bn, pinf, taum = pyr_rates(V)
    return am / (am + bm), ah / (ah + bh), an / (an + bn), pinf
def step(V, m, h, n, p, I):
    am, bm, ah, bh, an, bn, pinf, taum = pyr_rates(V)
    m = m + (am / (am + bm) - m) * -np.expm1(-DT * (am + bm)); h = h + (ah / (ah + bh) - h) * -np.expm1(-DT * (ah + bh))
    n = n + (an / (an + bn) - n) * -np.expm1(-DT * (an + bn)); p = p + (pinf - p) * -np.expm1(-DT / taum)
    I_ion = P.g_Na * m**3 * h * (V - P.E_Na) + P.g_K * n**4 * (V - P.E_K) + P.g_M * p * (V - P.E_K) + P.g_L_s * (V - P.E_L)
    Vn = V + DT * (I - I_ion) / P.C_m
    return Vn, m, h, n, p, (V < 0) & (Vn >= 0)

def simulate(I_windows, win_ms):
    """I_windows: list of (N,) currents, one per consecutive window; returns spike counts per window."""
    N = I_windows[0].shape[0]; V = np.full(N, -70.0); m, h, n, p = (np.full(N, g) for g in gates_inf(np.array([-70.0])))
    counts = []
    for I in I_windows:
        c = np.zeros(N); I = np.minimum(I, 36.0)
        for _ in range(int(win_ms / DT)):
            V, m, h, n, p, s = step(V, m, h, n, p, I); c += s
        counts.append(c)
    return counts

def pushpull(a_list, twins, win_ms, gain=5.0, i0=5.2, rmax=14.0):
    """Hidden-cell output (up - down spikes)/rmax per window for drives a_list (one array per window)."""
    N = a_list[0].shape[0]; out = [np.zeros(N) for _ in a_list]
    for tw in range(twins):
        off = (tw - (twins - 1) / 2) * 0.6 / max(1, twins / 2)
        up = simulate([i0 + off + gain * a for a in a_list], win_ms); dn = simulate([i0 + off - gain * a for a in a_list], win_ms)
        for k in range(len(a_list)): out[k] += (up[k] - dn[k]) / rmax * (2 / twins)
    return out

rng = np.random.default_rng(0); N = 1500
a = rng.uniform(-1.0, 1.0, N); nu = rng.normal(0, 0.45, N)
t0 = time.time()
# their echo: two side simulations from rest, drive -/+ nudge/2, 30 ms, 2 twins
lo, = pushpull([a - nu / 2], 2, 30.0); hi, = pushpull([a + nu / 2], 2, 30.0)
echo = hi - lo
# smooth reference slope: many twins, long window, tiny nudge -> f'(a) * nu
lo2, = pushpull([a - 0.05], 8, 60.0); hi2, = pushpull([a + 0.05], 8, 60.0)
ideal = (hi2 - lo2) / 0.1 * nu
print(f"echo vs ideal: corr {np.corrcoef(echo, ideal)[0,1]:.3f}   ({time.time()-t0:.0f}s)")
for twins, win in ((2, 30.0), (2, 60.0), (8, 30.0), (8, 60.0)):
    e, l = pushpull([a, a + nu], twins, win)          # continuous: forward window, then forward + feedback, no reset
    e0, l0 = pushpull([a, a], twins, win)             # same with NO feedback: the bias a cell would see anyway
    D = l - e; bias = l0 - e0
    Dc = D - bias                                     # if the cell could subtract its own no-feedback drift
    print(f"continuous twins={twins} window={win:.0f}ms: corr with echo {np.corrcoef(D, echo)[0,1]:.3f}, with ideal {np.corrcoef(D, ideal)[0,1]:.3f}"
          f" | no-feedback bias mean {bias.mean():+.3f} sd {bias.std():.3f} (signal sd {np.std(ideal):.3f})"
          f" | bias-removed corr with ideal {np.corrcoef(Dc, ideal)[0,1]:.3f}")
