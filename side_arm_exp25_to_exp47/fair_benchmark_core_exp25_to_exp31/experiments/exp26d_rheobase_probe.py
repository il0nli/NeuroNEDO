"""2-second exact HH 10-branch rheobase & f-I transfer curve calibrator (identical to _LTM11_SPARSE_KERNEL)."""
import numpy as np
from hh_cortex_lm.neurons import pyr_resting_state, PYR_PARAMS, SYN_PARAMS

def sim_hh_10br(I_bg: float, g_syn_amp: float = 0.0, ou_std: float = 0.0, seed: int = 1,
                g_sd_basal: float = 0.074, g_sd_obl: float = 0.092, g_sd_api: float = 0.060, g_sd_9: float = 0.078,
                ampa_gain: float = 1.40, nmda_gain: float = 1.50, tau_nmda: float = 30.0):
    dt = 0.10
    p = PYR_PARAMS
    Vs, Vd0, m, h, n, pM = pyr_resting_state()
    Vd = np.full(10, Vd0, dtype=np.float64)
    gA = np.zeros(10, dtype=np.float64)
    gN = np.zeros(10, dtype=np.float64)
    g_sd = np.array([g_sd_basal]*4 + [g_sd_obl]*4 + [g_sd_api, g_sd_9], dtype=np.float64)
    g_sd_tot = g_sd.sum()
    dA = np.exp(-dt / SYN_PARAMS.tau_AMPA)
    dN = np.exp(-dt / tau_nmda)
    d_ou = np.exp(-dt / 3.0)
    s_ou = ou_std * np.sqrt(max(0.0, 1.0 - d_ou * d_ou))
    rng = np.random.default_rng(seed)
    i_ou = 0.0

    # Simulate 2 warmup words (300 ms) + 1 test word (150 ms, count spikes in bins 2..7 = 60 ms pre-window)
    # Match dec1 profile on branch 0 during bins 0..5 (delayed by 2 bins -> bins 2..7!)
    dec1 = np.exp(-np.arange(6, dtype=np.float64) * 10.0 / 90.0) * 1.8
    spk = 0
    vs_max = -90.0
    for b in range(25):  # 10 warmup bins + 15 test bins
        if 12 <= b < 18 and g_syn_amp > 0.0:
            r = dec1[b - 12] * g_syn_amp
            gA[0] += r * ampa_gain
            gN[0] += r * nmda_gain
        for _ in range(100):
            if ou_std > 0.0:
                i_ou = i_ou * d_ou + s_ou * rng.normal()
            Is = I_bg + i_ou
            # Exact alpha/beta HH rates
            am = 0.32 * (-(Vs + 54.0)) / (np.exp(-(Vs + 54.0) / 4.0) - 1.0) if abs(Vs + 54.0) > 1e-4 else 1.28
            bm = 0.28 * (Vs + 27.0) / (np.exp((Vs + 27.0) / 5.0) - 1.0) if abs(Vs + 27.0) > 1e-4 else 1.40
            ah = 0.128 * np.exp(-(Vs + 50.0) / 18.0)
            bh = 4.0 / (1.0 + np.exp(-(Vs + 27.0) / 5.0))
            an = 0.032 * (-(Vs + 52.0)) / (np.exp(-(Vs + 52.0) / 5.0) - 1.0) if abs(Vs + 52.0) > 1e-4 else 0.16
            bn = 0.5 * np.exp(-(Vs + 57.0) / 40.0)
            pinf = 1.0 / (1.0 + np.exp(-(Vs + 35.0) / 10.0))
            taup = 400.0 / (3.3 * np.exp((Vs + 35.0) / 20.0) + np.exp(-(Vs + 35.0) / 20.0))

            m += dt * (am * (1 - m) - bm * m)
            h += dt * (ah * (1 - h) - bh * h)
            n += dt * (an * (1 - n) - bn * n)
            pM += dt * (pinf - pM) / taup

            gA *= dA; gN *= dN
            b_nmda = 1.0 / (1.0 + 0.28 * np.exp(-0.062 * Vd))
            g_tot_d = 0.015 + 0.060 + gA + gN * b_nmda
            V_inf_d = (0.015 * p.E_L + (gA + gN * b_nmda) * 0.0 + 0.060 * Vs) / g_tot_d
            Vd = V_inf_d + (Vd - V_inf_d) * np.exp(-dt * g_tot_d)

            gNa = p.g_Na * m**3 * h
            gK = p.g_K * n**4
            gM = p.g_M * pM
            gtot = gNa + gK + gM + p.g_L_s + g_sd_tot
            Vinf = (gNa * p.E_Na + (gK + gM) * p.E_K + p.g_L_s * p.E_L + np.dot(g_sd, Vd) + Is) / gtot
            Vs_prev = Vs
            Vs = Vinf + (Vs - Vinf) * np.exp(-dt * gtot)
            if 12 <= b < 18:
                if Vs > vs_max: vs_max = Vs
                if Vs_prev < 0.0 and Vs >= 0.0:
                    spk += 1
    return spk, vs_max

if __name__ == "__main__":
    print("=== Exact 10-Branch HH Rheobase Probe (60 ms pre-window, OU=0.0) ===")
    for ibg in [6.0, 6.8, 7.2, 7.6, 8.0, 8.2, 8.4, 8.6, 8.8, 9.0, 9.5]:
        s0, v0 = sim_hh_10br(ibg, g_syn_amp=0.0, ou_std=0.0)
        s_tiny, v_tiny = sim_hh_10br(ibg, g_syn_amp=0.02, ou_std=0.0)
        s_low, v_low = sim_hh_10br(ibg, g_syn_amp=0.06, ou_std=0.0)
        s_med, v_med = sim_hh_10br(ibg, g_syn_amp=0.20, ou_std=0.0)
        s_hi, _ = sim_hh_10br(ibg, g_syn_amp=0.50, ou_std=0.0)
        print(f"  I_bg={ibg:4.1f} nA | w=0.00: {s0} spk ({v0:5.1f}mV) | w=0.02: {s_tiny} spk ({v_tiny:5.1f}mV) | w=0.06: {s_low} spk ({v_low:5.1f}mV) | w=0.20: {s_med} spk | w=0.50: {s_hi} spk")
