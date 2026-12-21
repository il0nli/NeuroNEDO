"""Fused Apple Silicon Metal multi-step 2-compartment Hodgkin-Huxley solvers (MLX).

Implements:
  1. `simulate_panel_metal`: 16-cell parity test kernel matching `reference_rk4.simulate_panel_rk4`.
  2. `CoupledHHPopulations`: Fused multi-population 2-comp HH + Wang-Buzsaki PV kernel with:
       - Single 32 KB float4-aligned 512-entry 1D voltage LUT (exact dt/4, dt/2, dt via 1 lookup)
       - Compile-time MODE specialization + hardware SFU fast::exp
       - Register-resident neuron & synaptic state + double-buffered 1-barrier quiet steps
       - Sparse CSR event-driven spike fanout, astrocyte adenosine brake, online Vogels PV->E STDP.

Solver modes:
  - "full_rl_lut":     1-pass Rush-Larsen, full (m, h, n, pM), 1D LUT
  - "full_mid_lut":    2-pass Exponential Midpoint Rush-Larsen (O(dt^2)), full (m, h, n, pM), 1D LUT
  - "reduced_rl_lut":  1-pass Rush-Larsen, reduced m = m_inf(Vs), 1D LUT
  - "reduced_mid_lut": 2-pass Exponential Midpoint Rush-Larsen, reduced m = m_inf(Vs), 1D LUT
  - "full_rl_direct":  1-pass Rush-Larsen, full (m, h, n, pM), inline exact exp() (LUT ablation)
"""

import numpy as np
import mlx.core as mx
from .neurons import (
    PYR_PARAMS,
    PV_PARAMS,
    SYN_PARAMS,
    LUT_SIZE,
    LUT_V_MIN,
    LUT_V_MAX,
    build_hh_lut,
    pyr_resting_state,
    pv_resting_state,
)
from .reference_rk4 import PanelResult, make_test_panel_drives

SOLVER_MODES = {
    "full_rl_lut": 0,
    "full_mid_lut": 1,
    "reduced_rl_lut": 2,
    "reduced_mid_lut": 3,
    "full_rl_direct": 4,
}

_COMMON_HEADER = f"""
#define LUT_N {LUT_SIZE}
#define LUT_VMIN {LUT_V_MIN}f
#define LUT_INV_DV {(LUT_SIZE - 1) / (LUT_V_MAX - LUT_V_MIN):.10f}f

#define PYR_GNA {PYR_PARAMS.g_Na}f
#define PYR_GK  {PYR_PARAMS.g_K}f
#define PYR_GLS {PYR_PARAMS.g_L_s}f
#define PYR_GLD {PYR_PARAMS.g_L_d}f
#define PYR_GM  {PYR_PARAMS.g_M}f
#define PYR_ENA {PYR_PARAMS.E_Na}f
#define PYR_EK  {PYR_PARAMS.E_K}f
#define PYR_EL  {PYR_PARAMS.E_L}f
#define PYR_VT  {PYR_PARAMS.V_T}f
#define PYR_GSD {PYR_PARAMS.g_sd}f
#define PYR_GDS {PYR_PARAMS.g_ds}f
#define PYR_TM  {PYR_PARAMS.tau_M_max}f

#define PV_GNA  {PV_PARAMS.g_Na}f
#define PV_GK   {PV_PARAMS.g_K}f
#define PV_GL   {PV_PARAMS.g_L}f
#define PV_ENA  {PV_PARAMS.E_Na}f
#define PV_EK   {PV_PARAMS.E_K}f
#define PV_EL   {PV_PARAMS.E_L}f
#define PV_PHI  {PV_PARAMS.phi}f

#define E_EXC   {SYN_PARAMS.E_exc}f
#define E_GABA  {SYN_PARAMS.E_GABA}f
#define MG_FAC  {SYN_PARAMS.mg_conc / 3.57:.10f}f
#define SPK_TH  {SYN_PARAMS.spike_thresh}f

// Exact doubling identity for exponential Euler factors: 1 - exp(-2x) = d * (2 - d)
inline float dbl(float d) {{ return d * (2.0f - d); }}

inline float lut_b_nmda(const device float4* lut4, float Vd) {{
    float pos = clamp((Vd - LUT_VMIN) * LUT_INV_DV, 0.0f, (float)(LUT_N - 1) - 1e-4f);
    int idx = (int)pos;
    float f = pos - (float)idx;
    float b0 = lut4[idx * 4 + 3].y;
    float b1 = lut4[(idx + 1) * 4 + 3].y;
    return fma(f, b1 - b0, b0);
}}

inline float vtrap_1mexp(float x) {{
    return (fabs(x) < 1e-4f) ? (1.0f + 0.5f * x + x * x * 0.08333333f) : (x / (1.0f - exp(-x)));
}}

inline float vtrap_expm1(float x) {{
    return (fabs(x) < 1e-4f) ? (1.0f - 0.5f * x + x * x * 0.08333333f) : (x / (exp(x) - 1.0f));
}}

inline void pyr_step_direct(
    thread float &Vs, thread float &Vd, thread float &m, thread float &h, thread float &n, thread float &pM,
    float Is, float Id, float gA_d, float gN_d, float gG_s, float gG_d, float dt
) {{
    float am = 1.28f * vtrap_1mexp((Vs - PYR_VT - 13.0f) * 0.25f);
    float bm = 1.40f * vtrap_expm1((Vs - PYR_VT - 40.0f) * 0.20f);
    float ah = 0.128f * exp(-(Vs - PYR_VT - 17.0f) / 18.0f);
    float bh = 4.0f / (1.0f + exp(-(Vs - PYR_VT - 40.0f) * 0.20f));
    float an = 0.16f * vtrap_1mexp((Vs - PYR_VT - 15.0f) * 0.20f);
    float bn = 0.5f * exp(-(Vs - PYR_VT - 10.0f) * 0.025f);
    float z = Vs + 35.0f;
    float pM_inf = 1.0f / (1.0f + exp(-z * 0.10f));
    float inv_tM = (3.3f * exp(z * 0.05f) + exp(-z * 0.05f)) / PYR_TM;

    m += (am / (am + bm) - m) * (1.0f - exp(-dt * (am + bm)));
    h += (ah / (ah + bh) - h) * (1.0f - exp(-dt * (ah + bh)));
    n += (an / (an + bn) - n) * (1.0f - exp(-dt * (an + bn)));
    pM += (pM_inf - pM) * (1.0f - exp(-dt * inv_tM));

    float gNa = PYR_GNA * m * m * m * h;
    float gK  = PYR_GK * n * n * n * n;
    float gM  = PYR_GM * pM;
    float gtot_s = gNa + gK + gM + PYR_GLS + gG_s + PYR_GSD;
    float Vinf_s = (gNa * PYR_ENA + (gK + gM) * PYR_EK + PYR_GLS * PYR_EL + gG_s * E_GABA + PYR_GSD * Vd + Is) / gtot_s;
    float Vs_old = Vs;
    Vs = Vinf_s + (Vs - Vinf_s) * exp(-dt * gtot_s);

    float B = 1.0f / (1.0f + MG_FAC * exp(-0.062f * Vd));
    float gN_eff = gN_d * B;
    float gtot_d = PYR_GLD + gA_d + gN_eff + gG_d + PYR_GDS;
    float Vs_avg = 0.5f * (Vs_old + Vs);
    float Vinf_d = (PYR_GLD * PYR_EL + (gA_d + gN_eff) * E_EXC + gG_d * E_GABA + PYR_GDS * Vs_avg + Id) / gtot_d;
    Vd = Vinf_d + (Vd - Vinf_d) * exp(-dt * gtot_d);
}}

template <int M>
inline void pyr_step_tpl(
    const device float4* lut4,
    thread float &Vs, thread float &Vd, thread float &m, thread float &h, thread float &n, thread float &pM,
    float Is, float Id, float gA_d, float gN_d, float gG_s, float gG_d, float dt
) {{
    if (M == 4) {{
        pyr_step_direct(Vs, Vd, m, h, n, pM, Is, Id, gA_d, gN_d, gG_s, gG_d, dt);
        return;
    }}
    constexpr bool reduced = (M == 2 || M == 3);
    constexpr bool midpoint = (M == 1 || M == 3);

    if (!midpoint) {{
        float pos = clamp((Vs - LUT_VMIN) * LUT_INV_DV, 0.0f, (float)(LUT_N - 1) - 1e-4f);
        int idx = (int)pos;
        float f = pos - (float)idx;
        int b = idx * 4;
        float4 v0 = mix(lut4[b],     lut4[b + 4], f);
        float4 v1 = mix(lut4[b + 1], lut4[b + 5], f);

        if (reduced) {{
            m = v0.x;
        }} else {{
            m += (v0.x - m) * dbl(dbl(v0.y));
        }}
        h  += (v0.z - h)  * dbl(dbl(v0.w));
        n  += (v1.x - n)  * dbl(dbl(v1.y));
        pM += (v1.z - pM) * dbl(dbl(v1.w));

        float gNa = PYR_GNA * m * m * m * h;
        float gK  = PYR_GK * n * n * n * n;
        float gM  = PYR_GM * pM;
        float gtot_s = gNa + gK + gM + PYR_GLS + gG_s + PYR_GSD;
        float Vinf_s = (gNa * PYR_ENA + (gK + gM) * PYR_EK + PYR_GLS * PYR_EL + gG_s * E_GABA + PYR_GSD * Vd + Is) / gtot_s;
        float Vs_old = Vs;
        Vs = Vinf_s + (Vs - Vinf_s) * metal::fast::exp(-dt * gtot_s);

        float B = lut_b_nmda(lut4, Vd);
        float gN_eff = gN_d * B;
        float gtot_d = PYR_GLD + gA_d + gN_eff + gG_d + PYR_GDS;
        float Vs_avg = 0.5f * (Vs_old + Vs);
        float Vinf_d = (PYR_GLD * PYR_EL + (gA_d + gN_eff) * E_EXC + gG_d * E_GABA + PYR_GDS * Vs_avg + Id) / gtot_d;
        Vd = Vinf_d + (Vd - Vinf_d) * metal::fast::exp(-dt * gtot_d);
    }} else {{
        // Exact 2nd-order Exponential Midpoint Rush-Larsen using single dt/4 LUT
        float dt_h = 0.5f * dt;
        float Vs0 = Vs, Vd0 = Vd, m0 = m, h0 = h, n0 = n, pM0 = pM;

        // Pass 0: predict midpoint (Vs_mid, Vd_mid) at t + dt/2 using dt/4-centered gates
        float pos0 = clamp((Vs0 - LUT_VMIN) * LUT_INV_DV, 0.0f, (float)(LUT_N - 1) - 1e-4f);
        int i0 = (int)pos0; float f0 = pos0 - (float)i0; int b0 = i0 * 4;
        float4 u0 = mix(lut4[b0],     lut4[b0 + 4], f0);
        float4 u1 = mix(lut4[b0 + 1], lut4[b0 + 5], f0);

        float mp0 = reduced ? u0.x : (m0 + (u0.x - m0) * u0.y);
        float hp0 = h0  + (u0.z - h0)  * u0.w;
        float np0 = n0  + (u1.x - n0)  * u1.y;
        float pp0 = pM0 + (u1.z - pM0) * u1.w;

        float gNa0 = PYR_GNA * mp0 * mp0 * mp0 * hp0;
        float gK0  = PYR_GK * np0 * np0 * np0 * np0;
        float gM0  = PYR_GM * pp0;
        float gtot_s0 = gNa0 + gK0 + gM0 + PYR_GLS + gG_s + PYR_GSD;
        float Vinf_s0 = (gNa0 * PYR_ENA + (gK0 + gM0) * PYR_EK + PYR_GLS * PYR_EL + gG_s * E_GABA + PYR_GSD * Vd0 + Is) / gtot_s0;
        float Vs_mid = Vinf_s0 + (Vs0 - Vinf_s0) * metal::fast::exp(-dt_h * gtot_s0);

        float B0 = lut_b_nmda(lut4, Vd0);
        float gN0 = gN_d * B0;
        float gtot_d0 = PYR_GLD + gA_d + gN0 + gG_d + PYR_GDS;
        float Vinf_d0 = (PYR_GLD * PYR_EL + (gA_d + gN0) * E_EXC + gG_d * E_GABA + PYR_GDS * Vs0 + Id) / gtot_d0;
        float Vd_mid = Vinf_d0 + (Vd0 - Vinf_d0) * metal::fast::exp(-dt_h * gtot_d0);

        // Pass 1: exact midpoint gates at t + dt/2 from Vs_mid, then full dt step
        float pos1 = clamp((Vs_mid - LUT_VMIN) * LUT_INV_DV, 0.0f, (float)(LUT_N - 1) - 1e-4f);
        int i1 = (int)pos1; float f1 = pos1 - (float)i1; int b1 = i1 * 4;
        float4 w0 = mix(lut4[b1],     lut4[b1 + 4], f1);
        float4 w1 = mix(lut4[b1 + 1], lut4[b1 + 5], f1);

        float dm_h = dbl(w0.y), dh_h = dbl(w0.w), dn_h = dbl(w1.y), dp_h = dbl(w1.w);
        float m_mid = reduced ? w0.x : (m0 + (w0.x - m0) * dm_h);
        float h_mid = h0  + (w0.z - h0)  * dh_h;
        float n_mid = n0  + (w1.x - n0)  * dn_h;
        float p_mid = pM0 + (w1.z - pM0) * dp_h;

        m  = reduced ? w0.x : (m0 + (w0.x - m0) * dbl(dm_h));
        h  = h0  + (w0.z - h0)  * dbl(dh_h);
        n  = n0  + (w1.x - n0)  * dbl(dn_h);
        pM = pM0 + (w1.z - pM0) * dbl(dp_h);

        float gNa1 = PYR_GNA * m_mid * m_mid * m_mid * h_mid;
        float gK1  = PYR_GK * n_mid * n_mid * n_mid * n_mid;
        float gM1  = PYR_GM * p_mid;
        float gtot_s1 = gNa1 + gK1 + gM1 + PYR_GLS + gG_s + PYR_GSD;
        float Vinf_s1 = (gNa1 * PYR_ENA + (gK1 + gM1) * PYR_EK + PYR_GLS * PYR_EL + gG_s * E_GABA + PYR_GSD * Vd_mid + Is) / gtot_s1;
        Vs = Vinf_s1 + (Vs0 - Vinf_s1) * metal::fast::exp(-dt * gtot_s1);

        float B1 = lut_b_nmda(lut4, Vd_mid);
        float gN1 = gN_d * B1;
        float gtot_d1 = PYR_GLD + gA_d + gN1 + gG_d + PYR_GDS;
        float Vinf_d1 = (PYR_GLD * PYR_EL + (gA_d + gN1) * E_EXC + gG_d * E_GABA + PYR_GDS * Vs_mid + Id) / gtot_d1;
        Vd = Vinf_d1 + (Vd0 - Vinf_d1) * metal::fast::exp(-dt * gtot_d1);
    }}
}}

inline void pv_step_direct(
    thread float &V, thread float &h, thread float &n, float Iext, float gA, float dt
) {{
    float am = vtrap_1mexp(0.1f * (V + 35.0f));
    float bm = 4.0f * exp(-(V + 60.0f) / 18.0f);
    float m_inf = am / (am + bm);
    float ah = 0.07f * exp(-(V + 58.0f) * 0.05f);
    float bh = 1.0f / (exp(-0.1f * (V + 28.0f)) + 1.0f);
    float an = 0.1f * vtrap_1mexp(0.1f * (V + 34.0f));
    float bn = 0.125f * exp(-(V + 44.0f) * 0.0125f);

    h += (ah / (ah + bh) - h) * (1.0f - exp(-dt * PV_PHI * (ah + bh)));
    n += (an / (an + bn) - n) * (1.0f - exp(-dt * PV_PHI * (an + bn)));

    float gNa = PV_GNA * m_inf * m_inf * m_inf * h;
    float gK  = PV_GK * n * n * n * n;
    float gtot = gNa + gK + PV_GL + gA;
    float Vinf = (gNa * PV_ENA + gK * PV_EK + PV_GL * PV_EL + gA * E_EXC + Iext) / gtot;
    V = Vinf + (V - Vinf) * exp(-dt * gtot);
}}

inline void pv_midpoint_substep(
    const device float4* lut4,
    thread float &V, thread float &h, thread float &n, float Iext, float gA, float dt_sub
) {{
    float dt_h = 0.5f * dt_sub;
    float V0 = V, h0 = h, n0 = n;
    float pos0 = clamp((V0 - LUT_VMIN) * LUT_INV_DV, 0.0f, (float)(LUT_N - 1) - 1e-4f);
    int i0 = (int)pos0; float f0 = pos0 - (float)i0; int b0 = i0 * 4;
    float4 p0 = mix(lut4[b0 + 2], lut4[b0 + 6], f0);
    float dn_q0 = mix(lut4[b0 + 3].x, lut4[b0 + 7].x, f0);
    float m0 = p0.x;
    float hp0 = h0 + (p0.y - h0) * (0.5f * p0.z);
    float np0 = n0 + (p0.w - n0) * (0.5f * dn_q0);
    float gNa0 = PV_GNA * m0 * m0 * m0 * hp0;
    float gK0  = PV_GK * np0 * np0 * np0 * np0;
    float gtot0 = gNa0 + gK0 + PV_GL + gA;
    float Vinf0 = (gNa0 * PV_ENA + gK0 * PV_EK + PV_GL * PV_EL + gA * E_EXC + Iext) / gtot0;
    float V_mid = Vinf0 + (V0 - Vinf0) * metal::fast::exp(-dt_h * gtot0);

    float pos1 = clamp((V_mid - LUT_VMIN) * LUT_INV_DV, 0.0f, (float)(LUT_N - 1) - 1e-4f);
    int i1 = (int)pos1; float f1 = pos1 - (float)i1; int b1 = i1 * 4;
    float4 p1 = mix(lut4[b1 + 2], lut4[b1 + 6], f1);
    float dn_q1 = mix(lut4[b1 + 3].x, lut4[b1 + 7].x, f1);
    float m1 = p1.x;
    // Exact midpoint gates (dt/4) and full substep gates (dt/2)
    float h_mid = h0 + (p1.y - h0) * p1.z;
    float n_mid = n0 + (p1.w - n0) * dn_q1;
    h = h0 + (p1.y - h0) * dbl(p1.z);
    n = n0 + (p1.w - n0) * dbl(dn_q1);
    float gNa1 = PV_GNA * m1 * m1 * m1 * h_mid;
    float gK1  = PV_GK * n_mid * n_mid * n_mid * n_mid;
    float gtot1 = gNa1 + gK1 + PV_GL + gA;
    float Vinf1 = (gNa1 * PV_ENA + gK1 * PV_EK + PV_GL * PV_EL + gA * E_EXC + Iext) / gtot1;
    V = Vinf1 + (V0 - Vinf1) * metal::fast::exp(-dt_sub * gtot1);
}}

template <int M>
inline void pv_step_tpl(
    const device float4* lut4,
    thread float &V, thread float &h, thread float &n, float Iext, float gA, float dt
) {{
    if (M == 4) {{
        pv_step_direct(V, h, n, Iext, gA, dt);
        return;
    }}
    constexpr bool midpoint = (M == 1 || M == 3);
    if (!midpoint) {{
        float pos = clamp((V - LUT_VMIN) * LUT_INV_DV, 0.0f, (float)(LUT_N - 1) - 1e-4f);
        int idx = (int)pos; float f = pos - (float)idx; int b = idx * 4;
        float4 p = mix(lut4[b + 2], lut4[b + 6], f);
        float dn_q = mix(lut4[b + 3].x, lut4[b + 7].x, f);
        float m_inf = p.x;
        h += (p.y - h) * dbl(dbl(p.z));
        n += (p.w - n) * dbl(dbl(dn_q));

        float gNa = PV_GNA * m_inf * m_inf * m_inf * h;
        float gK  = PV_GK * n * n * n * n;
        float gtot = gNa + gK + PV_GL + gA;
        float Vinf = (gNa * PV_ENA + gK * PV_EK + PV_GL * PV_EL + gA * E_EXC + Iext) / gtot;
        V = Vinf + (V - Vinf) * metal::fast::exp(-dt * gtot);
    }} else {{
        float dt_h = 0.5f * dt;
        pv_midpoint_substep(lut4, V, h, n, Iext, gA, dt_h);
        pv_midpoint_substep(lut4, V, h, n, Iext, gA, dt_h);
    }}
}}
"""

_PANEL_SOURCE = """
    const uint tid = thread_position_in_grid.x;
    const int n_pyr = iprm[0];
    const int n_pv = iprm[1];
    const int n_steps = iprm[2];
    const int rec_every = iprm[3];
    const int n_rec = iprm[4];
    const int period_steps = iprm[5];
    const int on_steps = iprm[6];
    const int max_spk = iprm[7];
    const float dt = fprm[0];
    const device float4* lut4 = (const device float4*)lut;

    if ((int)tid >= n_pyr + n_pv) return;
    int spk_cnt = 0;
    int ri = 0;

    if ((int)tid < n_pyr) {
        int i = (int)tid;
        float Vs = init_pyr[0], Vd = init_pyr[1], m = init_pyr[2], h = init_pyr[3], n = init_pyr[4], pM = init_pyr[5];
        float Is_b = drv[i];
        float Is_p = drv[n_pyr + i];
        float Id_b = drv[2 * n_pyr + i];
        float gN_p = drv[3 * n_pyr + i];
        float gA_p = drv[4 * n_pyr + i];

        for (int s = 0; s < n_steps; s++) {
            bool on = (s % period_steps) < on_steps;
            float Is = Is_b + (on ? Is_p : 0.0f);
            float gA = on ? gA_p : 0.0f;
            float gN = on ? gN_p : 0.0f;
            float Vs_prev = Vs;
            pyr_step_tpl<MODE>(lut4, Vs, Vd, m, h, n, pM, Is, Id_b, gA, gN, 0.0f, 0.0f, dt);
            if (Vs_prev < SPK_TH && Vs >= SPK_TH && spk_cnt < max_spk) {
                float frac = (SPK_TH - Vs_prev) / max(Vs - Vs_prev, 1e-6f);
                spk_times[i * max_spk + spk_cnt] = ((float)s + frac) * dt;
                spk_cnt++;
            }
            if ((s + 1) % rec_every == 0 && ri < n_rec) {
                rec_Vs[ri * n_pyr + i] = Vs;
                rec_Vd[ri * n_pyr + i] = Vd;
                ri++;
            }
        }
        spk_counts[i] = spk_cnt;
    } else {
        int j = (int)tid - n_pyr;
        float V = init_pv[0], h = init_pv[1], n = init_pv[2];
        float Ib = drv[5 * n_pyr + j];
        float Ip = drv[5 * n_pyr + n_pv + j];
        for (int s = 0; s < n_steps; s++) {
            bool on = (s % period_steps) < on_steps;
            float Iext = Ib + (on ? Ip : 0.0f);
            float V_prev = V;
            pv_step_tpl<MODE>(lut4, V, h, n, Iext, 0.0f, dt);
            if (V_prev < SPK_TH && V >= SPK_TH && spk_cnt < max_spk) {
                float frac = (SPK_TH - V_prev) / max(V - V_prev, 1e-6f);
                spk_times[(n_pyr + j) * max_spk + spk_cnt] = ((float)s + frac) * dt;
                spk_cnt++;
            }
            if ((s + 1) % rec_every == 0 && ri < n_rec) {
                rec_Vpv[ri * n_pv + j] = V;
                ri++;
            }
        }
        spk_counts[n_pyr + j] = spk_cnt;
    }
"""

_PANEL_KERNEL = mx.fast.metal_kernel(
    name="hh_panel_bench_v2",
    input_names=["lut", "iprm", "fprm", "init_pyr", "init_pv", "drv"],
    output_names=["rec_Vs", "rec_Vd", "rec_Vpv", "spk_times", "spk_counts"],
    source=_PANEL_SOURCE,
    header=_COMMON_HEADER,
)


def simulate_panel_metal(
    mode: str = "full_mid_lut",
    duration_ms: float = 1000.0,
    dt: float = 0.10,
    record_dt: float = 0.6,
    max_spikes: int = 512,
) -> PanelResult:
    """Run the 16-cell biophysical test panel on Apple Silicon Metal GPU."""
    mode_id = SOLVER_MODES[mode]
    drv = make_test_panel_drives()
    n_pyr = len(drv["pyr_I_soma_base"])
    n_pv = len(drv["pv_I_base"])
    n_steps = int(round(duration_ms / dt))
    rec_every = max(1, int(round(record_dt / dt)))
    n_rec = n_steps // rec_every
    period_steps = int(round(drv["period_ms"] / dt))
    on_steps = int(round(drv["on_ms"] / dt))

    lut = mx.array(build_hh_lut(dt))
    iprm = mx.array(
        np.array([n_pyr, n_pv, n_steps, rec_every, n_rec, period_steps, on_steps, max_spikes], dtype=np.int32)
    )
    fprm = mx.array(np.array([dt], dtype=np.float32))
    init_pyr = mx.array(np.array(pyr_resting_state(), dtype=np.float32))
    init_pv = mx.array(np.array(pv_resting_state(), dtype=np.float32))
    drv_arr = mx.array(
        np.concatenate([
            drv["pyr_I_soma_base"],
            drv["pyr_I_soma_pulse"],
            drv["pyr_I_dend_base"],
            drv["pyr_g_NMDA_pulse"],
            drv["pyr_g_AMPA_pulse"],
            drv["pv_I_base"],
            drv["pv_I_pulse"],
        ]).astype(np.float32)
    )

    n_tot = n_pyr + n_pv
    out = _PANEL_KERNEL(
        inputs=[lut, iprm, fprm, init_pyr, init_pv, drv_arr],
        grid=(32, 1, 1),
        threadgroup=(32, 1, 1),
        template=[("MODE", mode_id)],
        output_shapes=[(n_rec, n_pyr), (n_rec, n_pyr), (n_rec, n_pv), (n_tot, max_spikes), (n_tot,)],
        output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32, mx.int32],
    )
    mx.eval(*out)
    rec_Vs = np.array(out[0], dtype=np.float64)
    rec_Vd = np.array(out[1], dtype=np.float64)
    rec_Vpv = np.array(out[2], dtype=np.float64)
    spk_times = np.array(out[3], dtype=np.float64)
    spk_counts = np.array(out[4], dtype=np.int32)

    pyr_spikes = [spk_times[i, :spk_counts[i]].copy() for i in range(n_pyr)]
    pv_spikes = [spk_times[n_pyr + j, :spk_counts[n_pyr + j]].copy() for j in range(n_pv)]
    t_rec = (np.arange(1, n_rec + 1, dtype=np.float64) * rec_every) * dt

    return PanelResult(
        dt=dt,
        t_ms=t_rec,
        pyr_Vs=rec_Vs,
        pyr_Vd=rec_Vd,
        pv_V=rec_Vpv,
        pyr_spikes=pyr_spikes,
        pv_spikes=pv_spikes,
    )


# ---------------------------------------------------------------------------
# Coupled Multi-Population Fused Metal 2-Comp HH Kernel (v4: Warp-Per-Spike Parallel Atomic Push)
# ---------------------------------------------------------------------------
# Architecture:
#   - Minimal O(n_spikes * deg) sparse event-driven memory traffic (ZERO work on non-spiking edges)
#   - Warp-per-spike (1 SIMDgroup of 32 lanes per spiking neuron) -> up to 32 spikes scattered
#     100% in parallel with coalesced 128-byte reads & ZERO per-spike barriers!
#   - Fixed-point threadgroup atomic_int accumulators (dgN_cnt, dgA_cnt, dgG_q) + register gn/gg/ga
#   - Double-buffered spike counters -> 1 barrier on quiet steps, 2 barriers on any spiking step
NPRM_COUPLED = 16

_COUPLED_SOURCE = """
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint nsg = TG >> 5;
    const uint g = threadgroup_position_in_grid.x;
    const int N = NE + NI;
    const device float4* lut4 = (const device float4*)lut;

    threadgroup atomic_int dgN_cnt[NE];
    threadgroup atomic_int dgG_q[NE];
    threadgroup atomic_int dgA_cnt[NI];
    threadgroup float xEs[NE];
    threadgroup float xIs[2][NI];
    threadgroup int spkE[NE];
    threadgroup int spkI[NI];
    threadgroup atomic_int nE_at[2];
    threadgroup atomic_int nI_at[2];
    threadgroup atomic_int nS_at[2];
    threadgroup float astro_s;
    threadgroup float fr_s;

    const device float* pr = prm + g * NPRM;
    const float w_ee = pr[0], w_ei = pr[1], dN = pr[2], dG = pr[3], dA = pr[4], dX = pr[5];
    const float eta = pr[6], alpha = pr[7], abeta = pr[8], ath = pr[9], dAst = pr[10], pulse_I = pr[11], dt = pr[12], w_ie_max = pr[13];

    const int ns = iprm[0];
    const int p0 = iprm[1];
    const int p1 = iprm[2];
    const int bs = iprm[3];

    const device int* e2ei = idx;
    const device int* e2ii = idx + iprm[4];
    const device int* i2ei = idx + iprm[5];
    const device int* ink  = idx + iprm[6];
    const device int* inj  = idx + iprm[7];
    const device int* wseg = idx + iprm[8];

    const device int* pp = ptrs + g * PLEN;
    const device int* e2ep = pp;
    const device int* e2ip = pp + (NE + 1);
    const device int* i2ep = pp + 2 * (NE + 1);
    const device int* inp  = pp + 2 * (NE + 1) + (NI + 1);

    const device float* sti = st + g * SLEN;
    device float* stw = sto + g * SLEN;
    const device float* Ibg = ibg + g * N;
    const device float* smask = stim + g * NE;

    bool isE = tid < (uint)NE;
    bool act = tid < (uint)N;

    float Vs = 0.0f, Vd = 0.0f, m = 0.0f, h = 0.0f, n = 0.0f, pM = 0.0f;
    float gn = 0.0f, gg = 0.0f, ga = 0.0f, xE = 0.0f, xI = 0.0f;
    float I_base = 0.0f, s_m = 0.0f;

    if (isE) {
        Vs = sti[tid];
        Vd = sti[NE + tid];
        m  = sti[2 * NE + tid];
        h  = sti[3 * NE + tid];
        n  = sti[4 * NE + tid];
        pM = sti[5 * NE + tid];
        gn = sti[6 * NE + tid];
        gg = sti[7 * NE + tid];
        xE = sti[8 * NE + tid];
        xEs[tid] = xE;
        atomic_store_explicit(&dgN_cnt[tid], 0, memory_order_relaxed);
        atomic_store_explicit(&dgG_q[tid], 0, memory_order_relaxed);
        I_base = Ibg[tid];
        s_m = smask[tid];
    } else if (act) {
        uint j = tid - NE;
        int off = 9 * NE;
        Vs = sti[off + j];
        h  = sti[off + NI + j];
        n  = sti[off + 2 * NI + j];
        ga = sti[off + 3 * NI + j];
        xI = sti[off + 4 * NI + j];
        xIs[0][j] = xI;
        xIs[1][j] = xI;
        atomic_store_explicit(&dgA_cnt[j], 0, memory_order_relaxed);
        I_base = Ibg[NE + j];
    }

    const int wlo = wseg[g], whi = wseg[g + 1];
    for (int k = wlo + (int)tid; k < whi; k += TG) wGo[k] = wGi[k];
    if (tid == 0) {
        astro_s = sti[9 * NE + 5 * NI];
        float f = 1.0f - abeta * (astro_s - ath) / ath;
        fr_s = (abeta > 0.0f) ? clamp(f, 0.0f, 1.0f) : 1.0f;
        atomic_store_explicit(&nE_at[0], 0, memory_order_relaxed);
        atomic_store_explicit(&nI_at[0], 0, memory_order_relaxed);
        atomic_store_explicit(&nS_at[0], 0, memory_order_relaxed);
        atomic_store_explicit(&nE_at[1], 0, memory_order_relaxed);
        atomic_store_explicit(&nI_at[1], 0, memory_order_relaxed);
        atomic_store_explicit(&nS_at[1], 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

    float binE = 0.0f, binS = 0.0f, binI = 0.0f;
    int bi = 0;

    for (int s = 0; s < ns; s++) {
        int cur = s & 1;
        int nxt = cur ^ 1;
        if (tid == 0) {
            atomic_store_explicit(&nE_at[nxt], 0, memory_order_relaxed);
            atomic_store_explicit(&nI_at[nxt], 0, memory_order_relaxed);
            atomic_store_explicit(&nS_at[nxt], 0, memory_order_relaxed);
        }
        bool in_pulse = (s >= p0 && s < p1);
        bool spk = false;

        if (isE) {
            gn *= dN;
            gg *= dG;
            if (USE_VOGELS) xE *= dX;
            float Is = I_base + (in_pulse ? pulse_I * s_m : 0.0f);
            float Vs_prev = Vs;
            pyr_step_tpl<MODE>(lut4, Vs, Vd, m, h, n, pM, Is, 0.0f, 0.0f, gn, gg, 0.0f, dt);
            if (Vs_prev < SPK_TH && Vs >= SPK_TH) {
                spk = true;
                int q = atomic_fetch_add_explicit(&nE_at[cur], 1, memory_order_relaxed);
                spkE[q] = (int)tid;
                if (USE_VOGELS) xE += 1.0f;
                if (s_m > 0.5f) atomic_fetch_add_explicit(&nS_at[cur], 1, memory_order_relaxed);
            }
            if (USE_VOGELS) xEs[tid] = xE;
        } else if (act) {
            uint j = tid - NE;
            ga *= dA;
            if (USE_VOGELS) {
                xI *= dX;
                xIs[cur][j] = xI;
            }
            float V_prev = Vs;
            pv_step_tpl<MODE>(lut4, Vs, h, n, I_base, ga, dt);
            if (V_prev < SPK_TH && Vs >= SPK_TH) {
                spk = true;
                int q = atomic_fetch_add_explicit(&nI_at[cur], 1, memory_order_relaxed);
                spkI[q] = (int)j;
            }
        }
        // Barrier 1: spkE/spkI/nE_at[cur]/xEs/xIs[cur] + zeroed dgN/dgG/dgA from prev step visible
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int nEs = atomic_load_explicit(&nE_at[cur], memory_order_relaxed);
        const int nIs = atomic_load_explicit(&nI_at[cur], memory_order_relaxed);

        if (nEs > 0 || nIs > 0) {
            const float fr = fr_s;  // read before the next barrier: thread 0 rewrites it after
            // Warp-per-spike parallel atomic scatter (ZERO per-spike barriers!)
            for (int q = (int)sg; q < nEs; q += (int)nsg) {
                int j = spkE[q];
                int a0 = e2ep[j], a1 = e2ep[j + 1];
                for (int k = a0 + (int)lane; k < a1; k += 32) {
                    atomic_fetch_add_explicit(&dgN_cnt[e2ei[k]], 1, memory_order_relaxed);
                }
                int b0 = e2ip[j], b1 = e2ip[j + 1];
                for (int k = b0 + (int)lane; k < b1; k += 32) {
                    atomic_fetch_add_explicit(&dgA_cnt[e2ii[k]], 1, memory_order_relaxed);
                }
                if (USE_VOGELS) {
                    int c0 = inp[j], c1 = inp[j + 1];
                    for (int kk = c0 + (int)lane; kk < c1; kk += 32) {
                        wGo[ink[kk]] = min(w_ie_max, wGo[ink[kk]] + eta * xIs[cur][inj[kk]]);
                    }
                }
            }
            if (USE_VOGELS && nEs > 0 && nIs > 0) {
                threadgroup_barrier(mem_flags::mem_device);
            }
            for (int q = (int)sg; q < nIs; q += (int)nsg) {
                int jj = spkI[q];
                int a0 = i2ep[jj], a1 = i2ep[jj + 1];
                for (int k = a0 + (int)lane; k < a1; k += 32) {
                    int tg = i2ei[k];
                    float w = wGo[k];
                    int wq = (int)rint(w * 1000000.0f);
                    atomic_fetch_add_explicit(&dgG_q[tg], wq, memory_order_relaxed);
                    if (USE_VOGELS) {
                        wGo[k] = clamp(w + eta * (xEs[tg] - alpha), 0.0f, w_ie_max);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (isE) {
                if (nEs > 0) {
                    int cnt = atomic_load_explicit(&dgN_cnt[tid], memory_order_relaxed);
                    if (cnt > 0) {
                        gn += (float)cnt * (fr * w_ee);
                        atomic_store_explicit(&dgN_cnt[tid], 0, memory_order_relaxed);
                    }
                }
                if (nIs > 0) {
                    int wq = atomic_load_explicit(&dgG_q[tid], memory_order_relaxed);
                    if (wq > 0) {
                        gg += (float)wq * 1e-6f;
                        atomic_store_explicit(&dgG_q[tid], 0, memory_order_relaxed);
                    }
                }
            } else if (act) {
                uint j = tid - NE;
                if (nEs > 0) {
                    int cnt = atomic_load_explicit(&dgA_cnt[j], memory_order_relaxed);
                    if (cnt > 0) {
                        ga += (float)cnt * w_ei;
                        atomic_store_explicit(&dgA_cnt[j], 0, memory_order_relaxed);
                    }
                }
                if (spk && USE_VOGELS) xI += 1.0f;
            }
        }

        if (tid == 0) {
            if (abeta > 0.0f) {
                float inst_hz = ((float)nEs * 1000.0f) / ((float)NE * dt);
                astro_s += dAst * (inst_hz - astro_s);
                float f = 1.0f - abeta * (astro_s - ath) / ath;
                fr_s = clamp(f, 0.0f, 1.0f);
            }
            binE += (float)nEs;
            binS += (float)atomic_load_explicit(&nS_at[cur], memory_order_relaxed);
            binI += (float)nIs;
            if ((s + 1) % bs == 0 && bi < NBO) {
                float dur_s = (float)bs * dt * 0.001f;
                outE[g * NBO + bi] = binE / ((float)NE * dur_s);
                outS[g * NBO + bi] = binS;
                outI[g * NBO + bi] = binI / ((float)NI * dur_s);
                binE = 0.0f; binS = 0.0f; binI = 0.0f;
                bi++;
            }
        }
    }

    if (isE) {
        stw[tid] = Vs;
        stw[NE + tid] = Vd;
        stw[2 * NE + tid] = m;
        stw[3 * NE + tid] = h;
        stw[4 * NE + tid] = n;
        stw[5 * NE + tid] = pM;
        stw[6 * NE + tid] = gn;
        stw[7 * NE + tid] = gg;
        stw[8 * NE + tid] = xE;
    } else if (act) {
        uint j = tid - NE;
        int off = 9 * NE;
        stw[off + j] = Vs;
        stw[off + NI + j] = h;
        stw[off + 2 * NI + j] = n;
        stw[off + 3 * NI + j] = ga;
        stw[off + 4 * NI + j] = xI;
    }
    if (tid == 0) stw[9 * NE + 5 * NI] = astro_s;
"""

_COUPLED_KERNEL = mx.fast.metal_kernel(
    name="hh_coupled_pops_v4_warp_push",
    input_names=["lut", "prm", "iprm", "st", "wGi", "ptrs", "idx", "ibg", "stim"],
    output_names=["sto", "wGo", "outE", "outS", "outI"],
    source=_COUPLED_SOURCE,
    header=_COMMON_HEADER,
)


def _next_pow2_tg(n: int) -> int:
    tg = 32
    while tg < n:
        tg *= 2
    assert tg <= 1024, f"Population size {n} exceeds max threadgroup size 1024"
    return tg


class CoupledHHPopulations:
    """P coupled 2-comp HH + Wang-Buzsaki PV populations running fused on Apple Silicon Metal."""

    def __init__(self, circuits: list[dict], dt: float = 0.10):
        self.P = P = len(circuits)
        self.NE = NE = circuits[0]["NE"]
        self.NI = NI = circuits[0]["NI"]
        self.TG = _next_pow2_tg(NE + NI)
        self.dt = float(dt)
        self.circuits = circuits
        self.SLEN = 9 * NE + 5 * NI + 1
        self.PLEN = 3 * (NE + 1) + (NI + 1)

        self.lut = mx.array(build_hh_lut(dt))

        Vs0, Vd0, m0, h0, n0, pM0 = pyr_resting_state()
        Vpv0, hpv0, npv0 = pv_resting_state()
        st = np.zeros((P, self.SLEN), dtype=np.float32)
        st[:, 0:NE] = Vs0
        st[:, NE:2 * NE] = Vd0
        st[:, 2 * NE:3 * NE] = m0
        st[:, 3 * NE:4 * NE] = h0
        st[:, 4 * NE:5 * NE] = n0
        st[:, 5 * NE:6 * NE] = pM0
        off = 9 * NE
        st[:, off:off + NI] = Vpv0
        st[:, off + NI:off + 2 * NI] = hpv0
        st[:, off + 2 * NI:off + 3 * NI] = npv0
        self.st = mx.array(st)

        def cat_csr(key_p, key_i):
            ps, is_, o = [], [], 0
            for c in circuits:
                ps.append(c[key_p] + o)
                is_.append(c[key_i])
                o += len(c[key_i])
            return ps, np.concatenate(is_)

        e2ep, e2ei = cat_csr("e2e_ptr", "e2e_idx")
        e2ip, e2ii = cat_csr("e2i_ptr", "e2i_idx")
        i2ep, i2ei = cat_csr("i2e_ptr", "i2e_idx")

        seg = np.zeros(P + 1, dtype=np.int32)
        seg[1:] = np.cumsum([len(c["i2e_idx"]) for c in circuits], dtype=np.int32)
        self.wseg = seg
        self.wG = mx.array(
            np.concatenate([np.full(len(c["i2e_idx"]), c["w_ie_init"], dtype=np.float32) for c in circuits])
        )

        inp_, ink_, inj_, o_in = [], [], [], 0
        for k, c in enumerate(circuits):
            inp_.append(c["in_ptr"] + o_in)
            ink_.append(c["in_k"] + seg[k])
            inj_.append(c["in_j"])
            o_in += len(c["in_k"])

        self.ptrs = mx.array(
            np.stack([np.concatenate([e2ep[k], e2ip[k], i2ep[k], inp_[k]]) for k in range(P)]).astype(np.int32)
        )
        parts = [e2ei, e2ii, i2ei, np.concatenate(ink_), np.concatenate(inj_), seg]
        offs = np.concatenate([[0], np.cumsum([len(a) for a in parts])])
        self.idx = mx.array(np.concatenate(parts).astype(np.int32))
        self.idx_off = offs[1:6].astype(np.int32)

        self.ibg = mx.array(
            np.stack([np.concatenate([c["I_bg_e"], c["I_bg_i"]]) for c in circuits]).astype(np.float32)
        )
        self.stim = mx.array(np.stack([c["stim_mask"] for c in circuits]).astype(np.float32))
        self.n_stim = np.array([int(c["stim_mask"].sum()) for c in circuits], dtype=np.float64)

    def reset_state(self):
        Vs0, Vd0, m0, h0, n0, pM0 = pyr_resting_state()
        Vpv0, hpv0, npv0 = pv_resting_state()
        NE, NI = self.NE, self.NI
        st = np.zeros((self.P, self.SLEN), dtype=np.float32)
        st[:, 0:NE] = Vs0
        st[:, NE:2 * NE] = Vd0
        st[:, 2 * NE:3 * NE] = m0
        st[:, 3 * NE:4 * NE] = h0
        st[:, 4 * NE:5 * NE] = n0
        st[:, 5 * NE:6 * NE] = pM0
        off = 9 * NE
        st[:, off:off + NI] = Vpv0
        st[:, off + NI:off + 2 * NI] = hpv0
        st[:, off + 2 * NI:off + 3 * NI] = npv0
        self.st = mx.array(st)
        self.wG = mx.array(
            np.concatenate([np.full(len(c["i2e_idx"]), c["w_ie_init"], dtype=np.float32) for c in self.circuits])
        )
        mx.eval(self.st, self.wG)

    def run(
        self,
        duration_ms: float = 1000.0,
        mode: str = "full_mid_lut",
        bin_ms: float = 20.0,
        eta_vogels: float = 0.0,
        target_rate_hz: float = 5.0,
        pulse_start_ms: float = 100.0,
        pulse_end_ms: float = 200.0,
    ):
        mode_id = SOLVER_MODES[mode]
        dt = self.dt
        ns = int(round(duration_ms / dt))
        bs = int(round(bin_ms / dt))
        nbo = ns // bs
        p0 = int(round(pulse_start_ms / dt))
        p1 = int(round(pulse_end_ms / dt))
        use_vogels = 1 if eta_vogels > 0.0 else 0

        prm = np.zeros((self.P, NPRM_COUPLED), dtype=np.float32)
        tau_x = 20.0
        for k, c in enumerate(self.circuits):
            prm[k, 0] = c["w_ee"]
            prm[k, 1] = c["w_ei"]
            prm[k, 2] = np.exp(-dt / c["tau_NMDA"])
            prm[k, 3] = np.exp(-dt / SYN_PARAMS.tau_GABA)
            prm[k, 4] = np.exp(-dt / SYN_PARAMS.tau_AMPA)
            prm[k, 5] = np.exp(-dt / tau_x)
            prm[k, 6] = eta_vogels
            prm[k, 7] = 2.0 * (target_rate_hz * 0.001) * tau_x
            prm[k, 8] = c["astro_beta"]
            prm[k, 9] = c["astro_th_hz"]
            prm[k, 10] = dt / c["astro_tau_ms"]
            prm[k, 11] = c["pulse_I"]
            prm[k, 12] = dt
            prm[k, 13] = c["w_ie_init"] * 5.0

        iprm = mx.array(np.array([ns, p0, p1, bs, *self.idx_off], dtype=np.int32))
        ins = [self.lut, mx.array(prm), iprm, self.st, self.wG, self.ptrs, self.idx, self.ibg, self.stim]
        out = _COUPLED_KERNEL(
            inputs=ins,
            grid=(self.P * self.TG, 1, 1),
            threadgroup=(self.TG, 1, 1),
            template=[
                ("NE", self.NE),
                ("NI", self.NI),
                ("TG", self.TG),
                ("NPRM", NPRM_COUPLED),
                ("SLEN", self.SLEN),
                ("PLEN", self.PLEN),
                ("NBO", nbo),
                ("MODE", mode_id),
                ("USE_VOGELS", use_vogels),
            ],
            output_shapes=[self.st.shape, self.wG.shape, (self.P, nbo), (self.P, nbo), (self.P, nbo)],
            output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32, mx.float32],
        )
        self.st, self.wG, outE, outS, outI = out
        mx.eval(self.st, self.wG, outE, outS, outI)

        rate_E = np.array(outE, dtype=np.float64)
        spk_S = np.array(outS, dtype=np.float64)
        rate_I = np.array(outI, dtype=np.float64)
        dur_s = bin_ms * 0.001
        rate_stim = spk_S / (self.n_stim[:, None] * dur_s)
        total_E_spk = rate_E * (self.NE * dur_s)
        rate_unstim = (total_E_spk - spk_S) / ((self.NE - self.n_stim[:, None]) * dur_s)
        return dict(
            rate_E_hz=rate_E,
            rate_stim_hz=rate_stim,
            rate_unstim_hz=rate_unstim,
            rate_I_hz=rate_I,
            mean_E_hz=rate_E.mean(axis=1),
            mean_I_hz=rate_I.mean(axis=1),
        )
