"""Exp 24: Continuous dt=0.10 ms Spiking Hippocampal CA3-CA1 One-Shot Episodic Retrieval Circuit (640 HH/PV).

Implements biological episodic key -> consequence associative retrieval (Marr 1971; Hasselmo 2005;
Whittington et al. 2020) inside ONE 640-thread Metal threadgroup at dt = 0.10 ms:
  - CA3 (tid   0..255 E, 256..319 PV): Sparse cortical context expansion of preceding lexical context
    (w_{t-1}, w_{t-2}) + emergent ATL concept state + PV WTA -> crisp sparse episodic key assembly!
  - CA1 (tid 320..575 E, 576..639 PV): Receives real-time dt = 0.10 ms spike-by-spike AMPA/NMDA
    transmission from CA3 via fast one-shot plastic Schaffer collaterals W_ca3_ca1[256, 256]!
      * Pre-onset retrieval window (bins 0..5, 0..60 ms): CA3 key spikes drive CA1 to fire real
        HH retrieval spikes for the episodic continuation w_hat (e.g. 'red' -> 'ball', 'park' -> 'dog')
        projected directly into L5-Post's segregated Branch 11 (Episodic/Attention apical compartment)!
      * Sensory-onset encoding window (bins 8..12, 80..130 ms): After prediction closes, observed
        sensory word w_t drives its CA1 assembly to burst; local fast BTSP/Hebbian plasticity binds
        CA3's retained pre-onset eligibility trace x_ca3 (tau=180 ms) -> CA1 sensory burst:
          dw = eta_hipp * x_ca3 * (w_cap - w)   (with tau_decay = 18 s and EOS boundary clearance!)
"""

import numpy as np
import mlx.core as mx

from .neurons import SYN_PARAMS, build_hh_lut, pyr_resting_state, pv_resting_state
from .cortex import _STM_HEADER

NE_HIP = 256
NI_HIP = 64
TG_HIP = 640  # 256 CA3 E + 64 CA3 PV + 256 CA1 E + 64 CA1 PV = 640 threads (20 SIMD groups <= 1024!)


_HIPP_CA3_CA1_SOURCE = """
    const uint tid = thread_position_in_threadgroup.x;
    const device float4* lut4 = (const device float4*)lut;

    const int n_code = cprm[0];  // 0: word IDs; 256: per-position codes c_cur / c_p1 / c_p2 (words / pw1 / pw2 = flags)
    const bool isCA3E  = (tid < 256u);
    const bool isCA3PV = (tid >= 256u && tid < 320u);
    const bool isCA1E  = (tid >= 320u && tid < 576u);
    const bool isCA1PV = (tid >= 576u && tid < 640u);
    const int  ca3_id  = isCA3E ? (int)tid : -1;
    const int  ca1_id  = isCA1E ? ((int)tid - 320) : -1;

    threadgroup atomic_int nCA3E[4];
    threadgroup atomic_int nCA3I[4];
    threadgroup atomic_int nCA1E[4];
    threadgroup atomic_int nCA1I[4];
    threadgroup atomic_uint tg_ca3_mask[4][8];
    threadgroup float tg_x_ca3[256];

    const int W         = iprm[0];
    const int b_steps   = iprm[1];
    const int n_bins_w  = iprm[2];
    const int ret_bins  = iprm[3];  // 6 bins (0..60 ms retrieval)
    const int teach_b0  = iprm[4];  // 8 (80 ms sensory onset)
    const int teach_b1  = iprm[5];  // 13 (130 ms end)

    const float dt       = fprm[0];
    const float dA       = fprm[1];
    const float dN       = fprm[2];
    const float dG       = fprm[3];
    const float dX       = fprm[4];   // exp(-dt / 180.0 ms) CA3 eligibility trace
    const float w_ei_3   = fprm[5];
    const float w_ie_3   = fprm[6];
    const float w_ei_1   = fprm[7];
    const float w_ie_1   = fprm[8];
    const float I_bg_3   = fprm[9];
    const float I_bg_1   = fprm[10];
    const float I_bg_i   = fprm[11];
    const float g_scha_a = fprm[12];  // Schaffer collateral CA3->CA1 AMPA scale
    const float g_scha_n = fprm[13];  // Schaffer collateral CA3->CA1 NMDA scale
    const float eta_hip  = fprm[14];  // Fast one-shot BTSP/Hebbian rate (0.35)
    const float w_cap    = fprm[15];  // Max episodic weight (0.24)
    const float w_dec_w  = fprm[16];  // Per-word natural decay exp(-0.15 / 18.0)

    // Copy persistent Schaffer weights W_ca3_ca1[256 * 256] in-place (coalesced across 640 threads!)
    for (int idx = (int)tid; idx < 256 * 256; idx += TG) {
        W_out[idx] = W_in[idx];
    }

    // Load neuron state (E: 8 floats [Vs,m,h,n,pM,gA,gN,gG], PV: 4 floats [Vs,h,n,gAi])
    float Vs = -65.0f, m = 0.015f, h = 0.99f, n = 0.03f, pM = 0.005f;
    float gA = 0.0f, gN = 0.0f, gG = 0.0f, gAi = 0.0f, x_tr = 0.0f;
    if (isCA3E) {
        int o = ca3_id * 8;
        Vs = st_in[o+0]; m = st_in[o+1]; h = st_in[o+2]; n = st_in[o+3];
        pM = st_in[o+4]; gA = st_in[o+5]; gN = st_in[o+6]; gG = st_in[o+7];
    } else if (isCA3PV) {
        int o = 256 * 8 + ((int)tid - 256) * 4;
        Vs = st_in[o+0]; h = st_in[o+1]; n = st_in[o+2]; gAi = st_in[o+3];
    } else if (isCA1E) {
        int o = (256 * 8 + 64 * 4) + ca1_id * 8;
        Vs = st_in[o+0]; m = st_in[o+1]; h = st_in[o+2]; n = st_in[o+3];
        pM = st_in[o+4]; gA = st_in[o+5]; gN = st_in[o+6]; gG = st_in[o+7];
    } else if (isCA1PV) {
        int o = (256 * 8 + 64 * 4) + 256 * 8 + ((int)tid - 576) * 4;
        Vs = st_in[o+0]; h = st_in[o+1]; n = st_in[o+2]; gAi = st_in[o+3];
    }

    if (tid == 0) {
        for (int r = 0; r < 4; r++) {
            atomic_store_explicit(&nCA3E[r], 0, memory_order_relaxed);
            atomic_store_explicit(&nCA3I[r], 0, memory_order_relaxed);
            atomic_store_explicit(&nCA1E[r], 0, memory_order_relaxed);
            atomic_store_explicit(&nCA1I[r], 0, memory_order_relaxed);
            for (int u = 0; u < 8; u++) {
                atomic_store_explicit(&tg_ca3_mask[r][u], 0u, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

    const float dt_h = 0.5f * dt;
    const float inv_bin_s = 1000.0f / ((float)b_steps * dt);
    int s_idx = 0;

    for (int w = 0; w < W; w++) {
        int wid = words[w];
        int p1  = pw1[w];
        int p2  = pw2[w];

        // EOS boundary clearance: physiological inhibitory reset of within-story episodic memory!
        if (wid == 1) {
            for (int idx = (int)tid; idx < 256 * 256; idx += TG) W_out[idx] = 0.0f;
            if (isCA3E) { x_tr = 0.0f; gA = 0.0f; gN = 0.0f; gG += 0.25f; }
            if (isCA1E) { gA = 0.0f; gN = 0.0f; gG += 0.25f; }
            threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        } else {
            // Natural within-story Schaffer decay
            for (int idx = (int)tid; idx < 256 * 256; idx += TG) {
                float wv = W_out[idx] * w_dec_w;
                W_out[idx] = (wv > 1e-4f) ? wv : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_device);
        }

        // Precompute CA3 context cue drive for this trial (strictly causal: w_{t-1}, w_{t-2}, prev ATL concept!)
        float ca3_cue = 0.0f;
        if (isCA3E && wid > 1) {
            if (n_code == 0) {
                if (p1 > 1) ca3_cue += P_w1[p1 * 256 + ca3_id] * 3.1f;
                if (p2 > 1) ca3_cue += P_w2[p2 * 256 + ca3_id] * 1.4f;
            } else {
                // Code mode (Exp 49): cortical context fibers are code-weighted sums over the code channels
                if (p1 > 1) {
                    float s1 = 0.0f;
                    for (int c = 0; c < n_code; c++) { float a = c_p1[w * n_code + c]; if (a > 0.0f) s1 = fma(a, P_w1[c * 256 + ca3_id], s1); }
                    ca3_cue += s1 * 3.1f;
                }
                if (p2 > 1) {
                    float s2 = 0.0f;
                    for (int c = 0; c < n_code; c++) { float a = c_p2[w * n_code + c]; if (a > 0.0f) s2 = fma(a, P_w2[c * 256 + ca3_id], s2); }
                    ca3_cue += s2 * 1.4f;
                }
            }
            ca3_cue += ca3_sem_drv[w * 256 + ca3_id];
        }
        int ca1_teach_spk = 0;
        if (isCA3E) x_tr = 0.0f;

        for (int b = 0; b < n_bins_w; b++) {
            bool in_ret   = (b < ret_bins && wid > 1);
            bool in_teach = (b >= teach_b0 && b < teach_b1 && wid > 1);
            int bin_ca1_spk = 0;

            for (int k = 0; k < b_steps; k++) {
                int cur = s_idx & 3;
                int clr = (s_idx + 2) & 3;
                if (tid == 0) {
                    atomic_store_explicit(&nCA3E[clr], 0, memory_order_relaxed);
                    atomic_store_explicit(&nCA3I[clr], 0, memory_order_relaxed);
                    atomic_store_explicit(&nCA1E[clr], 0, memory_order_relaxed);
                    atomic_store_explicit(&nCA1I[clr], 0, memory_order_relaxed);
                }
                if (tid < 8u) {
                    atomic_store_explicit(&tg_ca3_mask[clr][tid], 0u, memory_order_relaxed);
                }

                if (isCA3E) {
                    gA *= dA; gN *= dN; gG *= dG; x_tr *= dX;
                    float Is = I_bg_3 + (in_ret ? ca3_cue : 0.0f);
                    float Vs0 = Vs, m0 = m, h0 = h, n0 = n, pM0 = pM;
                    float pos0 = clamp((Vs0 - LUT_VMIN) * LUT_INV_DV, 0.0f, (float)(LUT_N - 1) - 1e-4f);
                    int i0 = (int)pos0; float f0 = pos0 - (float)i0; int idx0 = i0 * 4;
                    float4 u0 = mix(lut4[idx0], lut4[idx0 + 4], f0);
                    float4 u1 = mix(lut4[idx0 + 1], lut4[idx0 + 5], f0);
                    float mp0 = m0 + (u0.x - m0) * u0.y, hp0 = h0 + (u0.z - h0) * u0.w;
                    float np0 = n0 + (u1.x - n0) * u1.y, pp0 = pM0 + (u1.z - pM0) * u1.w;
                    float gNa0 = PYR_GNA * mp0 * mp0 * mp0 * hp0, gK0 = PYR_GK * np0 * np0 * np0 * np0, gM0 = PYR_GM * pp0;
                    float gtot0 = gNa0 + gK0 + gM0 + PYR_GLS + gG;
                    float Vinf0 = (gNa0 * PYR_ENA + (gK0 + gM0) * PYR_EK + PYR_GLS * PYR_EL + gG * E_GABA + Is) / gtot0;
                    float Vs_mid = Vinf0 + (Vs0 - Vinf0) * metal::fast::exp(-dt_h * gtot0);

                    float pos1 = clamp((Vs_mid - LUT_VMIN) * LUT_INV_DV, 0.0f, (float)(LUT_N - 1) - 1e-4f);
                    int i1 = (int)pos1; float f1 = pos1 - (float)i1; int idx1 = i1 * 4;
                    float4 w0 = mix(lut4[idx1], lut4[idx1 + 4], f1);
                    float4 w1 = mix(lut4[idx1 + 1], lut4[idx1 + 5], f1);
                    float dm_h = dbl(w0.y), dh_h = dbl(w0.w), dn_h = dbl(w1.y), dp_h = dbl(w1.w);
                    float m_mid = m0 + (w0.x - m0) * dm_h, h_mid = h0 + (w0.z - h0) * dh_h;
                    float n_mid = n0 + (w1.x - n0) * dn_h, p_mid = pM0 + (w1.z - pM0) * dp_h;
                    m = m0 + (w0.x - m0) * dbl(dm_h); h = h0 + (w0.z - h0) * dbl(dh_h);
                    n = n0 + (w1.x - n0) * dbl(dn_h); pM = pM0 + (w1.z - pM0) * dbl(dp_h);
                    float gNa1 = PYR_GNA * m_mid * m_mid * m_mid * h_mid, gK1 = PYR_GK * n_mid * n_mid * n_mid * n_mid, gM1 = PYR_GM * p_mid;
                    float gtot1 = gNa1 + gK1 + gM1 + PYR_GLS + gG;
                    float Vinf1 = (gNa1 * PYR_ENA + (gK1 + gM1) * PYR_EK + PYR_GLS * PYR_EL + gG * E_GABA + Is) / gtot1;
                    Vs = Vinf1 + (Vs0 - Vinf1) * metal::fast::exp(-dt * gtot1);
                    if (Vs0 < SPK_TH && Vs >= SPK_TH) {
                        atomic_fetch_add_explicit(&nCA3E[cur], 1, memory_order_relaxed);
                        atomic_fetch_or_explicit(&tg_ca3_mask[cur][ca3_id >> 5], 1u << (ca3_id & 31), memory_order_relaxed);
                        if (in_ret) x_tr = min(1.0f, x_tr + 0.45f);
                    }
                } else if (isCA3PV) {
                    gAi *= dA;
                    float Vp = Vs;
                    pv_step_tpl<1>(lut4, Vs, h, n, I_bg_i, gAi, dt);
                    if (Vp < SPK_TH && Vs >= SPK_TH) atomic_fetch_add_explicit(&nCA3I[cur], 1, memory_order_relaxed);
                } else if (isCA1E) {
                    gA *= dA; gN *= dN; gG *= dG;
                    // CA1 is taught the current word: its own cell (word mode) or the code (code mode, CA1 cell c <- a_t[c])
                    float I_t = (n_code == 0) ? ((in_teach && ca1_id == wid) ? 5.8f : 0.0f)
                                              : (in_teach ? 5.8f * c_cur[w * n_code + ca1_id] : 0.0f);
                    float gExc = gA + gN;
                    float Is = I_bg_1 + I_t;
                    float Vs0 = Vs, m0 = m, h0 = h, n0 = n, pM0 = pM;
                    float pos0 = clamp((Vs0 - LUT_VMIN) * LUT_INV_DV, 0.0f, (float)(LUT_N - 1) - 1e-4f);
                    int i0 = (int)pos0; float f0 = pos0 - (float)i0; int idx0 = i0 * 4;
                    float4 u0 = mix(lut4[idx0], lut4[idx0 + 4], f0);
                    float4 u1 = mix(lut4[idx0 + 1], lut4[idx0 + 5], f0);
                    float mp0 = m0 + (u0.x - m0) * u0.y, hp0 = h0 + (u0.z - h0) * u0.w;
                    float np0 = n0 + (u1.x - n0) * u1.y, pp0 = pM0 + (u1.z - pM0) * u1.w;
                    float gNa0 = PYR_GNA * mp0 * mp0 * mp0 * hp0, gK0 = PYR_GK * np0 * np0 * np0 * np0, gM0 = PYR_GM * pp0;
                    float gtot0 = gNa0 + gK0 + gM0 + PYR_GLS + gG + gExc;
                    float Vinf0 = (gNa0 * PYR_ENA + (gK0 + gM0) * PYR_EK + PYR_GLS * PYR_EL + gG * E_GABA + gExc * E_EXC + Is) / gtot0;
                    float Vs_mid = Vinf0 + (Vs0 - Vinf0) * metal::fast::exp(-dt_h * gtot0);

                    float pos1 = clamp((Vs_mid - LUT_VMIN) * LUT_INV_DV, 0.0f, (float)(LUT_N - 1) - 1e-4f);
                    int i1 = (int)pos1; float f1 = pos1 - (float)i1; int idx1 = i1 * 4;
                    float4 w0 = mix(lut4[idx1], lut4[idx1 + 4], f1);
                    float4 w1 = mix(lut4[idx1 + 1], lut4[idx1 + 5], f1);
                    float dm_h = dbl(w0.y), dh_h = dbl(w0.w), dn_h = dbl(w1.y), dp_h = dbl(w1.w);
                    float m_mid = m0 + (w0.x - m0) * dm_h, h_mid = h0 + (w0.z - h0) * dh_h;
                    float n_mid = n0 + (w1.x - n0) * dn_h, p_mid = pM0 + (w1.z - pM0) * dp_h;
                    m = m0 + (w0.x - m0) * dbl(dm_h); h = h0 + (w0.z - h0) * dbl(dh_h);
                    n = n0 + (w1.x - n0) * dbl(dn_h); pM = pM0 + (w1.z - pM0) * dbl(dp_h);
                    float gNa1 = PYR_GNA * m_mid * m_mid * m_mid * h_mid, gK1 = PYR_GK * n_mid * n_mid * n_mid * n_mid, gM1 = PYR_GM * p_mid;
                    float gtot1 = gNa1 + gK1 + gM1 + PYR_GLS + gG + gExc;
                    float Vinf1 = (gNa1 * PYR_ENA + (gK1 + gM1) * PYR_EK + PYR_GLS * PYR_EL + gG * E_GABA + gExc * E_EXC + Is) / gtot1;
                    Vs = Vinf1 + (Vs0 - Vinf1) * metal::fast::exp(-dt * gtot1);
                    if (Vs0 < SPK_TH && Vs >= SPK_TH) {
                        atomic_fetch_add_explicit(&nCA1E[cur], 1, memory_order_relaxed);
                        if (in_ret) bin_ca1_spk++;
                        else if (in_teach) ca1_teach_spk++;
                    }
                } else if (isCA1PV) {
                    gAi *= dA;
                    float Vp = Vs;
                    pv_step_tpl<1>(lut4, Vs, h, n, I_bg_i, gAi, dt);
                    if (Vp < SPK_TH && Vs >= SPK_TH) atomic_fetch_add_explicit(&nCA1I[cur], 1, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                int n3e = atomic_load_explicit(&nCA3E[cur], memory_order_relaxed);
                int n3i = atomic_load_explicit(&nCA3I[cur], memory_order_relaxed);
                int n1e = atomic_load_explicit(&nCA1E[cur], memory_order_relaxed);
                int n1i = atomic_load_explicit(&nCA1I[cur], memory_order_relaxed);

                if (isCA3E && n3i > 0) gG += (float)n3i * w_ie_3;
                else if (isCA3PV && n3e > 0) gAi += (float)n3e * w_ei_3;
                else if (isCA1E) {
                    if (n1i > 0) gG += (float)n1i * w_ie_1;
                    // Deterministic ascending bitmask Schaffer collateral CA3 -> CA1 episodic retrieval!
                    if (in_ret && n3e > 0) {
                        float s_w = 0.0f;
                        for (int u = 0; u < 8; u++) {
                            uint bm = atomic_load_explicit(&tg_ca3_mask[cur][u], memory_order_relaxed);
                            while (bm != 0u) {
                                int bit = ctz(bm);
                                s_w += W_out[((u << 5) + bit) * 256 + ca1_id];
                                bm &= (bm - 1u);
                            }
                        }
                        if (s_w > 1e-5f) {
                            gA += s_w * g_scha_a;
                            gN += s_w * g_scha_n;
                        }
                    }
                } else if (isCA1PV && n1e > 0) {
                    gAi += (float)n1e * w_ei_1;
                }
                s_idx++;
            }

            if (isCA1E) {
                out_ca1_rates[(w * n_bins_w + b) * 256 + ca1_id] = (float)bin_ca1_spk * inv_bin_s;
            }
        }

        // End of trial: fast one-shot CA3 -> CA1 episodic BTSP/Hebbian encoding (ALWAYS ON in-story — even at eval!)
        if (isCA3E) tg_x_ca3[ca3_id] = x_tr;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (isCA1E && wid > 1 && ca1_teach_spk >= 2) {
            float g_mod = eat_gains[w];
            if (g_mod > 0.20f) {
                for (int j = 0; j < 256; j++) {
                    float xj = tg_x_ca3[j];
                    if (xj > 0.05f) {
                        int wi_idx = j * 256 + ca1_id;
                        float wv = W_out[wi_idx];
                        W_out[wi_idx] = clamp(wv + (eta_hip * g_mod) * xj * (w_cap - wv), 0.0f, w_cap);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    }

    if (isCA3E) {
        int o = ca3_id * 8;
        st_out[o+0] = Vs; st_out[o+1] = m; st_out[o+2] = h; st_out[o+3] = n;
        st_out[o+4] = pM; st_out[o+5] = gA; st_out[o+6] = gN; st_out[o+7] = gG;
    } else if (isCA3PV) {
        int o = 256 * 8 + ((int)tid - 256) * 4;
        st_out[o+0] = Vs; st_out[o+1] = h; st_out[o+2] = n; st_out[o+3] = gAi;
    } else if (isCA1E) {
        int o = (256 * 8 + 64 * 4) + ca1_id * 8;
        st_out[o+0] = Vs; st_out[o+1] = m; st_out[o+2] = h; st_out[o+3] = n;
        st_out[o+4] = pM; st_out[o+5] = gA; st_out[o+6] = gN; st_out[o+7] = gG;
    } else if (isCA1PV) {
        int o = (256 * 8 + 64 * 4) + 256 * 8 + ((int)tid - 576) * 4;
        st_out[o+0] = Vs; st_out[o+1] = h; st_out[o+2] = n; st_out[o+3] = gAi;
    }
"""


_HIPP_CA3_CA1_KERNEL = mx.fast.metal_kernel(
    name="hh_hipp_ca3_ca1_v1",
    input_names=["lut", "iprm", "fprm", "st_in", "W_in", "P_w1", "P_w2", "words", "pw1", "pw2", "ca3_sem_drv", "eat_gains",
                 "cprm", "c_cur", "c_p1", "c_p2"],
    output_names=["st_out", "W_out", "out_ca1_rates"],
    source=_HIPP_CA3_CA1_SOURCE,
    header=_STM_HEADER,
)


class HippocampalCA3CA1:
    """Continuous dt=0.10 ms Spiking Hippocampal CA3-CA1 One-Shot Episodic Retrieval (640 HH/PV)."""

    def __init__(self, vocab_size: int = 256, n_concept: int = 96, dt: float = 0.10, seed: int = 24):
        self.vocab_size = int(vocab_size)
        self.n_concept = int(n_concept)
        self.dt = float(dt)
        self.seed = int(seed)
        self.lut = mx.array(build_hh_lut(dt))

        # Fixed sparse random cortical context expansion into 256 CA3 key cells (zero backprop!)
        rng = np.random.default_rng(seed + 404)
        P1 = np.zeros((vocab_size, NE_HIP), dtype=np.float32)
        P2 = np.zeros((vocab_size, NE_HIP), dtype=np.float32)
        for w in range(2, vocab_size):
            P1[w, rng.choice(NE_HIP, size=6, replace=False)] = 1.0
            P2[w, rng.choice(NE_HIP, size=6, replace=False)] = 1.0
        # Sparse random projection from emergent ATL-96 concept state -> CA3 (generalizes beyond exact lexical match!)
        P_sem = np.zeros((n_concept, NE_HIP), dtype=np.float32)
        for c in range(n_concept):
            P_sem[c, rng.choice(NE_HIP, size=8, replace=False)] = 0.55
        self.P_w1 = mx.array(P1.reshape(-1))
        self.P_w2 = mx.array(P2.reshape(-1))
        self.P_sem_np = P_sem
        self.reset_state()

    def reset_state(self):
        Vs0, _, m0, h0, n0, pM0 = pyr_resting_state()
        Vpv0, hpv0, npv0 = pv_resting_state()
        st = np.zeros(2 * (NE_HIP * 8 + NI_HIP * 4), dtype=np.float32)
        for pop in range(2):
            base = pop * (NE_HIP * 8 + NI_HIP * 4)
            for i in range(NE_HIP):
                o = base + i * 8
                st[o+0] = Vs0; st[o+1] = m0; st[o+2] = h0; st[o+3] = n0; st[o+4] = pM0
            for j in range(NI_HIP):
                o = base + NE_HIP * 8 + j * 4
                st[o+0] = Vpv0; st[o+1] = hpv0; st[o+2] = npv0
        self.st = mx.array(st)
        self.W_scha = mx.zeros((NE_HIP * NE_HIP,), dtype=mx.float32)
        mx.eval(self.st, self.W_scha)

    def run_chunk(
        self,
        word_ids: np.ndarray,
        pw1_arr: np.ndarray,
        pw2_arr: np.ndarray,
        prev_atl_rates: np.ndarray,   # (W, n_concept) strictly causal PREVIOUS word's ATL-96 activity!
        eat_gains: np.ndarray,        # (W,) Striatal+L4 gating (modulates one-shot episodic encoding!)
        n_bins_w: int = 15,
        sync: bool = True,
        codes: tuple | None = None,
    ):
        """codes: optional (c_cur, c_p1, c_p2), each (W, 256) non-negative (Exp 49); the ID arrays are then flags."""
        W = len(word_ids)
        dt = self.dt
        if codes is None:
            code_mx = [mx.zeros((1,), dtype=mx.float32)] * 3
        else:
            assert len(codes) == 3 and self.vocab_size == NE_HIP
            code_mx = []
            for c in codes:
                c = np.ascontiguousarray(c, dtype=np.float32)
                assert c.shape == (W, NE_HIP) and (c >= 0).all()
                code_mx.append(mx.array(c.reshape(-1)))
        b_steps = int(round(10.0 / dt))
        ca3_sem = np.clip(prev_atl_rates @ self.P_sem_np, 0.0, 2.2).astype(np.float32)

        iprm = mx.array(np.array([W, b_steps, n_bins_w, 6, 8, 13], dtype=np.int32))
        fprm = mx.array(np.array([
            dt,
            np.exp(-dt / SYN_PARAMS.tau_AMPA),
            np.exp(-dt / 35.0),
            np.exp(-dt / SYN_PARAMS.tau_GABA),
            np.exp(-dt / 180.0),
            0.0055, 0.0240,  # CA3 E->PV, PV->E (sparse key assembly ~6-12 winners)
            0.0065, 0.0360,  # CA1 E->PV, PV->E (crisp retrieval winner!)
            0.40, 1.25, 0.14,
            0.85, 0.65,      # Schaffer AMPA / NMDA conductance scales (fires cleanly on 1-shot retrieval!)
            0.55, 0.28,      # Fast one-shot BTSP/Hebbian rate & cap
            np.exp(-0.15 / 22.0),  # 22s natural within-story decay
        ], dtype=np.float32))

        self.st, self.W_scha, ca1_mx = _HIPP_CA3_CA1_KERNEL(
            inputs=[
                self.lut, iprm, fprm, self.st, self.W_scha, self.P_w1, self.P_w2,
                mx.array(np.asarray(word_ids, dtype=np.int32)),
                mx.array(np.asarray(pw1_arr, dtype=np.int32)),
                mx.array(np.asarray(pw2_arr, dtype=np.int32)),
                mx.array(ca3_sem.reshape(-1)),
                mx.array(np.asarray(eat_gains, dtype=np.float32)),
                mx.array(np.array([0 if codes is None else NE_HIP], dtype=np.int32)), *code_mx,
            ],
            grid=(TG_HIP, 1, 1), threadgroup=(TG_HIP, 1, 1),
            template=[("TG", TG_HIP)],
            output_shapes=[self.st.shape, self.W_scha.shape, (W * n_bins_w, NE_HIP)],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
        )
        if not sync:
            return ca1_mx
        mx.eval(self.st, self.W_scha, ca1_mx)
        return np.array(ca1_mx, dtype=np.float32)
