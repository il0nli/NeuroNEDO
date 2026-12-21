"""Phase 3 (Exp 19): Emergent Paradigmatic ATL Semantic Hub (64 HH Pyramidal + 16 PV + 64 Persistent Semantic WM).

Biophysically faithful continuous dt = 0.10 ms 2-compartment Hodgkin-Huxley (HH) + Wang-Buzsaki PV
cortical semantic association hub implementing all four paradigmatic binding mechanisms with
collapse-proof competitive cortical expansion (Mushroom-Body / ATL Random-Context Expansion + PV WTA):

  1. Dendritic Separation (#3):
     - Apical dendrite (bins 0..7, 0-80 ms): receives fixed sparse cortical fibers from the strictly
       causal flanking context of the just-completed center word p1 = w_{t-1}:
         LEFT context (p2 = w_{t-2}) + RIGHT context (w_t) + Persistent Anterior Story Context (cols 8..15).
       Explicit Wang-Buzsaki PV lateral inhibition + gentle intrinsic homeostasis select a crisp sparse
       set (~6-10 / 64) of winning ATL context neurons y_ctx_k (impossible to collapse to rank-1!).
     - Basal dendrite (bins 8..12, 80-130 ms): receives current word w_t via learned W_sens[w_t, k],
       recalling w_t's emergent paradigmatic concept assembly cleanly for downstream PFC-SemWM-64.
  2. Convergent Representational Overlap (#2):
     - Local baseline-subtracted excess Hebbian plasticity binds center word p1's basal synapses
       W_sens[p1, k] to neurons whose context firing exceeds baseline (p_sens[p1, k] - 1.05 * rho_k),
       under a conserved per-word axonal budget (Royer & Pare 2003 heterosynaptic scaling).
     - Co-substituting words ("lily"/"mia"/"lucy"/"girl", "timmy"/"sam"/"tom"/"max"/"boy",
       "dog"/"cat"/"bird", "park"/"store"/"home") automatically acquire overlapping basal assemblies!
  3. Predictive Co-Activation (#1) & Hippocampal Sharp-Wave Ripple Replay (#4):
     - Between training chunks, habituation-weighted Area 3 substitution pairs (A = pred(t), B = obs(t))
       are replayed in compressed 30 ms ripples (15 ms A -> 15 ms B), further tightening paradigmatic
       overlap for rare words!
  4. Persistent Semantic Working Memory (PFC-SemWM-64):
     - 64 HH+I_CAN E + 16 PV neurons receive habituation-gated 1-to-1 excitation from ATL-64's basal
       concept readout (bins 8..12), latching salient emergent story concepts ("FEMALE-AGENT",
       "MALE-AGENT", "ANIMAL", "PLACE") across the story and clearing cleanly at <eos>.
"""

import numpy as np
import mlx.core as mx

from .neurons import SYN_PARAMS, build_hh_lut, pyr_resting_state, pv_resting_state
from .cortex import _STM_HEADER

NE_ATL = 64
NI_ATL = 16
TG_ATL = 96
MAX_ANT_ATL = 16


_ATL_STEP_SOURCE = """
    const uint tid = thread_position_in_threadgroup.x;
    const device float4* lut4 = (const device float4*)lut;
    const bool isE  = tid < (uint)NE;
    const bool isPV = (tid >= (uint)NE && tid < (uint)(NE + NI));

    threadgroup atomic_int nE_at[4];
    threadgroup atomic_int nI_at[4];
    threadgroup float tg_wbuf[NE];
    threadgroup float tg_wscale;

    // iprm: 0:W, 1:b_steps, 2:n_bins_w, 3:pre_bins, 4:teach_end, 5:vocab, 6:n_ant_ch, 7:do_learn
    const int W          = iprm[0];
    const int b_steps    = iprm[1];
    const int n_bins_w   = iprm[2];
    const int pre_bins   = iprm[3];
    const int teach_end  = iprm[4];
    const int vocab      = iprm[5];
    const int n_ant_ch   = iprm[6];
    const int do_learn   = iprm[7];

    // fprm:
    // 0:dt 1:dA 2:dN_bas 3:dN_api 4:dG 5:w_ei 6:w_ie 7:I_bg_e 8:I_bg_i
    // 9:g_sd_bas 10:g_sd_api 11:ampa_g 12:nmda_g 13:eta_sens 14:w_budget 15:w_cap_sens
    // 16:eta_homeo 17:tgt_hz 18:base_mult 19:sens_boost 20:ctx_boost
    const float dt         = fprm[0];
    const float dA         = fprm[1];
    const float dN_bas     = fprm[2];
    const float dN_api     = fprm[3];
    const float dG         = fprm[4];
    const float w_ei       = fprm[5];
    const float w_ie       = fprm[6];
    const float I_bg_e     = fprm[7];
    const float I_bg_i     = fprm[8];
    const float g_sd_bas   = fprm[9];
    const float g_sd_api   = fprm[10];
    const float ampa_g     = fprm[11];
    const float nmda_g     = fprm[12];
    const float eta_sens   = fprm[13];
    const float w_budget   = fprm[14];
    const float w_cap_sens = fprm[15];
    const float eta_homeo  = fprm[16];
    const float tgt_hz     = fprm[17];
    const float base_mult  = fprm[18];
    const float sens_boost = fprm[19];
    const float ctx_boost  = fprm[20];

    if (do_learn == 1) {
        int n_s = vocab * NE;
        for (int i = (int)tid; i < n_s; i += TG) {
            W_sens_out[i] = W_sens_in[i];
            p_sens_out[i] = p_sens_in[i];
        }
    }

    // E state (16 floats/E):
    // 0:Vs 1:m 2:h 3:n 4:pM 5:Vd_bas 6:gA_bas 7:gN_bas 8:Vd_api 9:gA_api 10:gN_api
    // 11:gG 12:i_exc 13:r_avg 14:rho_ctx 15:I_jit
    const int E_SLEN = 16;
    float Vs = -65.0f, m = 0.0f, h = 0.0f, n = 0.0f, pM = 0.0f;
    float Vd_b = -65.0f, gA_b = 0.0f, gN_b = 0.0f;
    float Vd_a = -65.0f, gA_a = 0.0f, gN_a = 0.0f;
    float gG = 0.0f, i_exc = 0.0f, r_avg = 4.0f, rho_ctx = 0.10f, I_jit = 0.0f;
    float gAi = 0.0f;

    if (isE) {
        int o = (int)tid * E_SLEN;
        Vs = st_in[o+0]; m = st_in[o+1]; h = st_in[o+2]; n = st_in[o+3]; pM = st_in[o+4];
        Vd_b = st_in[o+5]; gA_b = st_in[o+6]; gN_b = st_in[o+7];
        Vd_a = st_in[o+8]; gA_a = st_in[o+9]; gN_a = st_in[o+10];
        gG = st_in[o+11]; i_exc = st_in[o+12]; r_avg = st_in[o+13]; rho_ctx = st_in[o+14]; I_jit = st_in[o+15];
    } else if (isPV) {
        int o = NE * E_SLEN + ((int)tid - NE) * 4;
        Vs = st_in[o+0]; h = st_in[o+1]; n = st_in[o+2]; gAi = st_in[o+3];
    }
    if (tid == 0) {
        atomic_store_explicit(&nE_at[0], 0, memory_order_relaxed);
        atomic_store_explicit(&nI_at[0], 0, memory_order_relaxed);
        atomic_store_explicit(&nE_at[1], 0, memory_order_relaxed);
        atomic_store_explicit(&nI_at[1], 0, memory_order_relaxed);
        atomic_store_explicit(&nE_at[2], 0, memory_order_relaxed);
        atomic_store_explicit(&nI_at[2], 0, memory_order_relaxed);
        atomic_store_explicit(&nE_at[3], 0, memory_order_relaxed);
        atomic_store_explicit(&nI_at[3], 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

    const float dt_h = 0.5f * dt;
    const float g_sd_tot = g_sd_bas + g_sd_api;
    const float dur_pre_s = (float)pre_bins * (float)b_steps * dt * 0.001f;
    int s_idx = 0;

    for (int w = 0; w < W; w++) {
        int wid = words[w];
        int p1  = pw1[w];
        int p2  = pw2[w];
        int pre_spk = 0;
        int post_spk = 0;

        // Phase 1 (bins 0..5, apical): strictly causal flanking context of center word p1 = w_{t-1}:
        //   LEFT context (p2 = w_{t-2}) + RIGHT context (wid = w_t) + Persistent Anterior Story Context!
        // Note: during eval (do_learn == 0), only basal readout (bins 8..12) drives PFC-SemWM-64!
        float ctx_drv = 0.0f;
        if (isE && do_learn == 1 && p1 > 1) {
            if (p2 > 1)  ctx_drv += P_left[p2 * NE + (int)tid];
            if (wid > 1) ctx_drv += P_right[wid * NE + (int)tid];
            int ant_n = ant_cnt[w];
            for (int ai = 0; ai < ant_n; ai++) {
                int ach = ant_ch[w * MAX_ANT + ai];
                float aval = ant_val[w * MAX_ANT + ai];
                ctx_drv = fma(P_ant[ach * NE + (int)tid], aval, ctx_drv);
            }
            ctx_drv *= ctx_boost;
        }
        // Phase 2 (bins 8..12, basal): current word wid recalls its learned paradigmatic concept assembly!
        float sens_drv = 0.0f;
        if (isE && wid > 1) {
            float ws = (do_learn == 1) ? W_sens_out[wid * NE + (int)tid] : W_sens_in[wid * NE + (int)tid];
            sens_drv = ws * sens_boost;
        }

        for (int b = 0; b < n_bins_w; b++) {
            bool is_pre  = (b < pre_bins);
            bool is_post = (b >= pre_bins && b < teach_end);
            int bin_spk = 0;

            if (isE) {
                if (b < 5 && ctx_drv > 1e-5f) {
                    gA_a += ctx_drv * ampa_g;
                    gN_a += ctx_drv * nmda_g;
                }
                if (b == pre_bins) {
                    // Clean apical reset between Phase 1 (p1 context binding) and Phase 2 (wid basal recall)
                    gA_a *= 0.10f; gN_a *= 0.10f;
                }
                if (is_post && sens_drv > 1e-5f) {
                    gA_b += sens_drv * ampa_g;
                    gN_b += sens_drv * nmda_g;
                }
            }

            for (int kb = 0; kb < b_steps; kb++) {
                int cur = s_idx & 3;
                int clr = (s_idx + 2) & 3;  // never the slot slower threads may still be reading
                if (tid == 0) {
                    atomic_store_explicit(&nE_at[clr], 0, memory_order_relaxed);
                    atomic_store_explicit(&nI_at[clr], 0, memory_order_relaxed);
                }

                if (isE) {
                    gG *= dG;
                    // Apply homeostatic i_exc during apical context competition (Phase 1) so all 64 context cells participate
                    float Is = I_bg_e + I_jit + (is_pre ? i_exc : 0.0f);
                    float Vs0 = Vs, m0 = m, h0 = h, n0 = n, pM0 = pM;

                    float pos0 = clamp((Vs0 - LUT_VMIN) * LUT_INV_DV, 0.0f, (float)(LUT_N - 1) - 1e-4f);
                    int i0 = (int)pos0; float f0 = pos0 - (float)i0; int idx0 = i0 * 4;
                    float4 u0 = mix(lut4[idx0], lut4[idx0 + 4], f0);
                    float4 u1 = mix(lut4[idx0 + 1], lut4[idx0 + 5], f0);
                    float mp0 = m0 + (u0.x - m0) * u0.y;
                    float hp0 = h0 + (u0.z - h0) * u0.w;
                    float np0 = n0 + (u1.x - n0) * u1.y;
                    float pp0 = pM0 + (u1.z - pM0) * u1.w;
                    float gNa0 = PYR_GNA * mp0 * mp0 * mp0 * hp0;
                    float gK0  = PYR_GK * np0 * np0 * np0 * np0;
                    float gM0  = PYR_GM * pp0;
                    float gtot0 = gNa0 + gK0 + gM0 + PYR_GLS + gG + g_sd_tot;
                    float Vinf0 = (gNa0 * PYR_ENA + (gK0 + gM0) * PYR_EK + PYR_GLS * PYR_EL + gG * E_GABA
                                   + g_sd_bas * Vd_b + g_sd_api * Vd_a + Is) / gtot0;
                    float Vs_mid = Vinf0 + (Vs0 - Vinf0) * metal::fast::exp(-dt_h * gtot0);

                    gA_b *= dA; gN_b *= dN_bas;
                    float gNb = (gN_b > 1e-6f) ? (gN_b * lut_b_nmda(lut4, Vd_b)) : 0.0f;
                    float gtb = PYR_GLD + g_sd_bas + gA_b + gNb;
                    float Vib = (PYR_GLD * PYR_EL + g_sd_bas * Vs_mid + (gA_b + gNb) * E_EXC) / gtb;
                    float Vd_b1 = Vib + (Vd_b - Vib) * metal::fast::exp(-dt * gtb);

                    gA_a *= dA; gN_a *= dN_api;
                    float gNa_d = (gN_a > 1e-6f) ? (gN_a * lut_b_nmda(lut4, Vd_a)) : 0.0f;
                    float gta = PYR_GLD + g_sd_api + gA_a + gNa_d;
                    float Via = (PYR_GLD * PYR_EL + g_sd_api * Vs_mid + (gA_a + gNa_d) * E_EXC) / gta;
                    float Vd_a1 = Via + (Vd_a - Via) * metal::fast::exp(-dt * gta);

                    float Vd_bm = 0.5f * (Vd_b + Vd_b1);
                    float Vd_am = 0.5f * (Vd_a + Vd_a1);
                    Vd_b = Vd_b1;
                    Vd_a = Vd_a1;

                    float pos1 = clamp((Vs_mid - LUT_VMIN) * LUT_INV_DV, 0.0f, (float)(LUT_N - 1) - 1e-4f);
                    int i1 = (int)pos1; float f1 = pos1 - (float)i1; int idx1 = i1 * 4;
                    float4 w0 = mix(lut4[idx1], lut4[idx1 + 4], f1);
                    float4 w1 = mix(lut4[idx1 + 1], lut4[idx1 + 5], f1);
                    float dm_h = dbl(w0.y), dh_h = dbl(w0.w), dn_h = dbl(w1.y), dp_h = dbl(w1.w);
                    float m_mid = m0 + (w0.x - m0) * dm_h;
                    float h_mid = h0 + (w0.z - h0) * dh_h;
                    float n_mid = n0 + (w1.x - n0) * dn_h;
                    float p_mid = pM0 + (w1.z - pM0) * dp_h;
                    m  = m0 + (w0.x - m0) * dbl(dm_h);
                    h  = h0 + (w0.z - h0) * dbl(dh_h);
                    n  = n0 + (w1.x - n0) * dbl(dn_h);
                    pM = pM0 + (w1.z - pM0) * dbl(dp_h);

                    float gNa1 = PYR_GNA * m_mid * m_mid * m_mid * h_mid;
                    float gK1  = PYR_GK * n_mid * n_mid * n_mid * n_mid;
                    float gM1  = PYR_GM * p_mid;
                    float gtot1 = gNa1 + gK1 + gM1 + PYR_GLS + gG + g_sd_tot;
                    float Vinf1 = (gNa1 * PYR_ENA + (gK1 + gM1) * PYR_EK + PYR_GLS * PYR_EL + gG * E_GABA
                                   + g_sd_bas * Vd_bm + g_sd_api * Vd_am + Is) / gtot1;
                    Vs = Vinf1 + (Vs0 - Vinf1) * metal::fast::exp(-dt * gtot1);

                    if (Vs0 < SPK_TH && Vs >= SPK_TH) {
                        atomic_fetch_add_explicit(&nE_at[cur], 1, memory_order_relaxed);
                        bin_spk++;
                        if (is_pre) pre_spk++;
                        else if (is_post) post_spk++;
                    }
                } else if (isPV) {
                    gAi *= dA;
                    float Vp = Vs;
                    pv_step_tpl<1>(lut4, Vs, h, n, I_bg_i, gAi, dt);
                    if (Vp < SPK_TH && Vs >= SPK_TH) {
                        atomic_fetch_add_explicit(&nI_at[cur], 1, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                int nEs = atomic_load_explicit(&nE_at[cur], memory_order_relaxed);
                int nIs = atomic_load_explicit(&nI_at[cur], memory_order_relaxed);
                if (isE && nIs > 0) gG += (float)nIs * w_ie;
                else if (isPV && nEs > 0) gAi += (float)nEs * w_ei;
                s_idx++;
            }

            if (isE) {
                float bin_hz = (float)bin_spk / ((float)b_steps * dt * 0.001f);
                out_rates[(w * n_bins_w + b) * NE + (int)tid] = bin_hz;
            }
        }

        // Local excess Hebbian binding of center word p1 = w_{t-1} to its flanking context response y_ctx!
        if (do_learn == 1 && p1 > 1) {
            float ws_new = 0.0f;
            if (isE) {
                float y_ctx = min(1.0f, (float)pre_spk * 0.35f);
                float rho_pre = rho_ctx;
                rho_ctx += 0.0015f * (y_ctx - rho_ctx);

                int off_p = p1 * NE + (int)tid;
                float pc = p_sens_out[off_p];
                pc = clamp(pc + eta_sens * (y_ctx - pc), 0.0f, 1.0f);
                p_sens_out[off_p] = pc;

                // Baseline-subtracted excess context preference (zeroes out generic ubiquitous contexts!)
                float excess = max(0.0f, pc - base_mult * rho_pre);
                ws_new = excess;
                tg_wbuf[tid] = ws_new;

                // Gentle homeostasis keeps all 64 context neurons actively participating in Phase 1
                float pre_hz = (float)pre_spk / dur_pre_s;
                r_avg += 0.015f * (pre_hz - r_avg);
                i_exc = clamp(i_exc + eta_homeo * (tgt_hz - r_avg), -0.80f, 0.80f);
            }
            // Conserved per-word axonal budget (w_budget) so EVERY content word fires crisply in Phase 2!
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                float tot = 0.0f;
                for (int k = 0; k < NE; k++) tot += tg_wbuf[k];
                tg_wscale = (tot > 1e-4f) ? (w_budget / tot) : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (isE && tg_wscale > 0.0f) {
                W_sens_out[p1 * NE + (int)tid] = clamp(ws_new * tg_wscale, 0.0f, w_cap_sens);
            }
        }
    }

    if (isE) {
        int o = (int)tid * E_SLEN;
        st_out[o+0] = Vs; st_out[o+1] = m; st_out[o+2] = h; st_out[o+3] = n; st_out[o+4] = pM;
        st_out[o+5] = Vd_b; st_out[o+6] = gA_b; st_out[o+7] = gN_b;
        st_out[o+8] = Vd_a; st_out[o+9] = gA_a; st_out[o+10] = gN_a;
        st_out[o+11] = gG; st_out[o+12] = i_exc; st_out[o+13] = r_avg; st_out[o+14] = rho_ctx; st_out[o+15] = I_jit;
    } else if (isPV) {
        int o = NE * E_SLEN + ((int)tid - NE) * 4;
        st_out[o+0] = Vs; st_out[o+1] = h; st_out[o+2] = n; st_out[o+3] = gAi;
    }
"""


_ATL_RIPPLE_SOURCE = """
    // Mechanisms #1 & #4: Compressed 30 ms Hippocampal Sharp-Wave Ripple Replay of Area 3 pred<->obs pairs!
    const uint tid = thread_position_in_threadgroup.x;
    const device float4* lut4 = (const device float4*)lut;
    const bool isE  = tid < (uint)NE;
    const bool isPV = (tid >= (uint)NE && tid < (uint)(NE + NI));

    threadgroup atomic_int nE_at[4];
    threadgroup atomic_int nI_at[4];
    threadgroup float tg_wbuf[NE];
    threadgroup float tg_wscale;

    const int n_pairs = iprm[0];
    const int steps_a = iprm[1];
    const int steps_b = iprm[2];
    const int vocab   = iprm[3];

    const float dt         = fprm[0];
    const float dA         = fprm[1];
    const float dN         = fprm[2];
    const float dG         = fprm[3];
    const float w_ei       = fprm[4];
    const float w_ie       = fprm[5];
    const float I_bg_e     = fprm[6];
    const float I_bg_i     = fprm[7];
    const float g_sd_bas   = fprm[8];
    const float ampa_g     = fprm[9];
    const float nmda_g     = fprm[10];
    const float eta_rip    = fprm[11];
    const float w_budget   = fprm[12];
    const float w_cap_sens = fprm[13];
    const float sens_boost = fprm[14];
    const float base_mult  = fprm[15];

    int n_s = vocab * NE;
    for (int i = (int)tid; i < n_s; i += TG) {
        W_sens_out[i] = W_sens_in[i];
        p_sens_out[i] = p_sens_in[i];
    }
    if (tid == 0) {
        atomic_store_explicit(&nE_at[0], 0, memory_order_relaxed);
        atomic_store_explicit(&nI_at[0], 0, memory_order_relaxed);
        atomic_store_explicit(&nE_at[1], 0, memory_order_relaxed);
        atomic_store_explicit(&nI_at[1], 0, memory_order_relaxed);
        atomic_store_explicit(&nE_at[2], 0, memory_order_relaxed);
        atomic_store_explicit(&nI_at[2], 0, memory_order_relaxed);
        atomic_store_explicit(&nE_at[3], 0, memory_order_relaxed);
        atomic_store_explicit(&nI_at[3], 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

    const int E_SLEN = 16;
    float rho_ctx = isE ? st_in[(int)tid * E_SLEN + 14] : 0.10f;
    float I_jit   = isE ? st_in[(int)tid * E_SLEN + 15] : 0.0f;
    const float dt_h = 0.5f * dt;
    int s_idx = 0;

    for (int p = 0; p < n_pairs; p++) {
        int wA = pair_a[p];
        int wB = pair_b[p];
        float pw_g = pair_w[p];
        if (wA <= 1 || wB <= 1 || wA == wB || pw_g < 1e-4f) continue;

        float Vs = -65.0f, m = 0.015f, h = 0.99f, n = 0.03f, pM = 0.005f;
        float Vd = -65.0f, gA = 0.0f, gN = 0.0f, gG = 0.0f, gAi = 0.0f;
        if (isPV) { Vs = -64.0f; h = 0.78f; n = 0.09f; }

        int spkA = 0, spkB = 0;
        float drvA = isE ? (W_sens_out[wA * NE + (int)tid] * sens_boost) : 0.0f;
        float drvB = isE ? (W_sens_out[wB * NE + (int)tid] * sens_boost) : 0.0f;

        for (int phase = 0; phase < 2; phase++) {
            int n_st = (phase == 0) ? steps_a : steps_b;
            float drv = (phase == 0) ? drvA : drvB;
            for (int k = 0; k < n_st; k++) {
                int cur = s_idx & 3;
                int clr = (s_idx + 2) & 3;  // never the slot slower threads may still be reading
                if (tid == 0) {
                    atomic_store_explicit(&nE_at[clr], 0, memory_order_relaxed);
                    atomic_store_explicit(&nI_at[clr], 0, memory_order_relaxed);
                }
                if (isE && (k % 50 == 0) && drv > 1e-5f) {
                    gA += drv * ampa_g;
                    gN += drv * nmda_g;
                }
                if (isE) {
                    gG *= dG;
                    float Is = I_bg_e + I_jit;
                    float Vs0 = Vs, m0 = m, h0 = h, n0 = n, pM0 = pM;
                    float pos0 = clamp((Vs0 - LUT_VMIN) * LUT_INV_DV, 0.0f, (float)(LUT_N - 1) - 1e-4f);
                    int i0 = (int)pos0; float f0 = pos0 - (float)i0; int idx0 = i0 * 4;
                    float4 u0 = mix(lut4[idx0], lut4[idx0 + 4], f0);
                    float4 u1 = mix(lut4[idx0 + 1], lut4[idx0 + 5], f0);
                    float mp0 = m0 + (u0.x - m0) * u0.y;
                    float hp0 = h0 + (u0.z - h0) * u0.w;
                    float np0 = n0 + (u1.x - n0) * u1.y;
                    float pp0 = pM0 + (u1.z - pM0) * u1.w;
                    float gNa0 = PYR_GNA * mp0 * mp0 * mp0 * hp0;
                    float gK0  = PYR_GK * np0 * np0 * np0 * np0;
                    float gM0  = PYR_GM * pp0;
                    float gtot0 = gNa0 + gK0 + gM0 + PYR_GLS + gG + g_sd_bas;
                    float Vinf0 = (gNa0 * PYR_ENA + (gK0 + gM0) * PYR_EK + PYR_GLS * PYR_EL + gG * E_GABA + g_sd_bas * Vd + Is) / gtot0;
                    float Vs_mid = Vinf0 + (Vs0 - Vinf0) * metal::fast::exp(-dt_h * gtot0);

                    gA *= dA; gN *= dN;
                    float gNb = (gN > 1e-6f) ? (gN * lut_b_nmda(lut4, Vd)) : 0.0f;
                    float gtd = PYR_GLD + g_sd_bas + gA + gNb;
                    float Vid = (PYR_GLD * PYR_EL + g_sd_bas * Vs_mid + (gA + gNb) * E_EXC) / gtd;
                    float Vd1 = Vid + (Vd - Vid) * metal::fast::exp(-dt * gtd);
                    float Vdm = 0.5f * (Vd + Vd1);
                    Vd = Vd1;

                    float pos1 = clamp((Vs_mid - LUT_VMIN) * LUT_INV_DV, 0.0f, (float)(LUT_N - 1) - 1e-4f);
                    int i1 = (int)pos1; float f1 = pos1 - (float)i1; int idx1 = i1 * 4;
                    float4 w0 = mix(lut4[idx1], lut4[idx1 + 4], f1);
                    float4 w1 = mix(lut4[idx1 + 1], lut4[idx1 + 5], f1);
                    float dm_h = dbl(w0.y), dh_h = dbl(w0.w), dn_h = dbl(w1.y), dp_h = dbl(w1.w);
                    float m_mid = m0 + (w0.x - m0) * dm_h;
                    float h_mid = h0 + (w0.z - h0) * dh_h;
                    float n_mid = n0 + (w1.x - n0) * dn_h;
                    float p_mid = pM0 + (w1.z - pM0) * dp_h;
                    m  = m0 + (w0.x - m0) * dbl(dm_h);
                    h  = h0 + (w0.z - h0) * dbl(dh_h);
                    n  = n0 + (w1.x - n0) * dbl(dn_h);
                    pM = pM0 + (w1.z - pM0) * dbl(dp_h);
                    float gNa1 = PYR_GNA * m_mid * m_mid * m_mid * h_mid;
                    float gK1  = PYR_GK * n_mid * n_mid * n_mid * n_mid;
                    float gM1  = PYR_GM * p_mid;
                    float gtot1 = gNa1 + gK1 + gM1 + PYR_GLS + gG + g_sd_bas;
                    float Vinf1 = (gNa1 * PYR_ENA + (gK1 + gM1) * PYR_EK + PYR_GLS * PYR_EL + gG * E_GABA + g_sd_bas * Vdm + Is) / gtot1;
                    Vs = Vinf1 + (Vs0 - Vinf1) * metal::fast::exp(-dt * gtot1);
                    if (Vs0 < SPK_TH && Vs >= SPK_TH) {
                        atomic_fetch_add_explicit(&nE_at[cur], 1, memory_order_relaxed);
                        if (phase == 0) spkA++; else spkB++;
                    }
                } else if (isPV) {
                    gAi *= dA;
                    float Vp = Vs;
                    pv_step_tpl<1>(lut4, Vs, h, n, I_bg_i, gAi, dt);
                    if (Vp < SPK_TH && Vs >= SPK_TH) {
                        atomic_fetch_add_explicit(&nI_at[cur], 1, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                int nEs = atomic_load_explicit(&nE_at[cur], memory_order_relaxed);
                int nIs = atomic_load_explicit(&nI_at[cur], memory_order_relaxed);
                if (isE && nIs > 0) gG += (float)nIs * w_ie;
                else if (isPV && nEs > 0) gAi += (float)nEs * w_ei;
                s_idx++;
            }
        }
        // Pull B's trace toward A's fired assembly (and vice versa) under conserved axonal budget!
        float wb_new = 0.0f, wa_new = 0.0f;
        if (isE) {
            float yA = min(1.0f, (float)spkA * 0.5f);
            float yB = min(1.0f, (float)spkB * 0.5f);
            float er = eta_rip * pw_g;
            float pb = clamp(p_sens_out[wB * NE + (int)tid] + er * (yA - p_sens_out[wB * NE + (int)tid]), 0.0f, 1.0f);
            p_sens_out[wB * NE + (int)tid] = pb;
            wb_new = max(0.0f, pb - base_mult * rho_ctx);
            float pa = clamp(p_sens_out[wA * NE + (int)tid] + 0.5f * er * (yB - p_sens_out[wA * NE + (int)tid]), 0.0f, 1.0f);
            p_sens_out[wA * NE + (int)tid] = pa;
            wa_new = max(0.0f, pa - base_mult * rho_ctx);
            tg_wbuf[tid] = wb_new;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float tot = 0.0f;
            for (int k = 0; k < NE; k++) tot += tg_wbuf[k];
            tg_wscale = (tot > 1e-4f) ? (w_budget / tot) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (isE && tg_wscale > 0.0f) W_sens_out[wB * NE + (int)tid] = clamp(wb_new * tg_wscale, 0.0f, w_cap_sens);
        if (isE) tg_wbuf[tid] = wa_new;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float tot = 0.0f;
            for (int k = 0; k < NE; k++) tot += tg_wbuf[k];
            tg_wscale = (tot > 1e-4f) ? (w_budget / tot) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (isE && tg_wscale > 0.0f) W_sens_out[wA * NE + (int)tid] = clamp(wa_new * tg_wscale, 0.0f, w_cap_sens);
    }
"""


_PFC_SEMWM_SOURCE = """
    const uint tid = thread_position_in_threadgroup.x;
    const device float4* lut4 = (const device float4*)lut;
    const bool isE  = tid < (uint)NE;
    const bool isPV = (tid >= (uint)NE && tid < (uint)(NE + NI));

    threadgroup atomic_int nE_at[4];
    threadgroup atomic_int nI_at[4];

    const int W        = iprm[0];
    const int b_steps  = iprm[1];
    const int n_bins_w = iprm[2];
    const int pre_bins = iprm[3];
    const int teach_end = iprm[4];

    const float dt        = fprm[0];
    const float dN        = fprm[1];
    const float dG        = fprm[2];
    const float dA        = fprm[3];
    const float w_ei      = fprm[4];
    const float w_ie      = fprm[5];
    const float I_bg_e    = fprm[6];
    const float I_bg_i    = fprm[7];
    const float g_can_max = fprm[8];
    const float c_jump    = fprm[9];
    const float d_can     = fprm[10];
    const float drv_gain  = fprm[11];

    const int E_SLEN = 12;
    float Vs = -65.0f, Vd = -65.0f, m = 0.0f, h = 0.0f, n = 0.0f, pM = 0.0f;
    float gn = 0.0f, gg = 0.0f, c_can = 0.0f, g_bnd = 0.0f, b_mod = 0.0f, I_jit = 0.0f, ga = 0.0f;

    if (isE) {
        int o = (int)tid * E_SLEN;
        Vs = st_in[o+0]; Vd = st_in[o+1]; m = st_in[o+2]; h = st_in[o+3]; n = st_in[o+4]; pM = st_in[o+5];
        gn = st_in[o+6]; gg = st_in[o+7]; c_can = st_in[o+8]; g_bnd = st_in[o+9]; b_mod = st_in[o+10]; I_jit = st_in[o+11];
    } else if (isPV) {
        int o = NE * E_SLEN + ((int)tid - NE) * 4;
        Vs = st_in[o+0]; h = st_in[o+1]; n = st_in[o+2]; ga = st_in[o+3];
    }
    if (tid == 0) {
        atomic_store_explicit(&nE_at[0], 0, memory_order_relaxed);
        atomic_store_explicit(&nI_at[0], 0, memory_order_relaxed);
        atomic_store_explicit(&nE_at[1], 0, memory_order_relaxed);
        atomic_store_explicit(&nI_at[1], 0, memory_order_relaxed);
        atomic_store_explicit(&nE_at[2], 0, memory_order_relaxed);
        atomic_store_explicit(&nI_at[2], 0, memory_order_relaxed);
        atomic_store_explicit(&nE_at[3], 0, memory_order_relaxed);
        atomic_store_explicit(&nI_at[3], 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float d_gbnd = metal::fast::exp(-dt / 30.0f);
    const float d_bmod = metal::fast::exp(-dt / 300.0f);
    const float r_bmod = dt / 15.0f;
    int s_idx = 0;

    for (int w = 0; w < W; w++) {
        bool is_eos = (words[w] == 1);
        float wg = word_gain[w];
        for (int b = 0; b < n_bins_w; b++) {
            bool is_post = (b >= pre_bins && b < teach_end);
            float atl_hz = isE ? atl_rates[(w * n_bins_w + b) * NE + (int)tid] : 0.0f;
            float I_in = (isE && is_post && !is_eos) ? (min(1.5f, atl_hz / 45.0f) * wg * drv_gain) : 0.0f;
            int bspk = 0;
            for (int kb = 0; kb < b_steps; kb++) {
                int cur = s_idx & 3;
                int clr = (s_idx + 2) & 3;  // never the slot slower threads may still be reading
                if (tid == 0) {
                    atomic_store_explicit(&nE_at[clr], 0, memory_order_relaxed);
                    atomic_store_explicit(&nI_at[clr], 0, memory_order_relaxed);
                }
                if (isE) {
                    gn *= dN; gg *= dG;
                    g_bnd *= d_gbnd; b_mod *= d_bmod;
                    if (is_eos && is_post) {
                        g_bnd = min(0.25f, g_bnd + 0.006f);
                        b_mod = min(1.0f, b_mod + r_bmod * (1.0f - b_mod));
                    }
                    float d_eff = (b_mod > 1e-4f) ? (d_can * metal::fast::exp(-dt * (b_mod / 14.0f))) : d_can;
                    c_can *= d_eff;
                    float c2 = c_can * c_can;
                    float gcan_eff = g_can_max * (c2 / (c2 + K_CAN * K_CAN));
                    float Vp = Vs;
                    pyr_step_mid_can(lut4, Vs, Vd, m, h, n, pM, I_bg_e + I_jit + I_in, 0.0f, 0.0f, gn, gg + g_bnd, gcan_eff, dt);
                    if (Vp < SPK_TH && Vs >= SPK_TH) {
                        atomic_fetch_add_explicit(&nE_at[cur], 1, memory_order_relaxed);
                        c_can = min(4.0f, c_can + c_jump);
                        bspk++;
                    }
                } else if (isPV) {
                    ga *= dA;
                    float Vp = Vs;
                    pv_step_tpl<1>(lut4, Vs, h, n, I_bg_i, ga, dt);
                    if (Vp < SPK_TH && Vs >= SPK_TH) {
                        atomic_fetch_add_explicit(&nI_at[cur], 1, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                int nEs = atomic_load_explicit(&nE_at[cur], memory_order_relaxed);
                int nIs = atomic_load_explicit(&nI_at[cur], memory_order_relaxed);
                if (isE && nIs > 0) gg += (float)nIs * w_ie;
                else if (isPV && nEs > 0) ga += (float)nEs * w_ei;
                s_idx++;
            }
            if (isE) {
                out_wm_rates[(w * n_bins_w + b) * NE + (int)tid] = (float)bspk / ((float)b_steps * dt * 0.001f);
            }
        }
    }

    if (isE) {
        int o = (int)tid * E_SLEN;
        st_out[o+0] = Vs; st_out[o+1] = Vd; st_out[o+2] = m; st_out[o+3] = h; st_out[o+4] = n; st_out[o+5] = pM;
        st_out[o+6] = gn; st_out[o+7] = gg; st_out[o+8] = c_can; st_out[o+9] = g_bnd; st_out[o+10] = b_mod; st_out[o+11] = I_jit;
    } else if (isPV) {
        int o = NE * E_SLEN + ((int)tid - NE) * 4;
        st_out[o+0] = Vs; st_out[o+1] = h; st_out[o+2] = n; st_out[o+3] = ga;
    }
"""


_ATL_STEP_KERNEL = mx.fast.metal_kernel(
    name="hh_atl_semantic_hub_v2",
    input_names=[
        "lut", "iprm", "fprm", "st_in",
        "W_sens_in", "p_sens_in", "P_left", "P_right", "P_ant",
        "words", "pw1", "pw2", "ant_cnt", "ant_ch", "ant_val",
    ],
    output_names=["st_out", "W_sens_out", "p_sens_out", "out_rates"],
    source=_ATL_STEP_SOURCE,
    header=_STM_HEADER,
)

_ATL_RIPPLE_KERNEL = mx.fast.metal_kernel(
    name="hh_atl_ripple_replay_v3",
    input_names=["lut", "iprm", "fprm", "st_in", "W_sens_in", "p_sens_in", "pair_a", "pair_b", "pair_w"],
    output_names=["W_sens_out", "p_sens_out"],
    source=_ATL_RIPPLE_SOURCE,
    header=_STM_HEADER,
)

_PFC_SEMWM_KERNEL = mx.fast.metal_kernel(
    name="hh_pfc_semwm_v2",
    input_names=["lut", "iprm", "fprm", "st_in", "atl_rates", "words", "word_gain"],
    output_names=["st_out", "out_wm_rates"],
    source=_PFC_SEMWM_SOURCE,
    header=_STM_HEADER,
)


class ATLSemanticHub:
    """Collapse-Proof Emergent Paradigmatic ATL-64 Semantic Hub + PFC-SemWM-64 (160 HH/PV neurons)."""

    def __init__(self, vocab_size: int = 256, n_ant_ch: int = 256, dt: float = 0.10, seed: int = 19):
        self.vocab_size = int(vocab_size)
        self.n_ant_ch = int(n_ant_ch)
        self.n_e = NE_ATL
        self.n_i = NI_ATL
        self.dt = float(dt)
        self.seed = int(seed)
        self.lut = mx.array(build_hh_lut(dt))
        self.reset_state(reset_weights=True)

    def reset_state(self, reset_weights: bool = False):
        Vs0, Vd0, m0, h0, n0, pM0 = pyr_resting_state()
        Vpv0, hpv0, npv0 = pv_resting_state()
        rng = np.random.default_rng(self.seed)

        E_SLEN = 16
        st = np.zeros(NE_ATL * E_SLEN + NI_ATL * 4, dtype=np.float32)
        prev_st = np.array(self.st, dtype=np.float32) if (not reset_weights and hasattr(self, "st")) else None
        for i in range(NE_ATL):
            o = i * E_SLEN
            st[o+0] = Vs0; st[o+1] = m0; st[o+2] = h0; st[o+3] = n0; st[o+4] = pM0
            st[o+5] = Vd0; st[o+8] = Vd0
            if prev_st is not None:
                st[o+12] = prev_st[o+12]
                st[o+13] = prev_st[o+13]
                st[o+14] = prev_st[o+14]
                st[o+15] = prev_st[o+15]
            else:
                st[o+12] = 0.0
                st[o+13] = 4.0
                st[o+14] = 0.10
                st[o+15] = float(rng.normal(0.0, 0.18))
        bi = NE_ATL * E_SLEN
        for j in range(NI_ATL):
            o = bi + j * 4
            st[o+0] = Vpv0; st[o+1] = hpv0; st[o+2] = npv0
        self.st = mx.array(st)

        WM_SLEN = 12
        wm = np.zeros(NE_ATL * WM_SLEN + NI_ATL * 4, dtype=np.float32)
        for i in range(NE_ATL):
            o = i * WM_SLEN
            wm[o+0] = Vs0; wm[o+1] = Vd0; wm[o+2] = m0; wm[o+3] = h0; wm[o+4] = n0; wm[o+5] = pM0
            wm[o+11] = float(rng.normal(0.0, 0.12))
        bi_w = NE_ATL * WM_SLEN
        for j in range(NI_ATL):
            o = bi_w + j * 4
            wm[o+0] = Vpv0; wm[o+1] = hpv0; wm[o+2] = npv0
        self.wm_st = mx.array(wm)

        if reset_weights:
            rng_w = np.random.default_rng(self.seed + 777)
            # Fixed sparse random cortical context expansion (Mushroom-Body / ATL: collapse-proof!)
            Pl = np.zeros((self.vocab_size, NE_ATL), dtype=np.float32)
            Pr = np.zeros((self.vocab_size, NE_ATL), dtype=np.float32)
            Pa = np.zeros((self.n_ant_ch, NE_ATL), dtype=np.float32)
            Ws = np.zeros((self.vocab_size, NE_ATL), dtype=np.float32)
            for w in range(2, self.vocab_size):
                kl = rng_w.choice(NE_ATL, size=8, replace=False)
                Pl[w, kl] = 0.10
                kr = rng_w.choice(NE_ATL, size=8, replace=False)
                Pr[w, kr] = 0.10
                ks = rng_w.choice(NE_ATL, size=6, replace=False)
                Ws[w, ks] = 0.16  # 6 * 0.16 = 0.96 conserved axonal budget -> crisp initial firing!
            for a in range(self.n_ant_ch):
                ka = rng_w.choice(NE_ATL, size=6, replace=False)
                Pa[a, ka] = 0.10  # strong story-context projection so girl/she vs boy/he separate Female vs Male!
            self.P_left  = mx.array(Pl.reshape(-1))
            self.P_right = mx.array(Pr.reshape(-1))
            self.P_ant   = mx.array(Pa.reshape(-1))
            self.W_sens  = mx.array(Ws.reshape(-1))
            self.p_sens  = mx.full((self.vocab_size * NE_ATL,), 0.10, dtype=mx.float32)
            mx.eval(self.st, self.wm_st, self.P_left, self.P_right, self.P_ant, self.W_sens, self.p_sens)
        else:
            mx.eval(self.st, self.wm_st)

    def run_chunk(
        self,
        word_ids: np.ndarray,
        pw1_arr: np.ndarray,
        pw2_arr: np.ndarray,
        ant_pre_rates: np.ndarray,
        word_gain: np.ndarray,
        do_learn: bool = True,
        n_bins_w: int = 15,
        pre_bins: int = 8,
        teach_end: int = 13,
    ):
        W = len(word_ids)
        b_steps = int(round(10.0 / self.dt))
        dt = self.dt

        ant_cnt = np.zeros(W, dtype=np.int32)
        ant_ch  = np.zeros((W, MAX_ANT_ATL), dtype=np.int32)
        ant_val = np.zeros((W, MAX_ANT_ATL), dtype=np.float32)
        for wi in range(W):
            row = ant_pre_rates[wi]
            nz = np.nonzero(row > 0.05)[0]
            if len(nz) > MAX_ANT_ATL:
                top = np.argpartition(-row[nz], MAX_ANT_ATL)[:MAX_ANT_ATL]
                nz = nz[top]
            k = len(nz)
            ant_cnt[wi] = k
            if k > 0:
                ant_ch[wi, :k] = nz
                ant_val[wi, :k] = row[nz]

        iprm = mx.array(np.array([W, b_steps, n_bins_w, pre_bins, teach_end, self.vocab_size, self.n_ant_ch, 1 if do_learn else 0], dtype=np.int32))
        fprm = mx.array(np.array([
            dt,
            np.exp(-dt / SYN_PARAMS.tau_AMPA),
            np.exp(-dt / 35.0),
            np.exp(-dt / 80.0),
            np.exp(-dt / 10.0),
            0.0110, 0.0550,    # E->PV, PV->E crisp WTA competition (~6-10 winners / 64!)
            1.65, 0.14,        # subthreshold I_bg_e -> strong firing ONLY on winning concept neurons!
            0.14, 0.12,        # g_sd_bas, g_sd_api
            1.60, 2.00,        # ampa_g, nmda_g
            0.050,             # eta_sens (converges cleanly even for 20-count rare words!)
            0.96, 0.24,        # w_budget=0.96 (~6 synapses @ 0.16), w_cap_sens=0.24
            0.0025, 8.0,       # eta_homeo, tgt_hz (Phase 1 context neurons ~8 Hz mean!)
            1.05,              # base_mult (subtracts generic background context!)
            1.90, 1.45,        # sens_boost, ctx_boost
        ], dtype=np.float32))

        w_s_shape = self.W_sens.shape if do_learn else (1,)
        st_new, Ws_n, ps_n, atl_rates = _ATL_STEP_KERNEL(
            inputs=[
                self.lut, iprm, fprm, self.st,
                self.W_sens, self.p_sens, self.P_left, self.P_right, self.P_ant,
                mx.array(np.asarray(word_ids, dtype=np.int32)),
                mx.array(np.asarray(pw1_arr, dtype=np.int32)),
                mx.array(np.asarray(pw2_arr, dtype=np.int32)),
                mx.array(ant_cnt), mx.array(ant_ch.reshape(-1)), mx.array(ant_val.reshape(-1)),
            ],
            grid=(TG_ATL, 1, 1), threadgroup=(TG_ATL, 1, 1),
            template=[("NE", NE_ATL), ("NI", NI_ATL), ("TG", TG_ATL), ("MAX_ANT", MAX_ANT_ATL)],
            output_shapes=[self.st.shape, w_s_shape, w_s_shape, (W * n_bins_w, NE_ATL)],
            output_dtypes=[mx.float32] * 4,
        )
        self.st = st_new
        if do_learn:
            self.W_sens, self.p_sens = Ws_n, ps_n

        iprm_wm = mx.array(np.array([W, b_steps, n_bins_w, pre_bins, teach_end], dtype=np.int32))
        fprm_wm = mx.array(np.array([
            dt,
            np.exp(-dt / 120.0),
            np.exp(-dt / SYN_PARAMS.tau_GABA),
            np.exp(-dt / SYN_PARAMS.tau_AMPA),
            0.0075, 0.0420,
            1.05, 0.14,
            0.34, 1.05,
            np.exp(-dt / 18000.0),
            4.2,
        ], dtype=np.float32))
        wm_st_new, wm_rates = _PFC_SEMWM_KERNEL(
            inputs=[
                self.lut, iprm_wm, fprm_wm, self.wm_st, atl_rates,
                mx.array(np.asarray(word_ids, dtype=np.int32)),
                mx.array(np.asarray(word_gain, dtype=np.float32)),
            ],
            grid=(TG_ATL, 1, 1), threadgroup=(TG_ATL, 1, 1),
            template=[("NE", NE_ATL), ("NI", NI_ATL), ("TG", TG_ATL)],
            output_shapes=[self.wm_st.shape, (W * n_bins_w, NE_ATL)],
            output_dtypes=[mx.float32, mx.float32],
        )
        self.wm_st = wm_st_new
        mx.eval(self.st, self.wm_st, self.W_sens, self.p_sens, atl_rates, wm_rates)
        return np.array(atl_rates, dtype=np.float32), np.array(wm_rates, dtype=np.float32)

    def run_ripple_replay(self, pair_a: np.ndarray, pair_b: np.ndarray, pair_w: np.ndarray | None = None, eta_rip: float = 0.025):
        n_pairs = len(pair_a)
        if n_pairs == 0:
            return
        if pair_w is None:
            pair_w = np.ones(n_pairs, dtype=np.float32)
        dt = self.dt
        steps_phase = int(round(15.0 / dt))
        iprm = mx.array(np.array([n_pairs, steps_phase, steps_phase, self.vocab_size], dtype=np.int32))
        fprm = mx.array(np.array([
            dt,
            np.exp(-dt / SYN_PARAMS.tau_AMPA),
            np.exp(-dt / 45.0),
            np.exp(-dt / 10.0),
            0.0110, 0.0550,
            1.65, 0.14,
            0.14, 1.60, 2.00,
            eta_rip, 0.96, 0.24, 1.90, 1.05,
        ], dtype=np.float32))
        Ws_n, ps_n = _ATL_RIPPLE_KERNEL(
            inputs=[
                self.lut, iprm, fprm, self.st, self.W_sens, self.p_sens,
                mx.array(np.asarray(pair_a, dtype=np.int32)),
                mx.array(np.asarray(pair_b, dtype=np.int32)),
                mx.array(np.asarray(pair_w, dtype=np.float32)),
            ],
            grid=(TG_ATL, 1, 1), threadgroup=(TG_ATL, 1, 1),
            template=[("NE", NE_ATL), ("NI", NI_ATL), ("TG", TG_ATL)],
            output_shapes=[self.W_sens.shape, self.p_sens.shape],
            output_dtypes=[mx.float32, mx.float32],
        )
        self.W_sens, self.p_sens = Ws_n, ps_n
        mx.eval(self.W_sens, self.p_sens)
