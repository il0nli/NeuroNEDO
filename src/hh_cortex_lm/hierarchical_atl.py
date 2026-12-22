"""Phase 3 (Exp 20): Single-Threadgroup Fused 3-Population Hierarchical Semantic Cortex (360 HH/PV Neurons).

Fuses ALL THREE continuous dt = 0.10 ms Hodgkin-Huxley + Wang-Buzsaki PV semantic populations into
ONE 384-thread Metal threadgroup with real-time dt = 0.10 ms spike-by-spike on-chip SRAM transmission:

  - Sub-population 0 (tid   0.. 95 E,  96..119 PV): ATL-96 Emergent Paradigmatic Semantic Hub
      Collapse-proof sparse random-context expansion (P_left[w_{t-2}] + P_right[w_t] + P_ant[story])
      + PV WTA + local baseline-subtracted excess Hebbian binding under conserved axonal budget (0.96).
      Spikes in bins 8..12 transmit spike-by-spike at dt = 0.10 ms to PFC-SemWM-96 and ATL-Pred-96!
  - Sub-population 1 (tid 120..215 E, 216..239 PV): PFC-SemWM-96 Persistent Semantic Working Memory
      Receives habituation-gated real-time spike-by-spike drive from ATL-96, latching salient emergent
      story concepts ("FEMALE-AGENT", "MALE-AGENT", "ANIMAL", "PLACE") via I_CAN and clearing at <eos>.
  - Sub-population 2 (tid 240..335 E, 336..359 PV): ATL-Pred-96 Hierarchical Concept-to-Concept Predictor
      Predicts the NEXT word's emergent ATL-96 concept assembly during bins 0..7 from strictly causal
      previous concept H(w_{t-1}) (W_c2c), persistent story concepts SemWM (W_wm2c), and local cue
      w_{t-1} (W_w2c), trained locally by ATL-96's observed concept burst in bins 8..12 (zero backprop!).
      Projects top-down predicted semantic category bias into Area 3 Branch 9!

Also includes _ATL96_RIPPLE_KERNEL for habituation-weighted 30 ms inter-chunk sharp-wave ripple replay
of Area 3 causal pred<->obs substitution pairs (Mechanisms #1 & #4).
"""

import numpy as np
import mlx.core as mx

from .neurons import SYN_PARAMS, build_hh_lut, pyr_resting_state, pv_resting_state
from .cortex import _STM_HEADER

NE_H = 96
NI_H = 24
N_POP = NE_H + NI_H  # 120 threads per sub-population
TG_H = 384           # >= 3 * 120 = 360 threads (12 SIMD groups in ONE Metal threadgroup!)
MAX_ANT_H = 16
MAX_CH_H = 256      # code channels (= vocab_size) in code mode


_FUSED_HIER_ATL_SOURCE = """
    // ONE 384-thread Metal threadgroup simulating ALL 3 continuous dt=0.10 ms HH/PV semantic areas:
    //   pop 0 (tid   0..119): ATL-96 (96 E + 24 PV)
    //   pop 1 (tid 120..239): PFC-SemWM-96 (96 I_CAN E + 24 PV)
    //   pop 2 (tid 240..359): ATL-Pred-96 (96 E + 24 PV)
    const uint tid = thread_position_in_threadgroup.x;
    const device float4* lut4 = (const device float4*)lut;
    const int pop_id = (int)tid / (NE + NI);
    const int lid    = (int)tid - pop_id * (NE + NI);
    const bool active_t = (pop_id < 3);
    const bool isE  = active_t && (lid < NE);
    const bool isPV = active_t && (lid >= NE);

    threadgroup atomic_int nE_at[3][4];
    threadgroup atomic_int nI_at[3][4];
    // Real-time dt=0.10 ms double-buffered spike-by-spike SRAM bus (saves 1 barrier per 0.10ms step!)
    threadgroup int   tg_atl_spk[4][NE];
    threadgroup float tg_wbuf[NE];
    threadgroup float tg_wscale;
    threadgroup float tg_rho[NE];          // channel mode: each concept cell's rho_pre, for the per-channel budget
    threadgroup float tg_chscale[MAX_CH];  // channel mode: budget scale per input channel
    // Cross-word causal concept traces for ATL-Pred-96 (strictly from PREVIOUS word w-1!)
    threadgroup float tg_prev_atl[NE];
    threadgroup float tg_prev_wm[NE];
    threadgroup int   tg_atl_post_cnt[NE];

    // iprm: 0:W, 1:b_steps, 2:n_bins_w, 3:pre_bins, 4:teach_end, 5:vocab, 6:n_ant_ch, 7:do_learn
    const int W         = iprm[0];
    const int b_steps   = iprm[1];
    const int n_bins_w  = iprm[2];
    const int pre_bins  = iprm[3];
    const int teach_end = iprm[4];
    const int vocab     = iprm[5];
    const int n_ant_ch  = iprm[6];
    const int do_learn  = iprm[7];
    const int sens_fixed = iprm[8];  // 1: word -> concept synapses W_sens are read-only (pretrained table)
    const int n_ch      = iprm[9];   // 0: rows are looked up by word ID. >0 (code mode, n_ch == vocab): every per-word row
                                     // is read and learned through per-position codes c_cur / c_p1 / c_p2 (W, n_ch);
                                     // words / pw1 / pw2 then only flag <unk> (0), <eos> (1) or a real word (> 1)

    // fprm (28 floats):
    // 0:dt 1:dA 2:dN_bas 3:dN_api 4:dG 5:w_ei_atl 6:w_ie_atl 7:I_bg_atl 8:I_bg_i
    // 9:g_sd_bas 10:g_sd_api 11:ampa_g 12:nmda_g 13:eta_sens 14:w_budget 15:w_cap_sens
    // 16:eta_homeo 17:tgt_hz 18:base_mult 19:sens_boost 20:ctx_boost
    // 21:g_can_wm 22:c_jump_wm 23:d_can_wm 24:w_atl_to_wm 25:eta_pred 26:w_cap_pred 27:w_ie_wm
    const float dt         = fprm[0];
    const float dA         = fprm[1];
    const float dN_bas     = fprm[2];
    const float dN_api     = fprm[3];
    const float dG         = fprm[4];
    const float w_ei_atl   = fprm[5];
    const float w_ie_atl   = fprm[6];
    const float I_bg_atl   = fprm[7];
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
    const float g_can_wm   = fprm[21];
    const float c_jump_wm  = fprm[22];
    const float d_can_wm   = fprm[23];
    const float w_atl_wm   = fprm[24];
    const float eta_pred   = fprm[25];
    const float w_cap_pred = fprm[26];
    const float w_ie_wm    = fprm[27];

    // Copy trainable weight buffers in-place (coalesced across all 384 threads!)
    if (do_learn == 1) {
        int n_s = vocab * NE;
        int n_sens = (n_ch > 0 ? n_ch : vocab) * NE;
        for (int i = (int)tid; i < n_s; i += TG) {
            W_w2c_out[i]  = W_w2c_in[i];
        }
        for (int i = (int)tid; i < n_sens; i += TG) {
            W_sens_out[i] = W_sens_in[i];
            p_sens_out[i] = p_sens_in[i];
        }
        int n_c = NE * NE;
        for (int i = (int)tid; i < n_c; i += TG) {
            W_c2c_out[i]  = W_c2c_in[i];
            W_wm2c_out[i] = W_wm2c_in[i];
        }
    }

    // Unified per-E-neuron state (16 floats/E) for all 3 populations + 4 floats/PV + 2*NE prev traces at end!
    const int E_SLEN = 16;
    const int POP_SLEN = NE * E_SLEN + NI * 4;
    float Vs = -65.0f, m = 0.0f, h = 0.0f, n = 0.0f, pM = 0.0f;
    float Vd_b = -65.0f, gA_b = 0.0f, gN_b = 0.0f;
    float Vd_a = -65.0f, gA_a = 0.0f, gN_a = 0.0f;
    float gG = 0.0f, s12 = 0.0f, s13 = 0.0f, s14 = 0.0f, I_jit = 0.0f;
    float gAi = 0.0f;
    // Semantic mapping of s12/s13/s14:
    //   pop 0 (ATL-96):      s12=i_exc, s13=r_avg, s14=rho_ctx
    //   pop 1 (PFC-SemWM):   s12=c_can, s13=g_bnd, s14=b_mod
    //   pop 2 (ATL-Pred-96): s12=i_exc, s13=r_avg, s14=unused

    if (isE) {
        int o = pop_id * POP_SLEN + lid * E_SLEN;
        Vs = st_in[o+0]; m = st_in[o+1]; h = st_in[o+2]; n = st_in[o+3]; pM = st_in[o+4];
        Vd_b = st_in[o+5]; gA_b = st_in[o+6]; gN_b = st_in[o+7];
        Vd_a = st_in[o+8]; gA_a = st_in[o+9]; gN_a = st_in[o+10];
        gG = st_in[o+11]; s12 = st_in[o+12]; s13 = st_in[o+13]; s14 = st_in[o+14]; I_jit = st_in[o+15];
    } else if (isPV) {
        int o = pop_id * POP_SLEN + NE * E_SLEN + (lid - NE) * 4;
        Vs = st_in[o+0]; h = st_in[o+1]; n = st_in[o+2]; gAi = st_in[o+3];
    }
    const int tr_base = 3 * POP_SLEN;
    if (tid < (uint)NE) {
        tg_prev_atl[tid] = st_in[tr_base + tid];
        tg_prev_wm[tid]  = st_in[tr_base + NE + tid];
        tg_atl_spk[0][tid] = 0;
        tg_atl_spk[1][tid] = 0;
        tg_atl_spk[2][tid] = 0;
        tg_atl_spk[3][tid] = 0;
        tg_atl_post_cnt[tid] = 0;
    }
    if (tid < 3u) {
        atomic_store_explicit(&nE_at[tid][0], 0, memory_order_relaxed);
        atomic_store_explicit(&nI_at[tid][0], 0, memory_order_relaxed);
        atomic_store_explicit(&nE_at[tid][1], 0, memory_order_relaxed);
        atomic_store_explicit(&nI_at[tid][1], 0, memory_order_relaxed);
        atomic_store_explicit(&nE_at[tid][2], 0, memory_order_relaxed);
        atomic_store_explicit(&nI_at[tid][2], 0, memory_order_relaxed);
        atomic_store_explicit(&nE_at[tid][3], 0, memory_order_relaxed);
        atomic_store_explicit(&nI_at[tid][3], 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

    const float dt_h = 0.5f * dt;
    const float g_sd_tot = g_sd_bas + g_sd_api;
    const float dur_pre_s = (float)pre_bins * (float)b_steps * dt * 0.001f;
    const float d_gbnd = metal::fast::exp(-dt / 30.0f);
    const float d_bmod = metal::fast::exp(-dt / 300.0f);
    const float r_bmod = dt / 15.0f;
    const float dN_wm  = metal::fast::exp(-dt / 80.0f);
    int s_idx = 0;

    for (int w = 0; w < W; w++) {
        int wid = words[w];
        int p1  = pw1[w];
        int p2  = pw2[w];
        bool is_eos = (wid == 1);
        float wg = word_gain[w];

        // Clear cross-story prev concept trace at <eos>
        if (p1 == 1 && tid < (uint)NE) {
            tg_prev_atl[tid] = 0.0f;
            tg_prev_wm[tid]  = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int pre_spk = 0;
        int post_spk = 0;
        float vd_pred_sum = 0.0f;
        float wm_pre_spk_f = 0.0f;

        // Precompute word-level drives for pop 0 (ATL) and pop 2 (ATL-Pred)!
        float ctx_drv = 0.0f;
        float sens_drv = 0.0f;
        float pred_drv = 0.0f;
        if (isE && pop_id == 0) {
            if (do_learn == 1 && p1 > 1) {
                if (n_ch == 0) {
                    if (p2 > 1)  ctx_drv += P_left[p2 * NE + lid];
                    if (wid > 1) ctx_drv += P_right[wid * NE + lid];
                } else {
                    if (p2 > 1) {
                        for (int c = 0; c < n_ch; c++) {
                            float a = c_p2[w * n_ch + c];
                            if (a > 0.0f) ctx_drv = fma(a, P_left[c * NE + lid], ctx_drv);
                        }
                    }
                    if (wid > 1) {
                        for (int c = 0; c < n_ch; c++) {
                            float a = c_cur[w * n_ch + c];
                            if (a > 0.0f) ctx_drv = fma(a, P_right[c * NE + lid], ctx_drv);
                        }
                    }
                }
                int ant_n = ant_cnt[w];
                for (int ai = 0; ai < ant_n; ai++) {
                    int ach = ant_ch[w * MAX_ANT + ai];
                    float aval = ant_val[w * MAX_ANT + ai];
                    ctx_drv = fma(P_ant[ach * NE + lid], aval, ctx_drv);
                }
                ctx_drv *= ctx_boost;
            }
            if (wid > 1) {
                float ws = 0.0f;
                if (n_ch == 0) {
                    ws = (do_learn == 1) ? W_sens_out[wid * NE + lid] : W_sens_in[wid * NE + lid];
                } else {
                    for (int c = 0; c < n_ch; c++) {
                        float a = c_cur[w * n_ch + c];
                        if (a > 0.0f) ws = fma(a, (do_learn == 1) ? W_sens_out[c * NE + lid] : W_sens_in[c * NE + lid], ws);
                    }
                }
                sens_drv = ws * sens_boost;
            }
        } else if (isE && pop_id == 2 && !is_eos) {
            // Strictly causal hierarchical concept prediction from prev word p1, prev ATL concept, & SemWM!
            if (p1 > 1 && n_ch == 0) {
                pred_drv += (do_learn == 1) ? W_w2c_out[p1 * NE + lid] : W_w2c_in[p1 * NE + lid];
            } else if (p1 > 1) {
                for (int c = 0; c < n_ch; c++) {
                    float a = c_p1[w * n_ch + c];
                    if (a > 0.0f) pred_drv = fma(a, (do_learn == 1) ? W_w2c_out[c * NE + lid] : W_w2c_in[c * NE + lid], pred_drv);
                }
            }
            for (int j = 0; j < NE; j++) {
                float pa = tg_prev_atl[j];
                if (pa > 0.02f) {
                    float wc = (do_learn == 1) ? W_c2c_out[j * NE + lid] : W_c2c_in[j * NE + lid];
                    pred_drv = fma(wc, pa, pred_drv);
                }
                float pw_v = tg_prev_wm[j];
                if (pw_v > 0.02f) {
                    float ww = (do_learn == 1) ? W_wm2c_out[j * NE + lid] : W_wm2c_in[j * NE + lid];
                    pred_drv = fma(ww, pw_v, pred_drv);
                }
            }
        }

        for (int b = 0; b < n_bins_w; b++) {
            bool is_pre  = (b < pre_bins);
            bool is_post = (b >= pre_bins && b < teach_end);
            int bin_spk = 0;

            if (isE) {
                if (pop_id == 0) {
                    if (b < 5 && ctx_drv > 1e-5f) {
                        gA_a += ctx_drv * ampa_g;
                        gN_a += ctx_drv * nmda_g;
                    }
                    if (b == pre_bins) { gA_a *= 0.10f; gN_a *= 0.10f; }
                    if (is_post && sens_drv > 1e-5f) {
                        gA_b += sens_drv * ampa_g;
                        gN_b += sens_drv * nmda_g;
                    }
                } else if (pop_id == 2) {
                    if (b < 6 && pred_drv > 1e-5f) {
                        float dec = metal::fast::exp(-(float)b * 0.18f);
                        gA_b += pred_drv * dec * ampa_g;
                        gN_b += pred_drv * dec * nmda_g;
                    }
                }
            }

            for (int kb = 0; kb < b_steps; kb++) {
                int cur = s_idx & 3;
                int clr = (s_idx + 2) & 3;  // never the slot slower threads may still be reading
                if (tid < 3u) {
                    atomic_store_explicit(&nE_at[tid][clr], 0, memory_order_relaxed);
                    atomic_store_explicit(&nI_at[tid][clr], 0, memory_order_relaxed);
                }
                if (tid < (uint)NE) tg_atl_spk[clr][tid] = 0;

                if (isE) {
                    gG *= dG;
                    float Vs0 = Vs, m0 = m, h0 = h, n0 = n, pM0 = pM;

                    if (pop_id == 1) {
                        // PFC-SemWM-96: continuous HH + I_CAN + persistent <eos> clearance!
                        gN_b *= dN_wm;
                        s13 *= d_gbnd; s14 *= d_bmod;
                        if (is_eos && is_post) {
                            s13 = min(0.25f, s13 + 0.006f);
                            s14 = min(1.0f, s14 + r_bmod * (1.0f - s14));
                        }
                        float d_eff = (s14 > 1e-4f) ? (d_can_wm * metal::fast::exp(-dt * (s14 / 14.0f))) : d_can_wm;
                        s12 *= d_eff;
                        float c2 = s12 * s12;
                        float gcan_eff = g_can_wm * (c2 / (c2 + K_CAN * K_CAN));
                        pyr_step_mid_can(lut4, Vs, Vd_b, m, h, n, pM, 1.05f + I_jit, 0.0f, 0.0f, gN_b, gG + s13, gcan_eff, dt);
                        if (Vs0 < SPK_TH && Vs >= SPK_TH) {
                            atomic_fetch_add_explicit(&nE_at[1][cur], 1, memory_order_relaxed);
                            s12 = min(4.0f, s12 + c_jump_wm);
                            bin_spk++;
                            if (is_pre) wm_pre_spk_f += 1.0f;
                        }
                    } else {
                        // Pop 0 (ATL-96) and Pop 2 (ATL-Pred-96): 2-comp HH with basal + apical dendrites!
                        float Is = (pop_id == 0) ? (I_bg_atl + I_jit + (is_pre ? s12 : 0.0f)) : (1.75f + I_jit + s12);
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
                        if (pop_id == 2 && b >= 2 && b < pre_bins) vd_pred_sum += min(Vd_b, -2.0f);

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
                            atomic_fetch_add_explicit(&nE_at[pop_id][cur], 1, memory_order_relaxed);
                            bin_spk++;
                            if (is_pre) pre_spk++;
                            else if (is_post) {
                                post_spk++;
                                if (pop_id == 0) tg_atl_spk[cur][lid] = 1;
                            }
                        }
                    }
                } else if (isPV) {
                    gAi *= dA;
                    float Vp = Vs;
                    pv_step_tpl<1>(lut4, Vs, h, n, I_bg_i, gAi, dt);
                    if (Vp < SPK_TH && Vs >= SPK_TH) {
                        atomic_fetch_add_explicit(&nI_at[pop_id][cur], 1, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // Intra-population E<->PV + Real-time spike-by-spike ATL-96 -> SemWM-96 transmission!
                if (isE) {
                    int nIs = atomic_load_explicit(&nI_at[pop_id][cur], memory_order_relaxed);
                    if (nIs > 0) gG += (float)nIs * ((pop_id == 1) ? w_ie_wm : w_ie_atl);
                    if (pop_id == 1 && is_post && !is_eos && tg_atl_spk[cur][lid] > 0) {
                        // Real-time dt=0.10 ms spike-by-spike synapse from ATL-96[lid] -> PFC-SemWM-96[lid]!
                        gN_b += w_atl_wm * wg;
                    }
                } else if (isPV) {
                    int nEs = atomic_load_explicit(&nE_at[pop_id][cur], memory_order_relaxed);
                    if (nEs > 0) gAi += (float)nEs * ((pop_id == 1) ? 0.0055f : w_ei_atl);
                }
                s_idx++;
            }

            if (isE) {
                float bin_hz = (float)bin_spk / ((float)b_steps * dt * 0.001f);
                int out_idx = (w * n_bins_w + b) * NE + lid;
                if (pop_id == 0)      out_atl_rates[out_idx]  = bin_hz;
                else if (pop_id == 1) out_wm_rates[out_idx]   = bin_hz;
                else                  out_pred_rates[out_idx] = bin_hz;
            }
        }

        // Publish ATL-96's observed post-window spikes for ATL-Pred-96 local learning & next-word trace
        if (isE && pop_id == 0) tg_atl_post_cnt[lid] = post_spk;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 1) Pop 0 (ATL-96): Local excess Hebbian binding of center word p1 = w_{t-1} under conserved axonal budget!
        if (do_learn == 1 && p1 > 1) {
            float ws_new = 0.0f;
            if (isE && pop_id == 0) {
                float y_ctx = min(1.0f, (float)pre_spk * 0.35f);
                float rho_pre = s14;
                s14 += 0.0015f * (y_ctx - s14);

                if (n_ch == 0) {
                    int off_p = p1 * NE + lid;
                    float pc = p_sens_out[off_p];
                    pc = clamp(pc + eta_sens * (y_ctx - pc), 0.0f, 1.0f);
                    p_sens_out[off_p] = pc;

                    ws_new = max(0.0f, pc - base_mult * rho_pre);
                    tg_wbuf[lid] = ws_new;
                } else {
                    // Same rule per input channel, each update scaled by that channel's activity for word p1
                    for (int c = 0; c < n_ch; c++) {
                        float a = c_p1[w * n_ch + c];
                        if (a > 0.0f) {
                            int off_p = c * NE + lid;
                            p_sens_out[off_p] = clamp(p_sens_out[off_p] + eta_sens * a * (y_ctx - p_sens_out[off_p]), 0.0f, 1.0f);
                        }
                    }
                    tg_rho[lid] = rho_pre;
                }

                float pre_hz = (float)pre_spk / dur_pre_s;
                s13 += 0.015f * (pre_hz - s13);
                s12 = clamp(s12 + eta_homeo * (tgt_hz - s13), -0.80f, 0.80f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                float tot = 0.0f;
                for (int k = 0; k < NE; k++) tot += tg_wbuf[k];
                tg_wscale = (tot > 1e-4f) ? (w_budget / tot) : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (n_ch == 0 && isE && pop_id == 0 && tg_wscale > 0.0f && sens_fixed == 0) {
                W_sens_out[p1 * NE + lid] = clamp(ws_new * tg_wscale, 0.0f, w_cap_sens);
            }
            if (n_ch > 0) {
                threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
                // One thread per active channel sums that channel's candidate row: its own budget, as one word had
                for (int c = (int)tid; c < n_ch; c += TG) {
                    if (c_p1[w * n_ch + c] > 0.0f) {
                        float tot = 0.0f;
                        for (int k = 0; k < NE; k++) tot += max(0.0f, p_sens_out[c * NE + k] - base_mult * tg_rho[k]);
                        tg_chscale[c] = (tot > 1e-4f) ? (w_budget / tot) : 0.0f;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
                if (isE && pop_id == 0 && sens_fixed == 0) {
                    for (int c = 0; c < n_ch; c++) {
                        if (c_p1[w * n_ch + c] > 0.0f && tg_chscale[c] > 0.0f) {
                            float wn = max(0.0f, p_sens_out[c * NE + lid] - base_mult * tg_rho[lid]);
                            W_sens_out[c * NE + lid] = clamp(wn * tg_chscale[c], 0.0f, w_cap_sens);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
            }
        }

        // 2) Pop 2 (ATL-Pred-96): Local voltage-predictive concept-to-concept plasticity (ZERO backprop!)
        if (do_learn == 1 && isE && pop_id == 2 && wid > 1) {
            float S_c = (tg_atl_post_cnt[lid] >= 1) ? 1.0f : 0.0f;
            float vd_m = vd_pred_sum / (float)((pre_bins - 2) * b_steps);
            float r_loc = 1.0f / (1.0f + metal::fast::exp(-(vd_m + 24.0f) / 6.0f));
            float err = S_c - r_loc;
            if (p1 > 1 && n_ch == 0) {
                int ow = p1 * NE + lid;
                // Reduce direct lexical shortcut (0.40x) so ATL-Pred relies on emergent concepts W_c2c & SemWM W_wm2c!
                W_w2c_out[ow] = clamp(W_w2c_out[ow] + (0.40f * eta_pred) * err, 0.0f, w_cap_pred);
            } else if (p1 > 1) {
                for (int c = 0; c < n_ch; c++) {
                    float a = c_p1[w * n_ch + c];
                    if (a > 0.0f) {
                        int ow = c * NE + lid;
                        W_w2c_out[ow] = clamp(W_w2c_out[ow] + ((0.40f * eta_pred) * a) * err, 0.0f, w_cap_pred);  // a = 1: same expression as word mode
                    }
                }
            }
            // Compute local eligibility norm over prev ATL + prev WM
            float en = 0.5f;
            for (int j = 0; j < NE; j++) {
                en = fma(tg_prev_atl[j], tg_prev_atl[j], en);
                en = fma(tg_prev_wm[j], tg_prev_wm[j], en);
            }
            float sc = (eta_pred * 1.4f / en) * err;
            for (int j = 0; j < NE; j++) {
                float pa = tg_prev_atl[j];
                if (pa > 0.02f) {
                    int oc = j * NE + lid;
                    W_c2c_out[oc] = clamp(W_c2c_out[oc] + sc * pa, 0.0f, w_cap_pred);
                }
                float pw_v = tg_prev_wm[j];
                if (pw_v > 0.02f) {
                    int owm = j * NE + lid;
                    W_wm2c_out[owm] = clamp(W_wm2c_out[owm] + sc * pw_v, 0.0f, w_cap_pred);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Update cross-word causal concept traces for NEXT word w+1!
        if (isE && pop_id == 0) tg_prev_atl[lid] = min(1.0f, (float)post_spk * 0.45f);
        if (isE && pop_id == 1) tg_prev_wm[lid]  = min(1.0f, wm_pre_spk_f * 0.40f);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (isE) {
        int o = pop_id * POP_SLEN + lid * E_SLEN;
        st_out[o+0] = Vs; st_out[o+1] = m; st_out[o+2] = h; st_out[o+3] = n; st_out[o+4] = pM;
        st_out[o+5] = Vd_b; st_out[o+6] = gA_b; st_out[o+7] = gN_b;
        st_out[o+8] = Vd_a; st_out[o+9] = gA_a; st_out[o+10] = gN_a;
        st_out[o+11] = gG; st_out[o+12] = s12; st_out[o+13] = s13; st_out[o+14] = s14; st_out[o+15] = I_jit;
    } else if (isPV) {
        int o = pop_id * POP_SLEN + NE * E_SLEN + (lid - NE) * 4;
        st_out[o+0] = Vs; st_out[o+1] = h; st_out[o+2] = n; st_out[o+3] = gAi;
    }
    if (tid < (uint)NE) {
        st_out[tr_base + tid]      = tg_prev_atl[tid];
        st_out[tr_base + NE + tid] = tg_prev_wm[tid];
    }
"""


_ATL96_RIPPLE_SOURCE = """
    // Habituation-weighted 30 ms Hippocampal Sharp-Wave Ripple Replay for ATL-96 (120 threads)!
    const uint tid = thread_position_in_threadgroup.x;
    const device float4* lut4 = (const device float4*)lut;
    const bool isE  = tid < (uint)NE;
    const bool isPV = (tid >= (uint)NE && tid < (uint)(NE + NI));

    threadgroup atomic_int nE_at[4];
    threadgroup atomic_int nI_at[4];
    threadgroup float tg_wbuf[NE];
    threadgroup float tg_wscale;
    threadgroup float tg_rho[NE];
    threadgroup float tg_chscale[MAX_CH];

    const int n_pairs = iprm[0];
    const int steps_a = iprm[1];
    const int steps_b = iprm[2];
    const int vocab   = iprm[3];
    const int n_ch    = iprm[4];  // as in the main kernel: 0 = one row per word, >0 = channel synapses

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

    int n_s = (n_ch > 0 ? n_ch : vocab) * NE;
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
    float rho_ctx = isE ? st_in[(int)tid * E_SLEN + 14] : 0.08f;
    float I_jit   = isE ? st_in[(int)tid * E_SLEN + 15] : 0.0f;
    if (isE) tg_rho[tid] = rho_ctx;
    const float dt_h = 0.5f * dt;
    int s_idx = 0;

    for (int p = 0; p < n_pairs; p++) {
        int wA = pair_a[p];
        int wB = pair_b[p];
        float pw_g = pair_w[p];
        if (wA <= 1 || wB <= 1 || (n_ch == 0 && wA == wB) || pw_g < 1e-4f) continue;

        float Vs = -65.0f, m = 0.015f, h = 0.99f, n = 0.03f, pM = 0.005f;
        float Vd = -65.0f, gA = 0.0f, gN = 0.0f, gG = 0.0f, gAi = 0.0f;
        if (isPV) { Vs = -64.0f; h = 0.78f; n = 0.09f; }

        int spkA = 0, spkB = 0;
        float drvA = 0.0f, drvB = 0.0f;
        if (isE && n_ch == 0) {
            drvA = W_sens_out[wA * NE + (int)tid] * sens_boost;
            drvB = W_sens_out[wB * NE + (int)tid] * sens_boost;
        } else if (isE) {
            for (int c = 0; c < n_ch; c++) {
                float aA = code_a[p * n_ch + c], aB = code_b[p * n_ch + c];
                if (aA > 0.0f) drvA = fma(aA, W_sens_out[c * NE + (int)tid], drvA);
                if (aB > 0.0f) drvB = fma(aB, W_sens_out[c * NE + (int)tid], drvB);
            }
            drvA *= sens_boost;
            drvB *= sens_boost;
        }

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
        if (n_ch > 0) {
            // Channel form: word B's channels move toward A's response, then word A's toward B's (half rate)
            float yA = isE ? min(1.0f, (float)spkA * 0.5f) : 0.0f;
            float yB = isE ? min(1.0f, (float)spkB * 0.5f) : 0.0f;
            float er = eta_rip * pw_g;
            for (int side = 0; side < 2; side++) {
                float y = (side == 0) ? yA : yB;
                float e = (side == 0) ? er : 0.5f * er;
                if (isE) {
                    for (int c = 0; c < n_ch; c++) {
                        float a = (side == 0) ? code_b[p * n_ch + c] : code_a[p * n_ch + c];
                        if (a > 0.0f) {
                            int o = c * NE + (int)tid;
                            p_sens_out[o] = clamp(p_sens_out[o] + e * a * (y - p_sens_out[o]), 0.0f, 1.0f);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
                for (int c = (int)tid; c < n_ch; c += TG) {
                    if (((side == 0) ? code_b[p * n_ch + c] : code_a[p * n_ch + c]) > 0.0f) {
                        float tot = 0.0f;
                        for (int k = 0; k < NE; k++) tot += max(0.0f, p_sens_out[c * NE + k] - base_mult * tg_rho[k]);
                        tg_chscale[c] = (tot > 1e-4f) ? (w_budget / tot) : 0.0f;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
                if (isE) {
                    for (int c = 0; c < n_ch; c++) {
                        if (((side == 0) ? code_b[p * n_ch + c] : code_a[p * n_ch + c]) > 0.0f && tg_chscale[c] > 0.0f) {
                            float wn = max(0.0f, p_sens_out[c * NE + (int)tid] - base_mult * rho_ctx);
                            W_sens_out[c * NE + (int)tid] = clamp(wn * tg_chscale[c], 0.0f, w_cap_sens);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
            }
            continue;
        }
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


_FUSED_HIER_ATL_KERNEL = mx.fast.metal_kernel(
    name="hh_fused_hier_atl96_v1",
    input_names=[
        "lut", "iprm", "fprm", "st_in",
        "W_sens_in", "p_sens_in", "P_left", "P_right", "P_ant",
        "W_c2c_in", "W_wm2c_in", "W_w2c_in",
        "words", "pw1", "pw2", "word_gain", "ant_cnt", "ant_ch", "ant_val", "c_cur", "c_p1", "c_p2",
    ],
    output_names=[
        "st_out", "W_sens_out", "p_sens_out", "W_c2c_out", "W_wm2c_out", "W_w2c_out",
        "out_atl_rates", "out_wm_rates", "out_pred_rates",
    ],
    source=_FUSED_HIER_ATL_SOURCE,
    header=_STM_HEADER,
)

_ATL96_RIPPLE_KERNEL = mx.fast.metal_kernel(
    name="hh_atl96_ripple_v1",
    input_names=["lut", "iprm", "fprm", "st_in", "W_sens_in", "p_sens_in", "pair_a", "pair_b", "pair_w", "code_a", "code_b"],
    output_names=["W_sens_out", "p_sens_out"],
    source=_ATL96_RIPPLE_SOURCE,
    header=_STM_HEADER,
)


class HierarchicalATL96:
    """Single-Threadgroup Fused ATL-96 + PFC-SemWM-96 + ATL-Pred-96 (360 HH/PV Neurons)."""

    def __init__(self, vocab_size: int = 256, n_ant_ch: int = 256, dt: float = 0.10, seed: int = 19,
                 sens_table: np.ndarray | None = None, sens_fixed: bool = False):
        # sens_table: optional (vocab, 96) initial word -> concept synapses; sens_fixed: never update them.
        # Code mode (Exp 49): pass `codes` to run_chunk / run_ripple_replay. Every per-word row (W_sens, P_left, P_right,
        # W_w2c) is then indexed by `vocab_size` code channels instead of word IDs; one-hot codes reproduce word mode.
        self.sens_table = None if sens_table is None else np.asarray(sens_table, dtype=np.float32)
        assert self.sens_table is None or self.sens_table.shape == (int(vocab_size), NE_H)
        self.sens_fixed = bool(sens_fixed)
        self.vocab_size = int(vocab_size)
        self.n_ant_ch = int(n_ant_ch)
        self.n_e = NE_H
        self.n_i = NI_H
        self.dt = float(dt)
        self.seed = int(seed)
        self.lut = mx.array(build_hh_lut(dt))
        self.reset_state(reset_weights=True)

    def reset_state(self, reset_weights: bool = False):
        Vs0, Vd0, m0, h0, n0, pM0 = pyr_resting_state()
        Vpv0, hpv0, npv0 = pv_resting_state()
        rng = np.random.default_rng(self.seed)

        E_SLEN = 16
        POP_SLEN = NE_H * E_SLEN + NI_H * 4
        st = np.zeros(3 * POP_SLEN + 2 * NE_H, dtype=np.float32)
        prev_st = np.array(self.st, dtype=np.float32) if (not reset_weights and hasattr(self, "st")) else None
        for p in range(3):
            for i in range(NE_H):
                o = p * POP_SLEN + i * E_SLEN
                st[o+0] = Vs0; st[o+1] = m0; st[o+2] = h0; st[o+3] = n0; st[o+4] = pM0
                st[o+5] = Vd0; st[o+8] = Vd0
                if prev_st is not None:
                    st[o+15] = prev_st[o+15]  # preserve fixed per-cell I_jit across resets (100% order-invariant eval!)
                    if p != 1:
                        st[o+12] = prev_st[o+12]
                        st[o+13] = prev_st[o+13]
                        st[o+14] = prev_st[o+14]
                    else:
                        st[o+12] = 0.0; st[o+13] = 0.0; st[o+14] = 0.0
                else:
                    st[o+12] = 0.0
                    st[o+13] = 4.0 if p != 1 else 0.0
                    st[o+14] = 0.08 if p == 0 else 0.0
                    st[o+15] = float(rng.normal(0.0, 0.16 if p != 1 else 0.10))
            bi = p * POP_SLEN + NE_H * E_SLEN
            for j in range(NI_H):
                o = bi + j * 4
                st[o+0] = Vpv0; st[o+1] = hpv0; st[o+2] = npv0
        self.st = mx.array(st)

        if reset_weights:
            rng_w = np.random.default_rng(self.seed + 777)
            Pl = np.zeros((self.vocab_size, NE_H), dtype=np.float32)
            Pr = np.zeros((self.vocab_size, NE_H), dtype=np.float32)
            Pa = np.zeros((self.n_ant_ch, NE_H), dtype=np.float32)
            Ws = np.zeros((self.vocab_size, NE_H), dtype=np.float32)
            for w in range(2, self.vocab_size):
                Pl[w, rng_w.choice(NE_H, size=10, replace=False)] = 0.10
                Pr[w, rng_w.choice(NE_H, size=10, replace=False)] = 0.10
                Ws[w, rng_w.choice(NE_H, size=6, replace=False)]  = 0.16  # 6*0.16 = 0.96 conserved axonal budget!
            for a in range(self.n_ant_ch):
                Pa[a, rng_w.choice(NE_H, size=8, replace=False)] = 0.10
            self.P_left  = mx.array(Pl.reshape(-1))
            self.P_right = mx.array(Pr.reshape(-1))
            self.P_ant   = mx.array(Pa.reshape(-1))
            self.W_sens  = mx.array(Ws.reshape(-1))
            self.p_sens  = mx.full((self.vocab_size * NE_H,), 0.08, dtype=mx.float32)
            if self.sens_table is not None:
                self.W_sens = mx.array(self.sens_table.reshape(-1))
                # The rule sets w ~ [p - 1.05 * rho]+ (rho starts at 0.08), so start p where it reproduces the table
                self.p_sens = mx.array((1.05 * 0.08 + self.sens_table).reshape(-1))
            self.W_c2c   = mx.array(rng_w.uniform(0.0005, 0.0020, size=(NE_H * NE_H,)).astype(np.float32))
            self.W_wm2c  = mx.array(rng_w.uniform(0.0005, 0.0020, size=(NE_H * NE_H,)).astype(np.float32))
            self.W_w2c   = mx.array(rng_w.uniform(0.0005, 0.0020, size=(self.vocab_size * NE_H,)).astype(np.float32))
            mx.eval(self.st, self.P_left, self.P_right, self.P_ant, self.W_sens, self.p_sens, self.W_c2c, self.W_wm2c, self.W_w2c)
        else:
            mx.eval(self.st)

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
        eta_sens: float = 0.045,
        eta_pred: float = 0.028,
        codes: tuple | None = None,
    ):
        """codes: optional (c_cur, c_p1, c_p2), each (W, vocab_size) non-negative codes for w_t, w_{t-1}, w_{t-2}
        (code mode); word_ids / pw1_arr / pw2_arr are then only flags (0 <unk>, 1 <eos>, > 1 a real word)."""
        W = len(word_ids)
        n_ch, code_mx = self._code_inputs(codes, W, 3)
        b_steps = int(round(10.0 / self.dt))
        dt = self.dt

        ant_cnt = np.zeros(W, dtype=np.int32)
        ant_ch  = np.zeros((W, MAX_ANT_H), dtype=np.int32)
        ant_val = np.zeros((W, MAX_ANT_H), dtype=np.float32)
        for wi in range(W):
            row = ant_pre_rates[wi]
            nz = np.nonzero(row > 0.05)[0]
            if len(nz) > MAX_ANT_H:
                top = np.argpartition(-row[nz], MAX_ANT_H)[:MAX_ANT_H]
                nz = nz[top]
            k = len(nz)
            ant_cnt[wi] = k
            if k > 0:
                ant_ch[wi, :k] = nz
                ant_val[wi, :k] = row[nz]

        iprm = mx.array(np.array([W, b_steps, n_bins_w, pre_bins, teach_end, self.vocab_size, self.n_ant_ch, 1 if do_learn else 0, 1 if self.sens_fixed else 0, n_ch], dtype=np.int32))
        Ws_in, ps_in = self.W_sens, self.p_sens
        fprm = mx.array(np.array([
            dt,
            np.exp(-dt / SYN_PARAMS.tau_AMPA),
            np.exp(-dt / 35.0),
            np.exp(-dt / 80.0),
            np.exp(-dt / 10.0),
            0.0085, 0.0440,        # E->PV, PV->E scaled for 96 E / 24 PV (~5-8 winners / 96!)
            1.65, 0.14,
            0.14, 0.12,
            1.60, 2.00,
            float(eta_sens),       # eta_sens (L2/3 paradigmatic plasticity rate)
            0.96, 0.24,            # w_budget=0.96, w_cap_sens=0.24
            0.0025, 6.5,           # eta_homeo, tgt_hz
            1.05,                  # base_mult
            1.90, 1.45,            # sens_boost, ctx_boost
            0.34, 1.05,            # g_can_wm, c_jump_wm
            np.exp(-dt / 18000.0), # d_can_wm (18s persistent concept memory!)
            0.38,                  # w_atl_to_wm (real-time spike-by-spike ATL->SemWM NMDA conductance!)
            float(eta_pred), 0.18, # eta_pred, w_cap_pred (L5-Ant lifelong concept predictor!)
            0.028,                 # w_ie_wm
        ], dtype=np.float32))

        w_s_shape = Ws_in.shape if do_learn else (1,)
        w_w_shape = self.W_w2c.shape if do_learn else (1,)
        w_c_shape = self.W_c2c.shape if do_learn else (1,)
        out = _FUSED_HIER_ATL_KERNEL(
            inputs=[
                self.lut, iprm, fprm, self.st,
                Ws_in, ps_in, self.P_left, self.P_right, self.P_ant,
                self.W_c2c, self.W_wm2c, self.W_w2c,
                mx.array(np.asarray(word_ids, dtype=np.int32)),
                mx.array(np.asarray(pw1_arr, dtype=np.int32)),
                mx.array(np.asarray(pw2_arr, dtype=np.int32)),
                mx.array(np.asarray(word_gain, dtype=np.float32)),
                mx.array(ant_cnt), mx.array(ant_ch.reshape(-1)), mx.array(ant_val.reshape(-1)), *code_mx,
            ],
            grid=(TG_H, 1, 1), threadgroup=(TG_H, 1, 1),
            template=[("NE", NE_H), ("NI", NI_H), ("TG", TG_H), ("MAX_ANT", MAX_ANT_H), ("MAX_CH", MAX_CH_H)],
            output_shapes=[
                self.st.shape, w_s_shape, w_s_shape, w_c_shape, w_c_shape, w_w_shape,
                (W * n_bins_w, NE_H), (W * n_bins_w, NE_H), (W * n_bins_w, NE_H),
            ],
            output_dtypes=[mx.float32] * 9,
        )
        st_n, Ws_n, ps_n, Wc_n, Wwm_n, Ww_n, atl_r, wm_r, pred_r = out
        self.st = st_n
        if do_learn:
            self.W_sens, self.p_sens = Ws_n, ps_n
            self.W_c2c, self.W_wm2c, self.W_w2c = Wc_n, Wwm_n, Ww_n
        mx.eval(self.st, self.W_sens, self.p_sens, self.W_c2c, self.W_wm2c, self.W_w2c, atl_r, wm_r, pred_r)
        return np.array(atl_r, dtype=np.float32), np.array(wm_r, dtype=np.float32), np.array(pred_r, dtype=np.float32)

    def _code_inputs(self, codes, n_rows: int, n_codes: int):
        """(n_ch, [mx arrays]) for the kernels: code mode needs `n_codes` arrays of shape (n_rows, vocab_size)."""
        if codes is None:
            return 0, [mx.zeros((1,), dtype=mx.float32)] * n_codes
        assert len(codes) == n_codes
        out = []
        for c in codes:
            c = np.ascontiguousarray(c, dtype=np.float32)
            assert c.shape == (n_rows, self.vocab_size) and (c >= 0).all()
            out.append(mx.array(c.reshape(-1)))
        return self.vocab_size, out

    def run_ripple_replay(self, pair_a: np.ndarray, pair_b: np.ndarray, pair_w: np.ndarray | None = None, eta_rip: float = 0.018,
                          codes: tuple | None = None):
        """codes: optional (code_a, code_b), each (n_pairs, vocab_size); pair_a / pair_b are then only flags."""
        n_pairs = len(pair_a)
        if n_pairs == 0 or self.sens_fixed:  # replay only updates W_sens / p_sens
            return
        if pair_w is None:
            pair_w = np.ones(n_pairs, dtype=np.float32)
        dt = self.dt
        steps_phase = int(round(15.0 / dt))
        n_ch, code_mx = self._code_inputs(codes, n_pairs, 2)
        iprm = mx.array(np.array([n_pairs, steps_phase, steps_phase, self.vocab_size, n_ch], dtype=np.int32))
        Ws_in, ps_in = self.W_sens, self.p_sens
        fprm = mx.array(np.array([
            dt,
            np.exp(-dt / SYN_PARAMS.tau_AMPA),
            np.exp(-dt / 45.0),
            np.exp(-dt / 10.0),
            0.0085, 0.0440,
            1.65, 0.14,
            0.14, 1.60, 2.00,
            eta_rip, 0.96, 0.24, 1.90, 1.05,
        ], dtype=np.float32))
        Ws_n, ps_n = _ATL96_RIPPLE_KERNEL(
            inputs=[
                self.lut, iprm, fprm, self.st, Ws_in, ps_in,
                mx.array(np.asarray(pair_a, dtype=np.int32)),
                mx.array(np.asarray(pair_b, dtype=np.int32)),
                mx.array(np.asarray(pair_w, dtype=np.float32)),
                *code_mx,
            ],
            grid=(128, 1, 1), threadgroup=(128, 1, 1),
            template=[("NE", NE_H), ("NI", NI_H), ("TG", 128), ("MAX_CH", MAX_CH_H)],
            output_shapes=[Ws_in.shape, ps_in.shape],
            output_dtypes=[mx.float32, mx.float32],
        )
        self.W_sens, self.p_sens = Ws_n, ps_n
        mx.eval(self.W_sens, self.p_sens)
