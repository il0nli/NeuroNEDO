"""Multi-Core Cortical Minicolumn 11-Comp (10-Branch) HH LTM Kernel on Apple Silicon Metal.

Replaces the single-threadgroup LTM bottleneck (1 GPU core out of 16-20) with P_ltm parallel
cortical minicolumns (each its own threadgroup TG=128: 64 11-comp 10-branch pyramidal E cells +
16 Wang-Buzsaki PV HH interneurons + local minicolumn astrocyte adenosine brake + per-cell TNF-a/D-serine).

Scaling on Apple M5 Pro GPU:
  - P_ltm = 8  (512E + 128PV,  5,120 active NMDA branches): lights up  8 GPU cores simultaneously (~5-6x faster LTM)
  - P_ltm = 16 (1024E + 256PV, 10,240 active NMDA branches): lights up 16 GPU cores in nearly the same wall time!
"""

import numpy as np
import mlx.core as mx

from .neurons import SYN_PARAMS, pyr_resting_state, pv_resting_state
from .multibranch import _MB_HEADER, MultiBranchHHCortex, N_BRANCH, K_BR_MAX

NE_MC = 64
NI_MC = 16
TG_MC = 128

_LTM11_MC_SOURCE = """
    const uint tid = thread_position_in_threadgroup.x;
    const uint g = threadgroup_position_in_grid.x;  // cortical minicolumn index in [0, P_LTM)
    const int N = NE_MC + NI_MC;
    const device float4* lut4 = (const device float4*)lut;

    threadgroup atomic_int nE_at[2];
    threadgroup atomic_int nI_at[2];
    threadgroup float pre_cur[NPRE];
    threadgroup float pre_elig[NPRE];
    threadgroup float astro_pop_s;
    threadgroup float fr_rel_s;
    // Keep 10-branch dendritic arrays in on-chip threadgroup SRAM (~10.2 KB out of 32 KB) -> ZERO register spill!
    threadgroup float tg_Vd[NE_MC][NBR];
    threadgroup float tg_gA[NE_MC][NBR];
    threadgroup float tg_gN[NE_MC][NBR];
    threadgroup float tg_ca[NE_MC][NBR];
    threadgroup float tg_ca_pk[NE_MC][NBR];
    threadgroup float tg_ca_pre[NE_MC][NBR];

    const int n_words = iprm[0];
    const int b_steps = iprm[1];
    const int n_bins_w = iprm[2];
    const int pre_bins = iprm[3];
    const int teach_end = iprm[4];
    const int do_learn = iprm[5];
    const int burst_th = iprm[6]; // somatic burst threshold for teaching credit (Payeur et al. 2021 Nat Neurosci)
    const int pre_start = iprm[7]; // start bin of predictive window (e.g. 2 = after 20ms axonal propagation delay!)
    const int n_pre_bins = max(1, pre_bins - pre_start);

    const float dt = fprm[0];
    const float dA = fprm[1], dN = fprm[2], dG = fprm[3];
    const float w_ei_pop = fprm[4], w_ie_pop = fprm[5];
    const float I_bg_e = fprm[6], I_bg_i = fprm[7], I_teach = fprm[8];
    const float eta = fprm[9], w_max = fprm[10];
    const float dCa = fprm[11], a_nmda_ca = fprm[12], a_vgcc_ca = fprm[13];
    const float th_d = fprm[14], th_p = fprm[15], gamma_p = fprm[16], gamma_d = fprm[17];
    const float eta_distal = fprm[18];
    const float ampa_gain = fprm[19], nmda_gain = fprm[20];
    const float sk_ca_sat = fprm[21];
    const float ast_beta = fprm[22], ast_th_hz = fprm[23], ast_dpop = fprm[24];
    const float tnf_eta = fprm[25], tnf_target = fprm[26], tnf_alpha = fprm[27], dser_gain = fprm[28];
    const float eta_exc = fprm[29];   // intrinsic somatic excitability plasticity rate (Zhang & Linden 2003)
    const float exc_max = fprm[30];   // clamp range [-exc_max, +exc_max] for intrinsic excitability bias
    const float us_v_half = fprm[31]; // Urbanczik-Senn dendritic prediction sigmoid midpoint (mV)
    const float us_v_beta = fprm[32]; // Urbanczik-Senn sigmoid slope (mV)
    const float br_split_err = fprm[33]; // 1.0 = zone-segregated residual US (basal=local, oblique/apical=max(soma,local)); 2.0 = pure somatic US
    const float soma_v_half = fprm[34];  // somatic pre-onset potential midpoint for residual prediction (mV)
    const float soma_v_beta = fprm[35];  // somatic pre-onset sigmoid slope (mV)
    const float g_sd_basal  = fprm[36];  // proximal basal-to-soma axial conductance (mS/cm^2)
    const float g_sd_obl    = fprm[37];  // oblique-to-soma axial conductance (mS/cm^2)
    const float g_sd_api    = fprm[38];  // distal apical-to-soma axial conductance (mS/cm^2)
    const float w_max_api   = fprm[39];  // apical max synaptic weight (prevents 48-ch STM flood)
    const float spk_scale   = fprm[40];  // somatic pre-onset spike count -> probability scale (e.g. 0.20..0.35)

    bool isE = tid < (uint)NE_MC;
    bool act = tid < (uint)N;
    const int global_e = (int)g * NE_MC + (int)tid;
    const int tot_e = P_LTM * NE_MC;

    // Each E thread exclusively owns its NBR * KMAX incoming dendritic weights!
    const int w_stride = NBR * KMAX;
    if (isE) {
        int base = global_e * w_stride;
        for (int s = 0; s < w_stride; s++) W_out[base + s] = W_in[base + s];
    }

    float Vs = 0.0f, m = 0.0f, h = 0.0f, n = 0.0f, pM = 0.0f;
    float gGs = 0.0f, gAi = 0.0f;
    float r_cell = 2.5f;
    float i_exc = 0.0f; // per-neuron intrinsic somatic excitability bias (learns local baseline rate!)

    const int E_SLEN = 8 + 4 * NBR;
    const int MC_SLEN = NE_MC * E_SLEN + NI_MC * 4 + 1;
    const int mc_off = (int)g * MC_SLEN;
    float I_jit = act ? ibg[(int)g * N + (int)tid] : 0.0f;

    if (isE) {
        int off = mc_off + (int)tid * E_SLEN;
        Vs = st_in[off + 0]; m = st_in[off + 1]; h = st_in[off + 2];
        n  = st_in[off + 3]; pM = st_in[off + 4]; gGs = st_in[off + 5];
        r_cell = st_in[off + 6];
        i_exc  = st_in[off + 7];
        for (int b = 0; b < NBR; b++) {
            tg_Vd[tid][b] = st_in[off + 8 + b];
            tg_gA[tid][b] = st_in[off + 8 + NBR + b];
            tg_gN[tid][b] = st_in[off + 8 + 2 * NBR + b];
            tg_ca[tid][b] = st_in[off + 8 + 3 * NBR + b];
        }
    } else if (act) {
        uint j = tid - NE_MC;
        int off = mc_off + NE_MC * E_SLEN + (int)j * 4;
        Vs = st_in[off + 0]; h = st_in[off + 1]; n = st_in[off + 2]; gAi = st_in[off + 3];
    }

    if (tid == 0) {
        astro_pop_s = st_in[mc_off + NE_MC * E_SLEN + NI_MC * 4];
        float f = 1.0f - ast_beta * (astro_pop_s - ast_th_hz) / max(ast_th_hz, 0.5f);
        fr_rel_s = (ast_beta > 0.0f) ? clamp(f, 0.30f, 1.0f) : 1.0f;
        atomic_store_explicit(&nE_at[0], 0, memory_order_relaxed);
        atomic_store_explicit(&nI_at[0], 0, memory_order_relaxed);
        atomic_store_explicit(&nE_at[1], 0, memory_order_relaxed);
        atomic_store_explicit(&nI_at[1], 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int step_idx = 0;
    const float g_sd_tot = 4.0f * g_sd_basal + 4.0f * g_sd_obl + 2.0f * g_sd_api;
    const float dt_h = 0.5f * dt;
    for (int w = 0; w < n_words; w++) {
        for (int j = (int)tid; j < NPRE; j += TG_MC) pre_elig[j] = 0.0f;
        int pred_spk = 0;
        int teach_spk = 0;
        float vs_pre_sum = 0.0f;
        uint plat_mask = 0u;
        if (isE) {
            for (int b = 0; b < NBR; b++) { tg_ca_pk[tid][b] = 0.0f; tg_ca_pre[tid][b] = 0.0f; }
        }
        float target_val = isE ? targets[w * tot_e + global_e] : 0.0f;

        for (int b = 0; b < n_bins_w; b++) {
            int gbin = w * n_bins_w + b;
            for (int j = (int)tid; j < NPRE; j += TG_MC) {
                float r = pre_bins_in[gbin * NPRE + j];
                pre_cur[j] = r;
                if (b >= pre_start && b < pre_bins) pre_elig[j] += r * (1.0f / (float)n_pre_bins);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (isE) {
                float fr = fr_rel_s;
                int cell_base = global_e * w_stride;
                for (int br = 0; br < NBR; br++) {
                    int br_off = cell_base + br * KMAX;
                    float drv = 0.0f;
                    for (int k = 0; k < KMAX; k++) {
                        int pre_id = conn_idx[br_off + k];
                        if (pre_id < 0) break;
                        float r = pre_cur[pre_id];
                        if (r > 1e-4f) drv = fma(W_out[br_off + k], r, drv);
                    }
                    tg_gA[tid][br] += drv * (ampa_gain * fr);
                    tg_gN[tid][br] += drv * (nmda_gain * fr);
                }
            }

            bool is_pre = (b >= pre_start && b < pre_bins);
            bool is_teach = (b >= pre_bins && b < teach_end);

            for (int k = 0; k < b_steps; k++) {
                int cur = step_idx & 1;
                int nxt = cur ^ 1;
                if (tid == 0) {
                    atomic_store_explicit(&nE_at[nxt], 0, memory_order_relaxed);
                    atomic_store_explicit(&nI_at[nxt], 0, memory_order_relaxed);
                }

                if (isE) {
                    gGs *= dG;
                    float Is = I_bg_e + I_jit + i_exc + (is_teach ? I_teach * target_val : 0.0f);
                    float Vs0 = Vs, m0 = m, h0 = h, n0 = n, pM0 = pM;

                    float sum_gVd0 = 0.0f;
                    #pragma unroll
                    for (int br = 0; br < NBR; br++) {
                        float gb = (br < 4) ? g_sd_basal : ((br < 8) ? g_sd_obl : g_sd_api);
                        sum_gVd0 = fma(gb, tg_Vd[tid][br], sum_gVd0);
                    }

                    // Pass 0: midpoint HH soma at t + dt/2
                    float pos0 = clamp((Vs0 - LUT_VMIN) * LUT_INV_DV, 0.0f, (float)(LUT_N - 1) - 1e-4f);
                    int i0 = (int)pos0; float f0 = pos0 - (float)i0; int idx0 = i0 * 4;
                    float4 u0 = mix(lut4[idx0],     lut4[idx0 + 4], f0);
                    float4 u1 = mix(lut4[idx0 + 1], lut4[idx0 + 5], f0);
                    float mp0 = m0  + (u0.x - m0)  * u0.y;
                    float hp0 = h0  + (u0.z - h0)  * u0.w;
                    float np0 = n0  + (u1.x - n0)  * u1.y;
                    float pp0 = pM0 + (u1.z - pM0) * u1.w;

                    float gNa0 = PYR_GNA * mp0 * mp0 * mp0 * hp0;
                    float gK0  = PYR_GK * np0 * np0 * np0 * np0;
                    float gM0  = PYR_GM * pp0;
                    float gtot_s0 = gNa0 + gK0 + gM0 + PYR_GLS + gGs + g_sd_tot;
                    float Vinf_s0 = (gNa0 * PYR_ENA + (gK0 + gM0) * PYR_EK + PYR_GLS * PYR_EL + gGs * E_GABA + sum_gVd0 + Is) / gtot_s0;
                    float Vs_mid = Vinf_s0 + (Vs0 - Vinf_s0) * metal::fast::exp(-dt_h * gtot_s0);

                    // Single fused loop over 10 branches: decay gA/gN, 1 LUT lookup for B(Vd), advance Vd & Ca!
                    float sum_gVd_mid = 0.0f;
                    #pragma unroll
                    for (int br = 0; br < NBR; br++) {
                        float ga_b = tg_gA[tid][br] * dA;
                        float gn_b = tg_gN[tid][br] * dN;
                        tg_gA[tid][br] = ga_b;
                        tg_gN[tid][br] = gn_b;

                        float vb0 = tg_Vd[tid][br];
                        float B = lut_b_nmda(lut4, vb0);
                        float gNb = gn_b * B;
                        float gtot_d = BR_GLD + ga_b + gNb + BR_GDS;
                        float Vinf_d = (BR_GLD * PYR_EL + (ga_b + gNb) * E_EXC + BR_GDS * Vs_mid) / gtot_d;
                        float vb1 = Vinf_d + (vb0 - Vinf_d) * metal::fast::exp(-dt * gtot_d);
                        tg_Vd[tid][br] = vb1;
                        float gb = (br < 4) ? g_sd_basal : ((br < 8) ? g_sd_obl : g_sd_api);
                        sum_gVd_mid = fma(gb, 0.5f * (vb0 + vb1), sum_gVd_mid);

                        float ca_n = a_nmda_ca * (gNb / (gNb + 0.08f));
                        float bap = max(0.0f, (Vs_mid - vb1) - 45.0f) * 0.025f;
                        float cab = tg_ca[tid][br] * dCa + dt * (ca_n + a_vgcc_ca * bap);
                        tg_ca[tid][br] = cab;
                        if (is_teach && cab > tg_ca_pk[tid][br]) tg_ca_pk[tid][br] = cab;
                        if (is_pre) {
                            if (PLAST == 0) tg_ca_pre[tid][br] += min(vb1, -2.0f);
                            if (vb1 > -35.0f) plat_mask |= (1u << br);
                        }
                    }

                    // Pass 1: full dt HH soma step from midpoint
                    float pos1 = clamp((Vs_mid - LUT_VMIN) * LUT_INV_DV, 0.0f, (float)(LUT_N - 1) - 1e-4f);
                    int i1 = (int)pos1; float f1 = pos1 - (float)i1; int idx1 = i1 * 4;
                    float4 w0 = mix(lut4[idx1],     lut4[idx1 + 4], f1);
                    float4 w1 = mix(lut4[idx1 + 1], lut4[idx1 + 5], f1);

                    float dm_h = dbl(w0.y), dh_h = dbl(w0.w), dn_h = dbl(w1.y), dp_h = dbl(w1.w);
                    float m_mid = m0  + (w0.x - m0)  * dm_h;
                    float h_mid = h0  + (w0.z - h0)  * dh_h;
                    float n_mid = n0  + (w1.x - n0)  * dn_h;
                    float p_mid = pM0 + (w1.z - pM0) * dp_h;
                    m  = m0  + (w0.x - m0)  * dbl(dm_h);
                    h  = h0  + (w0.z - h0)  * dbl(dh_h);
                    n  = n0  + (w1.x - n0)  * dbl(dn_h);
                    pM = pM0 + (w1.z - pM0) * dbl(dp_h);

                    float gNa1 = PYR_GNA * m_mid * m_mid * m_mid * h_mid;
                    float gK1  = PYR_GK * n_mid * n_mid * n_mid * n_mid;
                    float gM1  = PYR_GM * p_mid;
                    float gtot_s1 = gNa1 + gK1 + gM1 + PYR_GLS + gGs + g_sd_tot;
                    float Vinf_s1 = (gNa1 * PYR_ENA + (gK1 + gM1) * PYR_EK + PYR_GLS * PYR_EL + gGs * E_GABA + sum_gVd_mid + Is) / gtot_s1;
                    Vs = Vinf_s1 + (Vs0 - Vinf_s1) * metal::fast::exp(-dt * gtot_s1);

                    if (is_pre) vs_pre_sum += min(Vs, -40.0f);
                    if (Vs0 < SPK_TH && Vs >= SPK_TH) {
                        atomic_fetch_add_explicit(&nE_at[cur], 1, memory_order_relaxed);
                        if (is_pre) pred_spk++;
                        else if (is_teach) teach_spk++;
                    }
                } else if (act) {
                    gAi *= dA;
                    float V_prev = Vs;
                    pv_step_tpl<1>(lut4, Vs, h, n, I_bg_i + I_jit, gAi, dt);
                    if (V_prev < SPK_TH && Vs >= SPK_TH) {
                        atomic_fetch_add_explicit(&nI_at[cur], 1, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                int nEs = atomic_load_explicit(&nE_at[cur], memory_order_relaxed);
                int nIs = atomic_load_explicit(&nI_at[cur], memory_order_relaxed);
                if (isE && nIs > 0) gGs += (float)nIs * w_ie_pop;
                if (!isE && act && nEs > 0) gAi += (float)nEs * w_ei_pop;
                if (tid == 0 && ast_beta > 0.0f && is_pre) {
                    float inst_hz = ((float)nEs * 1000.0f) / ((float)NE_MC * dt);
                    astro_pop_s += ast_dpop * (inst_hz - astro_pop_s);
                    float f = 1.0f - ast_beta * (astro_pop_s - ast_th_hz) / max(ast_th_hz, 0.5f);
                    fr_rel_s = clamp(f, 0.30f, 1.0f);
                }
                step_idx++;
            }

            if (b == pre_bins - 1 && isE) {
                out_pred_spk[w * tot_e + global_e] = (float)pred_spk;
                out_n_plateaus[w * tot_e + global_e] = (float)popcount(plat_mask);
                float inv_pre = 1.0f / (float)(n_pre_bins * b_steps);
                for (int br = 0; br < NBR; br++) {
                    tg_ca_pre[tid][br] = (PLAST == 0) ? (tg_ca_pre[tid][br] * inv_pre) : tg_ca[tid][br];
                }
                float cell_hz = (float)pred_spk * (1000.0f / (float)(n_pre_bins * 10));
                r_cell += tnf_alpha * (cell_hz - r_cell);
            }
            if (b == teach_end - 1 && isE) {
                out_teach_spk[w * tot_e + global_e] = (float)teach_spk;
                if (do_learn) {
                    int cell_base = global_e * w_stride;
                    float S_obs = (teach_spk >= burst_th) ? 1.0f : 0.0f;
                    // Somatic pre-onset prediction: blends subthreshold Vs_pre with actual pre-onset somatic spike count
                    // (automatically incorporates all 10 branches + i_exc + PV lateral inhibition competition!)
                    float vs_pre_mean = vs_pre_sum / (float)(n_pre_bins * b_steps);
                    float r_vs = 1.0f / (1.0f + metal::fast::exp(-(vs_pre_mean - soma_v_half) / soma_v_beta));
                    float r_pred_soma = max(r_vs, min(1.0f, (float)pred_spk * spk_scale));

                    // Strictly local intrinsic somatic excitability plasticity (Zhang & Linden 2003)
                    if (eta_exc > 0.0f) {
                        i_exc = clamp(i_exc + eta_exc * (S_obs - r_pred_soma), -exc_max, exc_max);
                    }

                    float dser = (dser_gain > 0.0f)
                        ? clamp(1.0f - dser_gain * (r_cell - tnf_target) / max(tnf_target, 0.5f), 0.15f, 1.50f)
                        : 1.0f;
                    float tnf_mult = (tnf_eta > 0.0f && r_cell > tnf_target)
                        ? clamp(1.0f - tnf_eta * (r_cell - tnf_target), 0.985f, 1.0f)
                        : 1.0f;

                    for (int br = 0; br < NBR; br++) {
                        int br_off = cell_base + br * KMAX;
                        float sc = (br < 4) ? 1.0f : ((br < 8) ? 0.65f : eta_distal);
                        if (PLAST == 0) {
                            float r_br_local = 1.0f / (1.0f + metal::fast::exp(-(tg_ca_pre[tid][br] - us_v_half) / us_v_beta));
                            // br_split_err == 0: legacy branch-local
                            // br_split_err == 1: basal=branch-local (immune to STM/oblique), oblique/apical=max(soma, local) (residual + self-limiting!)
                            // br_split_err == 2: pure somatic residual on ALL branches (with local ceiling max(soma, local))
                            float r_use = (br_split_err > 1.5f)
                                ? max(r_pred_soma, r_br_local)
                                : ((br_split_err > 0.5f && br >= 4) ? max(r_pred_soma, r_br_local) : r_br_local);
                            float err = S_obs - r_use;
                            float e_norm = (br >= 8) ? 1.0f : 0.25f;
                            for (int k = 0; k < KMAX; k++) {
                                int pre_id = conn_idx[br_off + k];
                                if (pre_id < 0) break;
                                float e = pre_elig[pre_id];
                                e_norm = fma(e, e, e_norm);
                            }
                            float inv_norm = 1.0f / e_norm;
                            float step_us = (eta * sc * inv_norm) * err * (err > 0.0f ? dser : 1.0f);
                            float w_cap = (br >= 8) ? w_max_api : w_max;
                            for (int k = 0; k < KMAX; k++) {
                                int pre_id = conn_idx[br_off + k];
                                if (pre_id < 0) break;
                                float wv = W_out[br_off + k] * tnf_mult;
                                float e = pre_elig[pre_id];
                                if (e > 1e-4f) wv += step_us * e;
                                W_out[br_off + k] = clamp(wv, 0.0f, w_cap);
                            }
                        } else {
                            // Mode 1: 10-Branch bAP-Segregated Biophysical Calcium Plasticity + SK explaining-away
                            float cpk = tg_ca_pk[tid][br];
                            bool ltp = (cpk >= th_p);
                            bool ltd = (!ltp) && (cpk >= th_d);
                            if (ltp || ltd || tnf_mult < 1.0f) {
                                float ea = (ltp && sk_ca_sat > 0.0f) ? clamp(1.0f - tg_ca_pre[tid][br] / sk_ca_sat, 0.10f, 1.0f) : 1.0f;
                                for (int k = 0; k < KMAX; k++) {
                                    int pre_id = conn_idx[br_off + k];
                                    if (pre_id < 0) break;
                                    float wv = W_out[br_off + k] * tnf_mult;
                                    if (ltp || ltd) {
                                        float e = pre_elig[pre_id];
                                        if (e > 1e-4f) {
                                            if (ltp) wv += (eta * sc * ea * dser) * gamma_p * e * (w_max - wv);
                                            else     wv -= (eta * sc) * gamma_d * e * wv;
                                        }
                                    }
                                    W_out[br_off + k] = clamp(wv, 0.0f, w_max);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if (isE) {
        int off = mc_off + (int)tid * E_SLEN;
        st_out[off + 0] = Vs; st_out[off + 1] = m; st_out[off + 2] = h;
        st_out[off + 3] = n;  st_out[off + 4] = pM; st_out[off + 5] = gGs;
        st_out[off + 6] = r_cell;
        st_out[off + 7] = i_exc;
        for (int b = 0; b < NBR; b++) {
            st_out[off + 8 + b] = tg_Vd[tid][b];
            st_out[off + 8 + NBR + b] = tg_gA[tid][b];
            st_out[off + 8 + 2 * NBR + b] = tg_gN[tid][b];
            st_out[off + 8 + 3 * NBR + b] = tg_ca[tid][b];
        }
    } else if (act) {
        uint j = tid - NE_MC;
        int off = mc_off + NE_MC * E_SLEN + (int)j * 4;
        st_out[off + 0] = Vs; st_out[off + 1] = h; st_out[off + 2] = n; st_out[off + 3] = gAi;
    }
    if (tid == 0) st_out[mc_off + NE_MC * E_SLEN + NI_MC * 4] = astro_pop_s;
"""

_LTM11_MC_KERNEL = mx.fast.metal_kernel(
    name="hh11_ltm_minicolumns_v1",
    input_names=["lut", "iprm", "fprm", "st_in", "W_in", "conn_idx", "ibg", "pre_bins_in", "targets"],
    output_names=["st_out", "W_out", "out_pred_spk", "out_teach_spk", "out_n_plateaus"],
    source=_LTM11_MC_SOURCE,
    header=_MB_HEADER,
)


class MultiCoreHHCortex(MultiBranchHHCortex):
    """Multi-Core Cortical Minicolumn 11-Comp (10-Branch) HH Cortex saturating all Apple Silicon GPU cores."""

    def __init__(
        self,
        vocab_size: int,
        p_ltm: int = 8,
        p_ctx: int = 8,
        p_item: int = 4,
        n_grp: int = 8,
        k_word_code: int = 16,
        dt: float = 0.10,
        seed: int = 7,
        use_stm: bool = True,
        item_habituation: bool = True,
        hab_tau_s: float = 120.0,
        hab_deplete: float = 0.25,
        zero_collision_layout: bool = False,
        hetero_std: float = 0.08,
        conj_l23_mode: str = "none",  # "none", "pure" (256 HH conj on obl 4..7), or "hybrid" (128 w_{t-2} + 128 HH conj)
    ):
        self.p_ltm = int(p_ltm)
        self.seed = int(seed)
        self.zero_collision_layout = bool(zero_collision_layout)
        self.conj_l23_mode = str(conj_l23_mode)
        self.conj_area = None
        n_ltm_e = self.p_ltm * NE_MC
        n_ltm_i = self.p_ltm * NI_MC
        super().__init__(
            vocab_size=vocab_size, p_ctx=p_ctx, p_item=p_item, n_grp=n_grp,
            n_ltm_e=n_ltm_e, n_ltm_i=n_ltm_i, k_word_code=k_word_code, dt=dt,
            seed=seed, use_stm=use_stm, item_habituation=item_habituation,
            hab_tau_s=hab_tau_s, hab_deplete=hab_deplete,
        )
        rng = np.random.default_rng(seed + 888)
        self.mc_ibg = mx.array(
            np.concatenate([
                np.concatenate([
                    rng.normal(0.0, hetero_std, size=NE_MC),
                    rng.normal(0.0, 0.02, size=NI_MC),
                ])
                for _ in range(self.p_ltm)
            ]).astype(np.float32)
        )

        if self.zero_collision_layout:
            # Zero-collision lexical sensory input layout (vocab_size = 256):
            #   0..255:   w_{t-1} (exact collision-free sensory channel per word -> basal branches 0..3)
            #   256..511: w_{t-2} (delayed 2-word sensory trace -> oblique branches 4..7)
            #   512..575: STM Context (64 ch) + 576..607: STM Item I_CAN (32 ch) -> apical branches 8..9
            assert vocab_size <= 256, "zero_collision_layout currently maps 4x64=256 words"
            self.n_prev_ch = 256
            self.n_prev2_ch = 256
            self.n_pre = self.n_prev_ch + self.n_prev2_ch + self.n_ctx_ch + self.n_item_ch  # 608
            conn = np.full((n_ltm_e, N_BRANCH, K_BR_MAX), -1, dtype=np.int32)
            stm_lo = self.n_prev_ch + self.n_prev2_ch  # 512
            for i in range(n_ltm_e):
                for br in range(4):
                    conn[i, br, :64] = np.arange(br * 64, (br + 1) * 64, dtype=np.int32)
                for br in range(4):
                    conn[i, 4 + br, :64] = np.arange(256 + br * 64, 256 + (br + 1) * 64, dtype=np.int32)
                # Apical branches 8..9 cover ALL 96 STM channels (48 + 48, mixing Context + Item)
                stm_perm = rng.permutation(np.arange(stm_lo, self.n_pre, dtype=np.int32))
                conn[i, 8, :48] = stm_perm[:48]
                conn[i, 9, :48] = stm_perm[48:96]
            self.conn_idx_np = conn
            self.conn_idx = mx.array(conn.reshape(-1))
        self.prev2_word_id = -1
        if self.zero_collision_layout and self.conj_l23_mode in ("pure", "hybrid"):
            from .conjunctive_hh import ConjunctiveL23HHArea
            p_cj = 4 if self.conj_l23_mode == "pure" else 2
            p_conn = 0.16 if self.conj_l23_mode == "pure" else 0.20
            self.conj_area = ConjunctiveL23HHArea(
                vocab_size=vocab_size, p_cj=p_cj, p_conn=p_conn, dt=dt, seed=seed + 77,
            )
        self.reset_state(reset_weights=True)

    def reset_state(self, reset_weights: bool = False):
        super().reset_state(reset_weights=reset_weights)
        if not hasattr(self, "p_ltm"):
            return
        Vs0, Vd0, m0, h0, n0, pM0 = pyr_resting_state()
        Vpv0, hpv0, npv0 = pv_resting_state()
        E_SLEN = 8 + 4 * N_BRANCH
        MC_SLEN = NE_MC * E_SLEN + NI_MC * 4 + 1
        lst = np.zeros(self.p_ltm * MC_SLEN, dtype=np.float32)
        for g in range(self.p_ltm):
            mc_off = g * MC_SLEN
            for i in range(NE_MC):
                o = mc_off + i * E_SLEN
                lst[o + 0] = Vs0; lst[o + 1] = m0; lst[o + 2] = h0; lst[o + 3] = n0; lst[o + 4] = pM0
                lst[o + 6] = 2.5
                lst[o + 7] = 0.0  # initial intrinsic excitability bias
                lst[o + 8:o + 8 + N_BRANCH] = Vd0
            base_i = mc_off + NE_MC * E_SLEN
            for j in range(NI_MC):
                o = base_i + j * 4
                lst[o + 0] = Vpv0; lst[o + 1] = hpv0; lst[o + 2] = npv0
            lst[mc_off + NE_MC * E_SLEN + NI_MC * 4] = 2.5
        self.mc_st = mx.array(lst)
        if reset_weights and self.zero_collision_layout:
            rng_w = np.random.default_rng(self.seed + 555)
            W0 = np.zeros((self.n_ltm_e, N_BRANCH, K_BR_MAX), dtype=np.float32)
            # Silent-synapse distal initialization (basal small, oblique very small, apical near-silent)
            W0[:, :4, :64] = rng_w.uniform(0.0005, 0.0015, size=(self.n_ltm_e, 4, 64))
            W0[:, 4:8, :64] = rng_w.uniform(0.0002, 0.0006, size=(self.n_ltm_e, 4, 64))
            W0[:, 8:10, :48] = rng_w.uniform(0.00005, 0.00020, size=(self.n_ltm_e, 2, 48))
            self.W_ltm11 = mx.array(W0.reshape(-1))
        self.prev2_word_id = -1
        self.delay_tail = np.zeros((2, self.n_pre), dtype=np.float32)
        if getattr(self, "conj_area", None) is not None:
            self.conj_area.reset_state()
        mx.eval(self.mc_st, self.W_ltm11)

    def run_chunk(
        self,
        word_ids: np.ndarray,
        plast_mode: str = "calcium_bap",
        do_learn: bool = True,
        eta_ltm: float = 0.16,
        eta_vogels_stm: float = 2e-6,
        plasticity_kwargs: dict | None = None,
    ):
        """Stream continuous words through Dual-STM + Multi-Core P_ltm Minicolumn 11-Comp LTM."""
        from .cortex import _STM_KERNEL
        word_ids = np.asarray(word_ids, dtype=np.int32)
        W = len(word_ids)
        dt = self.dt
        n_bins_w = 20
        b_steps = int(round(10.0 / dt))
        w_steps = b_steps * n_bins_w
        n_bins_tot = W * n_bins_w

        # 1. Dual-STM kernel (12 threadgroups across 12 GPU cores)
        prm = np.zeros((self.p_tot, 16), dtype=np.float32)
        tau_x = 20.0
        for k, c in enumerate(self.stm_pops):
            prm[k, 0] = c["w_ee"]; prm[k, 1] = c["w_ei"]
            prm[k, 2] = np.exp(-dt / c["tau_NMDA"]); prm[k, 3] = np.exp(-dt / SYN_PARAMS.tau_GABA)
            prm[k, 4] = np.exp(-dt / SYN_PARAMS.tau_AMPA); prm[k, 5] = np.exp(-dt / tau_x)
            prm[k, 6] = eta_vogels_stm if do_learn else 0.0
            prm[k, 7] = 2.0 * (5.0 * 0.001) * tau_x
            prm[k, 8] = 1.0; prm[k, 9] = 15.0; prm[k, 10] = dt / 1000.0
            prm[k, 11] = c["g_can_max"]; prm[k, 12] = c["c_can_jump"]
            prm[k, 13] = c["stp_U"]; prm[k, 14] = dt / c["stp_tau_rec_ms"]; prm[k, 15] = dt

        word_gain = np.ones(W, dtype=np.float32)
        if self.item_habituation:
            rec = float(1.0 - np.exp(-0.200 / self.hab_tau_s))
            for wi in range(W):
                self.input_hab += rec * (1.0 - self.input_hab)
                wid = int(word_ids[wi])
                g_val = float(self.input_hab[wid])
                word_gain[wi] = g_val
                self.input_hab[wid] = max(0.05, g_val * (1.0 - self.hab_deplete))

        kw = plasticity_kwargs or {}
        pre_bins = int(kw.get("pre_bins", 5))
        teach_end = int(kw.get("teach_end", 15))
        # Strict zero-lookahead lock: STM sensory onset starts at exact same step as LTM teaching onset!
        iprm_stm = mx.array(np.array([W, w_steps, pre_bins * b_steps, teach_end * b_steps, b_steps, self.vocab_size, *self.stm_idx_off], dtype=np.int32))
        out_stm = _STM_KERNEL(
            inputs=[
                self.lut, mx.array(prm), iprm_stm, self.stm_st, self.stm_wG,
                self.stm_ptrs, self.stm_idx, self.stm_ibg, self.stm_dcan,
                mx.array(word_ids), self.stm_word_drive_mx, mx.array(word_gain),
            ],
            grid=(self.p_tot * self.stm_tg, 1, 1), threadgroup=(self.stm_tg, 1, 1),
            template=[
                ("NE", self.stm_ne), ("NI", self.stm_ni), ("TG", self.stm_tg),
                ("SLEN", self.stm_slen), ("PLEN", self.stm_plen),
                ("NGRP", self.n_grp), ("P_TOT", self.p_tot),
            ],
            output_shapes=[self.stm_st.shape, self.stm_wG.shape, (n_bins_tot, self.p_tot, self.n_grp)],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
        )
        self.stm_st, self.stm_wG, stm_rates_mx = out_stm
        mx.eval(self.stm_st, self.stm_wG, stm_rates_mx)
        stm_rates = np.array(stm_rates_mx, dtype=np.float32)

        # 2. Assemble 20-ms axonally delayed presynaptic stream
        stm_flat = np.maximum(0.0, stm_rates.reshape(n_bins_tot, self.p_tot * self.n_grp) - 2.0) / 45.0
        ctx_stream = np.clip(stm_flat[:, :self.n_ctx_ch], 0.0, 1.0)
        item_stream = np.clip(stm_flat[:, self.n_ctx_ch:], 0.0, 1.0)
        if not self.use_stm:
            ctx_stream[:] = 0.0
            item_stream[:] = 0.0

        if self.zero_collision_layout:
            prev1_stream = np.zeros((n_bins_tot, self.n_prev_ch), dtype=np.float32)
            prev2_stream = np.zeros((n_bins_tot, self.n_prev2_ch), dtype=np.float32)
            # Clean decaying sensory trace across the word (zeroed after bin 14 so prior word clears before next word!)
            dec1 = np.exp(-np.arange(n_bins_w, dtype=np.float32) * 10.0 / 90.0) * 2.5
            dec2 = np.exp(-np.arange(n_bins_w, dtype=np.float32) * 10.0 / 120.0) * 1.8
            if kw.get("pre_start", 0) > 0:
                dec1[14:] = 0.0
                dec2[14:] = 0.0
            pw1_arr = np.empty(W, dtype=np.int32)
            pw2_arr = np.empty(W, dtype=np.int32)
            for wi in range(W):
                pw1 = self.prev_word_id if wi == 0 else int(word_ids[wi - 1])
                pw2 = self.prev2_word_id if wi == 0 else (self.prev_word_id if wi == 1 else int(word_ids[wi - 2]))
                pw1_arr[wi] = pw1
                pw2_arr[wi] = pw2
                b0 = wi * n_bins_w
                if 0 <= pw1 < self.n_prev_ch:
                    prev1_stream[b0:b0 + n_bins_w, pw1] = dec1
                if self.conj_l23_mode == "none":
                    if 0 <= pw2 < self.n_prev2_ch:
                        prev2_stream[b0:b0 + n_bins_w, pw2] = dec2
                elif self.conj_l23_mode == "hybrid":
                    if 0 <= pw2 < 128:
                        prev2_stream[b0:b0 + n_bins_w, pw2] = dec2
            if self.conj_area is not None:
                cj_rates = self.conj_area.run_chunk(pw1_arr, pw2_arr, I_bg_e=1.0, g_ampa_in=0.028, g_nmda_in=0.085)
                cj_norm = np.clip(cj_rates / 45.0, 0.0, 2.0) * 1.4
                if self.conj_l23_mode == "pure":
                    prev2_stream[:, :] = cj_norm
                else:
                    prev2_stream[:, 128:256] = cj_norm
            self.prev2_word_id = self.prev_word_id if W == 1 else int(word_ids[-2])
            self.prev_word_id = int(word_ids[-1])
            raw_pre = np.concatenate([prev1_stream, prev2_stream, ctx_stream, item_stream], axis=1).astype(np.float32)
        else:
            prev_stream = np.zeros((n_bins_tot, self.n_prev_ch), dtype=np.float32)
            for wi in range(W):
                pw = self.prev_word_id if wi == 0 else int(word_ids[wi - 1])
                if pw >= 0:
                    code = self.word_prev_codes[pw]
                    for b in range(n_bins_w):
                        prev_stream[wi * n_bins_w + b] = code * float(np.exp(-b * 10.0 / 60.0))
            self.prev_word_id = int(word_ids[-1])
            raw_pre = np.concatenate([prev_stream, ctx_stream, item_stream], axis=1).astype(np.float32)

        delayed_pre = np.empty_like(raw_pre)
        delayed_pre[:2] = self.delay_tail
        delayed_pre[2:] = raw_pre[:-2]
        self.delay_tail = raw_pre[-2:].copy()

        # 3. Multi-Core P_ltm Minicolumn LTM Kernel (P_ltm parallel GPU threadgroups!)
        targets = self.word_ltm_codes[word_ids]
        # Preserve exact E<->PV gain inside each 64E+16PV minicolumn (8x smaller pool -> 8x per-spike weight)
        fprm = np.array([
            dt,
            np.exp(-dt / SYN_PARAMS.tau_AMPA),
            np.exp(-dt / SYN_PARAMS.tau_NMDA_fast),
            np.exp(-dt / SYN_PARAMS.tau_GABA),
            0.0012 * (512.0 / NE_MC) * kw.get("pv_scale", 1.0),   # w_ei_pop (local minicolumn E -> PV)
            0.0080 * (128.0 / NI_MC) * kw.get("pv_scale", 1.0),   # w_ie_pop (local minicolumn PV -> E)
            kw.get("I_bg_e", 2.70),
            0.14,
            kw.get("I_teach", 5.50),
            eta_ltm,
            kw.get("w_max", 0.18),
            np.exp(-dt / 40.0),
            kw.get("a_nmda_ca", 0.010),
            kw.get("a_vgcc_ca", 1.25),
            kw.get("th_d", 0.12),
            kw.get("th_p", 0.95),
            kw.get("gamma_p", 1.2),
            kw.get("gamma_d", 0.60),
            kw.get("eta_distal", 0.45),
            kw.get("ampa_gain", 0.70),
            kw.get("nmda_gain", 1.35),
            kw.get("sk_ca_sat", 0.60),
            kw.get("ast_beta", 0.0),
            kw.get("ast_th_hz", 2.5),
            dt / kw.get("ast_tau_ms", 1000.0),
            kw.get("tnf_eta", 0.0),
            kw.get("tnf_target", 2.5),
            kw.get("tnf_alpha", 0.02),
            kw.get("dser_gain", 0.0),
            kw.get("eta_exc", 0.0),
            kw.get("exc_max", 0.65),
            kw.get("us_v_half", -55.0),
            kw.get("us_v_beta", 3.5),
            float(kw.get("br_split_err", 0.0)),
            kw.get("soma_v_half", -57.0),
            kw.get("soma_v_beta", 2.5),
            kw.get("g_sd_basal", 0.018),
            kw.get("g_sd_obl", 0.018),
            kw.get("g_sd_api", 0.018),
            kw.get("w_max_api", kw.get("w_max", 0.18)),
            kw.get("spk_scale", 0.25),
        ], dtype=np.float32)

        pre_start = int(kw.get("pre_start", 0))
        pre_bins = int(kw.get("pre_bins", 5))
        teach_end = int(kw.get("teach_end", 15))
        burst_th = int(kw.get("burst_th", 1))
        plast_id = 0 if plast_mode == "voltage_pred" else 1
        iprm_ltm = mx.array(np.array([W, b_steps, n_bins_w, pre_bins, teach_end, 1 if do_learn else 0, burst_th, pre_start], dtype=np.int32))
        out_ltm = _LTM11_MC_KERNEL(
            inputs=[
                self.lut, iprm_ltm, mx.array(fprm), self.mc_st, self.W_ltm11,
                self.conn_idx, self.mc_ibg, mx.array(delayed_pre), mx.array(targets),
            ],
            grid=(self.p_ltm * TG_MC, 1, 1), threadgroup=(TG_MC, 1, 1),
            template=[
                ("NE_MC", NE_MC), ("NI_MC", NI_MC), ("TG_MC", TG_MC),
                ("P_LTM", self.p_ltm), ("NPRE", self.n_pre), ("KMAX", K_BR_MAX),
                ("PLAST", plast_id),
            ],
            output_shapes=[self.mc_st.shape, self.W_ltm11.shape, (W, self.n_ltm_e), (W, self.n_ltm_e), (W, self.n_ltm_e)],
            output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32, mx.float32],
        )
        self.mc_st, self.W_ltm11, pred_spk, teach_spk, n_plat = out_ltm
        mx.eval(self.mc_st, self.W_ltm11, pred_spk, teach_spk, n_plat)
        return dict(
            pred_spk=np.array(pred_spk, dtype=np.float32),
            teach_spk=np.array(teach_spk, dtype=np.float32),
            n_plateaus=np.array(n_plat, dtype=np.float32),
            stm_rates=stm_rates,
        )
