"""5-Area Biophysical Multi-Compartment Hodgkin-Huxley Cortical Language Model (Exp 14 Upgraded Kernel).

Upgrades over Exp 12-13 (incorporating persistent GPT-6.3 audit + dendritic decay fix):
  1. Minicolumn-major transposed LTM weights W[g, ch, tid] -> 100% coalesced 32-lane SIMD accesses!
  2. Compile-time LEARN specialization -> zero 35 MB weight copy during evaluation & generation!
  3. Persistent OU synaptic noise + PRNG state across chunks (zero chunk-boundary reset/replay!).
  4. Explicit Dendrite-Targeting Inhibitory HH Interneurons (4 per minicolumn = 160 HH neurons in idle
     lanes tid=80..83) driven by Area 4 conjunctive HH spikes -> explicit basal GABA-A (E_GABA=-75 mV)
     enabling Dale-compliant contextual suppression of generic bigrams when trigrams/4-grams fire!
  5. Separated somatic feedback loops: r_guard (contextual explaining-away) vs r_intrinsic (0.060*spk,
     curing the 4.82x over-cooling mismatch on i_exc).
  6. Local presynaptic activity-dependent consolidation c[ch] (tau_c=300s, eta in [eta_min, eta_max]).
  7. Configurable fast cortical GluN2A NMDA decay (tau_NMDA_ltm = 40 ms vs legacy 100 ms) so basal/oblique
     dendritic potentials scale smoothly with weight and decay crisply between words.
  8. Overflow tracking on compact sparse active/eligibility lists (zero silent truncation!).
"""

import numpy as np
import mlx.core as mx

from .neurons import SYN_PARAMS, pyr_resting_state, pv_resting_state
from .multibranch import _MB_HEADER, N_BRANCH
from .minicolumn_ltm import MultiCoreHHCortex, NE_MC, NI_MC, TG_MC
from .conjunctive_hh import ConjunctiveBTSPHHArea
from .semantic_hh import SemanticFeatureHHArea

N_PRE_5AREA = 3424
MAX_ACT_BIN = 160
MAX_ELIG_W = 224
NI_DEND = 4  # 4 explicit dendrite-targeting inhibitory HH neurons per minicolumn (160 total across 40 mc)

_LTM11_SPARSE_SOURCE = """
    const uint tid = thread_position_in_threadgroup.x;
    const uint g = threadgroup_position_in_grid.x;
    const int N_SOM_I = NE_MC + NI_MC;            // 64 + 16 = 80
    const int N_TOT   = NE_MC + NI_MC + NI_DEND;  // 64 + 16 + 4 = 84 (reuses idle lanes 80..83!)
    const device float4* lut4 = (const device float4*)lut;

    threadgroup atomic_int nE_at[2];
    threadgroup atomic_int nI_at[2];
    threadgroup atomic_int nDI_at[2];
    threadgroup float astro_pop_s;
    threadgroup float fr_rel_s;
    threadgroup float tg_conj_drv;

    // Compact per-bin active presynaptic channel list in L1 threadgroup SRAM
    threadgroup int   tg_act_ch[MAX_ACT];
    threadgroup int   tg_act_br[MAX_ACT];
    threadgroup float tg_act_val[MAX_ACT];
    threadgroup int   tg_act_n;

    // Compact per-word pre-onset eligibility list + local presynaptic consolidated learning rate
    threadgroup int   tg_el_ch[MAX_ELIG];
    threadgroup int   tg_el_br[MAX_ELIG];
    threadgroup float tg_el_val[MAX_ELIG];
    threadgroup float tg_el_eta[MAX_ELIG];
    threadgroup int   tg_el_n;
    threadgroup float tg_br_enorm[NBR];

    // Bank-conflict-free [NBR][NE_MC] dendritic SRAM (10.2 KB)
    threadgroup float tg_Vd[NBR][NE_MC];
    threadgroup float tg_gA[NBR][NE_MC];
    threadgroup float tg_gN[NBR][NE_MC];
    threadgroup float tg_vd_pre[NBR][NE_MC];

    const int n_words   = iprm[0];
    const int b_steps   = iprm[1];
    const int n_bins_w  = iprm[2];
    const int pre_bins  = iprm[3];
    const int teach_end = iprm[4];
    const int burst_th  = iprm[5];
    const int pre_start = iprm[6];
    const int n_pre_bins = max(1, pre_bins - pre_start);

    const float dt = fprm[0];
    const float dA = fprm[1], dN = fprm[2], dG = fprm[3];
    const float w_ei_pop = fprm[4], w_ie_pop = fprm[5];
    const float I_bg_e = fprm[6], I_bg_i = fprm[7], I_teach = fprm[8];
    const float w_max = fprm[9];
    const float eta_conj = fprm[10];
    const float eta_distal = fprm[11];
    const float ampa_gain = fprm[12], nmda_gain = fprm[13];
    const float ast_beta = fprm[14], ast_th_hz = fprm[15], ast_dpop = fprm[16];
    const float tnf_target = fprm[17], tnf_alpha = fprm[18], dser_gain = fprm[19];
    const float eta_exc = fprm[20], exc_max = fprm[21], exc_min = fprm[22];
    const float us_v_half = fprm[23], us_v_beta = fprm[24];
    const float soma_v_half = fprm[25], soma_v_beta = fprm[26];
    const float g_sd_basal = fprm[27], g_sd_obl = fprm[28], g_sd_api = fprm[29];
    const float w_max_obl = fprm[30], w_max_api = fprm[31];
    const float spk_scale = fprm[32];
    const float i_noise_std = fprm[33];
    const float res_mix = fprm[34];
    const float exc_spk_scale = fprm[35];  // separated intrinsic feedback scale (e.g. 0.060 vs 0.28!)
    const float exc_v_scale   = fprm[36];  // separated intrinsic voltage scale (e.g. 0.15 vs 1.0!)
    const float w_conj_to_di  = fprm[37];  // Area 4 conjunctive -> dendrite-targeting inhibitory HH AMPA jump
    const float w_di_to_basal = fprm[38];  // dendrite-targeting inhibitory HH -> basal GABA-A jump (E_GABA=-75mV)

    bool isE  = tid < (uint)NE_MC;
    bool isPV = (tid >= (uint)NE_MC && tid < (uint)N_SOM_I);
    bool isDI = (tid >= (uint)N_SOM_I && tid < (uint)N_TOT);
    const int global_e = (int)g * NE_MC + (int)tid;
    const int tot_e = P_LTM * NE_MC;

    // Minicolumn-major weight slab base: W[g, ch, tid] -> 100% coalesced 32-lane SIMD reads/writes!
    const int mc_w_base = (int)g * NPRE * NE_MC;
    const int mc_w_len  = NPRE * NE_MC;
    if (LEARN == 1) {
        for (int s = (int)tid; s < mc_w_len; s += TG_MC) W_out[mc_w_base + s] = W_in[mc_w_base + s];
    }

    float Vs = 0.0f, m = 0.0f, h = 0.0f, n = 0.0f, pM = 0.0f;
    float gGs = 0.0f, gG_basal = 0.0f, gAi = 0.0f;
    float r_cell = 2.5f;
    float i_exc = 0.0f;
    float i_ou = 0.0f;
    uint rng_st = 0u;
    const float d_ou = metal::fast::exp(-dt / 3.0f);
    const float s_ou = i_noise_std * metal::sqrt(max(0.0f, 1.0f - d_ou * d_ou));

    const int E_SLEN = 11 + 3 * NBR; // 11 scalars + 3*10 branch vars = 41
    const int MC_SLEN = NE_MC * E_SLEN + (NI_MC + NI_DEND) * 4 + 1;
    const int mc_off = (int)g * MC_SLEN;
    float I_jit = (tid < (uint)N_SOM_I) ? ibg[(int)g * N_SOM_I + (int)tid] : 0.0f;

    if (isE) {
        int off = mc_off + (int)tid * E_SLEN;
        Vs = st_in[off + 0]; m = st_in[off + 1]; h = st_in[off + 2];
        n  = st_in[off + 3]; pM = st_in[off + 4]; gGs = st_in[off + 5];
        r_cell   = st_in[off + 6];
        i_exc    = st_in[off + 7];
        i_ou     = st_in[off + 8];
        rng_st   = as_type<uint>(st_in[off + 9]);
        gG_basal = st_in[off + 10];
        for (int b = 0; b < NBR; b++) {
            tg_Vd[b][tid] = st_in[off + 11 + b];
            tg_gA[b][tid] = st_in[off + 11 + NBR + b];
            tg_gN[b][tid] = st_in[off + 11 + 2 * NBR + b];
        }
    } else if (isPV || isDI) {
        uint j = tid - NE_MC;
        int off = mc_off + NE_MC * E_SLEN + (int)j * 4;
        Vs = st_in[off + 0]; h = st_in[off + 1]; n = st_in[off + 2]; gAi = st_in[off + 3];
    }

    if (tid == 0) {
        astro_pop_s = st_in[mc_off + NE_MC * E_SLEN + (NI_MC + NI_DEND) * 4];
        float f = 1.0f - ast_beta * (astro_pop_s - ast_th_hz) / max(ast_th_hz, 0.5f);
        fr_rel_s = (ast_beta > 0.0f) ? clamp(f, 0.30f, 1.0f) : 1.0f;
        atomic_store_explicit(&nE_at[0], 0, memory_order_relaxed);
        atomic_store_explicit(&nI_at[0], 0, memory_order_relaxed);
        atomic_store_explicit(&nDI_at[0], 0, memory_order_relaxed);
        atomic_store_explicit(&nE_at[1], 0, memory_order_relaxed);
        atomic_store_explicit(&nI_at[1], 0, memory_order_relaxed);
        atomic_store_explicit(&nDI_at[1], 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

    int step_idx = 0;
    const float g_sd_tot = 4.0f * g_sd_basal + 4.0f * g_sd_obl + 2.0f * g_sd_api;
    const float dt_h = 0.5f * dt;
    const float g_quiet_d = BR_GLD + BR_GDS;
    const float inv_quiet_d = 1.0f / g_quiet_d;
    const float exp_quiet_d = metal::fast::exp(-dt * g_quiet_d);

    for (int w = 0; w < n_words; w++) {
        int pred_spk = 0;
        int teach_spk = 0;
        float vs_pre_sum = 0.0f;
        uint plat_mask = 0u;
        if (isE && LEARN == 1) {
            for (int b = 0; b < NBR; b++) tg_vd_pre[b][tid] = 0.0f;
        }
        int el_n_loc = 0;
        if (LEARN == 1) {
            if (tid == 0) {
                tg_el_n = min(w_elig_cnt[w], MAX_ELIG);
                for (int br = 0; br < NBR; br++) tg_br_enorm[br] = (br >= 8) ? 1.0f : 0.25f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            el_n_loc = tg_el_n;
            for (int idx = (int)tid; idx < el_n_loc; idx += TG_MC) {
                int off_el = w * MAX_ELIG + idx;
                tg_el_ch[idx]  = w_elig_ch[off_el];
                tg_el_br[idx]  = w_elig_br[off_el];
                tg_el_val[idx] = w_elig_val[off_el];
                tg_el_eta[idx] = w_elig_eta[off_el];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                for (int idx = 0; idx < el_n_loc; idx++) {
                    int br = tg_el_br[idx];
                    float e = tg_el_val[idx];
                    tg_br_enorm[br] = fma(e, e, tg_br_enorm[br]);
                }
            }
        }
        float target_val = isE ? targets[w * tot_e + global_e] : 0.0f;

        for (int b = 0; b < n_bins_w; b++) {
            int gbin = w * n_bins_w + b;
            if (tid == 0) {
                tg_act_n = min(bin_act_cnt[gbin], MAX_ACT);
                tg_conj_drv = 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int an = tg_act_n;
            for (int idx = (int)tid; idx < an; idx += TG_MC) {
                int off_a = gbin * MAX_ACT + idx;
                tg_act_ch[idx]  = bin_act_ch[off_a];
                tg_act_br[idx]  = bin_act_br[off_a];
                tg_act_val[idx] = bin_act_val[off_a];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid == 0 && w_conj_to_di > 0.0f) {
                float csum = 0.0f;
                for (int idx = 0; idx < an; idx++) {
                    int ch = tg_act_ch[idx];
                    // Area 4a Trigram (512..2559) + Area 4b 4-Gram (2560..3071) drive dendrite-targeting inhibitory HH!
                    if (ch >= 512 && ch < 3072) csum += tg_act_val[idx];
                }
                tg_conj_drv = csum;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (isDI && w_conj_to_di > 0.0f && tg_conj_drv > 1e-4f) {
                gAi += w_conj_to_di * tg_conj_drv;
            }

            // Coalesced sparse synaptic conductance injection (adjacent E threads read adjacent floats!)
            if (isE && an > 0) {
                float fr = fr_rel_s;
                float a_sc = ampa_gain * fr;
                float n_sc = nmda_gain * fr;
                float drv_br[NBR];
                #pragma unroll
                for (int br = 0; br < NBR; br++) drv_br[br] = 0.0f;
                for (int idx = 0; idx < an; idx++) {
                    int ch = tg_act_ch[idx];
                    int br = tg_act_br[idx];
                    float r = tg_act_val[idx];
                    int w_idx = mc_w_base + ch * NE_MC + (int)tid;
                    float wv = (LEARN == 1) ? W_out[w_idx] : W_in[w_idx];
                    drv_br[br] = fma(wv, r, drv_br[br]);
                }
                #pragma unroll
                for (int br = 0; br < NBR; br++) {
                    if (drv_br[br] > 1e-6f) {
                        tg_gA[br][tid] += drv_br[br] * a_sc;
                        tg_gN[br][tid] += drv_br[br] * n_sc;
                    }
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
                    atomic_store_explicit(&nDI_at[nxt], 0, memory_order_relaxed);
                }

                if (isE) {
                    gGs *= dG;
                    gG_basal *= dG;
                    if (i_noise_std > 0.0f) {
                        rng_st = rng_st * 1664525u + 1013904223u;
                        float u_a = (float)(rng_st >> 8) * (1.0f / 16777216.0f);
                        rng_st = rng_st * 1664525u + 1013904223u;
                        float u_b = (float)(rng_st >> 8) * (1.0f / 16777216.0f);
                        i_ou = i_ou * d_ou + s_ou * ((u_a + u_b - 1.0f) * 2.4494897f);
                    }
                    float Is = I_bg_e + I_jit + i_exc + i_ou + (is_teach ? I_teach * target_val : 0.0f);
                    float Vs0 = Vs, m0 = m, h0 = h, n0 = n, pM0 = pM;

                    float sum_gVd0 = 0.0f;
                    #pragma unroll
                    for (int br = 0; br < NBR; br++) {
                        float gb = (br < 4) ? g_sd_basal : ((br < 8) ? g_sd_obl : g_sd_api);
                        sum_gVd0 = fma(gb, tg_Vd[br][tid], sum_gVd0);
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

                    // 10-branch active Mg2+-NMDA integration + basal dendritic GABA-A inhibition!
                    float sum_gVd_mid = 0.0f;
                    const float Vinf_quiet = (BR_GLD * PYR_EL + BR_GDS * Vs_mid) * inv_quiet_d;
                    #pragma unroll
                    for (int br = 0; br < NBR; br++) {
                        float ga_b = tg_gA[br][tid] * dA;
                        float gn_b = tg_gN[br][tid] * dN;
                        tg_gA[br][tid] = ga_b;
                        tg_gN[br][tid] = gn_b;

                        float gGb = (br < 4) ? gG_basal : 0.0f;
                        float vb0 = tg_Vd[br][tid];
                        float vb1;
                        if (ga_b + gn_b + gGb < 1e-6f) {
                            vb1 = Vinf_quiet + (vb0 - Vinf_quiet) * exp_quiet_d;
                        } else {
                            float gNb = (gn_b > 1e-6f) ? (gn_b * lut_b_nmda(lut4, vb0)) : 0.0f;
                            float gtot_d = g_quiet_d + ga_b + gNb + gGb;
                            float Vinf_d = (BR_GLD * PYR_EL + (ga_b + gNb) * E_EXC + BR_GDS * Vs_mid + gGb * E_GABA) / gtot_d;
                            vb1 = Vinf_d + (vb0 - Vinf_d) * metal::fast::exp(-dt * gtot_d);
                        }
                        tg_Vd[br][tid] = vb1;
                        float gb = (br < 4) ? g_sd_basal : ((br < 8) ? g_sd_obl : g_sd_api);
                        sum_gVd_mid = fma(gb, 0.5f * (vb0 + vb1), sum_gVd_mid);

                        if (is_pre) {
                            if (LEARN == 1) tg_vd_pre[br][tid] += min(vb1, -2.0f);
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

                    if (is_pre && LEARN == 1) vs_pre_sum += min(Vs, -40.0f);
                    if (Vs0 < SPK_TH && Vs >= SPK_TH) {
                        atomic_fetch_add_explicit(&nE_at[cur], 1, memory_order_relaxed);
                        if (is_pre) pred_spk++;
                        else if (is_teach) teach_spk++;
                    }
                } else if (isPV) {
                    gAi *= dA;
                    float V_prev = Vs;
                    pv_step_tpl<1>(lut4, Vs, h, n, I_bg_i + I_jit, gAi, dt);
                    if (V_prev < SPK_TH && Vs >= SPK_TH) {
                        atomic_fetch_add_explicit(&nI_at[cur], 1, memory_order_relaxed);
                    }
                } else if (isDI) {
                    gAi *= dA;
                    float V_prev = Vs;
                    pv_step_tpl<1>(lut4, Vs, h, n, I_bg_i, gAi, dt);
                    if (V_prev < SPK_TH && Vs >= SPK_TH) {
                        atomic_fetch_add_explicit(&nDI_at[cur], 1, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                int nEs  = atomic_load_explicit(&nE_at[cur], memory_order_relaxed);
                int nIs  = atomic_load_explicit(&nI_at[cur], memory_order_relaxed);
                int nDIs = atomic_load_explicit(&nDI_at[cur], memory_order_relaxed);
                if (isE) {
                    if (nIs > 0) gGs += (float)nIs * w_ie_pop;
                    if (nDIs > 0 && w_di_to_basal > 0.0f) gG_basal += (float)nDIs * w_di_to_basal;
                } else if (isPV && nEs > 0) {
                    gAi += (float)nEs * w_ei_pop;
                }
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
                if (LEARN == 1) {
                    float inv_pre = 1.0f / (float)(n_pre_bins * b_steps);
                    for (int br = 0; br < NBR; br++) tg_vd_pre[br][tid] *= inv_pre;
                }
                float cell_hz = (float)pred_spk * (1000.0f / (float)(n_pre_bins * 10));
                r_cell += tnf_alpha * (cell_hz - r_cell);
            }

            if (b == teach_end - 1 && isE) {
                out_teach_spk[w * tot_e + global_e] = (float)teach_spk;
                if (LEARN == 1) {
                    float S_obs = (teach_spk >= burst_th) ? 1.0f : 0.0f;
                    float vs_pre_mean = vs_pre_sum / (float)(n_pre_bins * b_steps);
                    float r_vs = 1.0f / (1.0f + metal::fast::exp(-(vs_pre_mean - soma_v_half) / soma_v_beta));

                    // Separated somatic feedback loops (Exp 14 Intervention 1):
                    //   r_guard:     strong contextual explaining-away on oblique/apical branches
                    //   r_intrinsic: population-calibrated rate feedback for i_exc (cures 4.82x over-cooling!)
                    float r_guard     = max(r_vs, min(1.0f, (float)pred_spk * spk_scale));
                    float r_intrinsic = max(exc_v_scale * r_vs, min(1.0f, (float)pred_spk * exc_spk_scale));

                    if (eta_exc > 0.0f) {
                        i_exc = clamp(i_exc + eta_exc * (S_obs - r_intrinsic), exc_min, exc_max);
                    }

                    float dser = (dser_gain > 0.0f)
                        ? clamp(1.0f - dser_gain * (r_cell - tnf_target) / max(tnf_target, 0.5f), 0.15f, 1.50f)
                        : 1.0f;

                    float br_fac[NBR];
                    float br_wcap[NBR];
                    #pragma unroll
                    for (int br = 0; br < NBR; br++) {
                        float r_loc = 1.0f / (1.0f + metal::fast::exp(-(tg_vd_pre[br][tid] - us_v_half) / us_v_beta));
                        float r_use = (res_mix < 0.0f)
                            ? ((br < 7) ? r_loc : max(r_loc, r_guard))
                            : ((br < 4) ? r_loc : max(r_loc, res_mix * r_guard));
                        float err = S_obs - r_use;
                        float sc = (br < 4) ? 1.0f : ((br < 8) ? eta_conj : eta_distal);
                        br_fac[br] = (sc / tg_br_enorm[br]) * err * (err > 0.0f ? dser : 1.0f);
                        br_wcap[br] = (br < 4) ? w_max : ((br < 8) ? w_max_obl : w_max_api);
                    }

                    // Coalesced sparse plasticity update with local presynaptic consolidation eta_local!
                    for (int idx = 0; idx < el_n_loc; idx++) {
                        int ch = tg_el_ch[idx];
                        int br = tg_el_br[idx];
                        float e = tg_el_val[idx];
                        float eta_loc = tg_el_eta[idx];
                        int w_idx = mc_w_base + ch * NE_MC + (int)tid;
                        float wv = W_out[w_idx] + (eta_loc * br_fac[br]) * e;
                        W_out[w_idx] = clamp(wv, 0.0f, br_wcap[br]);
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
        st_out[off + 8] = i_ou;
        st_out[off + 9] = as_type<float>(rng_st);
        st_out[off + 10] = gG_basal;
        for (int b = 0; b < NBR; b++) {
            st_out[off + 11 + b] = tg_Vd[b][tid];
            st_out[off + 11 + NBR + b] = tg_gA[b][tid];
            st_out[off + 11 + 2 * NBR + b] = tg_gN[b][tid];
        }
    } else if (isPV || isDI) {
        uint j = tid - NE_MC;
        int off = mc_off + NE_MC * E_SLEN + (int)j * 4;
        st_out[off + 0] = Vs; st_out[off + 1] = h; st_out[off + 2] = n; st_out[off + 3] = gAi;
    }
    if (tid == 0) st_out[mc_off + NE_MC * E_SLEN + (NI_MC + NI_DEND) * 4] = astro_pop_s;
"""

_LTM11_SPARSE_KERNEL = mx.fast.metal_kernel(
    name="hh11_ltm_sparse_5area_v2",
    input_names=[
        "lut", "iprm", "fprm", "st_in", "W_in", "ibg", "targets",
        "bin_act_cnt", "bin_act_ch", "bin_act_br", "bin_act_val",
        "w_elig_cnt", "w_elig_ch", "w_elig_br", "w_elig_val", "w_elig_eta",
    ],
    output_names=["st_out", "W_out", "out_pred_spk", "out_teach_spk", "out_n_plateaus"],
    source=_LTM11_SPARSE_SOURCE,
    header=_MB_HEADER,
)


def _build_channel_branch_map() -> np.ndarray:
    """Fixed anatomical mapping from each of the 3,424 presynaptic channels to its LTM dendritic branch [0..9]."""
    ch2br = np.zeros(N_PRE_5AREA, dtype=np.int32)
    ch2br[0:256] = np.arange(256, dtype=np.int32) // 64
    ch2br[256:512] = 4
    ch2br[512:1536] = 5
    ch2br[1536:2560] = 6
    ch2br[2560:3328] = 7
    ch2br[3328:3376] = 8
    ch2br[3376:3424] = 9
    return ch2br


class FiveAreaHHCortex(MultiCoreHHCortex):
    """5-Area Biophysical HH Cortex (Exp 14: Coalesced W, Persistent OU, 160 Dendritic-Inh HH, Consolidation)."""

    def __init__(
        self,
        vocab_size: int = 256,
        p_ltm: int = 40,
        dt: float = 0.10,
        seed: int = 7,
        use_stm: bool = True,
        use_conj_tri: bool = True,
        use_conj_4g: bool = True,
        use_semantic: bool = False,
        allow_unk_conj: bool = False,
        hab_tau_s: float = 15.0,
        hab_deplete: float = 0.35,
    ):
        self.use_conj_tri = bool(use_conj_tri)
        self.use_conj_4g = bool(use_conj_4g)
        self.use_semantic = bool(use_semantic)
        self.allow_unk_conj = bool(allow_unk_conj)
        self.ch2br = _build_channel_branch_map()
        super().__init__(
            vocab_size=vocab_size,
            p_ltm=p_ltm,
            dt=dt,
            seed=seed,
            use_stm=use_stm,
            item_habituation=True,
            hab_tau_s=hab_tau_s,
            hab_deplete=hab_deplete,
            zero_collision_layout=False,
            conj_l23_mode="none",
        )
        self.conj_tri = (
            ConjunctiveBTSPHHArea(p_cj=32, order=2, min_seen=2, dt=dt, allow_unk=self.allow_unk_conj)
            if self.use_conj_tri else None
        )
        self.conj_4g = (
            ConjunctiveBTSPHHArea(p_cj=8, order=3, min_seen=3, dt=dt, allow_unk=self.allow_unk_conj)
            if self.use_conj_4g else None
        )
        self.sem_area = (
            SemanticFeatureHHArea(vocab_size=vocab_size, p_sf=4, dt=dt, seed=seed + 377)
            if self.use_semantic else None
        )
        self.prev3_word_id = -1
        self.overflow_bins = 0
        self.overflow_elig = 0
        self.max_act_seen = 0
        self.max_elig_seen = 0
        self.reset_state(reset_weights=True)

    def reset_state(self, reset_weights: bool = False):
        super().reset_state(reset_weights=reset_weights)
        if not hasattr(self, "ch2br"):
            return
        self.prev_word_id = -1
        self.prev2_word_id = -1
        self.prev3_word_id = -1
        self.delay_tail_5 = np.zeros((2, N_PRE_5AREA), dtype=np.float32)

        # Build dedicated 5-area LTM state (includes persistent i_ou, rng_st, gG_basal, and 4 dend-inh HH/mc)
        Vs0, Vd0, m0, h0, n0, pM0 = pyr_resting_state()
        Vpv0, hpv0, npv0 = pv_resting_state()
        E_SLEN = 11 + 3 * N_BRANCH
        MC_SLEN = NE_MC * E_SLEN + (NI_MC + NI_DEND) * 4 + 1
        lst = np.zeros(self.p_ltm * MC_SLEN, dtype=np.float32)
        for g in range(self.p_ltm):
            mc_off = g * MC_SLEN
            for i in range(NE_MC):
                o = mc_off + i * E_SLEN
                lst[o + 0] = Vs0; lst[o + 1] = m0; lst[o + 2] = h0; lst[o + 3] = n0; lst[o + 4] = pM0
                lst[o + 6] = 2.5
                lst[o + 7] = 0.0  # i_exc
                lst[o + 8] = 0.0  # persistent i_ou
                seed_u32 = np.uint32(((g * NE_MC + i + 1) * 747796405 + self.seed * 2654435761) & 0xFFFFFFFF)
                lst[o + 9] = seed_u32.view(np.float32)
                lst[o + 10] = 0.0  # gG_basal
                lst[o + 11:o + 11 + N_BRANCH] = Vd0
            bi = mc_off + NE_MC * E_SLEN
            for j in range(NI_MC + NI_DEND):
                o = bi + j * 4
                lst[o + 0] = Vpv0; lst[o + 1] = hpv0; lst[o + 2] = npv0
            lst[mc_off + NE_MC * E_SLEN + (NI_MC + NI_DEND) * 4] = 2.5
        self.mc_st_5 = mx.array(lst)

        if getattr(self, "conj_tri", None) is not None:
            self.conj_tri.reset_state(reset_alloc=reset_weights)
        if getattr(self, "conj_4g", None) is not None:
            self.conj_4g.reset_state(reset_alloc=reset_weights)
        if getattr(self, "sem_area", None) is not None:
            self.sem_area.reset_state(reset_weights=reset_weights)
        if reset_weights:
            rng_w = np.random.default_rng(self.seed + 555)
            W0 = np.zeros((self.n_ltm_e, N_PRE_5AREA), dtype=np.float32)
            W0[:, 0:256] = rng_w.uniform(0.0004, 0.0012, size=(self.n_ltm_e, 256))
            W0[:, 256:3328] = rng_w.uniform(0.00005, 0.00020, size=(self.n_ltm_e, 3072))
            W0[:, 3328:3424] = rng_w.uniform(0.00005, 0.00015, size=(self.n_ltm_e, 96))
            # Store in minicolumn-major transposed layout [p_ltm, N_PRE_5AREA, NE_MC] for 100% coalesced GPU loads!
            W_t = W0.reshape(self.p_ltm, NE_MC, N_PRE_5AREA).transpose(0, 2, 1).copy()
            self.W_5area = mx.array(W_t.reshape(-1))
            self.consol_c = np.zeros(N_PRE_5AREA, dtype=np.float32)  # local presynaptic consolidation trace
            self.overflow_bins = 0
            self.overflow_elig = 0
            self.max_act_seen = 0
            self.max_elig_seen = 0
            mx.eval(self.mc_st_5, self.W_5area)
        else:
            mx.eval(self.mc_st_5)

    def get_W_dense(self) -> np.ndarray:
        """Return dense (n_ltm_e, N_PRE_5AREA) view of the transposed minicolumn-major LTM weights."""
        W_t = np.array(self.W_5area, dtype=np.float32).reshape(self.p_ltm, N_PRE_5AREA, NE_MC)
        return W_t.transpose(0, 2, 1).reshape(self.n_ltm_e, N_PRE_5AREA)

    def get_i_exc(self) -> np.ndarray:
        """Return per-E-neuron intrinsic somatic excitability bias vector (n_ltm_e,)."""
        E_SLEN = 11 + 3 * N_BRANCH
        MC_SLEN = NE_MC * E_SLEN + (NI_MC + NI_DEND) * 4 + 1
        st = np.array(self.mc_st_5, dtype=np.float32).reshape(self.p_ltm, MC_SLEN)
        return np.concatenate([st[g, :NE_MC * E_SLEN].reshape(NE_MC, E_SLEN)[:, 7] for g in range(self.p_ltm)])

    def _pack_sparse_active(
        self,
        delayed_pre: np.ndarray,
        W: int,
        n_bins_w: int,
        pre_start: int,
        pre_bins: int,
        do_learn: bool,
        eta_max: float,
        eta_min: float,
        cons_tau_s: float,
        cons_inc: float,
    ):
        """Pack active channels per bin + per-word eligibility with local presynaptic consolidation eta."""
        n_bins_tot = W * n_bins_w
        bin_cnt = np.zeros(n_bins_tot, dtype=np.int32)
        bin_ch = np.zeros((n_bins_tot, MAX_ACT_BIN), dtype=np.int32)
        bin_br = np.zeros((n_bins_tot, MAX_ACT_BIN), dtype=np.int32)
        bin_val = np.zeros((n_bins_tot, MAX_ACT_BIN), dtype=np.float32)

        nz_b, nz_c = np.nonzero(delayed_pre > 1e-4)
        splits = np.searchsorted(nz_b, np.arange(n_bins_tot + 1))
        ch2br = self.ch2br
        for gb in range(n_bins_tot):
            s0, s1 = int(splits[gb]), int(splits[gb + 1])
            if s1 > s0:
                cols = nz_c[s0:s1]
                vals = delayed_pre[gb, cols]
                n_raw = len(cols)
                if n_raw > self.max_act_seen:
                    self.max_act_seen = n_raw
                if n_raw > MAX_ACT_BIN:
                    self.overflow_bins += 1
                    top = np.argpartition(-vals, MAX_ACT_BIN)[:MAX_ACT_BIN]
                    cols = cols[top]; vals = vals[top]
                n_k = len(cols)
                bin_cnt[gb] = n_k
                bin_ch[gb, :n_k] = cols
                bin_br[gb, :n_k] = ch2br[cols]
                bin_val[gb, :n_k] = vals

        if not do_learn:
            # Skip eligibility packing completely during eval/generation!
            z_i = np.zeros(1, dtype=np.int32)
            z_f = np.zeros(1, dtype=np.float32)
            return bin_cnt, bin_ch, bin_br, bin_val, z_i, z_i, z_i, z_f, z_f

        pre_slice = delayed_pre.reshape(W, n_bins_w, N_PRE_5AREA)[:, pre_start:pre_bins, :].mean(axis=1)
        w_cnt = np.zeros(W, dtype=np.int32)
        w_ch = np.zeros((W, MAX_ELIG_W), dtype=np.int32)
        w_br = np.zeros((W, MAX_ELIG_W), dtype=np.int32)
        w_val = np.zeros((W, MAX_ELIG_W), dtype=np.float32)
        w_eta = np.zeros((W, MAX_ELIG_W), dtype=np.float32)

        ez_w, ez_c = np.nonzero(pre_slice > 1e-4)
        esplits = np.searchsorted(ez_w, np.arange(W + 1))
        dec_c = float(np.exp(-(n_bins_w * 0.010) / cons_tau_s)) if cons_inc > 0.0 else 1.0
        c_vec = self.consol_c
        for wi in range(W):
            if cons_inc > 0.0:
                c_vec *= dec_c
            s0, s1 = int(esplits[wi]), int(esplits[wi + 1])
            if s1 > s0:
                cols = ez_c[s0:s1]
                vals = pre_slice[wi, cols]
                n_raw = len(cols)
                if n_raw > self.max_elig_seen:
                    self.max_elig_seen = n_raw
                if n_raw > MAX_ELIG_W:
                    self.overflow_elig += 1
                    top = np.argpartition(-vals, MAX_ELIG_W)[:MAX_ELIG_W]
                    cols = cols[top]; vals = vals[top]
                n_k = len(cols)
                w_cnt[wi] = n_k
                w_ch[wi, :n_k] = cols
                w_br[wi, :n_k] = ch2br[cols]
                w_val[wi, :n_k] = vals
                if cons_inc > 0.0:
                    c_act = c_vec[cols]
                    w_eta[wi, :n_k] = eta_min + (eta_max - eta_min) * (1.0 - c_act)
                    act_u = np.minimum(1.0, vals * 0.5)
                    c_vec[cols] = c_act + cons_inc * act_u * (1.0 - c_act)
                else:
                    w_eta[wi, :n_k] = eta_max

        return bin_cnt, bin_ch, bin_br, bin_val, w_cnt, w_ch, w_br, w_val, w_eta

    def run_chunk(
        self,
        word_ids: np.ndarray,
        do_learn: bool = True,
        eta_ltm: float = 0.016,
        eta_vogels_stm: float = 2e-6,
        plasticity_kwargs: dict | None = None,
    ):
        """Stream continuous words through all 5 HH Cortical Areas with parallel GPU overlap."""
        from .cortex import _STM_KERNEL
        word_ids = np.asarray(word_ids, dtype=np.int32)
        W = len(word_ids)
        dt = self.dt
        kw = plasticity_kwargs or {}
        n_bins_w = int(kw.get("n_bins_w", 15))
        b_steps = int(round(10.0 / dt))
        w_steps = b_steps * n_bins_w
        n_bins_tot = W * n_bins_w
        pre_start = int(kw.get("pre_start", 2))
        pre_bins = int(kw.get("pre_bins", 8))
        teach_end = int(kw.get("teach_end", 13))

        pw1_arr = np.empty(W, dtype=np.int32)
        pw2_arr = np.empty(W, dtype=np.int32)
        pw3_arr = np.empty(W, dtype=np.int32)
        for wi in range(W):
            pw1_arr[wi] = self.prev_word_id if wi == 0 else int(word_ids[wi - 1])
            pw2_arr[wi] = self.prev2_word_id if wi == 0 else (self.prev_word_id if wi == 1 else int(word_ids[wi - 2]))
            if wi == 0:
                pw3_arr[wi] = self.prev3_word_id
            elif wi == 1:
                pw3_arr[wi] = self.prev2_word_id
            elif wi == 2:
                pw3_arr[wi] = self.prev_word_id
            else:
                pw3_arr[wi] = int(word_ids[wi - 3])

        # 1. Queue Areas 1+2 (STM), Area 4a (2,048 Trigram HH), Area 4b (512 4-Gram HH), Area 5 (Semantic HH) CONCURRENTLY!
        to_eval = []
        stm_rates_mx = None
        if self.use_stm:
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
                rec = float(1.0 - np.exp(-(n_bins_w * 0.010) / self.hab_tau_s))
                for wi in range(W):
                    self.input_hab += rec * (1.0 - self.input_hab)
                    wid = int(word_ids[wi])
                    g_val = float(self.input_hab[wid])
                    word_gain[wi] = g_val
                    self.input_hab[wid] = max(0.05, g_val * (1.0 - self.hab_deplete))

            iprm_stm = mx.array(np.array([W, w_steps, pre_bins * b_steps, teach_end * b_steps, b_steps, self.vocab_size, *self.stm_idx_off], dtype=np.int32))
            self.stm_st, self.stm_wG, stm_rates_mx = _STM_KERNEL(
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
            to_eval.extend([self.stm_st, self.stm_wG, stm_rates_mx])

        tri_mx = None
        if self.conj_tri is not None:
            tri_mx = self.conj_tri.run_chunk(pw1_arr, pw2_arr, pw3_arr, do_learn=do_learn, n_bins_w=n_bins_w, sync=False)
            to_eval.extend([self.conj_tri.st, tri_mx])

        g4_mx = None
        if self.conj_4g is not None:
            g4_mx = self.conj_4g.run_chunk(pw1_arr, pw2_arr, pw3_arr, do_learn=do_learn, n_bins_w=n_bins_w, sync=False)
            to_eval.extend([self.conj_4g.st, g4_mx])

        sem_mx = None
        if self.sem_area is not None:
            sem_mx = self.sem_area.run_chunk(
                pw1_arr, pw2_arr, word_ids, do_learn=do_learn, eta_oja=kw.get("eta_oja", 0.008),
                n_bins_w=n_bins_w, pre_bins=pre_bins, sync=False,
            )
            to_eval.extend([self.sem_area.st, self.sem_area.W, sem_mx])

        if to_eval:
            mx.eval(*to_eval)

        # 2. Assemble 3,424-ch 20-ms axonally delayed presynaptic stream & pack compact sparse active lists
        raw_pre = np.zeros((n_bins_tot, N_PRE_5AREA), dtype=np.float32)
        dec_cut = int(kw.get("dec_cut", max(pre_bins + 2, n_bins_w - 5)))
        dec1 = np.exp(-np.arange(n_bins_w, dtype=np.float32) * 10.0 / 90.0) * float(kw.get("dec1_amp", 2.5))
        dec2 = np.exp(-np.arange(n_bins_w, dtype=np.float32) * 10.0 / 120.0) * float(kw.get("dec2_amp", 1.8))
        dec1[dec_cut:] = 0.0
        dec2[dec_cut:] = 0.0
        for wi in range(W):
            b0 = wi * n_bins_w
            p1, p2 = int(pw1_arr[wi]), int(pw2_arr[wi])
            if 0 <= p1 < 256:
                raw_pre[b0:b0 + n_bins_w, p1] = dec1
            if 0 <= p2 < 256:
                raw_pre[b0:b0 + n_bins_w, 256 + p2] = dec2

        if tri_mx is not None:
            raw_pre[:, 512:2560] = np.clip(np.array(tri_mx, dtype=np.float32) / 60.0, 0.0, 2.0) * float(kw.get("tri_amp", 2.20))
        if g4_mx is not None:
            raw_pre[:, 2560:3072] = np.clip(np.array(g4_mx, dtype=np.float32) / 50.0, 0.0, 2.0) * float(kw.get("g4_amp", 2.00))
        if sem_mx is not None:
            sem_r = np.array(sem_mx, dtype=np.float32)
            raw_pre[:, 3072:3328] = np.clip(np.maximum(0.0, sem_r - 5.0) / 45.0, 0.0, 1.5) * 0.45
        if stm_rates_mx is not None:
            stm_r = np.array(stm_rates_mx, dtype=np.float32)
            stm_flat = np.clip(np.maximum(0.0, stm_r.reshape(n_bins_tot, 96) - 2.0) / 45.0, 0.0, 1.0)
            raw_pre[:, 3328:3360] = stm_flat[:, 0:32]
            raw_pre[:, 3360:3376] = stm_flat[:, 64:80]
            raw_pre[:, 3376:3408] = stm_flat[:, 32:64]
            raw_pre[:, 3408:3424] = stm_flat[:, 80:96]

        if W >= 3:
            self.prev3_word_id = int(word_ids[-3])
            self.prev2_word_id = int(word_ids[-2])
            self.prev_word_id = int(word_ids[-1])
        elif W == 2:
            self.prev3_word_id = self.prev_word_id
            self.prev2_word_id = int(word_ids[-2])
            self.prev_word_id = int(word_ids[-1])
        elif W == 1:
            self.prev3_word_id = self.prev2_word_id
            self.prev2_word_id = self.prev_word_id
            self.prev_word_id = int(word_ids[-1])

        delayed_pre = np.empty_like(raw_pre)
        delayed_pre[:2] = self.delay_tail_5
        delayed_pre[2:] = raw_pre[:-2]
        self.delay_tail_5 = raw_pre[-2:].copy()

        bin_cnt, bin_ch, bin_br, bin_val, w_cnt, w_ch, w_br, w_val, w_eta = self._pack_sparse_active(
            delayed_pre, W, n_bins_w, pre_start, pre_bins, do_learn=do_learn,
            eta_max=eta_ltm,
            eta_min=float(kw.get("eta_min", eta_ltm)),
            cons_tau_s=float(kw.get("cons_tau_s", 300.0)),
            cons_inc=float(kw.get("cons_inc", 0.0)),
        )

        # 3. Launch Coalesced Sparse 40-Minicolumn 11-Comp LTM Kernel (+ 160 Dendrite-Targeting Inhibitory HH!)
        targets = self.word_ltm_codes[word_ids]
        tau_nmda_ltm = float(kw.get("tau_NMDA_ltm", SYN_PARAMS.tau_NMDA_fast))
        fprm = np.array([
            dt,
            np.exp(-dt / SYN_PARAMS.tau_AMPA),
            np.exp(-dt / tau_nmda_ltm),
            np.exp(-dt / SYN_PARAMS.tau_GABA),
            0.0012 * (512.0 / NE_MC) * kw.get("pv_scale", 0.60),
            0.0080 * (128.0 / NI_MC) * kw.get("pv_scale", 0.60),
            kw.get("I_bg_e", 6.80),
            0.14,
            kw.get("I_teach", 12.50),
            kw.get("w_max", 0.40),
            kw.get("eta_conj", 1.00),
            kw.get("eta_distal", 2.20),
            kw.get("ampa_gain", 1.40),
            kw.get("nmda_gain", 1.80),
            kw.get("ast_beta", 0.35),
            kw.get("ast_th_hz", 4.5),
            dt / kw.get("ast_tau_ms", 1000.0),
            kw.get("tnf_target", 6.0),
            kw.get("tnf_alpha", 0.02),
            kw.get("dser_gain", 0.0),
            kw.get("eta_exc", 0.010),
            kw.get("exc_max", 0.85),
            kw.get("exc_min", -0.20),
            kw.get("us_v_half", -15.0),
            kw.get("us_v_beta", 5.5),
            kw.get("soma_v_half", -34.0),
            kw.get("soma_v_beta", 2.5),
            kw.get("g_sd_basal", 0.080),
            kw.get("g_sd_obl", 0.080),
            kw.get("g_sd_api", 0.035),
            kw.get("w_max_obl", 0.35),
            kw.get("w_max_api", 0.08),
            kw.get("spk_scale", 0.28),
            kw.get("i_noise_std", 2.2),
            kw.get("res_mix", 1.0),
            kw.get("exc_spk_scale", kw.get("spk_scale", 0.28)),
            kw.get("exc_v_scale", 1.0),
            kw.get("w_conj_to_di", 0.0),
            kw.get("w_di_to_basal", 0.0),
        ], dtype=np.float32)

        burst_th = int(kw.get("burst_th", 5))
        learn_id = 1 if do_learn else 0
        iprm_ltm = mx.array(np.array([W, b_steps, n_bins_w, pre_bins, teach_end, burst_th, pre_start], dtype=np.int32))
        w_out_shape = self.W_5area.shape if do_learn else (1,)
        out_ltm = _LTM11_SPARSE_KERNEL(
            inputs=[
                self.lut, iprm_ltm, mx.array(fprm), self.mc_st_5, self.W_5area,
                self.mc_ibg, mx.array(targets),
                mx.array(bin_cnt), mx.array(bin_ch.reshape(-1)), mx.array(bin_br.reshape(-1)), mx.array(bin_val.reshape(-1)),
                mx.array(w_cnt), mx.array(w_ch.reshape(-1)), mx.array(w_br.reshape(-1)), mx.array(w_val.reshape(-1)), mx.array(w_eta.reshape(-1)),
            ],
            grid=(self.p_ltm * TG_MC, 1, 1), threadgroup=(TG_MC, 1, 1),
            template=[
                ("NE_MC", NE_MC), ("NI_MC", NI_MC), ("NI_DEND", NI_DEND), ("TG_MC", TG_MC),
                ("P_LTM", self.p_ltm), ("NPRE", N_PRE_5AREA),
                ("MAX_ACT", MAX_ACT_BIN), ("MAX_ELIG", MAX_ELIG_W), ("LEARN", learn_id),
            ],
            output_shapes=[self.mc_st_5.shape, w_out_shape, (W, self.n_ltm_e), (W, self.n_ltm_e), (W, self.n_ltm_e)],
            output_dtypes=[mx.float32] * 5,
        )
        self.mc_st_5, W_new, pred_spk, teach_spk, n_plat = out_ltm
        if do_learn:
            self.W_5area = W_new
        if kw.get("return_arrays", True):
            mx.eval(self.mc_st_5, self.W_5area, pred_spk, teach_spk, n_plat)
            return dict(
                pred_spk=np.array(pred_spk, dtype=np.float32),
                teach_spk=np.array(teach_spk, dtype=np.float32),
                n_plateaus=np.array(n_plat, dtype=np.float32),
            )
        mx.eval(self.mc_st_5, self.W_5area)
        return None
