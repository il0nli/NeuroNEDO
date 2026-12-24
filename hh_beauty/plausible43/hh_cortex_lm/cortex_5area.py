"""5-Area Biophysical Multi-Compartment Hodgkin-Huxley Cortical Language Model (Exp 15 Upgraded Kernel).

Upgrades in Exp 15 (incorporating persistent GPT-6.3 audit + Exp 14 error decomposition):
  1. Familiarity-gated, heterogeneous 160 Dendrite-Targeting Inhibitory HH neurons (isDI):
     - Per-conjunctive-axon causal familiarity trace F_j (tau=600s) * fixed sensory reliability
       (1.0 known words, 0.25 ambiguous <unk>) pre-summed once into bin_di_drv.
     - Heterogeneous DI afferent gains [0.65, 0.85, 1.05, 1.25] + I_bg jitter (SD 0.04) + slower
       SST-like dendritic GABA-A decay (tau_GABA_basal = 12-15 ms) -> sustained graded basal shunting.
  2. Mature trigram conditional plasticity (tri_rule_mode = 0/1/2) + split branch learning rates
     (eta_skip2, eta_tri, eta_4g, eta_distal) so trigrams learn full P(w | w_{t-2}, w_{t-1}) without
     basal somatic veto!
  3. Saturating weak-synapse AMPA gain (1 + boost*K/(K+w), zero at w=0) to recover legitimate weak
     predictions without adding tonic wrong-word noise.
  4. Zero-collision 256-channel Area 2 I_CAN Story-Entity Working Memory (repartitioning the existing
     800E+200PV Area 2 neurons into 4x64=256 dedicated channels) + weak apical continuity projection.
  5. Physiological Event-Boundary / Start-of-Story (BOS) circuit: boundary-triggered GABA volley +
     continuous neuromodulatory calcium clearance at <eos> onset, decaying BOS onset trace, and
     boundary-respecting Area 4 conjunctions (BOS + once, BOS + once + upon) without cross-story bleed.
  6. Dynamic Area 4 capacity (2,048/4,096 Trigrams + 512/1,024 4-Grams) with lazy O(active) decay.
"""

import numpy as np
import mlx.core as mx

from .neurons import SYN_PARAMS, pyr_resting_state, pv_resting_state
from .multibranch import _MB_HEADER, N_BRANCH
from .minicolumn_ltm import MultiCoreHHCortex, NE_MC, NI_MC, TG_MC
from .conjunctive_hh import ConjunctiveBTSPHHArea
from .structural_conjunctive_hh import StructuralConjunctiveHHArea
from .semantic_hh import SemanticFeatureHHArea

N_PRE_5AREA = 3424  # Legacy default constant kept for backward compatibility
MAX_ACT_BIN = 240
MAX_ELIG_W = 320
NI_DEND = 4  # 4 explicit dendrite-targeting inhibitory HH neurons per minicolumn (160 total across 40 mc)

_LTM11_SPARSE_SOURCE = """
    const uint tid = thread_position_in_threadgroup.x;
    const uint g = threadgroup_position_in_grid.x;
    const int N_SOM_I = NE_MC + NI_MC;            // 64 + 16 = 80
    const int N_TOT   = NE_MC + NI_MC + NI_DEND;  // 64 + 16 + 4 = 84 (reuses idle lanes 80..83!)
    const device float4* lut4 = (const device float4*)lut;

    threadgroup atomic_int nE_at[4];
    threadgroup atomic_int nI_at[4];
    threadgroup atomic_int nDI_at[4];
    threadgroup float astro_pop_s;
    threadgroup float fr_rel_s;
    threadgroup float tg_conj_drv;

    // Compact per-bin active presynaptic channel list in L1 threadgroup SRAM
    threadgroup int   tg_act_ch[MAX_ACT];
    threadgroup int   tg_act_br[MAX_ACT];
    threadgroup float tg_act_val[MAX_ACT];
    threadgroup int   tg_act_n;

    // Compact per-word pre-onset eligibility list + local consolidated eta + presynaptic maturity
    threadgroup int   tg_el_ch[MAX_ELIG];
    threadgroup int   tg_el_br[MAX_ELIG];
    threadgroup float tg_el_val[MAX_ELIG];
    threadgroup float tg_el_eta[MAX_ELIG];
    threadgroup float tg_el_mat[MAX_ELIG];
    threadgroup int   tg_el_n;
    threadgroup float tg_br_enorm[NBR];

    // Bank-conflict-free [NBR][NE_MC] dendritic SRAM (10.2 KB)
    threadgroup float tg_Vd[NBR][NE_MC];
    threadgroup float tg_gA[NBR][NE_MC];
    threadgroup float tg_gN[NBR][NE_MC];
    threadgroup float tg_vd_pre[NBR][NE_MC];

    const int n_words       = iprm[0];
    const int b_steps       = iprm[1];
    const int n_bins_w      = iprm[2];
    const int pre_bins      = iprm[3];
    const int teach_end     = iprm[4];
    const int burst_th      = iprm[5];
    const int pre_start     = iprm[6];
    const int tri_rule_mode = iprm[7];  // 0=legacy res_mix, 1=smooth fam mix, 2=bounded-efficacy Hebbian on tri/4g
    const int br9_ch0       = iprm[8];  // >=0 enables baseline-subtracted excess association on 256 anterior br9 channels
    const int n_pre_bins    = max(1, pre_bins - pre_start);

    const float dt = fprm[0];
    const float dA = fprm[1], dN = fprm[2], dG = fprm[3];
#ifdef DIVERSE_MC
    const int mt_off = (int)g * 8;
    const float mt_gsd  = mc_type[mt_off + 0];
    const float w_ei_pop = fprm[4] * mc_type[mt_off + 5];
    const float w_ie_pop = fprm[5] * mc_type[mt_off + 5];
    const float I_bg_e = fprm[6], I_bg_i = fprm[7], I_teach = fprm[8];
    const float w_max = fprm[9];
    const float eta_tri = fprm[10];
    const float eta_distal = fprm[11];
    const float ampa_gain = mc_type[mt_off + 1], nmda_gain = mc_type[mt_off + 2];
    const float ast_beta = fprm[14], ast_th_hz = fprm[15], ast_dpop = fprm[16];
    const float tnf_target = fprm[17], tnf_alpha = fprm[18], dser_gain = fprm[19];
    const float eta_exc = fprm[20], exc_max = fprm[21], exc_min = fprm[22];
    const float us_v_half = fprm[23], us_v_beta = fprm[24];
    const float soma_v_half = fprm[25], soma_v_beta = fprm[26];
    const float g_sd_basal = fprm[27] * mt_gsd, g_sd_obl = fprm[28] * mt_gsd, g_sd_api = fprm[29] * mt_gsd;
    const float w_max_obl = fprm[30], w_max_api = fprm[31];
    const float spk_scale = fprm[32];
    const float i_noise_std = mc_type[mt_off + 6];
    const float res_mix = fprm[34];
    const float exc_spk_scale = fprm[35];
    const float exc_v_scale   = fprm[36];
    const float w_conj_to_di  = fprm[37];
    const float w_di_to_basal = fprm[38];
    const float dG_basal      = fprm[39];
    const float eta_skip2     = fprm[40];
    const float eta_4g        = fprm[41];
    const float ampa_wk_boost = mc_type[mt_off + 3];
    const float ampa_wk_K     = fprm[43];
    const float alpha_tri_hebb = fprm[44];
    const float nmda_wk_boost = mc_type[mt_off + 4];
    const float w_prune       = fprm[46];
    const float alpha_bas_hebb = fprm[47];
    const float g_sd_9_in     = fprm[48] * mt_gsd;
    const float br9_alpha     = fprm[49];
    const float br9_base_mult = fprm[50];
    const float br9_gain      = fprm[51];
    const float g_sd_9_eff    = (g_sd_9_in > 0.0f) ? g_sd_9_in : g_sd_api;
    const float mt_br8_sc     = mc_type[mt_off + 7];
#if NBR >= 12
    const float g_sd_10_eff   = (fprm[52] > 0.0f) ? (fprm[52] * mt_gsd) : g_sd_9_eff;
    const float g_sd_11_eff   = (fprm[53] > 0.0f) ? (fprm[53] * mt_gsd) : g_sd_9_eff;
    const float w_prune_api   = fprm[54];
    const float g_ca_bac      = fprm[55];
#else
    const float w_prune_api   = w_prune;
    const float g_ca_bac      = 0.0f;
#endif
#else
    const float w_ei_pop = fprm[4], w_ie_pop = fprm[5];
    const float I_bg_e = fprm[6], I_bg_i = fprm[7], I_teach = fprm[8];
    const float w_max = fprm[9];
    const float eta_tri = fprm[10];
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
    const float exc_spk_scale = fprm[35];
    const float exc_v_scale   = fprm[36];
    const float w_conj_to_di  = fprm[37];
    const float w_di_to_basal = fprm[38];
    const float dG_basal      = fprm[39];  // slower SST-like dendritic GABA-A decay (e.g. 12-15 ms!)
    const float eta_skip2     = fprm[40];  // branch 4 (w_{t-2}) learning multiplier
    const float eta_4g        = fprm[41];  // branch 7 (4-gram) learning multiplier
    const float ampa_wk_boost = fprm[42];  // weak-synapse AMPA gain boost (0 = off)
    const float ampa_wk_K     = fprm[43];  // weak-synapse AMPA half-saturation K
    const float alpha_tri_hebb = fprm[44]; // bounded-efficacy local Hebbian scale (tri_rule_mode == 2/3)
    const float nmda_wk_boost = fprm[45];  // weak-synapse NMDA gain boost (0 = off, strictly 0 at w=0!)
    const float w_prune       = fprm[46];  // microglia-style synaptic pruning threshold (w < w_prune -> 0)
    const float alpha_bas_hebb = fprm[47]; // bounded-efficacy local Hebbian scale on basal/skip2 (mode == 3)
    const float g_sd_9_in     = fprm[48];  // separate branch-9 apical coupling (<=0 falls back to g_sd_api)
    const float br9_alpha     = fprm[49];  // local synaptic conditional-burst trace rate on branch 9
    const float br9_base_mult = fprm[50];  // baseline multiplier for excess association P(S|j) - mult*P(S)
    const float br9_gain      = fprm[51];  // expressed synaptic weight gain for positive excess on branch 9
    const float g_sd_9_eff    = (g_sd_9_in > 0.0f) ? g_sd_9_in : g_sd_api;
#if NBR >= 12
    const float g_sd_10_eff   = (fprm[52] > 0.0f) ? fprm[52] : g_sd_9_eff;
    const float g_sd_11_eff   = (fprm[53] > 0.0f) ? fprm[53] : g_sd_9_eff;
    const float w_prune_api   = fprm[54];
    const float g_ca_bac      = fprm[55];
#else
    const float w_prune_api   = w_prune;
    const float g_ca_bac      = 0.0f;
#endif
#endif

    bool isE  = tid < (uint)NE_MC;
    bool isPV = (tid >= (uint)NE_MC && tid < (uint)N_SOM_I);
    bool isDI = (tid >= (uint)N_SOM_I && tid < (uint)N_TOT);
    const int global_e = (int)g * NE_MC + (int)tid;
    const int tot_e = P_LTM * NE_MC;

#if NBR >= 12
    const int N_BR9 = 320;
#else
    const int N_BR9 = 256;
#endif
    const int mc_w_base = (int)g * NPRE * NE_MC;
    const int mc_w_len  = NPRE * NE_MC;
    const int mc_p9_base = (int)g * N_BR9 * NE_MC;
    const int mc_p9_len  = N_BR9 * NE_MC;
    if (LEARN == 1) {
        for (int s = (int)tid; s < mc_w_len; s += TG_MC) W_out[mc_w_base + s] = W_in[mc_w_base + s];
        if (br9_ch0 >= 0) {
            for (int s = (int)tid; s < mc_p9_len; s += TG_MC) p9_out[mc_p9_base + s] = p9_in[mc_p9_base + s];
        }
    }

    float Vs = 0.0f, m = 0.0f, h = 0.0f, n = 0.0f, pM = 0.0f;
    float gGs = 0.0f, gG_basal = 0.0f, gAi = 0.0f;
    float r_cell = 2.5f;
    float i_exc = 0.0f;
    float i_ou = 0.0f;
    float rho_burst = 0.004f;
    uint rng_st = 0u;
    const float d_ou = metal::fast::exp(-dt / 3.0f);
    const float s_ou = i_noise_std * metal::sqrt(max(0.0f, 1.0f - d_ou * d_ou));

    const int E_SLEN = 12 + 3 * NBR;
    const int MC_SLEN = NE_MC * E_SLEN + (NI_MC + NI_DEND) * 4 + 1;
    const int mc_off = (int)g * MC_SLEN;
    float I_jit = (tid < (uint)N_SOM_I) ? ibg[(int)g * N_SOM_I + (int)tid] : 0.0f;
    float di_gain = 1.0f;
    if (isDI) {
        int di_j = (int)tid - N_SOM_I;
        di_gain = di_prm[(int)g * NI_DEND * 2 + di_j * 2 + 0];
        I_jit   = di_prm[(int)g * NI_DEND * 2 + di_j * 2 + 1];
    }

    if (isE) {
        int off = mc_off + (int)tid * E_SLEN;
        Vs = st_in[off + 0]; m = st_in[off + 1]; h = st_in[off + 2];
        n  = st_in[off + 3]; pM = st_in[off + 4]; gGs = st_in[off + 5];
        r_cell    = st_in[off + 6];
        i_exc     = st_in[off + 7];
        i_ou      = st_in[off + 8];
        rng_st    = as_type<uint>(st_in[off + 9]);
        gG_basal  = st_in[off + 10];
        rho_burst = st_in[off + 11];
        for (int b = 0; b < NBR; b++) {
            tg_Vd[b][tid] = st_in[off + 12 + b];
            tg_gA[b][tid] = st_in[off + 12 + NBR + b];
            tg_gN[b][tid] = st_in[off + 12 + 2 * NBR + b];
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
        for (int r = 0; r < 4; r++) {
            atomic_store_explicit(&nE_at[r], 0, memory_order_relaxed);
            atomic_store_explicit(&nI_at[r], 0, memory_order_relaxed);
            atomic_store_explicit(&nDI_at[r], 0, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

    int step_idx = 0;
#if NBR >= 12
    const float g_sd_tot = 4.0f * g_sd_basal + 4.0f * g_sd_obl + g_sd_api + g_sd_9_eff + g_sd_10_eff + g_sd_11_eff;
    const float d_bap = metal::fast::exp(-dt / 12.0f);
    const float a_mca = 1.0f - metal::fast::exp(-dt / 3.0f);
#else
    const float g_sd_tot = 4.0f * g_sd_basal + 4.0f * g_sd_obl + g_sd_api + g_sd_9_eff;
#endif
    const float dt_h = 0.5f * dt;
    const float g_quiet_d = BR_GLD + BR_GDS;
    const float inv_quiet_d = 1.0f / g_quiet_d;
    const float exp_quiet_d = metal::fast::exp(-dt * g_quiet_d);

    for (int w = 0; w < n_words; w++) {
        int pred_spk = 0;
        int teach_spk = 0;
        float vs_pre_sum = 0.0f;
        uint plat_mask = 0u;
#if NBR >= 12
        float bap_tr = 0.0f, m_ca = 0.0f, h_ca = 1.0f;
#endif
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
                tg_el_mat[idx] = w_elig_mat[off_el];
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
                tg_conj_drv = bin_di_drv[gbin];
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

            if (isDI && w_conj_to_di > 0.0f && tg_conj_drv > 1e-4f) {
                gAi += di_gain * w_conj_to_di * tg_conj_drv;
            }

            // Coalesced sparse synaptic conductance injection + optional weak-synapse AMPA gain
            if (isE && an > 0) {
                float fr = fr_rel_s;
                float a_sc = ampa_gain * fr;
                float n_sc = nmda_gain * fr;
                float drv_A[NBR];
                float drv_N[NBR];
                #pragma unroll
                for (int br = 0; br < NBR; br++) { drv_A[br] = 0.0f; drv_N[br] = 0.0f; }
                for (int idx = 0; idx < an; idx++) {
                    int ch = tg_act_ch[idx];
                    int br = tg_act_br[idx];
                    float r = tg_act_val[idx];
#ifdef DIVERSE_MC
                    if (br == 8) r *= mt_br8_sc;
#endif
                    int w_idx = mc_w_base + ch * NE_MC + (int)tid;
                    float wv = (LEARN == 1) ? W_out[w_idx] : W_in[w_idx];
                    if (wv > 1e-6f) {
                        float a_m, n_m;
                        if (br == 9 && br9_ch0 >= 0) {
                            float wk9 = (wv > 0.0005f) ? (ampa_wk_K / (ampa_wk_K + wv)) : 0.0f;
                            a_m = 1.0f + 0.50f * wk9;
                            n_m = 1.0f + 1.00f * wk9;
                        } else {
                            float wp_loc = (br >= 9) ? w_prune_api : w_prune;
                            float wk_frac = (wv > max(1e-6f, wp_loc)) ? (ampa_wk_K / (ampa_wk_K + wv)) : 0.0f;
                            a_m = (ampa_wk_boost > 0.0f) ? (1.0f + ampa_wk_boost * wk_frac) : 1.0f;
                            n_m = (nmda_wk_boost > 0.0f) ? (1.0f + nmda_wk_boost * wk_frac) : 1.0f;
                        }
                        drv_A[br] = fma(wv * a_m, r, drv_A[br]);
                        drv_N[br] = fma(wv * n_m, r, drv_N[br]);
                    }
                }
                #pragma unroll
                for (int br = 0; br < NBR; br++) {
                    if (drv_A[br] > 1e-6f) tg_gA[br][tid] += drv_A[br] * a_sc;
                    if (drv_N[br] > 1e-6f) tg_gN[br][tid] += drv_N[br] * n_sc;
                }
            }

            bool is_pre = (b >= pre_start && b < pre_bins);
            bool is_teach = (b >= pre_bins && b < teach_end);

            for (int k = 0; k < b_steps; k++) {
                int cur = step_idx & 3;
                int clr = (step_idx + 2) & 3;
                if (tid == 0) {
                    atomic_store_explicit(&nE_at[clr], 0, memory_order_relaxed);
                    atomic_store_explicit(&nI_at[clr], 0, memory_order_relaxed);
                    atomic_store_explicit(&nDI_at[clr], 0, memory_order_relaxed);
                }

                if (isE) {
                    gGs *= dG;
                    gG_basal *= dG_basal;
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
#if NBR >= 12
                        float gb = (br < 4) ? g_sd_basal : ((br < 8) ? g_sd_obl : ((br == 8) ? g_sd_api : ((br == 9) ? g_sd_9_eff : ((br == 10) ? g_sd_10_eff : g_sd_11_eff))));
#else
                        float gb = (br < 4) ? g_sd_basal : ((br < 8) ? g_sd_obl : ((br == 8) ? g_sd_api : g_sd_9_eff));
#endif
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

                    // 10/12-branch active Mg2+-NMDA integration + sustained SST-like basal GABA-A + pre-window Larkum apical Ca2+ BAC-firing!
#if NBR >= 12
                    float g_ca_now = 0.0f;
                    if (is_pre && g_ca_bac > 0.0f) {
                        bap_tr *= d_bap;
                        float V_tuft = max(tg_Vd[9][tid], max(tg_Vd[10][tid], tg_Vd[11][tid]));
                        // Calibrated to real distal apical tuft depolarization (-58..-42 mV -> V_half = -50 mV!)
                        float m_inf = 1.0f / (1.0f + metal::fast::exp(-(V_tuft + 50.0f) / 4.0f));
                        m_ca += a_mca * (m_inf - m_ca);
                        float h_inf = (V_tuft > -44.0f) ? 0.0f : 1.0f;
                        float tau_h = (V_tuft > -44.0f) ? 45.0f : 180.0f;
                        h_ca += (dt / tau_h) * (h_inf - h_ca);
                        g_ca_now = g_ca_bac * m_ca * bap_tr * h_ca;
                    }
#endif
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
#if NBR >= 12
                        float gCab = (br >= 9 && g_ca_now > 1e-6f && vb0 > -58.0f) ? g_ca_now : 0.0f;
#else
                        float gCab = 0.0f;
#endif
                        float vb1;
                        if (ga_b + gn_b + gGb + gCab < 1e-6f) {
                            vb1 = Vinf_quiet + (vb0 - Vinf_quiet) * exp_quiet_d;
                        } else {
                            float gNb = (gn_b > 1e-6f) ? (gn_b * lut_b_nmda(lut4, vb0)) : 0.0f;
                            float gtot_d = g_quiet_d + ga_b + gNb + gGb + gCab;
                            float Vinf_d = (BR_GLD * PYR_EL + (ga_b + gNb) * E_EXC + gCab * 120.0f + BR_GDS * Vs_mid + gGb * E_GABA) / gtot_d;
                            vb1 = Vinf_d + (vb0 - Vinf_d) * metal::fast::exp(-dt * gtot_d);
                        }
                        tg_Vd[br][tid] = vb1;
#if NBR >= 12
                        float gb = (br < 4) ? g_sd_basal : ((br < 8) ? g_sd_obl : ((br == 8) ? g_sd_api : ((br == 9) ? g_sd_9_eff : ((br == 10) ? g_sd_10_eff : g_sd_11_eff))));
#else
                        float gb = (br < 4) ? g_sd_basal : ((br < 8) ? g_sd_obl : ((br == 8) ? g_sd_api : g_sd_9_eff));
#endif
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
                        if (is_pre) {
                            pred_spk++;
#if NBR >= 12
                            bap_tr += 0.65f * (1.0f - bap_tr);
#endif
                        }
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
                    pv_step_tpl<1>(lut4, Vs, h, n, I_bg_i + I_jit, gAi, dt);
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
                    float rho_pre = rho_burst;
                    rho_burst += 0.0010f * (S_obs - rho_burst);
                    float vs_pre_mean = vs_pre_sum / (float)(n_pre_bins * b_steps);
                    float r_vs = 1.0f / (1.0f + metal::fast::exp(-(vs_pre_mean - soma_v_half) / soma_v_beta));

                    float r_guard     = max(r_vs, min(1.0f, (float)pred_spk * spk_scale));
                    float r_intrinsic = max(exc_v_scale * r_vs, min(1.0f, (float)pred_spk * exc_spk_scale));

                    if (eta_exc > 0.0f) {
                        i_exc = clamp(i_exc + eta_exc * (S_obs - r_intrinsic), exc_min, exc_max);
                    }

                    float dser = (dser_gain > 0.0f)
                        ? clamp(1.0f - dser_gain * (r_cell - tnf_target) / max(tnf_target, 0.5f), 0.15f, 1.50f)
                        : 1.0f;

                    float br_rloc[NBR];
                    float br_sc[NBR];
                    float br_wcap[NBR];
                    #pragma unroll
                    for (int br = 0; br < NBR; br++) {
                        br_rloc[br] = 1.0f / (1.0f + metal::fast::exp(-(tg_vd_pre[br][tid] - us_v_half) / us_v_beta));
                        float sc = (br < 4) ? 1.0f
                                 : (br == 4) ? eta_skip2
                                 : (br < 7)  ? eta_tri
                                 : (br == 7) ? eta_4g
                                 : eta_distal;
                        br_sc[br] = sc / tg_br_enorm[br];
                        br_wcap[br] = (br < 4) ? w_max : ((br < 8 || br >= 10) ? w_max_obl : w_max_api);
                    }

                    // Coalesced per-synapse plasticity with per-axon maturity & consolidation
                    for (int idx = 0; idx < el_n_loc; idx++) {
                        int ch = tg_el_ch[idx];
                        int br = tg_el_br[idx];
                        float e = tg_el_val[idx];
                        float eta_loc = tg_el_eta[idx];
                        float mat = tg_el_mat[idx];
                        int w_idx = mc_w_base + ch * NE_MC + (int)tid;
                        float wv = W_out[w_idx];
                        float dw = 0.0f;

                        if (br == 9 && br9_ch0 >= 0 && ch >= br9_ch0 && ch < br9_ch0 + N_BR9) {
                            // Local baseline-subtracted excess association: w* = gain * [P(S_i | j) - base_mult * P(S_i)]_+
                            // Automatically suppresses ubiquitous function words ("the","and","was") to 0 while
                            // learning clean, unvetoed entity->pronoun & entity->entity associations!
                            float x_e = min(1.0f, 1.8f * e);
                            float a_p = br9_alpha * x_e;
                            int p_idx = mc_p9_base + (ch - br9_ch0) * NE_MC + (int)tid;
                            float p_cur = p9_out[p_idx];
                            p_cur = clamp(p_cur + a_p * (S_obs - p_cur), 0.0f, 1.0f);
                            p9_out[p_idx] = p_cur;
                            float excess = p_cur - br9_base_mult * rho_pre;
                            float w_new = clamp(br9_gain * excess, 0.0f, max(br_wcap[9], 0.12f));
                            if (w_new < 0.0005f) w_new = 0.0f;
                            W_out[w_idx] = w_new;
                            continue;
                        }
                        if (tri_rule_mode == 5 && (br <= 8 || br >= 10)) {
                            // Exact local presynaptic cascade metaplasticity: eta_loc = x_u / (c0 + sum x_u)
                            // Converges with zero catastrophic forgetting to w* = w_cap * P(S=1 | j active)!
                            float w_tgt_cap = (br < 4) ? w_max
                                            : (br == 4) ? (0.16f * w_max)
                                            : (br < 7)  ? w_max_obl
                                            : (br == 7) ? (0.72f * w_max_obl)
                                            : (br == 8) ? w_max_api
                                            : (br == 10) ? (0.22f * w_max)
                                            : (0.34f * w_max);
                            dw = min(1.0f, eta_loc) * (w_tgt_cap * S_obs - wv);
                        } else if ((tri_rule_mode == 2 && (br == 5 || br == 6 || br == 7)) || (tri_rule_mode == 3 && br < 8) || (tri_rule_mode == 4 && br <= 8)) {
                            // Local bounded-efficacy Hebbian rule: exact fixed point w* = w_cap * P(S=1 | j active)!
                            float x_e = min(1.0f, 0.65f * e);
                            float cons_sc = eta_loc / max(1e-5f, 0.020f);
                            float w_tgt_cap = (br < 4) ? w_max : ((br == 4) ? (0.30f * w_max) : ((br < 8) ? w_max_obl : w_max_api));
                            float a_base = (br < 4) ? alpha_bas_hebb
                                         : (br == 4) ? (0.55f * alpha_bas_hebb)
                                         : (br < 7)  ? alpha_tri_hebb
                                         : (br == 7) ? (0.85f * alpha_tri_hebb)
                                         : (0.40f * alpha_bas_hebb);
                            dw = (a_base * cons_sc) * x_e * (w_tgt_cap * S_obs - wv);
                        } else {
                            float r_loc = br_rloc[br];
                            float r_guarded = max(r_loc, res_mix * r_guard);
                            float r_use;
                            if (br < 4) {
                                r_use = r_loc;
                            } else if (br >= 9 && tri_rule_mode == 2) {
                                r_use = r_loc;
                            } else if (tri_rule_mode == 1 && (br == 5 || br == 6)) {
                                r_use = mix(r_guarded, r_loc, mat);
                            } else if (tri_rule_mode == 1 && br == 7) {
                                r_use = mix(r_guarded, r_loc, 0.5f * mat);
                            } else {
                                r_use = (res_mix < 0.0f) ? ((br < 7) ? r_loc : max(r_loc, r_guard)) : r_guarded;
                            }
                            float err = S_obs - r_use;
                            float dser_eff = (err > 0.0f) ? dser : 1.0f;
                            dw = (eta_loc * br_sc[br] * err * dser_eff) * e;
                        }
                        float w_new = clamp(wv + dw, 0.0f, br_wcap[br]);
                        float wp_eff = (br >= 9) ? w_prune_api : w_prune;
                        if (wp_eff > 0.0f && w_new < wp_eff && S_obs < 0.5f) w_new = 0.0f;
                        W_out[w_idx] = w_new;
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
        st_out[off + 11] = rho_burst;
        for (int b = 0; b < NBR; b++) {
            st_out[off + 12 + b] = tg_Vd[b][tid];
            st_out[off + 12 + NBR + b] = tg_gA[b][tid];
            st_out[off + 12 + 2 * NBR + b] = tg_gN[b][tid];
        }
    } else if (isPV || isDI) {
        uint j = tid - NE_MC;
        int off = mc_off + NE_MC * E_SLEN + (int)j * 4;
        st_out[off + 0] = Vs; st_out[off + 1] = h; st_out[off + 2] = n; st_out[off + 3] = gAi;
    }
    if (tid == 0) st_out[mc_off + NE_MC * E_SLEN + (NI_MC + NI_DEND) * 4] = astro_pop_s;
"""

_LTM11_SPARSE_KERNEL = mx.fast.metal_kernel(
    name="hh11_ltm_sparse_5area_v4",
    input_names=[
        "lut", "iprm", "fprm", "st_in", "W_in", "p9_in", "ibg", "di_prm", "targets",
        "bin_act_cnt", "bin_act_ch", "bin_act_br", "bin_act_val", "bin_di_drv",
        "w_elig_cnt", "w_elig_ch", "w_elig_br", "w_elig_val", "w_elig_eta", "w_elig_mat",
    ],
    output_names=["st_out", "W_out", "p9_out", "out_pred_spk", "out_teach_spk", "out_n_plateaus"],
    source=_LTM11_SPARSE_SOURCE,
    header=_MB_HEADER,
)

_MB_HEADER_12 = _MB_HEADER + "\n#undef NBR\n#define NBR 12\n"

_LTM13_SEG_KERNEL = mx.fast.metal_kernel(
    name="hh13_ltm_seg_apical_v1",
    input_names=[
        "lut", "iprm", "fprm", "st_in", "W_in", "p9_in", "ibg", "di_prm", "targets",
        "bin_act_cnt", "bin_act_ch", "bin_act_br", "bin_act_val", "bin_di_drv",
        "w_elig_cnt", "w_elig_ch", "w_elig_br", "w_elig_val", "w_elig_eta", "w_elig_mat",
    ],
    output_names=["st_out", "W_out", "p9_out", "out_pred_spk", "out_teach_spk", "out_n_plateaus"],
    source=_LTM11_SPARSE_SOURCE,
    header=_MB_HEADER_12,
)

_MB_HEADER_DIV10 = _MB_HEADER + "\n#define DIVERSE_MC 1\n"
_MB_HEADER_DIV12 = _MB_HEADER_12 + "\n#define DIVERSE_MC 1\n"

_LTM14_DIVERSE_KERNEL = mx.fast.metal_kernel(
    name="hh14_ltm_diverse_10br_v1",
    input_names=[
        "lut", "iprm", "fprm", "mc_type", "st_in", "W_in", "p9_in", "ibg", "di_prm", "targets",
        "bin_act_cnt", "bin_act_ch", "bin_act_br", "bin_act_val", "bin_di_drv",
        "w_elig_cnt", "w_elig_ch", "w_elig_br", "w_elig_val", "w_elig_eta", "w_elig_mat",
    ],
    output_names=["st_out", "W_out", "p9_out", "out_pred_spk", "out_teach_spk", "out_n_plateaus"],
    source=_LTM11_SPARSE_SOURCE,
    header=_MB_HEADER_DIV10,
)

_LTM14_DIVERSE12_KERNEL = mx.fast.metal_kernel(
    name="hh14_ltm_diverse_12br_v1",
    input_names=[
        "lut", "iprm", "fprm", "mc_type", "st_in", "W_in", "p9_in", "ibg", "di_prm", "targets",
        "bin_act_cnt", "bin_act_ch", "bin_act_br", "bin_act_val", "bin_di_drv",
        "w_elig_cnt", "w_elig_ch", "w_elig_br", "w_elig_val", "w_elig_eta", "w_elig_mat",
    ],
    output_names=["st_out", "W_out", "p9_out", "out_pred_spk", "out_teach_spk", "out_n_plateaus"],
    source=_LTM11_SPARSE_SOURCE,
    header=_MB_HEADER_DIV12,
)


class FiveAreaHHCortex(MultiCoreHHCortex):
    """5-Area Biophysical HH Cortex (Exp 15: Familiarity-Gated DI, Mature Trigrams, 256-ch Item STM, BOS)."""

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
        allow_bos: bool = False,
        use_item256: bool = False,
        boundary_circuit: bool = False,
        item_diag_w: float = 0.0,
        p_tri_mc: int = 32,
        p_4g_mc: int = 8,
        min_seen_tri: int = 2,
        min_seen_4g: int = 3,
        structural_conj: bool = False,
        w_nascent_tri: float = 0.50,
        w_nascent_4g: float = 0.35,
        hab_tau_s: float = 15.0,
        hab_deplete: float = 0.35,
        extra_stm_ch: int = 0,
        n_branches: int = 10,
    ):
        self.n_branches = int(n_branches)
        self.use_conj_tri = bool(use_conj_tri)
        self.use_conj_4g = bool(use_conj_4g)
        self.use_semantic = bool(use_semantic)
        self.allow_unk_conj = bool(allow_unk_conj)
        self.allow_bos = bool(allow_bos)
        self.use_item256 = bool(use_item256)
        self.boundary_circuit = bool(boundary_circuit)
        self.item_diag_w = float(item_diag_w)
        self.p_tri_mc = int(p_tri_mc)
        self.p_4g_mc = int(p_4g_mc)
        self.n_tri_ch = self.p_tri_mc * 64
        self.n_4g_ch = self.p_4g_mc * 64
        self.min_seen_tri = int(min_seen_tri)
        self.min_seen_4g = int(min_seen_4g)
        self.structural_conj = bool(structural_conj)
        self.w_nascent_tri = float(w_nascent_tri)
        self.w_nascent_4g = float(w_nascent_4g)

        # Dynamic channel layout (backward-compatible at p_tri_mc=32, p_4g_mc=8 -> N_PRE=3424!)
        self.ch_w1_0, self.ch_w1_1 = 0, 256
        self.ch_w2_0, self.ch_w2_1 = 256, 512
        self.ch_tri_0 = 512
        self.ch_tri_1 = self.ch_tri_0 + self.n_tri_ch
        self.ch_4g_0 = self.ch_tri_1
        self.ch_4g_1 = self.ch_4g_0 + self.n_4g_ch
        self.ch_bank_0 = self.ch_4g_1          # 256-ch bank: Area 2 dedicated 256-ch Item OR Area 5 Semantic
        self.ch_bank_1 = self.ch_bank_0 + 256
        self.ch_stm_0 = self.ch_bank_1         # 96-ch legacy STM (64 ctx + 32 item) + optional BOS onset channel
        self.ch_stm_1 = self.ch_stm_0 + 96 + int(extra_stm_ch)
        self.n_pre_5 = self.ch_stm_1

        ch2br = np.zeros(self.n_pre_5, dtype=np.int32)
        ch2br[0:256] = np.arange(256, dtype=np.int32) // 64
        ch2br[256:512] = 4
        # Split trigrams evenly across oblique branches 5 & 6
        tri_mid = self.ch_tri_0 + self.n_tri_ch // 2
        ch2br[self.ch_tri_0:tri_mid] = 5
        ch2br[tri_mid:self.ch_tri_1] = 6
        ch2br[self.ch_4g_0:self.ch_4g_1] = 7
        # Bank 256: Branch 9 if dedicated Item256, else Branch 7 for legacy Semantic
        ch2br[self.ch_bank_0:self.ch_bank_1] = 9 if self.use_item256 else 7
        # Legacy STM 96-ch: 0..47 -> branch 8 (ctxA+itemA), 48..95 -> branch 9 (ctxB+itemB);
        # When use_item256=True, all 64 ctx channels go to branch 8, and slot ch_stm_0+64 is BOS onset on branch 8!
        if self.use_item256:
            ch2br[self.ch_stm_0:self.ch_stm_0 + 80] = 8
            ch2br[self.ch_stm_0 + 80:self.ch_stm_1] = 9
        else:
            ch2br[self.ch_stm_0:self.ch_stm_0 + 48] = 8
            ch2br[self.ch_stm_0 + 48:self.ch_stm_1] = 9
        self.ch2br = ch2br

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

        # Build dedicated 256-ch Area 2 Item sensory projection (4 pops x 64 groups = 256 words, zero collisions!)
        rng_i = np.random.default_rng(seed + 911)
        self.item_word_perm = rng_i.permutation(vocab_size)
        self.item_inv_perm = np.argsort(self.item_word_perm)
        self.stm_ctx_drive_mx = mx.array(self.stm_word_drive[:self.p_ctx].reshape(-1))
        item256_drive = np.zeros((self.p_item, vocab_size, 64), dtype=np.float32)
        for w in range(vocab_size):
            if w == 0 or w == 1:
                continue  # Do not persist <unk> or <eos> as story-entity items!
            slot = int(self.item_word_perm[w])
            item256_drive[slot // 64, w, slot % 64] = 4.2
        self.stm_item256_drive_mx = mx.array(item256_drive.reshape(-1))
        self.stm_item8_drive_mx = mx.array(self.stm_word_drive[self.p_ctx:].reshape(-1))

        # Heterogeneous DI parameters: 4 gains [0.65, 0.85, 1.05, 1.25] * (1 +- 10% across mc) + I_bg jitter (SD 0.04)
        rng_di = np.random.default_rng(seed + 1501)
        base_gains = np.array([0.65, 0.85, 1.05, 1.25], dtype=np.float32)
        di_p = np.zeros((self.p_ltm, NI_DEND, 2), dtype=np.float32)
        for g in range(self.p_ltm):
            for j in range(NI_DEND):
                di_p[g, j, 0] = base_gains[j] * rng_di.uniform(0.90, 1.10)
                di_p[g, j, 1] = rng_di.normal(0.0, 0.04)
        self.di_prm_het = mx.array(di_p.reshape(-1))
        di_u = np.zeros((self.p_ltm, NI_DEND, 2), dtype=np.float32)
        di_u[:, :, 0] = 1.0
        self.di_prm_uni = mx.array(di_u.reshape(-1))

        if self.structural_conj:
            self.conj_tri = (
                StructuralConjunctiveHHArea(
                    p_cj=self.p_tri_mc, order=2, dt=dt, seed=seed + 211,
                    allow_unk=self.allow_unk_conj, allow_bos=self.allow_bos,
                    w_nascent=self.w_nascent_tri, w_mature_step=0.55,
                )
                if self.use_conj_tri else None
            )
            self.conj_4g = (
                StructuralConjunctiveHHArea(
                    p_cj=self.p_4g_mc, order=3, dt=dt, seed=seed + 317,
                    allow_unk=self.allow_unk_conj, allow_bos=self.allow_bos,
                    w_nascent=self.w_nascent_4g, w_mature_step=0.35,
                )
                if self.use_conj_4g else None
            )
        else:
            self.conj_tri = (
                ConjunctiveBTSPHHArea(
                    p_cj=self.p_tri_mc, order=2, min_seen=self.min_seen_tri, dt=dt,
                    allow_unk=self.allow_unk_conj, allow_bos=self.allow_bos,
                )
                if self.use_conj_tri else None
            )
            self.conj_4g = (
                ConjunctiveBTSPHHArea(
                    p_cj=self.p_4g_mc, order=3, min_seen=self.min_seen_4g, dt=dt,
                    allow_unk=self.allow_unk_conj, allow_bos=self.allow_bos,
                )
                if self.use_conj_4g else None
            )
        self.sem_area = (
            SemanticFeatureHHArea(vocab_size=vocab_size, p_sf=4, dt=dt, seed=seed + 377)
            if self.use_semantic else None
        )
        self.prev3_word_id = -1
        self.bos_trace = 0.0
        self.overflow_bins = 0
        self.overflow_elig = 0
        self.max_act_seen = 0
        self.max_elig_seen = 0
        self.reset_state(reset_weights=True)

    def reset_state(self, reset_weights: bool = False, preserve_i_exc: bool = True):
        super().reset_state(reset_weights=reset_weights)
        if not hasattr(self, "item_word_perm"):
            return
        self.prev_word_id = -1
        self.prev2_word_id = -1
        self.prev3_word_id = -1
        self.bos_trace = 0.0
        self.delay_tail_5 = np.zeros((2, self.n_pre_5), dtype=np.float32)

        Vs0, Vd0, m0, h0, n0, pM0 = pyr_resting_state()
        Vpv0, hpv0, npv0 = pv_resting_state()
        E_SLEN = 12 + 3 * self.n_branches
        MC_SLEN = NE_MC * E_SLEN + (NI_MC + NI_DEND) * 4 + 1
        prev_st = (
            np.array(self.mc_st_5, dtype=np.float32)
            if (not reset_weights and preserve_i_exc and hasattr(self, "mc_st_5"))
            else None
        )
        lst = np.zeros(self.p_ltm * MC_SLEN, dtype=np.float32)
        for g in range(self.p_ltm):
            mc_off = g * MC_SLEN
            for i in range(NE_MC):
                o = mc_off + i * E_SLEN
                lst[o + 0] = Vs0; lst[o + 1] = m0; lst[o + 2] = h0; lst[o + 3] = n0; lst[o + 4] = pM0
                if prev_st is not None:
                    lst[o + 6] = prev_st[o + 6]   # preserve learned r_cell
                    lst[o + 7] = prev_st[o + 7]   # preserve learned frequency-tuned intrinsic excitability i_exc!
                    lst[o + 11] = prev_st[o + 11] # preserve learned rho_burst baseline
                else:
                    lst[o + 6] = 2.5
                    lst[o + 7] = 0.0
                    lst[o + 11] = 0.004
                lst[o + 8] = 0.0
                seed_u32 = np.uint32(((g * NE_MC + i + 1) * 747796405 + self.seed * 2654435761) & 0xFFFFFFFF)
                lst[o + 9] = seed_u32.view(np.float32)
                lst[o + 10] = 0.0
                lst[o + 12:o + 12 + self.n_branches] = Vd0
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
            W0 = np.zeros((self.n_ltm_e, self.n_pre_5), dtype=np.float32)
            W0[:, 0:256] = rng_w.uniform(0.0004, 0.0012, size=(self.n_ltm_e, 256))
            W0[:, 256:self.ch_bank_1] = rng_w.uniform(0.00005, 0.00020, size=(self.n_ltm_e, self.ch_bank_1 - 256))
            W0[:, self.ch_stm_0:self.ch_stm_1] = rng_w.uniform(0.00005, 0.00015, size=(self.n_ltm_e, self.ch_stm_1 - self.ch_stm_0))
            # Optional weak apical continuity projection from dedicated Area 2 Item channel -> matching Area 3 word assembly
            if self.use_item256 and self.item_diag_w > 0.0 and hasattr(self, "word_ltm_codes"):
                for w in range(2, self.vocab_size):
                    ch = self.ch_bank_0 + int(self.item_word_perm[w])
                    W0[self.word_ltm_codes[w] > 0.5, ch] = self.item_diag_w
            W_t = W0.reshape(self.p_ltm, NE_MC, self.n_pre_5).transpose(0, 2, 1).copy()
            self.W_5area = mx.array(W_t.reshape(-1))
            self.n_br9 = 320 if self.n_branches >= 12 else 256
            self.p_br9 = mx.zeros((self.p_ltm * self.n_br9 * NE_MC,), dtype=mx.float32)
            self.consol_c = np.zeros(self.n_pre_5, dtype=np.float32)
            self.consol_t = np.zeros(self.n_pre_5, dtype=np.int32)
            self.fam_f = np.zeros(self.n_pre_5, dtype=np.float32)
            self.fam_t = np.zeros(self.n_pre_5, dtype=np.int32)
            self.word_clock = 0
            self.overflow_bins = 0
            self.overflow_elig = 0
            self.max_act_seen = 0
            self.max_elig_seen = 0
            mx.eval(self.mc_st_5, self.W_5area, self.p_br9)
        else:
            mx.eval(self.mc_st_5)

    def get_W_dense(self) -> np.ndarray:
        """Return dense (n_ltm_e, n_pre_5) view of the transposed minicolumn-major LTM weights."""
        W_t = np.array(self.W_5area, dtype=np.float32).reshape(self.p_ltm, self.n_pre_5, NE_MC)
        return W_t.transpose(0, 2, 1).reshape(self.n_ltm_e, self.n_pre_5)

    def get_i_exc(self) -> np.ndarray:
        """Return per-E-neuron intrinsic somatic excitability bias vector (n_ltm_e,)."""
        E_SLEN = 12 + 3 * N_BRANCH
        MC_SLEN = NE_MC * E_SLEN + (NI_MC + NI_DEND) * 4 + 1
        st = np.array(self.mc_st_5, dtype=np.float32).reshape(self.p_ltm, MC_SLEN)
        return np.concatenate([st[g, :NE_MC * E_SLEN].reshape(NE_MC, E_SLEN)[:, 7] for g in range(self.p_ltm)])

    def _get_sensory_reliability(self, cols: np.ndarray, unk_rel: float) -> np.ndarray:
        """Fixed upstream sensory reliability: 1.0 for known words, unk_rel for <unk>-bearing conjunctive axons."""
        rel = np.ones(len(cols), dtype=np.float32)
        if unk_rel >= 0.999:
            return rel
        if self.conj_tri is not None:
            m_tri = (cols >= self.ch_tri_0) & (cols < self.ch_tri_1)
            if np.any(m_tri):
                cids = cols[m_tri] - self.ch_tri_0
                rel[m_tri] = np.where(self.conj_tri.alloc_has_unk[cids], unk_rel, 1.0)
        if self.conj_4g is not None:
            m_4g = (cols >= self.ch_4g_0) & (cols < self.ch_4g_1)
            if np.any(m_4g):
                cids = cols[m_4g] - self.ch_4g_0
                rel[m_4g] = np.where(self.conj_4g.alloc_has_unk[cids], unk_rel, 1.0)
        return rel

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
        di_fam_gated: bool,
        fam_tau_s: float,
        fam_inc: float,
        unk_rel: float,
        di_4g_scale: float,
        cascade_c0: float = 0.0,
    ):
        """Pack active channels, pre-computed familiarity-scaled DI drive, and causal per-word eligibility."""
        n_bins_tot = W * n_bins_w
        bin_cnt = np.zeros(n_bins_tot, dtype=np.int32)
        bin_ch = np.zeros((n_bins_tot, MAX_ACT_BIN), dtype=np.int32)
        bin_br = np.zeros((n_bins_tot, MAX_ACT_BIN), dtype=np.int32)
        bin_val = np.zeros((n_bins_tot, MAX_ACT_BIN), dtype=np.float32)
        bin_di_drv = np.zeros(n_bins_tot, dtype=np.float32)

        word_dt_s = n_bins_w * 0.010
        dec_f_step = float(np.exp(-word_dt_s / fam_tau_s)) if fam_tau_s > 0.0 else 1.0
        dec_c_step = float(np.exp(-word_dt_s / cons_tau_s)) if cons_inc > 0.0 else 1.0
        ch2br = self.ch2br
        c_tri0, c_tri1 = self.ch_tri_0, self.ch_tri_1
        c_4g0, c_4g1 = self.ch_4g_0, self.ch_4g_1

        nz_b, nz_c = np.nonzero(delayed_pre > 1e-4)
        splits = np.searchsorted(nz_b, np.arange(n_bins_tot + 1))

        # Precompute per-word eligibility lazily in causal word order so bin_di_drv uses strictly PREVIOUS familiarity!
        pre_slice = delayed_pre.reshape(W, n_bins_w, self.n_pre_5)[:, pre_start:pre_bins, :].mean(axis=1)
        ez_w, ez_c = np.nonzero(pre_slice > 1e-4)
        esplits = np.searchsorted(ez_w, np.arange(W + 1))

        if do_learn:
            w_cnt = np.zeros(W, dtype=np.int32)
            w_ch = np.zeros((W, MAX_ELIG_W), dtype=np.int32)
            w_br = np.zeros((W, MAX_ELIG_W), dtype=np.int32)
            w_val = np.zeros((W, MAX_ELIG_W), dtype=np.float32)
            w_eta = np.zeros((W, MAX_ELIG_W), dtype=np.float32)
            w_mat = np.zeros((W, MAX_ELIG_W), dtype=np.float32)
        else:
            z_i = np.zeros(1, dtype=np.int32)
            z_f = np.zeros(1, dtype=np.float32)

        for wi in range(W):
            t_now = self.word_clock
            # 1) Pack this word's n_bins_w active bins & compute shared DI drive using PREVIOUS familiarity fam_f
            b_start = wi * n_bins_w
            for lb in range(n_bins_w):
                gb = b_start + lb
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

                    # Compute shared DI drive from Area 4 conjunctive channels (strictly causal prior familiarity!)
                    m_tri = (cols >= c_tri0) & (cols < c_tri1)
                    m_4g = (cols >= c_4g0) & (cols < c_4g1)
                    if np.any(m_tri) or np.any(m_4g):
                        if di_fam_gated:
                            drv = 0.0
                            if np.any(m_tri):
                                tc = cols[m_tri]
                                dt_w = t_now - self.fam_t[tc]
                                f_prev = self.fam_f[tc] * (dec_f_step ** dt_w)
                                rel = self._get_sensory_reliability(tc, unk_rel)
                                drv += float(np.sum(f_prev * rel * vals[m_tri]))
                            if np.any(m_4g):
                                qc = cols[m_4g]
                                dt_w = t_now - self.fam_t[qc]
                                f_prev = self.fam_f[qc] * (dec_f_step ** dt_w)
                                rel = self._get_sensory_reliability(qc, unk_rel)
                                drv += float(di_4g_scale * np.sum(f_prev * rel * vals[m_4g]))
                            bin_di_drv[gb] = drv
                        else:
                            bin_di_drv[gb] = float(np.sum(vals[m_tri]) + np.sum(vals[m_4g]))

            # 2) Pack eligibility & update lazy consolidation + familiarity AFTER pre-window (strictly causal!)
            es0, es1 = int(esplits[wi]), int(esplits[wi + 1])
            if es1 > es0:
                cols = ez_c[es0:es1]
                vals = pre_slice[wi, cols]
                n_raw = len(cols)
                if n_raw > self.max_elig_seen:
                    self.max_elig_seen = n_raw
                if n_raw > MAX_ELIG_W:
                    self.overflow_elig += 1
                    top = np.argpartition(-vals, MAX_ELIG_W)[:MAX_ELIG_W]
                    cols = cols[top]; vals = vals[top]

                # Lazy decay for active axons only (O(active), ~45 floats instead of 3,424+)
                dt_f = t_now - self.fam_t[cols]
                f_prev = self.fam_f[cols] * (dec_f_step ** dt_f)
                rel = self._get_sensory_reliability(cols, unk_rel)
                mat_prev = f_prev * rel

                if do_learn:
                    n_k = len(cols)
                    w_cnt[wi] = n_k
                    w_ch[wi, :n_k] = cols
                    w_br[wi, :n_k] = ch2br[cols]
                    w_val[wi, :n_k] = vals
                    w_mat[wi, :n_k] = mat_prev
                    if cascade_c0 > 0.0:
                        x_u = np.minimum(1.0, 0.65 * vals)
                        self.consol_c[cols] = self.consol_c[cols] + x_u
                        w_eta[wi, :n_k] = x_u / (cascade_c0 + self.consol_c[cols])
                        self.consol_t[cols] = t_now
                    elif cons_inc > 0.0:
                        dt_c = t_now - self.consol_t[cols]
                        c_act = self.consol_c[cols] * (dec_c_step ** dt_c)
                        w_eta[wi, :n_k] = eta_min + (eta_max - eta_min) * (1.0 - c_act)
                        act_u = np.minimum(1.0, vals * 0.5)
                        self.consol_c[cols] = c_act + cons_inc * act_u * (1.0 - c_act)
                        self.consol_t[cols] = t_now
                    else:
                        w_eta[wi, :n_k] = eta_max

                    # Update presynaptic familiarity AFTER computing this word's pre-window drive & maturity
                    if fam_inc > 0.0:
                        x_f = np.minimum(1.0, 2.0 * vals)
                        self.fam_f[cols] = f_prev + fam_inc * x_f * (1.0 - f_prev)
                        self.fam_t[cols] = t_now

            if do_learn:
                self.word_clock += 1

        if not do_learn:
            return bin_cnt, bin_ch, bin_br, bin_val, bin_di_drv, z_i, z_i, z_i, z_f, z_f, z_f
        return bin_cnt, bin_ch, bin_br, bin_val, bin_di_drv, w_cnt, w_ch, w_br, w_val, w_eta, w_mat

    def run_chunk(
        self,
        word_ids: np.ndarray,
        do_learn: bool = True,
        eta_ltm: float = 0.016,
        eta_vogels_stm: float = 2e-6,
        plasticity_kwargs: dict | None = None,
    ):
        """Stream continuous words through all 5 HH Cortical Areas with parallel GPU overlap."""
        from .cortex import _STM_KERNEL, _STM_EXP15_KERNEL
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

        # Build causal context history (respecting story boundaries when boundary_circuit/allow_bos is enabled!)
        pw1_arr = np.empty(W, dtype=np.int32)
        pw2_arr = np.empty(W, dtype=np.int32)
        pw3_arr = np.empty(W, dtype=np.int32)
        bos_onset_arr = np.zeros(W, dtype=np.float32)
        p1, p2, p3 = self.prev_word_id, self.prev2_word_id, self.prev3_word_id
        bos_tr = self.bos_trace
        bos_dec = float(np.exp(-(n_bins_w * 0.010) / 0.30))  # ~300 ms story-onset phase decay
        for wi in range(W):
            if self.boundary_circuit or self.allow_bos:
                # Prevent cross-story conjunctions: older context beyond <eos>=1 is silenced!
                eff_p1 = p1
                eff_p2 = -1 if (p1 == 1) else p2
                eff_p3 = -1 if (p1 == 1 or p2 == 1) else p3
                pw1_arr[wi] = eff_p1
                pw2_arr[wi] = eff_p2
                pw3_arr[wi] = eff_p3
            else:
                pw1_arr[wi] = p1
                pw2_arr[wi] = p2
                pw3_arr[wi] = p3
            bos_onset_arr[wi] = bos_tr
            w_cur = int(word_ids[wi])
            p3, p2, p1 = p2, p1, w_cur
            bos_tr = 1.0 if (w_cur == 1) else (bos_tr * bos_dec)
        self.prev_word_id, self.prev2_word_id, self.prev3_word_id = p1, p2, p3
        self.bos_trace = bos_tr

        # 1. Queue Areas 1+2 (STM), Area 4a (Trigram HH), Area 4b (4-Gram HH), Area 5 (Semantic HH) CONCURRENTLY!
        to_eval = []
        stm_rates_mx = None
        stm_ctx_mx = None
        stm_item_mx = None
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
                prm[k, 13] = kw.get("item_stp_U", c["stp_U"]) if k >= self.p_ctx else c["stp_U"]
                prm[k, 14] = dt / (kw.get("item_stp_tau_ms", c["stp_tau_rec_ms"]) if k >= self.p_ctx else c["stp_tau_rec_ms"])
                prm[k, 15] = dt

            word_gain = np.ones(W, dtype=np.float32)
            if self.item_habituation:
                rec = float(1.0 - np.exp(-(n_bins_w * 0.010) / self.hab_tau_s))
                for wi in range(W):
                    self.input_hab += rec * (1.0 - self.input_hab)
                    wid = int(word_ids[wi])
                    g_val = float(self.input_hab[wid])
                    word_gain[wi] = g_val
                    if self.boundary_circuit and wid == 1:
                        # Story boundary restores baseline item sensitivity naturally
                        self.input_hab += 0.50 * (1.0 - self.input_hab)
                    else:
                        self.input_hab[wid] = max(0.05, g_val * (1.0 - self.hab_deplete))

            iprm_stm = mx.array(np.array([W, w_steps, pre_bins * b_steps, teach_end * b_steps, b_steps, self.vocab_size, *self.stm_idx_off], dtype=np.int32))
            if self.use_item256 or self.boundary_circuit:
                ngrp_it = 64 if self.use_item256 else self.n_grp
                it_drv_mx = self.stm_item256_drive_mx if self.use_item256 else self.stm_item8_drive_mx
                self.stm_st, self.stm_wG, stm_ctx_mx, stm_item_mx = _STM_EXP15_KERNEL(
                    inputs=[
                        self.lut, mx.array(prm), iprm_stm, self.stm_st, self.stm_wG,
                        self.stm_ptrs, self.stm_idx, self.stm_ibg, self.stm_dcan,
                        mx.array(word_ids), self.stm_ctx_drive_mx, it_drv_mx, mx.array(word_gain),
                    ],
                    grid=(self.p_tot * self.stm_tg, 1, 1), threadgroup=(self.stm_tg, 1, 1),
                    template=[
                        ("NE", self.stm_ne), ("NI", self.stm_ni), ("TG", self.stm_tg),
                        ("SLEN", self.stm_slen), ("PLEN", self.stm_plen),
                        ("P_CTX", self.p_ctx), ("P_ITEM", self.p_item),
                        ("NGRP_CTX", self.n_grp), ("NGRP_ITEM", ngrp_it),
                        ("MAX_NGRP", max(self.n_grp, ngrp_it)),
                        ("BND_CLEAR", 1 if self.boundary_circuit else 0),
                    ],
                    output_shapes=[
                        self.stm_st.shape, self.stm_wG.shape,
                        (n_bins_tot, self.p_ctx, self.n_grp),
                        (n_bins_tot, self.p_item, ngrp_it),
                    ],
                    output_dtypes=[mx.float32] * 4,
                )
                to_eval.extend([self.stm_st, self.stm_wG, stm_ctx_mx, stm_item_mx])
            else:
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

        conj_ampa = float(kw.get("conj_g_ampa_in", 0.028))
        conj_nmda = float(kw.get("conj_g_nmda_in", 0.085))
        conj_nmda_4g = float(kw.get("conj_g_nmda_4g", conj_nmda))
        conj_tau_nmda = float(kw.get("conj_tau_nmda_ms", 100.0))
        conj_ibg = float(kw.get("conj_I_bg_e", 1.0))
        recycle_th = float(kw.get("recycle_th", 0.0)) if do_learn else 0.0
        recycle_th_4g = float(kw.get("recycle_th_4g", recycle_th * 0.25)) if do_learn else 0.0
        grace_words = int(kw.get("recycle_grace_words", 4000))
        dec_f_rec = float(np.exp(-(n_bins_w * 0.010) / float(kw.get("fam_tau_s", 600.0))))
        recycled_global_chs: list[int] = []
        tri_mx = None
        if self.conj_tri is not None:
            fam_tri = None
            if recycle_th > 0.0 and self.conj_tri.n_allocated >= self.conj_tri.n_conj:
                sl = slice(self.ch_tri_0, self.ch_tri_1)
                fam_tri = self.fam_f[sl] * (dec_f_rec ** (self.word_clock - self.fam_t[sl]))
            tri_mx = self.conj_tri.run_chunk(
                pw1_arr, pw2_arr, pw3_arr, do_learn=do_learn,
                I_bg_e=conj_ibg, g_ampa_in=conj_ampa, g_nmda_in=conj_nmda, tau_nmda_ms=conj_tau_nmda,
                n_bins_w=n_bins_w, sync=False,
                fam_f=fam_tri, recycle_th=recycle_th, word_clock=self.word_clock, grace_words=grace_words,
            )
            if self.conj_tri.last_recycled_cids:
                recycled_global_chs.extend(self.ch_tri_0 + cid for cid in self.conj_tri.last_recycled_cids)
            to_eval.extend([self.conj_tri.st, tri_mx])

        g4_mx = None
        if self.conj_4g is not None:
            fam_4g = None
            if recycle_th_4g > 0.0 and self.conj_4g.n_allocated >= self.conj_4g.n_conj:
                sl = slice(self.ch_4g_0, self.ch_4g_1)
                fam_4g = self.fam_f[sl] * (dec_f_rec ** (self.word_clock - self.fam_t[sl]))
            g4_mx = self.conj_4g.run_chunk(
                pw1_arr, pw2_arr, pw3_arr, do_learn=do_learn,
                g_ampa_in=conj_ampa, g_nmda_in=conj_nmda_4g, tau_nmda_ms=conj_tau_nmda,
                n_bins_w=n_bins_w, sync=False,
                fam_f=fam_4g, recycle_th=recycle_th_4g, word_clock=self.word_clock, grace_words=grace_words,
            )
            if self.conj_4g.last_recycled_cids:
                recycled_global_chs.extend(self.ch_4g_0 + cid for cid in self.conj_4g.last_recycled_cids)
            to_eval.extend([self.conj_4g.st, g4_mx])

        sem_mx = None
        if self.sem_area is not None and not self.use_item256:
            sem_mx = self.sem_area.run_chunk(
                pw1_arr, pw2_arr, word_ids, do_learn=do_learn, eta_oja=kw.get("eta_oja", 0.008),
                n_bins_w=n_bins_w, pre_bins=pre_bins, sync=False,
            )
            to_eval.extend([self.sem_area.st, self.sem_area.W, sem_mx])

        if to_eval:
            mx.eval(*to_eval)

        # 2. Assemble 20-ms axonally delayed presynaptic stream & pack compact sparse active lists
        raw_pre = np.zeros((n_bins_tot, self.n_pre_5), dtype=np.float32)
        dec_cut = int(kw.get("dec_cut", max(pre_bins + 2, n_bins_w - 5)))
        dec1 = np.exp(-np.arange(n_bins_w, dtype=np.float32) * 10.0 / 90.0) * float(kw.get("dec1_amp", 2.5))
        dec2 = np.exp(-np.arange(n_bins_w, dtype=np.float32) * 10.0 / 120.0) * float(kw.get("dec2_amp", 1.8))
        dec1[dec_cut:] = 0.0
        dec2[dec_cut:] = 0.0
        for wi in range(W):
            b0 = wi * n_bins_w
            p1_i, p2_i = int(pw1_arr[wi]), int(pw2_arr[wi])
            if 0 <= p1_i < 256:
                raw_pre[b0:b0 + n_bins_w, p1_i] = dec1
            if 0 <= p2_i < 256:
                raw_pre[b0:b0 + n_bins_w, 256 + p2_i] = dec2
            if self.boundary_circuit and bos_onset_arr[wi] > 0.05:
                # Decaying BOS Story-Onset phase population signal on dedicated Branch-8 slot
                raw_pre[b0:b0 + dec_cut, self.ch_stm_0 + 64] = bos_onset_arr[wi] * 1.2

        if tri_mx is not None:
            raw_pre[:, self.ch_tri_0:self.ch_tri_1] = np.clip(np.array(tri_mx, dtype=np.float32) / 60.0, 0.0, 2.0) * float(kw.get("tri_amp", 2.20))
        if g4_mx is not None:
            raw_pre[:, self.ch_4g_0:self.ch_4g_1] = np.clip(np.array(g4_mx, dtype=np.float32) / 50.0, 0.0, 2.0) * float(kw.get("g4_amp", 2.00))
        if sem_mx is not None and not self.use_item256:
            sem_r = np.array(sem_mx, dtype=np.float32)
            raw_pre[:, self.ch_bank_0:self.ch_bank_1] = np.clip(np.maximum(0.0, sem_r - 5.0) / 45.0, 0.0, 1.5) * 0.45

        if stm_ctx_mx is not None and stm_item_mx is not None:
            ctx_r = np.array(stm_ctx_mx, dtype=np.float32).reshape(n_bins_tot, 64)
            ctx_n = np.clip(np.maximum(0.0, ctx_r - 2.0) / 45.0, 0.0, 1.0)
            if self.use_item256:
                raw_pre[:, self.ch_stm_0:self.ch_stm_0 + 64] = ctx_n
                it_r = np.array(stm_item_mx, dtype=np.float32).reshape(n_bins_tot, 256)
                item_scale = float(kw.get("item256_amp", 0.90))
                raw_pre[:, self.ch_bank_0:self.ch_bank_1] = np.clip(np.maximum(0.0, it_r - 2.0) / 45.0, 0.0, 1.2) * item_scale
            else:
                it_r = np.array(stm_item_mx, dtype=np.float32).reshape(n_bins_tot, 32)
                it_n = np.clip(np.maximum(0.0, it_r - 2.0) / 45.0, 0.0, 1.0)
                raw_pre[:, self.ch_stm_0:self.ch_stm_0 + 32] = ctx_n[:, 0:32]
                raw_pre[:, self.ch_stm_0 + 32:self.ch_stm_0 + 48] = it_n[:, 0:16]
                raw_pre[:, self.ch_stm_0 + 48:self.ch_stm_0 + 80] = ctx_n[:, 32:64]
                raw_pre[:, self.ch_stm_0 + 80:self.ch_stm_0 + 96] = it_n[:, 16:32]
        elif stm_rates_mx is not None:
            stm_r = np.array(stm_rates_mx, dtype=np.float32)
            stm_flat = np.clip(np.maximum(0.0, stm_r.reshape(n_bins_tot, 96) - 2.0) / 45.0, 0.0, 1.0)
            raw_pre[:, self.ch_stm_0:self.ch_stm_0 + 32] = stm_flat[:, 0:32]
            raw_pre[:, self.ch_stm_0 + 32:self.ch_stm_0 + 48] = stm_flat[:, 64:80]
            raw_pre[:, self.ch_stm_0 + 48:self.ch_stm_0 + 80] = stm_flat[:, 32:64]
            raw_pre[:, self.ch_stm_0 + 80:self.ch_stm_0 + 96] = stm_flat[:, 80:96]

        delayed_pre = np.empty_like(raw_pre)
        delayed_pre[:2] = self.delay_tail_5
        delayed_pre[2:] = raw_pre[:-2]
        self.delay_tail_5 = raw_pre[-2:].copy()

        di_fam_gated = bool(kw.get("di_fam_gated", False))
        bin_cnt, bin_ch, bin_br, bin_val, bin_di_drv, w_cnt, w_ch, w_br, w_val, w_eta, w_mat = self._pack_sparse_active(
            delayed_pre, W, n_bins_w, pre_start, pre_bins, do_learn=do_learn,
            eta_max=eta_ltm,
            eta_min=float(kw.get("eta_min", eta_ltm)),
            cons_tau_s=float(kw.get("cons_tau_s", 300.0)),
            cons_inc=float(kw.get("cons_inc", 0.0)),
            di_fam_gated=di_fam_gated,
            fam_tau_s=float(kw.get("fam_tau_s", 600.0)),
            fam_inc=float(kw.get("fam_inc", 0.18 if (di_fam_gated or kw.get("tri_rule_mode", 0) == 1) else 0.0)),
            unk_rel=float(kw.get("unk_rel", 0.25 if di_fam_gated else 1.0)),
            di_4g_scale=float(kw.get("di_4g_scale", 0.35)),
        )

        # 3. Launch Coalesced Sparse 40-Minicolumn 11-Comp LTM Kernel (+ 160 Heterogeneous DI HH!)
        targets = self.word_ltm_codes[word_ids]
        tau_nmda_ltm = float(kw.get("tau_NMDA_ltm", SYN_PARAMS.tau_NMDA_fast))
        tau_gaba_basal = float(kw.get("tau_GABA_basal", SYN_PARAMS.tau_GABA))
        eta_conj_def = float(kw.get("eta_conj", 1.00))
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
            kw.get("eta_tri", eta_conj_def),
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
            np.exp(-dt / tau_gaba_basal),
            kw.get("eta_skip2", eta_conj_def),
            kw.get("eta_4g", eta_conj_def),
            kw.get("ampa_weak_boost", 0.0),
            kw.get("ampa_weak_K", 0.015),
            kw.get("alpha_tri_hebb", 0.08),
            kw.get("nmda_weak_boost", 0.0),
            kw.get("w_prune", 0.0),
            kw.get("alpha_bas_hebb", 0.05),
            kw.get("g_sd_9", 0.0),
            kw.get("br9_alpha", 0.015),
            kw.get("br9_base_mult", 1.12),
            kw.get("br9_gain", 1.60),
        ], dtype=np.float32)

        burst_th = int(kw.get("burst_th", 5))
        tri_rule_mode = int(kw.get("tri_rule_mode", 0))
        br9_ch0 = int(kw.get("br9_ch0", -1))
        learn_id = 1 if do_learn else 0
        di_prm_mx = self.di_prm_het if kw.get("di_het", False) else self.di_prm_uni
        iprm_ltm = mx.array(np.array([W, b_steps, n_bins_w, pre_bins, teach_end, burst_th, pre_start, tri_rule_mode, br9_ch0], dtype=np.int32))
        w_out_shape = self.W_5area.shape if do_learn else (1,)
        p9_in_mx = self.p_br9 if (br9_ch0 >= 0) else mx.zeros((1,), dtype=mx.float32)
        p9_out_shape = self.p_br9.shape if (do_learn and br9_ch0 >= 0) else (1,)
        out_ltm = _LTM11_SPARSE_KERNEL(
            inputs=[
                self.lut, iprm_ltm, mx.array(fprm), self.mc_st_5, self.W_5area, p9_in_mx,
                self.mc_ibg, di_prm_mx, mx.array(targets),
                mx.array(bin_cnt), mx.array(bin_ch.reshape(-1)), mx.array(bin_br.reshape(-1)), mx.array(bin_val.reshape(-1)), mx.array(bin_di_drv),
                mx.array(w_cnt), mx.array(w_ch.reshape(-1)), mx.array(w_br.reshape(-1)), mx.array(w_val.reshape(-1)), mx.array(w_eta.reshape(-1)), mx.array(w_mat.reshape(-1)),
            ],
            grid=(self.p_ltm * TG_MC, 1, 1), threadgroup=(TG_MC, 1, 1),
            template=[
                ("NE_MC", NE_MC), ("NI_MC", NI_MC), ("NI_DEND", NI_DEND), ("TG_MC", TG_MC),
                ("P_LTM", self.p_ltm), ("NPRE", self.n_pre_5),
                ("MAX_ACT", MAX_ACT_BIN), ("MAX_ELIG", MAX_ELIG_W), ("LEARN", learn_id),
            ],
            output_shapes=[self.mc_st_5.shape, w_out_shape, p9_out_shape, (W, self.n_ltm_e), (W, self.n_ltm_e), (W, self.n_ltm_e)],
            output_dtypes=[mx.float32] * 6,
        )
        self.mc_st_5, W_new, p9_new, pred_spk, teach_spk, n_plat = out_ltm
        if do_learn and br9_ch0 >= 0:
            self.p_br9 = p9_new
        if do_learn:
            if recycled_global_chs:
                # Microglia synaptic pruning of stale recycled conjunctive neurons' outgoing LTM columns!
                W_3d = W_new.reshape(self.p_ltm, self.n_pre_5, NE_MC)
                ch_arr = mx.array(np.array(recycled_global_chs, dtype=np.int32))
                mask = mx.ones((1, self.n_pre_5, 1), dtype=mx.float32)
                # Zero out only recycled channels via scatter/indexing
                m_np = np.ones((1, self.n_pre_5, 1), dtype=np.float32)
                m_np[0, recycled_global_chs, 0] = 0.0
                W_new = (W_3d * mx.array(m_np)).reshape(-1)
                self.fam_f[recycled_global_chs] = 0.0
                self.fam_t[recycled_global_chs] = self.word_clock
                self.consol_c[recycled_global_chs] = 0.0
                self.consol_t[recycled_global_chs] = self.word_clock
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
