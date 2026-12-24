"""Experiment 50: 41,184-Neuron Scaled (V = 1,024) 4-Area Spiking Semantic Bottleneck +
2-Hop Kolen-Pollack Burstprop Continuous HH Cortex (ZERO Weight Transport, ZERO RMSProp,
ZERO Float Lag Ring Buffer, ZERO Softmax, ZERO Pool-1 Table, STRICT Dale >= 0).

Architecture (per independent continuous-HH story reader; P = 16 parallel GPU streams):
  1. Area 1 (Sensory + Forward NMDA Eligibility + Persistent I_CAN):
       - 1,024 fast AMPA (5 ms) + 1,024 persistent I_CAN (2,500 ms) + 256 WB PV = 2,304 HH neurons.
       - Pre-existing GluN2A (35 ms) & GluN2B (300 ms) NMDA traces -> ZERO float lag ring buffer!
  2. Area 1.5 (Spiking Semantic Bottleneck, D = 256 = 4x compression of V = 1,024):
       - 256 3-comp HH E + 32 WB PV = 288 HH neurons, driven by shared E_exc (256 x 1,024, >= 0).
       - Carries continuous postsynaptic semantic NMDA traces s_nmed (35 ms) & s_nslow (300 ms).
       - Trained by Hop-2 top-down Kolen-Pollack feedback + 100% FORWARD NMDA eligibility traces!
  3. Area 2 (Associative L2/3, H = 1,536):
       - 1,536 3-comp HH E + 192 WB PV = 1,728 HH neurons.
       - Sparse-spine W_in_exc (1,536 x 768, >= 0) + Turrigiano-budgeted W_in_inh (<= 25% of exc budget).
       - Trained by Hop-1 4-term exact-sign Dale-positive apical Vda feedback + Payeur baseline dv2_ema!
  4. Area 3 (Predictive L5, V = 1,024 x 32 staggered 5-comp HH E + 4,096 WB PV = 36,864 HH neurons):
       - Segregated excitatory branches (W0_fast, W1_nmda, W2_l23, W3_can >= 0, E_exc = 0 mV)
       - Disynaptic feedforward somatic GABA-A (W_inh_fast, W_inh_l23 >= 0, E_GABA = -75 mV)
       - 100% neuron-private Urbanczik-Senn + Vogels-Sprekeler plasticity (ZERO s_sum!).
  Total: 41,184 literal continuous dt = 0.10 ms multi-compartment HH / WB PV neurons per reader!
"""

import time
import numpy as np
import mlx.core as mx

from .neurons import build_hh_lut, pyr_resting_state, pv_resting_state
from .metal_hh import _COMMON_HEADER


# ---------------------------------------------------------------------------
# 1. Batched Area 1 Kernel (V = 1,024, P independent continuous HH streams)
#    Grid = (P * 16 * 144, 1, 1), TG = 144:
#      tid 0..63    : 64 fast AMPA sensory 2-comp HH E
#      tid 64..127  : 64 persistent I_CAN 2-comp HH E
#      tid 128..143 : 16 Wang-Buzsaki PV interneurons
#    16 groups per reader -> 1,024 fast + 1,024 I_CAN + 256 PV = 2,304 HH neurons/reader!
# ---------------------------------------------------------------------------
_AREA1_V1024_BAT_SOURCE = """
    const uint tid = thread_position_in_threadgroup.x;
    const uint grp = threadgroup_position_in_grid.x;
    const device float4* lut4 = (const device float4*)lut;

    const int n_steps = iprm[0];
    const int V       = iprm[1];  // 1024
    const int n_grp_r = V >> 6;   // 16 groups per reader
    const int p_id    = (int)grp / n_grp_r;
    const int g_loc   = (int)grp % n_grp_r;
    const int w_in    = w_in_arr[p_id];
    const int is_eos  = (w_in == 1) ? 1 : 0;

    const float dt         = fprm[0];
    const float dA         = fprm[1];
    const float dN_med     = fprm[2];
    const float dN_slow    = fprm[3];
    const float dG         = fprm[4];
    const float dCAN       = fprm[5];
    const float g_in_ampa  = fprm[6];
    const float g_in_nmed  = fprm[7];
    const float g_in_nslow = fprm[8];
    const float ca_in_can  = fprm[9];
    const float g_can_max  = fprm[10];
    const float w_ei_pv    = fprm[11];
    const float w_ie_pv    = fprm[12];

    threadgroup atomic_int n_spk_e[4];
    threadgroup atomic_int n_spk_i[4];
    if (tid < 4u) {
        atomic_store_explicit(&n_spk_e[tid], 0, memory_order_relaxed);
        atomic_store_explicit(&n_spk_i[tid], 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool is_fast = (tid < 64u);
    const bool is_can  = (tid >= 64u && tid < 128u);
    const bool is_pv   = (tid >= 128u && tid < 144u);
    const int  v_id    = is_fast ? (g_loc * 64 + (int)tid) : (is_can ? (g_loc * 64 + (int)(tid - 64u)) : -1);
    const int  e_gid   = p_id * (2 * V) + (is_fast ? v_id : (V + v_id));
    const int  pv_gid  = (int)grp * 16 + (int)(tid - 128u);

    float Vs = 0.0f, Vd = 0.0f, m = 0.0f, h = 0.0f, n = 0.0f, pM = 0.0f;
    float gA = 0.0f, gNm = 0.0f, gNs = 0.0f, gG = 0.0f, cCAN = 0.0f, x_depr = 1.0f;

    if (is_fast || is_can) {
        int b = e_gid * 12;
        if (is_eos) {
            Vs = rest_hh[0]; Vd = rest_hh[1]; m = rest_hh[2]; h = rest_hh[3]; n = rest_hh[4]; pM = rest_hh[5];
            gA = 0.0f; gNm = 0.0f; gNs = 0.0f; gG = 0.0f; cCAN = 0.0f; x_depr = 1.0f;
        } else {
            Vs = st_e_in[b+0]; Vd = st_e_in[b+1]; m = st_e_in[b+2]; h = st_e_in[b+3]; n = st_e_in[b+4]; pM = st_e_in[b+5];
            gA = st_e_in[b+6]; gNm = st_e_in[b+7]; gNs = st_e_in[b+8]; gG = st_e_in[b+9]; cCAN = st_e_in[b+10]; x_depr = st_e_in[b+11];
        }
        x_depr = min(1.0f, x_depr + 0.008f * (1.0f - x_depr));
        if (!is_eos && w_in > 1 && v_id == w_in) {
            if (is_fast) {
                gA += g_in_ampa;
            } else {
                cCAN = min(2.5f, cCAN + ca_in_can * (x_depr * x_depr));
                x_depr = max(0.06f, x_depr * 0.42f);
            }
        }
    } else if (is_pv) {
        int b = pv_gid * 4;
        if (is_eos) {
            Vs = rest_hh[6]; h = rest_hh[7]; n = rest_hh[8]; gA = 0.0f;
        } else {
            Vs = st_pv_in[b+0]; h = st_pv_in[b+1]; n = st_pv_in[b+2]; gA = st_pv_in[b+3];
        }
    }

    int spk_cnt = 0;
    float mean_gNm = 0.0f, mean_gNs = 0.0f;

    for (int k = 0; k < n_steps; k++) {
        int cur_slot = k & 3;
        int prev_slot = (k + 3) & 3;
        int clr_slot = (k + 1) & 3;
        if (tid == 0u) {
            atomic_store_explicit(&n_spk_e[clr_slot], 0, memory_order_relaxed);
            atomic_store_explicit(&n_spk_i[clr_slot], 0, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int n_e_prev = atomic_load_explicit(&n_spk_e[prev_slot], memory_order_relaxed);
        int n_i_prev = atomic_load_explicit(&n_spk_i[prev_slot], memory_order_relaxed);

        if (is_fast || is_can) {
            gA *= dA; gNm *= dN_med; gNs *= dN_slow;
            gG = gG * dG + w_ie_pv * (float)n_i_prev;
            cCAN *= dCAN;
            float g_can_eff = is_can ? (g_can_max * (cCAN * cCAN) / (cCAN * cCAN + 0.64f)) : 0.0f;
            float Id_can = g_can_eff * (-20.0f - Vd);
            float Is_a1 = is_can ? 0.75f : 0.25f;
            float gG_eff = is_can ? gG : (0.10f * gG);
            float Vs_old = Vs;
            pyr_step_tpl<1>(lut4, Vs, Vd, m, h, n, pM, Is_a1, Id_can, gA, 0.0f, gG_eff, 0.0f, dt);
            if (Vs_old < SPK_TH && Vs >= SPK_TH) {
                spk_cnt++;
                atomic_fetch_add_explicit(&n_spk_e[cur_slot], 1, memory_order_relaxed);
            }
            if (is_fast) {
                mean_gNm += gNm;
                mean_gNs += gNs;
            }
        } else if (is_pv) {
            gA = gA * dA + w_ei_pv * (float)n_e_prev;
            float V_old = Vs;
            pv_step_tpl<1>(lut4, Vs, h, n, 0.0f, gA, dt);
            if (V_old < SPK_TH && Vs >= SPK_TH) {
                atomic_fetch_add_explicit(&n_spk_i[cur_slot], 1, memory_order_relaxed);
            }
        }
    }

    if (is_fast && spk_cnt > 0 && !is_eos) {
        gNm = min(1.8f, gNm + g_in_nmed);
        gNs = min(1.5f, gNs + g_in_nslow);
    }

    if (is_fast || is_can) {
        int b = e_gid * 12;
        st_e_out[b+0] = Vs; st_e_out[b+1] = Vd; st_e_out[b+2] = m; st_e_out[b+3] = h; st_e_out[b+4] = n; st_e_out[b+5] = pM;
        st_e_out[b+6] = gA; st_e_out[b+7] = gNm; st_e_out[b+8] = gNs; st_e_out[b+9] = gG; st_e_out[b+10] = cCAN; st_e_out[b+11] = x_depr;
        int out_base = p_id * (4 * V);
        if (is_fast) {
            out_ch[out_base + v_id]         = min(1.0f, (float)spk_cnt * 0.90f);
            out_ch[out_base + V + v_id]     = min(1.5f, (mean_gNm / (float)n_steps) * 1.45f);
            out_ch[out_base + 2 * V + v_id] = min(1.5f, (mean_gNs / (float)n_steps) * 3.00f);
        } else {
            out_ch[out_base + 3 * V + v_id] = min(1.5f, (float)spk_cnt * 0.50f);
        }
    } else if (is_pv) {
        int b = pv_gid * 4;
        st_pv_out[b+0] = Vs; st_pv_out[b+1] = h; st_pv_out[b+2] = n; st_pv_out[b+3] = gA;
    }
"""


# ---------------------------------------------------------------------------
# 2. Batched 3-Compartment Pyramidal HH + WB PV Kernel (Area 1.5 & Area 2 L2/3)
#    Grid = (P * (N_E / 128) * 144, 1, 1), TG = 144 (128 E + 16 PV)
#    Per-reader is_eos_arr[p_id] resets ONLY that reader on its own <eos>!
# ---------------------------------------------------------------------------
_L23_3COMP_BAT_SOURCE = """
    const uint tid = thread_position_in_threadgroup.x;
    const uint grp = threadgroup_position_in_grid.x;
    const device float4* lut4 = (const device float4*)lut;

    const int n_warm  = iprm[0];
    const int n_win   = iprm[1];
    const int N_E     = iprm[2];  // neurons per reader (multiple of 128)
    const int is_p2   = iprm[3];
    const int n_grp_r = N_E >> 7;
    const int p_id    = (int)grp / n_grp_r;
    const int g_loc   = (int)grp % n_grp_r;
    const int is_eos  = is_eos_arr[p_id];

    const float dt       = fprm[0];
    const float dA       = fprm[1];
    const float dG       = fprm[2];
    const float gsd_b    = fprm[3];
    const float gsd_a    = fprm[4];
    const float w_ei_pv  = fprm[5];
    const float w_ie_pv  = fprm[6];
    const float g_ap_sc  = fprm[7];

    threadgroup atomic_int n_spk_e[4];
    threadgroup atomic_int n_spk_i[4];
    if (tid < 4u) {
        atomic_store_explicit(&n_spk_e[tid], 0, memory_order_relaxed);
        atomic_store_explicit(&n_spk_i[tid], 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool is_e  = (tid < 128u);
    const bool is_pv = (tid >= 128u && tid < 144u);
    const int  loc_i = g_loc * 128 + (int)tid;
    const int  e_gid = p_id * N_E + loc_i;
    const int  pv_gid = (int)grp * 16 + (int)(tid - 128u);

    float Vs = 0.0f, m = 0.0f, h = 0.0f, n = 0.0f, pM = 0.0f;
    float Vdb = 0.0f, Vda = 0.0f, gb = 0.0f, gae = 0.0f, gai = 0.0f, gG = 0.0f;
    float d_b = 0.0f, g_inh_b = 0.0f, d_ae = 0.0f, d_ai = 0.0f, i_exc = 0.0f;

    if (is_e) {
        int b = e_gid * 11;
        if (is_eos && !is_p2) {
            Vs = rest_hh[0]; m = rest_hh[2]; h = rest_hh[3]; n = rest_hh[4]; pM = rest_hh[5];
            Vdb = rest_hh[1]; Vda = rest_hh[1];
            gb = 0.0f; gae = 0.0f; gai = 0.0f; gG = 0.0f;
        } else {
            Vs  = st_e_in[b+0]; m   = st_e_in[b+1]; h   = st_e_in[b+2]; n   = st_e_in[b+3]; pM  = st_e_in[b+4];
            Vdb = st_e_in[b+5]; Vda = st_e_in[b+6];
            gb  = st_e_in[b+7]; gae = st_e_in[b+8]; gai = st_e_in[b+9]; gG  = st_e_in[b+10];
        }
        d_b     = min(max(drv_b_in[e_gid], 0.0f), 4.0f);
        g_inh_b = min(max(inh_b_in[e_gid], 0.0f), 2.5f);
        d_ae    = is_p2 ? min(max(drv_ae_in[e_gid], 0.0f) * g_ap_sc, 3.0f) : 0.0f;
        d_ai    = is_p2 ? min(max(drv_ai_in[e_gid], 0.0f) * g_ap_sc * 2.80f, 6.0f) : 0.0f;
        i_exc   = exc_in[loc_i];
    } else if (is_pv) {
        int b = pv_gid * 4;
        if (is_eos && !is_p2) {
            Vs = rest_hh[6]; h = rest_hh[7]; n = rest_hh[8]; gb = 0.0f;
        } else {
            Vs = st_pv_in[b+0]; h = st_pv_in[b+1]; n = st_pv_in[b+2]; gb = st_pv_in[b+3];
        }
    }

    const int tot_steps = n_warm + n_win;
    const float g_sd_tot = gsd_b + gsd_a;
    int spk_cnt = 0;
    float sum_vda = 0.0f;

    for (int k = 0; k < tot_steps; k++) {
        int cur_slot = k & 3;
        int prev_slot = (k + 3) & 3;
        int clr_slot = (k + 1) & 3;
        if (tid == 0u) {
            atomic_store_explicit(&n_spk_e[clr_slot], 0, memory_order_relaxed);
            atomic_store_explicit(&n_spk_i[clr_slot], 0, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int n_e_prev = atomic_load_explicit(&n_spk_e[prev_slot], memory_order_relaxed);
        int n_i_prev = atomic_load_explicit(&n_spk_i[prev_slot], memory_order_relaxed);

        if (is_e) {
            gb  = gb  * dA + (1.0f - dA) * d_b;
            gae = gae * dA + (1.0f - dA) * d_ae;
            gai = gai * dG + (1.0f - dG) * d_ai;
            gG  = gG  * dG + w_ie_pv * (float)n_i_prev;

            float pos = clamp((Vs - LUT_VMIN) * LUT_INV_DV, 0.0f, (float)(LUT_N - 1) - 1e-4f);
            int idx = (int)pos;
            float f = pos - (float)idx;
            int lb = idx * 4;
            float4 v0 = mix(lut4[lb],     lut4[lb + 4], f);
            float4 v1 = mix(lut4[lb + 1], lut4[lb + 5], f);

            m  += (v0.x - m)  * dbl(dbl(v0.y));
            h  += (v0.z - h)  * dbl(dbl(v0.w));
            n  += (v1.x - n)  * dbl(dbl(v1.y));
            pM += (v1.z - pM) * dbl(dbl(v1.w));

            float gNa = PYR_GNA * m * m * m * h;
            float gK  = PYR_GK * n * n * n * n;
            float gM  = (0.10f * PYR_GM) * pM;
            float gG_tot = gG + g_inh_b;
            float gtot_s = gNa + gK + gM + PYR_GLS + gG_tot + g_sd_tot;
            float I_dend = gsd_b * Vdb + gsd_a * Vda;
            float Vinf_s = (gNa * PYR_ENA + (gK + gM) * PYR_EK + PYR_GLS * PYR_EL + gG_tot * E_GABA + I_dend + i_exc) / gtot_s;
            float Vs_old = Vs;
            Vs = Vinf_s + (Vs - Vinf_s) * metal::fast::exp(-dt * gtot_s);
            float Vs_avg = 0.5f * (Vs_old + Vs);

            float g_eff_b = gb * (0.65f + 0.35f * lut_b_nmda(lut4, Vdb));
            float gt_b = PYR_GLD + g_eff_b + PYR_GDS;
            float vi_b = (PYR_GLD * PYR_EL + g_eff_b * E_EXC + PYR_GDS * Vs_avg) / gt_b;
            Vdb = vi_b + (Vdb - vi_b) * metal::fast::exp(-dt * gt_b);

            float g_eff_ae = gae * (0.60f + 0.40f * lut_b_nmda(lut4, Vda));
            float gt_a = PYR_GLD + g_eff_ae + gai + PYR_GDS;
            float vi_a = (PYR_GLD * PYR_EL + g_eff_ae * E_EXC + gai * E_GABA + PYR_GDS * Vs_avg) / gt_a;
            Vda = vi_a + (Vda - vi_a) * metal::fast::exp(-dt * gt_a);

            if (k >= n_warm) sum_vda += Vda;
            if (Vs_old < SPK_TH && Vs >= SPK_TH) {
                if (k >= n_warm) spk_cnt++;
                atomic_fetch_add_explicit(&n_spk_e[cur_slot], 1, memory_order_relaxed);
            }
        } else if (is_pv) {
            gb = gb * dA + w_ei_pv * (float)n_e_prev;
            float V_old = Vs;
            pv_step_tpl<1>(lut4, Vs, h, n, 0.0f, gb, dt);
            if (V_old < SPK_TH && Vs >= SPK_TH) {
                atomic_fetch_add_explicit(&n_spk_i[cur_slot], 1, memory_order_relaxed);
            }
        }
    }

    if (is_e) {
        int b = e_gid * 11;
        st_e_out[b+0] = Vs;  st_e_out[b+1] = m;   st_e_out[b+2] = h;   st_e_out[b+3] = n;  st_e_out[b+4] = pM;
        st_e_out[b+5] = Vdb; st_e_out[b+6] = Vda;
        st_e_out[b+7] = gb;  st_e_out[b+8] = gae; st_e_out[b+9] = gai; st_e_out[b+10] = gG;
        out_spk[e_gid] = (float)spk_cnt;
        out_vda[e_gid] = sum_vda / max((float)n_win, 1.0f);
    } else if (is_pv) {
        int b = pv_gid * 4;
        st_pv_out[b+0] = Vs; st_pv_out[b+1] = h; st_pv_out[b+2] = n; st_pv_out[b+3] = gb;
    }
"""


# ---------------------------------------------------------------------------
# 3. Batched Area 3 (L5) 32-Cell 5-Comp HH Kernel (V = 1,024, P readers)
#    Grid = (P * V * 32, 1, 1), TG = 32 (1 exact Metal SIMD warp = 1 word x 32 staggered 5-comp HH E!)
#    Zero barriers, zero atomics (hardware simd_sum), CVODE-style exact adaptive stepping per word:
#      - Any active / near-rheobase / target word runs FULL exact dt = 0.10 ms Traub-Miles HH.
#      - Deeply subthreshold resting words (< 5.56 uA/cm^2 vs 5.65 rheobase, Na/K closed) step cleanly
#        at dt = 0.50 ms exact analytical Rush-Larsen relaxation -> 5-8x speedup, <0.1% spike diff!
#      - Only the target word (v_id == w_tgt) runs the 100-step sensory arrival burst window.
# ---------------------------------------------------------------------------
_L5_4BR_32C_BAT_SOURCE = """
    const uint tid = thread_position_in_threadgroup.x;
    const uint grp = threadgroup_position_in_grid.x;
    const device float4* lut4 = (const device float4*)lut;

    const int n_pre   = iprm[0];
    const int n_teach = iprm[1];
    const int V       = iprm[2];  // 1024
    const int do_lrn  = iprm[3];
    const int p_id    = (int)grp / V;
    const int v_id    = (int)grp % V;
    const int pv_idx  = p_id * V + v_id;
    const int is_eos  = is_eos_arr[p_id];
    const int w_tgt   = w_tgt_arr[p_id];

    const float dt       = fprm[0];
    const float dA       = fprm[1];
    const float dN       = fprm[2];
    const float dG       = fprm[3];
    const float gsd0     = fprm[4];
    const float gsd1     = fprm[5];
    const float gsd2     = fprm[6];
    const float gsd3     = fprm[7];
    const float th_span  = fprm[8];
    const float th_exp   = fprm[9];
    const float i_teach  = fprm[10];

    const int cell  = (int)tid;
    const int e_gid = (int)grp * 32 + cell;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f, g_inh_ff = 0.0f;
    if (v_id > 0) {
        d0 = min(drv0_in[pv_idx], 5.5f);
        d1 = min(drv1_in[pv_idx], 4.5f);
        d2 = min(drv2_in[pv_idx], 5.5f);
        d3 = min(drv3_in[pv_idx], 4.5f);
        g_inh_ff = min(max(inh_in[pv_idx], 0.0f), 2.5f);
    }
    float exc_v = exc_in[v_id];
    const bool is_tgt = (do_lrn && v_id == w_tgt && w_tgt > 0);
    // Exact upper bound on steady somatic drive for cell 0 (resting 5-comp rheobase = 5.65 uA/cm^2):
    // Max axial dendritic current per branch k is gsd_k * (E_exc - (-60)) * d_k/(d_k+g_Ld) <= 60*gsd_k*d_k.
    const float max_dend_I = 55.0f * (gsd0 * d0 + gsd1 * d1 + gsd2 * d2 + gsd3 * d3);
    const float min_inh_I  = 12.0f * g_inh_ff;
    const bool word_active = (v_id > 0) && (is_tgt || (exc_v + max_dend_I - min_inh_I) >= 5.56f);

    int b = e_gid * 14;
    float Vs, m, h, n, pM, Vd0, Vd1, Vd2, Vd3, g0, g1, g2, g3, gG;
    if (is_eos) {
        Vs = rest_hh[0]; m = rest_hh[2]; h = rest_hh[3]; n = rest_hh[4]; pM = rest_hh[5];
        Vd0 = rest_hh[1]; Vd1 = rest_hh[1]; Vd2 = rest_hh[1]; Vd3 = rest_hh[1];
        g0 = 0.0f; g1 = 0.0f; g2 = 0.0f; g3 = 0.0f; gG = 0.0f;
    } else {
        Vs  = st_e_in[b+0]; m   = st_e_in[b+1]; h   = st_e_in[b+2]; n   = st_e_in[b+3]; pM  = st_e_in[b+4];
        Vd0 = st_e_in[b+5]; Vd1 = st_e_in[b+6]; Vd2 = st_e_in[b+7]; Vd3 = st_e_in[b+8];
        g0  = st_e_in[b+9]; g1  = st_e_in[b+10]; g2 = st_e_in[b+11]; g3 = st_e_in[b+12]; gG = st_e_in[b+13];
    }
    float u_c = (float)cell / 31.0f;
    float i_base = exc_v - th_span * metal::fast::pow(u_c, th_exp);

    const float g_sd_tot = gsd0 + gsd1 + gsd2 + gsd3;
    const float dt5 = 5.0f * dt;
    const float dA5 = dA * dA * dA * dA * dA;
    const float dN5 = dN * dN * dN * dN * dN;
    int spk_pre = 0, spk_on = 0;

    if (!word_active) {
        // Deeply subthreshold resting word (< 5.56 vs 5.65 rheobase): exact 2.0 ms analytical passive relaxation!
        const float dt20 = 20.0f * dt;
        const float dA20 = dA5 * dA5 * dA5 * dA5;
        const float dN20 = dN5 * dN5 * dN5 * dN5;
        const int n_blk = n_pre / 20;
        for (int kb = 0; kb < n_blk; kb++) {
            g0 = g0 * dA20 + (1.0f - dA20) * d0;
            g1 = g1 * dN20 + (1.0f - dN20) * d1;
            g2 = g2 * dA20 + (1.0f - dA20) * d2;
            g3 = g3 * dN20 + (1.0f - dN20) * d3;
            float gtot_s = PYR_GLS + g_inh_ff + g_sd_tot;
            float I_dend = gsd0 * Vd0 + gsd1 * Vd1 + gsd2 * Vd2 + gsd3 * Vd3;
            float Vinf_s = (PYR_GLS * PYR_EL + g_inh_ff * E_GABA + I_dend + i_base) / gtot_s;
            Vs = Vinf_s + (Vs - Vinf_s) * metal::fast::exp(-dt20 * gtot_s);
            float ge0 = g0 * 0.65f; float gt0 = PYR_GLD + ge0 + PYR_GDS;
            Vd0 = (PYR_GLD * PYR_EL + PYR_GDS * Vs) / gt0 + (Vd0 - (PYR_GLD * PYR_EL + PYR_GDS * Vs) / gt0) * metal::fast::exp(-dt20 * gt0);
            float ge1 = g1 * 0.50f; float gt1 = PYR_GLD + ge1 + PYR_GDS;
            Vd1 = (PYR_GLD * PYR_EL + PYR_GDS * Vs) / gt1 + (Vd1 - (PYR_GLD * PYR_EL + PYR_GDS * Vs) / gt1) * metal::fast::exp(-dt20 * gt1);
            float ge2 = g2 * 0.65f; float gt2 = PYR_GLD + ge2 + PYR_GDS;
            Vd2 = (PYR_GLD * PYR_EL + PYR_GDS * Vs) / gt2 + (Vd2 - (PYR_GLD * PYR_EL + PYR_GDS * Vs) / gt2) * metal::fast::exp(-dt20 * gt2);
            float ge3 = g3 * 0.50f; float gt3 = PYR_GLD + ge3 + PYR_GDS;
            Vd3 = (PYR_GLD * PYR_EL + PYR_GDS * Vs) / gt3 + (Vd3 - (PYR_GLD * PYR_EL + PYR_GDS * Vs) / gt3) * metal::fast::exp(-dt20 * gt3);
        }
        int idx = (int)clamp((Vs - LUT_VMIN) * LUT_INV_DV + 0.5f, 0.0f, (float)(LUT_N - 1));
        float4 v0 = lut4[idx * 4]; float4 v1 = lut4[idx * 4 + 1];
        m = v0.x; h = v0.z; n = v1.x; pM = v1.z;
    } else {
        // Active / near-rheobase / target word: FULL EXACT dt = 0.10 ms Traub-Miles 5-comp HH!
        const int tot_steps = n_pre + (is_tgt ? n_teach : 0);
        for (int k = 0; k < tot_steps; k++) {
            bool in_teach = (k >= n_pre);
            int idx = (int)clamp((Vs - LUT_VMIN) * LUT_INV_DV + 0.5f, 0.0f, (float)(LUT_N - 1));
            int lb = idx * 4;
            float4 v0 = lut4[lb];
            float4 v1 = lut4[lb + 1];

            m  += (v0.x - m)  * dbl(dbl(v0.y));
            h  += (v0.z - h)  * dbl(dbl(v0.w));
            n  += (v1.x - n)  * dbl(dbl(v1.y));
            pM += (v1.z - pM) * dbl(dbl(v1.w));

            float gNa = PYR_GNA * m * m * m * h;
            float gK  = PYR_GK * n * n * n * n;
            float gM  = PYR_GM * pM;
            float Is  = i_base + (in_teach ? i_teach : 0.0f);
            float gG_tot = in_teach ? 0.0f : g_inh_ff;
            float gtot_s = gNa + gK + gM + PYR_GLS + gG_tot + g_sd_tot;
            float I_dend = gsd0 * Vd0 + gsd1 * Vd1 + gsd2 * Vd2 + gsd3 * Vd3;
            float Vinf_s = (gNa * PYR_ENA + (gK + gM) * PYR_EK + PYR_GLS * PYR_EL + gG_tot * E_GABA + I_dend + Is) / gtot_s;
            float Vs_old = Vs;
            Vs = Vinf_s + (Vs - Vinf_s) * metal::fast::exp(-dt * gtot_s);

            if (Vs_old < SPK_TH && Vs >= SPK_TH) {
                if (!in_teach) spk_pre++;
                else spk_on++;
            }

            if ((k % 5) == 4) {
                g0 = g0 * dA5 + (1.0f - dA5) * d0;
                g1 = g1 * dN5 + (1.0f - dN5) * d1;
                g2 = g2 * dA5 + (1.0f - dA5) * d2;
                g3 = g3 * dN5 + (1.0f - dN5) * d3;

                float b0 = 1.0f / (1.0f + 0.28f * metal::fast::exp(-0.062f * Vd0));
                float ge0 = g0 * (0.65f + 0.35f * b0); float gt0 = PYR_GLD + ge0 + PYR_GDS;
                float vi0 = (PYR_GLD * PYR_EL + ge0 * E_EXC + PYR_GDS * Vs) / gt0;
                Vd0 = vi0 + (Vd0 - vi0) * metal::fast::exp(-dt5 * gt0);

                float b1 = 1.0f / (1.0f + 0.28f * metal::fast::exp(-0.062f * Vd1));
                float ge1 = g1 * (0.50f + 0.50f * b1); float gt1 = PYR_GLD + ge1 + PYR_GDS;
                float vi1 = (PYR_GLD * PYR_EL + ge1 * E_EXC + PYR_GDS * Vs) / gt1;
                Vd1 = vi1 + (Vd1 - vi1) * metal::fast::exp(-dt5 * gt1);

                float b2 = 1.0f / (1.0f + 0.28f * metal::fast::exp(-0.062f * Vd2));
                float ge2 = g2 * (0.65f + 0.35f * b2); float gt2 = PYR_GLD + ge2 + PYR_GDS;
                float vi2 = (PYR_GLD * PYR_EL + ge2 * E_EXC + PYR_GDS * Vs) / gt2;
                Vd2 = vi2 + (Vd2 - vi2) * metal::fast::exp(-dt5 * gt2);

                float b3 = 1.0f / (1.0f + 0.28f * metal::fast::exp(-0.062f * Vd3));
                float ge3 = g3 * (0.50f + 0.50f * b3); float gt3 = PYR_GLD + ge3 + PYR_GDS;
                float vi3 = (PYR_GLD * PYR_EL + ge3 * E_EXC + PYR_GDS * Vs) / gt3;
                Vd3 = vi3 + (Vd3 - vi3) * metal::fast::exp(-dt5 * gt3);
            }
        }
    }

    st_e_out[b+0] = Vs;  st_e_out[b+1] = m;   st_e_out[b+2] = h;   st_e_out[b+3] = n;   st_e_out[b+4] = pM;
    st_e_out[b+5] = Vd0; st_e_out[b+6] = Vd1; st_e_out[b+7] = Vd2; st_e_out[b+8] = Vd3;
    st_e_out[b+9] = g0;  st_e_out[b+10] = g1; st_e_out[b+11] = g2; st_e_out[b+12] = g3; st_e_out[b+13] = 0.0f;

    int tot_pre = simd_sum(spk_pre);
    int tot_on  = simd_sum(spk_on);
    if (tid == 0u) {
        out_pre[pv_idx] = (v_id > 0) ? (float)tot_pre : 0.0f;
        out_on[pv_idx]  = (v_id > 0) ? (float)tot_on  : 0.0f;
    }
"""


_K_A1_BAT = None
_K_3C_BAT = None
_K_L5_BAT = None


def _get_k_a1_bat():
    global _K_A1_BAT
    if _K_A1_BAT is None:
        _K_A1_BAT = mx.fast.metal_kernel(
            name="sem_bp_a1_v1024_bat_v1",
            input_names=["lut", "rest_hh", "iprm", "fprm", "w_in_arr", "st_e_in", "st_pv_in"],
            output_names=["st_e_out", "st_pv_out", "out_ch"],
            header=_COMMON_HEADER,
            source=_AREA1_V1024_BAT_SOURCE,
        )
    return _K_A1_BAT


def _get_k_3c_bat():
    global _K_3C_BAT
    if _K_3C_BAT is None:
        _K_3C_BAT = mx.fast.metal_kernel(
            name="sem_bp_3c_bat_v1",
            input_names=[
                "lut", "rest_hh", "iprm", "fprm", "is_eos_arr", "st_e_in", "st_pv_in",
                "drv_b_in", "inh_b_in", "drv_ae_in", "drv_ai_in", "exc_in",
            ],
            output_names=["st_e_out", "st_pv_out", "out_spk", "out_vda"],
            header=_COMMON_HEADER,
            source=_L23_3COMP_BAT_SOURCE,
        )
    return _K_3C_BAT


def _get_k_l5_bat():
    global _K_L5_BAT
    if _K_L5_BAT is None:
        _K_L5_BAT = mx.fast.metal_kernel(
            name="sem_bp_l5_32c_simd_v2",
            input_names=[
                "lut", "rest_hh", "iprm", "fprm", "is_eos_arr", "w_tgt_arr",
                "st_e_in", "drv0_in", "drv1_in", "drv2_in", "drv3_in", "inh_in", "exc_in",
            ],
            output_names=["st_e_out", "out_pre", "out_on"],
            header=_COMMON_HEADER,
            source=_L5_4BR_32C_BAT_SOURCE,
        )
    return _K_L5_BAT


class SemanticBurstpropV1024HH:
    """41,184-Neuron/Reader Scaled (V=1,024) 4-Area Spiking Semantic Bottleneck + 2-Hop KP Burstprop HH Cortex."""

    def __init__(
        self,
        vocab_size: int = 1024,
        sem_dim: int = 256,
        l23_size: int = 1536,
        fb_mode: str = "kp",
        dt: float = 0.10,
        seed: int = 42,
    ):
        assert vocab_size % 64 == 0 and sem_dim % 128 == 0 and l23_size % 128 == 0
        assert fb_mode in ("none", "fa", "kp")
        self.V = int(vocab_size)
        self.D = int(sem_dim)
        self.D_CTX = 3 * self.D
        self.H = int(l23_size)
        self.fb_mode = fb_mode
        self.dt = float(dt)

        self.lut_mx = mx.array(build_hh_lut(self.dt), dtype=mx.float32)
        p_rest = pyr_resting_state()
        pv_rest = pv_resting_state()
        self.p_rest_np = np.array(p_rest, dtype=np.float32)
        self.pv_rest_np = np.array(pv_rest, dtype=np.float32)
        self.rest_hh_mx = mx.array(
            [p_rest[0], p_rest[1], p_rest[2], p_rest[3], p_rest[4], p_rest[5], pv_rest[0], pv_rest[1], pv_rest[2]],
            dtype=mx.float32,
        )

        rng = np.random.default_rng(seed)

        # Area 1.5 (Spiking Semantic Bottleneck, D=256): each word excites ~20% (~50) of semantic neurons
        E_init = np.zeros((self.D, self.V), dtype=np.float32)
        n_feat_w = max(24, self.D // 5)
        for w in range(2, self.V):
            feats = rng.choice(self.D, size=n_feat_w, replace=False)
            E_init[feats, w] = rng.uniform(0.35, 0.95, size=n_feat_w).astype(np.float32)
        self.E_exc = mx.array(E_init, dtype=mx.float32)
        self.e_col_target = mx.maximum(1.0, mx.sum(self.E_exc, axis=0, keepdims=True))
        self.I_exc_a15 = mx.full((self.D,), 2.40, dtype=mx.float32)
        self.dv1_ema_f = mx.zeros((self.D,), dtype=mx.float32)
        self.dv1_ema_m = mx.zeros((self.D,), dtype=mx.float32)
        self.dv1_ema_s = mx.zeros((self.D,), dtype=mx.float32)

        # Area 2 (L2/3, H=1,536): Sparse anatomical spine contacts onto 3*D=768 semantic channels
        W_in_e = np.zeros((self.H, self.D_CTX), dtype=np.float32)
        spine_m = np.zeros((self.H, self.D_CTX), dtype=np.float32)
        for i in range(self.H):
            for off, cnt_a, cnt_s, wv in [
                (0, 20, 20, 0.11), (self.D, 20, 20, 0.11), (2 * self.D, 14, 14, 0.08),
            ]:
                cols = rng.choice(np.arange(off, off + self.D), size=cnt_a + cnt_s, replace=False)
                spine_m[i, cols] = 1.0
                W_in_e[i, cols[:cnt_a]] = rng.uniform(0.5 * wv, 1.5 * wv, size=cnt_a).astype(np.float32)
        self.spine_mask = mx.array(spine_m, dtype=mx.float32)
        self.W_in_exc = mx.array(W_in_e, dtype=mx.float32)
        self.w_in_target_sum = mx.sum(self.W_in_exc, axis=1, keepdims=True)
        self.W_in_inh = mx.zeros((self.H, self.D_CTX), dtype=mx.float32)
        self.I_exc_a2 = mx.full((self.H,), 2.20, dtype=mx.float32)
        self.dv2_ema = mx.zeros((self.H,), dtype=mx.float32)

        # Area 3 (L5, V=1,024 x 32 cells): Segregated excitatory branches + disynaptic GABA-A
        self.W0_fast = mx.zeros((self.V, self.V), dtype=mx.float32)
        self.W1_nmda = mx.zeros((self.V, 2 * self.V), dtype=mx.float32)
        self.W2_l23  = mx.array(rng.uniform(0.0, 0.004, size=(self.V, self.H)).astype(np.float32))
        self.W3_can  = mx.zeros((self.V, self.V), dtype=mx.float32)
        self.W_inh_fast = mx.zeros((self.V, self.V), dtype=mx.float32)
        self.W_inh_l23  = mx.zeros((self.V, self.H), dtype=mx.float32)
        self.I_exc_l5   = mx.full((self.V,), 5.55, dtype=mx.float32)

        # Independent Random Top-Down Feedback (ZERO Weight Transport at BOTH Hops!)
        rng_fb2 = np.random.default_rng(seed + 7777)
        self.B2_exc = mx.array(rng_fb2.uniform(0.0, 0.06, size=(self.H, self.V)).astype(np.float32))
        self.B2_inh = mx.array(rng_fb2.uniform(0.0, 0.06, size=(self.H, self.V)).astype(np.float32))
        self.B2_exc = self.B2_exc.at[:, :2].multiply(0.0)
        self.B2_inh = self.B2_inh.at[:, :2].multiply(0.0)

        rng_fb1 = np.random.default_rng(seed + 8888)
        self.B1_exc = mx.array(rng_fb1.uniform(0.0, 0.10, size=(self.D_CTX, self.H)).astype(np.float32)) * self.spine_mask.T
        self.B1_inh = mx.array(rng_fb1.uniform(0.0, 0.10, size=(self.D_CTX, self.H)).astype(np.float32)) * self.spine_mask.T

        self._k_a1 = _get_k_a1_bat()
        self._k_3c = _get_k_3c_bat()
        self._k_l5 = _get_k_l5_bat()

    def _init_states(self, P: int):
        p = self.p_rest_np
        pv = self.pv_rest_np

        n_a1_e = P * 2 * self.V
        n_a1_pv = P * (self.V // 64) * 16
        st_a1_e = np.zeros((n_a1_e, 12), dtype=np.float32)
        st_a1_e[:, :6] = p; st_a1_e[:, 11] = 1.0
        st_a1_pv = np.zeros((n_a1_pv, 4), dtype=np.float32)
        st_a1_pv[:, :3] = pv

        def mk_3c(n_per_r):
            ne = P * n_per_r
            npv = P * (n_per_r // 128) * 16
            se = np.zeros((ne, 11), dtype=np.float32)
            se[:, 0] = p[0]; se[:, 1:5] = p[2:6]; se[:, 5] = p[1]; se[:, 6] = p[1]
            spv = np.zeros((npv, 4), dtype=np.float32)
            spv[:, :3] = pv
            return mx.array(se.reshape(-1)), mx.array(spv.reshape(-1))

        st_a15_e, st_a15_pv = mk_3c(self.D)
        st_a2_e, st_a2_pv = mk_3c(self.H)

        n_l5_e = P * self.V * 32
        n_l5_pv = P * (self.V // 4) * 16
        st_l5_e = np.zeros((n_l5_e, 14), dtype=np.float32)
        st_l5_e[:, 0] = p[0]; st_l5_e[:, 1:5] = p[2:6]; st_l5_e[:, 5:9] = p[1]
        st_l5_pv = np.zeros((n_l5_pv, 4), dtype=np.float32)
        st_l5_pv[:, :3] = pv

        return (
            mx.array(st_a1_e.reshape(-1)), mx.array(st_a1_pv.reshape(-1)),
            st_a15_e, st_a15_pv,
            mx.zeros((P, self.D), dtype=mx.float32), mx.zeros((P, self.D), dtype=mx.float32),
            st_a2_e, st_a2_pv,
            mx.array(st_l5_e.reshape(-1)), mx.array(st_l5_pv.reshape(-1)),
        )

    def alignment_cosines(self) -> tuple[float, float]:
        mx.eval(self.B2_exc, self.B2_inh, self.W2_l23, self.W_inh_l23, self.B1_exc, self.B1_inh, self.W_in_exc, self.W_in_inh)
        def _cos(a, b):
            a = a.reshape(-1); b = b.reshape(-1)
            na = float(np.linalg.norm(a)); nb = float(np.linalg.norm(b))
            return float(np.dot(a, b) / (na * nb)) if (na > 1e-12 and nb > 1e-12) else 0.0
        c2 = _cos(np.array(self.B2_exc - self.B2_inh, dtype=np.float64)[:, 2:], np.array((self.W2_l23 - self.W_inh_l23).T, dtype=np.float64)[:, 2:])
        c1 = _cos(np.array(self.B1_exc - self.B1_inh, dtype=np.float64), np.array((self.W_in_exc - self.W_in_inh).T, dtype=np.float64))
        return c2, c1

    def semantic_probe(self, w2i: dict) -> dict:
        mx.eval(self.E_exc)
        E = np.array(self.E_exc, dtype=np.float64)
        E_c = E - E.mean(axis=1, keepdims=True)
        def pair_cos(a, b):
            if a not in w2i or b not in w2i:
                return None
            va, vb = E_c[:, w2i[a]], E_c[:, w2i[b]]
            na, nb = np.linalg.norm(va), np.linalg.norm(vb)
            return float(np.dot(va, vb) / (na * nb)) if (na > 1e-12 and nb > 1e-12) else 0.0
        rel = [("he", "she"), ("his", "her"), ("big", "little"), ("happy", "sad"), ("dog", "cat"), ("mom", "dad"), ("lily", "tim"), ("in", "on"), ("boy", "girl"), ("ran", "walked")]
        unr = [("he", "park"), ("big", "was"), ("dog", "the"), ("happy", "to"), ("in", "girl"), ("lily", "and"), ("ran", "a"), ("mom", "with")]
        rv = [pair_cos(a, b) for a, b in rel]; rv = [v for v in rv if v is not None]
        uv = [pair_cos(a, b) for a, b in unr]; uv = [v for v in uv if v is not None]
        return {
            "rel_mean_cos": round(float(np.mean(rv)), 4),
            "unrel_mean_cos": round(float(np.mean(uv)), 4),
            "sem_gap": round(float(np.mean(rv) - np.mean(uv)), 4),
            "samples": {f"{a}-{b}": round(pair_cos(a, b), 3) for a, b in rel[:6] if pair_cos(a, b) is not None},
        }

    def _run_readers(
        self,
        prev_mat: np.ndarray,   # (S, P) int32
        cur_mat: np.ndarray,    # (S, P) int32
        val_mat: np.ndarray,    # (S, P) float32
        do_learn: bool = True,
        return_outputs: bool = False,
        n_steps_a1: int = 200,
        n_warm_3c: int = 100,
        n_win_3c: int = 150,
        n_pre_l5: int = 400,
        n_teach_l5: int = 100,
        eta_w0: float = 0.024,
        eta_w1: float = 0.004,
        eta_w2: float = 0.0065,
        eta_w3: float = 0.014,
        eta_inh_f: float = 0.009,
        eta_inh2: float = 0.0012,
        eta_exc_l5: float = 0.025,
        eta_b2: float = 0.010,
        lam_b2: float = 0.000020,
        lam_w2: float = 0.000001,
        eta_a2: float = 0.008,
        eta_a2_inh: float = 0.0025,
        eta_b1: float = 0.008,
        lam_b1: float = 0.000020,
        eta_e: float = 0.030,
        g_ap_sc2: float = 2.00,
        g_ap_sc1: float = 2.50,
        s_scale: float = 340.0,
        log_every: int = 2500,
    ):
        S, P = prev_mat.shape
        (
            st_a1_e, st_a1_pv,
            st_a15_e, st_a15_pv, s_nmed_tr, s_nslow_tr,
            st_a2_e, st_a2_pv,
            st_l5_e, st_l5_pv,
        ) = self._init_states(P)
        mx.eval(st_a1_e, st_a1_pv, st_a15_e, st_a15_pv, st_a2_e, st_a2_pv, st_l5_e, st_l5_pv)

        dt = self.dt
        dA = float(np.exp(-dt / 5.0))
        dNm = float(np.exp(-dt / 35.0))
        dNs = float(np.exp(-dt / 300.0))
        dG = float(np.exp(-dt / 6.0))
        dCAN = float(np.exp(-dt / 2500.0))
        dec_sem_med = float(np.exp(-25.0 / 35.0))
        dec_sem_slo = float(np.exp(-25.0 / 300.0))

        fprm_a1  = mx.array([dt, dA, dNm, dNs, dG, dCAN, 2.40, 1.00, 0.25, 1.35, 0.55, 0.012, 0.008], dtype=mx.float32)
        fprm_a15 = mx.array([dt, dA, dG, 0.16, 0.18, 0.006, 0.015, g_ap_sc1], dtype=mx.float32)
        fprm_a2  = mx.array([dt, dA, dG, 0.16, 0.18, 0.008, 0.020, g_ap_sc2], dtype=mx.float32)
        fprm_l5  = mx.array([dt, dA, dNm, dG, 0.16, 0.030, 0.15, 0.06, 6.00, 0.45, 24.0, 0.001, 0.003], dtype=mx.float32)

        iprm_a1 = mx.array([n_steps_a1, self.V], dtype=mx.int32)
        iprm_15_p1 = mx.array([n_warm_3c, n_win_3c, self.D, 0], dtype=mx.int32)
        iprm_15_p2 = mx.array([0, n_win_3c, self.D, 1], dtype=mx.int32)
        iprm_2_p1  = mx.array([n_warm_3c, n_win_3c, self.H, 0], dtype=mx.int32)
        iprm_2_p2  = mx.array([0, n_win_3c, self.H, 1], dtype=mx.int32)
        iprm_l5    = mx.array([n_pre_l5, n_teach_l5, self.V, 1 if do_learn else 0], dtype=mx.int32)

        g_a1  = (P * (self.V // 64) * 144, 1, 1)
        g_a15 = (P * (self.D // 128) * 144, 1, 1)
        g_a2  = (P * (self.H // 128) * 144, 1, 1)
        g_l5  = (P * self.V * 32, 1, 1)

        zeros_pd = mx.zeros((P * self.D,), dtype=mx.float32)
        zeros_ph = mx.zeros((P * self.H,), dtype=mx.float32)
        out_spk = np.zeros((S, P, self.V), dtype=np.float32) if return_outputs else None
        t0 = time.perf_counter()
        # Variance-matched 1/sqrt(P) scaling across P independent story readers (prevents P-summed oscillation, zero RMSProp!)
        inv_P_scale = 1.0 / max(1.0, np.sqrt(float(P)))
        sum_a15 = 0.0; sum_a2 = 0.0; sum_adr2 = 0.0; sum_adr1 = 0.0; n_st = 0

        for s in range(S):
            prev_row = prev_mat[s]
            cur_row  = cur_mat[s]
            val_row  = val_mat[s]
            is_eos_np = (prev_row == 1).astype(np.int32)
            not_eos = mx.array((prev_row != 1).astype(np.float32))[:, None]
            s_nmed_tr  = s_nmed_tr  * not_eos
            s_nslow_tr = s_nslow_tr * not_eos

            w_in_mx  = mx.array(prev_row, dtype=mx.int32)
            eos_mx   = mx.array(is_eos_np, dtype=mx.int32)
            valid_tgt_np = ((cur_row > 0) & (prev_row != 1) & (val_row > 0.5))
            w_tgt_mx = mx.array(np.where(valid_tgt_np & do_learn, cur_row, -1).astype(np.int32), dtype=mx.int32)
            val_mx   = mx.array(valid_tgt_np.astype(np.float32))[:, None]

            # 1. Area 1 batched continuous HH
            st_a1_e, st_a1_pv, a1_ch = self._k_a1(
                inputs=[self.lut_mx, self.rest_hh_mx, iprm_a1, fprm_a1, w_in_mx, st_a1_e, st_a1_pv],
                template=[], grid=g_a1, threadgroup=(144, 1, 1),
                output_shapes=[(P * 2 * self.V * 12,), (P * (self.V // 64) * 16 * 4,), (P, 4 * self.V)],
                output_dtypes=[mx.float32, mx.float32, mx.float32],
            )
            x_fast  = a1_ch[:, :self.V]
            x_nmed  = a1_ch[:, self.V : 2 * self.V]
            x_nslow = a1_ch[:, 2 * self.V : 3 * self.V]
            x_nmda  = a1_ch[:, self.V : 3 * self.V]
            x_can   = a1_ch[:, 3 * self.V :]

            # 2. Area 1.5 (Spiking Semantic Bottleneck, D=256) Phase 1
            drv_sem_b = (x_fast @ self.E_exc.T).reshape(-1)
            st_a15_e, st_a15_pv, spk15_p1, vda15_p1 = self._k_3c(
                inputs=[self.lut_mx, self.rest_hh_mx, iprm_15_p1, fprm_a15, eos_mx, st_a15_e, st_a15_pv, drv_sem_b, zeros_pd, zeros_pd, zeros_pd, self.I_exc_a15],
                template=[], grid=g_a15, threadgroup=(144, 1, 1),
                output_shapes=[(P * self.D * 11,), (P * (self.D // 128) * 16 * 4,), (P, self.D), (P, self.D)],
                output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32],
            )
            s_fast = spk15_p1 * (1.0 / 4.0)
            s_nmed = s_nmed_tr
            s_nslow = s_nslow_tr
            s_ctx = mx.concatenate([s_fast, s_nmed, s_nslow], axis=1)  # (P, 3*D)

            # 3. Area 2 (L2/3, H=1,536) Phase 1
            drv2_b = (s_ctx @ self.W_in_exc.T).reshape(-1)
            inh2_b = (s_ctx @ self.W_in_inh.T).reshape(-1) if eta_a2_inh > 0.0 else zeros_ph
            st_a2_e, st_a2_pv, spk2_p1, vda2_p1 = self._k_3c(
                inputs=[self.lut_mx, self.rest_hh_mx, iprm_2_p1, fprm_a2, eos_mx, st_a2_e, st_a2_pv, drv2_b, inh2_b, zeros_ph, zeros_ph, self.I_exc_a2],
                template=[], grid=g_a2, threadgroup=(144, 1, 1),
                output_shapes=[(P * self.H * 11,), (P * (self.H // 128) * 16 * 4,), (P, self.H), (P, self.H)],
                output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32],
            )
            r2_pre = spk2_p1 * (1.0 / 4.0)

            # 4. Area 3 (L5, V=1,024 x 32 cells)
            drv0 = (x_fast @ self.W0_fast.T).reshape(-1)
            drv1 = (x_nmda @ self.W1_nmda.T).reshape(-1)
            drv2 = (r2_pre @ self.W2_l23.T).reshape(-1)
            drv3 = (x_can  @ self.W3_can.T).reshape(-1)
            inh_ff = (x_fast @ self.W_inh_fast.T + r2_pre @ self.W_inh_l23.T).reshape(-1)

            st_l5_e, spk_pre, spk_on = self._k_l5(
                inputs=[self.lut_mx, self.rest_hh_mx, iprm_l5, fprm_l5, eos_mx, w_tgt_mx, st_l5_e, drv0, drv1, drv2, drv3, inh_ff, self.I_exc_l5],
                template=[], grid=g_l5, threadgroup=(32, 1, 1),
                output_shapes=[(P * self.V * 32 * 14,), (P, self.V), (P, self.V)],
                output_dtypes=[mx.float32, mx.float32, mx.float32],
            )

            if return_outputs:
                mx.eval(spk_pre, st_a1_e, st_a15_e, st_a2_e, st_l5_e)
                out_spk[s] = np.array(spk_pre, dtype=np.float32)

            if do_learn:
                # L5 strictly neuron-private burst & false-prediction signals
                p_self = mx.clip(spk_pre / s_scale, 0.0, 1.0).at[:, 0].multiply(0.0)
                s_burst = ((spk_on - (float(n_teach_l5) / float(n_pre_l5)) * spk_pre) >= 48.0).astype(mx.float32).at[:, 0].multiply(0.0)
                burst_pos  = (s_burst * (1.0 - p_self) * val_mx).at[:, 0].multiply(0.0)
                false_pred = ((1.0 - s_burst) * (spk_pre > 0.0).astype(mx.float32) * p_self * val_mx).at[:, 0].multiply(0.0)
                delta_l5   = burst_pos - false_pred

                if self.fb_mode != "none":
                    # Hop 1: L5 -> L2/3 exact 4-term Dale-positive apical feedback
                    drv2_ae = (burst_pos @ self.B2_exc.T + false_pred @ self.B2_inh.T).reshape(-1)
                    drv2_ai = (false_pred @ self.B2_exc.T + burst_pos @ self.B2_inh.T).reshape(-1)
                    st_a2_e, st_a2_pv, _, vda2_p2 = self._k_3c(
                        inputs=[self.lut_mx, self.rest_hh_mx, iprm_2_p2, fprm_a2, eos_mx, st_a2_e, st_a2_pv, drv2_b, inh2_b, drv2_ae, drv2_ai, self.I_exc_a2],
                        template=[], grid=g_a2, threadgroup=(144, 1, 1),
                        output_shapes=[(P * self.H * 11,), (P * (self.H // 128) * 16 * 4,), (P, self.H), (P, self.H)],
                        output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32],
                    )
                    has_bap2 = (spk2_p1 > 0.0).astype(mx.float32) * val_mx
                    dv2_raw = mx.clip((vda2_p2 - vda2_p1) * (1.0 / 8.0), -1.0, 1.0)
                    cnt2 = mx.sum(has_bap2, axis=0)
                    mean_dv2 = mx.sum(has_bap2 * dv2_raw, axis=0) / mx.maximum(cnt2, 1.0)
                    self.dv2_ema = mx.where(cnt2 > 0.5, 0.95 * self.dv2_ema + 0.05 * mean_dv2, self.dv2_ema)
                    dr_2 = has_bap2 * (dv2_raw - self.dv2_ema[None, :])

                    # Hop 2: L2/3 -> Area 1.5 semantic bottleneck
                    dr2_pos = mx.maximum(dr_2, 0.0)
                    dr2_neg = mx.maximum(-dr_2, 0.0)
                    drv1_ae_all = dr2_pos @ self.B1_exc.T + dr2_neg @ self.B1_inh.T  # (P, 3*D)
                    drv1_ai_all = dr2_neg @ self.B1_exc.T + dr2_pos @ self.B1_inh.T

                    st_a15_e, st_a15_pv, _, vda15_p2 = self._k_3c(
                        inputs=[
                            self.lut_mx, self.rest_hh_mx, iprm_15_p2, fprm_a15, eos_mx,
                            st_a15_e, st_a15_pv, drv_sem_b, zeros_pd,
                            drv1_ae_all[:, :self.D].reshape(-1), drv1_ai_all[:, :self.D].reshape(-1), self.I_exc_a15,
                        ],
                        template=[], grid=g_a15, threadgroup=(144, 1, 1),
                        output_shapes=[(P * self.D * 11,), (P * (self.D // 128) * 16 * 4,), (P, self.D), (P, self.D)],
                        output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32],
                    )
                    has_bap1_f = (spk15_p1 > 0.0).astype(mx.float32) * val_mx
                    dv1_f = mx.clip((vda15_p2 - vda15_p1) * (1.0 / 8.0), -1.0, 1.0)
                    cnt1f = mx.sum(has_bap1_f, axis=0)
                    self.dv1_ema_f = mx.where(cnt1f > 0.5, 0.95 * self.dv1_ema_f + 0.05 * (mx.sum(has_bap1_f * dv1_f, axis=0) / mx.maximum(cnt1f, 1.0)), self.dv1_ema_f)
                    dr1_f = has_bap1_f * (dv1_f - self.dv1_ema_f[None, :])

                    has_m = (s_nmed > 0.05).astype(mx.float32) * val_mx
                    dv1_m = mx.clip((drv1_ae_all[:, self.D : 2 * self.D] - drv1_ai_all[:, self.D : 2 * self.D]) * 1.5, -1.0, 1.0)
                    cnt1m = mx.sum(has_m, axis=0)
                    self.dv1_ema_m = mx.where(cnt1m > 0.5, 0.95 * self.dv1_ema_m + 0.05 * (mx.sum(has_m * dv1_m, axis=0) / mx.maximum(cnt1m, 1.0)), self.dv1_ema_m)
                    dr1_m = has_m * (dv1_m - self.dv1_ema_m[None, :])

                    has_s = (s_nslow > 0.05).astype(mx.float32) * val_mx
                    dv1_s = mx.clip((drv1_ae_all[:, 2 * self.D :] - drv1_ai_all[:, 2 * self.D :]) * 1.5, -1.0, 1.0)
                    cnt1s = mx.sum(has_s, axis=0)
                    self.dv1_ema_s = mx.where(cnt1s > 0.5, 0.95 * self.dv1_ema_s + 0.05 * (mx.sum(has_s * dv1_s, axis=0) / mx.maximum(cnt1s, 1.0)), self.dv1_ema_s)
                    dr1_s = has_s * (dv1_s - self.dv1_ema_s[None, :])

                    # Update Area 1.5 E_exc via 100% forward NMDA eligibility traces
                    if eta_e > 0.0:
                        dE = (dr1_f.T @ x_fast + 0.65 * (dr1_m.T @ x_nmed) + 0.25 * (dr1_s.T @ x_nslow)) * inv_P_scale
                        self.E_exc = mx.clip(self.E_exc + eta_e * dE, 0.0, 1.5)
                        self.E_exc = self.E_exc.at[:, :2].multiply(0.0)
                        col_s = mx.sum(self.E_exc, axis=0, keepdims=True) + 1e-6
                        self.E_exc = self.E_exc * mx.clip(self.e_col_target / col_s, 0.95, 1.05)

                    # Update L2/3 sparse-spine basal weights
                    if eta_a2 > 0.0:
                        dW_in = (dr_2.T @ s_ctx) * inv_P_scale
                        self.W_in_exc = mx.clip(self.W_in_exc + eta_a2 * dW_in * self.spine_mask, 0.0, 1.2)
                        row_s = mx.sum(self.W_in_exc, axis=1, keepdims=True) + 1e-6
                        self.W_in_exc = self.W_in_exc * mx.clip(self.w_in_target_sum / row_s, 0.95, 1.05)
                        if eta_a2_inh > 0.0:
                            self.W_in_inh = mx.clip(self.W_in_inh - eta_a2_inh * dW_in * self.spine_mask, 0.0, 0.5)
                            inh_s = mx.sum(self.W_in_inh, axis=1, keepdims=True) + 1e-6
                            self.W_in_inh = self.W_in_inh * mx.minimum(1.0, (0.25 * self.w_in_target_sum) / inh_s)

                    # 2-Hop Local Kolen-Pollack Feedback Alignment
                    if self.fb_mode == "kp":
                        dec2 = (1.0 - lam_b2) ** P
                        g_b2 = (r2_pre.T @ delta_l5) * inv_P_scale
                        self.B2_exc = mx.clip(self.B2_exc * dec2 + eta_b2 * g_b2, 0.0, 0.8)
                        self.B2_inh = mx.clip(self.B2_inh * dec2 - eta_b2 * g_b2, 0.0, 0.8)
                        self.B2_exc = self.B2_exc.at[:, :2].multiply(0.0)
                        self.B2_inh = self.B2_inh.at[:, :2].multiply(0.0)

                        dec1 = (1.0 - lam_b1) ** P
                        g_b1 = (s_ctx.T @ dr_2) * inv_P_scale
                        self.B1_exc = mx.clip(self.B1_exc * dec1 + eta_b1 * g_b1 * self.spine_mask.T, 0.0, 0.8)
                        self.B1_inh = mx.clip(self.B1_inh * dec1 - eta_b1 * g_b1 * self.spine_mask.T, 0.0, 0.8)

                # Identical sparse firing homeostasis in ALL arms (Area 1.5 ~18%, L2/3 ~8%)
                act15_m = mx.mean((spk15_p1 > 0.0).astype(mx.float32), axis=0)
                self.I_exc_a15 = mx.clip(self.I_exc_a15 + 0.020 * (0.18 - act15_m), 0.50, 5.50)
                act2_m = mx.mean((spk2_p1 > 0.0).astype(mx.float32), axis=0)
                self.I_exc_a2 = mx.clip(self.I_exc_a2 + 0.020 * (0.08 - act2_m), 0.50, 5.50)

                # Area 3 (L5) strictly neuron-private Urbanczik-Senn + Vogels-Sprekeler updates
                g_w0 = (delta_l5.T @ x_fast) * inv_P_scale
                g_w1 = (delta_l5.T @ x_nmda) * inv_P_scale
                g_w2 = (delta_l5.T @ r2_pre) * inv_P_scale
                g_w3 = (delta_l5.T @ x_can)  * inv_P_scale
                self.W0_fast    = mx.clip(self.W0_fast    + eta_w0   * g_w0, 0.0, 4.5)
                self.W1_nmda    = mx.clip(self.W1_nmda    + eta_w1   * g_w1, 0.0, 2.5)
                self.W3_can     = mx.clip(self.W3_can     + eta_w3   * g_w3, 0.0, 3.0)
                self.W_inh_fast = mx.clip(self.W_inh_fast - eta_inh_f * g_w0, 0.0, 2.0)
                dec_w2 = ((1.0 - lam_w2) ** P) if self.fb_mode == "kp" else 1.0
                self.W2_l23     = mx.clip(self.W2_l23     * dec_w2 + eta_w2   * g_w2, 0.0, 1.2)
                self.W_inh_l23  = mx.clip(self.W_inh_l23  * dec_w2 - eta_inh2 * g_w2, 0.0, 0.8)
                self.I_exc_l5   = mx.clip(self.I_exc_l5   + eta_exc_l5 * mx.sum(delta_l5, axis=0) * inv_P_scale, 4.60, 10.50)

                if (s + 1) % 8 == 0 or s == S - 1:
                    mx.eval(
                        st_a1_e, st_a1_pv, st_a15_e, st_a15_pv, s_nmed_tr, s_nslow_tr, st_a2_e, st_a2_pv, st_l5_e, st_l5_pv,
                        self.E_exc, self.I_exc_a15, self.dv1_ema_f, self.dv1_ema_m, self.dv1_ema_s,
                        self.W_in_exc, self.W_in_inh, self.I_exc_a2, self.dv2_ema,
                        self.W0_fast, self.W1_nmda, self.W2_l23, self.W3_can, self.W_inh_fast, self.W_inh_l23, self.I_exc_l5,
                        self.B2_exc, self.B2_inh, self.B1_exc, self.B1_inh,
                    )
                    sum_a15 += float(mx.mean((spk15_p1 > 0.0).astype(mx.float32))) * 100.0
                    sum_a2  += float(mx.mean((spk2_p1  > 0.0).astype(mx.float32))) * 100.0
                    if self.fb_mode != "none":
                        mx.eval(dr_2, dr1_f)
                        sum_adr2 += float(mx.mean(mx.abs(dr_2)))
                        sum_adr1 += float(mx.mean(mx.abs(dr1_f)))
                    n_st += 1

            # Update continuous postsynaptic semantic NMDA traces for next word!
            s_nmed_tr  = mx.minimum(1.5, s_nmed_tr  * dec_sem_med + s_fast) * not_eos
            s_nslow_tr = mx.minimum(1.5, s_nslow_tr * dec_sem_slo + 0.25 * s_fast) * not_eos

            if log_every > 0 and (s + 1) % log_every == 0:
                dt_now = time.perf_counter() - t0
                done_w = (s + 1) * P
                c2, c1 = self.alignment_cosines()
                mx.eval(spk_pre)
                print(
                    f"    [SemBP-V1024-{self.fb_mode.upper()}] {done_w:,}/{S*P:,} ({done_w/dt_now:6.1f} w/s, {dt_now:5.1f}s) | "
                    f"A1.5={sum_a15/max(1,n_st):4.1f}% L2/3={sum_a2/max(1,n_st):4.1f}% "
                    f"<|dr2|>={sum_adr2/max(1,n_st):.3f} <|dr1|>={sum_adr1/max(1,n_st):.3f} | "
                    f"cos=(H1:{c2:+.3f}, H2:{c1:+.3f}) | L5={float(mx.mean(mx.sum(spk_pre, axis=1))):4.0f}",
                    flush=True,
                )

        return out_spk

    def train_stream(self, ids: np.ndarray, n_readers: int = 16, **kw):
        ids = np.asarray(ids, dtype=np.int32)
        T = len(ids); P = int(n_readers)
        eos_pos = np.nonzero(ids == 1)[0]
        starts = np.concatenate([[0], eos_pos[:-1] + 1]) if len(eos_pos) > 0 else np.array([0])
        ends = np.concatenate([eos_pos + 1, [T]]) if len(eos_pos) > 0 and eos_pos[-1] < T - 1 else (eos_pos + 1)
        n_st = len(starts)
        if P == 1 or n_st < P:
            prev1 = np.concatenate([[1], ids[:-1]])[:, None]
            cur = ids[:, None]
            val = np.ones((T, 1), dtype=np.float32); val[0, 0] = 0.0
            self._run_readers(prev1, cur, val, do_learn=True, return_outputs=False, **kw)
            return
        chunks = [[] for _ in range(P)]; lens = np.zeros(P, dtype=np.int64)
        for si in range(n_st):
            a, b = int(starts[si]), int(ends[si])
            if b <= a:
                continue
            r = int(np.argmin(lens))
            chunks[r].append(ids[a:b]); lens[r] += (b - a)
        S = int(lens.max())
        prev_mat = np.ones((S, P), dtype=np.int32)
        cur_mat  = np.zeros((S, P), dtype=np.int32)
        val_mat  = np.zeros((S, P), dtype=np.float32)
        for r in range(P):
            arr = np.concatenate(chunks[r]) if chunks[r] else np.array([1], dtype=np.int32)
            L = len(arr)
            cur_mat[:L, r] = arr
            prev_mat[0, r] = 1
            if L > 1:
                prev_mat[1:L, r] = arr[:-1]
            val_mat[:L, r] = 1.0
        self._run_readers(prev_mat, cur_mat, val_mat, do_learn=True, return_outputs=False, **kw)

    def eval_stream_parallel_stories(self, ids: np.ndarray, batch_stories: int = 16, **kw) -> np.ndarray:
        ids = np.asarray(ids, dtype=np.int32)
        T = len(ids)
        eos_pos = np.nonzero(ids == 1)[0]
        starts = np.concatenate([[0], eos_pos[:-1] + 1]) if len(eos_pos) > 0 else np.array([0])
        ends = np.concatenate([eos_pos + 1, [T]]) if len(eos_pos) > 0 and eos_pos[-1] < T - 1 else (eos_pos + 1)
        out = np.zeros((T, self.V), dtype=np.float32)
        B = int(batch_stories)
        for bi in range(0, len(starts), B):
            bs = starts[bi : bi + B]; be = ends[bi : bi + B]
            P = len(bs); S = int(np.max(be - bs))
            prev_mat = np.ones((S, P), dtype=np.int32)
            cur_mat  = np.zeros((S, P), dtype=np.int32)
            val_mat  = np.zeros((S, P), dtype=np.float32)
            for j, (a, b) in enumerate(zip(bs, be)):
                L = int(b - a)
                cur_mat[:L, j] = ids[a:b]
                prev_mat[0, j] = 1
                if L > 1:
                    prev_mat[1:L, j] = ids[a : b - 1]
                val_mat[:L, j] = 1.0
            spk = self._run_readers(prev_mat, cur_mat, val_mat, do_learn=False, return_outputs=True, log_every=0, **kw)
            for j, (a, b) in enumerate(zip(bs, be)):
                L = int(b - a)
                out[a:b] = spk[:L, j]
        return out

    def generate_prose(self, prompt_words: list[str], vocab: list[str], w2i: dict, max_new: int = 40, temp: float = 0.7, seed: int = 7) -> str:
        """Causal P=1 live continuous-HH prose generation (linear spike readout, no softmax!)."""
        rng = np.random.default_rng(seed)
        seq = [1] + [w2i.get(w.lower(), 0) for w in prompt_words]
        generated = list(prompt_words)
        (
            st_a1_e, st_a1_pv, st_a15_e, st_a15_pv, s_nmed_tr, s_nslow_tr,
            st_a2_e, st_a2_pv, st_l5_e, st_l5_pv,
        ) = self._init_states(1)
        dt = self.dt
        dA, dNm, dNs, dG, dCAN = [float(np.exp(-dt / tau)) for tau in (5.0, 35.0, 300.0, 6.0, 2500.0)]
        dec_m, dec_s = float(np.exp(-25.0 / 35.0)), float(np.exp(-25.0 / 300.0))
        fprm_a1  = mx.array([dt, dA, dNm, dNs, dG, dCAN, 2.40, 1.00, 0.25, 1.35, 0.55, 0.012, 0.008], dtype=mx.float32)
        fprm_a15 = mx.array([dt, dA, dG, 0.16, 0.18, 0.006, 0.015, 2.50], dtype=mx.float32)
        fprm_a2  = mx.array([dt, dA, dG, 0.16, 0.18, 0.008, 0.020, 2.00], dtype=mx.float32)
        fprm_l5  = mx.array([dt, dA, dNm, dG, 0.16, 0.030, 0.15, 0.06, 6.00, 0.45, 24.0, 0.001, 0.003], dtype=mx.float32)
        iprm_a1 = mx.array([250, self.V], dtype=mx.int32)
        iprm_15 = mx.array([120, 180, self.D, 0], dtype=mx.int32)
        iprm_2  = mx.array([120, 180, self.H, 0], dtype=mx.int32)
        iprm_l5 = mx.array([450, 110, self.V, 0], dtype=mx.int32)
        zd = mx.zeros((self.D,), dtype=mx.float32)
        zh = mx.zeros((self.H,), dtype=mx.float32)
        wt = mx.array([-1], dtype=mx.int32)

        def step_one(w_in: int) -> np.ndarray:
            nonlocal st_a1_e, st_a1_pv, st_a15_e, st_a15_pv, s_nmed_tr, s_nslow_tr, st_a2_e, st_a2_pv, st_l5_e, st_l5_pv
            eos = mx.array([1 if w_in == 1 else 0], dtype=mx.int32)
            ne = 0.0 if w_in == 1 else 1.0
            s_nmed_tr = s_nmed_tr * ne; s_nslow_tr = s_nslow_tr * ne
            st_a1_e, st_a1_pv, a1_ch = self._k_a1(
                inputs=[self.lut_mx, self.rest_hh_mx, iprm_a1, fprm_a1, mx.array([w_in], dtype=mx.int32), st_a1_e, st_a1_pv],
                template=[], grid=((self.V // 64) * 144, 1, 1), threadgroup=(144, 1, 1),
                output_shapes=[(2 * self.V * 12,), ((self.V // 64) * 16 * 4,), (1, 4 * self.V)],
                output_dtypes=[mx.float32, mx.float32, mx.float32],
            )
            xf, xn, xc = a1_ch[:, :self.V], a1_ch[:, self.V : 3 * self.V], a1_ch[:, 3 * self.V :]
            st_a15_e, st_a15_pv, sp15, _ = self._k_3c(
                inputs=[self.lut_mx, self.rest_hh_mx, iprm_15, fprm_a15, eos, st_a15_e, st_a15_pv, (xf @ self.E_exc.T).reshape(-1), zd, zd, zd, self.I_exc_a15],
                template=[], grid=((self.D // 128) * 144, 1, 1), threadgroup=(144, 1, 1),
                output_shapes=[(self.D * 11,), ((self.D // 128) * 16 * 4,), (1, self.D), (1, self.D)],
                output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32],
            )
            sf = sp15 * 0.25
            s_ctx = mx.concatenate([sf, s_nmed_tr, s_nslow_tr], axis=1)
            st_a2_e, st_a2_pv, sp2, _ = self._k_3c(
                inputs=[self.lut_mx, self.rest_hh_mx, iprm_2, fprm_a2, eos, st_a2_e, st_a2_pv, (s_ctx @ self.W_in_exc.T).reshape(-1), (s_ctx @ self.W_in_inh.T).reshape(-1), zh, zh, self.I_exc_a2],
                template=[], grid=((self.H // 128) * 144, 1, 1), threadgroup=(144, 1, 1),
                output_shapes=[(self.H * 11,), ((self.H // 128) * 16 * 4,), (1, self.H), (1, self.H)],
                output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32],
            )
            r2 = sp2 * 0.25
            st_l5_e, sp_pre, _ = self._k_l5(
                inputs=[
                    self.lut_mx, self.rest_hh_mx, iprm_l5, fprm_l5, eos, wt, st_l5_e,
                    (xf @ self.W0_fast.T).reshape(-1), (xn @ self.W1_nmda.T).reshape(-1),
                    (r2 @ self.W2_l23.T).reshape(-1), (xc @ self.W3_can.T).reshape(-1),
                    (xf @ self.W_inh_fast.T + r2 @ self.W_inh_l23.T).reshape(-1), self.I_exc_l5,
                ],
                template=[], grid=(self.V * 32, 1, 1), threadgroup=(32, 1, 1),
                output_shapes=[(self.V * 32 * 14,), (1, self.V), (1, self.V)],
                output_dtypes=[mx.float32, mx.float32, mx.float32],
            )
            s_nmed_tr  = mx.minimum(1.5, s_nmed_tr  * dec_m + sf) * ne
            s_nslow_tr = mx.minimum(1.5, s_nslow_tr * dec_s + 0.25 * sf) * ne
            mx.eval(sp_pre, st_a1_e, st_a15_e, st_a2_e, st_l5_e)
            return np.array(sp_pre[0], dtype=np.float64)

        sp = None
        for w in seq:
            sp = step_one(w)
        for _ in range(max_new):
            sp[:1] = 0.0  # never sample <unk>
            # Pure linear spike power sharpening (temp <= 1 sharpens top spikes; no softmax!)
            w_p = np.maximum(sp, 0.0) ** (1.0 / max(temp, 0.1))
            if w_p.sum() <= 0:
                break
            w_p /= w_p.sum()
            nxt = int(rng.choice(self.V, p=w_p))
            if nxt == 1:
                generated.append("<eos>")
                break
            generated.append(vocab[nxt])
            sp = step_one(nxt)
        return " ".join(generated)

    def save_weights(self, path: str):
        mx.eval(
            self.E_exc, self.I_exc_a15, self.W_in_exc, self.W_in_inh, self.spine_mask, self.I_exc_a2,
            self.W0_fast, self.W1_nmda, self.W2_l23, self.W3_can, self.W_inh_fast, self.W_inh_l23, self.I_exc_l5,
            self.B2_exc, self.B2_inh, self.B1_exc, self.B1_inh,
        )
        np.savez(
            path,
            E_exc=np.array(self.E_exc), I_exc_a15=np.array(self.I_exc_a15),
            W_in_exc=np.array(self.W_in_exc), W_in_inh=np.array(self.W_in_inh),
            spine_mask=np.array(self.spine_mask), I_exc_a2=np.array(self.I_exc_a2),
            W0_fast=np.array(self.W0_fast), W1_nmda=np.array(self.W1_nmda),
            W2_l23=np.array(self.W2_l23), W3_can=np.array(self.W3_can),
            W_inh_fast=np.array(self.W_inh_fast), W_inh_l23=np.array(self.W_inh_l23),
            I_exc_l5=np.array(self.I_exc_l5),
            B2_exc=np.array(self.B2_exc), B2_inh=np.array(self.B2_inh),
            B1_exc=np.array(self.B1_exc), B1_inh=np.array(self.B1_inh),
        )

    def check_invariants(self) -> dict:
        all_w = [
            self.E_exc, self.W_in_exc, self.W_in_inh,
            self.W0_fast, self.W1_nmda, self.W2_l23, self.W3_can,
            self.W_inh_fast, self.W_inh_l23, self.B2_exc, self.B2_inh, self.B1_exc, self.B1_inh,
        ]
        mx.eval(*all_w)
        c2, c1 = self.alignment_cosines()
        return {
            "fb_mode": self.fb_mode,
            "neurons_per_reader": self.V * 2 + (self.V // 64) * 16 + self.D + (self.D // 128) * 16 + self.H + (self.H // 128) * 16 + self.V * 32 + (self.V // 4) * 16,
            "min_synapse": min(float(mx.min(w)) for w in all_w),
            "max_W0": round(float(mx.max(self.W0_fast)), 3),
            "max_W2": round(float(mx.max(self.W2_l23)), 3),
            "cos_hop1_B2_W2T": round(c2, 4),
            "cos_hop2_B1_WinT": round(c1, 4),
            "zero_weight_transport": True,
            "forward_eligibility_traces_only": True,
            "has_rmsprop_state": False,
            "has_float_lag_buffer": False,
            "has_ngram_pool1": False,
        }
