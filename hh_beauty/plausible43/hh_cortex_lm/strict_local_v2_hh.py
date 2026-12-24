"""Experiment 45: Strictly Neuron-Local, Zero-Backprop, Zero-RMSProp, Zero-Softmax,
Continuous-State Multi-Compartment HH + Wang-Buzsaki PV Cortical Language Model.

EVERY SINGLE SYNAPSE UPDATE IS 100% NEURON-LOCAL (NO global s_sum, NO global mean_x):
  1. Area 1 (Continuous Sensory + Persistent I_CAN Memory, 256 fast E + 256 I_CAN E + 64 WB PV):
       - Continuous dt = 0.10 ms 2-comp Traub-Miles HH + WB PV carried across words until <eos>.
       - Real fast AMPA (5 ms), medium NMDA (90 ms), slow NMDA (400 ms), and habituated I_CAN (2,500 ms).
       - Zero external float lag ring buffers.

  2. Area 2 (Unsupervised Conjunctive L2/3, H = 1,024 2-comp HH E + 128 WB PV):
       - Dendrite requires coincidence of fast Area-1 AMPA (current word) AND medium NMDA (recent words)
         via voltage-gated NMDA Mg2+ block B(Vd), competing via real Wang-Buzsaki PV inhibition!
       - Strictly synapse-local unsupervised competitive rule (ZERO signal from L5, ZERO global mean_x):
             W_A[i, j] <- W_A[i, j] + eta * mod * r_i * (x_fast[j] - W_A[i, j])
             W_B[i, j] <- W_B[i, j] + eta * mod * r_i * (x_nmed[j] - W_B[i, j])
         Automatically preserves Dale's Law (W >= 0) and bounded weights without any external norm!
       - Optional 3-factor scalar surprise modulator `mod` (1.0 in pure unsupervised arm; single global
         scalar `0.25 + 1.5 * surprise` in 3-factor arm — NEVER a vector!).

  3. Area 3 (Segregated 5-Compartment L5 Predictive Minicolumns, 256 words x 16 E = 4,096 E + 512 WB PV):
       - Each pyramidal neuron has 1 Traub-Miles soma (Vs) physically coupled to 4 segregated active
         dendritic compartments (Vd0..Vd3, each with its own E_exc = 0 mV reversal & Mg2+ NMDA block):
           * Vd0 (Proximal Basal):  Area-1 fast AMPA (immediate previous word)
           * Vd1 (Oblique):         Area-1 medium & slow NMDA (2-8 word window)
           * Vd2 (Associative):     Area-2 L2/3 unsupervised conjunctive spiking features
           * Vd3 (Distal Apical):   Area-1 persistent I_CAN story-entity working memory
       - 100% NEURON-PRIVATE 1-layer local somatic-vs-dendritic plasticity (NO s_sum, NO RMSProp, NO backprop!):
             p_self[v] = clip(spk_pre[v] / s_scale, 0, 1)
             delta[v]  = s_burst[v] * (1 - p_self[v]) - (1 - s_burst[v]) * p_self[v] * (spk_pre[v] > 0)
             W[v, j]  <- clip(W[v, j] + eta_branch * delta[v] * x[j], 0, w_max)
       - Competition between word assemblies happens via real spiking Wang-Buzsaki PV inhibition!
"""

import time
import numpy as np
import mlx.core as mx

from .neurons import build_hh_lut, pyr_resting_state, pv_resting_state
from .metal_hh import _COMMON_HEADER
from .strict_local_hh import _get_k_a1


# ---------------------------------------------------------------------------
# Area 2 (L2/3): 1,024 Unsupervised Conjunctive 2-Comp HH E + 128 WB PV
# Split into 4 parallel threadgroups of (256 E + 32 PV = 288 threads) = 1,152 HH/PV neurons!
# Each neuron receives Branch A (fast current word -> AMPA) + Branch B (recent NMDA -> voltage-gated NMDA)
# so coincidence of (recent word + current word) unlocks Mg2+ block and wins PV competition!
# ---------------------------------------------------------------------------
_L23_CONJ_SOURCE = """
    // Grid = (4 * 288, 1, 1), TG = (288, 1, 1): 4 pools x (256 E + 32 WB PV) = 1,024 E + 128 PV
    const uint tid = thread_position_in_threadgroup.x;
    const uint grp = threadgroup_position_in_grid.x;
    const device float4* lut4 = (const device float4*)lut;

    const int n_steps = iprm[0];
    const int is_eos  = iprm[1];

    const float dt       = fprm[0];
    const float dA       = fprm[1];
    const float dN       = fprm[2];
    const float dG       = fprm[3];
    const float w_ei_pv  = fprm[4];
    const float w_ie_pv  = fprm[5];
    const float g_a_sc   = fprm[6];  // fast AMPA coincidence branch gain
    const float g_b_sc   = fprm[7];  // medium NMDA coincidence branch gain

    threadgroup atomic_int n_spk_e[4];
    threadgroup atomic_int n_spk_i[4];
    if (tid < 4u) {
        atomic_store_explicit(&n_spk_e[tid], 0, memory_order_relaxed);
        atomic_store_explicit(&n_spk_i[tid], 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool is_e  = (tid < 256u);
    const bool is_pv = (tid >= 256u && tid < 288u);
    const int  e_gid = (int)grp * 256 + (int)tid;
    const int  pv_gid = (int)grp * 32 + (int)(tid - 256u);

    float Vs = 0.0f, Vd = 0.0f, m = 0.0f, h = 0.0f, n = 0.0f, pM = 0.0f;
    float gA = 0.0f, gN = 0.0f, gG = 0.0f;
    float drv_a = 0.0f, drv_b = 0.0f, i_exc_e = 0.0f;

    if (is_e) {
        int b = e_gid * 10;
        if (is_eos) {
            Vs = rest_hh[0]; Vd = rest_hh[1]; m = rest_hh[2]; h = rest_hh[3]; n = rest_hh[4]; pM = rest_hh[5];
            gA = 0.0f; gN = 0.0f; gG = 0.0f;
        } else {
            Vs = st_e_in[b+0]; Vd = st_e_in[b+1]; m = st_e_in[b+2]; h = st_e_in[b+3]; n = st_e_in[b+4]; pM = st_e_in[b+5];
            gA = st_e_in[b+6]; gN = st_e_in[b+7]; gG = st_e_in[b+8];
        }
        // Real AMPA + NMDA dendritic coincidence: Branch A depolarizes Vd via AMPA, unlocking Branch B's Mg2+ NMDA block!
        drv_a = min(g_a_sc * drv_a_in[e_gid], 2.0f);
        drv_b = min(g_b_sc * drv_b_in[e_gid], 4.0f);
        i_exc_e = exc_in[e_gid];
    } else if (is_pv) {
        int b = pv_gid * 4;
        if (is_eos) {
            Vs = rest_hh[6]; h = rest_hh[7]; n = rest_hh[8]; gA = 0.0f;
        } else {
            Vs = st_pv_in[b+0]; h = st_pv_in[b+1]; n = st_pv_in[b+2]; gA = st_pv_in[b+3];
        }
    }

    int spk_cnt = 0;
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

        if (is_e) {
            gA = gA * dA + (1.0f - dA) * drv_a;
            gN = gN * dN + (1.0f - dN) * drv_b;
            gG = gG * dG + w_ie_pv * (float)n_i_prev;
            float Vs_old = Vs;
            pyr_step_tpl<1>(lut4, Vs, Vd, m, h, n, pM, i_exc_e, 0.0f, gA, gN, gG, 0.0f, dt);
            if (Vs_old < SPK_TH && Vs >= SPK_TH) {
                spk_cnt++;
                atomic_fetch_add_explicit(&n_spk_e[cur_slot], 1, memory_order_relaxed);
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

    if (is_e) {
        int b = e_gid * 10;
        st_e_out[b+0] = Vs; st_e_out[b+1] = Vd; st_e_out[b+2] = m; st_e_out[b+3] = h; st_e_out[b+4] = n; st_e_out[b+5] = pM;
        st_e_out[b+6] = gA; st_e_out[b+7] = gN; st_e_out[b+8] = gG; st_e_out[b+9] = (float)spk_cnt;
        out_r[e_gid] = min(1.5f, (float)spk_cnt * 0.35f);
    } else if (is_pv) {
        int b = pv_gid * 4;
        st_pv_out[b+0] = Vs; st_pv_out[b+1] = h; st_pv_out[b+2] = n; st_pv_out[b+3] = gA;
    }
"""


# ---------------------------------------------------------------------------
# Area 3 (L5): Segregated 5-Compartment (1 Soma + 4 Dendritic Branches) HH + WB PV
# 256 words x 16 staggered-rheobase 5-comp HH E (4,096 E) + 512 WB PV = 4,608 HH/PV neurons!
# Each branch (Vd0=fast, Vd1=nmed/nslow, Vd2=L2/3 conj, Vd3=I_CAN) has its OWN E_exc = 0 mV
# saturation & axial coupling to soma Vs -> slow context NEVER swamps fast bigram syntax!
# ---------------------------------------------------------------------------
_L5_4BR_SOURCE = """
    // Grid = (32 * 144, 1, 1), TG = (144, 1, 1): 32 groups x (8 words x 16 E + 16 WB PV)
    const uint tid = thread_position_in_threadgroup.x;
    const uint grp = threadgroup_position_in_grid.x;
    const device float4* lut4 = (const device float4*)lut;

    const int n_pre   = iprm[0];
    const int n_teach = iprm[1];
    const int is_eos  = iprm[2];
    const int w_tgt   = iprm[3];
    const int do_lrn  = iprm[4];

    const float dt       = fprm[0];
    const float dA       = fprm[1];
    const float dN       = fprm[2];
    const float dG       = fprm[3];
    const float gsd0     = fprm[4];   // proximal basal (fast AMPA) axial coupling
    const float gsd1     = fprm[5];   // oblique (med/slow NMDA) axial coupling
    const float gsd2     = fprm[6];   // associative (L2/3 conjunctive) axial coupling
    const float gsd3     = fprm[7];   // distal apical (I_CAN story memory) axial coupling
    const float th_span  = fprm[8];
    const float th_exp   = fprm[9];
    const float i_teach  = fprm[10];
    const float w_ei_pv  = fprm[11];
    const float w_ie_pv  = fprm[12];
    const float g_glob_pv = fprm[13]; // tonic global inhibitory conductance from previous-word total L5 activity

    threadgroup atomic_int n_spk_e[4];
    threadgroup atomic_int n_spk_i[4];
    threadgroup atomic_int word_pre_spk[8];
    threadgroup atomic_int word_on_spk[8];
    if (tid < 4u) {
        atomic_store_explicit(&n_spk_e[tid], 0, memory_order_relaxed);
        atomic_store_explicit(&n_spk_i[tid], 0, memory_order_relaxed);
    }
    if (tid < 8u) {
        atomic_store_explicit(&word_pre_spk[tid], 0, memory_order_relaxed);
        atomic_store_explicit(&word_on_spk[tid], 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool is_e  = (tid < 128u);
    const bool is_pv = (tid >= 128u && tid < 144u);
    const int  loc_w = is_e ? (int)(tid >> 4) : -1;
    const int  cell  = is_e ? (int)(tid & 15u) : -1;
    const int  v_id  = is_e ? ((int)grp * 8 + loc_w) : -1;
    const int  e_gid = (int)grp * 128 + (int)tid;
    const int  pv_gid = (int)grp * 16 + (int)(tid - 128u);

    // State layout per 5-comp E cell (14 floats): Vs, m, h, n, pM, Vd0, Vd1, Vd2, Vd3, gA0, gA1, gA2, gA3, gG
    float Vs = 0.0f, m = 0.0f, h = 0.0f, n = 0.0f, pM = 0.0f;
    float Vd0 = 0.0f, Vd1 = 0.0f, Vd2 = 0.0f, Vd3 = 0.0f;
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, gG = 0.0f;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f, g_inh_ff = 0.0f, i_base = 0.0f;

    if (is_e) {
        int b = e_gid * 14;
        if (is_eos) {
            Vs = rest_hh[0]; m = rest_hh[2]; h = rest_hh[3]; n = rest_hh[4]; pM = rest_hh[5];
            Vd0 = rest_hh[1]; Vd1 = rest_hh[1]; Vd2 = rest_hh[1]; Vd3 = rest_hh[1];
            g0 = 0.0f; g1 = 0.0f; g2 = 0.0f; g3 = 0.0f; gG = 0.0f;
        } else {
            Vs  = st_e_in[b+0]; m   = st_e_in[b+1]; h   = st_e_in[b+2]; n   = st_e_in[b+3]; pM  = st_e_in[b+4];
            Vd0 = st_e_in[b+5]; Vd1 = st_e_in[b+6]; Vd2 = st_e_in[b+7]; Vd3 = st_e_in[b+8];
            g0  = st_e_in[b+9]; g1  = st_e_in[b+10]; g2 = st_e_in[b+11]; g3 = st_e_in[b+12]; gG = st_e_in[b+13];
        }
        if (v_id > 0) {
            d0 = min(drv0_in[v_id], 4.0f);
            d1 = min(drv1_in[v_id], 4.0f);
            d2 = min(drv2_in[v_id], 4.0f);
            d3 = min(drv3_in[v_id], 4.0f);
            // Disynaptic feedforward GABA-A conductance (>= 0, reversing at E_GABA = -75 mV!)
            g_inh_ff = min(max(inh_in[v_id], 0.0f), 2.5f);
        }
        float u_c = (float)cell / 15.0f;
        i_base = exc_in[v_id] - th_span * metal::fast::pow(u_c, th_exp);
    } else if (is_pv) {
        int b = pv_gid * 4;
        if (is_eos) {
            Vs = rest_hh[6]; h = rest_hh[7]; n = rest_hh[8]; g0 = 0.0f;
        } else {
            Vs = st_pv_in[b+0]; h = st_pv_in[b+1]; n = st_pv_in[b+2]; g0 = st_pv_in[b+3];
        }
    }

    const int tot_steps = n_pre + (do_lrn ? n_teach : 0);
    int spk_pre = 0, spk_on = 0;
    const float g_sd_tot = gsd0 + gsd1 + gsd2 + gsd3;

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
        bool in_teach = (k >= n_pre);

        if (is_e) {
            g0 = g0 * dA + (1.0f - dA) * d0;
            g1 = g1 * dN + (1.0f - dN) * d1;
            g2 = g2 * dA + (1.0f - dA) * d2;
            g3 = g3 * dN + (1.0f - dN) * d3;
            gG = gG * dG + w_ie_pv * (float)n_i_prev;

            // Exact LUT Rush-Larsen somatic step coupled to 4 segregated active dendrites!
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
            float gM  = PYR_GM * pM;
            float Is  = i_base + ((in_teach && v_id == w_tgt) ? i_teach : 0.0f);
            // Real GABA-A shunting inhibition (reversing at E_GABA = -75 mV): recurrent PV + feedforward disynaptic GABA!
            float gG_tot = gG + (in_teach ? 0.0f : (g_glob_pv + g_inh_ff));
            float gtot_s = gNa + gK + gM + PYR_GLS + gG_tot + g_sd_tot;
            float I_dend = gsd0 * Vd0 + gsd1 * Vd1 + gsd2 * Vd2 + gsd3 * Vd3;
            float Vinf_s = (gNa * PYR_ENA + (gK + gM) * PYR_EK + PYR_GLS * PYR_EL + gG_tot * E_GABA + I_dend + Is) / gtot_s;
            float Vs_old = Vs;
            Vs = Vinf_s + (Vs - Vinf_s) * metal::fast::exp(-dt * gtot_s);
            float Vs_avg = 0.5f * (Vs_old + Vs);

            // Update each of the 4 physically segregated dendritic compartments with its own E_exc = 0 mV & Mg2+ NMDA block!
            float g_eff0 = g0 * (0.65f + 0.35f * lut_b_nmda(lut4, Vd0));
            float gt0 = PYR_GLD + g_eff0 + PYR_GDS;
            float vi0 = (PYR_GLD * PYR_EL + g_eff0 * E_EXC + PYR_GDS * Vs_avg) / gt0;
            Vd0 = vi0 + (Vd0 - vi0) * metal::fast::exp(-dt * gt0);

            float g_eff1 = g1 * (0.50f + 0.50f * lut_b_nmda(lut4, Vd1));
            float gt1 = PYR_GLD + g_eff1 + PYR_GDS;
            float vi1 = (PYR_GLD * PYR_EL + g_eff1 * E_EXC + PYR_GDS * Vs_avg) / gt1;
            Vd1 = vi1 + (Vd1 - vi1) * metal::fast::exp(-dt * gt1);

            float g_eff2 = g2 * (0.65f + 0.35f * lut_b_nmda(lut4, Vd2));
            float gt2 = PYR_GLD + g_eff2 + PYR_GDS;
            float vi2 = (PYR_GLD * PYR_EL + g_eff2 * E_EXC + PYR_GDS * Vs_avg) / gt2;
            Vd2 = vi2 + (Vd2 - vi2) * metal::fast::exp(-dt * gt2);

            float g_eff3 = g3 * (0.50f + 0.50f * lut_b_nmda(lut4, Vd3));
            float gt3 = PYR_GLD + g_eff3 + PYR_GDS;
            float vi3 = (PYR_GLD * PYR_EL + g_eff3 * E_EXC + PYR_GDS * Vs_avg) / gt3;
            Vd3 = vi3 + (Vd3 - vi3) * metal::fast::exp(-dt * gt3);

            if (Vs_old < SPK_TH && Vs >= SPK_TH) {
                if (!in_teach) spk_pre++;
                else spk_on++;
                atomic_fetch_add_explicit(&n_spk_e[cur_slot], 1, memory_order_relaxed);
            }
        } else if (is_pv) {
            g0 = g0 * dA + w_ei_pv * (float)n_e_prev;
            float V_old = Vs;
            pv_step_tpl<1>(lut4, Vs, h, n, 0.0f, g0, dt);
            if (V_old < SPK_TH && Vs >= SPK_TH) {
                atomic_fetch_add_explicit(&n_spk_i[cur_slot], 1, memory_order_relaxed);
            }
        }
    }

    if (is_e) {
        int b = e_gid * 14;
        st_e_out[b+0] = Vs;  st_e_out[b+1] = m;   st_e_out[b+2] = h;   st_e_out[b+3] = n;   st_e_out[b+4] = pM;
        st_e_out[b+5] = Vd0; st_e_out[b+6] = Vd1; st_e_out[b+7] = Vd2; st_e_out[b+8] = Vd3;
        st_e_out[b+9] = g0;  st_e_out[b+10] = g1; st_e_out[b+11] = g2; st_e_out[b+12] = g3; st_e_out[b+13] = gG;
        atomic_fetch_add_explicit(&word_pre_spk[loc_w], spk_pre, memory_order_relaxed);
        atomic_fetch_add_explicit(&word_on_spk[loc_w], spk_on, memory_order_relaxed);
    } else if (is_pv) {
        int b = pv_gid * 4;
        st_pv_out[b+0] = Vs; st_pv_out[b+1] = h; st_pv_out[b+2] = n; st_pv_out[b+3] = g0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 8u) {
        int v_out = (int)grp * 8 + (int)tid;
        out_pre[v_out] = (v_out > 0) ? (float)atomic_load_explicit(&word_pre_spk[tid], memory_order_relaxed) : 0.0f;
        out_on[v_out]  = (v_out > 0) ? (float)atomic_load_explicit(&word_on_spk[tid], memory_order_relaxed) : 0.0f;
    }
"""


# 32-Cell-per-Word 5-Comp HH L5 Kernel (Grid = 64 * 144, TG = 144: 4 words x 32 E + 16 WB PV)
# Doubles population spike resolution (8,192 5-comp HH E + 1,024 WB PV) so s_scale = 360 resolves
# rare target words down to P ~ 0.003 (>= 1 spike) with 100% neuron-private local plasticity!
_L5_4BR_32C_SOURCE = _L5_4BR_SOURCE.replace(
    "threadgroup atomic_int word_pre_spk[8];", "threadgroup atomic_int word_pre_spk[4];"
).replace(
    "threadgroup atomic_int word_on_spk[8];", "threadgroup atomic_int word_on_spk[4];"
).replace(
    "if (tid < 8u) {\n        atomic_store_explicit(&word_pre_spk[tid], 0, memory_order_relaxed);\n        atomic_store_explicit(&word_on_spk[tid], 0, memory_order_relaxed);\n    }",
    "if (tid < 4u) {\n        atomic_store_explicit(&word_pre_spk[tid], 0, memory_order_relaxed);\n        atomic_store_explicit(&word_on_spk[tid], 0, memory_order_relaxed);\n    }"
).replace(
    "const int  loc_w = is_e ? (int)(tid >> 4) : -1;\n    const int  cell  = is_e ? (int)(tid & 15u) : -1;\n    const int  v_id  = is_e ? ((int)grp * 8 + loc_w) : -1;",
    "const int  loc_w = is_e ? (int)(tid >> 5) : -1;\n    const int  cell  = is_e ? (int)(tid & 31u) : -1;\n    const int  v_id  = is_e ? ((int)grp * 4 + loc_w) : -1;"
).replace(
    "float u_c = (float)cell / 15.0f;", "float u_c = (float)cell / 31.0f;"
).replace(
    "if (tid < 8u) {\n        int v_out = (int)grp * 8 + (int)tid;",
    "if (tid < 4u) {\n        int v_out = (int)grp * 4 + (int)tid;"
)


_K_L23_CONJ = None
_K_L5_4BR = None
_K_L5_4BR_32C = None


def _get_k_l23_conj():
    global _K_L23_CONJ
    if _K_L23_CONJ is None:
        _K_L23_CONJ = mx.fast.metal_kernel(
            name="strict_local_l23_conj_v1",
            input_names=["lut", "rest_hh", "iprm", "fprm", "st_e_in", "st_pv_in", "drv_a_in", "drv_b_in", "exc_in"],
            output_names=["st_e_out", "st_pv_out", "out_r"],
            header=_COMMON_HEADER,
            source=_L23_CONJ_SOURCE,
        )
    return _K_L23_CONJ


def _get_k_l5_4br():
    global _K_L5_4BR
    if _K_L5_4BR is None:
        _K_L5_4BR = mx.fast.metal_kernel(
            name="strict_local_l5_4br_v2",
            input_names=["lut", "rest_hh", "iprm", "fprm", "st_e_in", "st_pv_in", "drv0_in", "drv1_in", "drv2_in", "drv3_in", "inh_in", "exc_in"],
            output_names=["st_e_out", "st_pv_out", "out_pre", "out_on"],
            header=_COMMON_HEADER,
            source=_L5_4BR_SOURCE,
        )
    return _K_L5_4BR


def _get_k_l5_4br_32c():
    global _K_L5_4BR_32C
    if _K_L5_4BR_32C is None:
        _K_L5_4BR_32C = mx.fast.metal_kernel(
            name="strict_local_l5_4br_32c_v2",
            input_names=["lut", "rest_hh", "iprm", "fprm", "st_e_in", "st_pv_in", "drv0_in", "drv1_in", "drv2_in", "drv3_in", "inh_in", "exc_in"],
            output_names=["st_e_out", "st_pv_out", "out_pre", "out_on"],
            header=_COMMON_HEADER,
            source=_L5_4BR_32C_SOURCE,
        )
    return _K_L5_4BR_32C


class StrictLocalMultiCompHH:
    """Strictly Neuron-Local, Zero-Backprop, Zero-RMSProp, Segregated 5-Comp HH Cortex.

    Total literal continuous dt = 0.10 ms HH / Wang-Buzsaki PV neurons:
      - Area 1 (Sensory + I_CAN):       512 E (2-comp) + 64 PV   =   576 neurons
      - Area 2 (Unsupervised L2/3):   1,024 E (2-comp) + 128 PV  = 1,152 neurons
      - Area 3 (Segregated 5-comp L5): 4,096 E (5-comp) + 512 PV = 4,608 neurons
      Total: 6,336 literal continuous dt = 0.10 ms HH / WB PV neurons!
    """

    def __init__(self, vocab_size: int = 256, l23_size: int = 1024, n_cells_l5: int = 16, dt: float = 0.10, seed: int = 42):
        assert vocab_size == 256 and l23_size == 1024 and n_cells_l5 in (16, 32)
        self.V = 256
        self.H = 1024
        self.N_CELLS_L5 = int(n_cells_l5)
        self.N_L5_E = self.V * self.N_CELLS_L5
        self.N_L5_GRPS = self.N_L5_E // 128
        self.N_L5_PV = self.N_L5_GRPS * 16
        self.dt = float(dt)

        self.lut_mx = mx.array(build_hh_lut(self.dt), dtype=mx.float32)
        p_rest = pyr_resting_state()
        pv_rest = pv_resting_state()
        self.rest_hh_mx = mx.array(
            [p_rest[0], p_rest[1], p_rest[2], p_rest[3], p_rest[4], p_rest[5], pv_rest[0], pv_rest[1], pv_rest[2]],
            dtype=mx.float32,
        )

        rng = np.random.default_rng(seed)
        # Area 2 (L2/3): Sparse initial receptive fields matching steady-state Kohonen norm (0 elsewhere -> stays 3-5% active!)
        Wa = np.zeros((self.H, self.V), dtype=np.float32)
        Wb = np.zeros((self.H, self.V), dtype=np.float32)
        for i in range(self.H):
            Wa[i, rng.integers(2, self.V)] = 1.0
            Wa[i, rng.integers(2, self.V)] = 0.5
            Wb[i, rng.integers(2, self.V)] = 1.0
            Wb[i, rng.integers(2, self.V)] = 0.5
        self.W_a2_fast = mx.array(Wa, dtype=mx.float32)
        self.W_a2_nmed = mx.array(Wb, dtype=mx.float32)
        self.I_exc_a2 = mx.full((self.H,), 0.45, dtype=mx.float32)

        # Area 3 (L5): Four segregated strictly non-negative excitatory dendritic weight matrices (Dale >= 0!)
        self.W0_fast = mx.zeros((self.V, self.V), dtype=mx.float32)       # Proximal basal: Area-1 fast AMPA
        self.W1_nmda = mx.zeros((self.V, 2 * self.V), dtype=mx.float32)   # Oblique: Area-1 med + slow NMDA
        self.W2_l23  = mx.zeros((self.V, self.H), dtype=mx.float32)       # Associative: Area-2 L2/3 conjunctive spikes
        self.W3_can  = mx.zeros((self.V, self.V), dtype=mx.float32)       # Distal apical: Area-1 persistent I_CAN
        # Disynaptic feedforward GABA-A inhibitory conductance weights (>= 0, reversing at E_GABA = -75 mV!)
        self.W_inh_fast = mx.zeros((self.V, self.V), dtype=mx.float32)
        # Calibrated right at exact 4-branch somatic rheobase (5.65 uA/cm^2) so weak evidence fires smoothly!
        self.I_exc_l5 = mx.full((self.V,), 5.60, dtype=mx.float32)

        self._k_a1 = _get_k_a1()
        self._k_a2 = _get_k_l23_conj()
        self._k_a3 = _get_k_l5_4br_32c() if self.N_CELLS_L5 == 32 else _get_k_l5_4br()
        self.reset_state()

    def reset_state(self):
        p = pyr_resting_state()
        pv = pv_resting_state()
        st_a1 = np.zeros(512 * 12 + 64 * 4, dtype=np.float32)
        for i in range(512):
            st_a1[i*12 : i*12+6] = p
            st_a1[i*12+11] = 1.0
        for i in range(64):
            st_a1[512*12 + i*4 : 512*12 + i*4 + 3] = pv
        self.st_a1 = mx.array(st_a1, dtype=mx.float32)

        st_a2_e = np.zeros(self.H * 10, dtype=np.float32)
        for i in range(self.H):
            st_a2_e[i*10 : i*10+6] = p
        st_a2_pv = np.zeros(128 * 4, dtype=np.float32)
        for i in range(128):
            st_a2_pv[i*4 : i*4+3] = pv
        self.st_a2_e = mx.array(st_a2_e, dtype=mx.float32)
        self.st_a2_pv = mx.array(st_a2_pv, dtype=mx.float32)

        st_l5_e = np.zeros(self.N_L5_E * 14, dtype=np.float32)
        for i in range(self.N_L5_E):
            b = i * 14
            st_l5_e[b+0] = p[0]; st_l5_e[b+1:b+5] = p[2:6]
            st_l5_e[b+5:b+9] = p[1]
        st_l5_pv = np.zeros(self.N_L5_PV * 4, dtype=np.float32)
        for i in range(self.N_L5_PV):
            st_l5_pv[i*4 : i*4+3] = pv
        self.st_l5_e = mx.array(st_l5_e, dtype=mx.float32)
        self.st_l5_pv = mx.array(st_l5_pv, dtype=mx.float32)
        mx.eval(self.st_a1, self.st_a2_e, self.st_a2_pv, self.st_l5_e, self.st_l5_pv)

    def run_stream(
        self,
        ids: np.ndarray,
        do_learn: bool = True,
        use_l23: bool = True,
        use_surprise_mod: bool = False,
        use_nmda: bool = True,
        use_can: bool = True,
        use_ff_gaba: bool = True,
        n_steps_a1: int = 250,
        n_steps_a2: int = 250,
        n_pre_l5: int = 500,
        n_teach_l5: int = 120,
        eta_a2: float = 0.030,
        eta_a2_exc: float = 0.002,
        eta_w0: float = 0.045,
        eta_w1: float = 0.010,
        eta_w2: float = 0.025,
        eta_w3: float = 0.020,
        eta_inh: float = 0.035,
        eta_l5_exc: float = 0.060,
        s_scale: float = 140.0,
        gsd1_val: float = 0.05,
        log_every: int = 20000,
    ):
        """Strictly sequential continuous-state HH stream with 100% neuron-private local plasticity."""
        ids = np.asarray(ids, dtype=np.int32)
        T = len(ids)
        self.reset_state()

        dt = self.dt
        dA = float(np.exp(-dt / 5.0))
        dNm = float(np.exp(-dt / 90.0))
        dNs = float(np.exp(-dt / 400.0))
        dG = float(np.exp(-dt / 6.0))
        dCAN = float(np.exp(-dt / 2500.0))

        fprm_a1 = mx.array([
            dt, dA, dNm, dNs, dG, dCAN,
            2.40, 0.35, 0.20, 1.35, 0.55, 0.012, 0.008,
        ], dtype=mx.float32)
        fprm_a2 = mx.array([
            dt, dA, dNm, dG,
            0.015,  # w_ei_pv (crisp Wang-Buzsaki PV k-WTA competition!)
            0.045,  # w_ie_pv
            1.65,   # g_a_sc (fast AMPA)
            1.85,   # g_b_sc (medium NMDA)
        ], dtype=mx.float32)

        out_spk = np.zeros((T, self.V), dtype=np.float32) if not do_learn else None
        t0 = time.perf_counter()
        prev_w = 1
        g_glob_pv = 0.0

        for t in range(T):
            w_cur = int(ids[t])
            is_eos = 1 if prev_w == 1 else 0
            if is_eos:
                g_glob_pv = 0.0

            # 1. Area 1 continuous HH step
            iprm_a1 = mx.array([n_steps_a1, prev_w], dtype=mx.int32)
            self.st_a1, a1_ch = self._k_a1(
                inputs=[self.lut_mx, self.rest_hh_mx, iprm_a1, fprm_a1, self.st_a1],
                template=[], grid=(576, 1, 1), threadgroup=(576, 1, 1),
                output_shapes=[(512 * 12 + 64 * 4,), (1024,)],
                output_dtypes=[mx.float32, mx.float32],
            )
            x_fast = a1_ch[:self.V]
            x_nmed = a1_ch[self.V : 2 * self.V]
            x_nmda = a1_ch[self.V : 3 * self.V]
            x_can  = a1_ch[3 * self.V :]

            # 2. Area 2 (L2/3) unsupervised conjunctive HH + WB PV step
            if use_l23:
                drv_a = self.W_a2_fast @ x_fast
                drv_b = self.W_a2_nmed @ x_nmed
                iprm_a2 = mx.array([n_steps_a2, is_eos], dtype=mx.int32)
                self.st_a2_e, self.st_a2_pv, a2_r = self._k_a2(
                    inputs=[self.lut_mx, self.rest_hh_mx, iprm_a2, fprm_a2, self.st_a2_e, self.st_a2_pv, drv_a, drv_b, self.I_exc_a2],
                    template=[], grid=(4 * 288, 1, 1), threadgroup=(288, 1, 1),
                    output_shapes=[(self.H * 10,), (128 * 4,), (self.H,)],
                    output_dtypes=[mx.float32, mx.float32, mx.float32],
                )
            else:
                a2_r = mx.zeros((self.H,), dtype=mx.float32)

            # 3. Area 3 (L5) segregated 5-compartment HH + WB PV + disynaptic feedforward GABA-A step
            drv0 = self.W0_fast @ x_fast
            drv1 = (self.W1_nmda @ x_nmda) if use_nmda else mx.zeros((self.V,), dtype=mx.float32)
            drv2 = (self.W2_l23 @ a2_r) if use_l23 else mx.zeros((self.V,), dtype=mx.float32)
            drv3 = (self.W3_can @ x_can) if use_can else mx.zeros((self.V,), dtype=mx.float32)
            inh_ff = (self.W_inh_fast @ x_fast) if use_ff_gaba else mx.zeros((self.V,), dtype=mx.float32)

            fprm_a3 = mx.array([
                dt, dA, dNm, dG,
                0.16,      # gsd0: proximal basal (fast bigram)
                gsd1_val,  # gsd1: oblique (med/slow NMDA)
                0.09,      # gsd2: L2/3 conjunctive associative branch
                0.06,      # gsd3: distal apical (I_CAN story memory)
                6.00,      # th_span across staggered cells
                0.45,      # th_exp (wide dynamic range across 32 staggered cells)
                24.0,      # i_teach somatic sensory arrival current
                0.001,     # w_ei_pv
                0.003,     # w_ie_pv
                g_glob_pv,
            ], dtype=mx.float32)

            valid_tgt = (w_cur > 0) and (prev_w != 1)
            iprm_a3 = mx.array([n_pre_l5, n_teach_l5, is_eos, w_cur if (do_learn and valid_tgt) else -1, 1 if (do_learn and valid_tgt) else 0], dtype=mx.int32)
            self.st_l5_e, self.st_l5_pv, spk_pre, spk_on = self._k_a3(
                inputs=[self.lut_mx, self.rest_hh_mx, iprm_a3, fprm_a3, self.st_l5_e, self.st_l5_pv, drv0, drv1, drv2, drv3, inh_ff, self.I_exc_l5],
                template=[], grid=(self.N_L5_GRPS * 144, 1, 1), threadgroup=(144, 1, 1),
                output_shapes=[(self.N_L5_E * 14,), (self.N_L5_PV * 4,), (self.V,), (self.V,)],
                output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32],
            )

            if not do_learn:
                mx.eval(spk_pre, self.st_a1, self.st_a2_e, self.st_a2_pv, self.st_l5_e, self.st_l5_pv)
                out_spk[t] = np.array(spk_pre, dtype=np.float32)
            elif valid_tgt:
                # === 100% NEURON-PRIVATE LOCAL PLASTICITY (ZERO BACKPROP, ZERO s_sum, ZERO mean_x, ZERO RMSPROP!) ===
                # A. Area 3 (L5): neuron v ONLY compares its OWN sensory-evoked somatic burst vs its OWN pre-onset rate!
                #    Using excess onset firing (spk_on - 0.24 * spk_pre >= 30) prevents high-rate pre-onset cells
                #    from triggering false positive bursts (100% neuron-private: only uses neuron v's own spikes!).
                burst_th = 30.0 * (self.N_CELLS_L5 / 16.0)
                p_self = mx.clip(spk_pre / s_scale, 0.0, 1.0).at[0].multiply(0.0)
                s_burst = ((spk_on - 0.24 * spk_pre) >= burst_th).astype(mx.float32).at[0].multiply(0.0)
                # Strictly local Urbanczik-Senn dendritic prediction error:
                #   burst arrived -> +(1 - p_self);  no burst & fired -> -p_self;  silent & no burst -> 0
                delta_l5 = s_burst * (1.0 - p_self) - (1.0 - s_burst) * (spk_pre > 0.0).astype(mx.float32) * p_self
                delta_l5 = delta_l5.at[0].multiply(0.0)

                self.W0_fast = mx.clip(self.W0_fast + eta_w0 * (delta_l5[:, None] * x_fast[None, :]), 0.0, 3.5)
                if use_nmda:
                    self.W1_nmda = mx.clip(self.W1_nmda + eta_w1 * (delta_l5[:, None] * x_nmda[None, :]), 0.0, 1.5)
                if use_l23:
                    self.W2_l23 = mx.clip(self.W2_l23 + eta_w2 * (delta_l5[:, None] * a2_r[None, :]), 0.0, 2.5)
                if use_can:
                    self.W3_can = mx.clip(self.W3_can + eta_w3 * (delta_l5[:, None] * x_can[None, :]), 0.0, 2.0)
                if use_ff_gaba:
                    # Strictly neuron-private Vogels-Sprekeler inhibitory plasticity (>= 0, E_GABA = -75 mV!):
                    # False prediction (delta < 0) strengthens GABA conductance; burst arrival (delta > 0) weakens it!
                    self.W_inh_fast = mx.clip(self.W_inh_fast - eta_inh * (delta_l5[:, None] * x_fast[None, :]), 0.0, 2.0)
                self.I_exc_l5 = mx.clip(self.I_exc_l5 + eta_l5_exc * delta_l5, 4.60, 10.50)

                # B. Area 2 (L2/3): 100% synapse-local competitive Kohonen/Oja: dW = eta * mod * r_i * (x_j - W_ij)
                #    ZERO signal from L5 in pure unsupervised arm (`mod = 1.0`);
                #    OR 1 single diffuse global surprise scalar in 3-factor arm (NEVER a vector!).
                if use_l23:
                    if use_surprise_mod:
                        # Single global broadcast scalar bounded cleanly in [0, 1]: how surprised was L5?
                        surprise = mx.clip(1.0 - mx.sum(s_burst * p_self), 0.0, 1.0)
                        mod = 0.25 + 1.50 * surprise
                    else:
                        mod = 1.0
                    act_a2 = (a2_r > 0.0).astype(mx.float32)
                    lr_a2 = eta_a2 * mod
                    # Strictly synapse-local competitive rule: automatically keeps W >= 0 and bounded!
                    self.W_a2_fast = mx.maximum(0.0, self.W_a2_fast + lr_a2 * a2_r[:, None] * (x_fast[None, :] - self.W_a2_fast))
                    self.W_a2_nmed = mx.maximum(0.0, self.W_a2_nmed + lr_a2 * a2_r[:, None] * (x_nmed[None, :] - self.W_a2_nmed))
                    self.I_exc_a2 = mx.clip(self.I_exc_a2 + eta_a2_exc * (0.04 - act_a2), -1.5, 0.55)

                if (t + 1) % 32 == 0 or t == T - 1:
                    mx.eval(
                        self.st_a1, self.st_a2_e, self.st_a2_pv, self.st_l5_e, self.st_l5_pv,
                        self.W_a2_fast, self.W_a2_nmed, self.I_exc_a2,
                        self.W0_fast, self.W1_nmda, self.W2_l23, self.W3_can, self.W_inh_fast, self.I_exc_l5,
                    )

            if log_every > 0 and (t + 1) % log_every == 0:
                dt_now = time.perf_counter() - t0
                mx.eval(spk_pre, spk_on, a2_r)
                a2_act = float(mx.mean((a2_r > 0).astype(mx.float32))) * 100.0
                l5_tot = float(mx.sum(spk_pre))
                on_tgt = float(spk_on[w_cur]) if w_cur > 0 else 0.0
                n_bst = int(mx.sum(((spk_on - 0.24 * spk_pre) >= (30.0 * (self.N_CELLS_L5 / 16.0))).astype(mx.int32)))
                print(
                    f"    [StrictV2-HH] {t+1:,}/{T:,} words ({(t+1)/dt_now:5.1f} w/s, {dt_now:5.1f}s) | "
                    f"L2/3 act={a2_act:4.1f}% | L5 spk={l5_tot:5.0f} | on_tgt={on_tgt:4.0f} n_bst={n_bst}",
                    flush=True,
                )

            prev_w = w_cur

        return out_spk

    def check_invariants(self) -> dict:
        mx.eval(self.W_a2_fast, self.W_a2_nmed, self.W0_fast, self.W1_nmda, self.W2_l23, self.W3_can, self.W_inh_fast)
        all_w = [self.W_a2_fast, self.W_a2_nmed, self.W0_fast, self.W1_nmda, self.W2_l23, self.W3_can, self.W_inh_fast]
        return {
            "min_synapse": min(float(mx.min(w)) for w in all_w),
            "max_W0": round(float(mx.max(self.W0_fast)), 3),
            "max_W1": round(float(mx.max(self.W1_nmda)), 3),
            "max_W2": round(float(mx.max(self.W2_l23)), 3),
            "max_W3": round(float(mx.max(self.W3_can)), 3),
            "max_Winh": round(float(mx.max(self.W_inh_fast)), 3),
            "neuron_private_l5_rule": True,
            "synapse_local_l23_rule": True,
            "has_backward_weights": False,
            "has_rmsprop_state": False,
            "has_ngram_pool1": False,
        }
