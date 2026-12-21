"""Unified 2-Compartment Hodgkin-Huxley Multi-Area Cortex (STM Context + STM Item + LTM).

Every excitatory neuron across all three cortical/hippocampal areas uses the exact same Step-1 verified
2-compartment cortical RS HH equations (`full_mid_lut`, dt = 0.10 ms, real Mg2+ NMDA, physical axial bAPs),
and every fast-spiking interneuron uses Wang-Buzsaki (1996) PV HH dynamics.

Areas (specialized by channel expression, connectivity, and time constants — never by non-HH shortcuts):
  1. STM Context Area (PFC-like):
     - P_ctx balanced E/PV populations (200E + 50PV each), g_CAN = 0, slow NMDA (tau = 500 ms),
       50x-slowed Vogels PV->E homeostasis, astrocyte adenosine brake (> 15 Hz).
  2. STM Item / Episodic Memory Area (EC-V / CA3-like):
     - P_item balanced E/PV populations (200E + 50PV each), g_CAN > 0 (Egorov et al. 2002) with
       heterogeneous log-uniform decay tau_CAN in [5 s, 60 s] (Tsao et al. 2018), excitability
       allocation, and Tsodyks-Markram output short-term synaptic depression (STP).
  3. LTM Semantic / Prediction Area (Cortical L2/3-like):
     - N_ltm_E = 512 2-comp HH pyramidal cells (g_CAN = 0) + N_ltm_I = 128 Wang-Buzsaki PV HH cells.
     - Dendrite receives 20 ms axonally delayed spikes from Prev-Word + STM Context + STM Item (STP).
     - Soma receives bottom-up sensory teaching bursts (fixed sparse k=8 word codes, zero embeddings).
     - Readout is 100% spiking (pre-onset somatic spike count per word assembly, zero softmax).

Strictly local plasticity arms (compile-time selectable on identical HH kernel):
  - "voltage_pred" (Arm A): Clopath / Urbanczik-Senn 2-comp dendritic prediction error (Dale w >= 0)
  - "calcium_bap"  (Arm B): Graupner-Brunel bAP-segregated 2-comp NMDA/VGCC calcium plasticity (Dale w >= 0)
  - "stdp_plain"   (Ctrl 1): Pairwise Hebbian STDP baseline (Dale w >= 0)
"""

import numpy as np
import mlx.core as mx
from .neurons import (
    PYR_PARAMS,
    PV_PARAMS,
    SYN_PARAMS,
    build_hh_lut,
    pyr_resting_state,
    pv_resting_state,
)
from .metal_hh import _COMMON_HEADER

PLAST_MODES = {
    "voltage_pred": 0,
    "calcium_bap": 1,
    "stdp_plain": 2,
}

# ---------------------------------------------------------------------------
# Kernel 1: Unified Dual-STM Spiking Kernel (STM Context + STM Item I_CAN)
# ---------------------------------------------------------------------------
# Runs P_tot = P_ctx + P_item populations (NE=200, NI=50, TG=256) fused over a chunk of W words.
# Each word has W_STEPS = 2000 steps (200 ms at dt=0.10ms):
#   [0..500)    pre-onset window (no word input)
#   [500..1500) word onset drive onto stimulated sub-populations
#   [1500..2000) post-word recurrent hold
# Outputs 10-ms binned sub-assembly firing rates (with STP modulation for Item populations).

_STM_HEADER = _COMMON_HEADER + f"""
#define E_CAN {PYR_PARAMS.E_CAN}f
#define K_CAN {PYR_PARAMS.K_CAN}f

inline void pyr_step_mid_can(
    const device float4* lut4,
    thread float &Vs, thread float &Vd, thread float &m, thread float &h, thread float &n, thread float &pM,
    float Is, float Id, float gA_d, float gN_d, float gG_s, float gCAN_eff, float dt
) {{
    float dt_h = 0.5f * dt;
    float Vs0 = Vs, Vd0 = Vd, m0 = m, h0 = h, n0 = n, pM0 = pM;

    float pos0 = clamp((Vs0 - LUT_VMIN) * LUT_INV_DV, 0.0f, (float)(LUT_N - 1) - 1e-4f);
    int i0 = (int)pos0; float f0 = pos0 - (float)i0; int b0 = i0 * 4;
    float4 u0 = mix(lut4[b0],     lut4[b0 + 4], f0);
    float4 u1 = mix(lut4[b0 + 1], lut4[b0 + 5], f0);
    float mp0 = m0  + (u0.x - m0)  * u0.y;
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
    float gtot_d0 = PYR_GLD + gA_d + gN0 + gCAN_eff + PYR_GDS;
    float Vinf_d0 = (PYR_GLD * PYR_EL + (gA_d + gN0) * E_EXC + gCAN_eff * E_CAN + PYR_GDS * Vs0 + Id) / gtot_d0;
    float Vd_mid = Vinf_d0 + (Vd0 - Vinf_d0) * metal::fast::exp(-dt_h * gtot_d0);

    float pos1 = clamp((Vs_mid - LUT_VMIN) * LUT_INV_DV, 0.0f, (float)(LUT_N - 1) - 1e-4f);
    int i1 = (int)pos1; float f1 = pos1 - (float)i1; int b1 = i1 * 4;
    float4 w0 = mix(lut4[b1],     lut4[b1 + 4], f1);
    float4 w1 = mix(lut4[b1 + 1], lut4[b1 + 5], f1);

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
    float gtot_s1 = gNa1 + gK1 + gM1 + PYR_GLS + gG_s + PYR_GSD;
    float Vinf_s1 = (gNa1 * PYR_ENA + (gK1 + gM1) * PYR_EK + PYR_GLS * PYR_EL + gG_s * E_GABA + PYR_GSD * Vd_mid + Is) / gtot_s1;
    Vs = Vinf_s1 + (Vs0 - Vinf_s1) * metal::fast::exp(-dt * gtot_s1);

    float B1 = lut_b_nmda(lut4, Vd_mid);
    float gN1 = gN_d * B1;
    float gtot_d1 = PYR_GLD + gA_d + gN1 + gCAN_eff + PYR_GDS;
    float Vinf_d1 = (PYR_GLD * PYR_EL + (gA_d + gN1) * E_EXC + gCAN_eff * E_CAN + PYR_GDS * Vs_mid + Id) / gtot_d1;
    Vd = Vinf_d1 + (Vd0 - Vinf_d1) * metal::fast::exp(-dt * gtot_d1);
}}
"""

_STM_SOURCE = """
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
    threadgroup atomic_int bin_grp_q[NGRP];
    threadgroup float astro_s;
    threadgroup float fr_s;

    // Pop parameters (16 floats per pop)
    // 0:w_ee 1:w_ei 2:dN 3:dG 4:dA 5:dX 6:eta_v 7:alpha_v 8:abeta 9:ath 10:dAst
    // 11:g_can_max 12:c_can_jump 13:stp_U 14:stp_drec 15:dt
    const device float* pr = prm + g * 16;
    const float w_ee = pr[0], w_ei = pr[1], dN = pr[2], dG = pr[3], dA = pr[4], dX = pr[5];
    const float eta = pr[6], alpha = pr[7], abeta = pr[8], ath = pr[9], dAst = pr[10];
    const float g_can_max = pr[11], c_jump = pr[12], stp_U = pr[13], stp_drec = pr[14], dt = pr[15];
    const float w_ie_max = 0.25f;

    const int n_words = iprm[0];
    const int w_steps = iprm[1];
    const int on_start = iprm[2];
    const int on_end = iprm[3];
    const int bs = iprm[4];
    const int vocab = iprm[5];
    const int nbo = (n_words * w_steps) / bs;

    const device int* e2ei = idx;
    const device int* e2ii = idx + iprm[6];
    const device int* i2ei = idx + iprm[7];
    const device int* ink  = idx + iprm[8];
    const device int* inj  = idx + iprm[9];
    const device int* wseg = idx + iprm[10];

    const device int* pp = ptrs + g * PLEN;
    const device int* e2ep = pp;
    const device int* e2ip = pp + (NE + 1);
    const device int* i2ep = pp + 2 * (NE + 1);
    const device int* inp  = pp + 2 * (NE + 1) + (NI + 1);

    // State per pop (SLEN = 11*NE + 5*NI + 1):
    // E: Vs, Vd, m, h, n, pM, gN, gG, xE, c_can, stp_x  -> 11*NE
    // I: Vpv, hpv, npv, gA, xI                          -> 5*NI
    // scalar: astro                                     -> 1
    const device float* sti = st + g * SLEN;
    device float* stw = sto + g * SLEN;
    const device float* Ibg = ibg + g * N;
    const device float* dcan_arr = cell_dcan + g * NE;

    bool isE = tid < (uint)NE;
    bool act = tid < (uint)N;

    float Vs = 0.0f, Vd = 0.0f, m = 0.0f, h = 0.0f, n = 0.0f, pM = 0.0f;
    float gn = 0.0f, gg = 0.0f, ga = 0.0f, xE = 0.0f, xI = 0.0f;
    float c_can = 0.0f, d_can = 1.0f, stp_x = 1.0f, I_base = 0.0f;
    int grp_id = 0;

    if (isE) {
        Vs = sti[tid]; Vd = sti[NE + tid]; m = sti[2*NE + tid]; h = sti[3*NE + tid];
        n = sti[4*NE + tid]; pM = sti[5*NE + tid]; gn = sti[6*NE + tid]; gg = sti[7*NE + tid];
        xE = sti[8*NE + tid]; c_can = sti[9*NE + tid]; stp_x = sti[10*NE + tid];
        d_can = dcan_arr[tid];
        xEs[tid] = xE;
        atomic_store_explicit(&dgN_cnt[tid], 0, memory_order_relaxed);
        atomic_store_explicit(&dgG_q[tid], 0, memory_order_relaxed);
        I_base = Ibg[tid];
        grp_id = ((int)tid * NGRP) / NE;
    } else if (act) {
        uint j = tid - NE;
        int off = 11 * NE;
        Vs = sti[off + j]; h = sti[off + NI + j]; n = sti[off + 2*NI + j];
        ga = sti[off + 3*NI + j]; xI = sti[off + 4*NI + j];
        xIs[0][j] = xI; xIs[1][j] = xI;
        atomic_store_explicit(&dgA_cnt[j], 0, memory_order_relaxed);
        I_base = Ibg[NE + j];
    }

    const int wlo = wseg[g], whi = wseg[g + 1];
    for (int k = wlo + (int)tid; k < whi; k += TG) wGo[k] = wGi[k];
    if (tid < (uint)NGRP) atomic_store_explicit(&bin_grp_q[tid], 0, memory_order_relaxed);
    if (tid == 0) {
        astro_s = sti[11 * NE + 5 * NI];
        float f = 1.0f - abeta * (astro_s - ath) / ath;
        fr_s = (abeta > 0.0f) ? clamp(f, 0.0f, 1.0f) : 1.0f;
        atomic_store_explicit(&nE_at[0], 0, memory_order_relaxed);
        atomic_store_explicit(&nI_at[0], 0, memory_order_relaxed);
        atomic_store_explicit(&nE_at[1], 0, memory_order_relaxed);
        atomic_store_explicit(&nI_at[1], 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

    const int n_bins_w = w_steps / bs;
    int bi = 0;
    int s = 0;
    const float cells_per_grp = (float)NE / (float)NGRP;
    const float dur_bin_s = (float)bs * dt * 0.001f;

    for (int wi = 0; wi < n_words; wi++) {
        int wid = words[wi];
        float gain_w = (g_can_max > 0.0f) ? word_gain[wi] : 1.0f;
        float I_word_w = isE ? (word_drive[(g * vocab + wid) * NGRP + grp_id] * gain_w) : 0.0f;
        int within = 0;
        for (int b = 0; b < n_bins_w; b++) {
            for (int kb = 0; kb < bs; kb++) {
                int cur = s & 1;
                int nxt = cur ^ 1;
                if (tid == 0) {
                    atomic_store_explicit(&nE_at[nxt], 0, memory_order_relaxed);
                    atomic_store_explicit(&nI_at[nxt], 0, memory_order_relaxed);
                }

                bool in_on = (within >= on_start && within < on_end);
                bool spk = false;

                if (isE) {
                    gn *= dN; gg *= dG; xE *= dX;
                    float gcan_eff = 0.0f;
                    if (g_can_max > 0.0f) {
                        c_can *= d_can;
                        float c2 = c_can * c_can;
                        gcan_eff = g_can_max * (c2 / (c2 + K_CAN * K_CAN));
                        stp_x += stp_drec * (1.0f - stp_x);
                    }
                    float I_word = in_on ? I_word_w : 0.0f;
            float Vs_prev = Vs;
            pyr_step_mid_can(lut4, Vs, Vd, m, h, n, pM, I_base + I_word, 0.0f, 0.0f, gn, gg, gcan_eff, dt);
            if (Vs_prev < SPK_TH && Vs >= SPK_TH) {
                spk = true;
                int q = atomic_fetch_add_explicit(&nE_at[cur], 1, memory_order_relaxed);
                spkE[q] = (int)tid;
                xE += 1.0f;
                float rel = 1.0f;
                if (g_can_max > 0.0f) {
                    c_can = min(4.0f, c_can + c_jump);
                    rel = stp_U * stp_x;
                    stp_x = max(0.05f, stp_x - rel);
                    rel /= stp_U; // normalize to 1.0 when rested, decays under rapid repetition
                }
                atomic_fetch_add_explicit(&bin_grp_q[grp_id], (int)rint(rel * 1000.0f), memory_order_relaxed);
            }
            xEs[tid] = xE;
        } else if (act) {
            uint j = tid - NE;
            ga *= dA;
            xI *= dX;
            xIs[cur][j] = xI;
            float V_prev = Vs;
            pv_step_tpl<1>(lut4, Vs, h, n, I_base, ga, dt);
            if (V_prev < SPK_TH && Vs >= SPK_TH) {
                spk = true;
                int q = atomic_fetch_add_explicit(&nI_at[cur], 1, memory_order_relaxed);
                spkI[q] = (int)j;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int nEs = atomic_load_explicit(&nE_at[cur], memory_order_relaxed);
        const int nIs = atomic_load_explicit(&nI_at[cur], memory_order_relaxed);

        if (nEs > 0 || nIs > 0) {
            const float fr = fr_s;  // read before the next barrier: thread 0 rewrites it after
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
                if (eta > 0.0f) {
                    int c0 = inp[j], c1 = inp[j + 1];
                    for (int kk = c0 + (int)lane; kk < c1; kk += 32) {
                        wGo[ink[kk]] = min(w_ie_max, wGo[ink[kk]] + eta * xIs[cur][inj[kk]]);
                    }
                }
            }
            if (eta > 0.0f && nEs > 0 && nIs > 0) threadgroup_barrier(mem_flags::mem_device);
            for (int q = (int)sg; q < nIs; q += (int)nsg) {
                int jj = spkI[q];
                int a0 = i2ep[jj], a1 = i2ep[jj + 1];
                for (int k = a0 + (int)lane; k < a1; k += 32) {
                    int tg = i2ei[k];
                    float w = wGo[k];
                    atomic_fetch_add_explicit(&dgG_q[tg], (int)rint(w * 1000000.0f), memory_order_relaxed);
                    if (eta > 0.0f) wGo[k] = clamp(w + eta * (xEs[tg] - alpha), 0.0f, w_ie_max);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (isE) {
                if (nEs > 0) {
                    int cnt = atomic_load_explicit(&dgN_cnt[tid], memory_order_relaxed);
                    if (cnt > 0) { gn += (float)cnt * (fr * w_ee); atomic_store_explicit(&dgN_cnt[tid], 0, memory_order_relaxed); }
                }
                if (nIs > 0) {
                    int wq = atomic_load_explicit(&dgG_q[tid], memory_order_relaxed);
                    if (wq > 0) { gg += (float)wq * 1e-6f; atomic_store_explicit(&dgG_q[tid], 0, memory_order_relaxed); }
                }
            } else if (act) {
                uint j = tid - NE;
                if (nEs > 0) {
                    int cnt = atomic_load_explicit(&dgA_cnt[j], memory_order_relaxed);
                    if (cnt > 0) { ga += (float)cnt * w_ei; atomic_store_explicit(&dgA_cnt[j], 0, memory_order_relaxed); }
                }
                if (spk && eta > 0.0f) xI += 1.0f;
            }
        }

        if (tid == 0 && abeta > 0.0f) {
            float inst_hz = ((float)nEs * 1000.0f) / ((float)NE * dt);
            astro_s += dAst * (inst_hz - astro_s);
            fr_s = clamp(1.0f - abeta * (astro_s - ath) / ath, 0.0f, 1.0f);
        }

                s++;
                within++;
            }
            if (tid < (uint)NGRP && bi < nbo) {
                int qval = atomic_exchange_explicit(&bin_grp_q[tid], 0, memory_order_relaxed);
                float rate_hz = ((float)qval * 0.001f) / (cells_per_grp * dur_bin_s);
                out_rates[(bi * P_TOT + g) * NGRP + tid] = rate_hz;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            bi++;
        }
    }

    if (isE) {
        stw[tid] = Vs; stw[NE + tid] = Vd; stw[2*NE + tid] = m; stw[3*NE + tid] = h;
        stw[4*NE + tid] = n; stw[5*NE + tid] = pM; stw[6*NE + tid] = gn; stw[7*NE + tid] = gg;
        stw[8*NE + tid] = xE; stw[9*NE + tid] = c_can; stw[10*NE + tid] = stp_x;
    } else if (act) {
        uint j = tid - NE;
        int off = 11 * NE;
        stw[off + j] = Vs; stw[off + NI + j] = h; stw[off + 2*NI + j] = n;
        stw[off + 3*NI + j] = ga; stw[off + 4*NI + j] = xI;
    }
    if (tid == 0) stw[11 * NE + 5 * NI] = astro_s;
"""

_STM_KERNEL = mx.fast.metal_kernel(
    name="hh_dual_stm_v2",
    input_names=["lut", "prm", "iprm", "st", "wGi", "ptrs", "idx", "ibg", "cell_dcan", "words", "word_drive", "word_gain"],
    output_names=["sto", "wGo", "out_rates"],
    source=_STM_SOURCE,
    header=_STM_HEADER,
)

# ---------------------------------------------------------------------------
# Kernel 1b (Exp 15): Zero-Collision 256-ch Area 2 Item STM + Physiological Event-Boundary (BOS) Circuit
# ---------------------------------------------------------------------------
_STM_EXP15_SOURCE = """
    const uint tid = thread_position_in_threadgroup.x;
    const uint g = threadgroup_position_in_grid.x;
    const uint lane = tid & 31u;
    const uint sg = tid >> 5u;
    const uint nsg = TG >> 5u;
    const uint N = NE + NI;
    const bool is_item_pop = (g >= (uint)P_CTX);
    const int ngrp_loc = is_item_pop ? NGRP_ITEM : NGRP_CTX;
    const device float4* lut4 = (const device float4*)lut;

    threadgroup atomic_int nE_at[2];
    threadgroup atomic_int nI_at[2];
    threadgroup int spkE[NE];
    threadgroup int spkI[NI];
    threadgroup atomic_int dgN_cnt[NE];
    threadgroup atomic_int dgG_q[NE];
    threadgroup atomic_int dgA_cnt[NI];
    threadgroup atomic_int bin_grp_q[MAX_NGRP];
    threadgroup float xEs[NE];
    threadgroup float xIs[2][NI];
    threadgroup float astro_s;
    threadgroup float fr_s;

    const device float* pr = prm + g * 16;
    const float w_ee = pr[0], w_ei = pr[1], dN = pr[2], dG = pr[3], dA = pr[4], dX = pr[5];
    const float eta = pr[6], alpha = pr[7], abeta = pr[8], ath = pr[9], dAst = pr[10];
    const float g_can_max = pr[11], c_jump = pr[12], stp_U = pr[13], stp_drec = pr[14], dt = pr[15];
    const float w_ie_max = 0.25f;

    const int n_words = iprm[0];
    const int w_steps = iprm[1];
    const int on_start = iprm[2];
    const int on_end = iprm[3];
    const int bs = iprm[4];
    const int vocab = iprm[5];
    const int nbo = (n_words * w_steps) / bs;

    const device int* e2ei = idx;
    const device int* e2ii = idx + iprm[6];
    const device int* i2ei = idx + iprm[7];
    const device int* ink  = idx + iprm[8];
    const device int* inj  = idx + iprm[9];
    const device int* wseg = idx + iprm[10];

    const device int* pp = ptrs + g * PLEN;
    const device int* e2ep = pp;
    const device int* e2ip = pp + (NE + 1);
    const device int* i2ep = pp + 2 * (NE + 1);
    const device int* inp  = pp + 2 * (NE + 1) + (NI + 1);

    const device float* sti = st + g * SLEN;
    device float* stw = sto + g * SLEN;
    const device float* Ibg = ibg + g * N;
    const device float* dcan_arr = cell_dcan + g * NE;

    bool isE = tid < (uint)NE;
    bool act = tid < (uint)N;

    float Vs = 0.0f, Vd = 0.0f, m = 0.0f, h = 0.0f, n = 0.0f, pM = 0.0f;
    float gn = 0.0f, gg = 0.0f, ga = 0.0f, xE = 0.0f, xI = 0.0f;
    float c_can = 0.0f, d_can = 1.0f, stp_x = 1.0f, I_base = 0.0f;
    float g_bnd = 0.0f, b_mod = 0.0f;
    const float d_gbnd = metal::fast::exp(-dt / 30.0f);
    const float d_bmod = metal::fast::exp(-dt / 300.0f);
    const float r_bmod = dt / 15.0f;
    int grp_id = 0;

    if (isE) {
        Vs = sti[tid]; Vd = sti[NE + tid]; m = sti[2*NE + tid]; h = sti[3*NE + tid];
        n = sti[4*NE + tid]; pM = sti[5*NE + tid]; gn = sti[6*NE + tid]; gg = sti[7*NE + tid];
        xE = sti[8*NE + tid]; c_can = sti[9*NE + tid]; stp_x = sti[10*NE + tid];
        d_can = dcan_arr[tid];
        xEs[tid] = xE;
        atomic_store_explicit(&dgN_cnt[tid], 0, memory_order_relaxed);
        atomic_store_explicit(&dgG_q[tid], 0, memory_order_relaxed);
        I_base = Ibg[tid];
        grp_id = ((int)tid * ngrp_loc) / NE;
    } else if (act) {
        uint j = tid - NE;
        int off = 11 * NE;
        Vs = sti[off + j]; h = sti[off + NI + j]; n = sti[off + 2*NI + j];
        ga = sti[off + 3*NI + j]; xI = sti[off + 4*NI + j];
        xIs[0][j] = xI; xIs[1][j] = xI;
        atomic_store_explicit(&dgA_cnt[j], 0, memory_order_relaxed);
        I_base = Ibg[NE + j];
    }

    const int wlo = wseg[g], whi = wseg[g + 1];
    for (int k = wlo + (int)tid; k < whi; k += TG) wGo[k] = wGi[k];
    if (tid < (uint)MAX_NGRP) atomic_store_explicit(&bin_grp_q[tid], 0, memory_order_relaxed);
    if (tid == 0) {
        astro_s = sti[11 * NE + 5 * NI];
        float f = 1.0f - abeta * (astro_s - ath) / ath;
        fr_s = (abeta > 0.0f) ? clamp(f, 0.0f, 1.0f) : 1.0f;
        atomic_store_explicit(&nE_at[0], 0, memory_order_relaxed);
        atomic_store_explicit(&nI_at[0], 0, memory_order_relaxed);
        atomic_store_explicit(&nE_at[1], 0, memory_order_relaxed);
        atomic_store_explicit(&nI_at[1], 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

    const int n_bins_w = w_steps / bs;
    int bi = 0;
    int s = 0;
    const float dur_bin_s = (float)bs * dt * 0.001f;

    for (int wi = 0; wi < n_words; wi++) {
        int wid = words[wi];
        float gain_w = (g_can_max > 0.0f) ? word_gain[wi] : 1.0f;
        float I_word_w = 0.0f;
        if (isE) {
            if (is_item_pop) {
                uint gi = g - (uint)P_CTX;
                I_word_w = word_drive_item[(gi * (uint)vocab + (uint)wid) * (uint)NGRP_ITEM + (uint)grp_id] * gain_w;
            } else {
                I_word_w = word_drive_ctx[(g * (uint)vocab + (uint)wid) * (uint)NGRP_CTX + (uint)grp_id];
            }
        }
        bool is_eos_word = (wid == 1);
        int within = 0;
        for (int b = 0; b < n_bins_w; b++) {
            for (int kb = 0; kb < bs; kb++) {
                int cur = s & 1;
                int nxt = cur ^ 1;
                if (tid == 0) {
                    atomic_store_explicit(&nE_at[nxt], 0, memory_order_relaxed);
                    atomic_store_explicit(&nI_at[nxt], 0, memory_order_relaxed);
                }

                bool in_on = (within >= on_start && within < on_end);
                bool spk = false;

                if (isE) {
                    gn *= dN; gg *= dG; xE *= dX;
                    if (BND_CLEAR == 1) {
                        g_bnd *= d_gbnd;
                        b_mod *= d_bmod;
                        if (is_eos_word && in_on) {
                            // Strictly causal physiological Event-Boundary (BOS) interneuron volley & neuromodulator release
                            g_bnd = min(0.25f, g_bnd + 0.004f);
                            b_mod = min(1.0f, b_mod + r_bmod * (1.0f - b_mod));
                        }
                    }
                    float gcan_eff = 0.0f;
                    if (g_can_max > 0.0f) {
                        float d_eff = (BND_CLEAR == 1 && b_mod > 1e-4f)
                            ? (d_can * metal::fast::exp(-dt * (b_mod / 35.0f)))
                            : d_can;
                        c_can *= d_eff;
                        float c2 = c_can * c_can;
                        gcan_eff = g_can_max * (c2 / (c2 + K_CAN * K_CAN));
                        stp_x += stp_drec * (1.0f - stp_x);
                    }
                    float I_word = in_on ? I_word_w : 0.0f;
                    float Vs_prev = Vs;
                    pyr_step_mid_can(lut4, Vs, Vd, m, h, n, pM, I_base + I_word, 0.0f, 0.0f, gn, gg + g_bnd, gcan_eff, dt);
                    if (Vs_prev < SPK_TH && Vs >= SPK_TH) {
                        spk = true;
                        int q = atomic_fetch_add_explicit(&nE_at[cur], 1, memory_order_relaxed);
                        spkE[q] = (int)tid;
                        xE += 1.0f;
                        float rel = 1.0f;
                        if (g_can_max > 0.0f) {
                            c_can = min(4.0f, c_can + c_jump);
                            rel = stp_U * stp_x;
                            stp_x = max(0.05f, stp_x - rel);
                            rel /= stp_U;
                        }
                        atomic_fetch_add_explicit(&bin_grp_q[grp_id], (int)rint(rel * 1000.0f), memory_order_relaxed);
                    }
                    xEs[tid] = xE;
                } else if (act) {
                    uint j = tid - NE;
                    ga *= dA;
                    xI *= dX;
                    xIs[cur][j] = xI;
                    float V_prev = Vs;
                    pv_step_tpl<1>(lut4, Vs, h, n, I_base, ga, dt);
                    if (V_prev < SPK_TH && Vs >= SPK_TH) {
                        spk = true;
                        int q = atomic_fetch_add_explicit(&nI_at[cur], 1, memory_order_relaxed);
                        spkI[q] = (int)j;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const int nEs = atomic_load_explicit(&nE_at[cur], memory_order_relaxed);
                const int nIs = atomic_load_explicit(&nI_at[cur], memory_order_relaxed);

                if (nEs > 0 || nIs > 0) {
                    const float fr = fr_s;  // read before the next barrier: thread 0 rewrites it after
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
                        if (eta > 0.0f) {
                            int c0 = inp[j], c1 = inp[j + 1];
                            for (int kk = c0 + (int)lane; kk < c1; kk += 32) {
                                wGo[ink[kk]] = min(w_ie_max, wGo[ink[kk]] + eta * xIs[cur][inj[kk]]);
                            }
                        }
                    }
                    if (eta > 0.0f && nEs > 0 && nIs > 0) threadgroup_barrier(mem_flags::mem_device);
                    for (int q = (int)sg; q < nIs; q += (int)nsg) {
                        int jj = spkI[q];
                        int a0 = i2ep[jj], a1 = i2ep[jj + 1];
                        for (int k = a0 + (int)lane; k < a1; k += 32) {
                            int tg = i2ei[k];
                            float w = wGo[k];
                            atomic_fetch_add_explicit(&dgG_q[tg], (int)rint(w * 1000000.0f), memory_order_relaxed);
                            if (eta > 0.0f) wGo[k] = clamp(w + eta * (xEs[tg] - alpha), 0.0f, w_ie_max);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    if (isE) {
                        if (nEs > 0) {
                            int cnt = atomic_load_explicit(&dgN_cnt[tid], memory_order_relaxed);
                            if (cnt > 0) { gn += (float)cnt * (fr * w_ee); atomic_store_explicit(&dgN_cnt[tid], 0, memory_order_relaxed); }
                        }
                        if (nIs > 0) {
                            int wq = atomic_load_explicit(&dgG_q[tid], memory_order_relaxed);
                            if (wq > 0) { gg += (float)wq * 1e-6f; atomic_store_explicit(&dgG_q[tid], 0, memory_order_relaxed); }
                        }
                    } else if (act) {
                        uint j = tid - NE;
                        if (nEs > 0) {
                            int cnt = atomic_load_explicit(&dgA_cnt[j], memory_order_relaxed);
                            if (cnt > 0) { ga += (float)cnt * w_ei; atomic_store_explicit(&dgA_cnt[j], 0, memory_order_relaxed); }
                        }
                        if (spk && eta > 0.0f) xI += 1.0f;
                    }
                }

                if (tid == 0 && abeta > 0.0f) {
                    float inst_hz = ((float)nEs * 1000.0f) / ((float)NE * dt);
                    astro_s += dAst * (inst_hz - astro_s);
                    fr_s = clamp(1.0f - abeta * (astro_s - ath) / ath, 0.0f, 1.0f);
                }

                s++;
                within++;
            }
            if (tid < (uint)ngrp_loc && bi < nbo) {
                int qval = atomic_exchange_explicit(&bin_grp_q[tid], 0, memory_order_relaxed);
                int g_lo = ((int)tid * NE + ngrp_loc - 1) / ngrp_loc;
                int g_hi = (((int)tid + 1) * NE + ngrp_loc - 1) / ngrp_loc;
                float c_in_g = (float)max(1, g_hi - g_lo);
                float rate_hz = ((float)qval * 0.001f) / (c_in_g * dur_bin_s);
                if (is_item_pop) {
                    uint gi = g - (uint)P_CTX;
                    out_item[(bi * P_ITEM + gi) * NGRP_ITEM + tid] = rate_hz;
                } else {
                    out_ctx[(bi * P_CTX + g) * NGRP_CTX + tid] = rate_hz;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            bi++;
        }
    }

    if (isE) {
        stw[tid] = Vs; stw[NE + tid] = Vd; stw[2*NE + tid] = m; stw[3*NE + tid] = h;
        stw[4*NE + tid] = n; stw[5*NE + tid] = pM; stw[6*NE + tid] = gn; stw[7*NE + tid] = gg;
        stw[8*NE + tid] = xE; stw[9*NE + tid] = c_can; stw[10*NE + tid] = stp_x;
    } else if (act) {
        uint j = tid - NE;
        int off = 11 * NE;
        stw[off + j] = Vs; stw[off + NI + j] = h; stw[off + 2*NI + j] = n;
        stw[off + 3*NI + j] = ga; stw[off + 4*NI + j] = xI;
    }
    if (tid == 0) stw[11 * NE + 5 * NI] = astro_s;
"""

_STM_EXP15_KERNEL = mx.fast.metal_kernel(
    name="hh_dual_stm_exp15",
    input_names=[
        "lut", "prm", "iprm", "st", "wGi", "ptrs", "idx", "ibg", "cell_dcan",
        "words", "word_drive_ctx", "word_drive_item", "word_gain",
    ],
    output_names=["sto", "wGo", "out_ctx", "out_item"],
    source=_STM_EXP15_SOURCE,
    header=_STM_HEADER,
)


# ---------------------------------------------------------------------------
# Kernel 2: LTM 2-Comp HH Prediction & Strictly Local Plasticity Kernel
# ---------------------------------------------------------------------------
# Runs N_E = 512 2-comp HH pyramidal cells + N_I = 128 Wang-Buzsaki PV HH cells (TG = 1024)
# over a chunk of W words (200 ms each, 20 bins of 10 ms).
#   - Pre-onset [0..50 ms] (bins 0..4): ZERO somatic teacher! Dendrites receive 20 ms axonally
#     delayed inputs (Prev-Word + STM Context + STM Item) -> axial current drives somatic spikes
#     competing via shared PV lateral inhibition -> pure spiking prediction!
#   - Onset/Teach [50..150 ms] (bins 5..14): Target word's fixed sparse k=8 sensory cells get
#     bottom-up somatic teacher current while PV suppresses non-targets.
#   - Local plasticity at end of teaching window (bin 14) using pre-onset eligibility e_pre[j]:
#       PLAST=0 (voltage_pred): dw = eta * e_pre[j] * (S_teach - sigmoid((u_d_pre - Vh)/beta))
#       PLAST=1 (calcium_bap):  dw = eta * e_pre[j] * (gp*(wmax-w)*[Ca>tp] - gd*w*[td<Ca<=tp])
#       PLAST=2 (stdp_plain):   dw = eta * e_pre[j] * (S_teach - alpha_ltd * (1 - S_teach))

_LTM_SOURCE = """
    const uint tid = thread_position_in_threadgroup.x;
    const int N = NE + NI;
    const device float4* lut4 = (const device float4*)lut;

    threadgroup atomic_int nE_at[4];
    threadgroup atomic_int nI_at[4];
    threadgroup float pre_cur[NPRE];
    threadgroup float pre_elig[NPRE];

    const int n_words = iprm[0];
    const int b_steps = iprm[1];  // steps per 10 ms bin (100 at dt=0.10ms)
    const int n_bins_w = iprm[2]; // 20 bins per word (200 ms)
    const int pre_bins = iprm[3]; // 5 bins (50 ms pre-onset predictive window)
    const int teach_end = iprm[4];// 15 bins (50..150 ms teaching window)
    const int do_learn = iprm[5]; // 1 = online plasticity active, 0 = eval only

    const float dt = fprm[0];
    const float dA = fprm[1], dN = fprm[2], dG = fprm[3];
    const float w_ei_pop = fprm[4], w_ie_pop = fprm[5];
    const float I_bg_e = fprm[6], I_bg_i = fprm[7], I_teach = fprm[8];
    const float eta = fprm[9], w_max = fprm[10];
    const float v_half = fprm[11], v_beta = fprm[12];
    const float dCa = fprm[13], a_nmda_ca = fprm[14], a_vgcc_ca = fprm[15];
    const float th_d = fprm[16], th_p = fprm[17], gamma_p = fprm[18], gamma_d = fprm[19];
    const float stdp_ltd = fprm[20];
    const float dUd = fprm[21];
    const float eta_stm_scale = fprm[22]; // slower plasticity on long-range distal apical STM synapses (j >= NPREV)

    bool isE = tid < (uint)NE;
    bool act = tid < (uint)N;

    // Copy weights W_in -> W_out (each E thread exclusively owns its NPRE incoming dendritic weights!)
    if (isE) {
        int col_off = (int)tid * NPRE;
        for (int j = 0; j < NPRE; j++) W_out[col_off + j] = W_in[col_off + j];
    }

    float Vs = 0.0f, Vd = 0.0f, m = 0.0f, h = 0.0f, n = 0.0f, pM = 0.0f;
    float gAd = 0.0f, gNd = 0.0f, gGs = 0.0f, gAi = 0.0f;
    float ud = -70.0f, ca_d = 0.0f;
    float I_jit = act ? ibg[tid] : 0.0f;

    if (isE) {
        Vs = st_in[tid]; Vd = st_in[NE + tid]; m = st_in[2*NE + tid]; h = st_in[3*NE + tid];
        n = st_in[4*NE + tid]; pM = st_in[5*NE + tid]; gAd = st_in[6*NE + tid];
        gNd = st_in[7*NE + tid]; gGs = st_in[8*NE + tid]; ud = st_in[9*NE + tid]; ca_d = st_in[10*NE + tid];
    } else if (act) {
        uint j = tid - NE;
        int off = 11 * NE;
        Vs = st_in[off + j]; h = st_in[off + NI + j]; n = st_in[off + 2*NI + j]; gAi = st_in[off + 3*NI + j];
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

    int step_idx = 0;
    for (int w = 0; w < n_words; w++) {
        // Initialize pre-onset eligibility & diagnostic counters for this word
        if (tid < (uint)NPRE) pre_elig[tid] = 0.0f;
        int pred_spk = 0;
        int teach_spk = 0;
        float ud_pre_sum = 0.0f;
        float ca_peak = 0.0f;
        float target_flag = isE ? targets[w * NE + tid] : 0.0f;

        for (int b = 0; b < n_bins_w; b++) {
            int gbin = w * n_bins_w + b;
            // Load 20-ms axonally delayed presynaptic rates for this 10-ms bin into threadgroup SRAM
            if (tid < (uint)NPRE) {
                float r = pre_bins_in[gbin * NPRE + tid];
                pre_cur[tid] = r;
                if (b < pre_bins) pre_elig[tid] += r * (1.0f / (float)pre_bins);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Compute dendritic AMPA + NMDA synaptic drive from delayed presynaptic inputs
            if (isE) {
                float drv = 0.0f;
                int col_off = (int)tid * NPRE;
                for (int j = 0; j < NPRE; j++) {
                    float r = pre_cur[j];
                    if (r > 1e-4f) drv = fma(W_out[col_off + j], r, drv);
                }
                gAd += drv * 0.65f;
                gNd += drv * 0.55f;
            }

            bool is_pre = (b < pre_bins);
            bool is_teach = (b >= pre_bins && b < teach_end);

            for (int k = 0; k < b_steps; k++) {
                int cur = step_idx & 3;
                int clr = (step_idx + 2) & 3;  // never the slot slower threads may still be reading
                if (tid == 0) {
                    atomic_store_explicit(&nE_at[clr], 0, memory_order_relaxed);
                    atomic_store_explicit(&nI_at[clr], 0, memory_order_relaxed);
                }

                if (isE) {
                    gAd *= dA; gNd *= dN; gGs *= dG;
                    float Is = I_bg_e + I_jit + (is_teach && target_flag > 0.5f ? I_teach : 0.0f);
                    float Vs_prev = Vs;
                    pyr_step_tpl<1>(lut4, Vs, Vd, m, h, n, pM, Is, 0.0f, gAd, gNd, gGs, 0.0f, dt);

                    // Strictly local dendritic voltage low-pass (clipped below bAP peaks for pre-onset prediction)
                    float vd_sub = min(Vd, -38.0f);
                    ud += dUd * (vd_sub - ud);

                    // Strictly local biophysical dendritic calcium:
                    //   1) Saturable NMDA Ca influx (caps below th_p -> moderate Ca -> LTD without somatic bAP)
                    //   2) High-threshold dendritic VGCC opened ONLY by real somatic HH axial bAP current (Vs - Vd > 45 mV)
                    float B_nmda = lut_b_nmda(lut4, Vd);
                    float nmda_act = gNd * B_nmda;
                    float ca_nmda = a_nmda_ca * (nmda_act / (nmda_act + 0.08f));
                    float bap_drive = max(0.0f, (Vs - Vd) - 45.0f) * 0.025f;
                    float ca_vgcc = a_vgcc_ca * bap_drive;
                    ca_d = ca_d * dCa + dt * (ca_nmda + ca_vgcc);

                    if (Vs_prev < SPK_TH && Vs >= SPK_TH) {
                        atomic_fetch_add_explicit(&nE_at[cur], 1, memory_order_relaxed);
                        if (is_pre) pred_spk++;
                        else if (is_teach) teach_spk++;
                    }
                    if (is_pre) ud_pre_sum += ud;
                    if (is_teach && ca_d > ca_peak) ca_peak = ca_d;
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
                // Fast shared lateral PV inhibition (uniform local PV pool -> O(1) broadcast, exact Dale conductance)
                if (isE && nIs > 0) gGs += (float)nIs * w_ie_pop;
                if (!isE && act && nEs > 0) gAi += (float)nEs * w_ei_pop;
                step_idx++;
            }

            // Record pre-onset prediction & apply strictly local plasticity at end of teaching window
            if (b == pre_bins - 1 && isE) {
                out_pred_spk[w * NE + tid] = (float)pred_spk;
            }
            if (b == teach_end - 1 && isE) {
                out_teach_spk[w * NE + tid] = (float)teach_spk;
                out_ca_peak[w * NE + tid] = ca_peak;
                if (do_learn) {
                    int col_off = (int)tid * NPRE;
                    float S_obs = (teach_spk > 0) ? 1.0f : 0.0f;
                    if (PLAST == 0) {
                        // Arm A: 2-comp Clopath / Urbanczik-Senn dendritic prediction error
                        float ud_pre = ud_pre_sum / (float)(pre_bins * b_steps);
                        float r_hat = 1.0f / (1.0f + metal::fast::exp(-(ud_pre - v_half) / v_beta));
                        float err = S_obs - r_hat;
                        float step_a = eta * err;
                        for (int j = 0; j < NPRE; j++) {
                            float e = pre_elig[j];
                            if (e > 1e-4f) {
                                float sc = (j < NPREV) ? 1.0f : eta_stm_scale;
                                float wv = W_out[col_off + j] + (step_a * sc) * e;
                                W_out[col_off + j] = clamp(wv, 0.0f, w_max);
                            }
                        }
                    } else if (PLAST == 1) {
                        // Arm B: bAP-segregated 2-comp Graupner-Brunel biophysical calcium plasticity
                        bool ltp = (ca_peak >= th_p);
                        bool ltd = (!ltp) && (ca_peak >= th_d);
                        if (ltp || ltd) {
                            for (int j = 0; j < NPRE; j++) {
                                float e = pre_elig[j];
                                if (e > 1e-4f) {
                                    float sc = (j < NPREV) ? 1.0f : eta_stm_scale;
                                    float wv = W_out[col_off + j];
                                    if (ltp) wv += (eta * sc) * gamma_p * e * (w_max - wv);
                                    else     wv -= (eta * sc) * gamma_d * e * wv;
                                    W_out[col_off + j] = clamp(wv, 0.0f, w_max);
                                }
                            }
                        }
                    } else {
                        // Control 1: Plain pairwise STDP (no dendritic error, no calcium dual threshold)
                        float sign = (S_obs > 0.5f) ? 1.0f : (-stdp_ltd);
                        float step_c = eta * sign;
                        for (int j = 0; j < NPRE; j++) {
                            float e = pre_elig[j];
                            if (e > 1e-4f) {
                                float sc = (j < NPREV) ? 1.0f : eta_stm_scale;
                                float wv = W_out[col_off + j] + (step_c * sc) * e;
                                W_out[col_off + j] = clamp(wv, 0.0f, w_max);
                            }
                        }
                    }
                }
            }
        }
    }

    if (isE) {
        st_out[tid] = Vs; st_out[NE + tid] = Vd; st_out[2*NE + tid] = m; st_out[3*NE + tid] = h;
        st_out[4*NE + tid] = n; st_out[5*NE + tid] = pM; st_out[6*NE + tid] = gAd;
        st_out[7*NE + tid] = gNd; st_out[8*NE + tid] = gGs; st_out[9*NE + tid] = ud; st_out[10*NE + tid] = ca_d;
    } else if (act) {
        uint j = tid - NE;
        int off = 11 * NE;
        st_out[off + j] = Vs; st_out[off + NI + j] = h; st_out[off + 2*NI + j] = n; st_out[off + 3*NI + j] = gAi;
    }
"""

_LTM_KERNEL = mx.fast.metal_kernel(
    name="hh_ltm_plasticity_v1",
    input_names=["lut", "iprm", "fprm", "st_in", "W_in", "ibg", "pre_bins_in", "targets"],
    output_names=["st_out", "W_out", "out_pred_spk", "out_teach_spk", "out_ca_peak"],
    source=_LTM_SOURCE,
    header=_COMMON_HEADER,
)


def _build_stm_pop(NE: int = 200, NI: int = 50, p_conn: float = 0.22, n_grp: int = 8, is_item: bool = False, seed: int = 0):
    """Build a single 250-neuron (200E + 50PV) STM Context or STM Item (I_CAN) circuit."""
    rng = np.random.default_rng(seed)
    grp_size = NE // n_grp

    def sample_csr(n_pre, n_post, prob, no_self=False, clustered=False):
        ptrs = np.zeros(n_pre + 1, dtype=np.int32)
        cols = []
        for i in range(n_pre):
            if clustered:
                gi = i // grp_size
                p_vec = np.full(n_post, prob * 0.04, dtype=np.float64)
                p_vec[gi * grp_size:(gi + 1) * grp_size] = min(0.95, prob * 3.0)
                mask = rng.random(n_post) < p_vec
            else:
                mask = rng.random(n_post) < prob
            if no_self and i < n_post:
                mask[i] = False
            idx = np.flatnonzero(mask).astype(np.int32)
            cols.append(idx)
            ptrs[i + 1] = ptrs[i] + len(idx)
        return ptrs, np.concatenate(cols) if cols else np.zeros(0, dtype=np.int32)

    e2e_ptr, e2e_idx = sample_csr(NE, NE, p_conn, no_self=True, clustered=(not is_item))
    e2i_ptr, e2i_idx = sample_csr(NE, NI, p_conn * 1.4, no_self=False)
    i2e_ptr, i2e_idx = sample_csr(NI, NE, p_conn * 2.0, no_self=False)

    pre_of_edge = np.repeat(np.arange(NI, dtype=np.int32), np.diff(i2e_ptr))
    order = np.argsort(i2e_idx, kind="stable")
    in_ptr = np.zeros(NE + 1, dtype=np.int32)
    np.add.at(in_ptr[1:], i2e_idx, 1)
    np.cumsum(in_ptr, out=in_ptr)

    # Heterogeneous I_CAN time constants in [5 s, 60 s] (Tsao et al. 2018 LEC spectrum) for Item area
    tau_can_ms = np.exp(rng.uniform(np.log(5000.0), np.log(60000.0), size=NE)) if is_item else np.full(NE, 1000.0)

    return dict(
        NE=NE, NI=NI, is_item=is_item,
        e2e_ptr=e2e_ptr, e2e_idx=e2e_idx,
        e2i_ptr=e2i_ptr, e2i_idx=e2i_idx,
        i2e_ptr=i2e_ptr, i2e_idx=i2e_idx,
        in_ptr=in_ptr, in_k=order.astype(np.int32), in_j=pre_of_edge[order].astype(np.int32),
        I_bg_e=rng.normal(2.75 if not is_item else 2.55, 0.25, size=NE),
        I_bg_i=rng.normal(0.14, 0.03, size=NI),
        tau_can_ms=tau_can_ms,
        w_ee=0.0105 if not is_item else 0.001,
        w_ei=0.0055 if not is_item else 0.0022,
        w_ie_init=0.042 if not is_item else 0.020,
        tau_NMDA=500.0 if not is_item else 150.0,
        g_can_max=0.22 if is_item else 0.0,
        c_can_jump=0.70 if is_item else 0.0,
        stp_U=0.15,
        stp_tau_rec_ms=300.0,
    )


class UnifiedHHCortex:
    """3-Area Unified 2-Comp HH Spiking Cortex (STM Context + STM Item I_CAN + LTM Prediction)."""

    def __init__(
        self,
        vocab_size: int,
        p_ctx: int = 8,
        p_item: int = 4,
        n_grp: int = 8,
        n_ltm_e: int = 512,
        n_ltm_i: int = 128,
        k_word_code: int = 8,
        dt: float = 0.10,
        seed: int = 7,
        use_stm: bool = True,
        item_habituation: bool = False,
        hab_tau_s: float = 12.0,
        hab_deplete: float = 0.65,
    ):
        self.vocab_size = int(vocab_size)
        self.p_ctx = int(p_ctx)
        self.p_item = int(p_item)
        self.p_tot = self.p_ctx + self.p_item
        self.n_grp = int(n_grp)
        self.stm_ne = 200
        self.stm_ni = 50
        self.stm_tg = 256
        self.n_ltm_e = int(n_ltm_e)
        self.n_ltm_i = int(n_ltm_i)
        self.ltm_tg = 1024
        self.k_word_code = int(k_word_code)
        self.dt = float(dt)
        self.use_stm = bool(use_stm)
        self.item_habituation = bool(item_habituation)
        self.hab_tau_s = float(hab_tau_s)
        self.hab_deplete = float(hab_deplete)

        # Presynaptic LTM channels: 128 prev-word + (p_ctx*n_grp=64) STM Context + (p_item*n_grp=32) STM Item = 224
        self.n_prev_ch = 128
        self.n_ctx_ch = self.p_ctx * self.n_grp
        self.n_item_ch = self.p_item * self.n_grp
        self.n_pre = self.n_prev_ch + self.n_ctx_ch + self.n_item_ch

        self.lut = mx.array(build_hh_lut(dt))
        rng = np.random.default_rng(seed)

        # Fixed sparse random sensory codes (zero learned embeddings!)
        # 1) LTM somatic teacher assembly: k_word_code cells per word out of n_ltm_e
        self.word_ltm_codes = np.zeros((vocab_size, n_ltm_e), dtype=np.float32)
        self.word_ltm_idx = np.zeros((vocab_size, k_word_code), dtype=np.int32)
        for w in range(vocab_size):
            idx = rng.choice(n_ltm_e, size=k_word_code, replace=False)
            self.word_ltm_idx[w] = idx
            self.word_ltm_codes[w, idx] = 1.0

        # 2) Previous-word sensory projection (fixed sparse k=6 active out of 128 prev-word channels)
        self.word_prev_codes = np.zeros((vocab_size, self.n_prev_ch), dtype=np.float32)
        for w in range(vocab_size):
            idx = rng.choice(self.n_prev_ch, size=6, replace=False)
            self.word_prev_codes[w, idx] = 1.0

        # 3) Fixed sparse random sensory projections into STM Context and STM Item sub-assemblies
        # Each word excites 4 random Context sub-assemblies and 2 random Item sub-assemblies
        self.stm_word_drive = np.zeros((self.p_tot, vocab_size, self.n_grp), dtype=np.float32)
        for w in range(vocab_size):
            ctx_slots = rng.choice(self.p_ctx * self.n_grp, size=4, replace=False)
            for s in ctx_slots:
                self.stm_word_drive[s // self.n_grp, w, s % self.n_grp] = 3.6
            item_slots = rng.choice(self.p_item * self.n_grp, size=2, replace=False)
            for s in item_slots:
                self.stm_word_drive[self.p_ctx + s // self.n_grp, w, s % self.n_grp] = 4.2
        self.stm_word_drive_mx = mx.array(self.stm_word_drive.reshape(-1))

        # Build STM populations
        self.stm_pops = [
            _build_stm_pop(self.stm_ne, self.stm_ni, 0.22, self.n_grp, is_item=(k >= self.p_ctx), seed=seed + 100 + k)
            for k in range(self.p_tot)
        ]
        self._init_stm_gpu()

        # Build LTM state & Dale-constrained excitatory dendritic weights
        self.ltm_ibg = mx.array(
            np.concatenate([
                rng.normal(0.0, 0.08, size=n_ltm_e),
                rng.normal(0.0, 0.02, size=n_ltm_i),
            ]).astype(np.float32)
        )
        self.rng_seed = seed
        self.reset_state(reset_weights=True)

    def _init_stm_gpu(self):
        P, NE, NI = self.p_tot, self.stm_ne, self.stm_ni
        self.stm_slen = 11 * NE + 5 * NI + 1
        self.stm_plen = 3 * (NE + 1) + (NI + 1)

        def cat_csr(kp, ki):
            ps, is_, o = [], [], 0
            for c in self.stm_pops:
                ps.append(c[kp] + o); is_.append(c[ki]); o += len(c[ki])
            return ps, np.concatenate(is_)

        e2ep, e2ei = cat_csr("e2e_ptr", "e2e_idx")
        e2ip, e2ii = cat_csr("e2i_ptr", "e2i_idx")
        i2ep, i2ei = cat_csr("i2e_ptr", "i2e_idx")
        seg = np.zeros(P + 1, dtype=np.int32)
        seg[1:] = np.cumsum([len(c["i2e_idx"]) for c in self.stm_pops], dtype=np.int32)
        self.stm_wseg = seg

        inp_, ink_, inj_, o_in = [], [], [], 0
        for k, c in enumerate(self.stm_pops):
            inp_.append(c["in_ptr"] + o_in); ink_.append(c["in_k"] + seg[k]); inj_.append(c["in_j"]); o_in += len(c["in_k"])

        self.stm_ptrs = mx.array(
            np.stack([np.concatenate([e2ep[k], e2ip[k], i2ep[k], inp_[k]]) for k in range(P)]).astype(np.int32)
        )
        parts = [e2ei, e2ii, i2ei, np.concatenate(ink_), np.concatenate(inj_), seg]
        offs = np.concatenate([[0], np.cumsum([len(a) for a in parts])])
        self.stm_idx = mx.array(np.concatenate(parts).astype(np.int32))
        self.stm_idx_off = offs[1:6].astype(np.int32)
        self.stm_ibg = mx.array(
            np.stack([np.concatenate([c["I_bg_e"], c["I_bg_i"]]) for c in self.stm_pops]).astype(np.float32)
        )
        self.stm_dcan = mx.array(
            np.stack([np.exp(-self.dt / c["tau_can_ms"]) for c in self.stm_pops]).astype(np.float32)
        )

    def reset_state(self, reset_weights: bool = False):
        """Reset membrane/synaptic states (called between runs or optionally between independent arms)."""
        P, NE, NI = self.p_tot, self.stm_ne, self.stm_ni
        Vs0, Vd0, m0, h0, n0, pM0 = pyr_resting_state()
        Vpv0, hpv0, npv0 = pv_resting_state()

        st = np.zeros((P, self.stm_slen), dtype=np.float32)
        st[:, 0:NE] = Vs0; st[:, NE:2*NE] = Vd0; st[:, 2*NE:3*NE] = m0; st[:, 3*NE:4*NE] = h0
        st[:, 4*NE:5*NE] = n0; st[:, 5*NE:6*NE] = pM0; st[:, 10*NE:11*NE] = 1.0  # stp_x = 1.0
        off = 11 * NE
        st[:, off:off+NI] = Vpv0; st[:, off+NI:off+2*NI] = hpv0; st[:, off+2*NI:off+3*NI] = npv0
        self.stm_st = mx.array(st)
        self.stm_wG = mx.array(
            np.concatenate([np.full(len(c["i2e_idx"]), c["w_ie_init"], dtype=np.float32) for c in self.stm_pops])
        )

        NE_l, NI_l = self.n_ltm_e, self.n_ltm_i
        lst = np.zeros(11 * NE_l + 4 * NI_l, dtype=np.float32)
        lst[0:NE_l] = Vs0; lst[NE_l:2*NE_l] = Vd0; lst[2*NE_l:3*NE_l] = m0; lst[3*NE_l:4*NE_l] = h0
        lst[4*NE_l:5*NE_l] = n0; lst[5*NE_l:6*NE_l] = pM0; lst[9*NE_l:10*NE_l] = Vd0
        loff = 11 * NE_l
        lst[loff:loff+NI_l] = Vpv0; lst[loff+NI_l:loff+2*NI_l] = hpv0; lst[loff+2*NI_l:loff+3*NI_l] = npv0
        self.ltm_st = mx.array(lst)

        # Axonal delay buffer (2 bins = 20 ms) carrying last 2 bins across chunks
        self.delay_tail = np.zeros((2, self.n_pre), dtype=np.float32)
        self.prev_word_id = -1
        # Local input-side synaptic resource x_hab per afferent word channel (1.0 = rested/novel, decays on rapid reuse)
        self.input_hab = np.ones(self.vocab_size, dtype=np.float32)

        if reset_weights:
            rng = np.random.default_rng(self.rng_seed + 999)
            self.W_ltm = mx.array(rng.uniform(0.001, 0.004, size=(NE_l, self.n_pre)).astype(np.float32))
        mx.eval(self.stm_st, self.stm_wG, self.ltm_st, self.W_ltm)

    def run_chunk(
        self,
        word_ids: np.ndarray,
        plast_mode: str = "voltage_pred",
        do_learn: bool = True,
        eta_ltm: float = 0.015,
        eta_vogels_stm: float = 2e-6,
        plasticity_kwargs: dict | None = None,
    ):
        """Stream a continuous sequence of word_ids through the 3-area HH cortex (zero resets inside!).

        Returns dict with:
          - pred_spk: (W, n_ltm_e) pre-onset somatic spikes (pure dendritic prediction, zero teacher)
          - teach_spk: (W, n_ltm_e) somatic teaching spikes
          - ca_peak: (W, n_ltm_e) peak dendritic calcium during teaching window
          - stm_rates: (W*20, p_tot, n_grp) 10-ms binned STM firing rates (Hz)
        """
        word_ids = np.asarray(word_ids, dtype=np.int32)
        W = len(word_ids)
        dt = self.dt
        w_steps = 2000  # 200 ms per word
        b_steps = 100   # 10 ms per bin
        n_bins_w = 20
        n_bins_tot = W * n_bins_w

        # 1. Run fused Dual-STM Metal kernel (STM Context + STM Item I_CAN)
        prm = np.zeros((self.p_tot, 16), dtype=np.float32)
        tau_x = 20.0
        for k, c in enumerate(self.stm_pops):
            prm[k, 0] = c["w_ee"]
            prm[k, 1] = c["w_ei"]
            prm[k, 2] = np.exp(-dt / c["tau_NMDA"])
            prm[k, 3] = np.exp(-dt / SYN_PARAMS.tau_GABA)
            prm[k, 4] = np.exp(-dt / SYN_PARAMS.tau_AMPA)
            prm[k, 5] = np.exp(-dt / tau_x)
            prm[k, 6] = eta_vogels_stm if do_learn else 0.0
            prm[k, 7] = 2.0 * (5.0 * 0.001) * tau_x
            prm[k, 8] = 1.0   # astro_beta
            prm[k, 9] = 15.0  # astro_th_hz
            prm[k, 10] = dt / 1000.0
            prm[k, 11] = c["g_can_max"]
            prm[k, 12] = c["c_can_jump"]
            prm[k, 13] = c["stp_U"]
            prm[k, 14] = dt / c["stp_tau_rec_ms"]
            prm[k, 15] = dt

        # Optional local input-side synaptic habituation (novelty gating into STM):
        # Strictly local presynaptic depression per afferent word channel (recovers over hab_tau_s).
        # Note: applied to Item populations only inside kernel? Actually let's pass per-word gain (W,)
        # and only apply it to Item populations (g_can_max > 0) so STM Context still tracks pronouns/syntax!
        word_gain = np.ones(W, dtype=np.float32)
        if self.item_habituation:
            rec = float(1.0 - np.exp(-0.200 / self.hab_tau_s))
            for wi in range(W):
                self.input_hab += rec * (1.0 - self.input_hab)
                wid = int(word_ids[wi])
                g_val = float(self.input_hab[wid])
                word_gain[wi] = g_val
                self.input_hab[wid] = max(0.05, g_val * (1.0 - self.hab_deplete))

        iprm_stm = mx.array(np.array([W, w_steps, 500, 1500, b_steps, self.vocab_size, *self.stm_idx_off], dtype=np.int32))
        out_stm = _STM_KERNEL(
            inputs=[
                self.lut, mx.array(prm), iprm_stm, self.stm_st, self.stm_wG,
                self.stm_ptrs, self.stm_idx, self.stm_ibg, self.stm_dcan,
                mx.array(word_ids), self.stm_word_drive_mx, mx.array(word_gain),
            ],
            grid=(self.p_tot * self.stm_tg, 1, 1),
            threadgroup=(self.stm_tg, 1, 1),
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
        stm_rates = np.array(stm_rates_mx, dtype=np.float32)  # (n_bins_tot, p_tot, n_grp)

        # 2. Assemble 20-ms axonally delayed presynaptic input stream for LTM dendrites
        # Long-range corticocortical STM -> LTM projection gain (sparser modulatory input onto L2/3 dendrites,
        # preventing STM activity from drowning out local prev-word sensory drive; ~25 Hz -> ~0.30).
        stm_flat = np.maximum(0.0, stm_rates.reshape(n_bins_tot, self.p_tot * self.n_grp) - 2.0) / 80.0
        ctx_stream = np.clip(stm_flat[:, :self.n_ctx_ch], 0.0, 0.60)
        item_stream = np.clip(stm_flat[:, self.n_ctx_ch:], 0.0, 0.60)
        if not self.use_stm:
            ctx_stream[:] = 0.0
            item_stream[:] = 0.0

        # Previous-word sensory trace (active during the word that just occurred, delayed by 20 ms + word offset)
        prev_stream = np.zeros((n_bins_tot, self.n_prev_ch), dtype=np.float32)
        for wi in range(W):
            pw = self.prev_word_id if wi == 0 else int(word_ids[wi - 1])
            if pw >= 0:
                # Previous word trace decays smoothly across the next word's pre-onset & early onset
                code = self.word_prev_codes[pw]
                for b in range(n_bins_w):
                    decay = float(np.exp(-b * 10.0 / 60.0))
                    prev_stream[wi * n_bins_w + b] = code * decay
        self.prev_word_id = int(word_ids[-1])

        raw_pre = np.concatenate([prev_stream, ctx_stream, item_stream], axis=1).astype(np.float32)
        # Apply physical 20 ms (2-bin) axonal conduction delay!
        delayed_pre = np.empty_like(raw_pre)
        delayed_pre[:2] = self.delay_tail
        delayed_pre[2:] = raw_pre[:-2]
        self.delay_tail = raw_pre[-2:].copy()

        # 3. Run fused LTM 2-Comp HH Prediction & Strictly Local Plasticity Metal kernel
        targets = self.word_ltm_codes[word_ids]  # (W, n_ltm_e)
        kw = plasticity_kwargs or {}
        fprm = np.array([
            dt,
            np.exp(-dt / SYN_PARAMS.tau_AMPA),
            np.exp(-dt / SYN_PARAMS.tau_NMDA_fast),
            np.exp(-dt / SYN_PARAMS.tau_GABA),
            0.0012,    # w_ei_pop (LTM E -> shared PV)
            0.0080,    # w_ie_pop (shared PV -> LTM E lateral competition)
            2.95,      # I_bg_e (cleanly subthreshold ~-62 mV without dendritic prediction!)
            0.14,      # I_bg_i (quiet PV baseline, fires rapidly when E fires)
            5.50,      # I_teach (strong somatic bottom-up sensory burst on k=8 target cells)
            eta_ltm,   # eta
            kw.get("w_max", 0.14),
            kw.get("v_half", -57.0),
            kw.get("v_beta", 3.0),
            np.exp(-dt / 40.0),         # dCa (40 ms dendritic calcium decay)
            kw.get("a_nmda_ca", 0.010), # saturable NMDA Ca influx -> peaks at ~0.40 (LTD zone)
            kw.get("a_vgcc_ca", 1.25),  # real somatic bAP-gated VGCC influx -> peaks at ~1.5 (LTP zone)
            kw.get("th_d", 0.15),       # Graupner-Brunel LTD threshold
            kw.get("th_p", 0.85),       # Graupner-Brunel LTP threshold (requires real bAP!)
            kw.get("gamma_p", 1.0),
            kw.get("gamma_d", 0.45),
            kw.get("stdp_ltd", 0.05),   # plain STDP weak depression
            dt / 30.0,                  # dUd (30 ms dendritic voltage low-pass)
            kw.get("eta_stm_scale", 1.0), # distal STM plasticity rate multiplier
        ], dtype=np.float32)

        iprm_ltm = mx.array(np.array([W, b_steps, n_bins_w, 5, 15, 1 if do_learn else 0], dtype=np.int32))
        out_ltm = _LTM_KERNEL(
            inputs=[
                self.lut, iprm_ltm, mx.array(fprm), self.ltm_st, self.W_ltm,
                self.ltm_ibg, mx.array(delayed_pre), mx.array(targets),
            ],
            grid=(self.ltm_tg, 1, 1),
            threadgroup=(self.ltm_tg, 1, 1),
            template=[
                ("NE", self.n_ltm_e), ("NI", self.n_ltm_i),
                ("NPRE", self.n_pre), ("NPREV", self.n_prev_ch), ("PLAST", PLAST_MODES[plast_mode]),
            ],
            output_shapes=[self.ltm_st.shape, self.W_ltm.shape, (W, self.n_ltm_e), (W, self.n_ltm_e), (W, self.n_ltm_e)],
            output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32, mx.float32],
        )
        self.ltm_st, self.W_ltm, pred_spk, teach_spk, ca_peak = out_ltm
        mx.eval(self.ltm_st, self.W_ltm, pred_spk, teach_spk, ca_peak)
        return dict(
            pred_spk=np.array(pred_spk, dtype=np.float32),
            teach_spk=np.array(teach_spk, dtype=np.float32),
            ca_peak=np.array(ca_peak, dtype=np.float32),
            stm_rates=stm_rates,
        )

    def score_words_from_spikes(self, pred_spk: np.ndarray) -> np.ndarray:
        """Pure spiking readout (ZERO softmax): mean pre-onset HH spikes over each word's k=8 assembly."""
        # pred_spk: (W, n_ltm_e), word_ltm_codes: (vocab, n_ltm_e) -> (W, vocab)
        return (pred_spk @ self.word_ltm_codes.T) / float(self.k_word_code)
