"""11-Compartment (1 HH Soma + 10 Active NMDA Dendritic Branches) Pyramidal Cortex on Metal.

Biophysics (Poirazi, Brannon & Mel 2003; Polsky, Mel & Schiller 2004; Larkum 2013):
  - 1 Traub-Miles / Pospischil cortical RS HH soma (Vs, m, h, n, pM)
  - B = 10 independent active dendritic branches (Vd[0..9], gA[0..9], gN[0..9], ca[0..9]), each with:
      * Local leak g_L_d = 0.08 mS/cm^2 (high local input resistance for regenerative NMDA plateaus)
      * Local voltage-dependent Mg2+-NMDA nonlinearity B(Vd[b])
      * Physical axial coupling: soma receives sum_b g_sd_b * (Vd[b] - Vs);
        each branch receives g_ds_b * (Vs - Vd[b]) (real somatic bAP invasion!)
      * Branch-specific intracellular calcium ca[b] (saturable NMDA Ca + axial bAP-gated VGCC)
        enabling branch-specific Graupner-Brunel LTP/LTD with ZERO cross-branch LTD leakage!

Anatomical branch wiring per LTM pyramidal cell (B = 10 branches, 480 synapses/cell):
  - Branches 0..3 (4 proximal basal):       32 random prev_word afferents each (pure local bigram)
  - Branches 4..6 (3 oblique conjunctive):  32 prev_word + 32 STM Context afferents each (AND binding)
  - Branches 7..9 (3 distal apical tuft):   24 STM Context + 32 STM Item I_CAN afferents each

Includes:
  1. `verify_11comp_rk4_and_logic()`: Exact float64 RK4 (dt = 0.01 ms) vs Metal 11-comp parity check +
     within-branch NMDA plateau AND gate + multi-branch somatic summation + branch-calcium isolation.
  2. `MultiBranchHHCortex`: Full 3-area spiking cortex (2,000 STM Context + 1,000 STM Item I_CAN +
     512 11-comp LTM E + 128 Wang-Buzsaki PV = 3,640 HH neurons, 5,120 active LTM NMDA branches!).
"""

from dataclasses import dataclass
import numpy as np
import mlx.core as mx

from .neurons import (
    PYR_PARAMS,
    PV_PARAMS,
    SYN_PARAMS,
    build_hh_lut,
    pyr_rates,
    nmda_mg_block,
    pyr_resting_state,
    pv_resting_state,
)
from .metal_hh import _COMMON_HEADER
from .cortex import UnifiedHHCortex

N_BRANCH = 10
G_LD_BR = 0.08    # mS/cm^2 branch leak (high local R_in -> clean local NMDA spikes/plateaus)
G_SD_BR = 0.026   # mS/cm^2 per-branch soma coupling (sum over 10 = 0.26 mS/cm^2)
G_DS_BR = 0.085   # mS/cm^2 soma -> branch coupling (physical bAP invasion into all 10 branches)

# Branch synapse fan-in layout (uniform padded K_BR = 64 for clean coalesced GPU loops, masked by valid count)
K_BR_MAX = 64

_MB_HEADER = _COMMON_HEADER + f"""
#define NBR {N_BRANCH}
#define BR_GLD {G_LD_BR}f
#define BR_GSD {G_SD_BR}f
#define BR_GDS {G_DS_BR}f

// Exact 2nd-order Midpoint HH soma + Vs_mid-coupled exponential Euler on 10 active NMDA branches.
// Eliminates Vd0[10]/Vd_mid[10] register spill (20 fewer registers/thread & 2x fewer dendritic exp/LUT ops)
// while maintaining <0.25 mV parity against float64 RK4 (tau_dend ~ 6 ms >> dt = 0.10 ms).
inline void pyr11_step_mid(
    const device float4* lut4,
    thread float &Vs, thread float Vd[NBR],
    thread float &m, thread float &h, thread float &n, thread float &pM,
    float Is, thread const float gA[NBR], thread const float gN[NBR], float gG_s, float dt
) {{
    float dt_h = 0.5f * dt;
    float Vs0 = Vs, m0 = m, h0 = h, n0 = n, pM0 = pM;
    float sum_Vd0 = 0.0f;
    for (int b = 0; b < NBR; b++) sum_Vd0 += Vd[b];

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
    float g_sd_tot = (float)NBR * BR_GSD;
    float gtot_s0 = gNa0 + gK0 + gM0 + PYR_GLS + gG_s + g_sd_tot;
    float Vinf_s0 = (gNa0 * PYR_ENA + (gK0 + gM0) * PYR_EK + PYR_GLS * PYR_EL + gG_s * E_GABA + BR_GSD * sum_Vd0 + Is) / gtot_s0;
    float Vs_mid = Vinf_s0 + (Vs0 - Vinf_s0) * metal::fast::exp(-dt_h * gtot_s0);

    // Advance all 10 branches using Vs_mid, accumulating trapezoidal sum_Vd_mid for soma Pass 1
    float sum_Vd_mid = 0.0f;
    for (int b = 0; b < NBR; b++) {{
        float vb0 = Vd[b];
        float B = lut_b_nmda(lut4, vb0);
        float gNb = gN[b] * B;
        float gtot_d = BR_GLD + gA[b] + gNb + BR_GDS;
        float Vinf_d = (BR_GLD * PYR_EL + (gA[b] + gNb) * E_EXC + BR_GDS * Vs_mid) / gtot_d;
        float vb1 = Vinf_d + (vb0 - Vinf_d) * metal::fast::exp(-dt * gtot_d);
        Vd[b] = vb1;
        sum_Vd_mid += 0.5f * (vb0 + vb1);
    }}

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
    float gtot_s1 = gNa1 + gK1 + gM1 + PYR_GLS + gG_s + g_sd_tot;
    float Vinf_s1 = (gNa1 * PYR_ENA + (gK1 + gM1) * PYR_EK + PYR_GLS * PYR_EL + gG_s * E_GABA + BR_GSD * sum_Vd_mid + Is) / gtot_s1;
    Vs = Vinf_s1 + (Vs0 - Vinf_s1) * metal::fast::exp(-dt * gtot_s1);
}}
"""

# Single-cell verification kernel for RK4 parity + AND/OR dendritic plateau demo
_MB_PROBE_SOURCE = """
    const uint tid = thread_position_in_grid.x;
    const int n_cells = iprm[0];
    const int n_steps = iprm[1];
    const float dt = fprm[0];
    const float dA = fprm[1], dN = fprm[2], dCa = fprm[3];
    const float a_nmda_ca = fprm[4], a_vgcc_ca = fprm[5];
    const device float4* lut4 = (const device float4*)lut;

    if ((int)tid >= n_cells) return;
    float Vs = init_pyr[0], m = init_pyr[2], h = init_pyr[3], n = init_pyr[4], pM = init_pyr[5];
    float Vd[NBR], gA[NBR], gN[NBR], ca[NBR], ca_pk[NBR], vd_pk[NBR];
    for (int b = 0; b < NBR; b++) {
        Vd[b] = init_pyr[1]; gA[b] = 0.0f; gN[b] = 0.0f; ca[b] = 0.0f; ca_pk[b] = 0.0f; vd_pk[b] = -90.0f;
    }
    int spk_cnt = 0;
    float Is_base = cell_Is[tid];
    float Is_pulse = cell_Ip[tid];
    int p0 = iprm[2], p1 = iprm[3];

    for (int s = 0; s < n_steps; s++) {
        bool on = (s >= p0 && s < p1);
        float Is = Is_base + (on ? Is_pulse : 0.0f);
        for (int b = 0; b < NBR; b++) {
            gA[b] *= dA; gN[b] *= dN;
            if (s == p0) {
                gA[b] += init_gA[tid * NBR + b];
                gN[b] += init_gN[tid * NBR + b];
            }
        }
        float Vs_prev = Vs;
        pyr11_step_mid(lut4, Vs, Vd, m, h, n, pM, Is, gA, gN, 0.0f, dt);
        if (Vs_prev < SPK_TH && Vs >= SPK_TH) spk_cnt++;

        for (int b = 0; b < NBR; b++) {
            float B = lut_b_nmda(lut4, Vd[b]);
            float na = gN[b] * B;
            float ca_n = a_nmda_ca * (na / (na + 0.08f));
            float bap = max(0.0f, (Vs - Vd[b]) - 45.0f) * 0.025f;
            ca[b] = ca[b] * dCa + dt * (ca_n + a_vgcc_ca * bap);
            if (ca[b] > ca_pk[b]) ca_pk[b] = ca[b];
            if (Vd[b] > vd_pk[b]) vd_pk[b] = Vd[b];
        }
    }
    out_spk[tid] = spk_cnt;
    for (int b = 0; b < NBR; b++) {
        out_vd_pk[tid * NBR + b] = vd_pk[b];
        out_ca_pk[tid * NBR + b] = ca_pk[b];
    }
"""

_MB_PROBE_KERNEL = mx.fast.metal_kernel(
    name="hh11_probe_v1",
    input_names=["lut", "iprm", "fprm", "init_pyr", "cell_Is", "cell_Ip", "init_gA", "init_gN"],
    output_names=["out_spk", "out_vd_pk", "out_ca_pk"],
    source=_MB_PROBE_SOURCE,
    header=_MB_HEADER,
)


# ---------------------------------------------------------------------------
# Fused Metal 11-Comp (10-Branch) LTM Prediction + Branch-Specific Calcium Plasticity Kernel
# ---------------------------------------------------------------------------
_LTM11_SOURCE = """
    const uint tid = thread_position_in_threadgroup.x;
    const int N = NE + NI;
    const device float4* lut4 = (const device float4*)lut;

    threadgroup atomic_int nE_at[4];
    threadgroup atomic_int nI_at[4];
    threadgroup float pre_cur[NPRE];
    threadgroup float pre_elig[NPRE];
    threadgroup float astro_pop_s;
    threadgroup float fr_rel_s;

    const int n_words = iprm[0];
    const int b_steps = iprm[1];
    const int n_bins_w = iprm[2];
    const int pre_bins = iprm[3];
    const int teach_end = iprm[4];
    const int do_learn = iprm[5];

    const float dt = fprm[0];
    const float dA = fprm[1], dN = fprm[2], dG = fprm[3];
    const float w_ei_pop = fprm[4], w_ie_pop = fprm[5];
    const float I_bg_e = fprm[6], I_bg_i = fprm[7], I_teach = fprm[8];
    const float eta = fprm[9], w_max = fprm[10];
    const float dCa = fprm[11], a_nmda_ca = fprm[12], a_vgcc_ca = fprm[13];
    const float th_d = fprm[14], th_p = fprm[15], gamma_p = fprm[16], gamma_d = fprm[17];
    const float eta_distal = fprm[18];
    const float ampa_gain = fprm[19], nmda_gain = fprm[20];
    const float sk_ca_sat = fprm[21];   // SK-channel / Ca-dependent LTP explaining-away scale (0 = off)
    // LTM Astrocyte parameters (tripartite synapse: adenosine brake + TNF-a synaptic scaling + D-serine)
    const float ast_beta = fprm[22];    // adenosine release brake strength (0 = off)
    const float ast_th_hz = fprm[23];   // population pre-onset target rate (Hz)
    const float ast_dpop = fprm[24];    // dt / tau_astro_pop
    const float tnf_eta = fprm[25];     // multiplicative TNF-a homeostatic scaling rate per word (0 = off)
    const float tnf_target = fprm[26];  // per-cell target pre-onset rate (Hz)
    const float tnf_alpha = fprm[27];   // EMA decay per word for per-cell astrocyte rate sensor
    const float dser_gain = fprm[28];   // D-serine LTP modulation strength (0 = off)

    bool isE = tid < (uint)NE;
    bool act = tid < (uint)N;

    // Each E thread exclusively owns its NBR * KMAX incoming dendritic weights!
    const int w_stride = NBR * KMAX;
    if (isE) {
        int base = (int)tid * w_stride;
        for (int s = 0; s < w_stride; s++) W_out[base + s] = W_in[base + s];
    }

    float Vs = 0.0f, m = 0.0f, h = 0.0f, n = 0.0f, pM = 0.0f;
    float gGs = 0.0f, gAi = 0.0f;
    float r_cell = 2.5f; // local per-neuron astrocyte firing-rate sensor (Hz) for TNF-a / D-serine
    float Vd[NBR], gAd[NBR], gNd[NBR], ca[NBR];
    float I_jit = act ? ibg[tid] : 0.0f;

    // Per-E state layout: Vs, m, h, n, pM, gGs, r_cell (7) + 4*NBR (Vd, gAd, gNd, ca) = 47 floats per E cell!
    // Plus 1 global astro_pop float at the very end of st_in/st_out.
    const int E_SLEN = 7 + 4 * NBR;
    if (isE) {
        int off = (int)tid * E_SLEN;
        Vs = st_in[off + 0]; m = st_in[off + 1]; h = st_in[off + 2];
        n  = st_in[off + 3]; pM = st_in[off + 4]; gGs = st_in[off + 5];
        r_cell = st_in[off + 6];
        for (int b = 0; b < NBR; b++) {
            Vd[b]  = st_in[off + 7 + b];
            gAd[b] = st_in[off + 7 + NBR + b];
            gNd[b] = st_in[off + 7 + 2 * NBR + b];
            ca[b]  = st_in[off + 7 + 3 * NBR + b];
        }
    } else if (act) {
        uint j = tid - NE;
        int off = NE * E_SLEN + (int)j * 4;
        Vs = st_in[off + 0]; h = st_in[off + 1]; n = st_in[off + 2]; gAi = st_in[off + 3];
    }

    if (tid == 0) {
        astro_pop_s = st_in[NE * E_SLEN + NI * 4];
        float f = 1.0f - ast_beta * (astro_pop_s - ast_th_hz) / max(ast_th_hz, 0.5f);
        fr_rel_s = (ast_beta > 0.0f) ? clamp(f, 0.30f, 1.0f) : 1.0f;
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
        if (tid < (uint)NPRE) pre_elig[tid] = 0.0f;
        int pred_spk = 0;
        int teach_spk = 0;
        float ca_pk[NBR];
        float ca_pre[NBR];
        uint plat_mask = 0u;
        for (int b = 0; b < NBR; b++) { ca_pk[b] = 0.0f; ca_pre[b] = 0.0f; }
        float target_val = isE ? targets[w * NE + tid] : 0.0f;

        for (int b = 0; b < n_bins_w; b++) {
            int gbin = w * n_bins_w + b;
            if (tid < (uint)NPRE) {
                float r = pre_bins_in[gbin * NPRE + tid];
                pre_cur[tid] = r;
                if (b < pre_bins) pre_elig[tid] += r * (1.0f / (float)pre_bins);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Compute branch-local dendritic AMPA + NMDA synaptic drives (modulated by astrocyte adenosine fr_rel_s!)
            if (isE) {
                float fr = fr_rel_s;
                int cell_base = (int)tid * w_stride;
                for (int br = 0; br < NBR; br++) {
                    int br_off = cell_base + br * KMAX;
                    float drv = 0.0f;
                    for (int k = 0; k < KMAX; k++) {
                        int pre_id = conn_idx[br_off + k];
                        if (pre_id < 0) break;
                        float r = pre_cur[pre_id];
                        if (r > 1e-4f) drv = fma(W_out[br_off + k], r, drv);
                    }
                    gAd[br] += drv * (ampa_gain * fr);
                    gNd[br] += drv * (nmda_gain * fr);
                }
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
                    gGs *= dG;
                    for (int br = 0; br < NBR; br++) { gAd[br] *= dA; gNd[br] *= dN; }
                    float Is = I_bg_e + I_jit + (is_teach ? I_teach * target_val : 0.0f);
                    float Vs_prev = Vs;
                    pyr11_step_mid(lut4, Vs, Vd, m, h, n, pM, Is, gAd, gNd, gGs, dt);

                    // Branch-specific biophysical calcium (saturable local NMDA + real somatic bAP -> VGCC)
                    for (int br = 0; br < NBR; br++) {
                        float B = lut_b_nmda(lut4, Vd[br]);
                        float na = gNd[br] * B;
                        float ca_n = a_nmda_ca * (na / (na + 0.08f));
                        float bap = max(0.0f, (Vs - Vd[br]) - 45.0f) * 0.025f;
                        ca[br] = ca[br] * dCa + dt * (ca_n + a_vgcc_ca * bap);
                        if (is_teach && ca[br] > ca_pk[br]) ca_pk[br] = ca[br];
                        if (is_pre && Vd[br] > -35.0f) plat_mask |= (1u << br);
                    }

                    if (Vs_prev < SPK_TH && Vs >= SPK_TH) {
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
                // Update LTM population astrocyte adenosine sensor ONLY during pre-onset prediction window
                if (tid == 0 && ast_beta > 0.0f && is_pre) {
                    float inst_hz = ((float)nEs * 1000.0f) / ((float)NE * dt);
                    astro_pop_s += ast_dpop * (inst_hz - astro_pop_s);
                    float f = 1.0f - ast_beta * (astro_pop_s - ast_th_hz) / max(ast_th_hz, 0.5f);
                    fr_rel_s = clamp(f, 0.30f, 1.0f);
                }
                step_idx++;
            }

            if (b == pre_bins - 1 && isE) {
                out_pred_spk[w * NE + tid] = (float)pred_spk;
                out_n_plateaus[w * NE + tid] = (float)popcount(plat_mask);
                for (int br = 0; br < NBR; br++) ca_pre[br] = ca[br];
                // Update per-neuron local astrocyte firing-rate sensor (Hz over 50 ms pre-onset window)
                float cell_hz = (float)pred_spk * 20.0f;
                r_cell += tnf_alpha * (cell_hz - r_cell);
            }
            if (b == teach_end - 1 && isE) {
                out_teach_spk[w * NE + tid] = (float)teach_spk;
                if (do_learn) {
                    int cell_base = (int)tid * w_stride;
                    // Astrocyte D-serine co-agonist availability: down-regulates LTP on overactive cells,
                    // preserves full LTP on quiet/rare-word cells!
                    float dser = (dser_gain > 0.0f)
                        ? clamp(1.0f - dser_gain * (r_cell - tnf_target) / max(tnf_target, 0.5f), 0.15f, 1.50f)
                        : 1.0f;
                    // Astrocyte TNF-a multiplicative down-regulation brake ONLY on overactive cells
                    // (never unbounded upward inflation of silent cells on ultra-sparse codes!)
                    float tnf_mult = (tnf_eta > 0.0f && r_cell > tnf_target)
                        ? clamp(1.0f - tnf_eta * (r_cell - tnf_target), 0.985f, 1.0f)
                        : 1.0f;

                    for (int br = 0; br < NBR; br++) {
                        // Branch-specific Graupner-Brunel calcium plasticity with SK explaining-away + astrocyte D-serine!
                        float cpk = ca_pk[br];
                        bool ltp = (cpk >= th_p);
                        bool ltd = (!ltp) && (cpk >= th_d);
                        int br_off = cell_base + br * KMAX;
                        if (ltp || ltd || tnf_eta > 0.0f) {
                            float sc = (br < 4) ? 1.0f : eta_distal;
                            float ea = (ltp && sk_ca_sat > 0.0f) ? clamp(1.0f - ca_pre[br] / sk_ca_sat, 0.10f, 1.0f) : 1.0f;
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

    if (isE) {
        int off = (int)tid * E_SLEN;
        st_out[off + 0] = Vs; st_out[off + 1] = m; st_out[off + 2] = h;
        st_out[off + 3] = n;  st_out[off + 4] = pM; st_out[off + 5] = gGs;
        st_out[off + 6] = r_cell;
        for (int b = 0; b < NBR; b++) {
            st_out[off + 7 + b] = Vd[b];
            st_out[off + 7 + NBR + b] = gAd[b];
            st_out[off + 7 + 2 * NBR + b] = gNd[b];
            st_out[off + 7 + 3 * NBR + b] = ca[b];
        }
    } else if (act) {
        uint j = tid - NE;
        int off = NE * E_SLEN + (int)j * 4;
        st_out[off + 0] = Vs; st_out[off + 1] = h; st_out[off + 2] = n; st_out[off + 3] = gAi;
    }
    if (tid == 0) st_out[NE * E_SLEN + NI * 4] = astro_pop_s;
"""

_LTM11_KERNEL = mx.fast.metal_kernel(
    name="hh11_ltm_multibranch_v1",
    input_names=["lut", "iprm", "fprm", "st_in", "W_in", "conn_idx", "ibg", "pre_bins_in", "targets"],
    output_names=["st_out", "W_out", "out_pred_spk", "out_teach_spk", "out_n_plateaus"],
    source=_LTM11_SOURCE,
    header=_MB_HEADER,
)


def _pyr11_rhs_f64(Vs, Vd, m, h, n, pM, Is, gA, gN):
    """Exact float64 RHS for 11-compartment (1 HH soma + 10 active NMDA branches) pyramidal cell."""
    p = PYR_PARAMS
    syn = SYN_PARAMS
    am, bm, ah, bh, an, bn, pM_inf, tau_M = pyr_rates(np.array([Vs], dtype=np.float64), p)
    am, bm, ah, bh, an, bn, pM_inf, tau_M = am[0], bm[0], ah[0], bh[0], an[0], bn[0], pM_inf[0], tau_M[0]
    I_Na = p.g_Na * (m ** 3) * h * (Vs - p.E_Na)
    I_K = p.g_K * (n ** 4) * (Vs - p.E_K)
    I_L = p.g_L_s * (Vs - p.E_L)
    I_M = p.g_M * pM * (Vs - p.E_K)
    I_ax_s = G_SD_BR * np.sum(Vd - Vs)
    dVs = (-I_Na - I_K - I_L - I_M + I_ax_s + Is) / p.C_m

    B = nmda_mg_block(Vd, syn)
    dVd = (-G_LD_BR * (Vd - p.E_L) - gA * (Vd - syn.E_exc) - gN * B * (Vd - syn.E_exc) + G_DS_BR * (Vs - Vd)) / p.C_m
    dm = am * (1.0 - m) - bm * m
    dh = ah * (1.0 - h) - bh * h
    dn = an * (1.0 - n) - bn * n
    dpM = (pM_inf - pM) / tau_M
    return dVs, dVd, dm, dh, dn, dpM


def verify_11comp_rk4_and_logic():
    """Verify 11-compartment Metal ODE against float64 RK4 (dt=0.01ms) AND demonstrate AND/OR dendritic logic!

    6 test cells (120 ms, synaptic input injected at t = 20 ms):
      Cell 0: Weak single-branch input (gA=0.06, gN=0.14 on br 0)         -> sub-plateau EPSP, 0 spikes
      Cell 1: Clustered same-branch AND (gA=0.18, gN=0.45 on br 0)        -> local NMDA plateau (-20 mV), 0-1 spike
      Cell 2: Distributed across 3 branches (0.06/0.15 on br 0,1,2)       -> NO NMDA plateau (proves within-branch AND!)
      Cell 3: 2 concurrent branch plateaus (br 0 + br 5)                  -> multi-branch somatic AP burst (AND/OR!)
      Cell 4: 3 concurrent branch plateaus (br 0 + br 4 + br 7)           -> strong somatic AP burst!
      Cell 5: Somatic teacher burst + NMDA only on br 5 (br 0 quiet)      -> proves branch-specific Ca isolation!
    """
    dur_ms = 120.0
    p0_ms, p1_ms = 20.0, 100.0
    n_cells = 6
    I_base = np.full(n_cells, 2.75, dtype=np.float64)
    I_pulse = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 5.5], dtype=np.float64)
    init_gA = np.zeros((n_cells, N_BRANCH), dtype=np.float64)
    init_gN = np.zeros((n_cells, N_BRANCH), dtype=np.float64)

    # Cell 0: weak 1-branch
    init_gA[0, 0], init_gN[0, 0] = 0.06, 0.14
    # Cell 1: clustered AND on br 0 (3x same branch)
    init_gA[1, 0], init_gN[1, 0] = 0.18, 0.45
    # Cell 2: SAME total conductance distributed across br 0, 1, 2 (no local NMDA plateau!)
    init_gA[2, :3], init_gN[2, :3] = 0.06, 0.15
    # Cell 3: 2 concurrent branch plateaus (br 0 + br 5) -> multi-branch somatic summation!
    init_gA[3, [0, 5]], init_gN[3, [0, 5]] = 0.18, 0.45
    # Cell 4: 3 concurrent branch plateaus (br 0 + br 4 + br 7)
    init_gA[4, [0, 4, 7]], init_gN[4, [0, 4, 7]] = 0.18, 0.45
    # Cell 5: somatic bAP + NMDA on br 5 only (check ca[0] vs ca[5]!)
    init_gA[5, 5], init_gN[5, 5] = 0.12, 0.30

    # 1. Run exact float64 RK4 (dt = 0.01 ms) on all 6 cells
    dt_rk4 = 0.01
    n_rk4 = int(round(dur_ms / dt_rk4))
    p0_r, p1_r = int(round(p0_ms / dt_rk4)), int(round(p1_ms / dt_rk4))
    dA_r, dN_r = np.exp(-dt_rk4 / SYN_PARAMS.tau_AMPA), np.exp(-dt_rk4 / SYN_PARAMS.tau_NMDA_fast)
    Vs0, Vd0, m0, h0, n0, pM0 = pyr_resting_state()
    rk4_spks = np.zeros(n_cells, dtype=np.int32)
    rk4_vdpk = np.full((n_cells, N_BRANCH), -90.0, dtype=np.float64)

    for ci in range(n_cells):
        Vs, m, h, n, pM = Vs0, m0, h0, n0, pM0
        Vd = np.full(N_BRANCH, Vd0, dtype=np.float64)
        gA = np.zeros(N_BRANCH, dtype=np.float64)
        gN = np.zeros(N_BRANCH, dtype=np.float64)
        for s in range(n_rk4):
            Is = I_base[ci] + (I_pulse[ci] if (p0_r <= s < p1_r) else 0.0)
            gA *= dA_r; gN *= dN_r
            if s == p0_r:
                gA += init_gA[ci]; gN += init_gN[ci]
            Vs_prev = Vs
            k1 = _pyr11_rhs_f64(Vs, Vd, m, h, n, pM, Is, gA, gN)
            k2 = _pyr11_rhs_f64(Vs + 0.5*dt_rk4*k1[0], Vd + 0.5*dt_rk4*k1[1], m + 0.5*dt_rk4*k1[2], h + 0.5*dt_rk4*k1[3], n + 0.5*dt_rk4*k1[4], pM + 0.5*dt_rk4*k1[5], Is, gA, gN)
            k3 = _pyr11_rhs_f64(Vs + 0.5*dt_rk4*k2[0], Vd + 0.5*dt_rk4*k2[1], m + 0.5*dt_rk4*k2[2], h + 0.5*dt_rk4*k2[3], n + 0.5*dt_rk4*k2[4], pM + 0.5*dt_rk4*k2[5], Is, gA, gN)
            k4 = _pyr11_rhs_f64(Vs + dt_rk4*k3[0], Vd + dt_rk4*k3[1], m + dt_rk4*k3[2], h + dt_rk4*k3[3], n + dt_rk4*k3[4], pM + dt_rk4*k3[5], Is, gA, gN)
            c = dt_rk4 / 6.0
            Vs += c * (k1[0] + 2*k2[0] + 2*k3[0] + k4[0])
            Vd += c * (k1[1] + 2*k2[1] + 2*k3[1] + k4[1])
            m  += c * (k1[2] + 2*k2[2] + 2*k3[2] + k4[2])
            h  += c * (k1[3] + 2*k2[3] + 2*k3[3] + k4[3])
            n  += c * (k1[4] + 2*k2[4] + 2*k3[4] + k4[4])
            pM += c * (k1[5] + 2*k2[5] + 2*k3[5] + k4[5])
            if Vs_prev < 0.0 and Vs >= 0.0:
                rk4_spks[ci] += 1
            rk4_vdpk[ci] = np.maximum(rk4_vdpk[ci], Vd)

    # 2. Run fused Metal 11-comp kernel (dt = 0.10 ms)
    dt_m = 0.10
    lut = mx.array(build_hh_lut(dt_m))
    iprm = mx.array(np.array([n_cells, int(round(dur_ms / dt_m)), int(round(p0_ms / dt_m)), int(round(p1_ms / dt_m))], dtype=np.int32))
    fprm = mx.array(np.array([dt_m, np.exp(-dt_m / SYN_PARAMS.tau_AMPA), np.exp(-dt_m / SYN_PARAMS.tau_NMDA_fast), np.exp(-dt_m / 40.0), 0.010, 1.25], dtype=np.float32))
    out = _MB_PROBE_KERNEL(
        inputs=[
            lut, iprm, fprm, mx.array(np.array(pyr_resting_state(), dtype=np.float32)),
            mx.array(I_base.astype(np.float32)), mx.array(I_pulse.astype(np.float32)),
            mx.array(init_gA.astype(np.float32).reshape(-1)), mx.array(init_gN.astype(np.float32).reshape(-1)),
        ],
        grid=(32, 1, 1), threadgroup=(32, 1, 1),
        output_shapes=[(n_cells,), (n_cells, N_BRANCH), (n_cells, N_BRANCH)],
        output_dtypes=[mx.int32, mx.float32, mx.float32],
    )
    mx.eval(*out)
    m_spks = np.array(out[0], dtype=np.int32)
    m_vdpk = np.array(out[1], dtype=np.float64)
    m_capk = np.array(out[2], dtype=np.float64)

    max_vd_err = float(np.max(np.abs(rk4_vdpk - m_vdpk)))
    spk_match = bool(np.array_equal(rk4_spks, m_spks))

    labels = [
        "0: Weak 1-br (sub-plateau)     ",
        "1: Clustered 1-br (AND plateau)",
        "2: Distributed 3-br (same g)   ",
        "3: 2-br concurrent plateaus    ",
        "4: 3-br concurrent plateaus    ",
        "5: Soma bAP + NMDA on br 5     ",
    ]
    print("\n[11-Comp (10-Branch) RK4 Parity & AND/OR Dendritic Plateau Verification]")
    print(f"  Exact RK4 (0.01ms) vs Metal (0.10ms): spike_match={spk_match} | max_branch_Vd_peak_err={max_vd_err:.3f} mV")
    for ci, lbl in enumerate(labels):
        print(
            f"  {lbl} | RK4/Metal spk={rk4_spks[ci]}/{m_spks[ci]} | "
            f"Vd_pk[br0]={m_vdpk[ci,0]:6.1f}mV Vd_pk[br5]={m_vdpk[ci,5]:6.1f}mV | "
            f"Ca_pk[br0]={m_capk[ci,0]:.3f} Ca_pk[br5]={m_capk[ci,5]:.3f}"
        )

    return dict(
        spike_match=spk_match,
        max_vd_peak_err_mv=round(max_vd_err, 4),
        rk4_spikes=rk4_spks.tolist(),
        metal_spikes=m_spks.tolist(),
        clustered_vd_pk_mv=round(float(m_vdpk[1, 0]), 2),
        distributed_vd_pk_mv=round(float(m_vdpk[2, 0]), 2),
        plateau_supralinearity_mv=round(float(m_vdpk[1, 0] - m_vdpk[2, 0]), 2),
        br_iso_quiet_ca=round(float(m_capk[1, 5]), 4),   # unstimulated br 5 on Cell 1 while br 0 has NMDA plateau!
        br_iso_nmda_ca=round(float(m_capk[1, 0]), 4),    # NMDA plateau on br 0 (no soma AP -> LTD zone)
        br_iso_bap_ca=round(float(m_capk[5, 5]), 4),     # somatic bAP + NMDA on br 5 (LTP zone)
    )


class MultiBranchHHCortex(UnifiedHHCortex):
    """Unified 3-Area HH Cortex with 11-Compartment (1 HH Soma + 10 Active NMDA Branches) LTM pyramidal cells."""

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
        item_habituation: bool = True,
        hab_tau_s: float = 120.0,
        hab_deplete: float = 0.25,
    ):
        super().__init__(
            vocab_size=vocab_size, p_ctx=p_ctx, p_item=p_item, n_grp=n_grp,
            n_ltm_e=n_ltm_e, n_ltm_i=n_ltm_i, k_word_code=k_word_code, dt=dt,
            seed=seed, use_stm=use_stm, item_habituation=item_habituation,
            hab_tau_s=hab_tau_s, hab_deplete=hab_deplete,
        )
        # Stronger cooperative I_CAN threshold in STM Item so habituated function words stay below ignition!
        for c in self.stm_pops:
            if c["is_item"]:
                c["c_can_jump"] = 0.35
                c["g_can_max"] = 0.17
                c["I_bg_e"] = np.random.default_rng(seed + 77).normal(2.35, 0.20, size=self.stm_ne)
        self._init_stm_gpu()

        # Build anatomical 10-branch sparse wiring per LTM pyramidal cell:
        #   Branches 0..3 (4 proximal basal):       32 prev_word channels each (partitioned across 128 prev_word ch!)
        #   Branches 4..6 (3 oblique conjunctive):  32 prev_word + 32 STM Context (conjunctive AND binding!)
        #   Branches 7..9 (3 distal apical tuft):   24 STM Context + 32 STM Item I_CAN (long-range conjunctive!)
        rng = np.random.default_rng(seed + 404)
        conn = np.full((n_ltm_e, N_BRANCH, K_BR_MAX), -1, dtype=np.int32)
        ctx_lo, ctx_hi = self.n_prev_ch, self.n_prev_ch + self.n_ctx_ch
        item_lo, item_hi = ctx_hi, self.n_pre

        for i in range(n_ltm_e):
            # 4 basal branches with overlapping 64-ch prev_word coverage (2x coverage -> crisp basal NMDA plateaus!)
            for br in range(4):
                conn[i, br, :64] = rng.choice(self.n_prev_ch, size=64, replace=False)
            # 3 oblique conjunctive branches: mix 32 prev_word + 32 STM Context
            for br in range(4, 7):
                p_sel = rng.choice(self.n_prev_ch, size=32, replace=False)
                c_sel = rng.choice(np.arange(ctx_lo, ctx_hi), size=32, replace=False)
                conn[i, br, :32] = p_sel
                conn[i, br, 32:64] = c_sel
            # 3 distal apical branches: mix 24 STM Context + 32 STM Item I_CAN
            for br in range(7, 10):
                c_sel = rng.choice(np.arange(ctx_lo, ctx_hi), size=24, replace=False)
                it_sel = rng.choice(np.arange(item_lo, item_hi), size=32, replace=False)
                conn[i, br, :24] = c_sel
                conn[i, br, 24:56] = it_sel

        self.conn_idx_np = conn
        self.conn_idx = mx.array(conn.reshape(-1))
        self.reset_state(reset_weights=True)

    def reset_state(self, reset_weights: bool = False):
        super().reset_state(reset_weights=(not hasattr(self, "W_ltm")))
        if not hasattr(self, "conn_idx_np"):
            return
        NE_l, NI_l = self.n_ltm_e, self.n_ltm_i
        Vs0, Vd0, m0, h0, n0, pM0 = pyr_resting_state()
        Vpv0, hpv0, npv0 = pv_resting_state()
        E_SLEN = 7 + 4 * N_BRANCH
        lst = np.zeros(NE_l * E_SLEN + NI_l * 4 + 1, dtype=np.float32)
        for i in range(NE_l):
            o = i * E_SLEN
            lst[o + 0] = Vs0; lst[o + 1] = m0; lst[o + 2] = h0; lst[o + 3] = n0; lst[o + 4] = pM0
            lst[o + 6] = 2.5  # initial per-cell astrocyte rate estimate (Hz)
            lst[o + 7:o + 7 + N_BRANCH] = Vd0
        base_i = NE_l * E_SLEN
        for j in range(NI_l):
            o = base_i + j * 4
            lst[o + 0] = Vpv0; lst[o + 1] = hpv0; lst[o + 2] = npv0
        lst[NE_l * E_SLEN + NI_l * 4] = 2.5  # initial population astrocyte rate estimate (Hz)
        self.ltm11_st = mx.array(lst)

        if reset_weights:
            rng = np.random.default_rng(self.rng_seed + 1999)
            W = rng.uniform(0.002, 0.006, size=(NE_l, N_BRANCH, K_BR_MAX)).astype(np.float32)
            W[self.conn_idx_np < 0] = 0.0
            self.W_ltm11 = mx.array(W.reshape(-1))
        mx.eval(self.ltm11_st, self.W_ltm11)

    def run_chunk(
        self,
        word_ids: np.ndarray,
        plast_mode: str = "calcium_bap",
        do_learn: bool = True,
        eta_ltm: float = 0.140,
        eta_vogels_stm: float = 2e-6,
        plasticity_kwargs: dict | None = None,
    ):
        """Stream continuous words through Dual-STM + 11-Comp (10-Branch) LTM on Metal."""
        word_ids = np.asarray(word_ids, dtype=np.int32)
        W = len(word_ids)
        dt = self.dt
        w_steps, b_steps, n_bins_w = 2000, 100, 20
        n_bins_tot = W * n_bins_w

        # 1. Dual-STM kernel (reuse exact parent STM kernel!)
        from .cortex import _STM_KERNEL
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

        iprm_stm = mx.array(np.array([W, w_steps, 500, 1500, b_steps, self.vocab_size, *self.stm_idx_off], dtype=np.int32))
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

        # 3. Fused 11-Comp (10-Branch) LTM Metal Kernel
        targets = self.word_ltm_codes[word_ids]
        kw = plasticity_kwargs or {}
        fprm = np.array([
            dt,
            np.exp(-dt / SYN_PARAMS.tau_AMPA),
            np.exp(-dt / SYN_PARAMS.tau_NMDA_fast),
            np.exp(-dt / SYN_PARAMS.tau_GABA),
            0.0012,                     # w_ei_pop
            0.0080,                     # w_ie_pop
            kw.get("I_bg_e", 3.10),     # subthreshold (~-61 mV); 2+ branch NMDA plateaus drive strong somatic APs!
            0.14,                       # I_bg_i
            5.50,                       # I_teach
            eta_ltm,
            kw.get("w_max", 0.16),
            np.exp(-dt / 40.0),         # dCa
            kw.get("a_nmda_ca", 0.010),
            kw.get("a_vgcc_ca", 1.25),
            kw.get("th_d", 0.18),
            kw.get("th_p", 0.95),
            kw.get("gamma_p", 1.2),
            kw.get("gamma_d", 0.65),
            kw.get("eta_distal", 0.45),
            kw.get("ampa_gain", 0.65),
            kw.get("nmda_gain", 1.20),  # strong branch-local NMDA for crisp dendritic plateaus!
            kw.get("sk_ca_sat", 0.0),   # SK-channel branch-local explaining-away (0 = off)
            kw.get("ast_beta", 0.0),    # LTM astrocyte adenosine release brake (0 = off)
            kw.get("ast_th_hz", 2.5),   # LTM population pre-onset target rate (Hz)
            dt / kw.get("ast_tau_ms", 1000.0),
            kw.get("tnf_eta", 0.0),     # LTM astrocyte TNF-a multiplicative synaptic scaling (0 = off)
            kw.get("tnf_target", 2.5),  # per-cell target pre-onset rate (Hz)
            kw.get("tnf_alpha", 0.02),  # ~50-word (~10s) EMA window per neuron
            kw.get("dser_gain", 0.0),   # LTM astrocyte D-serine NMDA LTP co-agonist gating (0 = off)
        ], dtype=np.float32)

        iprm_ltm = mx.array(np.array([W, b_steps, n_bins_w, 5, 15, 1 if do_learn else 0], dtype=np.int32))
        out_ltm = _LTM11_KERNEL(
            inputs=[
                self.lut, iprm_ltm, mx.array(fprm), self.ltm11_st, self.W_ltm11,
                self.conn_idx, self.ltm_ibg, mx.array(delayed_pre), mx.array(targets),
            ],
            grid=(self.ltm_tg, 1, 1), threadgroup=(self.ltm_tg, 1, 1),
            template=[("NE", self.n_ltm_e), ("NI", self.n_ltm_i), ("NPRE", self.n_pre), ("KMAX", K_BR_MAX)],
            output_shapes=[self.ltm11_st.shape, self.W_ltm11.shape, (W, self.n_ltm_e), (W, self.n_ltm_e), (W, self.n_ltm_e)],
            output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32, mx.float32],
        )
        self.ltm11_st, self.W_ltm11, pred_spk, teach_spk, n_plat = out_ltm
        mx.eval(self.ltm11_st, self.W_ltm11, pred_spk, teach_spk, n_plat)
        return dict(
            pred_spk=np.array(pred_spk, dtype=np.float32),
            teach_spk=np.array(teach_spk, dtype=np.float32),
            n_plateaus=np.array(n_plat, dtype=np.float32),
            stm_rates=stm_rates,
        )
