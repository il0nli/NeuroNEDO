"""Area 2 Outcome-Shaped Two-Phase Echo Spiking HH Cortex (Isolated Transfer from Parallel Arm).

ANNOTATION (Separate, Annotated, Reversible Module — v3 with Continuous dt=0.10 ms WB PV in L5_2):
  New standalone module transferring validated principles from ~/nedo-neuro-audit (Stages 79-80)
  faithfully into continuous dt = 0.10 ms Traub-Miles Hodgkin-Huxley + Wang-Buzsaki PV biophysics:
    1. Two-Pool Architecture: Area 2 owns its own PV-normalized L5_2 spiking output column (2,048
       staggered-rheobase Traub-Miles HH pyramidal cells + 64 Wang-Buzsaki PV HH interneurons
       interacting step-by-step at dt = 0.10 ms!). Global feedback GABA-A inhibition from L5_2 PV
       interneurons naturally silences weak wrong-word competitors while keeping winning assemblies
       below refractory saturation — producing razor-sharp, zero-softmax spike-rate probabilities!
    2. 100% Dale-Constrained (all synapses >= 0) Local Two-Phase Apical Echo (GeneRec / Larkum):
       - Every pathway uses non-negative direct excitatory synapses (E+, W+, Q+ >= 0) balanced by
         non-negative disynaptic inhibitory synapses (E-, W-, Q- >= 0).
       - Phase 1 (Pre-onset, 40 ms at dt=0.10 ms): L4_2 multi-timescale fading traces drive L2/3_2
         HH pyramidal cells (1,024 HH E) -> sparse discrete HH spikes h_pred -> drive L5_2
         staggered-rheobase HH + WB PV column -> discrete HH spikes r2 -> divisive PV linear p2.
       - Phase 2 (Target arrival, 40 ms at dt=0.10 ms, training only): L5_2 target burst S_obs[y]=1
         vs predicted spikes p2 echo back onto L2/3_2 apical dendrites through ZERO-INITIALIZED
         reciprocal feedback synapses (BQ+, BQ- >= 0; BW+, BW- >= 0) receiving identical local
         updates (ZERO weight copying!).
    3. Slow Plasticity Recovery (VLEAK) + Learned Story-Return Drive projected directly onto L5_2
       from Area 1 L2/3_1 persistent anterior story spikes!

Zero edits to existing modules; bit-exact deterministic; 100% causal single-pass online learning.
"""

import numpy as np
import mlx.core as mx

from .neurons import SYN_PARAMS, build_hh_lut, pyr_resting_state, pv_resting_state

H_L23 = 256      # 256 L2/3_2 feature groups x 4 twin HH pyramidal cells = 1,024 L2/3_2 HH neurons
N_TWIN_L23 = 4
V_L5 = 256       # 256 vocabulary word assemblies in L5_2
N_STAG_L5 = 8    # 8 staggered-rheobase HH cells/word = 2,048 L5_2 HH E + 64 WB PV HH interneurons!
NI_L5 = 64       # 64 Wang-Buzsaki fast-spiking PV HH interneurons providing global L5_2 lateral GABA-A!
D_FEAT = 64      # 64 E/I feature channels per word in L4_2
N_LAG = 4        # last 4 words directly
N_TR = 4         # 4 slow fading trace timescales (half-lives ~1, 3, 8, 27 words)
DU_IN = (N_LAG + N_TR) * D_FEAT  # 512 input channels
TG_ECHO = 256    # 1 threadgroup of 256 threads

# Packed flat parameter buffer offsets (keeps Metal kernel well under 31-buffer hardware limit!)
N_E = V_L5 * D_FEAT       # 16,384
N_W = H_L23 * DU_IN       # 131,072
N_Q = V_L5 * H_L23        # 65,536
N_C = H_L23               # 256
N_B = V_L5                # 256

OFF_EP  = 0
OFF_EM  = OFF_EP  + N_E
OFF_VE  = OFF_EM  + N_E
OFF_WP  = OFF_VE  + N_E
OFF_WM  = OFF_WP  + N_W
OFF_BWP = OFF_WM  + N_W
OFF_BWM = OFF_BWP + N_W
OFF_VW  = OFF_BWM + N_W
OFF_QP  = OFF_VW  + N_W
OFF_QM  = OFF_QP  + N_Q
OFF_BQP = OFF_QM  + N_Q
OFF_BQM = OFF_BQP + N_Q
OFF_VQ  = OFF_BQM + N_Q
OFF_CP  = OFF_VQ  + N_Q
OFF_CM  = OFF_CP  + N_C
OFF_VC  = OFF_CM  + N_C
OFF_BP  = OFF_VC  + N_C
OFF_BM  = OFF_BP  + N_B
OFF_VB  = OFF_BM  + N_B
N_PARAMS = OFF_VB + N_B   # 1,033,728 floats (~4.1 MB)


_ECHO_HEADER = """
constant float LUT_VMIN = -95.0f;
constant float LUT_INV_DV = 1023.0f / 150.0f;
constant int   LUT_N = 1024;
constant float PYR_GNA = 50.0f;
constant float PYR_GK  = 5.0f;
constant float PYR_GM  = 0.07f;
constant float PYR_GLS = 0.10f;
constant float PYR_ENA = 50.0f;
constant float PYR_EK  = -90.0f;
constant float PYR_EL  = -70.0f;
constant float E_GABA  = -75.0f;
constant float E_EXC   = 0.0f;
constant float PV_GNA  = 35.0f;
constant float PV_GK   = 9.0f;
constant float PV_GL   = 0.10f;
constant float PV_ENA  = 55.0f;
constant float PV_EK   = -90.0f;
constant float PV_EL   = -65.0f;
constant float SPK_TH  = 0.0f;

inline float dbl_e(float x) { return x * (2.0f - x); }

// Single dt=0.10 ms Traub-Miles / Pospischil RS HH midpoint step with somatic GABA-A conductance gG
inline bool hh_pyr_step_gaba(
    const device float4* lut4,
    thread float& Vs, thread float& m, thread float& h, thread float& n, thread float& pM,
    float I_net, float gG, float dt
) {
    const float dt_h = 0.5f * dt;
    float Vs0 = Vs, m0 = m, h0 = h, n0 = n, pM0 = pM;

    float pos0 = clamp((Vs0 - LUT_VMIN) * LUT_INV_DV, 0.0f, (float)(LUT_N - 1) - 1e-4f);
    int i0 = (int)pos0; float f0 = pos0 - (float)i0; int idx0 = i0 * 4;
    float4 u0 = mix(lut4[idx0],     lut4[idx0 + 4], f0);
    float4 u1 = mix(lut4[idx0 + 1], lut4[idx0 + 5], f0);
    float mp0 = m0 + (u0.x - m0) * u0.y;
    float hp0 = h0 + (u0.z - h0) * u0.w;
    float np0 = n0 + (u1.x - n0) * u1.y;
    float pp0 = pM0 + (u1.z - pM0) * u1.w;

    float gNa0 = PYR_GNA * mp0 * mp0 * mp0 * hp0;
    float gK0  = PYR_GK  * np0 * np0 * np0 * np0;
    float gM0  = PYR_GM  * pp0;
    float gtot0 = gNa0 + gK0 + gM0 + PYR_GLS + gG;
    float Vinf0 = (gNa0 * PYR_ENA + (gK0 + gM0) * PYR_EK + PYR_GLS * PYR_EL + gG * E_GABA + I_net) / gtot0;
    float Vs_mid = Vinf0 + (Vs0 - Vinf0) * metal::fast::exp(-dt_h * gtot0);

    float pos1 = clamp((Vs_mid - LUT_VMIN) * LUT_INV_DV, 0.0f, (float)(LUT_N - 1) - 1e-4f);
    int i1 = (int)pos1; float f1 = pos1 - (float)i1; int idx1 = i1 * 4;
    float4 w0 = mix(lut4[idx1],     lut4[idx1 + 4], f1);
    float4 w1 = mix(lut4[idx1 + 1], lut4[idx1 + 5], f1);
    float dm_h = dbl_e(w0.y), dh_h = dbl_e(w0.w), dn_h = dbl_e(w1.y), dp_h = dbl_e(w1.w);
    float m_mid = m0 + (w0.x - m0) * dm_h;
    float h_mid = h0 + (w0.z - h0) * dh_h;
    float n_mid = n0 + (w1.x - n0) * dn_h;
    float p_mid = pM0 + (w1.z - pM0) * dp_h;
    m  = m0 + (w0.x - m0) * dbl_e(dm_h);
    h  = h0 + (w0.z - h0) * dbl_e(dh_h);
    n  = n0 + (w1.x - n0) * dbl_e(dn_h);
    pM = pM0 + (w1.z - pM0) * dbl_e(dp_h);

    float gNa1 = PYR_GNA * m_mid * m_mid * m_mid * h_mid;
    float gK1  = PYR_GK  * n_mid * n_mid * n_mid * n_mid;
    float gM1  = PYR_GM  * p_mid;
    float gtot1 = gNa1 + gK1 + gM1 + PYR_GLS + gG;
    float Vinf1 = (gNa1 * PYR_ENA + (gK1 + gM1) * PYR_EK + PYR_GLS * PYR_EL + gG * E_GABA + I_net) / gtot1;
    Vs = Vinf1 + (Vs0 - Vinf1) * metal::fast::exp(-dt * gtot1);

    return (Vs0 < SPK_TH && Vs >= SPK_TH);
}

// Single dt=0.10 ms Wang-Buzsaki (1996) fast-spiking PV HH midpoint step (uses lut4 entries [2],[3]!)
inline bool hh_pv_step(
    const device float4* lut4,
    thread float& V, thread float& h, thread float& n,
    float I_bg, float gA, float dt
) {
    const float dt_h = 0.5f * dt;
    float V0 = V, h0 = h, n0 = n;

    float pos0 = clamp((V0 - LUT_VMIN) * LUT_INV_DV, 0.0f, (float)(LUT_N - 1) - 1e-4f);
    int i0 = (int)pos0; float f0 = pos0 - (float)i0; int idx0 = i0 * 4;
    float4 p0 = mix(lut4[idx0 + 2], lut4[idx0 + 6], f0);
    float4 p1 = mix(lut4[idx0 + 3], lut4[idx0 + 7], f0);
    float hp0 = h0 + (p0.y - h0) * p0.z;
    float np0 = n0 + (p0.w - n0) * p1.x;
    float gNa0 = PV_GNA * p0.x * p0.x * p0.x * hp0;
    float gK0  = PV_GK * np0 * np0 * np0 * np0;
    float gtot0 = gNa0 + gK0 + PV_GL + gA;
    float Vinf0 = (gNa0 * PV_ENA + gK0 * PV_EK + PV_GL * PV_EL + gA * E_EXC + I_bg) / gtot0;
    float V_mid = Vinf0 + (V0 - Vinf0) * metal::fast::exp(-dt_h * gtot0);

    float pos1 = clamp((V_mid - LUT_VMIN) * LUT_INV_DV, 0.0f, (float)(LUT_N - 1) - 1e-4f);
    int i1 = (int)pos1; float f1 = pos1 - (float)i1; int idx1 = i1 * 4;
    float4 q0 = mix(lut4[idx1 + 2], lut4[idx1 + 6], f1);
    float4 q1 = mix(lut4[idx1 + 3], lut4[idx1 + 7], f1);
    float dh_h = dbl_e(q0.z), dn_h = dbl_e(q1.x);
    float h_mid = h0 + (q0.y - h0) * dh_h;
    float n_mid = n0 + (q0.w - n0) * dn_h;
    h = h0 + (q0.y - h0) * dbl_e(dh_h);
    n = n0 + (q0.w - n0) * dbl_e(dn_h);
    float gNa1 = PV_GNA * q0.x * q0.x * q0.x * h_mid;
    float gK1  = PV_GK * n_mid * n_mid * n_mid * n_mid;
    float gtot1 = gNa1 + gK1 + PV_GL + gA;
    float Vinf1 = (gNa1 * PV_ENA + gK1 * PV_EK + PV_GL * PV_EL + gA * E_EXC + I_bg) / gtot1;
    V = Vinf1 + (V0 - Vinf1) * metal::fast::exp(-dt * gtot1);

    return (V0 < SPK_TH && V >= SPK_TH);
}

inline int hh_pyr_run_window(
    const device float4* lut4,
    thread float& Vs, thread float& m, thread float& h, thread float& n, thread float& pM,
    float I_net, float dt, int n_steps
) {
    int spk = 0;
    for (int k = 0; k < n_steps; k++) {
        if (hh_pyr_step_gaba(lut4, Vs, m, h, n, pM, I_net, 0.0f, dt)) spk++;
    }
    return spk;
}
"""


_AREA2_ECHO_HH_SOURCE = """
    // Single-Threadgroup (TG = 256) Fused Continuous dt = 0.10 ms Area 2 Echo HH + L5_2 WB PV Kernel
    const uint tid = thread_position_in_threadgroup.x;
    const device float4* lut4 = (const device float4*)lut;

    const int n_words   = iprm[0];
    const int n_steps   = iprm[1];  // e.g. 400 steps = 40 ms at dt=0.10 ms per phase
    const int do_learn  = iprm[2];
    const int use_story = iprm[3];

    const float dt       = fprm[0];
    const float lr_q     = fprm[1];
    const float lr_w     = fprm[2];
    const float lr_e     = fprm[3];
    const float rec_f    = fprm[4];
    const float echo_sc  = fprm[5];
    const float eps_pv   = fprm[6];
    const float l23_gain = fprm[7];
    const float l23_i0   = fprm[8];
    const float l23_rmax = fprm[9];
    const float l5_gain  = fprm[10];
    const float l5_irheo = fprm[11];
    const float l5_span  = fprm[12];
    const float st_gain  = fprm[13];
    const float al0 = fprm[14], al1 = fprm[15], al2 = fprm[16], al3 = fprm[17];
    const float dA_pv    = fprm[18];  // exp(-dt / tau_AMPA)
    const float dG_pv    = fprm[19];  // exp(-dt / tau_GABA)
    const float w_ei_l5  = fprm[20];  // E -> PV excitation in L5_2
    const float w_ie_l5  = fprm[21];  // PV -> E global lateral GABA-A inhibition in L5_2!

    const int N_E = V_L5 * D_FEAT;
    const int N_W = H_L23 * DU_IN;
    const int N_Q = V_L5 * H_L23;
    const int OFF_EP  = 0;
    const int OFF_EM  = OFF_EP  + N_E;
    const int OFF_VE  = OFF_EM  + N_E;
    const int OFF_WP  = OFF_VE  + N_E;
    const int OFF_WM  = OFF_WP  + N_W;
    const int OFF_BWP = OFF_WM  + N_W;
    const int OFF_BWM = OFF_BWP + N_W;
    const int OFF_VW  = OFF_BWM + N_W;
    const int OFF_QP  = OFF_VW  + N_W;
    const int OFF_QM  = OFF_QP  + N_Q;
    const int OFF_BQP = OFF_QM  + N_Q;
    const int OFF_BQM = OFF_BQP + N_Q;
    const int OFF_VQ  = OFF_BQM + N_Q;
    const int OFF_CP  = OFF_VQ  + N_Q;
    const int OFF_CM  = OFF_CP  + H_L23;
    const int OFF_VC  = OFF_CM  + H_L23;
    const int OFF_BP  = OFF_VC  + H_L23;
    const int OFF_BM  = OFF_BP  + V_L5;
    const int OFF_VB  = OFF_BM  + V_L5;
    const int N_TOT_P = OFF_VB  + V_L5;

    if (do_learn == 1) {
        for (int s = (int)tid; s < N_TOT_P; s += TG_ECHO) {
            prm_out[s] = prm_in[s];
        }
    }

    // Threadgroup fast SRAM scratchpads + race-free 4-slot ring buffers for L5_2 E/PV spike exchange!
    threadgroup float tg_u[DU_IN];
    threadgroup float tg_h[H_L23];
    threadgroup float tg_dh[H_L23];
    threadgroup float tg_p2[V_L5];
    threadgroup float tg_p2_act[V_L5];
    threadgroup float tg_gu[DU_IN];
    threadgroup float tg_red[TG_ECHO];
    threadgroup int   tg_ctx[N_LAG];
    threadgroup float tg_trp[N_TR * D_FEAT];
    threadgroup float tg_trm[N_TR * D_FEAT];
    threadgroup atomic_int nE_l5[4];
    threadgroup atomic_int nI_l5[4];

    if (tid < (uint)N_LAG) tg_ctx[tid] = ctx_in[tid];
    tg_trp[tid] = tr_in[tid];
    tg_trm[tid] = tr_in[N_TR * D_FEAT + tid];
    if (tid == 0u) {
        for (int s = 0; s < 4; s++) {
            atomic_store_explicit(&nE_l5[s], 0, memory_order_relaxed);
            atomic_store_explicit(&nI_l5[s], 0, memory_order_relaxed);
        }
    }

    const float Vs_rest  = rest_hh[0];
    const float m_rest   = rest_hh[1];
    const float h_rest   = rest_hh[2];
    const float n_rest   = rest_hh[3];
    const float pM_rest  = rest_hh[4];
    const float Vpv_rest = rest_hh[5];
    const float hpv_rest = rest_hh[6];
    const float npv_rest = rest_hh[7];

    float my_cp = prm_in[OFF_CP + tid], my_cm = prm_in[OFF_CM + tid], my_vc = prm_in[OFF_VC + tid];
    float my_bp = prm_in[OFF_BP + tid], my_bm = prm_in[OFF_BM + tid], my_vb = prm_in[OFF_VB + tid];

    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

    const float als[4] = {al0, al1, al2, al3};
    const int j_row_w = (int)tid * DU_IN;
    const int v_row_q = (int)tid * H_L23;
    const bool is_pv = (tid < (uint)NI_L5);
    // Gentle PV threshold spread across the 64 WB PV interneurons for smooth graded divisive inhibition!
    const float pv_ibg = is_pv ? (0.10f + 0.08f * ((float)tid / (float)NI_L5)) : 0.0f;

    for (int w = 0; w < n_words; w++) {
        int w1 = prev1_ids[w];
        int w0 = cur_ids[w];

        // 1. Causal L4_2 lag buffer + 4 slow NMDA traces (cleared on <eos> == 1)
        if (tid == 0u) {
            if (w1 == 1) {
                for (int k = 0; k < N_LAG; k++) tg_ctx[k] = -1;
            } else {
                for (int k = N_LAG - 1; k > 0; k--) tg_ctx[k] = tg_ctx[k - 1];
                tg_ctx[0] = w1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (w1 == 1) {
            tg_trp[tid] = 0.0f;
            tg_trm[tid] = 0.0f;
        } else if (w1 > 1) {
            int ti = (int)tid / D_FEAT;
            int di = (int)tid - ti * D_FEAT;
            float al = als[ti];
            int eidx = w1 * D_FEAT + di;
            float ep_w = (do_learn == 1) ? prm_out[OFF_EP + eidx] : prm_in[OFF_EP + eidx];
            float em_w = (do_learn == 1) ? prm_out[OFF_EM + eidx] : prm_in[OFF_EM + eidx];
            tg_trp[tid] = (1.0f - al) * tg_trp[tid] + al * ep_w;
            tg_trm[tid] = (1.0f - al) * tg_trm[tid] + al * em_w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            int k0 = (int)tid / D_FEAT;
            int d0 = (int)tid - k0 * D_FEAT;
            int wk = tg_ctx[k0];
            if (wk > 1) {
                int eidx = wk * D_FEAT + d0;
                float ep_k = (do_learn == 1) ? prm_out[OFF_EP + eidx] : prm_in[OFF_EP + eidx];
                float em_k = (do_learn == 1) ? prm_out[OFF_EM + eidx] : prm_in[OFF_EM + eidx];
                tg_u[tid] = ep_k - em_k;
            } else {
                tg_u[tid] = 0.0f;
            }
            tg_u[N_LAG * D_FEAT + tid] = tg_trp[tid] - tg_trm[tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // === 2. PHASE 1: L2/3_2 CONTINUOUS dt=0.10 ms HH PYRAMIDAL NEURONS ===
        float a_h = my_cp - my_cm;
        if (do_learn == 1) {
            for (int i = 0; i < DU_IN; i++) {
                a_h += (prm_out[OFF_WP + j_row_w + i] - prm_out[OFF_WM + j_row_w + i]) * tg_u[i];
            }
        } else {
            for (int i = 0; i < DU_IN; i++) {
                a_h += (prm_in[OFF_WP + j_row_w + i] - prm_in[OFF_WM + j_row_w + i]) * tg_u[i];
            }
        }

        int spk_l23 = 0;
        for (int tw = 0; tw < N_TWIN_L23; tw++) {
            float Vs = Vs_rest, m = m_rest, h = h_rest, n = n_rest, pM = pM_rest;
            float I_tw = l23_i0 + ((float)tw - 1.5f) * 0.55f + l23_gain * a_h;
            if (I_tw > 1.3f) {
                spk_l23 += hh_pyr_run_window(lut4, Vs, m, h, n, pM, I_tw, dt, n_steps);
            }
        }
        float h_rate = clamp((float)spk_l23 / l23_rmax, 0.0f, 1.25f);
        tg_h[tid] = h_rate;
        out_l23_rates[w * H_L23 + (int)tid] = (float)spk_l23 * (1000.0f / ((float)N_TWIN_L23 * (float)n_steps * dt));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // === 3. PHASE 1: L5_2 STAGGERED-RHEOBASE HH + REAL CONTINUOUS dt=0.10 ms WB PV LATERAL INHIBITION! ===
        float z_v = my_bp - my_bm;
        if (do_learn == 1) {
            for (int j = 0; j < H_L23; j++) {
                float hj = tg_h[j];
                if (hj > 1e-5f) z_v += (prm_out[OFF_QP + v_row_q + j] - prm_out[OFF_QM + v_row_q + j]) * hj;
            }
        } else {
            for (int j = 0; j < H_L23; j++) {
                float hj = tg_h[j];
                if (hj > 1e-5f) z_v += (prm_in[OFF_QP + v_row_q + j] - prm_in[OFF_QM + v_row_q + j]) * hj;
            }
        }
        if (use_story == 1 && tid >= 2u) {
            z_v += st_gain * story_drive[w * V_L5 + (int)tid];
        }

        // Synchronized step-by-step dt=0.10 ms integration of 2,048 L5_2 HH E cells + 64 WB PV HH interneurons!
        float I_sig = (tid > 0u) ? (l5_gain * z_v) : -10.0f;
        float e_Vs[N_STAG_L5], e_m[N_STAG_L5], e_h[N_STAG_L5], e_n[N_STAG_L5], e_pM[N_STAG_L5], e_I[N_STAG_L5];
        int n_act_e = 0;
        for (int stg = 0; stg < N_STAG_L5; stg++) {
            float u_s = (float)stg / (float)(N_STAG_L5 - 1);
            float th_off = 0.25f + l5_span * u_s * u_s;
            float ic = l5_irheo - th_off + I_sig;
            e_I[stg] = ic;
            if (ic > 1.3f) {
                e_Vs[stg] = Vs_rest; e_m[stg] = m_rest; e_h[stg] = h_rest; e_n[stg] = n_rest; e_pM[stg] = pM_rest;
                n_act_e = stg + 1;
            }
        }
        float gG_e = 0.0f;
        float pv_V = Vpv_rest, pv_h = hpv_rest, pv_n = npv_rest, pv_gA = 0.0f;
        int spk_l5 = 0;

        if (tid == 0u) {
            for (int s = 0; s < 4; s++) {
                atomic_store_explicit(&nE_l5[s], 0, memory_order_relaxed);
                atomic_store_explicit(&nI_l5[s], 0, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int k = 0; k < n_steps; k++) {
            int cur = k & 3;
            int clr = (k + 2) & 3;
            if (tid == 0u) {
                atomic_store_explicit(&nE_l5[clr], 0, memory_order_relaxed);
                atomic_store_explicit(&nI_l5[clr], 0, memory_order_relaxed);
            }
            gG_e *= dG_pv;
            int step_e_spk = 0;
            for (int stg = 0; stg < n_act_e; stg++) {
                if (hh_pyr_step_gaba(lut4, e_Vs[stg], e_m[stg], e_h[stg], e_n[stg], e_pM[stg], e_I[stg], gG_e, dt)) {
                    step_e_spk++;
                }
            }
            if (step_e_spk > 0) {
                spk_l5 += step_e_spk;
                atomic_fetch_add_explicit(&nE_l5[cur], step_e_spk, memory_order_relaxed);
            }
            if (is_pv) {
                pv_gA *= dA_pv;
                if (hh_pv_step(lut4, pv_V, pv_h, pv_n, pv_ibg, pv_gA, dt)) {
                    atomic_fetch_add_explicit(&nI_l5[cur], 1, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            int nEs = atomic_load_explicit(&nE_l5[cur], memory_order_relaxed);
            int nIs = atomic_load_explicit(&nI_l5[cur], memory_order_relaxed);
            if (nIs > 0) gG_e += (float)nIs * w_ie_l5;
            if (is_pv && nEs > 0) pv_gA += (float)nEs * w_ei_l5;
        }

        float r_v = (tid > 0u) ? (float)spk_l5 : 0.0f;
        out_l5_spk[w * V_L5 + (int)tid] = r_v;

        // Divisive PV linear normalization across L5_2 pool (ZERO softmax!)
        tg_red[tid] = (tid > 0u) ? (r_v + eps_pv) : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = 128u; stride > 0u; stride >>= 1u) {
            if (tid < stride) tg_red[tid] += tg_red[tid + stride];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float z_sum = max(tg_red[0], 1e-6f);
        float p2_v = (tid > 0u) ? ((r_v + eps_pv) / z_sum) : 0.0f;
        tg_p2[tid] = p2_v;
        tg_p2_act[tid] = (r_v > 0.0f) ? p2_v : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // === 4. PHASE 2 (ONSET TARGET y = w0): LOCAL TWO-PHASE APICAL ECHO PLASTICITY ===
        if (do_learn == 1 && w0 > 0) {
            float e_v = 0.0f;
            if ((int)tid == w0) {
                // Local Ca2+/refractory plasticity ceiling: a cell already firing near its refractory
                // ceiling (R_ceil = 96 spk) stops potentiating Q+, preventing refractory jamming!
                float ceil_gate = clamp(1.0f - r_v / 96.0f, 0.0f, 1.0f);
                e_v = (1.0f - p2_v) * ceil_gate;
            } else if (tid > 0u && r_v > 0.0f) {
                e_v = -p2_v;
            }

            // Phase-1 (predicted) & Phase-2 (target burst) apical echo via ZERO-START BQp, BQm >= 0!
            float a_p1 = 0.0f;
            for (int v = 1; v < V_L5; v++) {
                float pv = tg_p2_act[v];
                if (pv > 1e-6f) {
                    int idx_vq = v * H_L23 + (int)tid;
                    a_p1 += pv * (prm_out[OFF_BQP + idx_vq] - prm_out[OFF_BQM + idx_vq]);
                }
            }
            int idx_y = w0 * H_L23 + (int)tid;
            float a_p2 = prm_out[OFF_BQP + idx_y] - prm_out[OFF_BQM + idx_y];

            int spk_p1 = 0, spk_p2 = 0;
            for (int tw = 0; tw < N_TWIN_L23; tw++) {
                float tw_off = ((float)tw - 1.5f) * 0.55f;
                float I1 = l23_i0 + tw_off + l23_gain * (a_h + echo_sc * a_p1);
                if (I1 > 1.3f) {
                    float Vs = Vs_rest, m = m_rest, h = h_rest, n = n_rest, pM = pM_rest;
                    spk_p1 += hh_pyr_run_window(lut4, Vs, m, h, n, pM, I1, dt, n_steps);
                }
                float I2 = l23_i0 + tw_off + l23_gain * (a_h + echo_sc * a_p2);
                if (I2 > 1.3f) {
                    float Vs = Vs_rest, m = m_rest, h = h_rest, n = n_rest, pM = pM_rest;
                    spk_p2 += hh_pyr_run_window(lut4, Vs, m, h, n, pM, I2, dt, n_steps);
                }
            }
            float dh_j = ((float)(spk_p2 - spk_p1) / l23_rmax) / max(echo_sc, 1e-4f);
            tg_dh[tid] = dh_j;
            threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

            // (a) Update Q+/Q- and ZERO-START BQ+/BQ- (identical local updates, Dale >= 0, zero copying!)
            if (tid > 0u && metal::fabs(e_v) > 1e-7f) {
                for (int j = 0; j < H_L23; j++) {
                    float hj = tg_h[j];
                    if (hj > 1e-6f) {
                        int idx = v_row_q + j;
                        float gq = e_v * hj;
                        float vq = prm_out[OFF_VQ + idx] * rec_f + gq * gq;
                        prm_out[OFF_VQ + idx] = vq;
                        float dq = lr_q * gq / (metal::sqrt(vq) + 2e-4f);
                        float qp = prm_out[OFF_QP + idx] + max(0.0f, dq);
                        float qm = prm_out[OFF_QM + idx] + max(0.0f, -dq);
                        float mn = min(qp, qm);
                        prm_out[OFF_QP + idx] = min(0.75f, qp - mn);
                        prm_out[OFF_QM + idx] = min(0.75f, qm - mn);
                        float bqp = prm_out[OFF_BQP + idx] + max(0.0f, dq);
                        float bqm = prm_out[OFF_BQM + idx] + max(0.0f, -dq);
                        float bmn = min(bqp, bqm);
                        prm_out[OFF_BQP + idx] = min(0.75f, bqp - bmn);
                        prm_out[OFF_BQM + idx] = min(0.75f, bqm - bmn);
                    }
                }
                my_vb = my_vb * rec_f + e_v * e_v;
                float db = lr_q * e_v / (metal::sqrt(my_vb) + 2e-4f);
                my_bp += max(0.0f, db); my_bm += max(0.0f, -db);
                float bmn = min(my_bp, my_bm); my_bp -= bmn; my_bm -= bmn;
            }

            // (b) Echo onto L4_2 via ZERO-START BWp, BWm >= 0 (2 inputs per thread)
            for (int pass = 0; pass < 2; pass++) {
                int i_u = pass * 256 + (int)tid;
                float acc = 0.0f;
                for (int j = 0; j < H_L23; j++) {
                    float dj = tg_dh[j];
                    if (metal::fabs(dj) > 1e-6f) {
                        int idx = j * DU_IN + i_u;
                        acc += dj * (prm_out[OFF_BWP + idx] - prm_out[OFF_BWM + idx]);
                    }
                }
                tg_gu[i_u] = acc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // (c) Update W+/W- and ZERO-START BW+/BW- (identical local updates, ZERO initial weight copying!)
            if (metal::fabs(dh_j) > 1e-6f) {
                for (int i = 0; i < DU_IN; i++) {
                    float ui = tg_u[i];
                    if (metal::fabs(ui) > 1e-6f) {
                        int idx = j_row_w + i;
                        float gw = dh_j * ui;
                        float vw = prm_out[OFF_VW + idx] * rec_f + gw * gw;
                        prm_out[OFF_VW + idx] = vw;
                        float dw = lr_w * gw / (metal::sqrt(vw) + 2e-4f);
                        float wp = prm_out[OFF_WP + idx] + max(0.0f, dw);
                        float wm = prm_out[OFF_WM + idx] + max(0.0f, -dw);
                        float mn = min(wp, wm);
                        prm_out[OFF_WP + idx] = wp - mn;
                        prm_out[OFF_WM + idx] = wm - mn;
                        float bwp = prm_out[OFF_BWP + idx] + max(0.0f, dw);
                        float bwm = prm_out[OFF_BWM + idx] + max(0.0f, -dw);
                        float bmn = min(bwp, bwm);
                        prm_out[OFF_BWP + idx] = bwp - bmn;
                        prm_out[OFF_BWM + idx] = bwm - bmn;
                    }
                }
                my_vc = my_vc * rec_f + dh_j * dh_j;
                float dc = lr_w * dh_j / (metal::sqrt(my_vc) + 2e-4f);
                my_cp += max(0.0f, dc); my_cm += max(0.0f, -dc);
                float cmn = min(my_cp, my_cm); my_cp -= cmn; my_cm -= cmn;
            }

            // (d) Update L4_2 word features Ep, Em >= 0 for the 4 active lag words
            if (tid < (uint)D_FEAT) {
                for (int k = 0; k < N_LAG; k++) {
                    int wk = tg_ctx[k];
                    if (wk > 1) {
                        int idx = wk * D_FEAT + (int)tid;
                        float ge = tg_gu[k * D_FEAT + (int)tid];
                        if (metal::fabs(ge) > 1e-7f) {
                            float ve = prm_out[OFF_VE + idx] * rec_f + ge * ge;
                            prm_out[OFF_VE + idx] = ve;
                            float de = lr_e * ge / (metal::sqrt(ve) + 2e-4f);
                            float ep = prm_out[OFF_EP + idx] + max(0.0f, de);
                            float em = prm_out[OFF_EM + idx] + max(0.0f, -de);
                            float mn = min(ep, em);
                            prm_out[OFF_EP + idx] = ep - mn;
                            prm_out[OFF_EM + idx] = em - mn;
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        }
    }

    if (tid < (uint)N_LAG) ctx_out[tid] = tg_ctx[tid];
    tr_out[tid] = tg_trp[tid];
    tr_out[N_TR * D_FEAT + tid] = tg_trm[tid];
    if (do_learn == 1) {
        prm_out[OFF_CP + tid] = my_cp; prm_out[OFF_CM + tid] = my_cm; prm_out[OFF_VC + tid] = my_vc;
        prm_out[OFF_BP + tid] = my_bp; prm_out[OFF_BM + tid] = my_bm; prm_out[OFF_VB + tid] = my_vb;
    }
    threadgroup_barrier(mem_flags::mem_device);
"""

_AREA2_ECHO_HH_KERNEL = mx.fast.metal_kernel(
    name="hh_area2_echo_twopool_pv_v3",
    input_names=[
        "lut", "iprm", "fprm", "rest_hh",
        "ctx_in", "tr_in", "prm_in",
        "cur_ids", "prev1_ids", "story_drive",
    ],
    output_names=[
        "ctx_out", "tr_out", "prm_out",
        "out_l23_rates", "out_l5_spk",
    ],
    source=_AREA2_ECHO_HH_SOURCE,
    header=_ECHO_HEADER,
)


class Area2EchoHHCortex:
    """Continuous dt = 0.10 ms Traub-Miles HH Two-Phase Echo Area 2 + WB PV L5_2 Pool.

    Populations (3,136 continuous dt=0.10 ms HH/PV neurons):
      - L2/3_2: 256 feature groups x 4 twin HH cells = 1,024 HH pyramidal neurons
      - L5_2:   256 word assemblies x 8 staggered-rheobase HH cells = 2,048 HH pyramidal neurons
                + 64 Wang-Buzsaki fast-spiking PV HH interneurons (step-by-step global GABA-A!)
    """

    def __init__(self, vocab_size: int = 256, dt: float = 0.10, seed: int = 32):
        assert vocab_size == V_L5
        self.vocab_size = vocab_size
        self.dt = float(dt)
        self.seed = int(seed)
        self.lut = mx.array(build_hh_lut(dt))
        Vs0, _, m0, h0, n0, pM0 = pyr_resting_state()
        Vpv0, hpv0, npv0 = pv_resting_state()
        self.rest_hh = mx.array(np.array([Vs0, m0, h0, n0, pM0, Vpv0, hpv0, npv0], dtype=np.float32))
        self.reset_state(reset_weights=True)

    def reset_state(self, reset_weights: bool = False):
        self.ctx = mx.array(np.full(N_LAG, -1, dtype=np.int32))
        self.tr = mx.zeros((2 * N_TR * D_FEAT,), dtype=mx.float32)
        if reset_weights:
            rng = np.random.default_rng(self.seed)
            p = np.zeros(N_PARAMS, dtype=np.float32)
            Ep0 = rng.uniform(0.0, 0.12, size=(V_L5, D_FEAT)).astype(np.float32)
            Em0 = rng.uniform(0.0, 0.12, size=(V_L5, D_FEAT)).astype(np.float32)
            Ep0[:2] = 0.0; Em0[:2] = 0.0
            sc_w = float(1.0 / np.sqrt(DU_IN))
            Wp0 = rng.uniform(0.0, 1.5 * sc_w, size=(H_L23, DU_IN)).astype(np.float32)
            Wm0 = rng.uniform(0.0, 1.5 * sc_w, size=(H_L23, DU_IN)).astype(np.float32)

            p[OFF_EP : OFF_EP + N_E] = Ep0.reshape(-1)
            p[OFF_EM : OFF_EM + N_E] = Em0.reshape(-1)
            p[OFF_VE : OFF_VE + N_E] = 1e-4
            p[OFF_WP : OFF_WP + N_W] = Wp0.reshape(-1)
            p[OFF_WM : OFF_WM + N_W] = Wm0.reshape(-1)
            p[OFF_VW : OFF_VW + N_W] = 1e-4
            p[OFF_VQ : OFF_VQ + N_Q] = 1e-4
            p[OFF_VC : OFF_VC + N_C] = 1e-4
            p[OFF_BP : OFF_BP + N_B] = 0.35
            p[OFF_VB : OFF_VB + N_B] = 1e-4
            self.prm = mx.array(p)
            mx.eval(self.ctx, self.tr, self.prm)
        else:
            mx.eval(self.ctx, self.tr)

    def get_views(self) -> dict[str, np.ndarray]:
        p = np.array(self.prm, dtype=np.float32)
        return dict(
            Ep=p[OFF_EP : OFF_EP + N_E].reshape(V_L5, D_FEAT),
            Em=p[OFF_EM : OFF_EM + N_E].reshape(V_L5, D_FEAT),
            Wp=p[OFF_WP : OFF_WP + N_W].reshape(H_L23, DU_IN),
            Wm=p[OFF_WM : OFF_WM + N_W].reshape(H_L23, DU_IN),
            BWp=p[OFF_BWP : OFF_BWP + N_W].reshape(H_L23, DU_IN),
            BWm=p[OFF_BWM : OFF_BWM + N_W].reshape(H_L23, DU_IN),
            Qp=p[OFF_QP : OFF_QP + N_Q].reshape(V_L5, H_L23),
            Qm=p[OFF_QM : OFF_QM + N_Q].reshape(V_L5, H_L23),
            BQp=p[OFF_BQP : OFF_BQP + N_Q].reshape(V_L5, H_L23),
            BQm=p[OFF_BQM : OFF_BQM + N_Q].reshape(V_L5, H_L23),
        )

    def run_chunk(
        self,
        word_ids: np.ndarray,
        pw1: np.ndarray,
        story_drive: np.ndarray | None = None,
        do_learn: bool = False,
        n_steps: int = 400,
        lr_q: float = 0.025,
        lr_w: float = 0.025,
        lr_e: float = 0.025,
        vleak: float = 50000.0,
        echo_sc: float = 0.45,
        eps_pv: float = 0.06,
        l23_gain: float = 5.0,
        l23_i0: float = 5.2,
        l23_rmax: float = 38.0,
        l5_gain: float = 4.2,
        l5_irheo: float = 1.85,
        l5_span: float = 11.0,
        st_gain: float = 1.0,
        w_ei_l5: float = 0.006,
        w_ie_l5: float = 0.007,
    ) -> dict[str, np.ndarray]:
        W = len(word_ids)
        use_st = 1 if (story_drive is not None) else 0
        st_mx = mx.array(story_drive.astype(np.float32).reshape(-1)) if use_st else mx.zeros((1,), dtype=mx.float32)
        iprm = np.array([W, n_steps, 1 if do_learn else 0, use_st], dtype=np.int32)
        fprm = np.array([
            self.dt, lr_q, lr_w, lr_e, 1.0 - 1.0 / vleak, echo_sc, eps_pv,
            l23_gain, l23_i0, l23_rmax, l5_gain, l5_irheo, l5_span, st_gain,
            0.50, 0.22, 0.08, 0.025,
            np.exp(-self.dt / SYN_PARAMS.tau_AMPA),
            np.exp(-self.dt / 8.0),
            w_ei_l5, w_ie_l5,
        ], dtype=np.float32)

        prm_out_sh = self.prm.shape if do_learn else (1,)
        ctx_new, tr_new, prm_new, out_l23, out_l5 = _AREA2_ECHO_HH_KERNEL(
            inputs=[
                self.lut, mx.array(iprm), mx.array(fprm), self.rest_hh,
                self.ctx, self.tr, self.prm,
                mx.array(word_ids.astype(np.int32)), mx.array(pw1.astype(np.int32)), st_mx,
            ],
            grid=(TG_ECHO, 1, 1),
            threadgroup=(TG_ECHO, 1, 1),
            template=[
                ("H_L23", H_L23), ("N_TWIN_L23", N_TWIN_L23), ("V_L5", V_L5),
                ("N_STAG_L5", N_STAG_L5), ("NI_L5", NI_L5), ("D_FEAT", D_FEAT),
                ("N_LAG", N_LAG), ("N_TR", N_TR), ("DU_IN", DU_IN), ("TG_ECHO", TG_ECHO),
            ],
            output_shapes=[self.ctx.shape, self.tr.shape, prm_out_sh, (W, H_L23), (W, V_L5)],
            output_dtypes=[mx.int32, mx.float32, mx.float32, mx.float32, mx.float32],
        )
        self.ctx, self.tr = ctx_new, tr_new
        if do_learn:
            self.prm = prm_new
            mx.eval(self.ctx, self.tr, self.prm, out_l23, out_l5)
        else:
            mx.eval(self.ctx, self.tr, out_l23, out_l5)
        return dict(
            l23_rates=np.array(out_l23, dtype=np.float32),
            l5_spk=np.array(out_l5, dtype=np.float32),
        )


def _self_test():
    import time
    print("Running Area2EchoHHCortex v3 (continuous dt=0.10 ms HH + L5_2 WB PV) self-test...")

    # 1. Verify WB PV winner-take-most suppression (1 strong word z=3.0 vs 80 weak words z=0.5!)
    p_pv = Area2EchoHHCortex(vocab_size=256, dt=0.10, seed=32)
    p_arr = np.zeros(N_PARAMS, dtype=np.float32)
    p_arr[OFF_BP + 2] = 3.0
    p_arr[OFF_BP + 3 : OFF_BP + 6] = 1.5
    p_arr[OFF_BP + 6 : OFF_BP + 86] = 0.5
    p_pv.prm = mx.array(p_arr); mx.eval(p_pv.prm)
    op = p_pv.run_chunk(np.array([2], dtype=np.int32), np.array([2], dtype=np.int32), do_learn=False)
    r = op["l5_spk"][0]
    p_win = r[2] / max(r.sum(), 1e-6)
    print(f"  WB PV Lateral Inhibition Test: winner(z=3.0)={r[2]:.0f} spk, mid(z=1.5)={r[3:6].mean():.1f} spk, weak(80x z=0.5)={r[6:86].mean():.2f} spk (active={(r[6:86]>0).sum()}/80) -> p_win={p_win:.3f}")

    # 2. Speed + Zero-copy + Dale + Bit-exact Determinism
    rng = np.random.default_rng(7)
    W = 256
    wids = rng.integers(2, 50, size=W, dtype=np.int32)
    wids[100] = 1
    pw1 = np.roll(wids, 1); pw1[0] = 1

    a = Area2EchoHHCortex(vocab_size=256, dt=0.10, seed=32)
    t0 = time.perf_counter()
    o1 = a.run_chunk(wids, pw1, do_learn=True)
    dt_tr = time.perf_counter() - t0
    t1 = time.perf_counter()
    _ = a.run_chunk(wids, pw1, do_learn=False)
    dt_ev = time.perf_counter() - t1

    v = a.get_views()
    dq = float(np.max(np.abs(v["Qp"] - v["BQp"]))) + float(np.max(np.abs(v["Qm"] - v["BQm"])))
    mn = min(float(x.min()) for x in v.values())
    print(f"  Train speed: {W/dt_tr:.0f} w/s | Eval speed: {W/dt_ev:.0f} w/s")
    print(f"  L2/3_2={o1['l23_rates'].mean():.1f} Hz | L5_2 active={(o1['l5_spk']>0).sum(axis=1).mean():.1f}/255 maxSpk={o1['l5_spk'].max():.1f}")
    print(f"  Zero-copy max|Q-BQ|={dq:.1e} | Dale min(all)={mn:.4f}")
    assert dq == 0.0 and mn >= 0.0

    b = Area2EchoHHCortex(vocab_size=256, dt=0.10, seed=32)
    o2 = b.run_chunk(wids, pw1, do_learn=True)
    diff = max(float(np.max(np.abs(o1["l5_spk"] - o2["l5_spk"]))), float(np.max(np.abs(np.array(a.prm) - np.array(b.prm)))))
    print(f"  Determinism max abs diff: {diff:.8f}")
    assert diff == 0.0
    print("  ALL CHECKS PASSED!")


if __name__ == "__main__":
    _self_test()
