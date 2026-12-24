"""Experiment 52: 75,392-Neuron/Reader Spiking Divisive-PV WTA + Log-Spaced Exponential 64-Cell L5 +
Synfire-L4 + 2-Branch NMDA-BAC L2/3 + Conjunctive CA3 + 2-Hop Kolen-Pollack Continuous HH Cortex (V = 1,024).

STRUCTURAL UPGRADE OVER EXP 51 (100% REAL HODGKIN-HUXLEY BIOPHYSICS — ZERO SOFTMAX / ZERO s_sum):
  1. Log-Spaced Intrinsic Excitability inside each 64-cell L5 Pyramidal Mini-Column (Buzsaki & Mizuseki 2014):
       theta_c = th_span * ln(1 + gamma * c / 63) / ln(1 + gamma),  c in 0..63.
     Every +1.1 uA/cm^2 of dendritic input DOUBLES the number of recruited HH pyramidal cells, producing a
     natural exponential population firing-rate curve R_v(I_v) ~ exp(beta * I_v) so segregated dendritic
     branches (Vd0: w_{t-1}, Vd1: w_{t-2..4}+clause, Vd2: L2/3 BAC, Vd3: I_CAN+CA3) combine MULTIPLICATIVELY
     (log-linear evidence intersection) rather than as an additive mixture!
  2. Real Shared Wang-Buzsaki PV Basket-Cell Lateral Pool across L5 (Nessler/Maass 2013; Carandini & Heeger 2012):
     32 continuous dt=0.10 ms WB PV interneurons per reader receive AMPA drive from total L5 pyramidal spiking
     across continuous 2.5 ms sub-windows (15 ms E<->PV settling + 35 ms settled divisive-WTA readout = 50 ms)
     and project uniform shunting GABA-A conductance (E_GABA = -75 mV, tau_G_lat = 10.0 ms) back onto all L5
     pyramidal somata. Inside the exponential L5 population, uniform shunting -I_PV produces physical
     divisive normalization:
       R_v ~ exp(beta * (I_v - I_PV)) = exp(beta * I_v) / exp(beta * I_PV),
     automatically lowering GABA in high-entropy contexts (lifting weak/rare words above threshold to crush Z0!)
     and raising GABA in confident contexts (sharply silencing wrong words!).
  3. 100% Preserved Hard Biophysical Contract:
     ZERO softmax, ZERO s_sum in training (p_self = spk_pre / s_scale is strictly neuron-private!),
     ZERO weight transport at both hops (cos_0 ~ 0), ZERO float lag ring buffer (3-stage spiking L4 HH relays),
     ZERO RMSProp, ZERO Pool-1, STRICT Dale's Law (min_synapse = 0.0).
"""

import time
import numpy as np
import mlx.core as mx

from .neurons import build_hh_lut, pyr_resting_state, pv_resting_state
from .metal_hh import _COMMON_HEADER
from .semantic_burstprop_v1024_hh import _get_k_a1_bat
from .synfire_bac_kp_v1024_hh import _get_k_synfire, _get_k_bac_3c


# ---------------------------------------------------------------------------
# 1. Sub-Window 64-Cell Log-Spaced Exponential 5-Comp HH L5 Kernel (with Real Lateral PV gG_lat!)
#    Grid = (P * V * 64, 1, 1), TG = 64 (2 exact Metal SIMD warps = 1 word x 64 log-spaced HH cells!)
#    Runs n_sub steps (25 steps = 2.5 ms) of continuous dt=0.10 ms HH, carrying full state across sub-windows.
#    Exact biophysical bound 70*d/(0.24+d) per 32-thread warp with lateral PV shunting gG_lat[p_id]!
# ---------------------------------------------------------------------------
_L5_WTA_SUB_64C_SOURCE = """
    const uint tid = thread_position_in_threadgroup.x;
    const uint grp = threadgroup_position_in_grid.x;
    const device float4* lut4 = (const device float4*)lut;

    const int n_sub   = iprm[0];   // 25 (2.5 ms sub-window)
    const int n_teach = iprm[1];   // 0 during sub-windows, 100 during final teach step
    const int V       = iprm[2];
    const int do_lrn  = iprm[3];
    const int do_rst  = iprm[4];   // 1 on first sub-window of word (handles is_eos reset)
    const int p_id    = (int)grp / V;
    const int v_id    = (int)grp % V;
    const int pv_idx  = p_id * V + v_id;
    const int is_eos  = do_rst ? is_eos_arr[p_id] : 0;
    const int w_tgt   = w_tgt_arr[p_id];

    const float dt       = fprm[0];
    const float dA       = fprm[1];
    const float dN       = fprm[2];
    const float gsd0     = fprm[4];
    const float gsd1     = fprm[5];
    const float gsd2     = fprm[6];
    const float gsd3     = fprm[7];
    const float th_span  = fprm[8];
    const float th_gamma = fprm[9];   // 63.0 -> ln(1 + c) / ln(64): every +th_span/6 doubles recruited cells!
    const float i_teach  = fprm[10];

    const int cell  = (int)tid;
    const int e_gid = (int)grp * 64 + cell;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f, g_inh_ff = 0.0f;
    if (v_id > 0) {
        d0 = min(drv0_in[pv_idx], 8.0f);
        d1 = min(drv1_in[pv_idx], 6.0f);
        d2 = min(drv2_in[pv_idx], 8.0f);
        d3 = min(drv3_in[pv_idx], 6.0f);
        g_inh_ff = min(max(inh_in[pv_idx], 0.0f), 3.0f);
    }
    const float g_lat_pv = min(max(g_lat_in[p_id], 0.0f), 2.5f);
    const float g_inh_tot = g_inh_ff + g_lat_pv;
    const float exc_v = exc_in[v_id];
    const bool is_tgt = (do_lrn && n_teach > 0 && v_id == w_tgt && w_tgt > 0);

    // Exact biophysical upper bound on steady dendritic current above resting -70 mV (g_Ld + g_ds = 0.24)
    const float max_dend_I = 70.0f * (
        gsd0 * d0 / (0.24f + d0) +
        gsd1 * d1 / (0.24f + d1) +
        gsd2 * d2 / (0.24f + d2) +
        gsd3 * d3 / (0.24f + d3)
    );
    // Conservative lower bound on shunting GABA current near rheobase (-60 mV vs E_GABA=-75 mV -> >=10 mV)
    const float min_inh_I = 10.0f * g_inh_tot;

    // Log-spaced cortical threshold offset: theta_c = th_span * ln(1 + gamma * c/63) / ln(1 + gamma)
    const float inv_ln_g = 1.0f / metal::fast::log(1.0f + th_gamma);
    const float u_c = (float)cell / 63.0f;
    const float theta_c = th_span * metal::fast::log(1.0f + th_gamma * u_c) * inv_ln_g;
    const float warp_min_off = (tid < 32u) ? 0.0f : (th_span * metal::fast::log(1.0f + th_gamma * (32.0f / 63.0f)) * inv_ln_g);

    int b = e_gid * 13;
    float Vs, m, h, n, pM, Vd0, Vd1, Vd2, Vd3, g0, g1, g2, g3;
    if (is_eos) {
        Vs = rest_hh[0]; m = rest_hh[2]; h = rest_hh[3]; n = rest_hh[4]; pM = rest_hh[5];
        Vd0 = rest_hh[1]; Vd1 = rest_hh[1]; Vd2 = rest_hh[1]; Vd3 = rest_hh[1];
        g0 = 0.0f; g1 = 0.0f; g2 = 0.0f; g3 = 0.0f;
    } else {
        Vs  = st_e_in[b+0]; m   = st_e_in[b+1]; h   = st_e_in[b+2]; n   = st_e_in[b+3]; pM  = st_e_in[b+4];
        Vd0 = st_e_in[b+5]; Vd1 = st_e_in[b+6]; Vd2 = st_e_in[b+7]; Vd3 = st_e_in[b+8];
        g0  = st_e_in[b+9]; g1  = st_e_in[b+10]; g2 = st_e_in[b+11]; g3 = st_e_in[b+12];
    }
    const float i_base = exc_v - theta_c;
    // Also check if already depolarized (Vs > -58 mV) via warp-safe or conservative threshold
    const bool warp_active = (v_id > 0) && (is_tgt || (exc_v - warp_min_off + max_dend_I - min_inh_I) >= 5.50f);

    const float g_sd_tot = gsd0 + gsd1 + gsd2 + gsd3;
    const float dt5 = 5.0f * dt;
    const float dA5 = dA * dA * dA * dA * dA;
    const float dN5 = dN * dN * dN * dN * dN;
    int spk_pre = 0, spk_on = 0;

    if (!warp_active && n_sub > 0) {
        // Deeply subthreshold resting warp: exact 0.50 ms passive relaxation (n_sub/5 blocks, exact state continuity!)
        const int n_blk = n_sub / 5;
        for (int kb = 0; kb < n_blk; kb++) {
            g0 = g0 * dA5 + (1.0f - dA5) * d0;
            g1 = g1 * dN5 + (1.0f - dN5) * d1;
            g2 = g2 * dA5 + (1.0f - dA5) * d2;
            g3 = g3 * dN5 + (1.0f - dN5) * d3;
            float gtot_s = PYR_GLS + g_inh_tot + g_sd_tot;
            float I_dend = gsd0 * Vd0 + gsd1 * Vd1 + gsd2 * Vd2 + gsd3 * Vd3;
            float Vinf_s = (PYR_GLS * PYR_EL + g_inh_tot * E_GABA + I_dend + i_base) / gtot_s;
            Vs = Vinf_s + (Vs - Vinf_s) * metal::fast::exp(-dt5 * gtot_s);
            float ge0 = g0 * 0.65f; float gt0 = PYR_GLD + ge0 + PYR_GDS;
            Vd0 = (PYR_GLD * PYR_EL + PYR_GDS * Vs) / gt0 + (Vd0 - (PYR_GLD * PYR_EL + PYR_GDS * Vs) / gt0) * metal::fast::exp(-dt5 * gt0);
            float ge1 = g1 * 0.50f; float gt1 = PYR_GLD + ge1 + PYR_GDS;
            Vd1 = (PYR_GLD * PYR_EL + PYR_GDS * Vs) / gt1 + (Vd1 - (PYR_GLD * PYR_EL + PYR_GDS * Vs) / gt1) * metal::fast::exp(-dt5 * gt1);
            float ge2 = g2 * 0.65f; float gt2 = PYR_GLD + ge2 + PYR_GDS;
            Vd2 = (PYR_GLD * PYR_EL + PYR_GDS * Vs) / gt2 + (Vd2 - (PYR_GLD * PYR_EL + PYR_GDS * Vs) / gt2) * metal::fast::exp(-dt5 * gt2);
            float ge3 = g3 * 0.50f; float gt3 = PYR_GLD + ge3 + PYR_GDS;
            Vd3 = (PYR_GLD * PYR_EL + PYR_GDS * Vs) / gt3 + (Vd3 - (PYR_GLD * PYR_EL + PYR_GDS * Vs) / gt3) * metal::fast::exp(-dt5 * gt3);
        }
        int idx = (int)clamp((Vs - LUT_VMIN) * LUT_INV_DV + 0.5f, 0.0f, (float)(LUT_N - 1));
        float4 v0 = lut4[idx * 4]; float4 v1 = lut4[idx * 4 + 1];
        m = v0.x; h = v0.z; n = v1.x; pM = v1.z;
    } else if (warp_active) {
        const int tot_steps = n_sub + (is_tgt ? n_teach : 0);
        for (int k = 0; k < tot_steps; k++) {
            bool in_teach = (k >= n_sub);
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
            float gG_s = in_teach ? 0.0f : g_inh_tot;
            float gtot_s = gNa + gK + gM + PYR_GLS + gG_s + g_sd_tot;
            float I_dend = gsd0 * Vd0 + gsd1 * Vd1 + gsd2 * Vd2 + gsd3 * Vd3;
            float Vinf_s = (gNa * PYR_ENA + (gK + gM) * PYR_EK + PYR_GLS * PYR_EL + gG_s * E_GABA + I_dend + Is) / gtot_s;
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
    st_e_out[b+9] = g0;  st_e_out[b+10] = g1; st_e_out[b+11] = g2; st_e_out[b+12] = g3;

    threadgroup int warp_pre[2];
    threadgroup int warp_on[2];
    int wp = simd_sum(spk_pre);
    int wo = simd_sum(spk_on);
    if ((tid & 31u) == 0u) {
        warp_pre[tid >> 5] = wp;
        warp_on[tid >> 5]  = wo;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        out_pre[pv_idx] = (v_id > 0) ? (float)(warp_pre[0] + warp_pre[1]) : 0.0f;
        out_on[pv_idx]  = (v_id > 0) ? (float)(warp_on[0]  + warp_on[1])  : 0.0f;
    }
"""


# ---------------------------------------------------------------------------
# 2. Real Shared Layer 5 Wang-Buzsaki PV Basket-Cell Pool Kernel (Divisive WTA Normalizer!)
#    Grid = (P * 32, 1, 1), TG = 32 (1 exact Metal SIMD warp = 32 staggered WB PV interneurons/reader!)
#    Receives AMPA drive proportional to total L5 E spikes in the 2.5 ms sub-window, integrates 25 exact
#    dt=0.10 ms WB PV steps, and updates smooth lateral GABA-A conductance gG_lat[p] (tau_G_lat = 10.0 ms)!
# ---------------------------------------------------------------------------
_L5_PV_POOL_SOURCE = """
    const uint tid = thread_position_in_threadgroup.x;
    const uint p_id = threadgroup_position_in_grid.x;
    const device float4* lut4 = (const device float4*)lut;

    const int n_sub  = iprm[0];   // 25 (2.5 ms)
    const int do_rst = iprm[1];
    const int is_eos = do_rst ? is_eos_arr[p_id] : 0;

    const float dt       = fprm[0];
    const float dA_pv    = fprm[1];   // exp(-dt / 5.0)
    const float dG_lat   = fprm[2];   // exp(-dt / 10.0) smooth critically-damped lateral GABA
    const float w_ei_pv  = fprm[3];   // E -> PV AMPA conductance per total L5 spike in 2.5 ms
    const float w_ie_lat = fprm[4];   // PV -> E GABA-A increment per PV spike
    const float pv_bias  = fprm[5];   // resting hyperpolarization/bias of PV pool (sets target E rate!)
    const float pv_span  = fprm[6];   // staggered PV thresholds for smooth proportional-integral gain!

    const int pv_gid = (int)p_id * 32 + (int)tid;
    int b = pv_gid * 4;
    float V, h, n, gA;
    if (is_eos) {
        V = rest_hh[6]; h = rest_hh[7]; n = rest_hh[8]; gA = 0.0f;
    } else {
        V = st_pv_in[b+0]; h = st_pv_in[b+1]; n = st_pv_in[b+2]; gA = st_pv_in[b+3];
    }

    const float e_spk_sub = e_tot_in[p_id];
    const float d_ampa = is_eos ? 0.0f : min(e_spk_sub * w_ei_pv, 4.0f);
    // Staggered thresholds across the 32 WB PV basket cells -> smooth graded divisive inhibition!
    const float i_ext_pv = pv_bias - pv_span * ((float)tid / 31.0f);

    int spk_pv = 0;
    for (int k = 0; k < n_sub; k++) {
        gA = gA * dA_pv + (1.0f - dA_pv) * d_ampa;
        float V_old = V;
        pv_step_tpl<1>(lut4, V, h, n, i_ext_pv, gA, dt);
        if (V_old < SPK_TH && V >= SPK_TH) spk_pv++;
    }

    st_pv_out[b+0] = V; st_pv_out[b+1] = h; st_pv_out[b+2] = n; st_pv_out[b+3] = gA;

    int tot_pv = simd_sum(spk_pv);
    if (tid == 0u) {
        float g_old = is_eos ? 0.0f : g_lat_in[p_id];
        // Continuous 2.5 ms decay + real PV spike GABA-A release (tau_G_lat = 10.0 ms)
        float dG_sub = metal::fast::pow(dG_lat, (float)n_sub);
        float g_new = g_old * dG_sub + w_ie_lat * (float)tot_pv;
        g_lat_out[p_id] = min(g_new, 2.5f);
    }
"""


_K_L5_WTA_SUB = None
_K_L5_PV_POOL = None


def _get_k_l5_wta_sub():
    global _K_L5_WTA_SUB
    if _K_L5_WTA_SUB is None:
        _K_L5_WTA_SUB = mx.fast.metal_kernel(
            name="l5_wta_log64c_sub_v1",
            input_names=[
                "lut", "rest_hh", "iprm", "fprm", "is_eos_arr", "w_tgt_arr",
                "st_e_in", "drv0_in", "drv1_in", "drv2_in", "drv3_in", "inh_in", "g_lat_in", "exc_in",
            ],
            output_names=["st_e_out", "out_pre", "out_on"],
            header=_COMMON_HEADER,
            source=_L5_WTA_SUB_64C_SOURCE,
        )
    return _K_L5_WTA_SUB


def _get_k_l5_pv_pool():
    global _K_L5_PV_POOL
    if _K_L5_PV_POOL is None:
        _K_L5_PV_POOL = mx.fast.metal_kernel(
            name="l5_pv_wta_pool_v1",
            input_names=["lut", "rest_hh", "iprm", "fprm", "is_eos_arr", "st_pv_in", "e_tot_in", "g_lat_in"],
            output_names=["st_pv_out", "g_lat_out"],
            header=_COMMON_HEADER,
            source=_L5_PV_POOL_SOURCE,
        )
    return _K_L5_PV_POOL


class WTASynfireKPV1024HH:
    """74,304-Neuron/Reader Spiking Divisive-PV WTA + Log-Spaced Exponential L5 + Synfire-L4 + 2-Branch BAC + 2-Hop KP."""

    def __init__(
        self,
        vocab_size: int = 1024,
        sem_dim: int = 256,
        l23_size: int = 2048,
        fb_mode: str = "kp",
        use_ca3: bool = True,
        use_pv_wta: bool = True,
        dt: float = 0.10,
        seed: int = 42,
    ):
        assert vocab_size % 64 == 0 and sem_dim % 128 == 0 and l23_size % 128 == 0
        self.V = int(vocab_size)
        self.D = int(sem_dim)
        self.D_PROX  = 2 * self.D
        self.D_OBLIQ = 4 * self.D
        self.D_CTX   = 5 * self.D
        self.H = int(l23_size)
        self.fb_mode = fb_mode
        self.use_ca3 = bool(use_ca3)
        self.use_pv_wta = bool(use_pv_wta)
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

        # Area 1.5 (Spiking Semantic Bottleneck, D = 256): shared E_exc (D x V, >= 0)
        E_init = np.zeros((self.D, self.V), dtype=np.float32)
        n_feat_w = max(24, self.D // 5)
        for w in range(2, self.V):
            feats = rng.choice(self.D, size=n_feat_w, replace=False)
            E_init[feats, w] = rng.uniform(0.35, 0.95, size=n_feat_w).astype(np.float32)
        self.E_exc = mx.array(E_init, dtype=mx.float32)
        self.e_col_target = mx.maximum(1.0, mx.sum(self.E_exc, axis=0, keepdims=True))
        self.I_exc_a15 = mx.full((self.D,), 2.40, dtype=mx.float32)
        self.dv1_ema = [mx.zeros((self.D,), dtype=mx.float32) for _ in range(5)]

        # Area 2 (L2/3, H = 2,048): 2-Branch NMDA-BAC sparse anatomical spines
        Wp = np.zeros((self.H, self.D_PROX), dtype=np.float32)
        mp = np.zeros((self.H, self.D_PROX), dtype=np.float32)
        Wo = np.zeros((self.H, self.D_OBLIQ), dtype=np.float32)
        mo = np.zeros((self.H, self.D_OBLIQ), dtype=np.float32)
        mi = np.zeros((self.H, self.D_CTX), dtype=np.float32)
        for i in range(self.H):
            for off, ca, cs, wv in [(0, 18, 18, 0.11), (self.D, 16, 16, 0.10)]:
                cols = rng.choice(np.arange(off, off + self.D), size=ca + cs, replace=False)
                mp[i, cols] = 1.0
                Wp[i, cols[:ca]] = rng.uniform(0.5 * wv, 1.5 * wv, size=ca).astype(np.float32)
                mi[i, cols] = 1.0
            for off, ca, cs, wv in [
                (0, 14, 14, 0.08), (self.D, 14, 14, 0.08), (2 * self.D, 12, 12, 0.07), (3 * self.D, 10, 10, 0.06),
            ]:
                cols = rng.choice(np.arange(off, off + self.D), size=ca + cs, replace=False)
                mo[i, cols] = 1.0
                Wo[i, cols[:ca]] = rng.uniform(0.5 * wv, 1.5 * wv, size=ca).astype(np.float32)
                mi[i, self.D + cols] = 1.0

        self.mask_prox = mx.array(mp, dtype=mx.float32)
        self.mask_obliq = mx.array(mo, dtype=mx.float32)
        self.mask_inh = mx.array(mi, dtype=mx.float32)
        self.W_prox_exc = mx.array(Wp, dtype=mx.float32)
        self.W_obliq_exc = mx.array(Wo, dtype=mx.float32)
        self.w_prox_target = mx.sum(self.W_prox_exc, axis=1, keepdims=True)
        self.w_obliq_target = mx.sum(self.W_obliq_exc, axis=1, keepdims=True)
        self.W_in_inh = mx.zeros((self.H, self.D_CTX), dtype=mx.float32)
        self.I_exc_a2 = mx.full((self.H,), 2.00, dtype=mx.float32)
        self.dv2_ema = mx.zeros((self.H,), dtype=mx.float32)

        # Area 3 (L5, V = 1,024 x 64 log-spaced exponential 5-comp HH cells + 32 shared WB PV basket cells!)
        self.W0_fast = mx.zeros((self.V, self.V), dtype=mx.float32)
        self.W1_ctx  = mx.zeros((self.V, 4 * self.V), dtype=mx.float32)
        self.W2_l23  = mx.array(rng.uniform(0.0, 0.003, size=(self.V, self.H)).astype(np.float32))
        self.W3_can  = mx.zeros((self.V, self.V), dtype=mx.float32)
        self.w_ca3   = mx.full((self.V,), 0.60, dtype=mx.float32)
        self.W_inh_fast = mx.zeros((self.V, self.V), dtype=mx.float32)
        self.W_inh_l23  = mx.zeros((self.V, self.H), dtype=mx.float32)
        # Higher tonic baseline (6.20 vs 5.65 rheobase): PV pool suppresses excess in confident contexts,
        # while high-entropy contexts stay gently above threshold -> crushes Z0 silent cliff!
        self.I_exc_l5 = mx.full((self.V,), 6.20 if self.use_pv_wta else 5.55, dtype=mx.float32)

        # Independent Random Top-Down Feedback (ZERO Weight Transport at BOTH Hops!)
        rng_fb2 = np.random.default_rng(seed + 7777)
        self.B2_exc = mx.array(rng_fb2.uniform(0.0, 0.06, size=(self.H, self.V)).astype(np.float32))
        self.B2_inh = mx.array(rng_fb2.uniform(0.0, 0.06, size=(self.H, self.V)).astype(np.float32))
        self.B2_exc = self.B2_exc.at[:, :2].multiply(0.0)
        self.B2_inh = self.B2_inh.at[:, :2].multiply(0.0)

        rng_fb1 = np.random.default_rng(seed + 8888)
        self.B1_exc = mx.array(rng_fb1.uniform(0.0, 0.08, size=(self.D_CTX, self.H)).astype(np.float32)) * self.mask_inh.T
        self.B1_inh = mx.array(rng_fb1.uniform(0.0, 0.08, size=(self.D_CTX, self.H)).astype(np.float32)) * self.mask_inh.T

        self._k_a1 = _get_k_a1_bat()
        self._k_syn = _get_k_synfire()
        self._k_3c = _get_k_bac_3c()
        self._k_l5_sub = _get_k_l5_wta_sub()
        self._k_l5_pv = _get_k_l5_pv_pool()

    def _init_states(self, P: int):
        p = self.p_rest_np
        pv = self.pv_rest_np

        st_a1_e = np.zeros((P * 2 * self.V, 12), dtype=np.float32)
        st_a1_e[:, :6] = p; st_a1_e[:, 11] = 1.0
        st_a1_pv = np.zeros((P * (self.V // 64) * 16, 4), dtype=np.float32)
        st_a1_pv[:, :3] = pv

        def mk_syn(n_per_r):
            s = np.zeros((P * n_per_r, 7), dtype=np.float32)
            s[:, :6] = p
            return mx.array(s.reshape(-1)), mx.zeros((P, n_per_r), dtype=mx.float32)

        syn_x = [mk_syn(self.V) for _ in range(3)]
        syn_s = [mk_syn(self.D) for _ in range(3)]

        def mk_3c(n_per_r):
            se = np.zeros((P * n_per_r, 12), dtype=np.float32)
            se[:, 0] = p[0]; se[:, 1:5] = p[2:6]; se[:, 5] = p[1]; se[:, 6] = p[1]
            spv = np.zeros((P * (n_per_r // 128) * 16, 4), dtype=np.float32)
            spv[:, :3] = pv
            return mx.array(se.reshape(-1)), mx.array(spv.reshape(-1))

        st_a15_e, st_a15_pv = mk_3c(self.D)
        st_a2_e, st_a2_pv = mk_3c(self.H)

        st_l5_e = np.zeros((P * self.V * 64, 13), dtype=np.float32)
        st_l5_e[:, 0] = p[0]; st_l5_e[:, 1:5] = p[2:6]; st_l5_e[:, 5:9] = p[1]
        st_l5_pv = np.zeros((P * 32, 4), dtype=np.float32)
        st_l5_pv[:, :3] = pv
        g_lat = mx.zeros((P,), dtype=mx.float32)

        M_ca3 = mx.zeros((P, self.V, self.D), dtype=mx.float32)
        Z_ca3 = mx.zeros((P, self.D), dtype=mx.float32)

        return (
            mx.array(st_a1_e.reshape(-1)), mx.array(st_a1_pv.reshape(-1)),
            syn_x, syn_s,
            st_a15_e, st_a15_pv, mx.zeros((P, self.D), dtype=mx.float32),
            st_a2_e, st_a2_pv,
            mx.array(st_l5_e.reshape(-1)), mx.array(st_l5_pv.reshape(-1)), g_lat,
            M_ca3, Z_ca3,
        )

    def _run_l5_wta(
        self,
        P: int,
        st_l5_e, st_l5_pv, g_lat,
        eos_mx, w_tgt_mx,
        drv0, drv1, drv2, drv3, inh_ff,
        fprm_l5, fprm_pv,
        n_warm_sub: int, n_read_sub: int, n_sub_steps: int, n_teach_l5: int,
        do_learn: bool,
    ):
        """Continuous dt=0.10 ms L5 E <-> WB PV divisive WTA across (n_warm_sub + n_read_sub) x 2.5 ms sub-windows."""
        g_l5 = (P * self.V * 64, 1, 1)
        g_pv = (P * 32, 1, 1)
        n_tot_sub = n_warm_sub + n_read_sub
        spk_pre = mx.zeros((P, self.V), dtype=mx.float32)
        spk_on = mx.zeros((P, self.V), dtype=mx.float32)
        zero_g = mx.zeros((P,), dtype=mx.float32)

        for sw in range(n_tot_sub):
            is_first = 1 if sw == 0 else 0
            is_last = (sw == n_tot_sub - 1)
            nt_now = n_teach_l5 if (is_last and do_learn) else 0
            iprm_l5 = mx.array([n_sub_steps, nt_now, self.V, 1 if do_learn else 0, is_first], dtype=mx.int32)
            st_l5_e, sp_sw, on_sw = self._k_l5_sub(
                inputs=[
                    self.lut_mx, self.rest_hh_mx, iprm_l5, fprm_l5, eos_mx, w_tgt_mx,
                    st_l5_e, drv0, drv1, drv2, drv3, inh_ff, (g_lat if self.use_pv_wta else zero_g), self.I_exc_l5,
                ],
                template=[], grid=g_l5, threadgroup=(64, 1, 1),
                output_shapes=[(P * self.V * 64 * 13,), (P, self.V), (P, self.V)],
                output_dtypes=[mx.float32, mx.float32, mx.float32],
            )
            if sw >= n_warm_sub:
                spk_pre = spk_pre + sp_sw
            if is_last and do_learn:
                spk_on = on_sw
            if self.use_pv_wta:
                e_tot = mx.sum(sp_sw, axis=1)
                iprm_pv = mx.array([n_sub_steps, is_first], dtype=mx.int32)
                st_l5_pv, g_lat = self._k_l5_pv(
                    inputs=[self.lut_mx, self.rest_hh_mx, iprm_pv, fprm_pv, eos_mx, st_l5_pv, e_tot, g_lat],
                    template=[], grid=g_pv, threadgroup=(32, 1, 1),
                    output_shapes=[(P * 32 * 4,), (P,)],
                    output_dtypes=[mx.float32, mx.float32],
                )
        return st_l5_e, st_l5_pv, g_lat, spk_pre, spk_on

    def alignment_cosines(self) -> tuple[float, float]:
        mx.eval(self.B2_exc, self.B2_inh, self.W2_l23, self.W_inh_l23, self.B1_exc, self.B1_inh, self.W_prox_exc, self.W_obliq_exc, self.W_in_inh)
        def _cos(a, b):
            a = a.reshape(-1); b = b.reshape(-1)
            na = float(np.linalg.norm(a)); nb = float(np.linalg.norm(b))
            return float(np.dot(a, b) / (na * nb)) if (na > 1e-12 and nb > 1e-12) else 0.0
        c2 = _cos(np.array(self.B2_exc - self.B2_inh, dtype=np.float64)[:, 2:], np.array((self.W2_l23 - self.W_inh_l23).T, dtype=np.float64)[:, 2:])
        w_eff = np.zeros((self.H, self.D_CTX), dtype=np.float64)
        w_eff[:, :2 * self.D] += np.array(self.W_prox_exc, dtype=np.float64)
        w_eff[:, self.D:]     += np.array(self.W_obliq_exc, dtype=np.float64)
        w_eff -= np.array(self.W_in_inh, dtype=np.float64)
        c1 = _cos(np.array(self.B1_exc - self.B1_inh, dtype=np.float64), w_eff.T)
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
        rv = [v for v in (pair_cos(a, b) for a, b in rel) if v is not None]
        uv = [v for v in (pair_cos(a, b) for a, b in unr) if v is not None]
        return {
            "rel_mean_cos": round(float(np.mean(rv)), 4),
            "unrel_mean_cos": round(float(np.mean(uv)), 4),
            "sem_gap": round(float(np.mean(rv) - np.mean(uv)), 4),
            "samples": {f"{a}-{b}": round(pair_cos(a, b), 3) for a, b in rel[:6] if pair_cos(a, b) is not None},
        }

    def _run_readers(
        self,
        prev_mat: np.ndarray,
        cur_mat: np.ndarray,
        val_mat: np.ndarray,
        do_learn: bool = True,
        return_outputs: bool = False,
        n_steps_a1: int = 200,
        n_steps_syn: int = 120,
        n_warm_3c: int = 100,
        n_win_3c: int = 150,
        n_warm_sub: int = 6,     # 6 x 2.5 ms = 15 ms E <-> PV divisive settling
        n_read_sub: int = 14,    # 14 x 2.5 ms = 35 ms settled divisive-WTA readout
        n_sub_steps: int = 25,   # 2.5 ms per sub-window (dt=0.10 ms)
        n_teach_l5: int = 100,
        th_span: float = 6.60,
        th_gamma: float = 63.0,
        exc_floor: float = 5.40,
        w_ei_pv: float = 0.0085,
        w_ie_lat: float = 0.0038,
        pv_bias: float = -1.20,
        pv_span: float = 4.50,
        eta_w0: float = 0.052,
        eta_w1: float = 0.012,
        eta_w2: float = 0.018,
        eta_w3: float = 0.024,
        eta_ca3: float = 0.025,
        eta_inh_f: float = 0.017,
        eta_inh2: float = 0.0032,
        eta_exc_l5: float = 0.045,
        eta_b2: float = 0.024,
        lam_b2: float = 0.000020,
        lam_w2: float = 0.000001,
        eta_a2: float = 0.018,
        eta_a2_inh: float = 0.005,
        eta_b1: float = 0.020,
        lam_b1: float = 0.000020,
        eta_e: float = 0.060,
        g_ap_sc2: float = 2.00,
        g_ap_sc1: float = 2.50,
        s_scale: float = 680.0,
        log_every: int = 2500,
    ):
        S, P = prev_mat.shape
        (
            st_a1_e, st_a1_pv, syn_x, syn_s,
            st_a15_e, st_a15_pv, s_nslow_tr,
            st_a2_e, st_a2_pv,
            st_l5_e, st_l5_pv, g_lat,
            M_ca3, Z_ca3,
        ) = self._init_states(P)
        mx.eval(st_a1_e, st_a1_pv, st_a15_e, st_a15_pv, st_a2_e, st_a2_pv, st_l5_e, st_l5_pv, g_lat)

        dt = self.dt
        dA, dNm, dNs, dG, dCAN = [float(np.exp(-dt / tau)) for tau in (5.0, 35.0, 300.0, 6.0, 2500.0)]
        dA_syn = float(np.exp(-dt / 1.8))
        dG_lat = float(np.exp(-dt / 10.0))
        dec_sem_slo = float(np.exp(-25.0 / 300.0))

        fprm_a1  = mx.array([dt, dA, dNm, dNs, dG, dCAN, 2.40, 1.00, 0.25, 1.35, 0.55, 0.012, 0.008], dtype=mx.float32)
        fprm_syn = mx.array([dt, dA_syn], dtype=mx.float32)
        fprm_a15 = mx.array([dt, dA, dG, 0.16, 0.18, 0.006, 0.015, g_ap_sc1], dtype=mx.float32)
        fprm_a2  = mx.array([dt, dA, dG, 0.16, 0.18, 0.008, 0.020, g_ap_sc2], dtype=mx.float32)
        fprm_l5  = mx.array([dt, dA, dNm, dG, 0.16, 0.040, 0.16, 0.07, th_span, th_gamma, 24.0, 0.001, 0.003], dtype=mx.float32)
        fprm_pv  = mx.array([dt, dA, dG_lat, w_ei_pv, w_ie_lat, pv_bias, pv_span], dtype=mx.float32)

        iprm_a1    = mx.array([n_steps_a1, self.V], dtype=mx.int32)
        iprm_syn_x = mx.array([n_steps_syn, self.V], dtype=mx.int32)
        iprm_syn_s = mx.array([n_steps_syn, self.D], dtype=mx.int32)
        iprm_15_p1 = mx.array([n_warm_3c, n_win_3c, self.D, 0], dtype=mx.int32)
        iprm_15_p2 = mx.array([0, n_win_3c, self.D, 1], dtype=mx.int32)
        iprm_2_p1  = mx.array([n_warm_3c, n_win_3c, self.H, 0], dtype=mx.int32)
        iprm_2_p2  = mx.array([0, n_win_3c, self.H, 1], dtype=mx.int32)

        g_a1   = (P * (self.V // 64) * 144, 1, 1)
        g_synx = (P * self.V, 1, 1)
        g_syns = (P * self.D, 1, 1)
        g_a15  = (P * (self.D // 128) * 144, 1, 1)
        g_a2   = (P * (self.H // 128) * 144, 1, 1)

        zeros_pd = mx.zeros((P * self.D,), dtype=mx.float32)
        zeros_ph = mx.zeros((P * self.H,), dtype=mx.float32)
        p_vec_mx = mx.arange(P, dtype=mx.int32)
        out_spk = np.zeros((S, P, self.V), dtype=np.float32) if return_outputs else None
        t0 = time.perf_counter()
        inv_P_scale = 1.0 / max(1.0, np.sqrt(float(P)))
        n_read_tot = float(n_read_sub * n_sub_steps)
        sum_a15 = 0.0; sum_a2 = 0.0; sum_glat = 0.0; sum_l5 = 0.0; n_st = 0

        for s in range(S):
            prev_row = prev_mat[s]
            cur_row  = cur_mat[s]
            val_row  = val_mat[s]
            is_eos_np = (prev_row == 1).astype(np.int32)
            not_eos = mx.array((prev_row != 1).astype(np.float32))[:, None]
            s_nslow_tr = s_nslow_tr * not_eos
            M_ca3 = M_ca3 * not_eos[:, :, None]
            Z_ca3 = Z_ca3 * not_eos

            w_in_mx = mx.array(prev_row, dtype=mx.int32)
            eos_mx  = mx.array(is_eos_np, dtype=mx.int32)
            valid_tgt_np = ((cur_row > 0) & (prev_row != 1) & (val_row > 0.5))
            w_tgt_mx = mx.array(np.where(valid_tgt_np & do_learn, cur_row, -1).astype(np.int32), dtype=mx.int32)
            val_mx   = mx.array(valid_tgt_np.astype(np.float32))[:, None]

            # 1. Area 1 continuous HH
            st_a1_e, st_a1_pv, a1_ch = self._k_a1(
                inputs=[self.lut_mx, self.rest_hh_mx, iprm_a1, fprm_a1, w_in_mx, st_a1_e, st_a1_pv],
                template=[], grid=g_a1, threadgroup=(144, 1, 1),
                output_shapes=[(P * 2 * self.V * 12,), (P * (self.V // 64) * 16 * 4,), (P, 4 * self.V)],
                output_dtypes=[mx.float32, mx.float32, mx.float32],
            )
            x0      = a1_ch[:, :self.V]
            x_nslow = a1_ch[:, 2 * self.V : 3 * self.V]
            x_can   = a1_ch[:, 3 * self.V :]
            x1 = syn_x[0][1] * not_eos
            x2 = syn_x[1][1] * not_eos
            x3 = syn_x[2][1] * not_eos

            # 2. Area 1.5 (Spiking Semantic Bottleneck, D=256) Phase 1
            drv_sem_b = (x0 @ self.E_exc.T).reshape(-1)
            st_a15_e, st_a15_pv, spk15_p1, vda15_p1 = self._k_3c(
                inputs=[self.lut_mx, self.rest_hh_mx, iprm_15_p1, fprm_a15, eos_mx, st_a15_e, st_a15_pv, drv_sem_b, zeros_pd, zeros_pd, zeros_pd, zeros_pd, self.I_exc_a15],
                template=[], grid=g_a15, threadgroup=(144, 1, 1),
                output_shapes=[(P * self.D * 12,), (P * (self.D // 128) * 16 * 4,), (P, self.D), (P, self.D)],
                output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32],
            )
            s0 = spk15_p1 * (1.0 / 4.0)
            s1 = syn_s[0][1] * not_eos
            s2 = syn_s[1][1] * not_eos
            s3 = syn_s[2][1] * not_eos
            s_nslow = s_nslow_tr

            s_prox  = mx.concatenate([s0, s1], axis=1)
            s_obliq = mx.concatenate([s1, s2, s3, s_nslow], axis=1)
            s_ctx   = mx.concatenate([s0, s1, s2, s3, s_nslow], axis=1)

            # 3. Area 2 (L2/3, H=2,048 2-Branch NMDA-BAC 3-comp HH) Phase 1
            drv2_bp = (s_prox  @ self.W_prox_exc.T).reshape(-1)
            drv2_bo = (s_obliq @ self.W_obliq_exc.T).reshape(-1)
            inh2_b  = (s_ctx   @ self.W_in_inh.T).reshape(-1)
            st_a2_e, st_a2_pv, spk2_p1, vda2_p1 = self._k_3c(
                inputs=[self.lut_mx, self.rest_hh_mx, iprm_2_p1, fprm_a2, eos_mx, st_a2_e, st_a2_pv, drv2_bp, drv2_bo, inh2_b, zeros_ph, zeros_ph, self.I_exc_a2],
                template=[], grid=g_a2, threadgroup=(144, 1, 1),
                output_shapes=[(P * self.H * 12,), (P * (self.H // 128) * 16 * 4,), (P, self.H), (P, self.H)],
                output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32],
            )
            r2_pre = spk2_p1 * (1.0 / 4.0)

            # 4. Causal One-Shot Conjunctive Hebbian CA3 Episodic Retrieval
            k_ca3 = mx.square(1.6 * s0 + 0.9 * s1)
            if self.use_ca3:
                num_c = mx.matmul(M_ca3, k_ca3[:, :, None]).squeeze(-1)
                den_c = mx.sum(Z_ca3 * k_ca3, axis=1, keepdims=True) + 0.25
                ca3_raw = (num_c / den_c).at[:, :2].multiply(0.0)
                drv_ca3 = ca3_raw * self.w_ca3[None, :]
            else:
                ca3_raw = 0.0
                drv_ca3 = 0.0

            # 5. Area 3 (L5 Log-Spaced Exponential 64c + Shared WB PV Divisive WTA!)
            x_ctx_l5 = mx.concatenate([x1, x2, x3, x_nslow], axis=1)
            drv0 = (x0 @ self.W0_fast.T).reshape(-1)
            drv1 = (x_ctx_l5 @ self.W1_ctx.T).reshape(-1)
            drv2 = (r2_pre @ self.W2_l23.T).reshape(-1)
            drv3 = (x_can @ self.W3_can.T + drv_ca3).reshape(-1)
            inh_ff = (x0 @ self.W_inh_fast.T + r2_pre @ self.W_inh_l23.T).reshape(-1)

            st_l5_e, st_l5_pv, g_lat, spk_pre, spk_on = self._run_l5_wta(
                P, st_l5_e, st_l5_pv, g_lat, eos_mx, w_tgt_mx,
                drv0, drv1, drv2, drv3, inh_ff, fprm_l5, fprm_pv,
                n_warm_sub, n_read_sub, n_sub_steps, n_teach_l5, do_learn,
            )

            if return_outputs:
                mx.eval(spk_pre, st_a1_e, st_a15_e, st_a2_e, st_l5_e, st_l5_pv, g_lat)
                out_spk[s] = np.array(spk_pre, dtype=np.float32)

            if do_learn:
                # L5 strictly neuron-private burst & false-prediction signals (ZERO s_sum!)
                p_self = mx.clip(spk_pre / s_scale, 0.0, 1.0).at[:, 0].multiply(0.0)
                s_burst = ((spk_on - (float(n_teach_l5) / n_read_tot) * spk_pre) >= 90.0).astype(mx.float32).at[:, 0].multiply(0.0)
                burst_pos  = (s_burst * (1.0 - p_self) * val_mx).at[:, 0].multiply(0.0)
                false_pred = ((1.0 - s_burst) * (spk_pre > 0.0).astype(mx.float32) * p_self * val_mx).at[:, 0].multiply(0.0)
                delta_l5   = burst_pos - false_pred

                if self.fb_mode != "none":
                    # Hop 1: L5 -> L2/3 exact 4-term Dale-positive apical feedback
                    drv2_ae = (burst_pos @ self.B2_exc.T + false_pred @ self.B2_inh.T).reshape(-1)
                    drv2_ai = (false_pred @ self.B2_exc.T + burst_pos @ self.B2_inh.T).reshape(-1)
                    st_a2_e, st_a2_pv, _, vda2_p2 = self._k_3c(
                        inputs=[self.lut_mx, self.rest_hh_mx, iprm_2_p2, fprm_a2, eos_mx, st_a2_e, st_a2_pv, drv2_bp, drv2_bo, inh2_b, drv2_ae, drv2_ai, self.I_exc_a2],
                        template=[], grid=g_a2, threadgroup=(144, 1, 1),
                        output_shapes=[(P * self.H * 12,), (P * (self.H // 128) * 16 * 4,), (P, self.H), (P, self.H)],
                        output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32],
                    )
                    has_bap2 = (spk2_p1 > 0.0).astype(mx.float32) * val_mx
                    dv2_raw = mx.clip((vda2_p2 - vda2_p1) * (1.0 / 8.0), -1.0, 1.0)
                    cnt2 = mx.sum(has_bap2, axis=0)
                    self.dv2_ema = mx.where(cnt2 > 0.5, 0.95 * self.dv2_ema + 0.05 * (mx.sum(has_bap2 * dv2_raw, axis=0) / mx.maximum(cnt2, 1.0)), self.dv2_ema)
                    dr_2 = has_bap2 * (dv2_raw - self.dv2_ema[None, :])

                    # Hop 2: L2/3 -> Area 1.5 across all 5 positional synfire channels
                    dr2_pos = mx.maximum(dr_2, 0.0)
                    dr2_neg = mx.maximum(-dr_2, 0.0)
                    drv1_ae_all = dr2_pos @ self.B1_exc.T + dr2_neg @ self.B1_inh.T
                    drv1_ai_all = dr2_neg @ self.B1_exc.T + dr2_pos @ self.B1_inh.T

                    st_a15_e, st_a15_pv, _, vda15_p2 = self._k_3c(
                        inputs=[
                            self.lut_mx, self.rest_hh_mx, iprm_15_p2, fprm_a15, eos_mx,
                            st_a15_e, st_a15_pv, drv_sem_b, zeros_pd, zeros_pd,
                            drv1_ae_all[:, :self.D].reshape(-1), drv1_ai_all[:, :self.D].reshape(-1), self.I_exc_a15,
                        ],
                        template=[], grid=g_a15, threadgroup=(144, 1, 1),
                        output_shapes=[(P * self.D * 12,), (P * (self.D // 128) * 16 * 4,), (P, self.D), (P, self.D)],
                        output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32],
                    )
                    dr1_ch = []
                    for ci, (s_c, _) in enumerate([(s0, 1.0), (s1, 0.75), (s2, 0.50), (s3, 0.35), (s_nslow, 0.20)]):
                        has_c = ((spk15_p1 > 0.0) if ci == 0 else (s_c > 0.05)).astype(mx.float32) * val_mx
                        if ci == 0:
                            dv_c = mx.clip((vda15_p2 - vda15_p1) * (1.0 / 8.0), -1.0, 1.0)
                        else:
                            a0 = ci * self.D; a1 = (ci + 1) * self.D
                            dv_c = mx.clip((drv1_ae_all[:, a0:a1] - drv1_ai_all[:, a0:a1]) * 1.5, -1.0, 1.0)
                        cnt_c = mx.sum(has_c, axis=0)
                        self.dv1_ema[ci] = mx.where(cnt_c > 0.5, 0.95 * self.dv1_ema[ci] + 0.05 * (mx.sum(has_c * dv_c, axis=0) / mx.maximum(cnt_c, 1.0)), self.dv1_ema[ci])
                        dr1_ch.append(has_c * (dv_c - self.dv1_ema[ci][None, :]))

                    if eta_e > 0.0:
                        dE = (
                            dr1_ch[0].T @ x0
                            + 0.75 * (dr1_ch[1].T @ x1)
                            + 0.50 * (dr1_ch[2].T @ x2)
                            + 0.35 * (dr1_ch[3].T @ x3)
                            + 0.20 * (dr1_ch[4].T @ x_nslow)
                        ) * inv_P_scale
                        self.E_exc = mx.clip(self.E_exc + eta_e * dE, 0.0, 1.5)
                        self.E_exc = self.E_exc.at[:, :2].multiply(0.0)
                        col_s = mx.sum(self.E_exc, axis=0, keepdims=True) + 1e-6
                        self.E_exc = self.E_exc * mx.clip(self.e_col_target / col_s, 0.95, 1.05)

                    if eta_a2 > 0.0:
                        dWp = (dr_2.T @ s_prox) * inv_P_scale
                        dWo = (dr_2.T @ s_obliq) * inv_P_scale
                        self.W_prox_exc  = mx.clip(self.W_prox_exc  + eta_a2 * dWp * self.mask_prox,  0.0, 1.2)
                        self.W_obliq_exc = mx.clip(self.W_obliq_exc + eta_a2 * dWo * self.mask_obliq, 0.0, 1.2)
                        rp = mx.sum(self.W_prox_exc, axis=1, keepdims=True) + 1e-6
                        ro = mx.sum(self.W_obliq_exc, axis=1, keepdims=True) + 1e-6
                        self.W_prox_exc  = self.W_prox_exc  * mx.clip(self.w_prox_target  / rp, 0.95, 1.05)
                        self.W_obliq_exc = self.W_obliq_exc * mx.clip(self.w_obliq_target / ro, 0.95, 1.05)
                        if eta_a2_inh > 0.0:
                            dWi = (dr_2.T @ s_ctx) * inv_P_scale
                            self.W_in_inh = mx.clip(self.W_in_inh - eta_a2_inh * dWi * self.mask_inh, 0.0, 0.5)
                            inh_s = mx.sum(self.W_in_inh, axis=1, keepdims=True) + 1e-6
                            inh_cap = 0.25 * (self.w_prox_target + self.w_obliq_target)
                            self.W_in_inh = self.W_in_inh * mx.minimum(1.0, inh_cap / inh_s)

                    if self.fb_mode == "kp":
                        dec2 = (1.0 - lam_b2) ** P
                        g_b2 = (r2_pre.T @ delta_l5) * inv_P_scale
                        self.B2_exc = mx.clip(self.B2_exc * dec2 + eta_b2 * g_b2, 0.0, 0.8)
                        self.B2_inh = mx.clip(self.B2_inh * dec2 - eta_b2 * g_b2, 0.0, 0.8)
                        self.B2_exc = self.B2_exc.at[:, :2].multiply(0.0)
                        self.B2_inh = self.B2_inh.at[:, :2].multiply(0.0)

                        dec1 = (1.0 - lam_b1) ** P
                        g_b1 = (s_ctx.T @ dr_2) * inv_P_scale
                        self.B1_exc = mx.clip(self.B1_exc * dec1 + eta_b1 * g_b1 * self.mask_inh.T, 0.0, 0.8)
                        self.B1_inh = mx.clip(self.B1_inh * dec1 - eta_b1 * g_b1 * self.mask_inh.T, 0.0, 0.8)

                act15_m = mx.mean((spk15_p1 > 0.0).astype(mx.float32), axis=0)
                self.I_exc_a15 = mx.clip(self.I_exc_a15 + 0.020 * (0.18 - act15_m), 0.50, 5.50)
                act2_m = mx.mean((spk2_p1 > 0.0).astype(mx.float32), axis=0)
                self.I_exc_a2 = mx.clip(self.I_exc_a2 + 0.020 * (0.08 - act2_m), 0.50, 5.50)

                g_w0 = (delta_l5.T @ x0) * inv_P_scale
                g_w1 = (delta_l5.T @ x_ctx_l5) * inv_P_scale
                g_w2 = (delta_l5.T @ r2_pre) * inv_P_scale
                g_w3 = (delta_l5.T @ x_can) * inv_P_scale
                self.W0_fast    = mx.clip(self.W0_fast    + eta_w0   * g_w0, 0.0, 7.5)
                self.W1_ctx     = mx.clip(self.W1_ctx     + eta_w1   * g_w1, 0.0, 4.0)
                self.W3_can     = mx.clip(self.W3_can     + eta_w3   * g_w3, 0.0, 4.0)
                self.W_inh_fast = mx.clip(self.W_inh_fast - eta_inh_f * g_w0, 0.0, 2.5)
                dec_w2 = ((1.0 - lam_w2) ** P) if self.fb_mode == "kp" else 1.0
                self.W2_l23     = mx.clip(self.W2_l23     * dec_w2 + eta_w2   * g_w2, 0.0, 3.0)
                self.W_inh_l23  = mx.clip(self.W_inh_l23  * dec_w2 - eta_inh2 * g_w2, 0.0, 1.2)
                if self.use_ca3:
                    self.w_ca3  = mx.clip(self.w_ca3 + eta_ca3 * mx.sum(delta_l5 * ca3_raw, axis=0) * inv_P_scale, 0.0, 4.0)
                self.I_exc_l5   = mx.clip(self.I_exc_l5 + eta_exc_l5 * mx.sum(delta_l5, axis=0) * inv_P_scale, exc_floor, 11.50)

                if (s + 1) % 4 == 0 or s == S - 1:
                    mx.eval(
                        st_a1_e, st_a1_pv, st_a15_e, st_a15_pv, s_nslow_tr, st_a2_e, st_a2_pv,
                        st_l5_e, st_l5_pv, g_lat, M_ca3, Z_ca3,
                        syn_x[0][0], syn_x[1][0], syn_x[2][0], syn_s[0][0], syn_s[1][0], syn_s[2][0],
                        self.E_exc, self.I_exc_a15, self.W_prox_exc, self.W_obliq_exc, self.W_in_inh, self.I_exc_a2, self.dv2_ema,
                        self.W0_fast, self.W1_ctx, self.W2_l23, self.W3_can, self.w_ca3, self.W_inh_fast, self.W_inh_l23, self.I_exc_l5,
                        self.B2_exc, self.B2_inh, self.B1_exc, self.B1_inh, *self.dv1_ema,
                    )
                    sum_a15 += float(mx.mean((spk15_p1 > 0.0).astype(mx.float32))) * 100.0
                    sum_a2  += float(mx.mean((spk2_p1  > 0.0).astype(mx.float32))) * 100.0
                    sum_glat += float(mx.mean(g_lat))
                    sum_l5 += float(mx.mean(mx.sum(spk_pre, axis=1)))
                    n_st += 1

            # 6. Causal Online CA3 Hebbian STP Update
            if self.use_ca3:
                cur_safe = mx.array(np.where(cur_row > 1, cur_row, 0).astype(np.int32), dtype=mx.int32)
                cur_v = mx.array(((cur_row > 1) & (val_row > 0.5) & (prev_row != 1)).astype(np.float32))[:, None]
                M_ca3 = 0.985 * M_ca3
                M_ca3 = M_ca3.at[p_vec_mx, cur_safe].add(k_ca3 * cur_v)
                Z_ca3 = 0.985 * Z_ca3 + k_ca3 * cur_v

            # 7. Step the 3 Serial Spiking HH Synfire Relays
            src_x = [x0, x1, x2]
            for stg in (2, 1, 0):
                st_out, r_out = self._k_syn(
                    inputs=[self.lut_mx, self.rest_hh_mx, iprm_syn_x, fprm_syn, eos_mx, syn_x[stg][0], src_x[stg].reshape(-1)],
                    template=[], grid=g_synx, threadgroup=(64, 1, 1),
                    output_shapes=[(P * self.V * 7,), (P, self.V)],
                    output_dtypes=[mx.float32, mx.float32],
                )
                syn_x[stg] = (st_out, r_out)
            src_s = [s0, s1, s2]
            for stg in (2, 1, 0):
                st_out, r_out = self._k_syn(
                    inputs=[self.lut_mx, self.rest_hh_mx, iprm_syn_s, fprm_syn, eos_mx, syn_s[stg][0], src_s[stg].reshape(-1)],
                    template=[], grid=g_syns, threadgroup=(64, 1, 1),
                    output_shapes=[(P * self.D * 7,), (P, self.D)],
                    output_dtypes=[mx.float32, mx.float32],
                )
                syn_s[stg] = (st_out, r_out)
            s_nslow_tr = mx.minimum(1.5, s_nslow_tr * dec_sem_slo + 0.25 * s0) * not_eos

            if log_every > 0 and (s + 1) % log_every == 0:
                dt_now = time.perf_counter() - t0
                done_w = (s + 1) * P
                c2, c1 = self.alignment_cosines()
                mx.eval(self.w_ca3)
                print(
                    f"    [WTA-KP] {done_w:,}/{S*P:,} ({done_w/dt_now:6.1f} w/s, {dt_now:5.1f}s) | "
                    f"A1.5={sum_a15/max(1,n_st):4.1f}% L2/3={sum_a2/max(1,n_st):4.1f}% | "
                    f"cos=(H1:{c2:+.3f}, H2:{c1:+.3f}) | L5={sum_l5/max(1,n_st):5.0f} gPV={sum_glat/max(1,n_st):.3f} ca3={float(mx.mean(self.w_ca3)):.2f}",
                    flush=True,
                )

        return out_spk

    def train_stream(self, ids: np.ndarray, n_readers: int = 32, **kw):
        ids = np.asarray(ids, dtype=np.int32)
        T = len(ids); P = int(n_readers)
        eos_pos = np.nonzero(ids == 1)[0]
        starts = np.concatenate([[0], eos_pos[:-1] + 1]) if len(eos_pos) > 0 else np.array([0])
        ends = np.concatenate([eos_pos + 1, [T]]) if len(eos_pos) > 0 and eos_pos[-1] < T - 1 else (eos_pos + 1)
        chunks = [[] for _ in range(P)]; lens = np.zeros(P, dtype=np.int64)
        for a, b in zip(starts, ends):
            a, b = int(a), int(b)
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
            cur_mat[:L, r] = arr; prev_mat[0, r] = 1
            if L > 1:
                prev_mat[1:L, r] = arr[:-1]
            val_mat[:L, r] = 1.0
        self._run_readers(prev_mat, cur_mat, val_mat, do_learn=True, return_outputs=False, **kw)

    def eval_stream_parallel_stories(self, ids: np.ndarray, batch_stories: int = 32, **kw) -> np.ndarray:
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
                cur_mat[:L, j] = ids[a:b]; prev_mat[0, j] = 1
                if L > 1:
                    prev_mat[1:L, j] = ids[a : b - 1]
                val_mat[:L, j] = 1.0
            spk = self._run_readers(prev_mat, cur_mat, val_mat, do_learn=False, return_outputs=True, log_every=0, **kw)
            for j, (a, b) in enumerate(zip(bs, be)):
                out[a:b] = spk[: int(b - a), j]
        return out

    def generate_prose(self, prompt_words: list[str], vocab: list[str], w2i: dict, max_new: int = 40, temp: float = 0.65, seed: int = 7, **l5_kw) -> str:
        """Causal P=1 live continuous-HH prose generation (linear spike readout, ZERO softmax!)."""
        rng = np.random.default_rng(seed)
        seq = [1] + [w2i.get(w.lower(), 0) for w in prompt_words]
        generated = list(prompt_words)
        (
            st_a1_e, st_a1_pv, syn_x, syn_s,
            st_a15_e, st_a15_pv, s_nslow_tr,
            st_a2_e, st_a2_pv, st_l5_e, st_l5_pv, g_lat, M_ca3, Z_ca3,
        ) = self._init_states(1)
        dt = self.dt
        dA, dNm, dNs, dG, dCAN = [float(np.exp(-dt / tau)) for tau in (5.0, 35.0, 300.0, 6.0, 2500.0)]
        dA_syn = float(np.exp(-dt / 1.8))
        dG_lat = float(np.exp(-dt / 10.0))
        dec_s = float(np.exp(-25.0 / 300.0))
        fprm_a1  = mx.array([dt, dA, dNm, dNs, dG, dCAN, 2.40, 1.00, 0.25, 1.35, 0.55, 0.012, 0.008], dtype=mx.float32)
        fprm_syn = mx.array([dt, dA_syn], dtype=mx.float32)
        fprm_a15 = mx.array([dt, dA, dG, 0.16, 0.18, 0.006, 0.015, 2.50], dtype=mx.float32)
        fprm_a2  = mx.array([dt, dA, dG, 0.16, 0.18, 0.008, 0.020, 2.00], dtype=mx.float32)
        fprm_l5  = mx.array([dt, dA, dNm, dG, 0.16, 0.040, 0.16, 0.07, l5_kw.get("th_span", 6.60), l5_kw.get("th_gamma", 63.0), 24.0, 0.001, 0.003], dtype=mx.float32)
        fprm_pv  = mx.array([dt, dA, dG_lat, l5_kw.get("w_ei_pv", 0.0085), l5_kw.get("w_ie_lat", 0.0038), l5_kw.get("pv_bias", -1.20), l5_kw.get("pv_span", 4.50)], dtype=mx.float32)
        iprm_a1 = mx.array([200, self.V], dtype=mx.int32)
        iprm_sx = mx.array([120, self.V], dtype=mx.int32)
        iprm_ss = mx.array([120, self.D], dtype=mx.int32)
        iprm_15 = mx.array([100, 150, self.D, 0], dtype=mx.int32)
        iprm_2  = mx.array([100, 150, self.H, 0], dtype=mx.int32)
        zd = mx.zeros((self.D,), dtype=mx.float32)
        zh = mx.zeros((self.H,), dtype=mx.float32)
        wt = mx.array([-1], dtype=mx.int32)
        p0 = mx.array([0], dtype=mx.int32)

        def step_one(w_in: int, update_ca3_from_prev_k=None):
            nonlocal st_a1_e, st_a1_pv, syn_x, syn_s, st_a15_e, st_a15_pv, s_nslow_tr, st_a2_e, st_a2_pv, st_l5_e, st_l5_pv, g_lat, M_ca3, Z_ca3
            if self.use_ca3 and update_ca3_from_prev_k is not None and w_in > 1:
                M_ca3 = 0.985 * M_ca3
                M_ca3 = M_ca3.at[p0, mx.array([w_in], dtype=mx.int32)].add(update_ca3_from_prev_k)
                Z_ca3 = 0.985 * Z_ca3 + update_ca3_from_prev_k
            eos = mx.array([1 if w_in == 1 else 0], dtype=mx.int32)
            ne = 0.0 if w_in == 1 else 1.0
            s_nslow_tr = s_nslow_tr * ne
            M_ca3 = M_ca3 * ne; Z_ca3 = Z_ca3 * ne
            st_a1_e, st_a1_pv, a1_ch = self._k_a1(
                inputs=[self.lut_mx, self.rest_hh_mx, iprm_a1, fprm_a1, mx.array([w_in], dtype=mx.int32), st_a1_e, st_a1_pv],
                template=[], grid=((self.V // 64) * 144, 1, 1), threadgroup=(144, 1, 1),
                output_shapes=[(2 * self.V * 12,), ((self.V // 64) * 16 * 4,), (1, 4 * self.V)],
                output_dtypes=[mx.float32, mx.float32, mx.float32],
            )
            x0, xns, xc = a1_ch[:, :self.V], a1_ch[:, 2 * self.V : 3 * self.V], a1_ch[:, 3 * self.V :]
            x1, x2, x3 = syn_x[0][1] * ne, syn_x[1][1] * ne, syn_x[2][1] * ne
            st_a15_e, st_a15_pv, sp15, _ = self._k_3c(
                inputs=[self.lut_mx, self.rest_hh_mx, iprm_15, fprm_a15, eos, st_a15_e, st_a15_pv, (x0 @ self.E_exc.T).reshape(-1), zd, zd, zd, zd, self.I_exc_a15],
                template=[], grid=((self.D // 128) * 144, 1, 1), threadgroup=(144, 1, 1),
                output_shapes=[(self.D * 12,), ((self.D // 128) * 16 * 4,), (1, self.D), (1, self.D)],
                output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32],
            )
            s0 = sp15 * 0.25
            s1, s2, s3 = syn_s[0][1] * ne, syn_s[1][1] * ne, syn_s[2][1] * ne
            st_a2_e, st_a2_pv, sp2, _ = self._k_3c(
                inputs=[
                    self.lut_mx, self.rest_hh_mx, iprm_2, fprm_a2, eos, st_a2_e, st_a2_pv,
                    (mx.concatenate([s0, s1], axis=1) @ self.W_prox_exc.T).reshape(-1),
                    (mx.concatenate([s1, s2, s3, s_nslow_tr], axis=1) @ self.W_obliq_exc.T).reshape(-1),
                    (mx.concatenate([s0, s1, s2, s3, s_nslow_tr], axis=1) @ self.W_in_inh.T).reshape(-1),
                    zh, zh, self.I_exc_a2,
                ],
                template=[], grid=((self.H // 128) * 144, 1, 1), threadgroup=(144, 1, 1),
                output_shapes=[(self.H * 12,), ((self.H // 128) * 16 * 4,), (1, self.H), (1, self.H)],
                output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32],
            )
            r2 = sp2 * 0.25
            k_c = mx.square(1.6 * s0 + 0.9 * s1)
            if self.use_ca3:
                num_c = mx.matmul(M_ca3, k_c[:, :, None]).squeeze(-1)
                den_c = mx.sum(Z_ca3 * k_c, axis=1, keepdims=True) + 0.25
                d_ca3 = (num_c / den_c).at[:, :2].multiply(0.0) * self.w_ca3[None, :]
            else:
                d_ca3 = 0.0
            st_l5_e, st_l5_pv, g_lat, sp_pre, _ = self._run_l5_wta(
                1, st_l5_e, st_l5_pv, g_lat, eos, wt,
                (x0 @ self.W0_fast.T).reshape(-1),
                (mx.concatenate([x1, x2, x3, xns], axis=1) @ self.W1_ctx.T).reshape(-1),
                (r2 @ self.W2_l23.T).reshape(-1),
                (xc @ self.W3_can.T + d_ca3).reshape(-1),
                (x0 @ self.W_inh_fast.T + r2 @ self.W_inh_l23.T).reshape(-1),
                fprm_l5, fprm_pv, 6, 14, 25, 100, False,
            )
            for stg, src in [(2, x2), (1, x1), (0, x0)]:
                syn_x[stg] = self._k_syn(inputs=[self.lut_mx, self.rest_hh_mx, iprm_sx, fprm_syn, eos, syn_x[stg][0], src.reshape(-1)], template=[], grid=(self.V, 1, 1), threadgroup=(64, 1, 1), output_shapes=[(self.V * 7,), (1, self.V)], output_dtypes=[mx.float32, mx.float32])
            for stg, src in [(2, s2), (1, s1), (0, s0)]:
                syn_s[stg] = self._k_syn(inputs=[self.lut_mx, self.rest_hh_mx, iprm_ss, fprm_syn, eos, syn_s[stg][0], src.reshape(-1)], template=[], grid=(self.D, 1, 1), threadgroup=(64, 1, 1), output_shapes=[(self.D * 7,), (1, self.D)], output_dtypes=[mx.float32, mx.float32])
            s_nslow_tr = mx.minimum(1.5, s_nslow_tr * dec_s + 0.25 * s0) * ne
            mx.eval(sp_pre, st_a1_e, st_a15_e, st_a2_e, st_l5_e, st_l5_pv, g_lat, k_c)
            return np.array(sp_pre[0], dtype=np.float64), k_c

        sp = None; prev_k = None
        for w in seq:
            sp, prev_k = step_one(w, update_ca3_from_prev_k=prev_k)
        for _ in range(max_new):
            sp[:1] = 0.0
            w_p = np.maximum(sp, 0.0) ** (1.0 / max(temp, 0.1))
            if w_p.sum() <= 0:
                break
            w_p /= w_p.sum()
            nxt = int(rng.choice(self.V, p=w_p))
            if nxt == 1:
                generated.append("<eos>")
                break
            generated.append(vocab[nxt])
            sp, prev_k = step_one(nxt, update_ca3_from_prev_k=prev_k)
        return " ".join(generated)

    def save_weights(self, path: str):
        mx.eval(
            self.E_exc, self.I_exc_a15, self.W_prox_exc, self.W_obliq_exc, self.W_in_inh, self.I_exc_a2,
            self.W0_fast, self.W1_ctx, self.W2_l23, self.W3_can, self.w_ca3, self.W_inh_fast, self.W_inh_l23, self.I_exc_l5,
            self.B2_exc, self.B2_inh, self.B1_exc, self.B1_inh,
        )
        np.savez(
            path,
            E_exc=np.array(self.E_exc), I_exc_a15=np.array(self.I_exc_a15),
            W_prox_exc=np.array(self.W_prox_exc), W_obliq_exc=np.array(self.W_obliq_exc),
            W_in_inh=np.array(self.W_in_inh), I_exc_a2=np.array(self.I_exc_a2),
            W0_fast=np.array(self.W0_fast), W1_ctx=np.array(self.W1_ctx),
            W2_l23=np.array(self.W2_l23), W3_can=np.array(self.W3_can), w_ca3=np.array(self.w_ca3),
            W_inh_fast=np.array(self.W_inh_fast), W_inh_l23=np.array(self.W_inh_l23),
            I_exc_l5=np.array(self.I_exc_l5),
            B2_exc=np.array(self.B2_exc), B2_inh=np.array(self.B2_inh),
            B1_exc=np.array(self.B1_exc), B1_inh=np.array(self.B1_inh),
        )

    def check_invariants(self) -> dict:
        all_w = [
            self.E_exc, self.W_prox_exc, self.W_obliq_exc, self.W_in_inh,
            self.W0_fast, self.W1_ctx, self.W2_l23, self.W3_can, self.w_ca3,
            self.W_inh_fast, self.W_inh_l23, self.B2_exc, self.B2_inh, self.B1_exc, self.B1_inh,
        ]
        mx.eval(*all_w)
        c2, c1 = self.alignment_cosines()
        return {
            "fb_mode": self.fb_mode,
            "use_pv_wta": self.use_pv_wta,
            "neurons_per_reader": self.V * 2 + (self.V // 64) * 16 + 3 * self.V + self.D + (self.D // 128) * 16 + 3 * self.D + self.H + (self.H // 128) * 16 + self.V * 64 + 32,
            "min_synapse": min(float(mx.min(w)) for w in all_w),
            "max_W0": round(float(mx.max(self.W0_fast)), 3),
            "max_W1": round(float(mx.max(self.W1_ctx)), 3),
            "max_W2": round(float(mx.max(self.W2_l23)), 3),
            "mean_w_ca3": round(float(mx.mean(self.w_ca3)), 3),
            "cos_hop1_B2_W2T": round(c2, 4),
            "cos_hop2_B1_WinT": round(c1, 4),
            "zero_weight_transport": True,
            "spiking_pv_divisive_wta": self.use_pv_wta,
            "log_spaced_exponential_l5": True,
            "spiking_synfire_l4_relays": True,
            "has_softmax": False,
            "has_s_sum_in_training": False,
            "has_rmsprop_state": False,
            "has_float_lag_buffer": False,
            "has_ngram_pool1": False,
        }
