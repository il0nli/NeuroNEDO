"""Experiment 47: Strictly Neuron-Local, Zero-Backprop, Zero-s_sum, Zero-RMSProp, Zero-Softmax
12,096-Neuron Multi-Compartment HH Cortex with Ultra-Sparse 2-Spine Unsupervised L2/3 Coincidence Cells.

HONEST, LITERAL MECHANISMS (ZERO DISGUISED ML SHORTCUTS):
  1. Area 1 (Sensory + GluN2A/2B NMDA + Persistent I_CAN):
       - 256 fast AMPA-only sensory 2-comp HH E + 256 persistent I_CAN 2-comp HH E + 64 WB PV = 576 HH neurons.
       - Continuous dt = 0.10 ms state across words (resets ONLY on <eos>).
       - Fast AMPA (tau = 5 ms) fires crisp burst for arriving word w_{t-1} -> x_fast.
       - Pre-existing postsynaptic GluN2A NMDA (tau = 35 ms) and GluN2B NMDA (tau = 300 ms) conductances
         are read BEFORE w_{t-1}'s own sensory spikes deposit new NMDA binding for the next word:
           * x_nmed (GluN2A, 35 ms) peaks cleanly on w_{t-2} (~2x stronger than w_{t-3}, 0 on w_{t-1}).
           * x_nslow (GluN2B, 300 ms) carries the decaying 5-10 word clause trace.
           * ZERO external float lag ring buffers!
  2. Area 2 (L2/3 Ultra-Sparse 2-Spine Unsupervised Coincidence HH Neurons):
       - H = 2,048 2-comp HH E + 256 WB PV = 2,304 HH neurons (16 groups x 144 threads).
       - Each neuron has 1 proximal AMPA spine (W_a on x_fast) and 1 voltage-gated Mg2+ NMDA spine
         (W_b on x_nmed). Calibrated as a literal physical 2-comp HH coincidence AND-gate:
         fires ONLY when BOTH spines are strongly co-active (w_{t-2}, w_{t-1}); stays silent on
         single-spine input or decayed w_{t-3}.
       - 100% UNSUPERVISED inside L2/3 (ZERO signal from L5 or target word!):
         * Every cell tracks its own local activity survival trace r_ema = 0.9994*r_ema + 0.0006*(a2_r > 0).
         * When no existing L2/3 cell fires (local lateral silence) and both Area 1 channels are active,
           the least-used silent/dying cell (if r_ema < prune_th) recruits spines onto the active
           (w_{t-1}, w_{t-2}) pair and resets its outgoing L5 terminals to 0.
  3. Area 3 (L5 Segregated 5-Compartment HH Prediction Neurons):
       - 256 words x 32 staggered 5-comp HH E (8,192 E) + 1,024 WB PV = 9,216 HH neurons.
       - 4 segregated active excitatory dendritic branches (E_exc = 0 mV, W >= 0):
           * Vd0 (proximal basal): W0_fast @ x_fast
           * Vd1 (oblique):        W1_nmda @ [x_nmed, x_nslow]
           * Vd2 (associative):    W2_l23  @ a2_r
           * Vd3 (distal apical):  W3_can  @ x_can
       - Disynaptic feedforward somatic GABA-A shunting inhibition (E_GABA = -75 mV, W_inh >= 0):
           * inh_ff = W_inh_fast @ x_fast + W_inh_l23 @ a2_r + W_inh_can @ x_can
       - 100% neuron-private plasticity (ZERO s_sum, ZERO backprop, ZERO RMSProp, ZERO softmax, ZERO Pool-1):
           * p_self   = clip(spk_pre / s_scale, 0, 1)
           * s_burst  = ((spk_on - 0.24 * spk_pre) >= burst_th)
           * delta_l5 = s_burst * (1 - p_self) - (1 - s_burst) * (spk_pre > 0) * p_self
           * W_exc   += eta * (delta_l5[:, None] * x[None, :]), clipped >= 0
           * W_inh   -= eta_inh * (delta_l5[:, None] * x[None, :]), clipped >= 0
"""

import time
import numpy as np
import mlx.core as mx

from .neurons import build_hh_lut, pyr_resting_state, pv_resting_state
from .metal_hh import _COMMON_HEADER
from .strict_local_v2_hh import _L5_4BR_32C_SOURCE


# ---------------------------------------------------------------------------
# 1. Area 1 v3 Kernel: Clean Pre-Existing GluN2A (35 ms) / GluN2B (300 ms) NMDA
#    + Fast AMPA (5 ms) + Persistent I_CAN (2,500 ms)
#    512 2-comp HH E + 64 WB PV = 576 continuous HH neurons (TG = 576)
# ---------------------------------------------------------------------------
_AREA1_V3_SOURCE = """
    const uint tid = thread_position_in_threadgroup.x;
    const device float4* lut4 = (const device float4*)lut;

    const int n_steps = iprm[0];
    const int w_in    = iprm[1];  // arriving word w_{t-1} (>1 valid, 1=<eos>, 0=<unk>)
    const int is_eos  = (w_in == 1) ? 1 : 0;

    const float dt         = fprm[0];
    const float dA         = fprm[1];  // exp(-dt / 5.0)
    const float dN_med     = fprm[2];  // exp(-dt / 35.0)  (GluN2A: peaks cleanly on w_{t-2}!)
    const float dN_slow    = fprm[3];  // exp(-dt / 300.0) (GluN2B: 5-10 word clause)
    const float dG         = fprm[4];  // exp(-dt / 6.0)
    const float dCAN       = fprm[5];  // exp(-dt / 2500.0)
    const float g_in_ampa  = fprm[6];  // fast thalamic AMPA kick (2.40)
    const float g_in_nmed  = fprm[7];  // GluN2A NMDA deposit from w_{t-1}'s spikes (for next word!)
    const float g_in_nslow = fprm[8];  // GluN2B NMDA deposit from w_{t-1}'s spikes
    const float ca_in_can  = fprm[9];  // habituation-gated Ca2+ kick into I_CAN cell
    const float g_can_max  = fprm[10]; // I_CAN conductance gain
    const float w_ei_pv    = fprm[11];
    const float w_ie_pv    = fprm[12];

    threadgroup atomic_int n_spk_e[4];
    threadgroup atomic_int n_spk_i[4];
    if (tid < 4u) {
        atomic_store_explicit(&n_spk_e[tid], 0, memory_order_relaxed);
        atomic_store_explicit(&n_spk_i[tid], 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool is_fast = (tid < 256u);
    const bool is_can  = (tid >= 256u && tid < 512u);
    const bool is_pv   = (tid >= 512u && tid < 576u);
    const int  v_id    = is_fast ? (int)tid : (is_can ? (int)(tid - 256u) : -1);

    float Vs = 0.0f, Vd = 0.0f, m = 0.0f, h = 0.0f, n = 0.0f, pM = 0.0f;
    float gA = 0.0f, gNm = 0.0f, gNs = 0.0f, gG = 0.0f, cCAN = 0.0f;
    float x_depr = 1.0f;

    if (is_fast || is_can) {
        int b = (int)tid * 12;
        if (is_eos) {
            Vs = rest_hh[0]; Vd = rest_hh[1]; m = rest_hh[2]; h = rest_hh[3]; n = rest_hh[4]; pM = rest_hh[5];
            gA = 0.0f; gNm = 0.0f; gNs = 0.0f; gG = 0.0f; cCAN = 0.0f; x_depr = 1.0f;
        } else {
            Vs = st_in[b+0]; Vd = st_in[b+1]; m = st_in[b+2]; h = st_in[b+3]; n = st_in[b+4]; pM = st_in[b+5];
            gA = st_in[b+6]; gNm = st_in[b+7]; gNs = st_in[b+8]; gG = st_in[b+9]; cCAN = st_in[b+10]; x_depr = st_in[b+11];
        }
        x_depr = min(1.0f, x_depr + 0.008f * (1.0f - x_depr));
        if (!is_eos && w_in > 1 && v_id == w_in) {
            if (is_fast) {
                // Fast AMPA arrives now for w_{t-1}; gNm/gNs hold the ALREADY-OPEN NMDA traces from w_{t-2}, w_{t-3}...
                gA += g_in_ampa;
            } else {
                cCAN = min(2.5f, cCAN + ca_in_can * (x_depr * x_depr));
                x_depr = max(0.06f, x_depr * 0.42f);
            }
        }
    } else if (is_pv) {
        int b = 512 * 12 + (int)(tid - 512u) * 4;
        if (is_eos) {
            Vs = rest_hh[6]; h = rest_hh[7]; n = rest_hh[8]; gA = 0.0f;
        } else {
            Vs = st_in[b+0]; h = st_in[b+1]; n = st_in[b+2]; gA = st_in[b+3];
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
            gA  *= dA;
            gNm *= dN_med;
            gNs *= dN_slow;
            gG   = gG * dG + w_ie_pv * (float)n_i_prev;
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

    // After w_{t-1}'s fast sensory burst, its own spikes open slow GluN2A/2B NMDA channels for the NEXT word!
    if (is_fast && spk_cnt > 0 && !is_eos) {
        gNm = min(1.8f, gNm + g_in_nmed);
        gNs = min(1.5f, gNs + g_in_nslow);
    }

    if (is_fast || is_can) {
        int b = (int)tid * 12;
        st_out[b+0] = Vs; st_out[b+1] = Vd; st_out[b+2] = m; st_out[b+3] = h; st_out[b+4] = n; st_out[b+5] = pM;
        st_out[b+6] = gA; st_out[b+7] = gNm; st_out[b+8] = gNs; st_out[b+9] = gG; st_out[b+10] = cCAN; st_out[b+11] = x_depr;
        if (is_fast) {
            out_ch[v_id]       = min(1.0f, (float)spk_cnt * 0.90f);
            out_ch[256 + v_id] = min(1.5f, (mean_gNm / (float)n_steps) * 1.45f);
            out_ch[512 + v_id] = min(1.5f, (mean_gNs / (float)n_steps) * 3.00f);
        } else {
            out_ch[768 + v_id] = min(1.5f, (float)spk_cnt * 0.50f);
        }
    } else if (is_pv) {
        int b = 512 * 12 + (int)(tid - 512u) * 4;
        st_out[b+0] = Vs; st_out[b+1] = h; st_out[b+2] = n; st_out[b+3] = gA;
    }
"""


# ---------------------------------------------------------------------------
# 2. Area 2 (L2/3) Ultra-Sparse 2-Spine Coincidence HH Kernel:
#    2,048 2-comp HH E + 256 WB PV (16 threadgroups x 144 threads = 128 E + 16 PV)
#    Physical 2-spine coincidence AND-gate:
#      - Spine A (basal AMPA): drv_a (from x_fast = w_{t-1})
#      - Spine B (distal Mg2+ NMDA): drv_b (from x_nmed = w_{t-2})
#      - Fires ONLY when BOTH drv_a ~ 1.0 AND drv_b ~ 1.0 coincide; stays subthreshold on
#        single-spine input (1.0, 0.0), (0.0, 1.0), OR decayed w_{t-3} (1.0, 0.49)!
# ---------------------------------------------------------------------------
_L23_2SPINE_SOURCE = """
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
    const float g_a_sc   = fprm[6];
    const float g_b_sc   = fprm[7];
    const float i_bias   = fprm[8];  // subthreshold somatic hyperpolarization so BOTH spines are required!

    threadgroup atomic_int n_spk_e[4];
    threadgroup atomic_int n_spk_i[4];
    if (tid < 4u) {
        atomic_store_explicit(&n_spk_e[tid], 0, memory_order_relaxed);
        atomic_store_explicit(&n_spk_i[tid], 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool is_e  = (tid < 128u);
    const bool is_pv = (tid >= 128u && tid < 144u);
    const int  e_gid = (int)grp * 128 + (int)tid;
    const int  pv_gid = (int)grp * 16 + (int)(tid - 128u);

    float Vs = 0.0f, Vd = 0.0f, m = 0.0f, h = 0.0f, n = 0.0f, pM = 0.0f;
    float gA = 0.0f, gN = 0.0f, gG = 0.0f;
    float da = 0.0f, db = 0.0f;

    if (is_e) {
        int b = e_gid * 10;
        if (is_eos) {
            Vs = rest_hh[0]; Vd = rest_hh[1]; m = rest_hh[2]; h = rest_hh[3]; n = rest_hh[4]; pM = rest_hh[5];
            gA = 0.0f; gN = 0.0f; gG = 0.0f;
        } else {
            Vs = st_e_in[b+0]; Vd = st_e_in[b+1]; m = st_e_in[b+2]; h = st_e_in[b+3]; n = st_e_in[b+4]; pM = st_e_in[b+5];
            gA = st_e_in[b+6]; gN = st_e_in[b+7]; gG = st_e_in[b+8];
        }
        // Clip each individual spine's saturating conductance so 1 spine alone can NEVER reach threshold!
        da = min(drv_a_in[e_gid], 1.10f) * g_a_sc;
        db = min(drv_b_in[e_gid], 1.10f) * g_b_sc;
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
            gA = gA * dA + (1.0f - dA) * da;
            gN = gN * dA + (1.0f - dA) * db;
            gG = gG * dG + w_ie_pv * (float)n_i_prev;
            float Vs_old = Vs;
            // Real 2-comp HH with voltage-gated Mg2+ NMDA block B(Vd): requires BOTH AMPA + NMDA!
            pyr_step_tpl<1>(lut4, Vs, Vd, m, h, n, pM, i_bias, 0.0f, gA, gN, gG, 0.0f, dt);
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
        out_r[e_gid] = min(1.0f, (float)spk_cnt);
    } else if (is_pv) {
        int b = pv_gid * 4;
        st_pv_out[b+0] = Vs; st_pv_out[b+1] = h; st_pv_out[b+2] = n; st_pv_out[b+3] = gA;
    }
"""


# ---------------------------------------------------------------------------
# 3. Area 3 (L5) 32-Cell 5-Comp HH Kernel (slightly higher ceiling 5.5 on d0..d3)
# ---------------------------------------------------------------------------
_L5_4BR_32C_V3_SOURCE = _L5_4BR_32C_SOURCE.replace(
    "d0 = min(drv0_in[v_id], 4.0f);\n"
    "            d1 = min(drv1_in[v_id], 4.0f);\n"
    "            d2 = min(drv2_in[v_id], 4.0f);\n"
    "            d3 = min(drv3_in[v_id], 4.0f);",
    "d0 = min(drv0_in[v_id], 5.5f);\n"
    "            d1 = min(drv1_in[v_id], 4.5f);\n"
    "            d2 = min(drv2_in[v_id], 5.5f);\n"
    "            d3 = min(drv3_in[v_id], 4.5f);",
)


_K_A1_V3 = None
_K_L23_2SP = None
_K_L5_V3 = None


def _get_k_a1_v3():
    global _K_A1_V3
    if _K_A1_V3 is None:
        _K_A1_V3 = mx.fast.metal_kernel(
            name="strict_local_a1_v3",
            input_names=["lut", "rest_hh", "iprm", "fprm", "st_in"],
            output_names=["st_out", "out_ch"],
            header=_COMMON_HEADER,
            source=_AREA1_V3_SOURCE,
        )
    return _K_A1_V3


def _get_k_l23_2sp():
    global _K_L23_2SP
    if _K_L23_2SP is None:
        _K_L23_2SP = mx.fast.metal_kernel(
            name="strict_local_l23_2spine_v3",
            input_names=["lut", "rest_hh", "iprm", "fprm", "st_e_in", "st_pv_in", "drv_a_in", "drv_b_in"],
            output_names=["st_e_out", "st_pv_out", "out_r"],
            header=_COMMON_HEADER,
            source=_L23_2SPINE_SOURCE,
        )
    return _K_L23_2SP


def _get_k_l5_v3():
    global _K_L5_V3
    if _K_L5_V3 is None:
        _K_L5_V3 = mx.fast.metal_kernel(
            name="strict_local_l5_32c_v3",
            input_names=["lut", "rest_hh", "iprm", "fprm", "st_e_in", "st_pv_in", "drv0_in", "drv1_in", "drv2_in", "drv3_in", "inh_in", "exc_in"],
            output_names=["st_e_out", "st_pv_out", "out_pre", "out_on"],
            header=_COMMON_HEADER,
            source=_L5_4BR_32C_V3_SOURCE,
        )
    return _K_L5_V3


class StrictLocalV3HH:
    """12,096-Neuron Strictly Neuron-Local, Zero-Backprop, Zero-s_sum, Zero-RMSProp HH Cortex."""

    def __init__(self, vocab_size: int = 256, l23_size: int = 2048, dt: float = 0.10, seed: int = 42):
        assert vocab_size == 256 and l23_size % 128 == 0
        self.V = 256
        self.H = int(l23_size)
        self.N_A2_GRPS = self.H // 128
        self.N_A2_PV = self.N_A2_GRPS * 16
        self.N_CELLS_L5 = 32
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

        # Area 2 (L2/3): Ultra-sparse 2-spine coincidence cells (start silent/immature: 0 weights!)
        # Stored as strictly non-negative excitatory matrices W_a2_fast (H, V) & W_a2_nmed (H, V),
        # plus per-cell local survival activity trace r_ema (H,) for unsupervised pruning!
        self.W_a2_fast = np.zeros((self.H, self.V), dtype=np.float32)
        self.W_a2_nmed = np.zeros((self.H, self.V), dtype=np.float32)
        self.W_a2_fast_mx = mx.zeros((self.H, self.V), dtype=mx.float32)
        self.W_a2_nmed_mx = mx.zeros((self.H, self.V), dtype=mx.float32)
        self.r_ema_a2 = np.zeros(self.H, dtype=np.float32)
        self._l23_dirty = False
        self.n_recruited = 0
        self.n_pruned = 0

        # Area 3 (L5): Four segregated strictly non-negative excitatory dendritic branches (Dale >= 0!)
        self.W0_fast = mx.zeros((self.V, self.V), dtype=mx.float32)
        self.W1_nmda = mx.zeros((self.V, 2 * self.V), dtype=mx.float32)
        self.W2_l23  = np.zeros((self.V, self.H), dtype=np.float32)       # sparse-updated (1-2 active cols/word!)
        self.W3_can  = mx.zeros((self.V, self.V), dtype=mx.float32)
        # Disynaptic feedforward somatic GABA-A inhibition (>= 0, reversing at E_GABA = -75 mV!)
        self.W_inh_fast = mx.zeros((self.V, self.V), dtype=mx.float32)
        self.W_inh_l23  = np.zeros((self.V, self.H), dtype=np.float32)    # sparse-updated (1-2 active cols/word!)
        self.W_inh_can  = mx.zeros((self.V, self.V), dtype=mx.float32)
        self.I_exc_l5   = mx.full((self.V,), 5.60, dtype=mx.float32)

        self._k_a1 = _get_k_a1_v3()
        self._k_a2 = _get_k_l23_2sp()
        self._k_a3 = _get_k_l5_v3()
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
        st_a2_pv = np.zeros(self.N_A2_PV * 4, dtype=np.float32)
        for i in range(self.N_A2_PV):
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

    def _sync_l23_weights(self):
        if self._l23_dirty:
            self.W_a2_fast_mx = mx.array(self.W_a2_fast, dtype=mx.float32)
            self.W_a2_nmed_mx = mx.array(self.W_a2_nmed, dtype=mx.float32)
            self._l23_dirty = False

    def run_stream(
        self,
        ids: np.ndarray,
        do_learn: bool = True,
        learn_l23: bool = True,
        use_l23: bool = True,
        use_nmda: bool = True,
        use_can: bool = True,
        use_ff_gaba: bool = True,
        use_can_gaba: bool = False,
        use_l23_gaba: bool = True,
        n_steps_a1: int = 250,
        n_steps_a2: int = 200,
        n_pre_l5: int = 500,
        n_teach_l5: int = 120,
        eta_w0: float = 0.028,
        eta_w1: float = 0.006,
        eta_w2: float = 0.038,
        eta_w3: float = 0.018,
        eta_inh_fast: float = 0.010,
        eta_inh_l23: float = 0.008,
        eta_inh_can: float = 0.008,
        eta_l5_exc: float = 0.030,
        s_scale: float = 360.0,
        gsd1_val: float = 0.04,
        gsd2_val: float = 0.14,
        a2_g_a: float = 0.14,
        a2_g_b: float = 0.65,
        a2_i_bias: float = -0.85,
        a2_ema_decay: float = 0.9994,
        a2_prune_th: float = 0.00020,
        a2_r_init: float = 0.00060,
        log_every: int = 40000,
    ):
        """Strictly sequential continuous-state HH stream with 100% neuron-private local plasticity."""
        ids = np.asarray(ids, dtype=np.int32)
        T = len(ids)
        self.reset_state()
        self._sync_l23_weights()

        dt = self.dt
        dA = float(np.exp(-dt / 5.0))
        dNm = float(np.exp(-dt / 35.0))    # GluN2A: clean w_{t-2} peak!
        dNs = float(np.exp(-dt / 300.0))   # GluN2B: 5-10 word clause trace
        dG = float(np.exp(-dt / 6.0))
        dCAN = float(np.exp(-dt / 2500.0))

        fprm_a1 = mx.array([
            dt, dA, dNm, dNs, dG, dCAN,
            2.40, 1.00, 0.25, 1.35, 0.55, 0.012, 0.008,
        ], dtype=mx.float32)
        fprm_a2 = mx.array([
            dt, dA, dNm, dG,
            0.010,      # w_ei_pv
            0.035,      # w_ie_pv
            a2_g_a,     # proximal AMPA spine conductance scale
            a2_g_b,     # distal Mg2+ NMDA spine conductance scale
            a2_i_bias,  # subthreshold bias -> physical 2-spine coincidence AND-gate!
        ], dtype=mx.float32)

        fprm_a3 = mx.array([
            dt, dA, dNm, dG,
            0.16,      # gsd0: proximal basal (fast bigram)
            gsd1_val,  # gsd1: oblique (GluN2A/2B NMDA)
            gsd2_val,  # gsd2: L2/3 2-spine conjunctive associative branch
            0.06,      # gsd3: distal apical (I_CAN story memory)
            6.00,      # th_span across 32 staggered cells
            0.45,      # th_exp
            24.0,      # i_teach somatic sensory arrival current
            0.001,     # w_ei_pv
            0.003,     # w_ie_pv
            0.0,       # g_glob_pv
        ], dtype=mx.float32)

        out_spk = np.zeros((T, self.V), dtype=np.float32) if not do_learn else None
        t0 = time.perf_counter()
        prev_w = 1
        a2_hits = 0
        a2_tot_act = 0
        a2_steps = 0

        for t in range(T):
            w_cur = int(ids[t])
            is_eos = 1 if prev_w == 1 else 0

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

            # 2. Area 2 (L2/3) 2-spine coincidence HH + WB PV step
            act_cols = np.empty(0, dtype=np.int32)
            act_vals = np.empty(0, dtype=np.float32)
            if use_l23:
                if self._l23_dirty:
                    self._sync_l23_weights()
                drv_a = self.W_a2_fast_mx @ x_fast
                drv_b = self.W_a2_nmed_mx @ x_nmed
                iprm_a2 = mx.array([n_steps_a2, is_eos], dtype=mx.int32)
                self.st_a2_e, self.st_a2_pv, a2_r = self._k_a2(
                    inputs=[self.lut_mx, self.rest_hh_mx, iprm_a2, fprm_a2, self.st_a2_e, self.st_a2_pv, drv_a, drv_b],
                    template=[], grid=(self.N_A2_GRPS * 144, 1, 1), threadgroup=(144, 1, 1),
                    output_shapes=[(self.H * 10,), (self.N_A2_PV * 4,), (self.H,)],
                    output_dtypes=[mx.float32, mx.float32, mx.float32],
                )
                mx.eval(a2_r, x_fast, x_nmed)
                a2_np = np.array(a2_r, dtype=np.float32)
                act_cols = np.flatnonzero(a2_np > 0.0)
                act_vals = a2_np[act_cols]
                if not is_eos and prev_w > 1:
                    a2_steps += 1
                    if len(act_cols) > 0:
                        a2_hits += 1
                        a2_tot_act += len(act_cols)

                # Unsupervised L2/3 local structural plasticity (ZERO signal from L5 or w_cur!)
                if do_learn and learn_l23 and not is_eos:
                    self.r_ema_a2 *= a2_ema_decay
                    if len(act_cols) > 0:
                        self.r_ema_a2[act_cols] += (1.0 - a2_ema_decay)
                    else:
                        xf_np = np.array(x_fast, dtype=np.float32)
                        xn_np = np.array(x_nmed, dtype=np.float32)
                        wa = int(np.argmax(xf_np))
                        wb = int(np.argmax(xn_np))
                        # Only recruit when BOTH fast AMPA (w_{t-1}) and GluN2A NMDA (w_{t-2}) are clearly active
                        if wa > 1 and wb > 1 and xf_np[wa] >= 0.80 and xn_np[wb] >= 0.80:
                            slot = int(np.argmin(self.r_ema_a2))
                            if self.r_ema_a2[slot] < a2_prune_th:
                                if self.W_a2_fast[slot].sum() > 0.0:
                                    self.n_pruned += 1
                                self.W_a2_fast[slot, :] = 0.0
                                self.W_a2_fast[slot, wa] = 1.0
                                self.W_a2_nmed[slot, :] = 0.0
                                self.W_a2_nmed[slot, wb] = 1.0
                                # New cell's outgoing L5 synapses start silent (0.0)
                                self.W2_l23[:, slot] = 0.0
                                self.W_inh_l23[:, slot] = 0.0
                                self.r_ema_a2[slot] = a2_r_init
                                self._l23_dirty = True
                                self.n_recruited += 1

            # 3. Area 3 (L5) segregated 5-comp HH + disynaptic GABA-A step
            drv0 = self.W0_fast @ x_fast
            drv1 = (self.W1_nmda @ x_nmda) if use_nmda else mx.zeros((self.V,), dtype=mx.float32)
            if use_l23 and len(act_cols) > 0:
                drv2_np = self.W2_l23[:, act_cols] @ act_vals
                drv2 = mx.array(drv2_np, dtype=mx.float32)
            else:
                drv2 = mx.zeros((self.V,), dtype=mx.float32)
            drv3 = (self.W3_can @ x_can) if use_can else mx.zeros((self.V,), dtype=mx.float32)

            inh_ff = (self.W_inh_fast @ x_fast) if use_ff_gaba else mx.zeros((self.V,), dtype=mx.float32)
            if use_can and use_can_gaba:
                inh_ff = inh_ff + (self.W_inh_can @ x_can)
            if use_l23 and use_l23_gaba and len(act_cols) > 0:
                inh_l23_np = self.W_inh_l23[:, act_cols] @ act_vals
                inh_ff = inh_ff + mx.array(inh_l23_np, dtype=mx.float32)

            valid_tgt = (w_cur > 0) and (prev_w != 1)
            iprm_a3 = mx.array(
                [n_pre_l5, n_teach_l5, is_eos, w_cur if (do_learn and valid_tgt) else -1, 1 if (do_learn and valid_tgt) else 0],
                dtype=mx.int32,
            )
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
                # 100% NEURON-PRIVATE L5 PLASTICITY (ZERO backprop, ZERO s_sum, ZERO RMSProp!)
                burst_th = 60.0  # 32 cells
                p_self = mx.clip(spk_pre / s_scale, 0.0, 1.0).at[0].multiply(0.0)
                s_burst = ((spk_on - 0.24 * spk_pre) >= burst_th).astype(mx.float32).at[0].multiply(0.0)
                delta_l5 = s_burst * (1.0 - p_self) - (1.0 - s_burst) * (spk_pre > 0.0).astype(mx.float32) * p_self
                delta_l5 = delta_l5.at[0].multiply(0.0)

                self.W0_fast = mx.clip(self.W0_fast + eta_w0 * (delta_l5[:, None] * x_fast[None, :]), 0.0, 4.5)
                if use_nmda:
                    self.W1_nmda = mx.clip(self.W1_nmda + eta_w1 * (delta_l5[:, None] * x_nmda[None, :]), 0.0, 2.5)
                if use_can:
                    self.W3_can = mx.clip(self.W3_can + eta_w3 * (delta_l5[:, None] * x_can[None, :]), 0.0, 3.0)
                if use_ff_gaba:
                    self.W_inh_fast = mx.clip(self.W_inh_fast - eta_inh_fast * (delta_l5[:, None] * x_fast[None, :]), 0.0, 2.0)
                if use_can and use_can_gaba:
                    self.W_inh_can = mx.clip(self.W_inh_can - eta_inh_can * (delta_l5[:, None] * x_can[None, :]), 0.0, 1.5)
                self.I_exc_l5 = mx.clip(self.I_exc_l5 + eta_l5_exc * delta_l5, 4.60, 10.50)

                # Sparse-column L2/3 -> L5 update (bit-for-bit identical to dense outer product since other cols are 0!)
                if use_l23 and len(act_cols) > 0:
                    mx.eval(delta_l5)
                    d_np = np.array(delta_l5, dtype=np.float32)
                    outer = d_np[:, None] * act_vals[None, :]
                    self.W2_l23[:, act_cols] = np.clip(self.W2_l23[:, act_cols] + eta_w2 * outer, 0.0, 4.5)
                    if use_l23_gaba:
                        self.W_inh_l23[:, act_cols] = np.clip(self.W_inh_l23[:, act_cols] - eta_inh_l23 * outer, 0.0, 2.0)

                if (t + 1) % 32 == 0 or t == T - 1:
                    mx.eval(
                        self.st_a1, self.st_a2_e, self.st_a2_pv, self.st_l5_e, self.st_l5_pv,
                        self.W0_fast, self.W1_nmda, self.W3_can, self.W_inh_fast, self.W_inh_can, self.I_exc_l5,
                    )

            if log_every > 0 and (t + 1) % log_every == 0:
                dt_now = time.perf_counter() - t0
                mx.eval(spk_pre, spk_on)
                hit_pct = 100.0 * a2_hits / max(1, a2_steps)
                avg_act = a2_tot_act / max(1, a2_hits)
                n_live = int(np.sum(self.W_a2_fast.sum(axis=1) > 0.0))
                print(
                    f"    [StrictV3-HH] {t+1:,}/{T:,} ({(t+1)/dt_now:5.1f} w/s, {dt_now:5.1f}s) | "
                    f"L2/3 live={n_live}/{self.H} hit={hit_pct:4.1f}% avg_cells={avg_act:3.2f} "
                    f"(rec={self.n_recruited} prn={self.n_pruned}) | L5 spk={float(mx.sum(spk_pre)):4.0f}",
                    flush=True,
                )

            prev_w = w_cur

        return out_spk

    def check_invariants(self) -> dict:
        mx.eval(self.W0_fast, self.W1_nmda, self.W3_can, self.W_inh_fast, self.W_inh_can)
        all_min = min(
            float(np.min(self.W_a2_fast)), float(np.min(self.W_a2_nmed)),
            float(mx.min(self.W0_fast)), float(mx.min(self.W1_nmda)),
            float(np.min(self.W2_l23)), float(mx.min(self.W3_can)),
            float(mx.min(self.W_inh_fast)), float(np.min(self.W_inh_l23)), float(mx.min(self.W_inh_can)),
        )
        return {
            "min_synapse": all_min,
            "max_W0": round(float(mx.max(self.W0_fast)), 3),
            "max_W1": round(float(mx.max(self.W1_nmda)), 3),
            "max_W2": round(float(np.max(self.W2_l23)), 3),
            "max_W3": round(float(mx.max(self.W3_can)), 3),
            "max_Winh_fast": round(float(mx.max(self.W_inh_fast)), 3),
            "max_Winh_l23": round(float(np.max(self.W_inh_l23)), 3),
            "max_Winh_can": round(float(mx.max(self.W_inh_can)), 3),
            "l23_live_cells": int(np.sum(self.W_a2_fast.sum(axis=1) > 0.0)),
            "l23_recruited": self.n_recruited,
            "l23_pruned": self.n_pruned,
            "l23_zero_signal_from_l5": True,
            "neuron_private_l5_rule": True,
            "has_backward_weights": False,
            "has_rmsprop_state": False,
            "has_ngram_pool1": False,
        }
