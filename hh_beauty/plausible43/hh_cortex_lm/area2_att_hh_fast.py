"""Fast Parallel-Reader Continuous dt = 0.10 ms Area 2 Two-Pass HH + Lookback & Salient-Word Re-Input Cortex.

ANNOTATION (Separate, Annotated, Reversible Module — Does NOT modify existing working files):
  Extends the validated `FastArea2EchoHHCortex` (`area2_echo_hh_fast.py`) with the Exp 36b-verified
  biologically faithful mechanisms, all executed in continuous dt = 0.10 ms Traub-Miles HH +
  Wang-Buzsaki PV spikes with runtime-selectable `P` readers (`P = 1` strictly sequential OR `P = 16/32`
  parallel readers, and bit-exact parallel-story Eval):

  1. Real 2-Pass Continuous dt = 0.10 ms HH Timing:
       - Pass 1 (0..10 ms, 100 steps @ dt = 0.10 ms): 1,024 L2/3_2 HH pyramidal cells integrate basal
         recent-word + fading-trace + Area 1 L2/3_1 I_CAN story-trace (`q_st`) drive -> real HH spike rate `h1`.
       - Covert Lookback / Word-Reinput Selection (at t = 10 ms, ZERO softmax, 100% Dale >= 0):
           * Time-Cell Lookback (`lookback_mode = 'learned_tc'` or `'fixed_tc'` control):
             Log-spaced cortical/hippocampal delay ring buffer of past real L2/3_2 HH states `h2`
             at delays [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64] (cleared at <eos>). Two Dale selector
             cells (INDEX, BREADTH) read real Pass-1 HH `h1` and form a non-exponential quadratic bump
             `[1 - ((k - mu)/sg)^2]_+` with PV linear normalization (ZERO softmax!), feeding retrieved
             context `rr_tc` into L2/3_2 dendrites through gentle zero-start synapses (`Wrp, Wrm >= 0`).
           * Novelty-Gated Salient-Word Re-Input (`use_salient = True`):
             Local synaptic depression `hab[w]` + inverse baseline rate `rho_base[w]` (ZERO hardcoded
             stopwords!) admits novel/salient story words into a 24-slot buffer storing `(w_m, e_m, h2_m)`.
             Query `q_att = (Wqp - Wqm) @ h1` + learned `sal[w_m]` picks top-3 earlier salient words via
             PV k-WTA (ZERO softmax!) and re-inputs `(e_m, h2_m)` into L2/3_2 through gentle zero-start
             synapses (`Waep, Waem, Wahp, Wahm >= 0`).
       - Pass 2 (10..50 ms, 400 steps @ dt = 0.10 ms): 1,024 L2/3_2 HH E integrate the re-inputted drive
         (`h2`) and project to 2,048 L5_2 staggered-rheobase HH E + 64 WB PV HH interneurons -> real
         Pool 2 spike counts `r_v`.
       - Phase 2 (Target onset echo): apical target burst vs predicted echo drives real L2/3_2 HH
         contrast `dh`; returning echo passes through ZERO-START reciprocal feedback twins (`BWr`, `BWae`,
         `BWah`, `BW`, `BQ` — identical local updates, ZERO weight copying!) so every delay/word slot
         computes its own local usefulness `use_m` and fading-trace `E` echo reaches earlier words.

  Strict Biological Invariants:
    - Continuous dt = 0.10 ms Traub-Miles HH + Wang-Buzsaki PV ODEs (exact LUT parity with neurons.py)
    - 100% Dale's Law (ALL synaptic matrices >= 0)
    - ZERO softmax anywhere (divisive PV linear normalization + quadratic bump / k-WTA only)
    - ZERO backprop, ZERO weight copying (`max|Q-BQ| == 0`, `max|Wr-BWr| == 0`, `max|Wae-BWae| == 0`)
    - ZERO hardcoded word/stopword/gender labels
    - ZERO hippocampus (paused per user direction)
"""

import numpy as np
import mlx.core as mx

from .neurons import SYN_PARAMS, build_hh_lut, pyr_resting_state, pv_resting_state
from .area2_echo_hh import (
    _ECHO_HEADER,
    H_L23, N_TWIN_L23, V_L5, N_STAG_L5, NI_L5, D_FEAT, N_LAG, N_TR, DU_IN, TG_ECHO,
)


_ATT_HEADER = _ECHO_HEADER + f"""
constant int H_L23 = {H_L23};
constant int N_TWIN_L23 = {N_TWIN_L23};
constant int V_L5 = {V_L5};
constant int N_STAG_L5 = {N_STAG_L5};
constant int NI_L5 = {NI_L5};
constant int TG_ECHO = {TG_ECHO};
"""


_L23_PASS1_HH_SOURCE = """
    // Kernel 1 (6 buffers): Pass-1 L2/3_2 Continuous dt = 0.10 ms HH (10 ms = 100 steps, 1,024 HH E/reader).
    // Grid = (P * 256, 1, 1), Threadgroup = (256, 1, 1).
    const uint tid = thread_position_in_threadgroup.x;
    const uint r   = threadgroup_position_in_grid.x;
    const device float4* lut4 = (const device float4*)lut;

    const int n_steps_p1 = iprm[0];   // e.g. 100 steps = 10 ms at dt = 0.10 ms
    const float dt       = fprm[0];
    const float l23_gain = fprm[1];
    const float l23_i0   = fprm[2];
    const float l23_r1mx = fprm[3];

    const float Vs_rest = rest_hh[0];
    const float m_rest  = rest_hh[1];
    const float h_rest  = rest_hh[2];
    const float n_rest  = rest_hh[3];
    const float pM_rest = rest_hh[4];

    float a_h = a_h_in[(int)r * H_L23 + (int)tid];
    int spk = 0;
    for (int tw = 0; tw < N_TWIN_L23; tw++) {
        float tw_off = ((float)tw - 1.5f) * 0.55f;
        float I_in = l23_i0 + tw_off + l23_gain * a_h;
        if (I_in > 1.3f) {
            float Vs = Vs_rest, m = m_rest, h = h_rest, n = n_rest, pM = pM_rest;
            for (int k = 0; k < n_steps_p1; k++) {
                if (hh_pyr_step_gaba(lut4, Vs, m, h, n, pM, I_in, 0.0f, dt)) spk++;
            }
        }
    }
    out_h1[(int)r * H_L23 + (int)tid] = clamp((float)spk / l23_r1mx, 0.0f, 1.25f);
"""


_L23_L5_PASS2_ECHO_HH_SOURCE = """
    // Kernel 2 (14 inputs, 4 outputs = 18 buffers << 31 Metal limit):
    // Pass-2 L2/3_2 HH (1,024 E) + L5_2 Staggered-Rheobase HH (2,048 E) + 64 WB PV HH
    // + Phase-2 Apical Target Echo Contrast at dt = 0.10 ms!
    // Grid = (P * 256, 1, 1), Threadgroup = (256, 1, 1).
    const uint tid = thread_position_in_threadgroup.x;
    const uint r   = threadgroup_position_in_grid.x;
    const device float4* lut4 = (const device float4*)lut;

    const int n_steps   = iprm[0];   // e.g. 400 steps = 40 ms at dt = 0.10 ms
    const int do_learn  = iprm[1];
    const int use_story = iprm[2];

    const float dt       = fprm[0];
    const float echo_sc  = fprm[1];
    const float eps_pv   = fprm[2];
    const float l23_gain = fprm[3];
    const float l23_i0   = fprm[4];
    const float l23_rmax = fprm[5];
    const float l5_gain  = fprm[6];
    const float l5_irheo = fprm[7];
    const float l5_span  = fprm[8];
    const float st_gain  = fprm[9];
    const float dA_pv    = fprm[10];
    const float dG_pv    = fprm[11];
    const float w_ei_l5  = fprm[12];
    const float w_ie_l5  = fprm[13];
    const float r_ceil   = fprm[14];
    const float th0_l5   = fprm[15];

    threadgroup float tg_h[H_L23];
    threadgroup float tg_p2_act[V_L5];
    threadgroup float tg_red[TG_ECHO];
    threadgroup atomic_int nE_l5[4];
    threadgroup atomic_int nI_l5[4];

    if (tid == 0u) {
        for (int s = 0; s < 4; s++) {
            atomic_store_explicit(&nE_l5[s], 0, memory_order_relaxed);
            atomic_store_explicit(&nI_l5[s], 0, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float Vs_rest  = rest_hh[0];
    const float m_rest   = rest_hh[1];
    const float h_rest   = rest_hh[2];
    const float n_rest   = rest_hh[3];
    const float pM_rest  = rest_hh[4];
    const float Vpv_rest = rest_hh[5];
    const float hpv_rest = rest_hh[6];
    const float npv_rest = rest_hh[7];

    const int v_row_q = (int)tid * H_L23;
    const bool is_pv = (tid < (uint)NI_L5);
    const float pv_ibg = is_pv ? (0.10f + 0.08f * ((float)tid / (float)NI_L5)) : 0.0f;

    const int w0 = cur_ids[r];
    const float valid_r = valid_in[r];
    const float a_h = a_h_tot[(int)r * H_L23 + (int)tid];

    // === 1. PASS 2: L2/3_2 REAL CONTINUOUS dt=0.10 ms HH (1,024 E/reader) ===
    int spk_l23 = 0;
    for (int tw = 0; tw < N_TWIN_L23; tw++) {
        float tw_off = ((float)tw - 1.5f) * 0.55f;
        float I_in = l23_i0 + tw_off + l23_gain * a_h;
        if (I_in > 1.3f) {
            float Vs = Vs_rest, m = m_rest, h = h_rest, n = n_rest, pM = pM_rest;
            for (int k = 0; k < n_steps; k++) {
                if (hh_pyr_step_gaba(lut4, Vs, m, h, n, pM, I_in, 0.0f, dt)) spk_l23++;
            }
        }
    }
    float h_rate = clamp((float)spk_l23 / l23_rmax, 0.0f, 1.25f);
    tg_h[tid] = h_rate;
    out_h[(int)r * H_L23 + (int)tid] = h_rate;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // === 2. PASS 2: L5_2 STAGGERED-RHEOBASE HH + WB PV INHIBITION (2,048 E + 64 PV/reader) ===
    float z_v = bp_in[tid] - bm_in[tid];
    for (int j = 0; j < H_L23; j++) {
        float hj = tg_h[j];
        if (hj > 1e-5f) z_v += (Qp_in[v_row_q + j] - Qm_in[v_row_q + j]) * hj;
    }
    if (use_story == 1 && tid >= 2u) {
        z_v += st_gain * story_drive[(int)r * V_L5 + (int)tid];
    }

    float I_sig = (tid > 0u) ? (l5_gain * z_v) : -10.0f;
    float e_Vs[N_STAG_L5], e_m[N_STAG_L5], e_h[N_STAG_L5], e_n[N_STAG_L5], e_pM[N_STAG_L5], e_I[N_STAG_L5];
    int n_act_e = 0;
    for (int stg = 0; stg < N_STAG_L5; stg++) {
        float u_s = (float)stg / (float)(N_STAG_L5 - 1);
        float th_off = th0_l5 + l5_span * u_s * u_s;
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
    out_l5_spk[(int)r * V_L5 + (int)tid] = r_v;

    // Divisive PV linear normalization across L5_2 pool (ZERO softmax!)
    tg_red[tid] = (tid > 0u) ? (r_v + eps_pv) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) tg_red[tid] += tg_red[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float z_sum = max(tg_red[0], 1e-6f);
    float p2_v = (tid > 0u) ? ((r_v + eps_pv) / z_sum) : 0.0f;
    tg_p2_act[tid] = (r_v > 0.0f) ? p2_v : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // === 3. PHASE 2 (ONSET TARGET y = w0): LOCAL APICAL ECHO CONTRAST ===
    float e_v = 0.0f;
    float dh_j = 0.0f;
    if (do_learn == 1 && w0 > 0 && valid_r > 0.5f) {
        if ((int)tid == w0) {
            float ceil_gate = clamp(1.0f - r_v / r_ceil, 0.0f, 1.0f);
            e_v = (1.0f - p2_v) * ceil_gate;
        } else if (tid > 0u && r_v > 0.0f) {
            e_v = -p2_v;
        }

        float a_p1 = 0.0f;
        for (int v = 1; v < V_L5; v++) {
            float pv = tg_p2_act[v];
            if (pv > 1e-6f) {
                int idx_vq = v * H_L23 + (int)tid;
                a_p1 += pv * (BQp_in[idx_vq] - BQm_in[idx_vq]);
            }
        }
        int idx_y = w0 * H_L23 + (int)tid;
        float a_p2 = BQp_in[idx_y] - BQm_in[idx_y];

        int spk_p1 = 0, spk_p2 = 0;
        for (int tw = 0; tw < N_TWIN_L23; tw++) {
            float tw_off = ((float)tw - 1.5f) * 0.55f;
            float I1 = l23_i0 + tw_off + l23_gain * (a_h + echo_sc * a_p1);
            float I2 = l23_i0 + tw_off + l23_gain * (a_h + echo_sc * a_p2);
            if (I1 > 1.3f) {
                float Vs = Vs_rest, m = m_rest, h = h_rest, n = n_rest, pM = pM_rest;
                for (int k = 0; k < n_steps; k++) {
                    if (hh_pyr_step_gaba(lut4, Vs, m, h, n, pM, I1, 0.0f, dt)) spk_p1++;
                }
            }
            if (I2 > 1.3f) {
                float Vs = Vs_rest, m = m_rest, h = h_rest, n = n_rest, pM = pM_rest;
                for (int k = 0; k < n_steps; k++) {
                    if (hh_pyr_step_gaba(lut4, Vs, m, h, n, pM, I2, 0.0f, dt)) spk_p2++;
                }
            }
        }
        float hp1 = clamp((float)spk_p1 / l23_rmax, 0.0f, 1.25f);
        float hp2 = clamp((float)spk_p2 / l23_rmax, 0.0f, 1.25f);
        dh_j = (hp2 - hp1) / echo_sc;
    }

    out_err[(int)r * V_L5 + (int)tid] = e_v;
    out_dh[(int)r * H_L23 + (int)tid] = dh_j;
"""


_PASS1_KERNEL = None
_PASS2_KERNEL = None


def _get_pass1_kernel():
    global _PASS1_KERNEL
    if _PASS1_KERNEL is None:
        _PASS1_KERNEL = mx.fast.metal_kernel(
            name="area2_att_l23_pass1_hh",
            input_names=["lut", "rest_hh", "iprm", "fprm", "a_h_in"],
            output_names=["out_h1"],
            header=_ATT_HEADER,
            source=_L23_PASS1_HH_SOURCE,
        )
    return _PASS1_KERNEL


def _get_pass2_kernel():
    global _PASS2_KERNEL
    if _PASS2_KERNEL is None:
        _PASS2_KERNEL = mx.fast.metal_kernel(
            name="area2_att_l23_l5_pass2_echo_hh",
            input_names=[
                "lut", "rest_hh", "iprm", "fprm",
                "a_h_tot", "story_drive", "cur_ids", "valid_in",
                "Qp_in", "Qm_in", "BQp_in", "BQm_in", "bp_in", "bm_in",
            ],
            output_names=["out_h", "out_l5_spk", "out_err", "out_dh"],
            header=_ATT_HEADER,
            source=_L23_L5_PASS2_ECHO_HH_SOURCE,
        )
    return _PASS2_KERNEL


def _dale_step_mx(Wp: mx.array, Wm: mx.array, dW: mx.array, cap: float | None = None):
    """Apply signed local delta to Dale E/I synapse pair (W+, W- >= 0) with mutual cancellation."""
    Wp_n = Wp + mx.maximum(dW, 0.0)
    Wm_n = Wm + mx.maximum(-dW, 0.0)
    mn = mx.minimum(Wp_n, Wm_n)
    Wp_n = Wp_n - mn
    Wm_n = Wm_n - mn
    if cap is not None:
        Wp_n = mx.minimum(Wp_n, cap)
        Wm_n = mx.minimum(Wm_n, cap)
    return Wp_n, Wm_n


class FastArea2AttHHCortex:
    """Two-Pass Continuous dt = 0.10 ms HH Area 2 Cortex with:
      - Area 1 L2/3_1 I_CAN story-trace projection into L2/3_2 (`use_qst`)
      - Fading-trace L4_2 echo (`use_tr_echo`)
      - Learned Time-Cell Log-Delay Lookback (`lookback_mode in ('none', 'fixed_tc', 'learned_tc')`)
      - Learned Novelty-Gated Salient-Word Re-Input Attention (`use_salient`)
      - Runtime-selectable `P` readers (`P = 1` strictly sequential OR `P = 16/32` parallel)
    """

    DELAYS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)
    RING_L = 72
    K_HIST = 20
    M_SAL = 24
    K_TOP = 3

    def __init__(
        self,
        vocab_size: int = 256,
        dt: float = 0.10,
        seed: int = 32,
        use_qst: bool = True,
        use_tr_echo: bool = True,
        lookback_mode: str = "learned_tc",   # 'none', 'fixed_tc', 'learned_tc'
        use_salient: bool = False,
    ):
        assert vocab_size == V_L5
        assert lookback_mode in ("none", "fixed_tc", "learned_tc")
        self.V = vocab_size
        self.dt = float(dt)
        self.use_qst = bool(use_qst)
        self.use_tr_echo = bool(use_tr_echo)
        self.lookback_mode = str(lookback_mode)
        self.use_salient = bool(use_salient)

        self.lut_mx = mx.array(build_hh_lut(self.dt), dtype=mx.float32)
        p_rest = pyr_resting_state()
        pv_rest = pv_resting_state()
        self.rest_hh_mx = mx.array(
            [p_rest[0], p_rest[2], p_rest[3], p_rest[4], p_rest[5], pv_rest[0], pv_rest[1], pv_rest[2]],
            dtype=mx.float32,
        )
        self.dA_pv = float(np.exp(-self.dt / SYN_PARAMS.tau_AMPA))
        self.dG_pv = float(np.exp(-self.dt / SYN_PARAMS.tau_GABA))

        self.alphas_np = np.array([0.50, 0.22, 0.08, 0.025], dtype=np.float32)
        self.alphas_mx = mx.array(self.alphas_np, dtype=mx.float32)
        tw_np = np.zeros((self.K_HIST, N_TR), dtype=np.float32)
        for ti in range(N_TR):
            al = self.alphas_np[ti]
            for k in range(self.K_HIST):
                tw_np[k, ti] = al * ((1.0 - al) ** k)
        self.tw_mx = mx.array(tw_np, dtype=mx.float32)
        self.delays_np = np.array(self.DELAYS, dtype=np.int32)
        self.delays_mx = mx.array(self.delays_np, dtype=mx.int32)
        self.ndl = len(self.DELAYS)
        self.k_idx_mx = mx.arange(self.ndl, dtype=mx.float32)

        rng = np.random.default_rng(seed)
        Ep = rng.uniform(0.0, 0.12, size=(self.V, D_FEAT)).astype(np.float32)
        Em = rng.uniform(0.0, 0.12, size=(self.V, D_FEAT)).astype(np.float32)
        Ep[:2] = 0.0; Em[:2] = 0.0
        sc_w = np.float32(1.0 / np.sqrt(DU_IN))
        Wp = rng.uniform(0.0, 1.5 * sc_w, size=(H_L23, DU_IN)).astype(np.float32)
        Wm = rng.uniform(0.0, 1.5 * sc_w, size=(H_L23, DU_IN)).astype(np.float32)

        # Core Area 2 Dale E/I synapses (all >= 0, zero-start reciprocal feedback!)
        self.Ep = mx.array(Ep); self.Em = mx.array(Em)
        self.Wp = mx.array(Wp); self.Wm = mx.array(Wm)
        self.BWp = mx.zeros_like(self.Wp); self.BWm = mx.zeros_like(self.Wm)
        self.Qp = mx.zeros((self.V, H_L23), dtype=mx.float32)
        self.Qm = mx.zeros((self.V, H_L23), dtype=mx.float32)
        self.BQp = mx.zeros_like(self.Qp); self.BQm = mx.zeros_like(self.Qm)
        self.cp = mx.zeros((H_L23,), dtype=mx.float32); self.cm = mx.zeros((H_L23,), dtype=mx.float32)
        self.bp = mx.full((self.V,), 0.35, dtype=mx.float32); self.bm = mx.zeros((self.V,), dtype=mx.float32)

        self.vE = mx.full((self.V, D_FEAT), 1e-4, dtype=mx.float32)
        self.vW = mx.full((H_L23, DU_IN), 1e-4, dtype=mx.float32)
        self.vQ = mx.full((self.V, H_L23), 1e-4, dtype=mx.float32)
        self.vc = mx.full((H_L23,), 1e-4, dtype=mx.float32)
        self.vb = mx.full((self.V,), 1e-4, dtype=mx.float32)

        # Area 1 L2/3_1 I_CAN story-trace q_st -> L2/3_2 synapses (Dale >= 0, gentle zero-start)
        self.Wsp = mx.zeros((H_L23, self.V), dtype=mx.float32)
        self.Wsm = mx.zeros((H_L23, self.V), dtype=mx.float32)
        self.vWs = mx.full((H_L23, self.V), 1e-3, dtype=mx.float32)

        # Time-Cell Lookback synapses (Dale >= 0, ZERO-START reciprocal feedback BWrp, BWrm!)
        self.Wrp = mx.zeros((H_L23, H_L23), dtype=mx.float32)
        self.Wrm = mx.zeros((H_L23, H_L23), dtype=mx.float32)
        self.BWrp = mx.zeros_like(self.Wrp); self.BWrm = mx.zeros_like(self.Wrm)
        self.vWr = mx.full((H_L23, H_L23), 1e-3, dtype=mx.float32)
        # Dale selector cells (INDEX mu, BREADTH sg)
        self.amu_p = mx.zeros((H_L23,), dtype=mx.float32); self.amu_m = mx.zeros((H_L23,), dtype=mx.float32)
        self.asg_p = mx.zeros((H_L23,), dtype=mx.float32); self.asg_m = mx.zeros((H_L23,), dtype=mx.float32)
        self.bmu = mx.array(-0.4, dtype=mx.float32)
        self.bsg = mx.array(0.5, dtype=mx.float32)

        # Novelty-Gated Salient-Word Re-Input Attention (Dale >= 0, ZERO-START reciprocal feedback!)
        self.Waep = mx.zeros((H_L23, D_FEAT), dtype=mx.float32)
        self.Waem = mx.zeros((H_L23, D_FEAT), dtype=mx.float32)
        self.BWaep = mx.zeros_like(self.Waep); self.BWaem = mx.zeros_like(self.Waem)
        self.vWae = mx.full((H_L23, D_FEAT), 1e-3, dtype=mx.float32)
        self.Wahp = mx.zeros((H_L23, H_L23), dtype=mx.float32)
        self.Wahm = mx.zeros((H_L23, H_L23), dtype=mx.float32)
        self.BWahp = mx.zeros_like(self.Wahp); self.BWahm = mx.zeros_like(self.Wahm)
        self.vWah = mx.full((H_L23, H_L23), 1e-3, dtype=mx.float32)
        Wqp = rng.uniform(0.0, 0.04, size=(D_FEAT, H_L23)).astype(np.float32)
        Wqm = rng.uniform(0.0, 0.04, size=(D_FEAT, H_L23)).astype(np.float32)
        self.Wqp = mx.array(Wqp); self.Wqm = mx.array(Wqm)
        self.vWq = mx.full((D_FEAT, H_L23), 1e-3, dtype=mx.float32)
        sal = np.full(self.V, 0.25, dtype=np.float32); sal[:2] = 0.0
        self.sal = mx.array(sal)
        self.rho_base = np.full(self.V, 1.0 / self.V, dtype=np.float32)

        self._p1_kern = _get_pass1_kernel()
        self._p2_kern = _get_pass2_kernel()

    def _run_pass1_hh(self, a_h_base: mx.array, n_steps_p1: int, l23_gain: float, l23_i0: float, l23_r1mx: float) -> mx.array:
        P = int(a_h_base.shape[0])
        iprm = mx.array([n_steps_p1], dtype=mx.int32)
        fprm = mx.array([self.dt, l23_gain, l23_i0, l23_r1mx], dtype=mx.float32)
        (h1,) = self._p1_kern(
            inputs=[self.lut_mx, self.rest_hh_mx, iprm, fprm, a_h_base.reshape(-1)],
            template=[],
            grid=(P * TG_ECHO, 1, 1),
            threadgroup=(TG_ECHO, 1, 1),
            output_shapes=[(P, H_L23)],
            output_dtypes=[mx.float32],
        )
        return h1

    def _run_pass2_hh(
        self,
        a_h_tot: mx.array,
        story_drive: mx.array,
        cur_ids: mx.array,
        valid_in: mx.array,
        do_learn: bool,
        use_story: bool,
        n_steps: int,
        echo_sc: float,
        eps_pv: float,
        l23_gain: float,
        l23_i0: float,
        l23_rmax: float,
        l5_gain: float,
        l5_irheo: float,
        l5_span: float,
        st_gain: float,
        w_ei_l5: float,
        w_ie_l5: float,
        r_ceil: float,
        th0_l5: float,
    ):
        P = int(a_h_tot.shape[0])
        iprm = mx.array([n_steps, 1 if do_learn else 0, 1 if use_story else 0], dtype=mx.int32)
        fprm = mx.array([
            self.dt, echo_sc, eps_pv,
            l23_gain, l23_i0, l23_rmax,
            l5_gain, l5_irheo, l5_span, st_gain,
            self.dA_pv, self.dG_pv, w_ei_l5, w_ie_l5,
            r_ceil, th0_l5,
        ], dtype=mx.float32)
        out_h, out_spk, out_err, out_dh = self._p2_kern(
            inputs=[
                self.lut_mx, self.rest_hh_mx, iprm, fprm,
                a_h_tot.reshape(-1), story_drive.reshape(-1), cur_ids, valid_in,
                self.Qp.reshape(-1), self.Qm.reshape(-1),
                self.BQp.reshape(-1), self.BQm.reshape(-1),
                self.bp, self.bm,
            ],
            template=[],
            grid=(P * TG_ECHO, 1, 1),
            threadgroup=(TG_ECHO, 1, 1),
            output_shapes=[(P, H_L23), (P, V_L5), (P, V_L5), (P, H_L23)],
            output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32],
        )
        return out_h, out_spk, out_err, out_dh

    def _run_readers(
        self,
        prev1_mat: np.ndarray,    # [S, P]
        cur_mat: np.ndarray,      # [S, P]
        valid_mat: np.ndarray,    # [S, P]
        story_mat: np.ndarray | None,   # [S, P, V]
        qst_mat: np.ndarray | None,     # [S, P, V]
        do_learn: bool,
        n_steps: int = 400,
        n_steps_p1: int = 100,
        echo_sc: float = 0.45,
        eps_pv: float = 0.06,
        l23_gain: float = 5.0,
        l23_i0: float = 5.2,
        l23_rmax: float = 38.0,
        l5_gain: float = 4.2,
        l5_irheo: float = 1.85,
        l5_span: float = 18.0,
        st_gain: float = 1.0,
        w_ei_l5: float = 0.005,
        w_ie_l5: float = 0.0000,
        r_ceil: float = 96.0,
        th0_l5: float = 0.05,
        lr_q: float = 0.055,
        lr_w: float = 0.045,
        lr_e: float = 0.045,
        lr_qs: float = 0.014,
        lr_ret: float = 0.007,
        lr_sel: float = 0.04,
        lr_q_att: float = 0.010,
        q_cap: float = 1.20,
        vleak: float = 50000.0,
        return_outputs: bool = False,
    ):
        S, P = prev1_mat.shape
        use_story = (story_mat is not None)
        use_qst_now = self.use_qst and (qst_mat is not None)
        use_tc = (self.lookback_mode in ("fixed_tc", "learned_tc"))
        need_pass1 = (use_tc or self.use_salient)
        l23_r1mx = l23_rmax * (float(n_steps_p1) / float(n_steps))

        # Per-reader causal state (cleared independently at <eos> == 1!)
        hist_np = np.full((P, self.K_HIST), -1, dtype=np.int32)
        tr_p = mx.zeros((P, N_TR, D_FEAT), dtype=mx.float32)
        tr_m = mx.zeros((P, N_TR, D_FEAT), dtype=mx.float32)

        # Time-cell ring buffer of past real L2/3_2 HH states `h2`: [P, RING_L, H]
        ring_h = mx.zeros((P, self.RING_L, H_L23), dtype=mx.float32)
        rpos = np.zeros(P, dtype=np.int32)
        npos = np.zeros(P, dtype=np.int32)
        tc_mu_sum = 0.0; tc_sg_sum = 0.0; tc_cnt = 0

        # Salient-word buffer (only novelty-gated non-habituated words, per reader!)
        hab_np = np.ones((P, self.V), dtype=np.float32)
        sal_w = np.full((P, self.M_SAL), -1, dtype=np.int32)
        sal_t = np.zeros((P, self.M_SAL), dtype=np.int32)
        sal_h = np.zeros((P, self.M_SAL, H_L23), dtype=np.float32)
        sal_n = np.zeros(P, dtype=np.int32)
        prev_w = np.full(P, -1, dtype=np.int32)
        prev_h_np = np.zeros((P, H_L23), dtype=np.float32)
        sal_admitted = 0; sal_total = 0

        rec_f = float(1.0 - float(P) / vleak)
        inv_P = np.float32(1.0 / float(P))
        zero_st = mx.zeros((P, V_L5), dtype=mx.float32)
        p_idx_mx = mx.arange(P, dtype=mx.int32)[:, None]

        # Precompute net matrices at eval for speed
        if not do_learn:
            E_net_ev = self.Ep - self.Em
            W_net_ev = self.Wp - self.Wm
            c_net_ev = self.cp - self.cm
            Ws_net_ev = self.Wsp - self.Wsm
            Wr_net_ev = self.Wrp - self.Wrm
            amu_ev = self.amu_p - self.amu_m
            asg_ev = self.asg_p - self.asg_m
            Wae_net_ev = self.Waep - self.Waem
            Wah_net_ev = self.Wahp - self.Wahm
            Wq_net_ev = self.Wqp - self.Wqm
            mx.eval(E_net_ev, W_net_ev, c_net_ev, Ws_net_ev, Wr_net_ev, amu_ev, asg_ev, Wae_net_ev, Wah_net_ev, Wq_net_ev)
            E_ev_np = np.array(E_net_ev, dtype=np.float32)
            sal_np = np.array(self.sal, dtype=np.float32)

        out_spk = np.zeros((S, P, V_L5), dtype=np.float32) if return_outputs else None
        out_h   = np.zeros((S, P, H_L23), dtype=np.float32) if return_outputs else None
        sal_examples = []

        for s in range(S):
            w1_row = prev1_mat[s]
            w0_row = cur_mat[s]
            val_row = valid_mat[s]
            is_eos = (w1_row == 1)

            # 1. Update causal history, hab, salient buffer, and ring resets on <eos>
            for r in range(P):
                if is_eos[r]:
                    hist_np[r, :] = -1
                    rpos[r] = 0; npos[r] = 0
                    sal_w[r, :] = -1; sal_n[r] = 0
                    prev_w[r] = -1; prev_h_np[r, :] = 0.0
                else:
                    if self.use_salient and prev_w[r] > 1:
                        pw = int(prev_w[r])
                        sal_total += 1
                        nov = float(hab_np[r, pw]) / (1.0 + 55.0 * float(self.rho_base[pw]))
                        if nov > 0.28:
                            sal_admitted += 1
                            sal_w[r, 1:] = sal_w[r, :-1]; sal_w[r, 0] = pw
                            sal_t[r, 1:] = sal_t[r, :-1]; sal_t[r, 0] = s - 1
                            sal_h[r, 1:] = sal_h[r, :-1]; sal_h[r, 0] = prev_h_np[r]
                            sal_n[r] = min(self.M_SAL, int(sal_n[r]) + 1)
                    hist_np[r, 1:] = hist_np[r, :-1]
                    hist_np[r, 0] = w1_row[r]
                    if self.use_salient and w1_row[r] > 1:
                        hab_np[r] = np.minimum(1.0, hab_np[r] + 0.005 * (1.0 - hab_np[r]))
                        hab_np[r, int(w1_row[r])] = max(0.05, hab_np[r, int(w1_row[r])] * 0.45)

            if do_learn and self.use_salient:
                for r in range(P):
                    w0_r = int(w0_row[r])
                    if w0_r > 0 and val_row[r] > 0.5:
                        self.rho_base *= 0.999
                        self.rho_base[w0_r] += 0.001

            # 2. Update 4 slow NMDA fading traces & assemble u_net [P, DU_IN] on GPU
            w1_safe = np.where(w1_row > 1, w1_row, 0).astype(np.int32)
            w1_valid_mx = mx.array((w1_row > 1).astype(np.float32))[:, None, None]
            not_eos_mx = mx.array((~is_eos).astype(np.float32))[:, None, None]
            w1_mx = mx.array(w1_safe, dtype=mx.int32)
            al_b = self.alphas_mx[None, :, None]
            ep_w = self.Ep[w1_mx][:, None, :]
            em_w = self.Em[w1_mx][:, None, :]
            tr_p = not_eos_mx * (tr_p * (1.0 - al_b * w1_valid_mx) + (al_b * w1_valid_mx) * ep_w)
            tr_m = not_eos_mx * (tr_m * (1.0 - al_b * w1_valid_mx) + (al_b * w1_valid_mx) * em_w)

            E_cur = (self.Ep - self.Em) if do_learn else E_net_ev
            lag_ids = hist_np[:, :N_LAG]  # [P, 4]
            lag_safe = np.where(lag_ids > 1, lag_ids, 0).astype(np.int32)
            lag_mask = mx.array((lag_ids > 1).astype(np.float32))[:, :, None]
            lag_feats = (E_cur[mx.array(lag_safe, dtype=mx.int32)] * lag_mask).reshape(P, N_LAG * D_FEAT)
            u_net = mx.concatenate([lag_feats, (tr_p - tr_m).reshape(P, N_TR * D_FEAT)], axis=1)

            # Basal L2/3_2 drive (+ Area 1 L2/3_1 I_CAN story-entity trace q_st!)
            if do_learn:
                a_h_base = u_net @ (self.Wp - self.Wm).T + (self.cp - self.cm)[None, :]
            else:
                a_h_base = u_net @ W_net_ev.T + c_net_ev[None, :]

            q_cur_mx = None
            if use_qst_now:
                q_cur_mx = mx.array(qst_mat[s], dtype=mx.float32)  # [P, V]
                if do_learn:
                    a_h_base = a_h_base + q_cur_mx @ (self.Wsp - self.Wsm).T
                else:
                    a_h_base = a_h_base + q_cur_mx @ Ws_net_ev.T

            # 3. PASS 1: Real 10 ms continuous dt = 0.10 ms L2/3_2 HH -> h1, then Lookback / Salient Re-Input!
            a_h_tot = a_h_base
            h1_mx = None
            rr_tc_mx = None; wk_tc_mx = None; mu_tc_mx = None; sg_tc_mx = None; avail_tc_mx = None
            has_tc_any = False
            u_ae_mx = None; u_ah_mx = None; sal_meta = None

            if need_pass1:
                h1_mx = self._run_pass1_hh(a_h_base, n_steps_p1, l23_gain, l23_i0, l23_r1mx)

            if use_tc:
                # Delay availability per reader: [P, NDL]
                npos_mx = mx.array(npos, dtype=mx.int32)[:, None]
                avail_tc_mx = (self.delays_mx[None, :] <= npos_mx).astype(mx.float32)
                has_tc_mx = (mx.sum(avail_tc_mx, axis=1, keepdims=True) > 0.5).astype(mx.float32)
                has_tc_any = bool(np.any(npos > 0))
                if has_tc_any:
                    if self.lookback_mode == "fixed_tc":
                        mu_tc_mx = mx.full((P, 1), 4.0, dtype=mx.float32)
                        sg_tc_mx = mx.full((P, 1), 2.5, dtype=mx.float32)
                    else:
                        amu_net = (self.amu_p - self.amu_m) if do_learn else amu_ev
                        asg_net = (self.asg_p - self.asg_m) if do_learn else asg_ev
                        a1 = self.bmu + (h1_mx @ amu_net)[:, None]
                        a2 = self.bsg + (h1_mx @ asg_net)[:, None]
                        # Bounded piecewise-linear selector firing rates (ZERO exp / ZERO softmax!)
                        s1 = mx.clip(0.5 + 0.25 * a1, 0.02, 0.98)
                        s2 = mx.clip(0.5 + 0.25 * a2, 0.02, 0.98)
                        mu_tc_mx = float(self.ndl - 1) * s1
                        sg_tc_mx = 0.8 + 3.2 * s2
                    dist = (self.k_idx_mx[None, :] - mu_tc_mx) / sg_tc_mx
                    raw_w = (mx.maximum(0.0, 1.0 - dist * dist) + 0.02) * avail_tc_mx
                    wk_tc_mx = raw_w / mx.maximum(mx.sum(raw_w, axis=1, keepdims=True), 1e-6)
                    rpos_mx = mx.array(rpos, dtype=mx.int32)[:, None]
                    idxs_mx = (rpos_mx - self.delays_mx[None, :]) % self.RING_L  # [P, NDL]
                    # Gather ring_h[p, idxs_mx[p, k], :] -> [P, NDL, H]
                    h_dly = ring_h[p_idx_mx, idxs_mx]
                    rr_tc_mx = mx.sum(wk_tc_mx[:, :, None] * h_dly, axis=1) * has_tc_mx  # [P, H]
                    if do_learn:
                        a_h_tot = a_h_tot + rr_tc_mx @ (self.Wrp - self.Wrm).T
                    else:
                        a_h_tot = a_h_tot + rr_tc_mx @ Wr_net_ev.T
                        if np.any(npos > 0):
                            mx.eval(mu_tc_mx, sg_tc_mx)
                            m_np = np.array(mu_tc_mx[:, 0]); g_np = np.array(sg_tc_mx[:, 0])
                            msk = (npos > 0)
                            tc_mu_sum += float(m_np[msk].sum()); tc_sg_sum += float(g_np[msk].sum()); tc_cnt += int(msk.sum())

            if self.use_salient and np.any(sal_n > 0):
                # Novelty-gated salient-word top-3 PV k-WTA re-input (ZERO softmax!)
                if do_learn:
                    mx.eval(h1_mx, E_cur, self.Wqp, self.Wqm, self.sal)
                    E_np_cur = np.array(E_cur, dtype=np.float32)
                    sal_np_cur = np.array(self.sal, dtype=np.float32)
                    q_att_np = np.array(h1_mx @ (self.Wqp - self.Wqm).T, dtype=np.float32)
                else:
                    mx.eval(h1_mx)
                    E_np_cur = E_ev_np
                    sal_np_cur = sal_np
                    q_att_np = np.array(h1_mx @ Wq_net_ev.T, dtype=np.float32)
                h1_np = np.array(h1_mx, dtype=np.float32)

                u_ae_np = np.zeros((P, D_FEAT), dtype=np.float32)
                u_ah_np = np.zeros((P, H_L23), dtype=np.float32)
                sal_meta = []
                for r in range(P):
                    sn = int(sal_n[r])
                    if sn <= 0:
                        sal_meta.append(None)
                        continue
                    ages = s - sal_t[r, :sn]
                    vidx = np.nonzero(ages >= 3)[0]
                    if len(vidx) == 0:
                        sal_meta.append(None)
                        continue
                    sl_ids = sal_w[r, vidx]
                    sl_E = E_np_cur[sl_ids]
                    sl_H = sal_h[r, vidx]
                    sl_dec = np.exp(-ages[vidx].astype(np.float32) / 64.0)
                    sc_raw = np.maximum(0.0, sl_E @ q_att_np[r] + sal_np_cur[sl_ids]) * sl_dec
                    L = len(sl_ids)
                    k_use = min(self.K_TOP, L)
                    top_i = np.argpartition(-sc_raw, k_use - 1)[:k_use]
                    a_att = np.zeros(L, dtype=np.float32)
                    tv = sc_raw[top_i]
                    s_tv = float(tv.sum())
                    a_att[top_i] = (tv / s_tv) if s_tv > 1e-6 else (1.0 / k_use)
                    u_ae_np[r] = a_att @ sl_E
                    u_ah_np[r] = a_att @ sl_H
                    sal_meta.append((sl_ids, sl_E, sl_H, sl_dec, h1_np[r]))
                    if not do_learn and len(sal_examples) < 12 and int(w0_row[r]) > 1:
                        order = top_i[np.argsort(-a_att[top_i])]
                        picked = [(int(sl_ids[j]), int(ages[vidx[j]]), round(float(a_att[j]), 2)) for j in order]
                        sal_examples.append((int(w1_row[r]), int(w0_row[r]), picked))
                u_ae_mx = mx.array(u_ae_np, dtype=mx.float32)
                u_ah_mx = mx.array(u_ah_np, dtype=mx.float32)
                if do_learn:
                    a_h_tot = a_h_tot + u_ae_mx @ (self.Waep - self.Waem).T + u_ah_mx @ (self.Wahp - self.Wahm).T
                else:
                    a_h_tot = a_h_tot + u_ae_mx @ Wae_net_ev.T + u_ah_mx @ Wah_net_ev.T

            # 4. PASS 2 + PHASE 2 ECHO: Real 40 ms continuous dt = 0.10 ms L2/3_2 + L5_2 + WB PV HH!
            st_cur_mx = mx.array(story_mat[s], dtype=mx.float32) if use_story else zero_st
            cur_mx = mx.array(w0_row, dtype=mx.int32)
            val_mx = mx.array(val_row, dtype=mx.float32)

            h2_mx, spk_mx, err_mx, dh_mx = self._run_pass2_hh(
                a_h_tot, st_cur_mx, cur_mx, val_mx,
                do_learn=do_learn, use_story=use_story,
                n_steps=n_steps, echo_sc=echo_sc, eps_pv=eps_pv,
                l23_gain=l23_gain, l23_i0=l23_i0, l23_rmax=l23_rmax,
                l5_gain=l5_gain, l5_irheo=l5_irheo, l5_span=l5_span,
                st_gain=st_gain, w_ei_l5=w_ei_l5, w_ie_l5=w_ie_l5,
                r_ceil=r_ceil, th0_l5=th0_l5,
            )

            # 5. Local Dale E/I plasticity updates (ZERO backprop, ZERO weight copying!)
            if do_learn:
                # L5_2 Q+/Q- and zero-start BQ+/BQ- + bias b+/b-
                gQ = (err_mx.T @ h2_mx) * inv_P
                self.vQ = self.vQ * rec_f + gQ * gQ
                dQ = lr_q * gQ / (mx.sqrt(self.vQ) + 1e-4)
                self.Qp, self.Qm = _dale_step_mx(self.Qp, self.Qm, dQ, cap=q_cap)
                self.BQp, self.BQm = _dale_step_mx(self.BQp, self.BQm, dQ, cap=q_cap)

                gb = mx.mean(err_mx, axis=0)
                self.vb = self.vb * rec_f + gb * gb
                db = lr_q * gb / (mx.sqrt(self.vb) + 1e-4)
                self.bp, self.bm = _dale_step_mx(self.bp, self.bm, db, cap=2.5)

                # Local echo back to L4_2 before updating BW
                gu_mx = dh_mx @ (self.BWp - self.BWm)

                # q_st -> L2/3_2 update
                if use_qst_now:
                    gWs = (dh_mx.T @ q_cur_mx) * inv_P
                    self.vWs = self.vWs * rec_f + gWs * gWs
                    dWs = lr_qs * gWs / (mx.sqrt(self.vWs) + 1e-3)
                    self.Wsp, self.Wsm = _dale_step_mx(self.Wsp, self.Wsm, dWs, cap=1.0)

                # Time-Cell Lookback update (gentle lr_ret, zero-start BWrp/BWrm, local usefulness!)
                if use_tc and has_tc_any:
                    gr_mx = dh_mx @ (self.BWrp - self.BWrm)  # [P, H]
                    gWr = (dh_mx.T @ rr_tc_mx) * inv_P
                    self.vWr = self.vWr * rec_f + gWr * gWr
                    dWr = lr_ret * gWr / (mx.sqrt(self.vWr) + 1e-3)
                    self.Wrp, self.Wrm = _dale_step_mx(self.Wrp, self.Wrm, dWr, cap=1.0)
                    self.BWrp, self.BWrm = _dale_step_mx(self.BWrp, self.BWrm, dWr, cap=1.0)
                    if self.lookback_mode == "learned_tc":
                        # Local delay usefulness: u_k = ring_h[d_k] . gr
                        u_k = mx.sum(h_dly * gr_mx[:, None, :], axis=2)          # [P, NDL]
                        u_bar = mx.sum(wk_tc_mx * u_k, axis=1, keepdims=True)    # [P, 1]
                        adv = (u_k - u_bar) * avail_tc_mx
                        diff_k = self.k_idx_mx[None, :] - mu_tc_mx
                        dm = mx.sum(wk_tc_mx * adv * diff_k, axis=1, keepdims=True) / (sg_tc_mx * sg_tc_mx)
                        ds = mx.sum(wk_tc_mx * adv * (diff_k * diff_k), axis=1, keepdims=True) / (sg_tc_mx * sg_tc_mx * sg_tc_mx)
                        g1 = mx.clip(lr_sel * dm * float(self.ndl - 1) * 0.25, -0.05, 0.05) * has_tc_mx
                        g2 = mx.clip(lr_sel * ds * 3.2 * 0.25, -0.05, 0.05) * has_tc_mx
                        d_amu = mx.mean(g1 * h1_mx, axis=0)
                        d_asg = mx.mean(g2 * h1_mx, axis=0)
                        self.amu_p, self.amu_m = _dale_step_mx(self.amu_p, self.amu_m, d_amu, cap=2.0)
                        self.asg_p, self.asg_m = _dale_step_mx(self.asg_p, self.asg_m, d_asg, cap=2.0)
                        self.bmu = mx.clip(self.bmu + mx.mean(g1), -2.0, 2.0)
                        self.bsg = mx.clip(self.bsg + mx.mean(g2), -2.0, 2.0)

                # Salient-Word Re-Input update (ALL-slot usefulness, gentle lr_ret!)
                if self.use_salient and sal_meta is not None:
                    g_ae_mx = dh_mx @ (self.BWaep - self.BWaem)
                    g_ah_mx = dh_mx @ (self.BWahp - self.BWahm)
                    gWae = (dh_mx.T @ u_ae_mx) * inv_P
                    self.vWae = self.vWae * rec_f + gWae * gWae
                    dWae = lr_ret * gWae / (mx.sqrt(self.vWae) + 1e-3)
                    self.Waep, self.Waem = _dale_step_mx(self.Waep, self.Waem, dWae, cap=1.0)
                    self.BWaep, self.BWaem = _dale_step_mx(self.BWaep, self.BWaem, dWae, cap=1.0)

                    gWah = (dh_mx.T @ u_ah_mx) * inv_P
                    self.vWah = self.vWah * rec_f + gWah * gWah
                    dWah = lr_ret * gWah / (mx.sqrt(self.vWah) + 1e-3)
                    self.Wahp, self.Wahm = _dale_step_mx(self.Wahp, self.Wahm, dWah, cap=1.0)
                    self.BWahp, self.BWahm = _dale_step_mx(self.BWahp, self.BWahm, dWah, cap=1.0)

                    mx.eval(g_ae_mx, g_ah_mx, self.sal)
                    g_ae_np = np.array(g_ae_mx, dtype=np.float32)
                    g_ah_np = np.array(g_ah_mx, dtype=np.float32)
                    sal_upd = np.array(self.sal, dtype=np.float32)
                    gWq_np = np.zeros((D_FEAT, H_L23), dtype=np.float32)
                    n_s_act = 0
                    for r in range(P):
                        meta_r = sal_meta[r]
                        if meta_r is None:
                            continue
                        sl_ids, sl_E, sl_H, sl_dec, h1_r = meta_r
                        use_m = (sl_E @ g_ae_np[r]) + (sl_H @ g_ah_np[r])
                        adv = (use_m - float(use_m.mean())) * sl_dec
                        np.add.at(sal_upd, sl_ids, 0.015 * adv)
                        q_tgt = adv @ sl_E
                        gWq_np += np.outer(q_tgt, h1_r)
                        n_s_act += 1
                    if n_s_act > 0:
                        sal_upd = np.clip(sal_upd, 0.0, 2.5); sal_upd[:2] = 0.0
                        self.sal = mx.array(sal_upd, dtype=mx.float32)
                        gWq_mx = mx.array(gWq_np * inv_P, dtype=mx.float32)
                        self.vWq = self.vWq * rec_f + gWq_mx * gWq_mx
                        dWq = lr_q_att * gWq_mx / (mx.sqrt(self.vWq) + 1e-3)
                        self.Wqp, self.Wqm = _dale_step_mx(self.Wqp, self.Wqm, dWq, cap=1.5)

                # Core W+/W- and zero-start BW+/BW- + c+/c-
                gW = (dh_mx.T @ u_net) * inv_P
                self.vW = self.vW * rec_f + gW * gW
                dW = lr_w * gW / (mx.sqrt(self.vW) + 1e-4)
                self.Wp, self.Wm = _dale_step_mx(self.Wp, self.Wm, dW, cap=1.5)
                self.BWp, self.BWm = _dale_step_mx(self.BWp, self.BWm, dW, cap=1.5)

                gc = mx.mean(dh_mx, axis=0)
                self.vc = self.vc * rec_f + gc * gc
                dc = lr_w * gc / (mx.sqrt(self.vc) + 1e-4)
                self.cp, self.cm = _dale_step_mx(self.cp, self.cm, dc, cap=2.0)

                # L4_2 Ep/Em update (immediate lags + optional fading-trace eligibility echo!)
                ge_accum = mx.zeros((self.V, D_FEAT), dtype=mx.float32)
                for k in range(N_LAG):
                    ids_k = hist_np[:, k]
                    msk_k = (ids_k > 1).astype(np.float32)
                    if np.any(msk_k > 0.5):
                        ids_safe = np.where(ids_k > 1, ids_k, 0).astype(np.int32)
                        gk = gu_mx[:, k * D_FEAT : (k + 1) * D_FEAT] * mx.array(msk_k)[:, None]
                        ge_accum = ge_accum.at[mx.array(ids_safe, dtype=mx.int32)].add(gk)
                if self.use_tr_echo:
                    # Fading-trace echo back to past K_HIST words via precomputed TW[k, ti]
                    gu_tr = gu_mx[:, N_LAG * D_FEAT :].reshape(P, N_TR, D_FEAT)  # [P, 4, D]
                    # Compute [P, K_HIST, D] = einsum('kt,ptd->pkd', TW, gu_tr)
                    ge_hist = mx.einsum("kt,ptd->pkd", self.tw_mx, gu_tr)
                    h_mask = mx.array((hist_np > 1).astype(np.float32))[:, :, None]
                    h_safe = mx.array(np.where(hist_np > 1, hist_np, 0).astype(np.int32))
                    ge_accum = ge_accum.at[h_safe.reshape(-1)].add((ge_hist * h_mask).reshape(-1, D_FEAT))

                ge_accum = ge_accum * inv_P
                act_e = (mx.sum(mx.abs(ge_accum), axis=1, keepdims=True) > 1e-9).astype(mx.float32)
                self.vE = self.vE * (1.0 - (1.0 - rec_f) * act_e) + ge_accum * ge_accum
                dE = (lr_e * ge_accum / (mx.sqrt(self.vE) + 1e-4)) * act_e
                self.Ep, self.Em = _dale_step_mx(self.Ep, self.Em, dE, cap=1.5)
                self.Ep = self.Ep.at[:2].multiply(0.0); self.Em = self.Em.at[:2].multiply(0.0)

            # 6. Push real Pass-2 HH h2 into Time-Cell ring buffer & prev_h for Salient buffer!
            if use_tc:
                wr_idx = mx.array(rpos % self.RING_L, dtype=mx.int32)
                ring_h[mx.arange(P, dtype=mx.int32), wr_idx] = h2_mx
                rpos += 1
                npos += 1

            if self.use_salient:
                mx.eval(h2_mx)
                prev_h_np = np.array(h2_mx, dtype=np.float32)
                prev_w = w1_row.copy()

            if return_outputs:
                mx.eval(spk_mx, h2_mx)
                out_spk[s] = np.array(spk_mx, dtype=np.float32)
                out_h[s] = np.array(h2_mx, dtype=np.float32)
            elif (s + 1) % 32 == 0 or s == S - 1:
                eval_list = [tr_p, tr_m, self.Ep, self.Em, self.Wp, self.Wm, self.BWp, self.BWm,
                             self.Qp, self.Qm, self.BQp, self.BQm, self.cp, self.cm, self.bp, self.bm,
                             self.vE, self.vW, self.vQ, self.vc, self.vb]
                if use_qst_now:
                    eval_list.extend([self.Wsp, self.Wsm, self.vWs])
                if use_tc:
                    eval_list.extend([ring_h, self.Wrp, self.Wrm, self.BWrp, self.BWrm, self.vWr,
                                      self.amu_p, self.amu_m, self.asg_p, self.asg_m, self.bmu, self.bsg])
                if self.use_salient:
                    eval_list.extend([self.Waep, self.Waem, self.BWaep, self.BWaem, self.vWae,
                                      self.Wahp, self.Wahm, self.BWahp, self.BWahm, self.vWah,
                                      self.Wqp, self.Wqm, self.vWq, self.sal])
                mx.eval(*eval_list)

        info = {
            "tc_mu": tc_mu_sum / max(1, tc_cnt),
            "tc_sg": tc_sg_sum / max(1, tc_cnt),
            "sal_pct": 100.0 * sal_admitted / max(1, sal_total),
            "sal_examples": sal_examples,
        }
        return out_spk, out_h, info

    def train_stream(
        self,
        ids: np.ndarray,
        story_drive_all: np.ndarray | None = None,
        q_st_all: np.ndarray | None = None,
        n_readers: int = 16,
        **step_kwargs,
    ):
        """Train on `ids` using `n_readers` concurrent readers (`n_readers=1` = strictly sequential!)."""
        ids = np.asarray(ids, dtype=np.int32)
        T = len(ids)
        P = int(n_readers)
        eos_pos = np.nonzero(ids == 1)[0]
        starts = np.concatenate([[0], eos_pos[:-1] + 1]) if len(eos_pos) > 0 else np.array([0])
        ends = np.concatenate([eos_pos + 1, [T]]) if len(eos_pos) > 0 and eos_pos[-1] < T - 1 else (eos_pos + 1)
        n_st = len(starts)

        if P == 1 or n_st < P:
            P = 1
            prev1_mat = np.concatenate([[1], ids[:-1]])[:, None]
            cur_mat = ids[:, None]
            valid_mat = np.ones((T, 1), dtype=np.float32); valid_mat[0, 0] = 0.0
            st_mat = story_drive_all[:, None, :] if story_drive_all is not None else None
            q_mat = q_st_all[:, None, :] if q_st_all is not None else None
            self._run_readers(prev1_mat, cur_mat, valid_mat, st_mat, q_mat, do_learn=True, return_outputs=False, **step_kwargs)
            return

        # Partition whole stories across P readers with matched lengths (zero split stories!)
        chunks_ids = [[] for _ in range(P)]
        chunks_st = [[] for _ in range(P)] if story_drive_all is not None else None
        chunks_q = [[] for _ in range(P)] if q_st_all is not None else None
        lens = np.zeros(P, dtype=np.int64)
        for si in range(n_st):
            a, b = int(starts[si]), int(ends[si])
            r = int(np.argmin(lens))
            chunks_ids[r].append(ids[a:b])
            if chunks_st is not None: chunks_st[r].append(story_drive_all[a:b])
            if chunks_q is not None: chunks_q[r].append(q_st_all[a:b])
            lens[r] += (b - a)

        S = int(lens.max())
        prev1_mat = np.ones((S, P), dtype=np.int32)
        cur_mat = np.zeros((S, P), dtype=np.int32)
        valid_mat = np.zeros((S, P), dtype=np.float32)
        st_mat = np.zeros((S, P, self.V), dtype=np.float32) if story_drive_all is not None else None
        q_mat = np.zeros((S, P, self.V), dtype=np.float32) if q_st_all is not None else None

        for r in range(P):
            seq = np.concatenate(chunks_ids[r])
            Lr = len(seq)
            prev1_mat[0, r] = 1
            if Lr > 1: prev1_mat[1:Lr, r] = seq[:-1]
            cur_mat[:Lr, r] = seq
            valid_mat[1:Lr, r] = 1.0
            if st_mat is not None: st_mat[:Lr, r] = np.concatenate(chunks_st[r], axis=0)
            if q_mat is not None: q_mat[:Lr, r] = np.concatenate(chunks_q[r], axis=0)

        self._run_readers(prev1_mat, cur_mat, valid_mat, st_mat, q_mat, do_learn=True, return_outputs=False, **step_kwargs)

    def eval_stream_parallel_stories(
        self,
        ids: np.ndarray,
        story_drive_all: np.ndarray | None = None,
        q_st_all: np.ndarray | None = None,
        batch_stories: int = 32,
        **step_kwargs,
    ):
        """Bit-exact parallel-story Eval (stories are strictly independent; identical to batch=1!)."""
        ids = np.asarray(ids, dtype=np.int32)
        T = len(ids)
        eos_pos = np.nonzero(ids == 1)[0]
        starts = np.concatenate([[0], eos_pos[:-1] + 1]) if len(eos_pos) > 0 else np.array([0])
        ends = np.concatenate([eos_pos + 1, [T]]) if len(eos_pos) > 0 and eos_pos[-1] < T - 1 else (eos_pos + 1)
        n_st = len(starts)

        out_spk = np.zeros((T, self.V), dtype=np.float32)
        out_h = np.zeros((T, H_L23), dtype=np.float32)
        tc_mu_all = []; tc_sg_all = []; sal_pct_all = []; sal_ex_all = []

        for b0 in range(0, n_st, batch_stories):
            b1 = min(n_st, b0 + batch_stories)
            B = b1 - b0
            slens = [int(ends[i] - starts[i]) for i in range(b0, b1)]
            S = max(slens)
            prev1_mat = np.ones((S, B), dtype=np.int32)
            cur_mat = np.zeros((S, B), dtype=np.int32)
            valid_mat = np.zeros((S, B), dtype=np.float32)
            st_mat = np.zeros((S, B, self.V), dtype=np.float32) if story_drive_all is not None else None
            q_mat = np.zeros((S, B, self.V), dtype=np.float32) if q_st_all is not None else None

            for j, si in enumerate(range(b0, b1)):
                a, b = int(starts[si]), int(ends[si])
                Lj = b - a
                seq = ids[a:b]
                prev1_mat[0, j] = 1
                if Lj > 1: prev1_mat[1:Lj, j] = seq[:-1]
                cur_mat[:Lj, j] = seq
                valid_mat[1:Lj, j] = 1.0
                if st_mat is not None: st_mat[:Lj, j] = story_drive_all[a:b]
                if q_mat is not None: q_mat[:Lj, j] = q_st_all[a:b]

            spk_b, h_b, info_b = self._run_readers(
                prev1_mat, cur_mat, valid_mat, st_mat, q_mat,
                do_learn=False, return_outputs=True, **step_kwargs,
            )
            for j, si in enumerate(range(b0, b1)):
                a, b = int(starts[si]), int(ends[si])
                Lj = b - a
                out_spk[a:b] = spk_b[:Lj, j]
                out_h[a:b] = h_b[:Lj, j]
            if info_b["tc_mu"] > 0:
                tc_mu_all.append(info_b["tc_mu"]); tc_sg_all.append(info_b["tc_sg"])
            if info_b["sal_pct"] > 0:
                sal_pct_all.append(info_b["sal_pct"])
            sal_ex_all.extend(info_b["sal_examples"])

        info = {
            "tc_mu": float(np.mean(tc_mu_all)) if tc_mu_all else 0.0,
            "tc_sg": float(np.mean(tc_sg_all)) if tc_sg_all else 0.0,
            "sal_pct": float(np.mean(sal_pct_all)) if sal_pct_all else 0.0,
            "sal_examples": sal_ex_all[:12],
        }
        return out_spk, out_h, info

    def check_invariants(self) -> dict:
        """Verify ZERO weight copying (Q==BQ, Wr==BWr, Wae==BWae, Wah==BWah) and Dale >= 0."""
        d_q = float(mx.max(mx.abs(self.Qp - self.BQp)) + mx.max(mx.abs(self.Qm - self.BQm)))
        d_wr = float(mx.max(mx.abs(self.Wrp - self.BWrp)) + mx.max(mx.abs(self.Wrm - self.BWrm)))
        d_wae = float(mx.max(mx.abs(self.Waep - self.BWaep)) + mx.max(mx.abs(self.Waem - self.BWaem)))
        d_wah = float(mx.max(mx.abs(self.Wahp - self.BWahp)) + mx.max(mx.abs(self.Wahm - self.BWahm)))
        all_syn = [
            self.Ep, self.Em, self.Wp, self.Wm, self.BWp, self.BWm,
            self.Qp, self.Qm, self.BQp, self.BQm, self.Wsp, self.Wsm,
            self.Wrp, self.Wrm, self.BWrp, self.BWrm,
            self.Waep, self.Waem, self.BWaep, self.BWaem,
            self.Wahp, self.Wahm, self.BWahp, self.BWahm,
            self.Wqp, self.Wqm, self.sal, self.amu_p, self.amu_m, self.asg_p, self.asg_m,
        ]
        min_syn = min(float(mx.min(x)) for x in all_syn)
        return {
            "max_q_bq_diff": d_q,
            "max_wr_bwr_diff": d_wr,
            "max_wae_bwae_diff": d_wae,
            "max_wah_bwah_diff": d_wah,
            "min_synapse": min_syn,
        }

    def save_weights(self, path: str):
        np.savez(
            path,
            Ep=np.array(self.Ep), Em=np.array(self.Em),
            Wp=np.array(self.Wp), Wm=np.array(self.Wm),
            BWp=np.array(self.BWp), BWm=np.array(self.BWm),
            Qp=np.array(self.Qp), Qm=np.array(self.Qm),
            BQp=np.array(self.BQp), BQm=np.array(self.BQm),
            cp=np.array(self.cp), cm=np.array(self.cm),
            bp=np.array(self.bp), bm=np.array(self.bm),
            Wsp=np.array(self.Wsp), Wsm=np.array(self.Wsm),
            Wrp=np.array(self.Wrp), Wrm=np.array(self.Wrm),
            BWrp=np.array(self.BWrp), BWrm=np.array(self.BWrm),
            amu_p=np.array(self.amu_p), amu_m=np.array(self.amu_m),
            asg_p=np.array(self.asg_p), asg_m=np.array(self.asg_m),
            bmu=np.array(self.bmu), bsg=np.array(self.bsg),
            Waep=np.array(self.Waep), Waem=np.array(self.Waem),
            BWaep=np.array(self.BWaep), BWaem=np.array(self.BWaem),
            Wahp=np.array(self.Wahp), Wahm=np.array(self.Wahm),
            BWahp=np.array(self.BWahp), BWahm=np.array(self.BWahm),
            Wqp=np.array(self.Wqp), Wqm=np.array(self.Wqm),
            sal=np.array(self.sal), rho_base=self.rho_base,
        )

    def load_weights(self, path: str):
        z = np.load(path)
        for k in (
            "Ep", "Em", "Wp", "Wm", "BWp", "BWm", "Qp", "Qm", "BQp", "BQm", "cp", "cm", "bp", "bm",
            "Wsp", "Wsm", "Wrp", "Wrm", "BWrp", "BWrm", "amu_p", "amu_m", "asg_p", "asg_m", "bmu", "bsg",
            "Waep", "Waem", "BWaep", "BWaem", "Wahp", "Wahm", "BWahp", "BWahm", "Wqp", "Wqm", "sal",
        ):
            if k in z:
                setattr(self, k, mx.array(z[k], dtype=mx.float32))
        if "rho_base" in z:
            self.rho_base = z["rho_base"].astype(np.float32)
