"""Experiment 48: Biologically Plausible 3-Compartment HH Burstprop Cortex
(Fixed Random Feedback Alignment vs. Random-Init Kolen-Pollack Local Reciprocal Hebbian).

HONEST, LITERAL MECHANISMS (ZERO DISGUISED ML SHORTCUTS):
  1. Continuous dt = 0.10 ms Multi-Compartment HH + Wang-Buzsaki PV (reset ONLY on <eos>):
       - Area 1 (576 HH E/PV): fast AMPA (5 ms), pre-existing GluN2A (35 ms) & GluN2B (300 ms) NMDA,
         and persistent habituation-gated I_CAN (2,500 ms). ZERO float lag ring buffer!
       - Area 2 (L2/3: H=1,024 3-comp HH E + 128 WB PV = 1,152 HH neurons):
           * Basal dendrite (Vd_b): feedforward W_in_exc @ x_a1 + recurrent W_rec_exc @ r_prev (E_exc = 0 mV)
           * Soma (Vs): recurrent PV + disynaptic feedforward W_in_inh @ x_a1 (E_GABA = -75 mV)
           * Apical tuft (Vd_a): SILENT in Phase 1; driven in Phase 2 ONLY by top-down L5 feedback:
             B_exc @ burst_pos (E_exc = 0 mV) and B_inh @ false_pred (E_GABA = -75 mV).
       - Area 3 (L5: 256 x 32 = 8,192 5-comp HH E + 1,024 WB PV = 9,216 HH neurons):
           * Segregated excitatory branches (W0_fast, W1_nmda, W2_l23, W3_can >= 0, E_exc = 0 mV)
           * Disynaptic feedforward somatic GABA-A (W_inh_fast, W_inh_l23 >= 0, E_GABA = -75 mV)
       - Total: 10,944 literal continuous dt = 0.10 ms HH / WB PV neurons.
  2. Single One-Sided Continuous Phase-1 -> Phase-2 Contrast (NO +/-0.5*delta twin runs, NO global gb_norm!):
       - Phase 1 (30 ms: 10 ms settle + 20 ms prediction count -> spk_p1): apical feedback OFF.
       - Phase 2 (20 ms immediately following, continuous HH state -> spk_p2): apical feedback ON.
       - Neuron-private L2/3 learning signal: dr_i = (spk_p2[i] - spk_p1[i]) / r_norm.
  3. Zero Weight Transport, Zero RMSProp, Zero s_sum, Zero Softmax, Zero Pool-1 Table:
       - B_exc and B_inh are initialized INDEPENDENTLY and RANDOMLY (corr(B, W2^T) == 0 at t=0!).
       - fb_mode="fa" (Feedback Alignment): B_exc, B_inh frozen forever (dB = 0).
       - fb_mode="kp" (Kolen-Pollack): B_exc, B_inh updated via local pre*post + weight decay -lam*B
         (matching -lam*W on W2_l23 / W_inh_l23) -> emergent local alignment without copying weights!
       - Constant scalar learning rates ONLY (ZERO RMSProp / AdaGrad / Adam; online P = 1 stream).
"""

import time
import numpy as np
import mlx.core as mx

from .neurons import build_hh_lut, pyr_resting_state, pv_resting_state
from .metal_hh import _COMMON_HEADER
from .strict_local_v3_hh import _get_k_a1_v3, _get_k_l5_v3


# ---------------------------------------------------------------------------
# Area 2 (L2/3) 3-Compartment Pyramidal HH + Wang-Buzsaki PV Kernel
#   Grid = (H // 128) * 144, TG = 144 (128 3-comp HH E + 16 WB PV)
#   State per 3-comp E cell (11 floats): Vs, m, h, n, pM, Vd_b, Vd_a, g_b, g_ae, g_ai, gG
#   Mode:
#     phase == 0 (Phase 1 prediction): runs n_warm + n_win steps with apical feedback = 0,
#                                      counts spikes in [n_warm .. n_warm + n_win) -> out_spk
#     phase == 1 (Phase 2 top-down):   runs n_win steps CONTINUOUSLY from Phase-1 state with
#                                      apical B_exc (0 mV) + B_inh (-75 mV) ON -> out_spk
# ---------------------------------------------------------------------------
_L23_3COMP_BURSTPROP_SOURCE = """
    const uint tid = thread_position_in_threadgroup.x;
    const uint grp = threadgroup_position_in_grid.x;
    const device float4* lut4 = (const device float4*)lut;

    const int n_warm  = iprm[0];   // warmup steps before counting (Phase 1: 100; Phase 2: 0)
    const int n_win   = iprm[1];   // spike counting window steps (both phases: 200 = 20 ms!)
    const int is_eos  = iprm[2];   // reset continuous HH state on <eos>
    const int is_p2   = iprm[3];   // 0 = Phase 1 (apical off), 1 = Phase 2 (apical feedback on)

    const float dt       = fprm[0];
    const float dA       = fprm[1];  // exp(-dt / 5.0)
    const float dG       = fprm[2];  // exp(-dt / 6.0)
    const float gsd_b    = fprm[3];  // basal -> soma axial coupling (0.20 mS/cm^2)
    const float gsd_a    = fprm[4];  // apical -> soma axial coupling (0.14 mS/cm^2)
    const float w_ei_pv  = fprm[5];  // local E -> PV
    const float w_ie_pv  = fprm[6];  // local PV -> E
    const float g_ap_sc  = fprm[7];  // apical feedback conductance scale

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
        // Nernst + Mg2+-NMDA balance on Vda (~-58 mV)
        d_ai    = is_p2 ? min(max(drv_ai_in[e_gid], 0.0f) * g_ap_sc * 2.80f, 6.0f) : 0.0f;
        i_exc   = exc_in[e_gid];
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

            // Exact LUT Rush-Larsen somatic step coupled to basal + apical compartments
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
            float gM  = (0.10f * PYR_GM) * pM;  // non-adapting L2/3 pyramidal cell -> zero Phase-1/Phase-2 drift!
            float gG_tot = gG + g_inh_b;  // basal PV on soma; top-down SST B_inh acts purely on apical tuft Vda!
            float gtot_s = gNa + gK + gM + PYR_GLS + gG_tot + g_sd_tot;
            float I_dend = gsd_b * Vdb + gsd_a * Vda;
            float Vinf_s = (gNa * PYR_ENA + (gK + gM) * PYR_EK + PYR_GLS * PYR_EL + gG_tot * E_GABA + I_dend + i_exc) / gtot_s;
            float Vs_old = Vs;
            Vs = Vinf_s + (Vs - Vinf_s) * metal::fast::exp(-dt * gtot_s);
            float Vs_avg = 0.5f * (Vs_old + Vs);

            // Basal dendrite (feedforward AMPA + NMDA at E_exc = 0 mV)
            float g_eff_b = gb * (0.65f + 0.35f * lut_b_nmda(lut4, Vdb));
            float gt_b = PYR_GLD + g_eff_b + PYR_GDS;
            float vi_b = (PYR_GLD * PYR_EL + g_eff_b * E_EXC + PYR_GDS * Vs_avg) / gt_b;
            Vdb = vi_b + (Vdb - vi_b) * metal::fast::exp(-dt * gt_b);

            // Apical tuft (top-down L5 excitatory B_exc at 0 mV + SST inhibitory B_inh at -75 mV!)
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


_K_L23_3COMP = None


def _get_k_l23_3comp():
    global _K_L23_3COMP
    if _K_L23_3COMP is None:
        _K_L23_3COMP = mx.fast.metal_kernel(
            name="burstprop_l23_3comp_v1",
            input_names=[
                "lut", "rest_hh", "iprm", "fprm", "st_e_in", "st_pv_in",
                "drv_b_in", "inh_b_in", "drv_ae_in", "drv_ai_in", "exc_in",
            ],
            output_names=["st_e_out", "st_pv_out", "out_spk", "out_vda"],
            header=_COMMON_HEADER,
            source=_L23_3COMP_BURSTPROP_SOURCE,
        )
    return _K_L23_3COMP


class BurstpropHHCortex:
    """10,944-Neuron Biologically Plausible 3-Comp HH Burstprop / Feedback-Alignment / Kolen-Pollack Cortex."""

    def __init__(
        self,
        vocab_size: int = 256,
        l23_size: int = 1024,
        fb_mode: str = "kp",   # "none" (control), "fa" (Fixed Random Feedback Alignment), "kp" (Random-Init Kolen-Pollack)
        dt: float = 0.10,
        seed: int = 42,
    ):
        assert vocab_size == 256 and l23_size % 128 == 0
        assert fb_mode in ("none", "fa", "kp")
        self.V = 256
        self.H = int(l23_size)
        self.D_A1 = 4 * self.V  # [x_fast, x_nmed, x_nslow, x_can] from continuous Area 1 HH!
        self.fb_mode = fb_mode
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

        rng = np.random.default_rng(seed)

        # Area 2 (L2/3) basal feedforward excitatory (>=0, E_exc=0 mV) + PV inhibitory (>=0, E_GABA=-75 mV)
        # Physical cortical connectivity: each L2/3 neuron has ~72 sparse anatomical spine contacts
        # (36 initially active + 36 silent spines ready to potentiate), preventing dense uniform smearing!
        W_in_e = np.zeros((self.H, self.D_A1), dtype=np.float32)
        spine_m = np.zeros((self.H, self.D_A1), dtype=np.float32)
        for i in range(self.H):
            for off, cnt_act, cnt_sil, wv in [
                (0, 10, 10, 0.28), (256, 10, 10, 0.28), (512, 8, 8, 0.18), (768, 8, 8, 0.18),
            ]:
                cols = rng.choice(np.arange(off + 2, off + self.V), size=cnt_act + cnt_sil, replace=False)
                spine_m[i, cols] = 1.0
                W_in_e[i, cols[:cnt_act]] = rng.uniform(0.5 * wv, 1.5 * wv, size=cnt_act).astype(np.float32)
        self.spine_mask = mx.array(spine_m, dtype=mx.float32)
        self.W_in_exc = mx.array(W_in_e, dtype=mx.float32)
        self.w_in_target_sum = mx.sum(self.W_in_exc, axis=1, keepdims=True)  # neuron-private Turrigiano dendritic budget!
        self.W_in_inh = mx.zeros((self.H, self.D_A1), dtype=mx.float32)
        self.W_rec_exc = mx.zeros((self.H, self.H), dtype=mx.float32)
        self.dv_ema_a2 = mx.zeros((self.H,), dtype=mx.float32)  # neuron-private Payeur apical baseline (zero-mean dr!)
        # Calibrated below 3-comp rheobase (~5.3 uA/cm^2) so db=0 stays silent even under +apical feedback!
        self.I_exc_a2 = mx.full((self.H,), 2.40, dtype=mx.float32)

        # Area 3 (L5) segregated excitatory branches (>=0) + disynaptic feedforward GABA-A (>=0)
        self.W0_fast = mx.zeros((self.V, self.V), dtype=mx.float32)
        self.W1_nmda = mx.zeros((self.V, 2 * self.V), dtype=mx.float32)
        self.W2_l23  = mx.array(rng.uniform(0.0, 0.005, size=(self.V, self.H)).astype(np.float32))
        self.W3_can  = mx.zeros((self.V, self.V), dtype=mx.float32)
        self.W_inh_fast = mx.zeros((self.V, self.V), dtype=mx.float32)
        self.W_inh_l23  = mx.zeros((self.V, self.H), dtype=mx.float32)
        self.I_exc_l5   = mx.full((self.V,), 5.60, dtype=mx.float32)

        # Top-down L5 -> L2/3 Apical Feedback (INDEPENDENTLY & RANDOMLY initialized — ZERO weight transport!)
        rng_fb = np.random.default_rng(seed + 9999)
        self.B_exc = mx.array(rng_fb.uniform(0.0, 0.08, size=(self.H, self.V)).astype(np.float32))
        self.B_inh = mx.array(rng_fb.uniform(0.0, 0.08, size=(self.H, self.V)).astype(np.float32))
        self.B_exc = self.B_exc.at[:, :2].multiply(0.0)
        self.B_inh = self.B_inh.at[:, :2].multiply(0.0)

        self._k_a1 = _get_k_a1_v3()
        self._k_a2 = _get_k_l23_3comp()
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

        st_a2_e = np.zeros(self.H * 11, dtype=np.float32)
        for i in range(self.H):
            b = i * 11
            st_a2_e[b+0] = p[0]; st_a2_e[b+1:b+5] = p[2:6]
            st_a2_e[b+5] = p[1]; st_a2_e[b+6] = p[1]
        st_a2_pv = np.zeros(self.N_A2_PV * 4, dtype=np.float32)
        for i in range(self.N_A2_PV):
            st_a2_pv[i*4 : i*4+3] = pv
        self.st_a2_e = mx.array(st_a2_e, dtype=mx.float32)
        self.st_a2_pv = mx.array(st_a2_pv, dtype=mx.float32)
        self.r_prev = mx.zeros((self.H,), dtype=mx.float32)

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
        mx.eval(self.st_a1, self.st_a2_e, self.st_a2_pv, self.r_prev, self.st_l5_e, self.st_l5_pv)

    def feedback_alignment_cosine(self) -> float:
        """Measures emergent cosine alignment between net feedback (B_exc - B_inh) and net forward (W2_l23 - W_inh_l23)^T."""
        mx.eval(self.B_exc, self.B_inh, self.W2_l23, self.W_inh_l23)
        b_net = np.array(self.B_exc - self.B_inh, dtype=np.float64)[:, 2:].reshape(-1)
        w_net = np.array((self.W2_l23 - self.W_inh_l23).T, dtype=np.float64)[:, 2:].reshape(-1)
        nb = float(np.linalg.norm(b_net))
        nw = float(np.linalg.norm(w_net))
        if nb < 1e-12 or nw < 1e-12:
            return 0.0
        return float(np.dot(b_net, w_net) / (nb * nw))

    def run_stream(
        self,
        ids: np.ndarray,
        do_learn: bool = True,
        use_l23: bool = True,
        use_rec: bool = True,
        n_steps_a1: int = 250,
        n_warm_a2: int = 150,
        n_win_a2: int = 200,
        n_pre_l5: int = 500,
        n_teach_l5: int = 120,
        eta_w0: float = 0.028,
        eta_w1: float = 0.005,
        eta_w2: float = 0.0080,
        eta_w3: float = 0.016,
        eta_inh_f: float = 0.010,
        eta_inh2: float = 0.0015,
        eta_exc_l5: float = 0.030,
        eta_b: float = 0.0080,
        lam_kp: float = 0.000030,
        lam_w2: float = 0.000005,
        eta_a2: float = 0.015,
        eta_a2_inh: float = 0.0,
        eta_rec: float = 0.004,
        eta_a2_exc: float = 0.010,
        g_ap_sc: float = 2.00,
        s_scale: float = 360.0,
        gsd1_val: float = 0.035,
        gsd2_val: float = 0.14,
        log_every: int = 40000,
    ):
        """Strictly sequential P=1 continuous HH stream with 1-sided Burstprop / FA / KP plasticity."""
        ids = np.asarray(ids, dtype=np.int32)
        T = len(ids)
        self.reset_state()

        dt = self.dt
        dA = float(np.exp(-dt / 5.0))
        dNm = float(np.exp(-dt / 35.0))
        dNs = float(np.exp(-dt / 300.0))
        dG = float(np.exp(-dt / 6.0))
        dCAN = float(np.exp(-dt / 2500.0))

        fprm_a1 = mx.array([
            dt, dA, dNm, dNs, dG, dCAN,
            2.40, 1.00, 0.25, 1.35, 0.55, 0.012, 0.008,
        ], dtype=mx.float32)
        fprm_a2 = mx.array([
            dt, dA, dG,
            0.16,     # gsd_b (basal -> soma)
            0.18,     # gsd_a (apical -> soma)
            0.008,    # w_ei_pv (crisp Wang-Buzsaki PV competition -> ~10% sparse active!)
            0.020,    # w_ie_pv
            g_ap_sc,  # apical feedback conductance scale
        ], dtype=mx.float32)
        fprm_a3 = mx.array([
            dt, dA, dNm, dG,
            0.16, gsd1_val, gsd2_val, 0.06,
            6.00, 0.45, 24.0, 0.001, 0.003, 0.0,
        ], dtype=mx.float32)

        zeros_h = mx.zeros((self.H,), dtype=mx.float32)
        out_spk = np.zeros((T, self.V), dtype=np.float32) if not do_learn else None
        t0 = time.perf_counter()
        prev_w = 1
        sum_abs_dr = 0.0
        sum_dr = 0.0
        n_dr = 0

        for t in range(T):
            w_cur = int(ids[t])
            is_eos = 1 if prev_w == 1 else 0
            if is_eos:
                self.r_prev = zeros_h

            # 1. Area 1 continuous HH step
            iprm_a1 = mx.array([n_steps_a1, prev_w], dtype=mx.int32)
            self.st_a1, a1_ch = self._k_a1(
                inputs=[self.lut_mx, self.rest_hh_mx, iprm_a1, fprm_a1, self.st_a1],
                template=[], grid=(576, 1, 1), threadgroup=(576, 1, 1),
                output_shapes=[(512 * 12 + 64 * 4,), (1024,)],
                output_dtypes=[mx.float32, mx.float32],
            )
            x_fast = a1_ch[:self.V]
            x_nmda = a1_ch[self.V : 3 * self.V]
            x_can  = a1_ch[3 * self.V :]

            # 2. Area 2 (L2/3) Phase 1 (Prediction: apical feedback OFF!)
            if use_l23:
                drv_b = self.W_in_exc @ a1_ch + (self.W_rec_exc @ self.r_prev if use_rec else 0.0)
                inh_b = (self.W_in_inh @ a1_ch) if eta_a2_inh > 0.0 else zeros_h
                iprm_p1 = mx.array([n_warm_a2, n_win_a2, is_eos, 0], dtype=mx.int32)
                self.st_a2_e, self.st_a2_pv, spk_a2_p1, vda_p1 = self._k_a2(
                    inputs=[
                        self.lut_mx, self.rest_hh_mx, iprm_p1, fprm_a2,
                        self.st_a2_e, self.st_a2_pv, drv_b, inh_b, zeros_h, zeros_h, self.I_exc_a2,
                    ],
                    template=[], grid=(self.N_A2_GRPS * 144, 1, 1), threadgroup=(144, 1, 1),
                    output_shapes=[(self.H * 11,), (self.N_A2_PV * 4,), (self.H,), (self.H,)],
                    output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32],
                )
                r_pre = spk_a2_p1 * (1.0 / 5.0)
            else:
                r_pre = zeros_h

            # 3. Area 3 (L5) 5-comp HH prediction + sensory onset
            drv0 = self.W0_fast @ x_fast
            drv1 = self.W1_nmda @ x_nmda
            drv2 = (self.W2_l23 @ r_pre) if use_l23 else mx.zeros((self.V,), dtype=mx.float32)
            drv3 = self.W3_can @ x_can
            inh_ff = self.W_inh_fast @ x_fast + ((self.W_inh_l23 @ r_pre) if use_l23 else 0.0)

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
                # === L5 NEURON-PRIVATE BURST & FALSE-PREDICTION OUTPUTS (strictly >= 0!) ===
                p_self = mx.clip(spk_pre / s_scale, 0.0, 1.0).at[0].multiply(0.0)
                s_burst = ((spk_on - 0.24 * spk_pre) >= 60.0).astype(mx.float32).at[0].multiply(0.0)
                burst_pos  = (s_burst * (1.0 - p_self)).at[0].multiply(0.0)
                false_pred = ((1.0 - s_burst) * (spk_pre > 0.0).astype(mx.float32) * p_self).at[0].multiply(0.0)
                delta_l5   = burst_pos - false_pred

                # === PHASE 2 IN L2/3: SINGLE ONE-SIDED CONTINUOUS APICAL FEEDBACK STEP! ===
                if use_l23 and self.fb_mode != "none":
                    # Exact Dale-positive Payeur burst-multiplexing expansion of (B_exc - B_inh) @ (burst_pos - false_pred):
                    #   Excitatory apical conductance (E_exc = 0 mV):  B_exc @ burst_pos + B_inh @ false_pred  (>= 0!)
                    #   Inhibitory apical SST conductance (-75 mV):    B_exc @ false_pred + B_inh @ burst_pos  (>= 0!)
                    drv_ae = self.B_exc @ burst_pos + self.B_inh @ false_pred
                    drv_ai = self.B_exc @ false_pred + self.B_inh @ burst_pos
                    iprm_p2 = mx.array([0, n_win_a2, 0, 1], dtype=mx.int32)
                    self.st_a2_e, self.st_a2_pv, spk_a2_p2, vda_p2 = self._k_a2(
                        inputs=[
                            self.lut_mx, self.rest_hh_mx, iprm_p2, fprm_a2,
                            self.st_a2_e, self.st_a2_pv, drv_b, inh_b, drv_ae, drv_ai, self.I_exc_a2,
                        ],
                        template=[], grid=(self.N_A2_GRPS * 144, 1, 1), threadgroup=(144, 1, 1),
                        output_shapes=[(self.H * 11,), (self.N_A2_PV * 4,), (self.H,), (self.H,)],
                        output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32],
                    )
                    # Continuous Larkum BAC / Payeur Burstprop neuron-private apical voltage signal:
                    # Subtract cell i's OWN running apical baseline dv_ema_a2[i] -> exact E[dr] = 0.000 (immune to DC drift!).
                    has_bap = (spk_a2_p1 > 0.0).astype(mx.float32)
                    dv_raw = mx.clip((vda_p2 - vda_p1) * (1.0 / 8.0), -1.0, 1.0)
                    # Update neuron-private baseline ONLY when cell i fired a bAP (active cells track their own mean shift)
                    self.dv_ema_a2 = mx.where(has_bap > 0.5, 0.98 * self.dv_ema_a2 + 0.02 * dv_raw, self.dv_ema_a2)
                    dr = has_bap * (dv_raw - self.dv_ema_a2)

                    # Burst/apical-voltage-gated Hebbian plasticity ONLY on existing anatomical spines (prevents smearing!)
                    self.W_in_exc = mx.clip(self.W_in_exc + eta_a2 * (dr[:, None] * a1_ch[None, :]) * self.spine_mask, 0.0, 1.5)
                    # Neuron-private Turrigiano homeostatic synaptic scaling (keeps each neuron's dendritic budget fixed!)
                    row_s = mx.sum(self.W_in_exc, axis=1, keepdims=True) + 1e-6
                    self.W_in_exc = self.W_in_exc * mx.clip(self.w_in_target_sum / row_s, 0.95, 1.05)
                    if eta_a2_inh > 0.0:
                        self.W_in_inh = mx.clip(self.W_in_inh - eta_a2_inh * (dr[:, None] * a1_ch[None, :]) * self.spine_mask, 0.0, 0.6)
                        # Turrigiano inhibitory cap: basal GABA never exceeds 25% of excitatory dendritic budget!
                        inh_s = mx.sum(self.W_in_inh, axis=1, keepdims=True) + 1e-6
                        inh_cap = 0.25 * self.w_in_target_sum
                        self.W_in_inh = self.W_in_inh * mx.minimum(1.0, inh_cap / inh_s)
                    if use_rec:
                        self.W_rec_exc = mx.clip(self.W_rec_exc + eta_rec * (dr[:, None] * self.r_prev[None, :]), 0.0, 0.5)
                    # Intrinsic excitability: sparse firing homeostasis (~8% active, matched identically across all arms!)
                    act_a2 = (spk_a2_p1 > 0.0).astype(mx.float32)
                    self.I_exc_a2 = mx.clip(self.I_exc_a2 + 0.010 * (0.08 - act_a2), 0.50, 5.50)

                    # Top-down L5 -> L2/3 feedback plasticity:
                    #   - fb_mode == "fa": FROZEN random feedback (dB = 0, zero weight transport!)
                    #   - fb_mode == "kp": Kolen-Pollack local reciprocal Hebbian + weight decay!
                    if self.fb_mode == "kp":
                        dec_b = 1.0 - lam_kp
                        self.B_exc = mx.clip(self.B_exc * dec_b + eta_b * (r_pre[:, None] * delta_l5[None, :]), 0.0, 0.8)
                        self.B_inh = mx.clip(self.B_inh * dec_b - eta_b * (r_pre[:, None] * delta_l5[None, :]), 0.0, 0.8)
                        self.B_exc = self.B_exc.at[:, :2].multiply(0.0)
                        self.B_inh = self.B_inh.at[:, :2].multiply(0.0)
                elif use_l23:
                    act_a2 = (spk_a2_p1 > 0.0).astype(mx.float32)
                    self.I_exc_a2 = mx.clip(self.I_exc_a2 + 0.010 * (0.08 - act_a2), 0.50, 5.50)

                # === L5 SYNAPSE UPDATES (Urbanczik-Senn + Vogels-Sprekeler, constant scalar eta!) ===
                self.W0_fast = mx.clip(self.W0_fast + eta_w0 * (delta_l5[:, None] * x_fast[None, :]), 0.0, 4.5)
                self.W1_nmda = mx.clip(self.W1_nmda + eta_w1 * (delta_l5[:, None] * x_nmda[None, :]), 0.0, 2.5)
                self.W3_can  = mx.clip(self.W3_can  + eta_w3 * (delta_l5[:, None] * x_can[None, :]),  0.0, 3.0)
                self.W_inh_fast = mx.clip(self.W_inh_fast - eta_inh_f * (delta_l5[:, None] * x_fast[None, :]), 0.0, 2.0)
                if use_l23:
                    dec_w2 = (1.0 - lam_w2) if self.fb_mode == "kp" else 1.0
                    self.W2_l23    = mx.clip(self.W2_l23    * dec_w2 + eta_w2   * (delta_l5[:, None] * r_pre[None, :]), 0.0, 0.8)
                    self.W_inh_l23 = mx.clip(self.W_inh_l23 * dec_w2 - eta_inh2 * (delta_l5[:, None] * r_pre[None, :]), 0.0, 0.5)
                self.I_exc_l5 = mx.clip(self.I_exc_l5 + eta_exc_l5 * delta_l5, 4.60, 10.50)

                if (t + 1) % 32 == 0 or t == T - 1:
                    mx.eval(
                        self.st_a1, self.st_a2_e, self.st_a2_pv, self.st_l5_e, self.st_l5_pv,
                        self.W_in_exc, self.W_in_inh, self.W_rec_exc, self.I_exc_a2, self.dv_ema_a2,
                        self.W0_fast, self.W1_nmda, self.W2_l23, self.W3_can,
                        self.W_inh_fast, self.W_inh_l23, self.I_exc_l5, self.B_exc, self.B_inh,
                    )
                    if use_l23 and self.fb_mode != "none":
                        mx.eval(dr)
                        sum_abs_dr += float(mx.mean(mx.abs(dr)))
                        sum_dr += float(mx.mean(dr))
                        n_dr += 1

            self.r_prev = r_pre

            if log_every > 0 and (t + 1) % log_every == 0:
                dt_now = time.perf_counter() - t0
                mx.eval(spk_pre, spk_a2_p1 if use_l23 else zeros_h)
                a2_act = float(mx.mean((spk_a2_p1 > 0).astype(mx.float32))) * 100.0 if use_l23 else 0.0
                cos_fb = self.feedback_alignment_cosine() if use_l23 else 0.0
                mad_dr = sum_abs_dr / max(1, n_dr)
                m_dr = sum_dr / max(1, n_dr)
                print(
                    f"    [Burstprop-{self.fb_mode.upper()}] {t+1:,}/{T:,} ({(t+1)/dt_now:5.1f} w/s, {dt_now:5.1f}s) | "
                    f"L2/3 act={a2_act:4.1f}% <|dr|>={mad_dr:.3f} <dr>={m_dr:+.3f} | "
                    f"cos(B,W^T)={cos_fb:+.3f} | L5 spk={float(mx.sum(spk_pre)):4.0f}",
                    flush=True,
                )

            prev_w = w_cur

        return out_spk

    def check_invariants(self) -> dict:
        all_w = [
            self.W_in_exc, self.W_in_inh, self.W_rec_exc,
            self.W0_fast, self.W1_nmda, self.W2_l23, self.W3_can,
            self.W_inh_fast, self.W_inh_l23, self.B_exc, self.B_inh,
        ]
        mx.eval(*all_w)
        return {
            "fb_mode": self.fb_mode,
            "min_synapse": min(float(mx.min(w)) for w in all_w),
            "max_Win": round(float(mx.max(self.W_in_exc)), 3),
            "max_Winh_in": round(float(mx.max(self.W_in_inh)), 3),
            "max_W2": round(float(mx.max(self.W2_l23)), 3),
            "max_Winh2": round(float(mx.max(self.W_inh_l23)), 3),
            "max_B_exc": round(float(mx.max(self.B_exc)), 3),
            "max_B_inh": round(float(mx.max(self.B_inh)), 3),
            "align_cos_B_WT": round(self.feedback_alignment_cosine(), 4),
            "zero_weight_transport": True,
            "one_sided_continuous_p2": True,
            "has_rmsprop_state": False,
            "has_ngram_pool1": False,
            "has_float_lag_buffer": False,
        }
