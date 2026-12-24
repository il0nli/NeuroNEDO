"""p43_cortex: copy of hh-cortex Exp 43 (bac_q6_hh_cortex.py) with switchable feedback pathways.

What is happening here, in plain words:
  The original model sends each output cell's error back to the hidden cells through feedback synapses (BQ)
  that are a perfect copy of the forward synapses (Q). This file keeps everything else identical and lets us
  swap that one pathway for biologically plausible versions:
    - fb_mode 'exact'  : original (zero start, identical updates -> perfect copy)
    - fb_mode 'fa'     : random fixed feedback (feedback alignment)
    - fb_mode 'kp'     : random start, then the same local update as the forward synapse (Kolen-Pollack, no decay)
    - fb_rate_sd/fb_noise : each feedback synapse has its own fixed rate multiplier and per-step noise
    - sleep_* : offline "sleep" bouts - hidden cells fire independent noise, output cells answer through Q,
                feedback synapses learn Hebbian (output rate deviation x hidden noise) with decay, forward frozen
    - cf_* : climbing-fibre style teaching - instead of a small graded nudge, a cell whose error crosses its own
             threshold gets one strong all-or-none depolarising input (on- or off-unit of its push-pull pair)
    - freeze_e : word-feature table E does not learn (removes the hidden->input feedback pathway)
  Each cell/synapse uses only its own signals; the only extra numbers logged are alignment diagnostics.
"""
"""Larkum BAC-Firing 2-Compartment L2/3_2 + Spiking Hebbian Induction Head + 64-Cell Q6 Quartic L5_2
Continuous dt = 0.10 ms Hodgkin-Huxley Cortical Language Model (Exp 43 — GPT-2 PPL Barrier Breaker!).

ANNOTATION (Separate, Annotated, Reversible Module — Does NOT modify existing working files):
  Ports our Exp 42b breakthrough (-3.10 PPL on Pool 2 alone, beating the non-BAC softmax ceiling with
  ZERO softmax!) directly into 100% literal continuous dt = 0.10 ms Traub-Miles HH spikes:

  1. Two-Compartment Larkum (2013) BAC-Firing L2/3_2 (8 * H literal Traub-Miles HH neurons/reader):
       - Basal HH compartment (`4 * H` HH E): integrates 8 ordered word lags + 6 slow NMDA traces +
         1-step local recurrence `h_{t-1}` (ZERO BPTT!) + story-entity trace `q_st` -> real HH rate `h_b`.
       - Apical Ca2+-plateau HH compartment (`4 * H` HH E): integrates full contextual drive + `q_st`
         -> real HH plateau gate `h_a`.
       - BAC Coincidence Output: `h = h_b * h_a` (exact multiplicative dendritic gating in real HH spikes!).
       - Phase-2 Target Echo is physically simulated in dt = 0.10 ms HH spikes for BOTH compartments
         (`dh_b` gated by `h_a`, `dh_a` gated by `h_b`) via zero-start reciprocal feedback (`BQ`, `BWb`, `BWa`).

  2. Biophysical Spiking Hebbian Induction Head (`M_ind` in L5_2 — Olsson et al. 2022, 100% local!):
       - Within each story (cleared at <eos>), local pre x post STP binds sparse quadratic NMDA keys
         `k_ind = [WK_ind @ [lag0, lag1, h]]_+^2` (96-dim) to arriving word `w_t`:
             M_ind <- 0.985 * M_ind + onehot(w_t) (x) k_ind^T,   Z_ind <- 0.985 * Z_ind + k_ind
       - Retrieves exact in-context `[A, B] ... [A] -> B` continuations in O(1) with ZERO softmax & ZERO token table!

  3. 64-Cell Q6 Cortical Minicolumn L5_2 (65,536 literal continuous dt = 0.10 ms Traub-Miles HH E/reader):
       - `th(u) = th0 + span * u^0.42` (zero background noise on z <= 0, smooth convex 380:1 dynamic range!)
       - Total at H = 1,024: **73,728 literal continuous dt = 0.10 ms HH neurons/reader** (`2.36M` across P = 32!).

  Strict Biological Invariants:
    - 100% continuous dt = 0.10 ms Traub-Miles HH ODEs (exact LUT parity with neurons.py)
    - 100% Dale's Law (`min(all synapses) >= 0.0`)
    - ZERO softmax anywhere, ZERO backprop, ZERO BPTT, ZERO weight copying (`max|Q-BQ| == 0.0`)
"""

import time
import numpy as np
import mlx.core as mx

from .neurons import build_hh_lut, pyr_resting_state, pv_resting_state
from .deep_hh_cortex import _DEEP_HEADER, _get_dk_l23, _get_dk_echo, _dale_step_mx, TG_ECHO
from .logrheo32_hh_cortex import _LOG32_HEADER


# Biophysical AMPA-Saturated 64-Cell Q6 L5_2 HH Kernel (prevents Traub-Miles Na+ depolarization block!).
# Real AMPA receptors reverse at E_AMPA = 0 mV, capping dendritic excitatory current below the ~55 uA/cm^2
# depolarization-block fold so population firing stays strictly monotonic (0 -> 695 spikes, ZERO softmax!).
_BAC_Q6_L5_HH_SOURCE = """
    const uint tid = thread_position_in_threadgroup.x;
    const uint r   = threadgroup_position_in_grid.x;
    const device float4* lut4 = (const device float4*)lut;

    const int n_steps  = iprm[0];
    const int V_dim    = iprm[1];
    const int WPT      = V_dim / 256;
    const int do_lrn   = iprm[2];

    const float dt       = fprm[0];
    const float eps_pv   = fprm[1];
    const float l5_gain  = fprm[2];
    const float l5_irheo = fprm[3];
    const float th_scale = fprm[4];
    const float exp_p    = fprm[5];
    const float r_ceil   = fprm[6];
    const float th0_l5   = fprm[7];

    threadgroup float tg_red[TG_ECHO];
    const float Vs_rest = rest_hh[0], m_rest = rest_hh[1], h_rest = rest_hh[2], n_rest = rest_hh[3], pM_rest = rest_hh[4];

    float local_r[4];
    float local_sum = 0.0f;
    const int base_r = (int)r * V_dim;

    for (int wi = 0; wi < WPT; wi++) {
        int v = wi * 256 + (int)tid;
        int spk_v = 0;
        if (v > 0) {
            float zv = z_in[base_r + v];
            float I_sig = l5_gain * zv;
            if (l5_irheo - th0_l5 + I_sig > 1.3f) {
                for (int stg = 0; stg < N_STAG_LOG32; stg++) {
                    float u_s = (float)stg / (float)(N_STAG_LOG32 - 1);
                    float th_off = th0_l5 + th_scale * metal::fast::pow(u_s, exp_p);
                    float ic = min(l5_irheo - th_off + I_sig, 46.0f);  // biophysical AMPA conductance saturation!
                    if (ic > 1.3f) {
                        float Vs = Vs_rest, m = m_rest, h = h_rest, n = n_rest, pM = pM_rest;
                        for (int k = 0; k < n_steps; k++) {
                            if (hh_pyr_step_gaba(lut4, Vs, m, h, n, pM, ic, 0.0f, dt)) spk_v++;
                        }
                    } else {
                        break;
                    }
                }
            }
        }
        float rv = (v > 0) ? (float)spk_v : 0.0f;
        local_r[wi] = rv;
        out_spk[base_r + v] = rv;
        if (v > 0) local_sum += (rv + eps_pv);
    }

    tg_red[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) tg_red[tid] += tg_red[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float z_sum = max(tg_red[0], 1e-6f);

    const int w0 = cur_ids[r];
    const bool lrn_ok = (do_lrn == 1 && w0 > 0 && valid_in[r] > 0.5f);
    for (int wi = 0; wi < WPT; wi++) {
        int v = wi * 256 + (int)tid;
        float rv = local_r[wi];
        float p2_v = (v > 0) ? ((rv + eps_pv) / z_sum) : 0.0f;
        out_p2_act[base_r + v] = (rv > 0.0f) ? p2_v : 0.0f;
        float e_v = 0.0f;
        if (lrn_ok) {
            if (v == w0) {
                float ceil_gate = clamp(1.0f - rv / r_ceil, 0.0f, 1.0f);
                e_v = (1.0f - p2_v) * ceil_gate;
            } else if (v > 0 && rv > 0.0f) {
                e_v = -p2_v;
            }
        }
        out_err[base_r + v] = e_v;
    }
"""

_K_BAC_Q6_L5 = None


def _get_k_bac_q6_l5():
    global _K_BAC_Q6_L5
    if _K_BAC_Q6_L5 is None:
        _K_BAC_Q6_L5 = mx.fast.metal_kernel(
            name="bac_q6_l5_hh_v1",
            input_names=["lut", "rest_hh", "iprm", "fprm", "z_in", "cur_ids", "valid_in"],
            output_names=["out_spk", "out_p2_act", "out_err"],
            header=_LOG32_HEADER,
            source=_BAC_Q6_L5_HH_SOURCE,
        )
    return _K_BAC_Q6_L5


# Push-Pull ON/OFF Basal Dendrite L2/3_2 HH Kernel (2 ON + 2 OFF = 4 literal dt=0.10 ms Traub-Miles HH E/col).
# Produces zero-centered signed firing-rate contrast h_b = (spk_on - spk_off) / rmax in [-1.25, +1.25],
# matching cortical ON/OFF opponent microcolumns so Larkum BAC coincidence `h_b * h_a` preserves full +/- polarity!
_BAC_BASAL_HH_SOURCE = """
    const uint gid = thread_position_in_grid.x;
    const device float4* lut4 = (const device float4*)lut;
    const int n_steps    = iprm[0];
    const float dt       = fprm[0];
    const float l23_gain = fprm[1];
    const float l23_i0   = fprm[2];
    const float l23_rmax = fprm[3];

    const float Vs_rest = rest_hh[0], m_rest = rest_hh[1], h_rest = rest_hh[2], n_rest = rest_hh[3], pM_rest = rest_hh[4];
    const float a_h = a_h_in[gid];
    int spk_on = 0, spk_off = 0;
    for (int tw = 0; tw < 2; tw++) {
        float tw_off = ((float)tw - 0.5f) * 0.60f;
        float I_on  = min(l23_i0 + tw_off + l23_gain * a_h, 36.0f);
        float I_off = min(l23_i0 + tw_off - l23_gain * a_h, 36.0f);
        if (I_on > 1.3f) {
            float Vs = Vs_rest, m = m_rest, h = h_rest, n = n_rest, pM = pM_rest;
            for (int k = 0; k < n_steps; k++) {
                if (hh_pyr_step_gaba(lut4, Vs, m, h, n, pM, I_on, 0.0f, dt)) spk_on++;
            }
        }
        if (I_off > 1.3f) {
            float Vs = Vs_rest, m = m_rest, h = h_rest, n = n_rest, pM = pM_rest;
            for (int k = 0; k < n_steps; k++) {
                if (hh_pyr_step_gaba(lut4, Vs, m, h, n, pM, I_off, 0.0f, dt)) spk_off++;
            }
        }
    }
    out_h[gid] = clamp((float)(spk_on - spk_off) / l23_rmax, -1.25f, 1.25f);
"""

_BAC_BASAL_ECHO_HH_SOURCE = """
    const uint gid = thread_position_in_grid.x;
    const device float4* lut4 = (const device float4*)lut;
    const int n_steps    = iprm[0];
    const int H_dim      = iprm[1];
    const float dt       = fprm[0];
    const float echo_sc  = fprm[1];
    const float l23_gain = fprm[2];
    const float l23_i0   = fprm[3];
    const float l23_rmax = fprm[4];

    const int r = (int)(gid / (uint)H_dim);
    if (valid_in[r] < 0.5f || cur_ids[r] <= 0) {
        out_dh[gid] = 0.0f;
        return;
    }
    const float Vs_rest = rest_hh[0], m_rest = rest_hh[1], h_rest = rest_hh[2], n_rest = rest_hh[3], pM_rest = rest_hh[4];
    const float a_h = a_h_in[gid];
    const float a1  = a_h + echo_sc * a_p1_in[gid];
    const float a2  = a_h + echo_sc * a_p2_in[gid];
    int s_on1 = 0, s_off1 = 0, s_on2 = 0, s_off2 = 0;
    for (int tw = 0; tw < 2; tw++) {
        float tw_off = ((float)tw - 0.5f) * 0.60f;
        float I_on1  = min(l23_i0 + tw_off + l23_gain * a1, 36.0f);
        float I_off1 = min(l23_i0 + tw_off - l23_gain * a1, 36.0f);
        float I_on2  = min(l23_i0 + tw_off + l23_gain * a2, 36.0f);
        float I_off2 = min(l23_i0 + tw_off - l23_gain * a2, 36.0f);
        if (I_on1 > 1.3f) {
            float Vs = Vs_rest, m = m_rest, h = h_rest, n = n_rest, pM = pM_rest;
            for (int k = 0; k < n_steps; k++) if (hh_pyr_step_gaba(lut4, Vs, m, h, n, pM, I_on1, 0.0f, dt)) s_on1++;
        }
        if (I_off1 > 1.3f) {
            float Vs = Vs_rest, m = m_rest, h = h_rest, n = n_rest, pM = pM_rest;
            for (int k = 0; k < n_steps; k++) if (hh_pyr_step_gaba(lut4, Vs, m, h, n, pM, I_off1, 0.0f, dt)) s_off1++;
        }
        if (I_on2 > 1.3f) {
            float Vs = Vs_rest, m = m_rest, h = h_rest, n = n_rest, pM = pM_rest;
            for (int k = 0; k < n_steps; k++) if (hh_pyr_step_gaba(lut4, Vs, m, h, n, pM, I_on2, 0.0f, dt)) s_on2++;
        }
        if (I_off2 > 1.3f) {
            float Vs = Vs_rest, m = m_rest, h = h_rest, n = n_rest, pM = pM_rest;
            for (int k = 0; k < n_steps; k++) if (hh_pyr_step_gaba(lut4, Vs, m, h, n, pM, I_off2, 0.0f, dt)) s_off2++;
        }
    }
    float hp1 = clamp((float)(s_on1 - s_off1) / l23_rmax, -1.25f, 1.25f);
    float hp2 = clamp((float)(s_on2 - s_off2) / l23_rmax, -1.25f, 1.25f);
    out_dh[gid] = (hp2 - hp1) / echo_sc;
"""

_K_BAC_BASAL = None
_K_BAC_BASAL_ECHO = None

# Climbing-fibre variant of the basal echo: the strong kick depolarises ONLY the on-unit (event +) or ONLY the
# off-unit (event -) of the push-pull pair; nothing is ever hyperpolarised. a_p2_in carries cf_amp * event.
_BAC_BASAL_CF_HH_SOURCE = _BAC_BASAL_ECHO_HH_SOURCE.replace(
    """        float I_on2  = min(l23_i0 + tw_off + l23_gain * a2, 36.0f);
        float I_off2 = min(l23_i0 + tw_off - l23_gain * a2, 36.0f);""",
    """        float kick = a2 - a1;
        float I_on2  = min(l23_i0 + tw_off + l23_gain * a1 + l23_gain * max(kick, 0.0f), 36.0f);
        float I_off2 = min(l23_i0 + tw_off - l23_gain * a1 + l23_gain * max(-kick, 0.0f), 36.0f);""")
assert _BAC_BASAL_CF_HH_SOURCE != _BAC_BASAL_ECHO_HH_SOURCE
_K_BAC_BASAL_CF = None


def _get_k_bac_basal_cf():
    global _K_BAC_BASAL_CF
    if _K_BAC_BASAL_CF is None:
        _K_BAC_BASAL_CF = mx.fast.metal_kernel(
            name="bac_basal_cf_hh_p43",
            input_names=["lut", "rest_hh", "iprm", "fprm", "a_h_in", "a_p1_in", "a_p2_in", "cur_ids", "valid_in"],
            output_names=["out_dh"],
            header=_DEEP_HEADER,
            source=_BAC_BASAL_CF_HH_SOURCE,
        )
    return _K_BAC_BASAL_CF



def _get_k_bac_basal():
    global _K_BAC_BASAL
    if _K_BAC_BASAL is None:
        _K_BAC_BASAL = mx.fast.metal_kernel(
            name="bac_basal_hh_v1",
            input_names=["lut", "rest_hh", "iprm", "fprm", "a_h_in"],
            output_names=["out_h"],
            header=_DEEP_HEADER,
            source=_BAC_BASAL_HH_SOURCE,
        )
    return _K_BAC_BASAL


def _get_k_bac_basal_echo():
    global _K_BAC_BASAL_ECHO
    if _K_BAC_BASAL_ECHO is None:
        _K_BAC_BASAL_ECHO = mx.fast.metal_kernel(
            name="bac_basal_echo_hh_v1",
            input_names=["lut", "rest_hh", "iprm", "fprm", "a_h_in", "a_p1_in", "a_p2_in", "cur_ids", "valid_in"],
            output_names=["out_dh"],
            header=_DEEP_HEADER,
            source=_BAC_BASAL_ECHO_HH_SOURCE,
        )
    return _K_BAC_BASAL_ECHO


class P43Cortex:
    """Larkum BAC-Firing 2-Compartment HH + Spiking Hebbian Induction + 64-Cell Q6 L5_2 Cortex."""

    K_HIST = 28

    def __init__(
        self,
        vocab_size: int = 1024,
        hidden_dim: int = 1024,
        feat_dim: int = 160,
        n_lag: int = 8,
        dk_ind: int = 96,
        use_ind: bool = False,
        alphas: tuple[float, ...] = (0.55, 0.28, 0.14, 0.06, 0.025, 0.010),
        dt: float = 0.10,
        seed: int = 32,
    ):
        assert vocab_size in (256, 512, 1024)
        assert hidden_dim % 256 == 0
        self.V = int(vocab_size)
        self.H = int(hidden_dim)
        self.D = int(feat_dim)
        self.N_LAG = int(n_lag)
        self.DK_IND = int(dk_ind)
        self.use_ind = bool(use_ind)
        self.alphas_np = np.array(alphas, dtype=np.float32)
        self.N_TR = len(self.alphas_np)
        self.DU = (self.N_LAG + self.N_TR) * self.D
        self.dt = float(dt)

        self.lut_mx = mx.array(build_hh_lut(self.dt), dtype=mx.float32)
        p_rest = pyr_resting_state()
        pv_rest = pv_resting_state()
        self.rest_hh_mx = mx.array(
            [p_rest[0], p_rest[2], p_rest[3], p_rest[4], p_rest[5], pv_rest[0], pv_rest[1], pv_rest[2]],
            dtype=mx.float32,
        )
        self.alphas_mx = mx.array(self.alphas_np, dtype=mx.float32)

        tw_np = np.zeros((self.K_HIST, self.N_TR), dtype=np.float32)
        for ti in range(self.N_TR):
            al = self.alphas_np[ti]
            for k in range(self.K_HIST):
                tw_np[k, ti] = al * ((1.0 - al) ** k)
        self.tw_mx = mx.array(tw_np, dtype=mx.float32)

        rng = np.random.default_rng(seed)
        Ep = rng.uniform(0.0, 0.10, size=(self.V, self.D)).astype(np.float32)
        Em = rng.uniform(0.0, 0.10, size=(self.V, self.D)).astype(np.float32)
        Ep[:2] = 0.0; Em[:2] = 0.0
        self.Ep = mx.array(Ep); self.Em = mx.array(Em)

        sc_w = np.float32(1.0 / np.sqrt(self.DU))
        # Basal dendrite synapses (Dale >= 0, zero-start feedback BWb!)
        self.Wbp = mx.array(rng.uniform(0.0, 1.4 * sc_w, size=(self.H, self.DU)).astype(np.float32))
        self.Wbm = mx.array(rng.uniform(0.0, 1.4 * sc_w, size=(self.H, self.DU)).astype(np.float32))
        self.BWbp = mx.zeros_like(self.Wbp); self.BWbm = mx.zeros_like(self.Wbm)
        self.cbp = mx.zeros((self.H,), dtype=mx.float32); self.cbm = mx.zeros((self.H,), dtype=mx.float32)

        # Apical tuft BAC coincidence gate synapses (Dale >= 0, zero-start feedback BWa!)
        self.Wap = mx.array(rng.uniform(0.0, 1.4 * sc_w, size=(self.H, self.DU)).astype(np.float32))
        self.Wam = mx.array(rng.uniform(0.0, 1.4 * sc_w, size=(self.H, self.DU)).astype(np.float32))
        self.BWap = mx.zeros_like(self.Wap); self.BWam = mx.zeros_like(self.Wam)
        self.cap = mx.full((self.H,), 0.40, dtype=mx.float32); self.cam = mx.zeros((self.H,), dtype=mx.float32)

        # 1-step local recurrence h_{t-1} -> basal L2/3_2 (ZERO BPTT!) & story trace q_st -> L2/3_2
        self.Wrec_p = mx.zeros((self.H, self.H), dtype=mx.float32)
        self.Wrec_m = mx.zeros((self.H, self.H), dtype=mx.float32)
        self.Wsp = mx.zeros((self.H, self.V), dtype=mx.float32)
        self.Wsm = mx.zeros((self.H, self.V), dtype=mx.float32)

        # L5_2 Readout Q + zero-start BQ
        self.Qp = mx.zeros((self.V, self.H), dtype=mx.float32)
        self.Qm = mx.zeros((self.V, self.H), dtype=mx.float32)
        self.BQp = mx.zeros_like(self.Qp); self.BQm = mx.zeros_like(self.Qm)
        self.bp = mx.full((self.V,), 0.40, dtype=mx.float32); self.bm = mx.zeros((self.V,), dtype=mx.float32)

        # Spiking Hebbian Induction Head (fixed Dale random sparse key projection + learned per-word gain >= 0!)
        sc_k = np.float32(1.0 / np.sqrt(2 * self.D + self.H))
        self.WKp_ind = mx.array(rng.uniform(0.0, 1.5 * sc_k, size=(self.DK_IND, 2 * self.D + self.H)).astype(np.float32))
        self.WKm_ind = mx.array(rng.uniform(0.0, 1.5 * sc_k, size=(self.DK_IND, 2 * self.D + self.H)).astype(np.float32))
        self.w_ind = np.full(self.V, 0.50, dtype=np.float32)

        # Per-synapse local metaplastic stiffness + VLEAK
        self.vE = mx.full((self.V, self.D), 1e-4, dtype=mx.float32)
        self.vWb = mx.full((self.H, self.DU), 1e-4, dtype=mx.float32)
        self.vcb = mx.full((self.H,), 1e-4, dtype=mx.float32)
        self.vWa = mx.full((self.H, self.DU), 1e-4, dtype=mx.float32)
        self.vca = mx.full((self.H,), 1e-4, dtype=mx.float32)
        self.vWrec = mx.full((self.H, self.H), 1e-3, dtype=mx.float32)
        self.vWs = mx.full((self.H, self.V), 1e-3, dtype=mx.float32)
        self.vQ = mx.full((self.V, self.H), 1e-4, dtype=mx.float32)
        self.vb = mx.full((self.V,), 1e-4, dtype=mx.float32)

        self.ret_rate = np.full(self.V, 0.004, dtype=np.float32)
        self.rho_base = np.full(self.V, 1.0 / self.V, dtype=np.float32)
        self.w_ret_p2 = np.full(self.V, 0.45, dtype=np.float32)

        self._k_basal = _get_k_bac_basal()
        self._k_basal_echo = _get_k_bac_basal_echo()
        self._k_l23 = _get_dk_l23()
        self._k_echo = _get_dk_echo()
        self._k_l5 = _get_k_bac_q6_l5()
        # ---- plausibility switches (defaults reproduce the original exactly) ----
        self.fb_mode = 'exact'; self.fb_scale = 0.0; self.fb_rate_sd = 0.0; self.fb_noise = 0.0
        self.sleep_every = 0; self.sleep_n = 32; self.sleep_sig = 0.3; self.sleep_eta = 0.0; self.sleep_lam = 0.0
        self.sleep_up = 0.0
        self.cf_on = False; self.cf_amp = 3.0; self.cf_frac = 0.15
        self.freeze_e = False
        self._k_basal_cf = None
        self.online_every = 250
        self._on_nll = mx.array(0.0); self._on_hit = mx.array(0.0); self._on_n = mx.array(0.0)
        self.fb_rate_mx = None; self.ybar_sleep = None; self.cf_thr_b = None; self.cf_thr_a = None
        self.align_log = []
        self._fb_rng = np.random.default_rng(seed + 7)

    def setup_feedback(self, q_rms_target: float = 0.0):
        """Random start for feedback synapses (fa/kp): Dale split of a Gaussian with RMS fb_scale."""
        if self.fb_mode in ('fa', 'kp') and self.fb_scale > 0:
            g = self._fb_rng.normal(0.0, self.fb_scale, size=(self.V, self.H)).astype(np.float32)
            g[:2] = 0.0
            self.BQp = mx.array(np.maximum(g, 0.0)); self.BQm = mx.array(np.maximum(-g, 0.0))
        if self.fb_rate_sd > 0:
            self.fb_rate_mx = mx.array(np.exp(self._fb_rng.normal(0.0, self.fb_rate_sd, size=(self.V, self.H))).astype(np.float32))

    def alignment(self) -> dict:
        Qn = np.array(self.Qp - self.Qm)[2:]; Bn = np.array(self.BQp - self.BQm)[2:]
        num = float((Qn * Bn).sum()); den = float(np.sqrt((Qn**2).sum() * (Bn**2).sum()) + 1e-12)
        rn = (Qn * Bn).sum(1); rd = np.sqrt((Qn**2).sum(1) * (Bn**2).sum(1)) + 1e-12
        act = (Qn**2).sum(1) > 1e-8
        return {"cos_all": round(num / den, 4), "cos_row_mean": round(float((rn / rd)[act].mean()) if act.any() else 0.0, 4),
                "q_rms": round(float(np.sqrt((Qn**2).mean())), 5), "b_rms": round(float(np.sqrt((Bn**2).mean())), 5)}

    def _sleep_bout(self, b_net, n_steps, eps_pv, l5_gain, l5_irheo, th_scale, exp_p, r_ceil, th0_l5, q_cap):
        """Offline mirroring: hidden noise x -> L5 HH rates y through Q; feedback learns (y - ybar) x - lam*B."""
        Ns = int(self.sleep_n)
        x = mx.array(self._fb_rng.normal(0.0, self.sleep_sig, size=(Ns, self.H)).astype(np.float32))
        z = x @ (self.Qp - self.Qm).T + b_net[None, :] + self.sleep_up
        zero_ids = mx.zeros((Ns,), dtype=mx.int32); zero_val = mx.zeros((Ns,), dtype=mx.float32)
        y, _, _ = self._hh_l5(z, zero_ids, zero_val, do_learn=False, step_seed=0, n_steps=n_steps, eps_pv=eps_pv,
                              l5_gain=l5_gain, l5_irheo=l5_irheo, th_scale=th_scale, exp_p=exp_p, r_ceil=r_ceil, th0_l5=th0_l5)
        ym = mx.mean(y, axis=0)
        self.ybar_sleep = ym if self.ybar_sleep is None else 0.9 * self.ybar_sleep + 0.1 * ym
        yc = (y - self.ybar_sleep[None, :]) / 64.0          # per-cell deviation from its own running mean rate
        hebb = (yc.T @ x) / float(Ns)                        # (V, H): output-cell deviation x hidden-cell noise
        B = self.BQp - self.BQm
        dB = self.sleep_eta * hebb - self.sleep_lam * B
        self.BQp, self.BQm = _dale_step_mx(self.BQp, self.BQm, dB, cap=q_cap)

    def _hh_basal(self, a_h: mx.array, n_steps: int, l23_gain: float, l23_i0: float, l23_rmax: float) -> mx.array:
        P = int(a_h.shape[0])
        iprm = mx.array([n_steps], dtype=mx.int32)
        fprm = mx.array([self.dt, l23_gain, l23_i0, l23_rmax], dtype=mx.float32)
        (out_h,) = self._k_basal(
            inputs=[self.lut_mx, self.rest_hh_mx, iprm, fprm, a_h.reshape(-1)],
            template=[], grid=(P * self.H, 1, 1), threadgroup=(TG_ECHO, 1, 1),
            output_shapes=[(P, self.H)], output_dtypes=[mx.float32],
        )
        return out_h

    def _hh_basal_echo(
        self, a_h: mx.array, a_p1: mx.array, a_p2: mx.array, cur_ids: mx.array, valid_in: mx.array,
        n_steps: int, echo_sc: float, l23_gain: float, l23_i0: float, l23_rmax: float,
    ) -> mx.array:
        P = int(a_h.shape[0])
        iprm = mx.array([n_steps, self.H], dtype=mx.int32)
        fprm = mx.array([self.dt, echo_sc, l23_gain, l23_i0, l23_rmax], dtype=mx.float32)
        (dh,) = self._k_basal_echo(
            inputs=[self.lut_mx, self.rest_hh_mx, iprm, fprm, a_h.reshape(-1), a_p1.reshape(-1), a_p2.reshape(-1), cur_ids, valid_in],
            template=[], grid=(P * self.H, 1, 1), threadgroup=(TG_ECHO, 1, 1),
            output_shapes=[(P, self.H)], output_dtypes=[mx.float32],
        )
        return dh

    def _hh_basal_cf(self, a_h, kick, cur_ids, valid_in, n_steps, l23_gain, l23_i0, l23_rmax):
        P = int(a_h.shape[0])
        if self._k_basal_cf is None: self._k_basal_cf = _get_k_bac_basal_cf()
        iprm = mx.array([n_steps, self.H], dtype=mx.int32)
        fprm = mx.array([self.dt, 1.0, l23_gain, l23_i0, l23_rmax], dtype=mx.float32)
        (dh,) = self._k_basal_cf(
            inputs=[self.lut_mx, self.rest_hh_mx, iprm, fprm, a_h.reshape(-1), mx.zeros_like(kick).reshape(-1), kick.reshape(-1), cur_ids, valid_in],
            template=[], grid=(P * self.H, 1, 1), threadgroup=(TG_ECHO, 1, 1),
            output_shapes=[(P, self.H)], output_dtypes=[mx.float32],
        )
        return dh

    def _hh_l23(self, a_h: mx.array, n_steps: int, l23_gain: float, l23_i0: float, l23_rmax: float) -> mx.array:
        P = int(a_h.shape[0])
        iprm = mx.array([n_steps], dtype=mx.int32)
        fprm = mx.array([self.dt, l23_gain, l23_i0, l23_rmax], dtype=mx.float32)
        (out_h,) = self._k_l23(
            inputs=[self.lut_mx, self.rest_hh_mx, iprm, fprm, a_h.reshape(-1)],
            template=[], grid=(P * self.H, 1, 1), threadgroup=(TG_ECHO, 1, 1),
            output_shapes=[(P, self.H)], output_dtypes=[mx.float32],
        )
        return out_h

    def _hh_l23_echo(
        self, a_h: mx.array, a_p1: mx.array, a_p2: mx.array, cur_ids: mx.array, valid_in: mx.array,
        n_steps: int, echo_sc: float, l23_gain: float, l23_i0: float, l23_rmax: float,
    ) -> mx.array:
        P = int(a_h.shape[0])
        iprm = mx.array([n_steps, self.H], dtype=mx.int32)
        fprm = mx.array([self.dt, echo_sc, l23_gain, l23_i0, l23_rmax], dtype=mx.float32)
        (dh,) = self._k_echo(
            inputs=[self.lut_mx, self.rest_hh_mx, iprm, fprm, a_h.reshape(-1), a_p1.reshape(-1), a_p2.reshape(-1), cur_ids, valid_in],
            template=[], grid=(P * self.H, 1, 1), threadgroup=(TG_ECHO, 1, 1),
            output_shapes=[(P, self.H)], output_dtypes=[mx.float32],
        )
        return dh

    def _hh_l5(
        self, z_in: mx.array, cur_ids: mx.array, valid_in: mx.array,
        do_learn: bool, step_seed: int, n_steps: int, eps_pv: float,
        l5_gain: float, l5_irheo: float, th_scale: float, exp_p: float,
        r_ceil: float, th0_l5: float,
    ):
        P = int(z_in.shape[0])
        iprm = mx.array([n_steps, self.V, 1 if do_learn else 0, int(step_seed)], dtype=mx.int32)
        fprm = mx.array([
            self.dt, eps_pv, l5_gain, l5_irheo, th_scale, exp_p,
            r_ceil, th0_l5, 0.0, 0.0, 0.0, 0.0, 0.0,
        ], dtype=mx.float32)
        spk, p2_act, err = self._k_l5(
            inputs=[self.lut_mx, self.rest_hh_mx, iprm, fprm, z_in.reshape(-1), cur_ids, valid_in],
            template=[], grid=(P * TG_ECHO, 1, 1), threadgroup=(TG_ECHO, 1, 1),
            output_shapes=[(P, self.V), (P, self.V), (P, self.V)],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
        )
        return spk, p2_act, err

    def _run_readers(
        self,
        prev1_mat: np.ndarray,
        cur_mat: np.ndarray,
        valid_mat: np.ndarray,
        do_learn: bool,
        n_steps: int = 300,
        echo_sc: float = 0.45,
        eps_pv: float = 0.04,
        l23_gain: float = 5.0,
        l23_i0: float = 5.2,
        l23_rmax: float = 28.0,
        l5_gain: float = 4.5,
        l5_irheo: float = 1.85,
        th_scale: float = 20.0,
        exp_p: float = 0.42,
        r_ceil: float = 420.0,
        th0_l5: float = 0.14,
        ret_sc: float = 0.65,
        lr_q: float = 0.060,
        lr_w: float = 0.045,
        lr_e: float = 0.045,
        lr_qs: float = 0.015,
        lr_rec: float = 0.015,
        q_cap: float = 2.60,
        vleak: float = 350000.0,
        return_outputs: bool = False,
        log_every: int = 0,
    ):
        S, P = prev1_mat.shape
        hist_np = np.full((P, self.K_HIST), -1, dtype=np.int32)
        tr_p = mx.zeros((P, self.N_TR, self.D), dtype=mx.float32)
        tr_m = mx.zeros((P, self.N_TR, self.D), dtype=mx.float32)
        q_st = mx.zeros((P, self.V), dtype=mx.float32)
        hab = mx.ones((P, self.V), dtype=mx.float32)
        h_prev = mx.zeros((P, self.H), dtype=mx.float32)

        M_ind = mx.zeros((P, self.V, self.DK_IND), dtype=mx.float32)
        Z_ind = mx.zeros((P, self.DK_IND), dtype=mx.float32)
        WK_net = self.WKp_ind - self.WKm_ind
        mx.eval(WK_net)

        rec_f = float(1.0 - float(P) / vleak)
        inv_P = np.float32(1.0 / float(P))
        p_vec_mx = mx.arange(P, dtype=mx.int32)

        ret_mx = mx.array(self.ret_rate, dtype=mx.float32)
        rho_mx = mx.array(self.rho_base, dtype=mx.float32)
        wret_mx = mx.array(self.w_ret_p2, dtype=mx.float32)
        wind_mx = mx.array(self.w_ind, dtype=mx.float32)

        if not do_learn:
            E_ev = self.Ep - self.Em
            Wb_ev = self.Wbp - self.Wbm; cb_ev = self.cbp - self.cbm
            Wa_ev = self.Wap - self.Wam; ca_ev = self.cap - self.cam
            Wrec_ev = self.Wrec_p - self.Wrec_m; Ws_ev = self.Wsp - self.Wsm
            Q_ev = self.Qp - self.Qm; b_ev = self.bp - self.bm
            ll_ev = mx.maximum(0.0, mx.log(mx.maximum(ret_mx, 1e-5) / (rho_mx + 1e-4))).at[:2].multiply(0.0)
            mx.eval(E_ev, Wb_ev, cb_ev, Wa_ev, ca_ev, Wrec_ev, Ws_ev, Q_ev, b_ev, ll_ev)

        out_spk = np.zeros((S, P, self.V), dtype=np.float32) if return_outputs else None
        t_start = time.perf_counter()

        for s in range(S):
            w1_row = prev1_mat[s]; w0_row = cur_mat[s]; val_row = valid_mat[s]
            is_eos = (w1_row == 1)
            for r in range(P):
                if is_eos[r]: hist_np[r, :] = -1
                else: hist_np[r, 1:] = hist_np[r, :-1]; hist_np[r, 0] = w1_row[r]

            w1_safe = np.where(w1_row > 1, w1_row, 0).astype(np.int32)
            w1_mx = mx.array(w1_safe, dtype=mx.int32)
            w1_val = mx.array((w1_row > 1).astype(np.float32))
            not_eos = mx.array((~is_eos).astype(np.float32))

            al_b = self.alphas_mx[None, :, None]
            tr_p = not_eos[:, None, None] * (tr_p * (1.0 - al_b * w1_val[:, None, None]) + (al_b * w1_val[:, None, None]) * self.Ep[w1_mx][:, None, :])
            tr_m = not_eos[:, None, None] * (tr_m * (1.0 - al_b * w1_val[:, None, None]) + (al_b * w1_val[:, None, None]) * self.Em[w1_mx][:, None, :])

            q_st = not_eos[:, None] * (0.985 * q_st)
            hab_w1 = hab[p_vec_mx, w1_mx]
            q_st = mx.minimum(1.0, q_st.at[p_vec_mx, w1_mx].add(0.80 * (hab_w1 ** 1.3) * w1_val * not_eos))
            hab = mx.minimum(1.0, hab + 0.005 * (1.0 - hab))
            hab[p_vec_mx, w1_mx] = mx.where(w1_val > 0.5, mx.maximum(0.05, hab_w1 * 0.45), hab_w1)
            h_prev = h_prev * not_eos[:, None]
            M_ind = M_ind * not_eos[:, None, None]
            Z_ind = Z_ind * not_eos[:, None]

            E_cur = (self.Ep - self.Em) if do_learn else E_ev
            lag_ids = hist_np[:, :self.N_LAG]
            lag_feats = (E_cur[mx.array(np.where(lag_ids > 1, lag_ids, 0), dtype=mx.int32)] * mx.array((lag_ids > 1).astype(np.float32))[:, :, None]).reshape(P, self.N_LAG * self.D)
            u_net = mx.concatenate([lag_feats, (tr_p - tr_m).reshape(P, self.N_TR * self.D)], axis=1)

            # === TWO-COMPARTMENT LARKUM BAC-FIRING L2/3_2 IN REAL CONTINUOUS dt=0.10 ms HH SPIKES! ===
            if do_learn:
                q_drv = q_st @ (self.Wsp - self.Wsm).T
                a_b = u_net @ (self.Wbp - self.Wbm).T + (self.cbp - self.cbm)[None, :] + h_prev @ (self.Wrec_p - self.Wrec_m).T + q_drv
                a_a = u_net @ (self.Wap - self.Wam).T + (self.cap - self.cam)[None, :] + q_drv
            else:
                q_drv = q_st @ Ws_ev.T
                a_b = u_net @ Wb_ev.T + cb_ev[None, :] + h_prev @ Wrec_ev.T + q_drv
                a_a = u_net @ Wa_ev.T + ca_ev[None, :] + q_drv

            h_b = self._hh_basal(a_b, n_steps, l23_gain, l23_i0, 0.5 * l23_rmax)
            h_a = self._hh_l23(a_a, n_steps, 0.8 * l23_gain, l23_i0, l23_rmax)
            h_bac = h_b * h_a   # Real Larkum BAC multiplicative dendritic coincidence (push-pull basal x unipolar apical)!

            # Spiking Hebbian Induction Head Retrieval (optional; O(1), ZERO softmax, ZERO token table!)
            if self.use_ind:
                k_raw = mx.concatenate([lag_feats[:, : 2 * self.D], h_bac], axis=1) @ WK_net.T
                k_ind = mx.maximum(k_raw, 0.0) ** 2
                num_i = mx.matmul(M_ind, k_ind[:, :, None]).squeeze(-1)
                den_i = mx.sum(Z_ind * k_ind, axis=1, keepdims=True) + 0.5
                ind_raw = (num_i / den_i).at[:, :2].multiply(0.0)
                ind_drive = ind_raw * wind_mx[None, :]
            else:
                ind_drive = 0.0

            if do_learn:
                log_lift = mx.maximum(0.0, mx.log(mx.maximum(ret_mx, 1e-5) / (rho_mx + 1e-4))).at[:2].multiply(0.0)
                st_drive = (q_st * log_lift[None, :]) * (ret_sc * wret_mx[None, :])
                z_l5 = h_bac @ (self.Qp - self.Qm).T + (self.bp - self.bm)[None, :] + st_drive + ind_drive
            else:
                st_drive = (q_st * ll_ev[None, :]) * (ret_sc * wret_mx[None, :])
                z_l5 = h_bac @ Q_ev.T + b_ev[None, :] + st_drive + ind_drive

            cur_mx = mx.array(w0_row, dtype=mx.int32)
            val_mx = mx.array(val_row, dtype=mx.float32)
            spk_mx, p2_act_mx, err_mx = self._hh_l5(
                z_l5, cur_mx, val_mx, do_learn=do_learn, step_seed=s + (0 if do_learn else 777777),
                n_steps=n_steps, eps_pv=eps_pv, l5_gain=l5_gain, l5_irheo=l5_irheo,
                th_scale=th_scale, exp_p=exp_p, r_ceil=r_ceil, th0_l5=th0_l5,
            )

            # === PHASE 2: PHYSICAL TWO-COMPARTMENT HH APICAL TARGET ECHO & LOCAL DALE E/I UPDATES ===
            w0_safe = mx.maximum(cur_mx, 0)
            if do_learn and self.online_every > 0:
                # Online score: the probability the readout gave the actual next word BEFORE learning from it
                # (same linear-rate normalisation as the validation score). Diagnostic only; nothing learns from it.
                rs = mx.maximum(spk_mx[:, 1:], 0.0) + eps_pv
                pt = rs[p_vec_mx, mx.maximum(w0_safe - 1, 0)] / mx.sum(rs, axis=1)
                msk = val_mx * (cur_mx > 0).astype(mx.float32)
                hit = ((mx.argmax(rs, axis=1) + 1) == cur_mx).astype(mx.float32)
                self._on_nll = self._on_nll + mx.sum(-mx.log(mx.maximum(pt, 1e-12)) * msk)
                self._on_hit = self._on_hit + mx.sum(hit * msk); self._on_n = self._on_n + mx.sum(msk)
                if (s + 1) % self.online_every == 0:
                    n_on = float(self._on_n)
                    if n_on > 0:
                        print(f"    [online] step {s+1} words {(s+1)*P:,}: ppl {np.exp(float(self._on_nll)/n_on):.2f} top1 {100*float(self._on_hit)/n_on:.2f}% (last {int(n_on):,} words)", flush=True)
                    self._on_nll = mx.array(0.0); self._on_hit = mx.array(0.0); self._on_n = mx.array(0.0)
            if do_learn and self.sleep_every > 0 and s > 0 and s % self.sleep_every == 0:
                self._sleep_bout(self.bp - self.bm, n_steps, eps_pv, l5_gain, l5_irheo, th_scale, exp_p, r_ceil, th0_l5, q_cap)
            if do_learn and log_every > 0 and (s + 1) % log_every == 0:
                al = self.alignment(); al["step"] = s + 1; self.align_log.append(al)
                print(f"    [align] step {s+1}: {al}", flush=True)
            if do_learn:
                BQ_net = self.BQp - self.BQm
                # Biophysical Homeostatic Apical Dendritic Gain Control (Larkum 2013):
                # Normalizes the symmetric +/- 0.5*delta Phase-2 HH apical echo pulse to `echo_sc` (~0.45)
                # so Traub-Miles HH echo stays in the crisp ~3-spike linear window from step 1 to 5M+!
                d_raw = err_mx @ BQ_net
                db_in = d_raw * h_a
                da_in = d_raw * h_b
                if not self.cf_on:
                    gb_norm = echo_sc / (mx.sqrt(mx.mean(db_in * db_in) + 1e-10) + 1e-4)
                    ga_norm = echo_sc / (mx.sqrt(mx.mean(da_in * da_in) + 1e-10) + 1e-4)
                    dh_b = self._hh_basal_echo(a_b, -0.5 * gb_norm * db_in, 0.5 * gb_norm * db_in, cur_mx, val_mx, n_steps, 1.0, l23_gain, l23_i0, 0.5 * l23_rmax) / gb_norm
                    dh_a = self._hh_l23_echo(a_a, -0.5 * ga_norm * da_in, 0.5 * ga_norm * da_in, cur_mx, val_mx, n_steps, 1.0, 0.8 * l23_gain, l23_i0, l23_rmax) / ga_norm
                else:
                    # Climbing-fibre style: each cell compares |its error| with its own running threshold;
                    # above it, one strong all-or-none depolarising input hits the on-unit (+) or off-unit (-).
                    # The cell's learning signal is its measured response to that strong kick (one-sided: no-kick vs kick).
                    if self.cf_thr_b is None:
                        self.cf_thr_b = mx.mean(mx.abs(db_in), axis=0); self.cf_thr_a = mx.mean(mx.abs(da_in), axis=0)
                    ev_b = (mx.abs(db_in) > self.cf_thr_b[None, :]).astype(mx.float32) * mx.sign(db_in)
                    ev_a = (da_in > self.cf_thr_a[None, :]).astype(mx.float32)   # apical is one-sided: depolarise only
                    # per-cell threshold homeostasis: event rate drifts to cf_frac
                    self.cf_thr_b = self.cf_thr_b * mx.exp(0.02 * (mx.mean(mx.abs(ev_b), axis=0) - self.cf_frac) / self.cf_frac)
                    self.cf_thr_a = self.cf_thr_a * mx.exp(0.02 * (mx.mean(mx.abs(ev_a), axis=0) - self.cf_frac) / self.cf_frac)
                    zb = mx.zeros_like(ev_b)
                    dh_b = self._hh_basal_cf(a_b, self.cf_amp * ev_b, cur_mx, val_mx, n_steps, l23_gain, l23_i0, 0.5 * l23_rmax)
                    dh_a = self._hh_l23_echo(a_a, zb, self.cf_amp * ev_a, cur_mx, val_mx, n_steps, 1.0, 0.8 * l23_gain, l23_i0, l23_rmax)

                w0_hit = mx.zeros((P, self.V), dtype=mx.float32).at[p_vec_mx, w0_safe].add((cur_mx > 0).astype(mx.float32) * val_mx)
                rho_mx = rho_mx * (1.0 - 0.0005 * float(P)) + 0.0005 * mx.sum(w0_hit, axis=0)
                ret_mx = mx.clip(ret_mx + 0.010 * mx.mean(q_st * (w0_hit - q_st * ret_mx[None, :]), axis=0), 1e-5, 0.8)
                wret_mx = mx.clip(wret_mx + 0.012 * mx.mean(err_mx * (q_st * log_lift[None, :]), axis=0), 0.0, 2.5)
                if self.use_ind:
                    wind_mx = mx.clip(wind_mx + 0.015 * mx.mean(err_mx * ind_raw, axis=0), 0.0, 3.0)

                gQ = (err_mx.T @ h_bac) * inv_P
                self.vQ = self.vQ * rec_f + gQ * gQ
                dQ = lr_q * gQ / (mx.sqrt(self.vQ) + 1e-5)
                self.Qp, self.Qm = _dale_step_mx(self.Qp, self.Qm, dQ, cap=q_cap)
                if self.fb_mode in ('exact', 'kp'):
                    dB = dQ
                    if self.fb_rate_mx is not None: dB = dB * self.fb_rate_mx
                    if self.fb_noise > 0: dB = dB * (1.0 + self.fb_noise * mx.random.normal(dB.shape))
                    self.BQp, self.BQm = _dale_step_mx(self.BQp, self.BQm, dB, cap=q_cap)

                gb = mx.mean(err_mx, axis=0)
                self.vb = self.vb * rec_f + gb * gb
                db = lr_q * gb / (mx.sqrt(self.vb) + 1e-5)
                self.bp, self.bm = _dale_step_mx(self.bp, self.bm, db, cap=3.5)

                gu_mx = dh_b @ (self.BWbp - self.BWbm) + dh_a @ (self.BWap - self.BWam)

                gWb = (dh_b.T @ u_net) * inv_P
                self.vWb = self.vWb * rec_f + gWb * gWb
                dWb = lr_w * gWb / (mx.sqrt(self.vWb) + 1e-5)
                self.Wbp, self.Wbm = _dale_step_mx(self.Wbp, self.Wbm, dWb, cap=1.5)
                self.BWbp, self.BWbm = _dale_step_mx(self.BWbp, self.BWbm, dWb, cap=1.5)
                gcb = mx.mean(dh_b, axis=0); self.vcb = self.vcb * rec_f + gcb * gcb
                self.cbp, self.cbm = _dale_step_mx(self.cbp, self.cbm, lr_w * gcb / (mx.sqrt(self.vcb) + 1e-5), cap=2.0)

                gWa = (dh_a.T @ u_net) * inv_P
                self.vWa = self.vWa * rec_f + gWa * gWa
                dWa = lr_w * gWa / (mx.sqrt(self.vWa) + 1e-5)
                self.Wap, self.Wam = _dale_step_mx(self.Wap, self.Wam, dWa, cap=1.5)
                self.BWap, self.BWam = _dale_step_mx(self.BWap, self.BWam, dWa, cap=1.5)
                gca = mx.mean(dh_a, axis=0); self.vca = self.vca * rec_f + gca * gca
                self.cap, self.cam = _dale_step_mx(self.cap, self.cam, lr_w * gca / (mx.sqrt(self.vca) + 1e-5), cap=2.0)

                gWrec = (dh_b.T @ h_prev) * inv_P
                self.vWrec = self.vWrec * rec_f + gWrec * gWrec
                self.Wrec_p, self.Wrec_m = _dale_step_mx(self.Wrec_p, self.Wrec_m, lr_rec * gWrec / (mx.sqrt(self.vWrec) + 1e-3), cap=1.2)

                gWs = ((dh_b + dh_a).T @ q_st) * inv_P
                self.vWs = self.vWs * rec_f + gWs * gWs
                self.Wsp, self.Wsm = _dale_step_mx(self.Wsp, self.Wsm, lr_qs * gWs / (mx.sqrt(self.vWs) + 1e-3), cap=1.2)

                ge_accum = mx.zeros((self.V, self.D), dtype=mx.float32)
                for k in range(self.N_LAG):
                    ids_k = hist_np[:, k]; msk_k = (ids_k > 1).astype(np.float32)
                    if np.any(msk_k > 0.5):
                        ids_safe = np.where(ids_k > 1, ids_k, 0).astype(np.int32)
                        ge_accum = ge_accum.at[mx.array(ids_safe, dtype=mx.int32)].add(gu_mx[:, k * self.D : (k + 1) * self.D] * mx.array(msk_k)[:, None])
                gu_tr = gu_mx[:, self.N_LAG * self.D :].reshape(P, self.N_TR, self.D)
                ge_hist = mx.einsum("kt,ptd->pkd", self.tw_mx, gu_tr)
                h_mask = mx.array((hist_np > 1).astype(np.float32))[:, :, None]
                h_safe = mx.array(np.where(hist_np > 1, hist_np, 0).astype(np.int32))
                ge_accum = ge_accum.at[h_safe.reshape(-1)].add((ge_hist * h_mask).reshape(-1, self.D))
                ge_accum = ge_accum * inv_P
                act_e = (mx.sum(mx.abs(ge_accum), axis=1, keepdims=True) > 1e-9).astype(mx.float32)
                self.vE = self.vE * (1.0 - (1.0 - rec_f) * act_e) + ge_accum * ge_accum
                dE = (lr_e * ge_accum / (mx.sqrt(self.vE) + 1e-5)) * act_e
                if not self.freeze_e:
                    self.Ep, self.Em = _dale_step_mx(self.Ep, self.Em, dE, cap=1.5)
                self.Ep = self.Ep.at[:2].multiply(0.0); self.Em = self.Em.at[:2].multiply(0.0)

            # Update causal fast-weight Hebbian induction matrix M_ind (during BOTH train & eval — 100% causal online STP!)
            if self.use_ind:
                w0v_c = ((cur_mx > 1).astype(mx.float32) * val_mx)
                M_ind = 0.985 * M_ind
                M_ind = M_ind.at[p_vec_mx, w0_safe].add(k_ind * w0v_c[:, None])
                Z_ind = 0.985 * Z_ind + k_ind * w0v_c[:, None]
            h_prev = h_bac

            if return_outputs:
                mx.eval(spk_mx)
                out_spk[s] = np.array(spk_mx, dtype=np.float32)
            elif (s + 1) % 16 == 0 or s == S - 1:
                mx.eval(
                    tr_p, tr_m, q_st, hab, h_prev, M_ind, Z_ind, ret_mx, rho_mx, wret_mx, wind_mx,
                    self.Ep, self.Em, self.Wbp, self.Wbm, self.BWbp, self.BWbm, self.cbp, self.cbm,
                    self.Wap, self.Wam, self.BWap, self.BWam, self.cap, self.cam,
                    self.Wrec_p, self.Wrec_m, self.Wsp, self.Wsm,
                    self.Qp, self.Qm, self.BQp, self.BQm, self.bp, self.bm,
                    self.vE, self.vWb, self.vcb, self.vWa, self.vca, self.vWrec, self.vWs, self.vQ, self.vb,
                )
            if log_every > 0 and (s + 1) % log_every == 0:
                dt_now = time.perf_counter() - t_start
                done_w = (s + 1) * P
                print(f"    [BAC-Q6-HH] {done_w:,}/{S*P:,} words ({done_w/dt_now:,.0f} w/s, {dt_now:.1f}s)", flush=True)

        if do_learn:
            mx.eval(ret_mx, rho_mx, wret_mx, wind_mx)
            self.ret_rate = np.array(ret_mx, dtype=np.float32)
            self.rho_base = np.array(rho_mx, dtype=np.float32)
            self.w_ret_p2 = np.array(wret_mx, dtype=np.float32)
            self.w_ind = np.array(wind_mx, dtype=np.float32)
        return out_spk

    def train_stream(self, ids: np.ndarray, n_readers: int = 32, **kw):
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
            r = int(np.argmin(lens)); chunks[r].append(ids[a:b]); lens[r] += (b - a)
        S = int(lens.max())
        prev1 = np.ones((S, P), dtype=np.int32); cur = np.zeros((S, P), dtype=np.int32); val = np.zeros((S, P), dtype=np.float32)
        for r in range(P):
            seq = np.concatenate(chunks[r]); Lr = len(seq)
            prev1[0, r] = 1
            if Lr > 1: prev1[1:Lr, r] = seq[:-1]
            cur[:Lr, r] = seq; val[1:Lr, r] = 1.0
        self._run_readers(prev1, cur, val, do_learn=True, return_outputs=False, **kw)

    def eval_stream_parallel_stories(self, ids: np.ndarray, batch_stories: int = 32, **kw):
        ids = np.asarray(ids, dtype=np.int32)
        T = len(ids)
        eos_pos = np.nonzero(ids == 1)[0]
        starts = np.concatenate([[0], eos_pos[:-1] + 1]) if len(eos_pos) > 0 else np.array([0])
        ends = np.concatenate([eos_pos + 1, [T]]) if len(eos_pos) > 0 and eos_pos[-1] < T - 1 else (eos_pos + 1)
        n_st = len(starts)
        out_spk = np.zeros((T, self.V), dtype=np.float32)
        for b0 in range(0, n_st, batch_stories):
            b1 = min(n_st, b0 + batch_stories); B = b1 - b0
            slens = [int(ends[i] - starts[i]) for i in range(b0, b1)]; S = max(slens)
            prev1 = np.ones((S, B), dtype=np.int32); cur = np.zeros((S, B), dtype=np.int32); val = np.zeros((S, B), dtype=np.float32)
            for j, si in enumerate(range(b0, b1)):
                a, b = int(starts[si]), int(ends[si]); Lj = b - a; seq = ids[a:b]
                prev1[0, j] = 1
                if Lj > 1: prev1[1:Lj, j] = seq[:-1]
                cur[:Lj, j] = seq; val[1:Lj, j] = 1.0
            spk_b = self._run_readers(prev1, cur, val, do_learn=False, return_outputs=True, **kw)
            for j, si in enumerate(range(b0, b1)):
                a, b = int(starts[si]), int(ends[si]); Lj = b - a
                out_spk[a:b] = spk_b[:Lj, j]
        return out_spk

    def check_invariants(self) -> dict:
        d_q = float(mx.max(mx.abs(self.Qp - self.BQp)) + mx.max(mx.abs(self.Qm - self.BQm)))
        all_syn = [
            self.Ep, self.Em, self.Wbp, self.Wbm, self.BWbp, self.BWbm,
            self.Wap, self.Wam, self.BWap, self.BWam,
            self.Wrec_p, self.Wrec_m, self.Wsp, self.Wsm,
            self.Qp, self.Qm, self.BQp, self.BQm, self.WKp_ind, self.WKm_ind,
        ]
        min_syn = min(float(mx.min(x)) for x in all_syn)
        return {"max_q_bq_diff": d_q, "min_synapse": min_syn}

    def save_weights(self, path: str):
        np.savez(
            path,
            Ep=np.array(self.Ep), Em=np.array(self.Em),
            Wbp=np.array(self.Wbp), Wbm=np.array(self.Wbm),
            BWbp=np.array(self.BWbp), BWbm=np.array(self.BWbm),
            cbp=np.array(self.cbp), cbm=np.array(self.cbm),
            Wap=np.array(self.Wap), Wam=np.array(self.Wam),
            BWap=np.array(self.BWap), BWam=np.array(self.BWam),
            cap=np.array(self.cap), cam=np.array(self.cam),
            Wrec_p=np.array(self.Wrec_p), Wrec_m=np.array(self.Wrec_m),
            Wsp=np.array(self.Wsp), Wsm=np.array(self.Wsm),
            Qp=np.array(self.Qp), Qm=np.array(self.Qm),
            BQp=np.array(self.BQp), BQm=np.array(self.BQm),
            bp=np.array(self.bp), bm=np.array(self.bm),
            WKp_ind=np.array(self.WKp_ind), WKm_ind=np.array(self.WKm_ind),
            ret_rate=self.ret_rate, rho_base=self.rho_base,
            w_ret_p2=self.w_ret_p2, w_ind=self.w_ind,
        )

    def load_weights(self, path: str):
        z = np.load(path)
        for k in (
            "Ep", "Em", "Wbp", "Wbm", "BWbp", "BWbm", "cbp", "cbm",
            "Wap", "Wam", "BWap", "BWam", "cap", "cam", "Wrec_p", "Wrec_m",
            "Wsp", "Wsm", "Qp", "Qm", "BQp", "BQm", "bp", "bm", "WKp_ind", "WKm_ind",
        ):
            if k in z: setattr(self, k, mx.array(z[k], dtype=mx.float32))
        for k in ("ret_rate", "rho_base", "w_ret_p2", "w_ind"):
            if k in z: setattr(self, k, z[k].astype(np.float32))
