"""Shunting GABA-A + Fast-Weight Hebbian Content Attention + 2-Layer Deep Continuous dt = 0.10 ms HH Cortex.

ANNOTATION (Separate, Annotated, Reversible Module — Exp 39+ GPT-2-Attack Architecture):
  Directly targets every quantitative bottleneck identified in Exp 37 & Exp 38b to push continuous
  dt = 0.10 ms Traub-Miles HH language modeling toward converged GPT-2 PPL — with ZERO backprop,
  ZERO BPTT, ZERO softmax, ZERO weight copying, and 100% Dale's Law (`W >= 0`):

  1. Real Biophysical Shunting GABA-A Conductance L5_2 (`_SHUNT_L5_HH_SOURCE`):
       - Fixes Exp 37/38b's 12.8%-20.7% zero-spike cliff (`Z0`) caused by unbounded negative currents
         blasting inhibited words to -15 uA/cm^2!
       - Net excitation (`z > 0`) drives AMPA depolarizing current `I_exc = l5_gain * z` across 16
         heterogeneous staggered-rheobase Traub-Miles HH neurons/word (16,384 L5_2 HH E/reader).
       - Net inhibition (`z < 0`) drives genuine biophysical shunting GABA-A conductance
         `g_GABA = k_shunt * (-z)` reversing at `E_GABA = -75 mV` inside `hh_pyr_step_gaba`!
       - Low-rheobase sentinel cells (`stg = 0, 1`) with in-vivo OU synaptic background noise smoothly
         divisively shunt down toward ~0.2-1 spikes instead of falling off a 0-spike cliff!

  2. 4-Head Biophysical Fast-Weight Hebbian Content-Addressed Attention (`M_fast`, ZERO softmax, O(1)!):
       - Unlike positional Time Cells (which only index *how far back*), cortical fast-weight STP
         synapses `M_fast[h, d, k]` bind every earlier story word's sparse quadratic NMDA key spikes
         `k_m = [W_K @ h_m]_+^2` to its contextual state `v_m = h_m` via strictly local Hebbian STP:
             M_fast <- gamma * M_fast + v_m (x) k_m,   Z_fast <- gamma * Z_fast + k_m   (cleared at <eos>)
       - At any later word (5 or 100 words later!), sparse quadratic query spikes `q_t = [W_Q @ h_t]_+^2`
         retrieve exact content-matched story episodes via PV divisive linear normalization:
             rr_fast = (M_fast @ q_t) / (Z_fast . q_t + eps_fast)
       - Strictly local learning via zero-start feedback `BW_fast` (`max|Wf - BWf| == 0.0`, ZERO BPTT!).

  3. 4-Head Multi-Scale Time-Cell Lookback + Properly Normalized 2-Layer Deep HH (`L2/3_2 -> L2/3_3`):
       - Preserves the -1.0 PPL active-word depth gain discovered in Exp 38b D1 while scaling the
         skip+L2 readout by `1 / sqrt(2)` so `z_l5` variance stays perfectly calibrated!
"""

import time
import numpy as np
import mlx.core as mx

from .neurons import build_hh_lut, pyr_resting_state, pv_resting_state
from .deep_hh_cortex import (
    _DEEP_HEADER,
    _get_dk_l23,
    _get_dk_echo,
    _dale_step_mx,
    N_STAG_DEEP,
    TG_ECHO,
)


_SHUNT_L5_HH_SOURCE = """
    // Biophysical Shunting GABA-A (E_GABA = -75 mV) + 16-Cell Heterogeneous Staggered-Rheobase L5_2 HH!
    // Net excitation (z > 0) -> depolarizing AMPA current I_exc = l5_gain * z.
    // Net inhibition (z < 0) -> shunting GABA-A conductance g_GABA = k_shunt * (-z) inside hh_pyr_step_gaba!
    // Low-rheobase sentinel cells (stg = 0, 1) + OU synaptic background noise eliminate the Z0 cliff!
    const uint tid = thread_position_in_threadgroup.x;
    const uint r   = threadgroup_position_in_grid.x;
    const device float4* lut4 = (const device float4*)lut;

    const int n_steps  = iprm[0];
    const int V_dim    = iprm[1];
    const int WPT      = V_dim / 256;
    const int do_lrn   = iprm[2];
    const uint step_sd = (uint)iprm[3];

    const float dt       = fprm[0];
    const float eps_pv   = fprm[1];
    const float l5_gain  = fprm[2];
    const float l5_irheo = fprm[3];
    const float l5_span  = fprm[4];
    const float r_ceil   = fprm[5];
    const float th0_l5   = fprm[6];
    const float sigma_ou = fprm[7];
    const float ou_dec   = fprm[8];
    const float ou_inj   = fprm[9];
    const float power_p  = fprm[10];
    const float k_shunt  = fprm[11];  // shunting GABA-A conductance per unit negative z (mS/cm^2)

    threadgroup float tg_red[TG_ECHO];

    const float Vs_rest = rest_hh[0];
    const float m_rest  = rest_hh[1];
    const float h_rest  = rest_hh[2];
    const float n_rest  = rest_hh[3];
    const float pM_rest = rest_hh[4];

    float local_r[4];
    float local_sum = 0.0f;
    const int base_r = (int)r * V_dim;
    const float noise_margin = 2.6f * sigma_ou;

    for (int wi = 0; wi < WPT; wi++) {
        int v = wi * 256 + (int)tid;
        int spk_v = 0;
        if (v > 0) {
            float zv = z_in[base_r + v];
            float I_exc   = (zv > 0.0f) ? (l5_gain * zv) : 0.0f;
            float g_shunt = (zv < 0.0f) ? (k_shunt * (-zv)) : 0.0f;
            // Effective depolarizing drive shift under shunting conductance g_shunt (for safe skip test):
            // At resting V ~ -65 mV, g_shunt * (-75 - (-65)) = -10 * g_shunt; at threshold ~ -52 mV, -23 * g_shunt
            float sh_est = 14.0f * g_shunt;

            for (int stg = 0; stg < N_STAG_DEEP; stg++) {
                float u_s = (float)stg / (float)(N_STAG_DEEP - 1);
                float th_off = th0_l5 + l5_span * metal::fast::pow(u_s, power_p);
                float ic_e = l5_irheo - th_off + I_exc;
                float eff_est = ic_e - sh_est;
                bool use_ou = (sigma_ou > 1e-4f) && (eff_est > 1.0f - noise_margin) && (eff_est < 5.0f + noise_margin);
                if (eff_est > 1.2f || use_ou) {
                    float Vs = Vs_rest, m = m_rest, h = h_rest, n = n_rest, pM = pM_rest;
                    float I_ou = 0.0f;
                    uint rng_base = (step_sd * 1315423911u) ^ ((uint)r * 2654435761u) ^ ((uint)v * 2246822519u) ^ ((uint)stg * 3266489917u);
                    if (use_ou) {
                        for (int k = 0; k < n_steps; k++) {
                            if ((k & 3) == 0) {
                                I_ou = ou_dec * I_ou + ou_inj * hash_u11(rng_base + (uint)k);
                            }
                            if (hh_pyr_step_gaba(lut4, Vs, m, h, n, pM, ic_e + I_ou, g_shunt, dt)) spk_v++;
                        }
                    } else {
                        for (int k = 0; k < n_steps; k++) {
                            if (hh_pyr_step_gaba(lut4, Vs, m, h, n, pM, ic_e, g_shunt, dt)) spk_v++;
                        }
                    }
                }
            }
        }
        float rv = (v > 0) ? (float)spk_v : 0.0f;
        local_r[wi] = rv;
        out_spk[base_r + v] = rv;
        if (v > 0) local_sum += (rv + eps_pv);
    }

    // Exact global PV divisive linear normalization across ALL V_dim word assemblies (ZERO softmax!)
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


_SK_L5 = None


def _get_sk_l5():
    global _SK_L5
    if _SK_L5 is None:
        _SK_L5 = mx.fast.metal_kernel(
            name="shunting_l5_16_hh_v1",
            input_names=["lut", "rest_hh", "iprm", "fprm", "z_in", "cur_ids", "valid_in"],
            output_names=["out_spk", "out_p2_act", "out_err"],
            header=_DEEP_HEADER,
            source=_SHUNT_L5_HH_SOURCE,
        )
    return _SK_L5


class ShuntingFastWeightHHCortex:
    """Shunting-GABA L5_2 + 4-Head Fast-Weight Hebbian Content Attention + 4-Head Time Cells + 2L Deep HH."""

    DELAYS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)
    RING_L = 72
    K_HIST = 24

    def __init__(
        self,
        vocab_size: int = 1024,
        hidden_dim: int = 512,
        feat_dim: int = 128,
        n_lag: int = 4,
        n_heads: int = 4,
        key_dim: int = 32,
        use_layer2: bool = True,
        use_fastweight: bool = True,
        alphas: tuple[float, ...] = (0.55, 0.28, 0.14, 0.06, 0.025, 0.010),
        dt: float = 0.10,
        seed: int = 32,
    ):
        assert vocab_size in (256, 512, 1024)
        assert hidden_dim % 256 == 0 and hidden_dim % n_heads == 0
        self.V = int(vocab_size)
        self.H = int(hidden_dim)
        self.D = int(feat_dim)
        self.N_LAG = int(n_lag)
        self.N_HEADS = int(n_heads)
        self.HD = self.H // self.N_HEADS
        self.DK = int(key_dim)
        self.use_layer2 = bool(use_layer2)
        self.use_fastweight = bool(use_fastweight)
        self.H_OUT = (2 * self.H) if self.use_layer2 else self.H
        self.cat_scale = np.float32(1.0 / np.sqrt(2.0)) if self.use_layer2 else np.float32(1.0)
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
        self.delays_np = np.array(self.DELAYS, dtype=np.int32)
        self.delays_mx = mx.array(self.delays_np, dtype=mx.int32)
        self.ndl = len(self.DELAYS)
        self.k_idx_mx = mx.arange(self.ndl, dtype=mx.float32)

        rng = np.random.default_rng(seed)
        Ep = rng.uniform(0.0, 0.10, size=(self.V, self.D)).astype(np.float32)
        Em = rng.uniform(0.0, 0.10, size=(self.V, self.D)).astype(np.float32)
        Ep[:2] = 0.0; Em[:2] = 0.0
        sc_w = np.float32(1.0 / np.sqrt(self.DU))
        Wp = rng.uniform(0.0, 1.4 * sc_w, size=(self.H, self.DU)).astype(np.float32)
        Wm = rng.uniform(0.0, 1.4 * sc_w, size=(self.H, self.DU)).astype(np.float32)

        self.Ep = mx.array(Ep); self.Em = mx.array(Em)
        self.Wp = mx.array(Wp); self.Wm = mx.array(Wm)
        self.BWp = mx.zeros_like(self.Wp); self.BWm = mx.zeros_like(self.Wm)
        self.cp = mx.zeros((self.H,), dtype=mx.float32); self.cm = mx.zeros((self.H,), dtype=mx.float32)

        # Layer 2 (L2/3_2 -> L2/3_3) Dale synapses + zero-start feedback BW2
        sc_w2 = np.float32(1.0 / np.sqrt(self.H))
        W2p = rng.uniform(0.0, 1.4 * sc_w2, size=(self.H, self.H)).astype(np.float32)
        W2m = rng.uniform(0.0, 1.4 * sc_w2, size=(self.H, self.H)).astype(np.float32)
        self.W2p = mx.array(W2p); self.W2m = mx.array(W2m)
        self.BW2p = mx.zeros_like(self.W2p); self.BW2m = mx.zeros_like(self.W2m)
        self.c2p = mx.zeros((self.H,), dtype=mx.float32); self.c2m = mx.zeros((self.H,), dtype=mx.float32)

        # L5_2 Readout Q [V, H_OUT] + zero-start BQ
        self.Qp = mx.zeros((self.V, self.H_OUT), dtype=mx.float32)
        self.Qm = mx.zeros((self.V, self.H_OUT), dtype=mx.float32)
        self.BQp = mx.zeros_like(self.Qp); self.BQm = mx.zeros_like(self.Qm)
        self.bp = mx.full((self.V,), 0.25, dtype=mx.float32); self.bm = mx.zeros((self.V,), dtype=mx.float32)

        # Story-entity trace q_st -> L2/3_2
        self.Wsp = mx.zeros((self.H, self.V), dtype=mx.float32)
        self.Wsm = mx.zeros((self.H, self.V), dtype=mx.float32)

        # 4-Head Time-Cell Lookback
        self.Wrp = mx.zeros((self.H, self.H), dtype=mx.float32)
        self.Wrm = mx.zeros((self.H, self.H), dtype=mx.float32)
        self.BWrp = mx.zeros_like(self.Wrp); self.BWrm = mx.zeros_like(self.Wrm)
        self.amu_p = mx.zeros((self.N_HEADS, self.H), dtype=mx.float32)
        self.amu_m = mx.zeros((self.N_HEADS, self.H), dtype=mx.float32)
        self.asg_p = mx.zeros((self.N_HEADS, self.H), dtype=mx.float32)
        self.asg_m = mx.zeros((self.N_HEADS, self.H), dtype=mx.float32)
        self.bmu = mx.array(np.linspace(-1.2, 1.1, self.N_HEADS, dtype=np.float32), dtype=mx.float32)
        self.bsg = mx.full((self.N_HEADS,), 0.4, dtype=mx.float32)

        # 4-Head Biophysical Fast-Weight Hebbian Content Attention (ZERO softmax, Dale >= 0, zero-start BWf!)
        self.Wfp = mx.zeros((self.H, self.H), dtype=mx.float32)
        self.Wfm = mx.zeros((self.H, self.H), dtype=mx.float32)
        self.BWfp = mx.zeros_like(self.Wfp); self.BWfm = mx.zeros_like(self.Wfm)
        sc_qk = np.float32(1.0 / np.sqrt(self.H))
        WQp = rng.uniform(0.0, 1.2 * sc_qk, size=(self.N_HEADS * self.DK, self.H)).astype(np.float32)
        WQm = rng.uniform(0.0, 1.2 * sc_qk, size=(self.N_HEADS * self.DK, self.H)).astype(np.float32)
        WKp = rng.uniform(0.0, 1.2 * sc_qk, size=(self.N_HEADS * self.DK, self.H)).astype(np.float32)
        WKm = rng.uniform(0.0, 1.2 * sc_qk, size=(self.N_HEADS * self.DK, self.H)).astype(np.float32)
        self.WQp = mx.array(WQp); self.WQm = mx.array(WQm)
        self.WKp = mx.array(WKp); self.WKm = mx.array(WKm)

        # Per-synapse local metaplastic stiffness + VLEAK
        self.vE = mx.full((self.V, self.D), 1e-4, dtype=mx.float32)
        self.vW = mx.full((self.H, self.DU), 1e-4, dtype=mx.float32)
        self.vW2 = mx.full((self.H, self.H), 3e-4, dtype=mx.float32)
        self.vQ = mx.full((self.V, self.H_OUT), 1e-4, dtype=mx.float32)
        self.vc = mx.full((self.H,), 1e-4, dtype=mx.float32)
        self.vc2 = mx.full((self.H,), 3e-4, dtype=mx.float32)
        self.vb = mx.full((self.V,), 1e-4, dtype=mx.float32)
        self.vWs = mx.full((self.H, self.V), 1e-3, dtype=mx.float32)
        self.vWr = mx.full((self.H, self.H), 1e-3, dtype=mx.float32)
        self.vWf = mx.full((self.H, self.H), 1e-3, dtype=mx.float32)
        self.vWQ = mx.full((self.N_HEADS * self.DK, self.H), 1e-3, dtype=mx.float32)
        self.vWK = mx.full((self.N_HEADS * self.DK, self.H), 1e-3, dtype=mx.float32)

        self.ret_rate = np.full(self.V, 0.004, dtype=np.float32)
        self.rho_base = np.full(self.V, 1.0 / self.V, dtype=np.float32)
        self.w_ret_p2 = np.full(self.V, 0.35, dtype=np.float32)

        self._k_l23 = _get_dk_l23()
        self._k_echo = _get_dk_echo()
        self._k_l5 = _get_sk_l5()

    def _hh_l23(self, a_h: mx.array, n_steps: int, l23_gain: float, l23_i0: float, l23_rmax: float) -> mx.array:
        P = int(a_h.shape[0])
        iprm = mx.array([n_steps], dtype=mx.int32)
        fprm = mx.array([self.dt, l23_gain, l23_i0, l23_rmax], dtype=mx.float32)
        (out_h,) = self._k_l23(
            inputs=[self.lut_mx, self.rest_hh_mx, iprm, fprm, a_h.reshape(-1)],
            template=[],
            grid=(P * self.H, 1, 1),
            threadgroup=(TG_ECHO, 1, 1),
            output_shapes=[(P, self.H)],
            output_dtypes=[mx.float32],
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
            template=[],
            grid=(P * self.H, 1, 1),
            threadgroup=(TG_ECHO, 1, 1),
            output_shapes=[(P, self.H)],
            output_dtypes=[mx.float32],
        )
        return dh

    def _hh_l5(
        self, z_in: mx.array, cur_ids: mx.array, valid_in: mx.array,
        do_learn: bool, step_seed: int, n_steps: int, eps_pv: float,
        l5_gain: float, l5_irheo: float, l5_span: float,
        r_ceil: float, th0_l5: float, sigma_ou: float, power_p: float, k_shunt: float,
    ):
        P = int(z_in.shape[0])
        ou_dec = float(np.exp(-(self.dt * 4.0) / 5.0))
        ou_inj = float(sigma_ou * np.sqrt(max(0.0, 1.0 - ou_dec * ou_dec)) * np.sqrt(3.0))
        iprm = mx.array([n_steps, self.V, 1 if do_learn else 0, int(step_seed)], dtype=mx.int32)
        fprm = mx.array([
            self.dt, eps_pv, l5_gain, l5_irheo, l5_span,
            r_ceil, th0_l5, sigma_ou, ou_dec, ou_inj, power_p, k_shunt,
        ], dtype=mx.float32)
        spk, p2_act, err = self._k_l5(
            inputs=[self.lut_mx, self.rest_hh_mx, iprm, fprm, z_in.reshape(-1), cur_ids, valid_in],
            template=[],
            grid=(P * TG_ECHO, 1, 1),
            threadgroup=(TG_ECHO, 1, 1),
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
        n_steps_p1: int = 80,
        echo_sc: float = 0.45,
        eps_pv: float = 0.015,
        l23_gain: float = 5.0,
        l23_i0: float = 5.2,
        l23_rmax: float = 28.0,
        l5_gain: float = 5.2,
        l5_irheo: float = 1.85,
        l5_span: float = 34.0,
        r_ceil: float = 190.0,
        th0_l5: float = -0.75,
        sigma_ou: float = 1.35,
        power_p: float = 2.3,
        k_shunt: float = 0.16,
        ret_sc: float = 0.55,
        fw_gamma: float = 0.96,
        lr_q: float = 0.055,
        lr_w: float = 0.045,
        lr_w2: float = 0.030,
        lr_e: float = 0.045,
        lr_qs: float = 0.014,
        lr_ret: float = 0.008,
        lr_fw: float = 0.007,
        lr_qk: float = 0.010,
        lr_sel: float = 0.04,
        q_cap: float = 1.85,
        vleak: float = 250000.0,
        return_outputs: bool = False,
        log_every: int = 0,
    ):
        S, P = prev1_mat.shape
        l23_r1mx = l23_rmax * (float(n_steps_p1) / float(n_steps))

        hist_np = np.full((P, self.K_HIST), -1, dtype=np.int32)
        tr_p = mx.zeros((P, self.N_TR, self.D), dtype=mx.float32)
        tr_m = mx.zeros((P, self.N_TR, self.D), dtype=mx.float32)
        q_st = mx.zeros((P, self.V), dtype=mx.float32)
        hab = mx.ones((P, self.V), dtype=mx.float32)

        ring_h = mx.zeros((P, self.RING_L, self.H), dtype=mx.float32)
        rpos = np.zeros(P, dtype=np.int32)
        npos = np.zeros(P, dtype=np.int32)

        # Fast-weight cortical STP episodic memory (cleared at <eos>!)
        M_fast = mx.zeros((P, self.N_HEADS, self.HD, self.DK), dtype=mx.float32)
        Z_fast = mx.zeros((P, self.N_HEADS, self.DK), dtype=mx.float32)
        prev_h1_p1 = mx.zeros((P, self.H), dtype=mx.float32)
        prev_k_pre = mx.zeros((P, self.N_HEADS, self.DK), dtype=mx.float32)
        prev_v_h = mx.zeros((P, self.N_HEADS, self.HD), dtype=mx.float32)

        rec_f = float(1.0 - float(P) / vleak)
        inv_P = np.float32(1.0 / float(P))
        p_idx_mx = mx.arange(P, dtype=mx.int32)[:, None]
        p_vec_mx = mx.arange(P, dtype=mx.int32)

        ret_mx = mx.array(self.ret_rate, dtype=mx.float32)
        rho_mx = mx.array(self.rho_base, dtype=mx.float32)
        wret_mx = mx.array(self.w_ret_p2, dtype=mx.float32)

        if not do_learn:
            E_ev = self.Ep - self.Em
            W_ev = self.Wp - self.Wm
            W2_ev = self.W2p - self.W2m
            Q_ev = self.Qp - self.Qm
            c_ev = self.cp - self.cm
            c2_ev = self.c2p - self.c2m
            b_ev = self.bp - self.bm
            Ws_ev = self.Wsp - self.Wsm
            Wr_ev = self.Wrp - self.Wrm
            Wf_ev = self.Wfp - self.Wfm
            WQ_ev = self.WQp - self.WQm
            WK_ev = self.WKp - self.WKm
            amu_ev = self.amu_p - self.amu_m
            asg_ev = self.asg_p - self.asg_m
            log_lift_ev = mx.maximum(0.0, mx.log(mx.maximum(ret_mx, 1e-5) / (rho_mx + 1e-4)))
            log_lift_ev = log_lift_ev.at[:2].multiply(0.0)
            mx.eval(E_ev, W_ev, W2_ev, Q_ev, c_ev, c2_ev, b_ev, Ws_ev, Wr_ev, Wf_ev, WQ_ev, WK_ev, amu_ev, asg_ev, log_lift_ev)

        out_spk = np.zeros((S, P, self.V), dtype=np.float32) if return_outputs else None
        t_start = time.perf_counter()

        for s in range(S):
            w1_row = prev1_mat[s]
            w0_row = cur_mat[s]
            val_row = valid_mat[s]
            is_eos = (w1_row == 1)

            for r in range(P):
                if is_eos[r]:
                    hist_np[r, :] = -1
                    rpos[r] = 0; npos[r] = 0
                else:
                    hist_np[r, 1:] = hist_np[r, :-1]
                    hist_np[r, 0] = w1_row[r]

            w1_safe = np.where(w1_row > 1, w1_row, 0).astype(np.int32)
            w1_valid_f = (w1_row > 1).astype(np.float32)
            not_eos_f = (~is_eos).astype(np.float32)
            w1_mx = mx.array(w1_safe, dtype=mx.int32)
            w1_val_mx = mx.array(w1_valid_f, dtype=mx.float32)
            not_eos_mx = mx.array(not_eos_f, dtype=mx.float32)

            al_b = self.alphas_mx[None, :, None]
            ep_w = self.Ep[w1_mx][:, None, :]
            em_w = self.Em[w1_mx][:, None, :]
            tr_p = not_eos_mx[:, None, None] * (tr_p * (1.0 - al_b * w1_val_mx[:, None, None]) + (al_b * w1_val_mx[:, None, None]) * ep_w)
            tr_m = not_eos_mx[:, None, None] * (tr_m * (1.0 - al_b * w1_val_mx[:, None, None]) + (al_b * w1_val_mx[:, None, None]) * em_w)

            q_st = not_eos_mx[:, None] * (0.985 * q_st)
            hab_w1 = hab[p_vec_mx, w1_mx]
            q_inc = 0.80 * (hab_w1 ** 1.3) * w1_val_mx * not_eos_mx
            q_st = mx.minimum(1.0, q_st.at[p_vec_mx, w1_mx].add(q_inc))
            hab = mx.minimum(1.0, hab + 0.005 * (1.0 - hab))
            hab[p_vec_mx, w1_mx] = mx.where(w1_val_mx > 0.5, mx.maximum(0.05, hab_w1 * 0.45), hab_w1)

            if self.use_fastweight:
                M_fast = M_fast * not_eos_mx[:, None, None, None]
                Z_fast = Z_fast * not_eos_mx[:, None, None]

            E_cur = (self.Ep - self.Em) if do_learn else E_ev
            lag_ids = hist_np[:, :self.N_LAG]
            lag_safe = np.where(lag_ids > 1, lag_ids, 0).astype(np.int32)
            lag_mask = mx.array((lag_ids > 1).astype(np.float32))[:, :, None]
            lag_feats = (E_cur[mx.array(lag_safe, dtype=mx.int32)] * lag_mask).reshape(P, self.N_LAG * self.D)
            u_net = mx.concatenate([lag_feats, (tr_p - tr_m).reshape(P, self.N_TR * self.D)], axis=1)

            if do_learn:
                a_h1_base = u_net @ (self.Wp - self.Wm).T + (self.cp - self.cm)[None, :] + q_st @ (self.Wsp - self.Wsm).T
            else:
                a_h1_base = u_net @ W_ev.T + c_ev[None, :] + q_st @ Ws_ev.T

            # === PASS 1 (8 ms L2/3_2 HH) -> 4-HEAD TIME-CELL + 4-HEAD FAST-WEIGHT CONTENT ATTENTION ===
            h1_p1 = self._hh_l23(a_h1_base, n_steps_p1, l23_gain, l23_i0, l23_r1mx)
            npos_mx = mx.array(npos, dtype=mx.int32)[:, None]
            avail_tc = (self.delays_mx[None, :] <= npos_mx).astype(mx.float32)
            has_tc = (mx.sum(avail_tc, axis=1, keepdims=True) > 0.5).astype(mx.float32)
            has_tc_any = bool(np.any(npos > 0))
            a_h1_tot = a_h1_base
            rr_tc = None; wk_h = None; mu_h = None; sg_h = None; h_dly_h = None
            if has_tc_any:
                amu_net = (self.amu_p - self.amu_m) if do_learn else amu_ev
                asg_net = (self.asg_p - self.asg_m) if do_learn else asg_ev
                s1 = mx.clip(0.5 + 0.25 * (self.bmu[None, :] + h1_p1 @ amu_net.T), 0.02, 0.98)
                s2 = mx.clip(0.5 + 0.25 * (self.bsg[None, :] + h1_p1 @ asg_net.T), 0.02, 0.98)
                mu_h = float(self.ndl - 1) * s1[:, :, None]
                sg_h = (0.8 + 3.2 * s2)[:, :, None]
                dist = (self.k_idx_mx[None, None, :] - mu_h) / sg_h
                raw_w = (mx.maximum(0.0, 1.0 - dist * dist) + 0.02) * avail_tc[:, None, :]
                wk_h = raw_w / mx.maximum(mx.sum(raw_w, axis=2, keepdims=True), 1e-6)
                rpos_mx = mx.array(rpos, dtype=mx.int32)[:, None]
                idxs_mx = (rpos_mx - self.delays_mx[None, :]) % self.RING_L
                h_dly_h = ring_h[p_idx_mx, idxs_mx].reshape(P, self.ndl, self.N_HEADS, self.HD)
                rr_tc = mx.einsum("phk,pkhd->phd", wk_h, h_dly_h).reshape(P, self.H) * has_tc
                a_h1_tot = a_h1_tot + (rr_tc @ (self.Wrp - self.Wrm).T if do_learn else rr_tc @ Wr_ev.T)

            # 4-Head Fast-Weight Hebbian Content Attention (ZERO softmax, O(1) across entire story!)
            rr_fw = None; q_pre = None; q_fw = None; den_fw = None; k_pre = None; k_fw = None
            if self.use_fastweight:
                WQ_cur = (self.WQp - self.WQm) if do_learn else WQ_ev
                WK_cur = (self.WKp - self.WKm) if do_learn else WK_ev
                q_pre = mx.clip(0.25 + (h1_p1 @ WQ_cur.T).reshape(P, self.N_HEADS, self.DK), 0.0, 2.0)
                q_fw = q_pre * q_pre   # quadratic NMDA coincidence sharpening (strictly >= 0!)
                k_pre = mx.clip(0.25 + (h1_p1 @ WK_cur.T).reshape(P, self.N_HEADS, self.DK), 0.0, 2.0)
                k_fw = k_pre * k_pre
                if has_tc_any:
                    num_fw = mx.einsum("phdk,phk->phd", M_fast, q_fw)
                    den_fw = mx.sum(Z_fast * q_fw, axis=2, keepdims=True) + 0.5
                    rr_fw = (num_fw / den_fw).reshape(P, self.H) * has_tc
                    a_h1_tot = a_h1_tot + (rr_fw @ (self.Wfp - self.Wfm).T if do_learn else rr_fw @ Wf_ev.T)

            # === PASS 2: LAYER 1 (L2/3_2) -> LAYER 2 (L2/3_3) -> SHUNTING-GABA 16-CELL L5_2 HH ===
            h1_out = self._hh_l23(a_h1_tot, n_steps, l23_gain, l23_i0, l23_rmax)

            if self.use_layer2:
                a_h2 = (h1_out @ (self.W2p - self.W2m).T + (self.c2p - self.c2m)[None, :]) if do_learn else (h1_out @ W2_ev.T + c2_ev[None, :])
                h2_out = self._hh_l23(a_h2, n_steps, l23_gain, l23_i0, l23_rmax)
                h_cat = mx.concatenate([h1_out, h2_out], axis=1) * self.cat_scale
            else:
                h_cat = h1_out

            if do_learn:
                log_lift = mx.maximum(0.0, mx.log(mx.maximum(ret_mx, 1e-5) / (rho_mx + 1e-4)))
                log_lift = log_lift.at[:2].multiply(0.0)
                st_drive = (q_st * log_lift[None, :]) * (ret_sc * wret_mx[None, :])
                z_l5 = h_cat @ (self.Qp - self.Qm).T + (self.bp - self.bm)[None, :] + st_drive
            else:
                st_drive = (q_st * log_lift_ev[None, :]) * (ret_sc * wret_mx[None, :])
                z_l5 = h_cat @ Q_ev.T + b_ev[None, :] + st_drive

            cur_mx = mx.array(w0_row, dtype=mx.int32)
            val_mx = mx.array(val_row, dtype=mx.float32)
            spk_mx, p2_act_mx, err_mx = self._hh_l5(
                z_l5, cur_mx, val_mx, do_learn=do_learn, step_seed=s + (0 if do_learn else 777777),
                n_steps=n_steps, eps_pv=eps_pv, l5_gain=l5_gain, l5_irheo=l5_irheo, l5_span=l5_span,
                r_ceil=r_ceil, th0_l5=th0_l5, sigma_ou=sigma_ou, power_p=power_p, k_shunt=k_shunt,
            )

            # === PHASE 2: LOCAL TWO-PHASE APICAL ECHO & DALE E/I PLASTICITY ===
            if do_learn:
                BQ_net = self.BQp - self.BQm
                a_p1_cat = (p2_act_mx @ BQ_net) * self.cat_scale
                w0_safe = mx.maximum(cur_mx, 0)
                a_p2_cat = BQ_net[w0_safe] * self.cat_scale

                if self.use_layer2:
                    dh2_mx = self._hh_l23_echo(
                        a_h2, a_p1_cat[:, self.H :], a_p2_cat[:, self.H :], cur_mx, val_mx,
                        n_steps=n_steps, echo_sc=echo_sc, l23_gain=l23_gain, l23_i0=l23_i0, l23_rmax=l23_rmax,
                    )
                    BW2_net = self.BW2p - self.BW2m
                    a_p2_l1_tot = a_p2_cat[:, : self.H] + 0.50 * (dh2_mx @ BW2_net)
                    dh1_mx = self._hh_l23_echo(
                        a_h1_tot, a_p1_cat[:, : self.H], a_p2_l1_tot, cur_mx, val_mx,
                        n_steps=n_steps, echo_sc=echo_sc, l23_gain=l23_gain, l23_i0=l23_i0, l23_rmax=l23_rmax,
                    )
                else:
                    dh1_mx = self._hh_l23_echo(
                        a_h1_tot, a_p1_cat, a_p2_cat, cur_mx, val_mx,
                        n_steps=n_steps, echo_sc=echo_sc, l23_gain=l23_gain, l23_i0=l23_i0, l23_rmax=l23_rmax,
                    )

                w0_hit = mx.zeros((P, self.V), dtype=mx.float32)
                w0_val = ((cur_mx > 0).astype(mx.float32) * val_mx)
                w0_hit = w0_hit.at[p_vec_mx, w0_safe].add(w0_val)
                rho_mx = rho_mx * (1.0 - 0.0005 * float(P)) + 0.0005 * mx.sum(w0_hit, axis=0)
                ret_mx = mx.clip(ret_mx + 0.010 * mx.mean(q_st * (w0_hit - q_st * ret_mx[None, :]), axis=0), 1e-5, 0.8)
                wret_mx = mx.clip(wret_mx + 0.012 * mx.mean(err_mx * (q_st * log_lift[None, :]), axis=0), 0.0, 2.0)

                gQ = (err_mx.T @ h_cat) * inv_P
                self.vQ = self.vQ * rec_f + gQ * gQ
                dQ = lr_q * gQ / (mx.sqrt(self.vQ) + 1e-4)
                self.Qp, self.Qm = _dale_step_mx(self.Qp, self.Qm, dQ, cap=q_cap)
                self.BQp, self.BQm = _dale_step_mx(self.BQp, self.BQm, dQ, cap=q_cap)

                gb = mx.mean(err_mx, axis=0)
                self.vb = self.vb * rec_f + gb * gb
                db = lr_q * gb / (mx.sqrt(self.vb) + 1e-4)
                self.bp, self.bm = _dale_step_mx(self.bp, self.bm, db, cap=3.0)

                if self.use_layer2:
                    gW2 = (dh2_mx.T @ h1_out) * inv_P
                    self.vW2 = self.vW2 * rec_f + gW2 * gW2
                    dW2 = lr_w2 * gW2 / (mx.sqrt(self.vW2) + 3e-4)
                    self.W2p, self.W2m = _dale_step_mx(self.W2p, self.W2m, dW2, cap=1.5)
                    self.BW2p, self.BW2m = _dale_step_mx(self.BW2p, self.BW2m, dW2, cap=1.5)
                    gc2 = mx.mean(dh2_mx, axis=0)
                    self.vc2 = self.vc2 * rec_f + gc2 * gc2
                    dc2 = lr_w2 * gc2 / (mx.sqrt(self.vc2) + 3e-4)
                    self.c2p, self.c2m = _dale_step_mx(self.c2p, self.c2m, dc2, cap=2.0)

                gu_mx = dh1_mx @ (self.BWp - self.BWm)

                gWs = (dh1_mx.T @ q_st) * inv_P
                self.vWs = self.vWs * rec_f + gWs * gWs
                dWs = lr_qs * gWs / (mx.sqrt(self.vWs) + 1e-3)
                self.Wsp, self.Wsm = _dale_step_mx(self.Wsp, self.Wsm, dWs, cap=1.2)

                if has_tc_any:
                    gr_mx = dh1_mx @ (self.BWrp - self.BWrm)
                    gWr = (dh1_mx.T @ rr_tc) * inv_P
                    self.vWr = self.vWr * rec_f + gWr * gWr
                    dWr = lr_ret * gWr / (mx.sqrt(self.vWr) + 1e-3)
                    self.Wrp, self.Wrm = _dale_step_mx(self.Wrp, self.Wrm, dWr, cap=1.2)
                    self.BWrp, self.BWrm = _dale_step_mx(self.BWrp, self.BWrm, dWr, cap=1.2)

                    gr_h = gr_mx.reshape(P, self.N_HEADS, self.HD)
                    u_hk = mx.einsum("pkhd,phd->phk", h_dly_h, gr_h)
                    u_bar = mx.sum(wk_h * u_hk, axis=2, keepdims=True)
                    adv = (u_hk - u_bar) * avail_tc[:, None, :]
                    diff_k = self.k_idx_mx[None, None, :] - mu_h
                    dm = mx.sum(wk_h * adv * diff_k, axis=2) / (sg_h[:, :, 0] ** 2)
                    ds = mx.sum(wk_h * adv * (diff_k * diff_k), axis=2) / (sg_h[:, :, 0] ** 3)
                    g1 = mx.clip(lr_sel * dm * float(self.ndl - 1) * 0.25, -0.05, 0.05) * has_tc
                    g2 = mx.clip(lr_sel * ds * 3.2 * 0.25, -0.05, 0.05) * has_tc
                    self.amu_p, self.amu_m = _dale_step_mx(self.amu_p, self.amu_m, (g1.T @ h1_p1) * inv_P, cap=2.0)
                    self.asg_p, self.asg_m = _dale_step_mx(self.asg_p, self.asg_m, (g2.T @ h1_p1) * inv_P, cap=2.0)
                    self.bmu = mx.clip(self.bmu + mx.mean(g1, axis=0), -2.2, 2.2)
                    self.bsg = mx.clip(self.bsg + mx.mean(g2, axis=0), -2.0, 2.0)

                if self.use_fastweight and rr_fw is not None:
                    g_fw = dh1_mx @ (self.BWfp - self.BWfm)  # [P, H]
                    gWf = (dh1_mx.T @ rr_fw) * inv_P
                    self.vWf = self.vWf * rec_f + gWf * gWf
                    dWf = lr_fw * gWf / (mx.sqrt(self.vWf) + 1e-3)
                    self.Wfp, self.Wfm = _dale_step_mx(self.Wfp, self.Wfm, dWf, cap=1.2)
                    self.BWfp, self.BWfm = _dale_step_mx(self.BWfp, self.BWfm, dWf, cap=1.2)

                    # Local query update: shift q_h toward fast-weight keys whose values match g_fw!
                    g_fw_h = g_fw.reshape(P, self.N_HEADS, self.HD)
                    dq_fw = (mx.einsum("phdk,phd->phk", M_fast, g_fw_h) / den_fw) * (2.0 * q_pre) * has_tc[:, :, None]
                    gWQ = (dq_fw.reshape(P, self.N_HEADS * self.DK).T @ h1_p1) * inv_P
                    self.vWQ = self.vWQ * rec_f + gWQ * gWQ
                    dWQ = lr_qk * gWQ / (mx.sqrt(self.vWQ) + 1e-3)
                    self.WQp, self.WQm = _dale_step_mx(self.WQp, self.WQm, dWQ, cap=1.5)

                    # Local key update on previous step's key (1-step STP eligibility, ZERO BPTT!)
                    v_match = mx.sum(g_fw_h * prev_v_h, axis=2, keepdims=True) / den_fw  # [P, NH, 1]
                    dk_prev = v_match * q_fw * (2.0 * prev_k_pre) * has_tc[:, :, None]
                    gWK = (dk_prev.reshape(P, self.N_HEADS * self.DK).T @ prev_h1_p1) * inv_P
                    self.vWK = self.vWK * rec_f + gWK * gWK
                    dWK = lr_qk * gWK / (mx.sqrt(self.vWK) + 1e-3)
                    self.WKp, self.WKm = _dale_step_mx(self.WKp, self.WKm, dWK, cap=1.5)

                gW = (dh1_mx.T @ u_net) * inv_P
                self.vW = self.vW * rec_f + gW * gW
                dW = lr_w * gW / (mx.sqrt(self.vW) + 1e-4)
                self.Wp, self.Wm = _dale_step_mx(self.Wp, self.Wm, dW, cap=1.5)
                self.BWp, self.BWm = _dale_step_mx(self.BWp, self.BWm, dW, cap=1.5)

                gc = mx.mean(dh1_mx, axis=0)
                self.vc = self.vc * rec_f + gc * gc
                dc = lr_w * gc / (mx.sqrt(self.vc) + 1e-4)
                self.cp, self.cm = _dale_step_mx(self.cp, self.cm, dc, cap=2.0)

                ge_accum = mx.zeros((self.V, self.D), dtype=mx.float32)
                for k in range(self.N_LAG):
                    ids_k = hist_np[:, k]
                    msk_k = (ids_k > 1).astype(np.float32)
                    if np.any(msk_k > 0.5):
                        ids_safe = np.where(ids_k > 1, ids_k, 0).astype(np.int32)
                        gk = gu_mx[:, k * self.D : (k + 1) * self.D] * mx.array(msk_k)[:, None]
                        ge_accum = ge_accum.at[mx.array(ids_safe, dtype=mx.int32)].add(gk)
                gu_tr = gu_mx[:, self.N_LAG * self.D :].reshape(P, self.N_TR, self.D)
                ge_hist = mx.einsum("kt,ptd->pkd", self.tw_mx, gu_tr)
                h_mask = mx.array((hist_np > 1).astype(np.float32))[:, :, None]
                h_safe = mx.array(np.where(hist_np > 1, hist_np, 0).astype(np.int32))
                ge_accum = ge_accum.at[h_safe.reshape(-1)].add((ge_hist * h_mask).reshape(-1, self.D))

                ge_accum = ge_accum * inv_P
                act_e = (mx.sum(mx.abs(ge_accum), axis=1, keepdims=True) > 1e-9).astype(mx.float32)
                self.vE = self.vE * (1.0 - (1.0 - rec_f) * act_e) + ge_accum * ge_accum
                dE = (lr_e * ge_accum / (mx.sqrt(self.vE) + 1e-4)) * act_e
                self.Ep, self.Em = _dale_step_mx(self.Ep, self.Em, dE, cap=1.5)
                self.Ep = self.Ep.at[:2].multiply(0.0); self.Em = self.Em.at[:2].multiply(0.0)

            # Update Time-Cell ring buffer + Local Hebbian Fast-Weight STP synapses M_fast!
            wr_idx = mx.array(rpos % self.RING_L, dtype=mx.int32)
            ring_h[p_vec_mx, wr_idx] = h1_out
            rpos += 1; npos += 1

            if self.use_fastweight:
                v_cur_h = h1_out.reshape(P, self.N_HEADS, self.HD)
                M_fast = fw_gamma * M_fast + mx.einsum("phd,phk->phdk", v_cur_h, k_fw)
                Z_fast = fw_gamma * Z_fast + k_fw
                prev_h1_p1 = h1_p1
                prev_k_pre = k_pre
                prev_v_h = v_cur_h

            if return_outputs:
                mx.eval(spk_mx)
                out_spk[s] = np.array(spk_mx, dtype=np.float32)
            elif (s + 1) % 32 == 0 or s == S - 1:
                mx.eval(
                    tr_p, tr_m, q_st, hab, ring_h, M_fast, Z_fast, prev_h1_p1, prev_k_pre, prev_v_h,
                    ret_mx, rho_mx, wret_mx,
                    self.Ep, self.Em, self.Wp, self.Wm, self.BWp, self.BWm,
                    self.W2p, self.W2m, self.BW2p, self.BW2m, self.c2p, self.c2m,
                    self.Qp, self.Qm, self.BQp, self.BQm, self.cp, self.cm, self.bp, self.bm,
                    self.Wsp, self.Wsm, self.Wrp, self.Wrm, self.BWrp, self.BWrm,
                    self.Wfp, self.Wfm, self.BWfp, self.BWfm, self.WQp, self.WQm, self.WKp, self.WKm,
                    self.amu_p, self.amu_m, self.asg_p, self.asg_m, self.bmu, self.bsg,
                    self.vE, self.vW, self.vW2, self.vQ, self.vc, self.vc2, self.vb,
                    self.vWs, self.vWr, self.vWf, self.vWQ, self.vWK,
                )
            if log_every > 0 and (s + 1) % log_every == 0:
                dt_now = time.perf_counter() - t_start
                done_w = (s + 1) * P
                print(f"    [ShuntFW-HH] {done_w:,}/{S*P:,} words ({done_w/dt_now:,.0f} w/s, {dt_now:.1f}s)", flush=True)

        if do_learn:
            mx.eval(ret_mx, rho_mx, wret_mx)
            self.ret_rate = np.array(ret_mx, dtype=np.float32)
            self.rho_base = np.array(rho_mx, dtype=np.float32)
            self.w_ret_p2 = np.array(wret_mx, dtype=np.float32)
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
        chunks = [[] for _ in range(P)]
        lens = np.zeros(P, dtype=np.int64)
        for si in range(n_st):
            a, b = int(starts[si]), int(ends[si])
            r = int(np.argmin(lens))
            chunks[r].append(ids[a:b]); lens[r] += (b - a)
        S = int(lens.max())
        prev1 = np.ones((S, P), dtype=np.int32)
        cur = np.zeros((S, P), dtype=np.int32)
        val = np.zeros((S, P), dtype=np.float32)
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
            prev1 = np.ones((S, B), dtype=np.int32)
            cur = np.zeros((S, B), dtype=np.int32)
            val = np.zeros((S, B), dtype=np.float32)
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
        d_wr = float(mx.max(mx.abs(self.Wrp - self.BWrp)) + mx.max(mx.abs(self.Wrm - self.BWrm)))
        d_wf = float(mx.max(mx.abs(self.Wfp - self.BWfp)) + mx.max(mx.abs(self.Wfm - self.BWfm)))
        all_syn = [
            self.Ep, self.Em, self.Wp, self.Wm, self.BWp, self.BWm,
            self.W2p, self.W2m, self.BW2p, self.BW2m,
            self.Qp, self.Qm, self.BQp, self.BQm, self.Wsp, self.Wsm,
            self.Wrp, self.Wrm, self.BWrp, self.BWrm,
            self.Wfp, self.Wfm, self.BWfp, self.BWfm,
            self.WQp, self.WQm, self.WKp, self.WKm,
            self.amu_p, self.amu_m, self.asg_p, self.asg_m,
        ]
        min_syn = min(float(mx.min(x)) for x in all_syn)
        return {"max_q_bq_diff": d_q, "max_wr_bwr_diff": d_wr, "max_wf_bwf_diff": d_wf, "min_synapse": min_syn}
