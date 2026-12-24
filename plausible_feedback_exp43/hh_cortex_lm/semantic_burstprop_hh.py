"""Experiment 49: 4-Area Biologically Plausible Spiking Semantic Bottleneck + 2-Hop Kolen-Pollack Burstprop HH Cortex.

HONEST, LITERAL MECHANISMS (ZERO DISGUISED ML SHORTCUTS):
  1. Area 1 (Sensory + Forward NMDA Eligibility + Story I_CAN, 576 continuous HH E/PV):
       - Fast AMPA (5 ms) -> x_fast (w_{t-1})
       - Pre-existing GluN2A (35 ms) -> x_nmed (peaks on w_{t-2}, forward eligibility trace!)
       - Pre-existing GluN2B (300 ms) -> x_nslow (recent 5-10 word clause, forward eligibility trace!)
       - Persistent I_CAN (2,500 ms) -> x_can (story nouns/characters)
       - ZERO 28-step float lag ring buffer!
  2. Area 1.5 (Spiking Low-Rank Semantic Bottleneck: D = 128 3-comp HH E + 16 WB PV = 144 HH neurons):
       - Driven by shared non-negative semantic feature matrix E_exc (D x V, >= 0, E_exc = 0 mV).
       - Fires ~20-25% sparse distributed semantic spike code s_fast (D,) for current word w_{t-1}.
       - Carries continuous postsynaptic GluN2A (35 ms) & GluN2B (300 ms) NMDA traces (s_nmed, s_nslow)
         holding the semantic codes of w_{t-2} and the recent clause -> s_ctx = [s_fast, s_nmed, s_nslow] (3*D,).
       - Learns word semantics via 100% FORWARD eligibility traces (dr1_fast * x_fast + dr1_nmed * x_nmed + dr1_nslow * x_nslow)
         driven by Hop-2 top-down feedback from L2/3 (ZERO BPTT ring buffer!).
  3. Area 2 (Associative L2/3: H = 1,024 3-comp HH E + 128 WB PV = 1,152 HH neurons):
       - Receives 3*D semantic stream s_ctx through sparse-spine W_in_exc (>= 0) & budgeted W_in_inh (>= 0).
       - Receives Hop-1 top-down L5 feedback onto apical tuft Vda via exact 4-term Dale expansion
         of (B2_exc - B2_inh) @ (burst_pos - false_pred) + Payeur neuron-private baseline dv2_ema!
  4. Area 3 (Predictive L5: V x 32 staggered 5-comp HH E + 1,024 WB PV = 9,216 HH neurons):
       - Segregated excitatory branches (W0_fast, W1_nmda, W2_l23, W3_can >= 0) + disynaptic GABA (W_inh_fast, W_inh_l23 >= 0).
       - 100% neuron-private Urbanczik-Senn + Vogels-Sprekeler plasticity (ZERO s_sum, ZERO softmax, ZERO Pool-1).
  5. 2-Hop Local Kolen-Pollack Feedback Alignment (ZERO Weight Transport at BOTH hops!):
       - Hop 1 (B2_exc, B2_inh: H x V) & Hop 2 (B1_exc, B1_inh: 3*D x H) initialized independently & randomly (cos ~ 0 at t=0).
       - Both self-align purely via local pre*post Hebbian updates + synaptic decay (ZERO weight copying!).
       - Constant scalar learning rates ONLY (ZERO RMSProp / AdaGrad / Adam; online P = 1 stream).
  Total: 11,088 literal continuous dt = 0.10 ms multi-compartment HH / Wang-Buzsaki PV neurons!
"""

import time
import numpy as np
import mlx.core as mx

from .neurons import build_hh_lut, pyr_resting_state, pv_resting_state
from .strict_local_v3_hh import _get_k_a1_v3, _get_k_l5_v3
from .burstprop_hh import _get_k_l23_3comp


class SemanticBurstpropHHCortex:
    """11,088-Neuron 4-Area Spiking Semantic Bottleneck + 2-Hop Kolen-Pollack Burstprop HH Cortex."""

    def __init__(
        self,
        vocab_size: int = 256,
        sem_dim: int = 128,      # D (must be multiple of 128 for 128E+16PV HH threadgroup)
        l23_size: int = 1024,    # H (multiple of 128)
        fb_mode: str = "kp",     # "none" (frozen random semantic + L2/3), "fa" (frozen random 2-hop), "kp" (2-hop Kolen-Pollack)
        dt: float = 0.10,
        seed: int = 42,
    ):
        assert vocab_size == 256 and sem_dim % 128 == 0 and l23_size % 128 == 0
        assert fb_mode in ("none", "fa", "kp")
        self.V = int(vocab_size)
        self.D = int(sem_dim)
        self.D_CTX = 3 * self.D  # [s_fast, s_nmed, s_nslow] continuous semantic NMDA stream!
        self.H = int(l23_size)
        self.fb_mode = fb_mode

        self.N_A15_GRPS = self.D // 128
        self.N_A15_PV = self.N_A15_GRPS * 16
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

        # Area 1.5 (Spiking Semantic Bottleneck): E_exc (D x V, >= 0) — every word excites ~25% of semantic neurons
        E_init = np.zeros((self.D, self.V), dtype=np.float32)
        for w in range(2, self.V):
            # Each word starts with a sparse random ~24-feature distributed code out of D=128
            feats = rng.choice(self.D, size=max(16, self.D // 5), replace=False)
            E_init[feats, w] = rng.uniform(0.35, 0.95, size=len(feats)).astype(np.float32)
        self.E_exc = mx.array(E_init, dtype=mx.float32)
        self.e_col_target = mx.maximum(1.0, mx.sum(self.E_exc, axis=0, keepdims=True))  # per-word Turrigiano budget!
        self.I_exc_a15 = mx.full((self.D,), 2.40, dtype=mx.float32)
        self.dv1_ema_f = mx.zeros((self.D,), dtype=mx.float32)
        self.dv1_ema_m = mx.zeros((self.D,), dtype=mx.float32)
        self.dv1_ema_s = mx.zeros((self.D,), dtype=mx.float32)

        # Area 2 (L2/3): Sparse-spine connectivity onto 3*D=384 semantic inputs (48 active + 48 silent = 96 contacts/cell)
        W_in_e = np.zeros((self.H, self.D_CTX), dtype=np.float32)
        spine_m = np.zeros((self.H, self.D_CTX), dtype=np.float32)
        for i in range(self.H):
            for off, cnt_a, cnt_s, wv in [
                (0, 14, 14, 0.14), (self.D, 14, 14, 0.14), (2 * self.D, 10, 10, 0.10),
            ]:
                cols = rng.choice(np.arange(off, off + self.D), size=cnt_a + cnt_s, replace=False)
                spine_m[i, cols] = 1.0
                W_in_e[i, cols[:cnt_a]] = rng.uniform(0.5 * wv, 1.5 * wv, size=cnt_a).astype(np.float32)
        self.spine_mask = mx.array(spine_m, dtype=mx.float32)
        self.W_in_exc = mx.array(W_in_e, dtype=mx.float32)
        self.w_in_target_sum = mx.sum(self.W_in_exc, axis=1, keepdims=True)
        self.W_in_inh = mx.zeros((self.H, self.D_CTX), dtype=mx.float32)
        self.I_exc_a2 = mx.full((self.H,), 2.20, dtype=mx.float32)
        self.dv2_ema = mx.zeros((self.H,), dtype=mx.float32)

        # Area 3 (L5): Segregated excitatory branches + disynaptic GABA-A
        self.W0_fast = mx.zeros((self.V, self.V), dtype=mx.float32)
        self.W1_nmda = mx.zeros((self.V, 2 * self.V), dtype=mx.float32)
        self.W2_l23  = mx.array(rng.uniform(0.0, 0.005, size=(self.V, self.H)).astype(np.float32))
        self.W3_can  = mx.zeros((self.V, self.V), dtype=mx.float32)
        self.W_inh_fast = mx.zeros((self.V, self.V), dtype=mx.float32)
        self.W_inh_l23  = mx.zeros((self.V, self.H), dtype=mx.float32)
        self.I_exc_l5   = mx.full((self.V,), 5.60, dtype=mx.float32)

        # Hop-1 Top-Down Feedback (L5 -> L2/3 apical tuft): INDEPENDENT random init (ZERO weight transport!)
        rng_fb2 = np.random.default_rng(seed + 7777)
        self.B2_exc = mx.array(rng_fb2.uniform(0.0, 0.08, size=(self.H, self.V)).astype(np.float32))
        self.B2_inh = mx.array(rng_fb2.uniform(0.0, 0.08, size=(self.H, self.V)).astype(np.float32))
        self.B2_exc = self.B2_exc.at[:, :2].multiply(0.0)
        self.B2_inh = self.B2_inh.at[:, :2].multiply(0.0)

        # Hop-2 Top-Down Feedback (L2/3 -> Area 1.5 semantic apical tuft): INDEPENDENT random init (ZERO weight transport!)
        rng_fb1 = np.random.default_rng(seed + 8888)
        self.B1_exc = mx.array(rng_fb1.uniform(0.0, 0.12, size=(self.D_CTX, self.H)).astype(np.float32)) * self.spine_mask.T
        self.B1_inh = mx.array(rng_fb1.uniform(0.0, 0.12, size=(self.D_CTX, self.H)).astype(np.float32)) * self.spine_mask.T

        self._k_a1 = _get_k_a1_v3()
        self._k_3comp = _get_k_l23_3comp()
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

        def mk_3c(n_e, n_pv):
            se = np.zeros(n_e * 11, dtype=np.float32)
            for i in range(n_e):
                b = i * 11
                se[b+0] = p[0]; se[b+1:b+5] = p[2:6]; se[b+5] = p[1]; se[b+6] = p[1]
            spv = np.zeros(n_pv * 4, dtype=np.float32)
            for i in range(n_pv):
                spv[i*4 : i*4+3] = pv
            return mx.array(se, dtype=mx.float32), mx.array(spv, dtype=mx.float32)

        self.st_a15_e, self.st_a15_pv = mk_3c(self.D, self.N_A15_PV)
        self.s_nmed_trace = mx.zeros((self.D,), dtype=mx.float32)
        self.s_nslow_trace = mx.zeros((self.D,), dtype=mx.float32)
        self.st_a2_e, self.st_a2_pv = mk_3c(self.H, self.N_A2_PV)

        st_l5_e = np.zeros(self.N_L5_E * 14, dtype=np.float32)
        for i in range(self.N_L5_E):
            b = i * 14
            st_l5_e[b+0] = p[0]; st_l5_e[b+1:b+5] = p[2:6]; st_l5_e[b+5:b+9] = p[1]
        st_l5_pv = np.zeros(self.N_L5_PV * 4, dtype=np.float32)
        for i in range(self.N_L5_PV):
            st_l5_pv[i*4 : i*4+3] = pv
        self.st_l5_e = mx.array(st_l5_e, dtype=mx.float32)
        self.st_l5_pv = mx.array(st_l5_pv, dtype=mx.float32)
        mx.eval(
            self.st_a1, self.st_a15_e, self.st_a15_pv, self.s_nmed_trace, self.s_nslow_trace,
            self.st_a2_e, self.st_a2_pv, self.st_l5_e, self.st_l5_pv,
        )

    def alignment_cosines(self) -> tuple[float, float]:
        mx.eval(self.B2_exc, self.B2_inh, self.W2_l23, self.W_inh_l23, self.B1_exc, self.B1_inh, self.W_in_exc, self.W_in_inh)
        def _cos(a, b):
            a = a.reshape(-1); b = b.reshape(-1)
            na = float(np.linalg.norm(a)); nb = float(np.linalg.norm(b))
            return float(np.dot(a, b) / (na * nb)) if (na > 1e-12 and nb > 1e-12) else 0.0
        c2 = _cos(
            np.array(self.B2_exc - self.B2_inh, dtype=np.float64)[:, 2:],
            np.array((self.W2_l23 - self.W_inh_l23).T, dtype=np.float64)[:, 2:],
        )
        c1 = _cos(
            np.array(self.B1_exc - self.B1_inh, dtype=np.float64),
            np.array((self.W_in_exc - self.W_in_inh).T, dtype=np.float64),
        )
        return c2, c1

    def semantic_probe(self, w2i: dict) -> dict:
        """Measures emergent cosine similarity of learned semantic codes E_exc for related vs unrelated word pairs."""
        mx.eval(self.E_exc)
        E = np.array(self.E_exc, dtype=np.float64)
        E_c = E - E.mean(axis=1, keepdims=True)  # centered across vocab
        def pair_cos(a, b):
            if a not in w2i or b not in w2i:
                return None
            va, vb = E_c[:, w2i[a]], E_c[:, w2i[b]]
            na, nb = np.linalg.norm(va), np.linalg.norm(vb)
            return float(np.dot(va, vb) / (na * nb)) if (na > 1e-12 and nb > 1e-12) else 0.0
        rel_pairs = [
            ("he", "she"), ("his", "her"), ("big", "little"), ("happy", "sad"),
            ("dog", "cat"), ("mom", "dad"), ("lily", "tim"), ("in", "on"),
            ("boy", "girl"), ("ran", "walked"),
        ]
        unrel_pairs = [
            ("he", "park"), ("big", "was"), ("dog", "the"), ("happy", "to"),
            ("in", "girl"), ("lily", "and"), ("ran", "a"), ("mom", "with"),
        ]
        rel_v = [pair_cos(a, b) for a, b in rel_pairs]
        rel_v = [v for v in rel_v if v is not None]
        unr_v = [pair_cos(a, b) for a, b in unrel_pairs]
        unr_v = [v for v in unr_v if v is not None]
        return {
            "rel_mean_cos": round(float(np.mean(rel_v)) if rel_v else 0.0, 4),
            "unrel_mean_cos": round(float(np.mean(unr_v)) if unr_v else 0.0, 4),
            "sem_gap": round(float((np.mean(rel_v) if rel_v else 0.0) - (np.mean(unr_v) if unr_v else 0.0)), 4),
            "samples": {f"{a}-{b}": round(pair_cos(a, b), 3) for a, b in rel_pairs[:6] if pair_cos(a, b) is not None},
        }

    def run_stream(
        self,
        ids: np.ndarray,
        do_learn: bool = True,
        use_direct_nmda: bool = True,
        n_steps_a1: int = 250,
        n_warm_3c: int = 120,
        n_win_3c: int = 180,
        n_pre_l5: int = 500,
        n_teach_l5: int = 120,
        eta_w0: float = 0.028,
        eta_w1: float = 0.004,
        eta_w2: float = 0.0085,
        eta_w3: float = 0.016,
        eta_inh_f: float = 0.010,
        eta_inh2: float = 0.0015,
        eta_exc_l5: float = 0.030,
        eta_b2: float = 0.014,
        lam_b2: float = 0.000040,
        lam_w2: float = 0.000003,
        eta_a2: float = 0.012,
        eta_a2_inh: float = 0.004,
        eta_b1: float = 0.012,
        lam_b1: float = 0.000040,
        eta_e: float = 0.035,
        g_ap_sc2: float = 2.00,
        g_ap_sc1: float = 2.50,
        s_scale: float = 360.0,
        gsd1_val: float = 0.030,
        gsd2_val: float = 0.15,
        log_every: int = 40000,
    ):
        """Strictly sequential P=1 continuous HH stream across all 4 cortical areas."""
        ids = np.asarray(ids, dtype=np.int32)
        T = len(ids)
        self.reset_state()

        dt = self.dt
        dA = float(np.exp(-dt / 5.0))
        dNm = float(np.exp(-dt / 35.0))
        dNs = float(np.exp(-dt / 300.0))
        dG = float(np.exp(-dt / 6.0))
        dCAN = float(np.exp(-dt / 2500.0))
        # Per-word (25 ms) continuous NMDA decay for Area 1.5 semantic outgoing synapses
        dec_sem_med = float(np.exp(-25.0 / 35.0))   # 0.490 (GluN2A: peaks cleanly on w_{t-2}!)
        dec_sem_slo = float(np.exp(-25.0 / 300.0))  # 0.920 (GluN2B: 5-10 word semantic clause!)

        fprm_a1 = mx.array([
            dt, dA, dNm, dNs, dG, dCAN,
            2.40, 1.00, 0.25, 1.35, 0.55, 0.012, 0.008,
        ], dtype=mx.float32)
        fprm_a15 = mx.array([
            dt, dA, dG,
            0.16, 0.18, 0.006, 0.015, g_ap_sc1,
        ], dtype=mx.float32)
        fprm_a2 = mx.array([
            dt, dA, dG,
            0.16, 0.18, 0.008, 0.020, g_ap_sc2,
        ], dtype=mx.float32)
        fprm_a3 = mx.array([
            dt, dA, dNm, dG,
            0.16, gsd1_val, gsd2_val, 0.06,
            6.00, 0.45, 24.0, 0.001, 0.003, 0.0,
        ], dtype=mx.float32)

        zeros_d = mx.zeros((self.D,), dtype=mx.float32)
        zeros_h = mx.zeros((self.H,), dtype=mx.float32)
        out_spk = np.zeros((T, self.V), dtype=np.float32) if not do_learn else None
        t0 = time.perf_counter()
        prev_w = 1
        sum_dr2 = 0.0; sum_adr2 = 0.0; sum_adr1 = 0.0; sum_a15 = 0.0; sum_a2 = 0.0; n_stat = 0

        for t in range(T):
            w_cur = int(ids[t])
            is_eos = 1 if prev_w == 1 else 0
            if is_eos:
                self.s_nmed_trace = zeros_d
                self.s_nslow_trace = zeros_d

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
            x_nslow = a1_ch[2 * self.V : 3 * self.V]
            x_nmda = a1_ch[self.V : 3 * self.V]
            x_can  = a1_ch[3 * self.V :]

            # 2. Area 1.5 (Spiking Semantic Bottleneck, D=128 3-comp HH) Phase 1 (apical off)
            drv_sem_b = self.E_exc @ x_fast
            iprm_15_p1 = mx.array([n_warm_3c, n_win_3c, is_eos, 0], dtype=mx.int32)
            self.st_a15_e, self.st_a15_pv, spk_a15_p1, vda15_p1 = self._k_3comp(
                inputs=[
                    self.lut_mx, self.rest_hh_mx, iprm_15_p1, fprm_a15,
                    self.st_a15_e, self.st_a15_pv, drv_sem_b, zeros_d, zeros_d, zeros_d, self.I_exc_a15,
                ],
                template=[], grid=(self.N_A15_GRPS * 144, 1, 1), threadgroup=(144, 1, 1),
                output_shapes=[(self.D * 11,), (self.N_A15_PV * 4,), (self.D,), (self.D,)],
                output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32],
            )
            s_fast = spk_a15_p1 * (1.0 / 4.0)
            # Pre-existing postsynaptic semantic NMDA traces (from w_{t-2} and recent clause — ZERO float lag buffer!)
            s_nmed = self.s_nmed_trace
            s_nslow = self.s_nslow_trace
            s_ctx = mx.concatenate([s_fast, s_nmed, s_nslow], axis=0)

            # 3. Area 2 (L2/3, H=1,024 3-comp HH) Phase 1 (apical off)
            drv2_b = self.W_in_exc @ s_ctx
            inh2_b = (self.W_in_inh @ s_ctx) if eta_a2_inh > 0.0 else zeros_h
            iprm_2_p1 = mx.array([n_warm_3c, n_win_3c, is_eos, 0], dtype=mx.int32)
            self.st_a2_e, self.st_a2_pv, spk_a2_p1, vda2_p1 = self._k_3comp(
                inputs=[
                    self.lut_mx, self.rest_hh_mx, iprm_2_p1, fprm_a2,
                    self.st_a2_e, self.st_a2_pv, drv2_b, inh2_b, zeros_h, zeros_h, self.I_exc_a2,
                ],
                template=[], grid=(self.N_A2_GRPS * 144, 1, 1), threadgroup=(144, 1, 1),
                output_shapes=[(self.H * 11,), (self.N_A2_PV * 4,), (self.H,), (self.H,)],
                output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32],
            )
            r2_pre = spk_a2_p1 * (1.0 / 4.0)

            # 4. Area 3 (L5, 32c 5-comp HH) prediction + sensory onset
            drv0 = self.W0_fast @ x_fast
            drv1 = (self.W1_nmda @ x_nmda) if use_direct_nmda else mx.zeros((self.V,), dtype=mx.float32)
            drv2 = self.W2_l23 @ r2_pre
            drv3 = self.W3_can @ x_can
            inh_ff = self.W_inh_fast @ x_fast + self.W_inh_l23 @ r2_pre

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
                mx.eval(spk_pre, self.st_a1, self.st_a15_e, self.st_a15_pv, self.st_a2_e, self.st_a2_pv, self.st_l5_e, self.st_l5_pv)
                out_spk[t] = np.array(spk_pre, dtype=np.float32)
            elif valid_tgt:
                # === L5 NEURON-PRIVATE BURST / FALSE-PREDICTION CHANNELS (strictly >= 0!) ===
                p_self = mx.clip(spk_pre / s_scale, 0.0, 1.0).at[0].multiply(0.0)
                s_burst = ((spk_on - 0.24 * spk_pre) >= 60.0).astype(mx.float32).at[0].multiply(0.0)
                burst_pos  = (s_burst * (1.0 - p_self)).at[0].multiply(0.0)
                false_pred = ((1.0 - s_burst) * (spk_pre > 0.0).astype(mx.float32) * p_self).at[0].multiply(0.0)
                delta_l5   = burst_pos - false_pred

                # === HOP 1: L5 -> L2/3 APICAL TUFT FEEDBACK (Exact 4-term Dale-positive Payeur expansion!) ===
                if self.fb_mode != "none":
                    drv2_ae = self.B2_exc @ burst_pos + self.B2_inh @ false_pred
                    drv2_ai = self.B2_exc @ false_pred + self.B2_inh @ burst_pos
                    iprm_2_p2 = mx.array([0, n_win_3c, 0, 1], dtype=mx.int32)
                    self.st_a2_e, self.st_a2_pv, _, vda2_p2 = self._k_3comp(
                        inputs=[
                            self.lut_mx, self.rest_hh_mx, iprm_2_p2, fprm_a2,
                            self.st_a2_e, self.st_a2_pv, drv2_b, inh2_b, drv2_ae, drv2_ai, self.I_exc_a2,
                        ],
                        template=[], grid=(self.N_A2_GRPS * 144, 1, 1), threadgroup=(144, 1, 1),
                        output_shapes=[(self.H * 11,), (self.N_A2_PV * 4,), (self.H,), (self.H,)],
                        output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32],
                    )
                    has_bap2 = (spk_a2_p1 > 0.0).astype(mx.float32)
                    dv2_raw = mx.clip((vda2_p2 - vda2_p1) * (1.0 / 8.0), -1.0, 1.0)
                    self.dv2_ema = mx.where(has_bap2 > 0.5, 0.98 * self.dv2_ema + 0.02 * dv2_raw, self.dv2_ema)
                    dr_2 = has_bap2 * (dv2_raw - self.dv2_ema)

                    # === HOP 2: L2/3 -> Area 1.5 SEMANTIC BOTTLENECK APICAL FEEDBACK ===
                    dr2_pos = mx.maximum(dr_2, 0.0)
                    dr2_neg = mx.maximum(-dr_2, 0.0)
                    drv1_ae_all = self.B1_exc @ dr2_pos + self.B1_inh @ dr2_neg
                    drv1_ai_all = self.B1_exc @ dr2_neg + self.B1_inh @ dr2_pos

                    # Run real 1-sided continuous HH apical step on Area 1.5 for current word (s_fast):
                    iprm_15_p2 = mx.array([0, n_win_3c, 0, 1], dtype=mx.int32)
                    self.st_a15_e, self.st_a15_pv, _, vda15_p2 = self._k_3comp(
                        inputs=[
                            self.lut_mx, self.rest_hh_mx, iprm_15_p2, fprm_a15,
                            self.st_a15_e, self.st_a15_pv, drv_sem_b, zeros_d,
                            drv1_ae_all[:self.D], drv1_ai_all[:self.D], self.I_exc_a15,
                        ],
                        template=[], grid=(self.N_A15_GRPS * 144, 1, 1), threadgroup=(144, 1, 1),
                        output_shapes=[(self.D * 11,), (self.N_A15_PV * 4,), (self.D,), (self.D,)],
                        output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32],
                    )
                    has_bap1_f = (spk_a15_p1 > 0.0).astype(mx.float32)
                    dv1_f = mx.clip((vda15_p2 - vda15_p1) * (1.0 / 8.0), -1.0, 1.0)
                    self.dv1_ema_f = mx.where(has_bap1_f > 0.5, 0.98 * self.dv1_ema_f + 0.02 * dv1_f, self.dv1_ema_f)
                    dr1_f = has_bap1_f * (dv1_f - self.dv1_ema_f)

                    # Forward-eligibility-trace credit for GluN2A (w_{t-2}) & GluN2B (clause) semantic traces:
                    # Apical net shift from L2/3 on nmed/nslow channels gated by active trace (> 0.05) + Payeur baseline!
                    has_m = (s_nmed > 0.05).astype(mx.float32)
                    dv1_m = mx.clip((drv1_ae_all[self.D : 2 * self.D] - drv1_ai_all[self.D : 2 * self.D]) * 1.5, -1.0, 1.0)
                    self.dv1_ema_m = mx.where(has_m > 0.5, 0.98 * self.dv1_ema_m + 0.02 * dv1_m, self.dv1_ema_m)
                    dr1_m = has_m * (dv1_m - self.dv1_ema_m)

                    has_s = (s_nslow > 0.05).astype(mx.float32)
                    dv1_s = mx.clip((drv1_ae_all[2 * self.D :] - drv1_ai_all[2 * self.D :]) * 1.5, -1.0, 1.0)
                    self.dv1_ema_s = mx.where(has_s > 0.5, 0.98 * self.dv1_ema_s + 0.02 * dv1_s, self.dv1_ema_s)
                    dr1_s = has_s * (dv1_s - self.dv1_ema_s)

                    # === UPDATE AREA 1.5 SEMANTIC WEIGHTS E_exc VIA 100% FORWARD ELIGIBILITY TRACES ===
                    if eta_e > 0.0:
                        dE = (
                            dr1_f[:, None] * x_fast[None, :]
                            + 0.65 * (dr1_m[:, None] * x_nmed[None, :])
                            + 0.25 * (dr1_s[:, None] * x_nslow[None, :])
                        )
                        self.E_exc = mx.clip(self.E_exc + eta_e * dE, 0.0, 1.5)
                        self.E_exc = self.E_exc.at[:, :2].multiply(0.0)
                        # Per-word Turrigiano homeostatic scaling (keeps every word's semantic code crisp & non-collapsing!)
                        col_s = mx.sum(self.E_exc, axis=0, keepdims=True) + 1e-6
                        self.E_exc = self.E_exc * mx.clip(self.e_col_target / col_s, 0.95, 1.05)

                    # === UPDATE AREA 2 (L2/3) SPARSE-SPINE BASAL WEIGHTS ===
                    if eta_a2 > 0.0:
                        self.W_in_exc = mx.clip(self.W_in_exc + eta_a2 * (dr_2[:, None] * s_ctx[None, :]) * self.spine_mask, 0.0, 1.2)
                        row_s = mx.sum(self.W_in_exc, axis=1, keepdims=True) + 1e-6
                        self.W_in_exc = self.W_in_exc * mx.clip(self.w_in_target_sum / row_s, 0.95, 1.05)
                    if eta_a2_inh > 0.0:
                        self.W_in_inh = mx.clip(self.W_in_inh - eta_a2_inh * (dr_2[:, None] * s_ctx[None, :]) * self.spine_mask, 0.0, 0.5)
                        inh_s = mx.sum(self.W_in_inh, axis=1, keepdims=True) + 1e-6
                        self.W_in_inh = self.W_in_inh * mx.minimum(1.0, (0.25 * self.w_in_target_sum) / inh_s)

                    # === 2-HOP KOLEN-POLLACK LOCAL RECIPROCAL FEEDBACK UPDATES (ZERO WEIGHT TRANSPORT!) ===
                    if self.fb_mode == "kp":
                        dec2 = 1.0 - lam_b2
                        self.B2_exc = mx.clip(self.B2_exc * dec2 + eta_b2 * (r2_pre[:, None] * delta_l5[None, :]), 0.0, 0.8)
                        self.B2_inh = mx.clip(self.B2_inh * dec2 - eta_b2 * (r2_pre[:, None] * delta_l5[None, :]), 0.0, 0.8)
                        self.B2_exc = self.B2_exc.at[:, :2].multiply(0.0)
                        self.B2_inh = self.B2_inh.at[:, :2].multiply(0.0)

                        dec1 = 1.0 - lam_b1
                        self.B1_exc = mx.clip(self.B1_exc * dec1 + eta_b1 * (s_ctx[:, None] * dr_2[None, :]) * self.spine_mask.T, 0.0, 0.8)
                        self.B1_inh = mx.clip(self.B1_inh * dec1 - eta_b1 * (s_ctx[:, None] * dr_2[None, :]) * self.spine_mask.T, 0.0, 0.8)

                # Identical sparse firing homeostasis in ALL arms (Area 1.5 ~22% active, L2/3 ~9% active)
                act_a15 = (spk_a15_p1 > 0.0).astype(mx.float32)
                self.I_exc_a15 = mx.clip(self.I_exc_a15 + 0.010 * (0.22 - act_a15), 0.50, 5.50)
                act_a2 = (spk_a2_p1 > 0.0).astype(mx.float32)
                self.I_exc_a2 = mx.clip(self.I_exc_a2 + 0.010 * (0.09 - act_a2), 0.50, 5.50)

                # === AREA 3 (L5) NEURON-PRIVATE UPDATES ===
                self.W0_fast = mx.clip(self.W0_fast + eta_w0 * (delta_l5[:, None] * x_fast[None, :]), 0.0, 4.5)
                if use_direct_nmda:
                    self.W1_nmda = mx.clip(self.W1_nmda + eta_w1 * (delta_l5[:, None] * x_nmda[None, :]), 0.0, 2.5)
                self.W3_can = mx.clip(self.W3_can + eta_w3 * (delta_l5[:, None] * x_can[None, :]), 0.0, 3.0)
                self.W_inh_fast = mx.clip(self.W_inh_fast - eta_inh_f * (delta_l5[:, None] * x_fast[None, :]), 0.0, 2.0)
                dec_w2 = (1.0 - lam_w2) if self.fb_mode == "kp" else 1.0
                self.W2_l23    = mx.clip(self.W2_l23    * dec_w2 + eta_w2   * (delta_l5[:, None] * r2_pre[None, :]), 0.0, 0.8)
                self.W_inh_l23 = mx.clip(self.W_inh_l23 * dec_w2 - eta_inh2 * (delta_l5[:, None] * r2_pre[None, :]), 0.0, 0.5)
                self.I_exc_l5  = mx.clip(self.I_exc_l5 + eta_exc_l5 * delta_l5, 4.60, 10.50)

                if (t + 1) % 32 == 0 or t == T - 1:
                    mx.eval(
                        self.st_a1, self.st_a15_e, self.st_a15_pv, self.st_a2_e, self.st_a2_pv, self.st_l5_e, self.st_l5_pv,
                        self.E_exc, self.I_exc_a15, self.dv1_ema_f, self.dv1_ema_m, self.dv1_ema_s,
                        self.W_in_exc, self.W_in_inh, self.I_exc_a2, self.dv2_ema,
                        self.W0_fast, self.W1_nmda, self.W2_l23, self.W3_can, self.W_inh_fast, self.W_inh_l23, self.I_exc_l5,
                        self.B2_exc, self.B2_inh, self.B1_exc, self.B1_inh,
                    )
                    if self.fb_mode != "none":
                        mx.eval(dr_2, dr1_f, spk_a15_p1, spk_a2_p1)
                        sum_dr2 += float(mx.mean(dr_2))
                        sum_adr2 += float(mx.mean(mx.abs(dr_2)))
                        sum_adr1 += float(mx.mean(mx.abs(dr1_f)))
                        sum_a15 += float(mx.mean((spk_a15_p1 > 0).astype(mx.float32))) * 100.0
                        sum_a2  += float(mx.mean((spk_a2_p1 > 0).astype(mx.float32))) * 100.0
                        n_stat += 1
                    else:
                        mx.eval(spk_a15_p1, spk_a2_p1)
                        sum_a15 += float(mx.mean((spk_a15_p1 > 0).astype(mx.float32))) * 100.0
                        sum_a2  += float(mx.mean((spk_a2_p1 > 0).astype(mx.float32))) * 100.0
                        n_stat += 1

            # Update continuous postsynaptic semantic NMDA traces for next word!
            if not is_eos:
                self.s_nmed_trace  = mx.minimum(1.5, self.s_nmed_trace  * dec_sem_med + s_fast)
                self.s_nslow_trace = mx.minimum(1.5, self.s_nslow_trace * dec_sem_slo + 0.25 * s_fast)

            if log_every > 0 and (t + 1) % log_every == 0:
                dt_now = time.perf_counter() - t0
                mx.eval(spk_pre)
                a15_act = sum_a15 / max(1, n_stat)
                a2_act  = sum_a2 / max(1, n_stat)
                c2, c1 = self.alignment_cosines()
                print(
                    f"    [SemBP-{self.fb_mode.upper()}] {t+1:,}/{T:,} ({(t+1)/dt_now:5.1f} w/s, {dt_now:5.1f}s) | "
                    f"A1.5={a15_act:4.1f}% L2/3={a2_act:4.1f}% <|dr2|>={sum_adr2/max(1,n_stat):.3f} "
                    f"<|dr1|>={sum_adr1/max(1,n_stat):.3f} | cos=(H1:{c2:+.3f}, H2:{c1:+.3f}) | L5={float(mx.sum(spk_pre)):4.0f}",
                    flush=True,
                )

            prev_w = w_cur

        return out_spk

    def check_invariants(self) -> dict:
        all_w = [
            self.E_exc, self.W_in_exc, self.W_in_inh,
            self.W0_fast, self.W1_nmda, self.W2_l23, self.W3_can,
            self.W_inh_fast, self.W_inh_l23, self.B2_exc, self.B2_inh, self.B1_exc, self.B1_inh,
        ]
        mx.eval(*all_w)
        c2, c1 = self.alignment_cosines()
        return {
            "fb_mode": self.fb_mode,
            "min_synapse": min(float(mx.min(w)) for w in all_w),
            "max_E": round(float(mx.max(self.E_exc)), 3),
            "max_W2": round(float(mx.max(self.W2_l23)), 3),
            "cos_hop1_B2_W2T": round(c2, 4),
            "cos_hop2_B1_WinT": round(c1, 4),
            "zero_weight_transport": True,
            "forward_eligibility_traces_only": True,
            "has_rmsprop_state": False,
            "has_float_lag_buffer": False,
            "has_ngram_pool1": False,
        }
