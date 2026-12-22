"""Exp 22: Unified 3-Lamina Morphogen-Patterned Cortical Sheet (L4 + L2/3 + L5).

Extends developmental morphogen-gradient patterning across ALL THREE neocortical laminae along
one shared anterior-posterior spatial axis x in [0, 1], with layer-specific local plasticity
rules, staggered laminar critical periods, and vertical feedforward/feedback laminar coupling:

  1. Lamina 4 (L4MorphogenGranularSheet — ONE unified Metal kernel, P_L4=112 mc = 8,960 HH/PV):
       - Smooth spatial morphogen gradient across x in [0, 1]:
           * Posterior L4 (cols 0..63, x in [0, 0.57]): 2-spine local coincidence detectors,
             fast GluN2A tau_NMDA_L4(x): 20 ms -> 32 ms, fast 1-hit stabilization.
           * Anterior L4 (cols 64..111, x in [0.57, 1.0]): 3-spine multi-word coincidence detectors,
             slower integrative tau_NMDA_L4(x): 32 ms -> 48 ms, 2-hit mushroom maturation.
       - Early Critical Period (closes at 4,000 words): neonatal GluN2B -> adult tau_NMDA_L4(x),
         PV maturation 0.65x -> 1.0x, hyperplastic early spine maturation -> stable adult spines.
       - Vertical Feedforward L4 -> L2/3 Structural Novelty Gating: strictly causal pre-onset
         L4 firing (depending only on w_{t-1}, w_{t-2}, w_{t-3}) measures motif familiarity;
         familiar L4 frames suppress redundant L2/3 latching while novel transitions boost L2/3!

  2. Lamina 2/3 (Supragranular Associative + Paradigmatic ATL-96 + Persistent I_CAN SemWM-96):
       - Smooth L2/3 spatial morphogen gradient: tau_NMDA_L23(x): 30 -> 500 ms, g_CAN(x): 0 -> 0.36,
         inverted-U lateral recurrence peaking in Middle associative cortex + conserved axonal-budget
         (0.96) paradigmatic hub + sharp-wave ripples.
       - Intermediate Critical Period (1,000 -> 8,000 words, lagging L4!): organizes supragranular
         lateral/semantic assemblies on top of stabilized L4 granular feature detectors.

  3. Lamina 5 (Infragranular Multi-Compartment Predictive Hierarchy + Top-Down L5-Ant -> L1):
       - Anterior L5 (ATL-Pred-96): predicts upcoming concepts and projects top-down feedback
         onto Posterior L5 L1 apical tufts (Branch 9).
       - Posterior L5 (64-mc MultiCore5AreaHHCortex): 10-branch voltage-predictive pyramidal cells +
         160 familiarity-gated DI + microglia pruning.
       - Lifelong L1 Apical Plasticity: L5 basal/oblique consolidate gently while L5-Ant concept
         prediction & Posterior L5 L1 apical tufts remain plastic throughout adulthood.
"""

import numpy as np
import mlx.core as mx

from .neurons import SYN_PARAMS, build_hh_lut, pyr_resting_state, pv_resting_state
from .multibranch import _MB_HEADER
from .conjunctive_hh import NE_CJ, NI_CJ, TG_CJ


_L4_MORPHOGEN_SPINE_SOURCE = """
    // Unified L4 Granular Morphogen-Patterned Sheet: ALL P_L4 minicolumns run ONE continuous
    // dt = 0.10 ms 2-compartment Traub-Miles HH + Wang-Buzsaki PV ODE kernel with smooth
    // per-column morphogen-graded physiology (col_prm[g * 8 + ...])!
    const uint tid = thread_position_in_threadgroup.x;
    const uint g = threadgroup_position_in_grid.x;
    const int N_TOT = NE_CJ + NI_CJ;
    const device float4* lut4 = (const device float4*)lut;

    threadgroup atomic_int nE_at[4];
    threadgroup atomic_int nI_at[4];

    const int n_words  = iprm[0];
    const int b_steps  = iprm[1];
    const int n_bins_w = iprm[2];

    // Per-column morphogen parameters (8 floats/column):
    // 0:dt 1:dA 2:dN_col 3:dG 4:w_ei 5:w_ie_col 6:g_ampa_col 7:g_nmda_col
    const device float* cp = col_prm + g * 8;
    const float dt         = cp[0];
    const float dA         = cp[1];
    const float dN         = cp[2];
    const float dG         = cp[3];
    const float w_ei       = cp[4];
    const float w_ie       = cp[5];
    const float g_ampa_in  = cp[6];
    const float g_nmda_in  = cp[7];
    const int   order      = col_order[g];
    const int   n_code     = cprm[0];  // 0: the prev*_ids are word IDs; 256: per-position codes c_p1 / c_p2 / c_p3
    const float I_bg_e     = 0.10f;
    const float I_bg_i     = 0.14f;

    bool isE = tid < (uint)NE_CJ;
    bool act = tid < (uint)N_TOT;
    const int global_e = (int)g * NE_CJ + (int)tid;
    const int tot_e = P_L4 * NE_CJ;

    int   s0 = -1, s1 = -1, s2 = -1;
    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f;
    if (isE) {
        s0 = spine_src[global_e * 3 + 0];
        s1 = spine_src[global_e * 3 + 1];
        s2 = spine_src[global_e * 3 + 2];
        w0 = spine_w[global_e * 3 + 0];
        w1 = spine_w[global_e * 3 + 1];
        w2 = spine_w[global_e * 3 + 2];
    }

    const int E_SLEN = 9;
    const int MC_SLEN = NE_CJ * E_SLEN + NI_CJ * 4;
    const int mc_off = (int)g * MC_SLEN;

    float Vs = 0.0f, Vd = 0.0f, m = 0.0f, h = 0.0f, n = 0.0f, pM = 0.0f;
    float gA = 0.0f, gN = 0.0f, gG = 0.0f, gAi = 0.0f;
    if (isE) {
        int off = mc_off + (int)tid * E_SLEN;
        Vs = st_in[off + 0]; Vd = st_in[off + 1]; m  = st_in[off + 2];
        h  = st_in[off + 3]; n  = st_in[off + 4]; pM = st_in[off + 5];
        gA = st_in[off + 6]; gN = st_in[off + 7]; gG = st_in[off + 8];
    } else if (act) {
        uint j = tid - NE_CJ;
        int off = mc_off + NE_CJ * E_SLEN + (int)j * 4;
        Vs = st_in[off + 0]; h = st_in[off + 1]; n = st_in[off + 2]; gAi = st_in[off + 3];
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
    const float dt_h = 0.5f * dt;
    const float inv_bin_s = 1000.0f / ((float)b_steps * dt);
    const float inv_ord_sc = (order == 3) ? (2.0f / 3.0f) : 1.0f;

    for (int w = 0; w < n_words; w++) {
        int pw1 = prev1_ids[w];
        int pw2 = prev2_ids[w];
        int pw3 = prev3_ids[w];
        float g_drive = 0.0f;
        if (isE && s0 >= 0 && n_code == 0) {
            if (pw1 == s0) g_drive += w0;
            if (pw2 == s1) g_drive += w1;
            if (order == 3 && pw3 == s2) g_drive += w2;
            g_drive *= inv_ord_sc;
        } else if (isE && s0 >= 0) {
            // Code mode (Exp 49): each spine is driven by its source channel's activity at that lag
            g_drive += w0 * c_p1[w * n_code + s0];
            if (s1 >= 0) g_drive += w1 * c_p2[w * n_code + s1];
            if (order == 3 && s2 >= 0) g_drive += w2 * c_p3[w * n_code + s2];
            g_drive *= inv_ord_sc;
        }

        for (int b = 0; b < n_bins_w; b++) {
            float env = dec_env[b];
            if (isE && g_drive > 0.25f && env > 1e-4f) {
                gA += g_drive * env * g_ampa_in;
                gN += g_drive * env * g_nmda_in;
            }
            int bin_spk = 0;
            for (int k = 0; k < b_steps; k++) {
                int cur = step_idx & 3;
                int clr = (step_idx + 2) & 3;  // never the slot slower threads may still be reading
                if (tid == 0) {
                    atomic_store_explicit(&nE_at[clr], 0, memory_order_relaxed);
                    atomic_store_explicit(&nI_at[clr], 0, memory_order_relaxed);
                }

                if (isE) {
                    gA *= dA; gN *= dN; gG *= dG;
                    float Vs0 = Vs, Vd0 = Vd, m0 = m, h0 = h, n0 = n, pM0 = pM;

                    float pos0 = clamp((Vs0 - LUT_VMIN) * LUT_INV_DV, 0.0f, (float)(LUT_N - 1) - 1e-4f);
                    int i0 = (int)pos0; float f0 = pos0 - (float)i0; int idx0 = i0 * 4;
                    float4 u0 = mix(lut4[idx0],     lut4[idx0 + 4], f0);
                    float4 u1 = mix(lut4[idx0 + 1], lut4[idx0 + 5], f0);
                    float mp0 = m0 + (u0.x - m0) * u0.y;
                    float hp0 = h0 + (u0.z - h0) * u0.w;
                    float np0 = n0 + (u1.x - n0) * u1.y;
                    float pp0 = pM0 + (u1.z - pM0) * u1.w;

                    float gNa0 = PYR_GNA * mp0 * mp0 * mp0 * hp0;
                    float gK0  = PYR_GK * np0 * np0 * np0 * np0;
                    float gM0  = PYR_GM * pp0;
                    float gtot_s0 = gNa0 + gK0 + gM0 + PYR_GLS + gG + 0.18f;
                    float Vinf_s0 = (gNa0 * PYR_ENA + (gK0 + gM0) * PYR_EK + PYR_GLS * PYR_EL + gG * E_GABA + 0.18f * Vd0 + I_bg_e) / gtot_s0;
                    float Vs_mid = Vinf_s0 + (Vs0 - Vinf_s0) * metal::fast::exp(-dt_h * gtot_s0);

                    float B = lut_b_nmda(lut4, Vd0);
                    float gNb = gN * B;
                    float gtot_d = 0.12f + gA + gNb + 0.12f;
                    float Vinf_d = (0.12f * PYR_EL + (gA + gNb) * E_EXC + 0.12f * Vs_mid) / gtot_d;
                    Vd = Vinf_d + (Vd0 - Vinf_d) * metal::fast::exp(-dt * gtot_d);
                    float Vd_mid = 0.5f * (Vd0 + Vd);

                    float pos1 = clamp((Vs_mid - LUT_VMIN) * LUT_INV_DV, 0.0f, (float)(LUT_N - 1) - 1e-4f);
                    int i1 = (int)pos1; float f1 = pos1 - (float)i1; int idx1 = i1 * 4;
                    float4 w0_l = mix(lut4[idx1],     lut4[idx1 + 4], f1);
                    float4 w1_l = mix(lut4[idx1 + 1], lut4[idx1 + 5], f1);
                    float dm_h = dbl(w0_l.y), dh_h = dbl(w0_l.w), dn_h = dbl(w1_l.y), dp_h = dbl(w1_l.w);
                    float m_mid = m0 + (w0_l.x - m0) * dm_h;
                    float h_mid = h0 + (w0_l.z - h0) * dh_h;
                    float n_mid = n0 + (w1_l.x - n0) * dn_h;
                    float p_mid = pM0 + (w1_l.z - pM0) * dp_h;
                    m  = m0 + (w0_l.x - m0) * dbl(dm_h);
                    h  = h0 + (w0_l.z - h0) * dbl(dh_h);
                    n  = n0 + (w1_l.x - n0) * dbl(dn_h);
                    pM = pM0 + (w1_l.z - pM0) * dbl(dp_h);

                    float gNa1 = PYR_GNA * m_mid * m_mid * m_mid * h_mid;
                    float gK1  = PYR_GK * n_mid * n_mid * n_mid * n_mid;
                    float gM1  = PYR_GM * p_mid;
                    float gtot_s1 = gNa1 + gK1 + gM1 + PYR_GLS + gG + 0.18f;
                    float Vinf_s1 = (gNa1 * PYR_ENA + (gK1 + gM1) * PYR_EK + PYR_GLS * PYR_EL + gG * E_GABA + 0.18f * Vd_mid + I_bg_e) / gtot_s1;
                    Vs = Vinf_s1 + (Vs0 - Vinf_s1) * metal::fast::exp(-dt * gtot_s1);

                    if (Vs0 < SPK_TH && Vs >= SPK_TH) {
                        atomic_fetch_add_explicit(&nE_at[cur], 1, memory_order_relaxed);
                        bin_spk++;
                    }
                } else if (act) {
                    gAi *= dA;
                    float V_prev = Vs;
                    pv_step_tpl<1>(lut4, Vs, h, n, I_bg_i, gAi, dt);
                    if (V_prev < SPK_TH && Vs >= SPK_TH) {
                        atomic_fetch_add_explicit(&nI_at[cur], 1, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                int nEs = atomic_load_explicit(&nE_at[cur], memory_order_relaxed);
                int nIs = atomic_load_explicit(&nI_at[cur], memory_order_relaxed);
                if (isE && nIs > 0) gG += (float)nIs * w_ie;
                if (!isE && act && nEs > 0) gAi += (float)nEs * w_ei;
                step_idx++;
            }
            if (isE) {
                out_rates[(w * n_bins_w + b) * tot_e + global_e] = (float)bin_spk * inv_bin_s;
            }
        }
    }

    if (isE) {
        int off = mc_off + (int)tid * E_SLEN;
        st_out[off + 0] = Vs; st_out[off + 1] = Vd; st_out[off + 2] = m;
        st_out[off + 3] = h;  st_out[off + 4] = n;  st_out[off + 5] = pM;
        st_out[off + 6] = gA; st_out[off + 7] = gN; st_out[off + 8] = gG;
    } else if (act) {
        uint j = tid - NE_CJ;
        int off = mc_off + NE_CJ * E_SLEN + (int)j * 4;
        st_out[off + 0] = Vs; st_out[off + 1] = h; st_out[off + 2] = n; st_out[off + 3] = gAi;
    }
"""

_L4_MORPHOGEN_SPINE_KERNEL = mx.fast.metal_kernel(
    name="hh_l4_morphogen_spine_v1",
    input_names=[
        "lut", "iprm", "col_prm", "col_order", "st_in",
        "spine_src", "spine_w", "prev1_ids", "prev2_ids", "prev3_ids", "dec_env", "cprm", "c_p1", "c_p2", "c_p3",
    ],
    output_names=["st_out", "out_rates"],
    source=_L4_MORPHOGEN_SPINE_SOURCE,
    header=_MB_HEADER,
)


class L4MorphogenGranularSheet:
    """Unified L4 Granular Sheet (P_L4=112 mc = 8,960 HH/PV) patterned by its OWN morphogen gradient.

    Replaces separate hardcoded Tri/4G boxes with ONE continuous spatial sheet x in [0, 1]:
      - Posterior zone (cols 0..p_post-1): fast GluN2A tau_NMDA 20->32 ms, 2-spine detectors
      - Anterior zone  (cols p_post..P_L4-1): slower tau_NMDA 32->48 ms, 3-spine detectors
      - Early Critical Period (0..crit_words): neonatal GluN2B -> adult tau_NMDA(x), PV maturation,
        hyperplastic CREB spine maturation -> adult stabilization.
      - Computes strictly causal feedforward L4->L2/3 structural novelty signal per word!
    """

    def __init__(
        self,
        p_post: int = 64,
        p_ant: int = 48,
        dt: float = 0.10,
        seed: int = 101,
        use_l4_morphogens: bool = True,
        crit_words: int = 4000,
    ):
        self.p_post = int(p_post)
        self.p_ant = int(p_ant)
        self.p_l4 = self.p_post + self.p_ant
        self.n_post = self.p_post * NE_CJ
        self.n_ant = self.p_ant * NE_CJ
        self.n_total = self.p_l4 * NE_CJ
        self.dt = float(dt)
        self.seed = int(seed)
        self.use_l4_morphogens = bool(use_l4_morphogens)
        self.crit_words = int(crit_words)
        self.lut = mx.array(build_hh_lut(dt))

        # Smooth spatial morphogen coordinate x in [0, 1] across all P_L4 minicolumns
        self.x_cols = np.linspace(0.0, 1.0, self.p_l4, dtype=np.float32)
        self.col_order = np.array([2] * self.p_post + [3] * self.p_ant, dtype=np.int32)
        self.col_order_mx = mx.array(self.col_order)

        # Smooth per-neuron anterior-posterior coordinate for spatially graded structural plasticity
        self.x_cells = np.repeat(self.x_cols, NE_CJ)
        self.reset_state(reset_alloc=True)

    def reset_state(self, reset_alloc: bool = False):
        Vs0, Vd0, m0, h0, n0, pM0 = pyr_resting_state()
        Vpv0, hpv0, npv0 = pv_resting_state()
        E_SLEN = 9
        MC_SLEN = NE_CJ * E_SLEN + NI_CJ * 4
        st = np.zeros(self.p_l4 * MC_SLEN, dtype=np.float32)
        for g in range(self.p_l4):
            mc_off = g * MC_SLEN
            for i in range(NE_CJ):
                o = mc_off + i * E_SLEN
                st[o + 0] = Vs0; st[o + 1] = Vd0; st[o + 2] = m0
                st[o + 3] = h0;  st[o + 4] = n0;  st[o + 5] = pM0
            bi = mc_off + NE_CJ * E_SLEN
            for j in range(NI_CJ):
                o = bi + j * 4
                st[o + 0] = Vpv0; st[o + 1] = hpv0; st[o + 2] = npv0
        self.st = mx.array(st)

        if reset_alloc or not hasattr(self, "spine_src"):
            rng = np.random.default_rng(self.seed)
            self.spine_src = np.full((self.n_total, 3), -1, dtype=np.int32)
            self.spine_w = np.zeros((self.n_total, 3), dtype=np.float32)
            self.creb_exc = rng.uniform(0.85, 1.0, size=self.n_total).astype(np.float32)
            self.stab_tr = np.zeros(self.n_total, dtype=np.float32)
            self.birth_clock = np.zeros(self.n_total, dtype=np.int32)
            self.alloc_has_unk = np.zeros(self.n_total, dtype=np.bool_)
            self.spine_src_mx = mx.array(self.spine_src.reshape(-1))
            self.spine_w_mx = mx.array(self.spine_w.reshape(-1))
            self.n_created_post = 0
            self.n_matured_post = 0
            self.n_pruned_post = 0
            self.n_created_ant = 0
            self.n_matured_ant = 0
            self.n_pruned_ant = 0
            self.last_recycled_post: list[int] = []
            self.last_recycled_ant: list[int] = []
        mx.eval(self.st)

    @property
    def n_allocated_post(self) -> int:
        return int(np.sum(self.spine_w[:self.n_post, 0] >= 0.95))

    @property
    def n_allocated_ant(self) -> int:
        return int(np.sum(self.spine_w[self.n_post:, 0] >= 0.95))

    @property
    def post_alloc_map(self) -> dict:
        m = {}
        mat = np.nonzero(self.spine_w[:self.n_post, 0] >= 0.95)[0]
        for cid in mat:
            m[(int(self.spine_src[cid, 0]), int(self.spine_src[cid, 1]))] = int(cid)
        return m

    def build_col_params(self, mat_l4: float = 1.0) -> np.ndarray:
        """Build smooth L4 spatial morphogen & critical-period parameter matrix (P_L4, 8)."""
        prm = np.zeros((self.p_l4, 8), dtype=np.float32)
        dt = self.dt
        mat = float(np.clip(mat_l4, 0.0, 1.0))
        dA = float(np.exp(-dt / SYN_PARAMS.tau_AMPA))
        dG = float(np.exp(-dt / SYN_PARAMS.tau_GABA))
        pv_mat = 0.65 + 0.35 * mat

        for g in range(self.p_l4):
            x = float(self.x_cols[g])
            is_ant = (g >= self.p_post)
            if self.use_l4_morphogens:
                # Smooth monotonic L4 NMDA gradient: 20 ms (Post) -> 32 ms (Mid) -> 46 ms (Ant)
                tau_adult = 20.0 + 26.0 * x
                # Neonatal GluN2B (40 ms) -> adult tau_adult(x) over early L4 critical period!
                tau_nmda = (1.0 - mat) * 40.0 + mat * tau_adult
                w_ie_col = (0.0145 + 0.0040 * x) * pv_mat
            else:
                # Flat uniform L4 control (no spatial gradient!)
                tau_nmda = 35.0
                w_ie_col = 0.0160 * pv_mat

            # Charge-balanced NMDA scaling keeps 100% zero partial-match spikes across tau_nmda in [20, 46] ms!
            if not is_ant:
                g_ampa = 0.044
                g_nmda = 0.215 * ((25.0 / tau_nmda) ** 0.72)
            else:
                g_ampa = 0.042
                g_nmda = 0.195 * ((25.0 / tau_nmda) ** 0.75)

            prm[g, 0] = dt
            prm[g, 1] = dA
            prm[g, 2] = float(np.exp(-dt / tau_nmda))
            prm[g, 3] = dG
            prm[g, 4] = 0.0040
            prm[g, 5] = w_ie_col
            prm[g, 6] = g_ampa
            prm[g, 7] = g_nmda
        return prm

    def _structural_step_chunk(
        self,
        prev1_ids: np.ndarray,
        prev2_ids: np.ndarray,
        prev3_ids: np.ndarray,
        word_clock: int,
        mat_l4: float,
    ) -> tuple[list[int], list[int]]:
        """Layer-4 spatial structural spine sprouting, maturation, and microglia pruning (ZERO dicts!)."""
        W = len(prev1_ids)
        src = self.spine_src
        sw = self.spine_w
        creb = self.creb_exc
        stab = self.stab_tr
        birth = self.birth_clock
        mat = float(np.clip(mat_l4, 0.0, 1.0))

        # Staggered L4 Critical-Period Effect:
        #   - During early critical period (mat < 1): faster filopodium maturation & turnover.
        #   - Post-closure (mat == 1): mature granular mushroom spines stabilize (2.5x slower decay!)
        #     while Anterior L4 still consolidates strong multi-hit 4-gram motifs!
        stab_dec_post = 0.99993 if (self.use_l4_morphogens and mat >= 0.95) else 0.99985
        stab_dec_ant  = 0.99996 if (self.use_l4_morphogens and mat >= 0.95) else 0.99992
        stab[:self.n_post] *= float(stab_dec_post ** W)
        stab[self.n_post:] *= float(stab_dec_ant ** W)

        t_end = word_clock + W
        retracted_post: list[int] = []
        retracted_ant: list[int] = []
        changed = False

        # Microglia pruning: Posterior L4 vs Anterior L4
        has_p = src[:self.n_post, 0] >= 0
        p_prune = (has_p & (sw[:self.n_post, 0] < 0.95) & ((t_end - birth[:self.n_post]) > 5000)) | (
            has_p & (sw[:self.n_post, 0] >= 0.95) & ((t_end - birth[:self.n_post]) > 4500) & (stab[:self.n_post] < 0.035)
        )
        if np.any(p_prune):
            cids = np.nonzero(p_prune)[0]
            src[cids] = -1; sw[cids] = 0.0; stab[cids] = 0.0; creb[cids] = 0.95; self.alloc_has_unk[cids] = False
            self.n_pruned_post += len(cids)
            retracted_post.extend(int(c) for c in cids)
            changed = True

        s_a = slice(self.n_post, self.n_total)
        has_a = src[s_a, 0] >= 0
        a_prune = (has_a & (sw[s_a, 0] < 0.95) & ((t_end - birth[s_a]) > 6500)) | (
            has_a & (sw[s_a, 0] >= 0.95) & ((t_end - birth[s_a]) > 4500) & (stab[s_a] < 0.025)
        )
        if np.any(a_prune):
            cids_rel = np.nonzero(a_prune)[0]
            cids = cids_rel + self.n_post
            src[cids] = -1; sw[cids] = 0.0; stab[cids] = 0.0; creb[cids] = 0.95; self.alloc_has_unk[cids] = False
            self.n_pruned_ant += len(cids)
            retracted_ant.extend(int(c) for c in cids_rel)
            changed = True

        # Hyperplastic early L4 critical-period maturation step -> stricter post-closure step
        ant_mat_step = (0.68 - 0.16 * mat) if self.use_l4_morphogens else 0.55

        for wi in range(W):
            p1, p2, p3 = int(prev1_ids[wi]), int(prev2_ids[wi]), int(prev3_ids[wi])

            # 1) Posterior L4 (2-spine granular coincidence detectors, cols 0..p_post-1)
            if p1 >= 0 and p2 >= 0 and p1 != 1:
                m_p = (src[:self.n_post, 0] == p1) & (src[:self.n_post, 1] == p2)
                hits = np.nonzero(m_p)[0]
                if len(hits) > 0:
                    cid = int(hits[0])
                    if sw[cid, 0] < 0.95:
                        sw[cid, :2] = 1.0
                        self.n_matured_post += 1
                        changed = True
                    stab[cid] = min(1.0, stab[cid] + 0.35 * (1.0 - stab[cid]))
                else:
                    best = int(np.argmax(creb[:self.n_post]))
                    if creb[best] > 0.5:
                        src[best, 0] = p1; src[best, 1] = p2; src[best, 2] = -1
                        sw[best, 0] = 0.96; sw[best, 1] = 0.96; sw[best, 2] = 0.0
                        creb[best] = 0.0; stab[best] = 0.35; birth[best] = word_clock + wi
                        self.alloc_has_unk[best] = (p1 == 0 or p2 == 0)
                        self.n_created_post += 1; self.n_matured_post += 1
                        changed = True

            # 2) Anterior L4 (3-spine higher-order coincidence detectors, cols p_post..p_l4-1)
            if p1 >= 0 and p2 >= 0 and p3 >= 0 and p1 != 1 and p2 != 1:
                m_a = (src[s_a, 0] == p1) & (src[s_a, 1] == p2) & (src[s_a, 2] == p3)
                hits = np.nonzero(m_a)[0]
                if len(hits) > 0:
                    cid = int(hits[0]) + self.n_post
                    if sw[cid, 0] < 0.95:
                        sw[cid, :3] = np.minimum(1.0, sw[cid, :3] + ant_mat_step)
                        if sw[cid, 0] >= 0.95:
                            self.n_matured_ant += 1
                        changed = True
                    stab[cid] = min(1.0, stab[cid] + 0.35 * (1.0 - stab[cid]))
                else:
                    best_rel = int(np.argmax(creb[s_a]))
                    best = best_rel + self.n_post
                    if creb[best] > 0.5:
                        src[best, 0] = p1; src[best, 1] = p2; src[best, 2] = p3
                        # Smoothly graded nascent weight along anterior L4 morphogen axis!
                        x_c = float(self.x_cells[best])
                        w_nasc = (0.52 - 0.10 * (x_c - 0.55) / 0.45) if self.use_l4_morphogens else 0.45
                        sw[best, :3] = float(np.clip(w_nasc, 0.38, 0.54))
                        creb[best] = 0.0; stab[best] = 0.35; birth[best] = word_clock + wi
                        self.alloc_has_unk[best] = (p1 == 0 or p2 == 0 or p3 == 0)
                        self.n_created_ant += 1
                        changed = True

        if changed:
            self.spine_src_mx = mx.array(src.reshape(-1))
            self.spine_w_mx = mx.array(sw.reshape(-1))
        return retracted_post, retracted_ant

    def run_chunk(
        self,
        prev1_ids: np.ndarray,
        prev2_ids: np.ndarray,
        prev3_ids: np.ndarray,
        do_learn: bool = True,
        mat_l4: float = 1.0,
        n_bins_w: int = 15,
        word_clock: int = 0,
        sync: bool = True,
        codes: tuple | None = None,
    ):
        """codes: optional (c_p1, c_p2, c_p3), each (W, 256) non-negative (Exp 49). Spines then read code activity; the
        prev*_ids are then each position's most active code channel (-1 none), used only to create and match detectors."""
        W = len(prev1_ids)
        b_steps = int(round(10.0 / self.dt))
        if codes is None:
            code_mx = [mx.zeros((1,), dtype=mx.float32)] * 3
        else:
            code_mx = []
            for c in codes:
                c = np.ascontiguousarray(c, dtype=np.float32)
                assert c.shape == (W, 256) and (c >= 0).all()
                code_mx.append(mx.array(c.reshape(-1)))
        dec = np.exp(-np.arange(n_bins_w, dtype=np.float32) * 10.0 / 90.0)
        dec[min(6, max(1, n_bins_w - 5)):] = 0.0
        iprm = mx.array(np.array([W, b_steps, n_bins_w], dtype=np.int32))
        col_prm = self.build_col_params(mat_l4=mat_l4)

        st_out, rates_mx = _L4_MORPHOGEN_SPINE_KERNEL(
            inputs=[
                self.lut, iprm, mx.array(col_prm.reshape(-1)), self.col_order_mx,
                self.st, self.spine_src_mx, self.spine_w_mx,
                mx.array(np.asarray(prev1_ids, dtype=np.int32)),
                mx.array(np.asarray(prev2_ids, dtype=np.int32)),
                mx.array(np.asarray(prev3_ids, dtype=np.int32)),
                mx.array(dec),
                mx.array(np.array([0 if codes is None else 256], dtype=np.int32)), *code_mx,
            ],
            grid=(self.p_l4 * TG_CJ, 1, 1),
            threadgroup=(TG_CJ, 1, 1),
            template=[("NE_CJ", NE_CJ), ("NI_CJ", NI_CJ), ("P_L4", self.p_l4)],
            output_shapes=[self.st.shape, (W * n_bins_w, self.n_total)],
            output_dtypes=[mx.float32, mx.float32],
        )
        self.st = st_out
        self.last_recycled_post = []
        self.last_recycled_ant = []
        if do_learn:
            self.last_recycled_post, self.last_recycled_ant = self._structural_step_chunk(
                prev1_ids, prev2_ids, prev3_ids, word_clock=word_clock, mat_l4=mat_l4
            )
        if not sync:
            return rates_mx
        mx.eval(self.st, rates_mx)
        return np.array(rates_mx, dtype=np.float32)

    def compute_l4_novelty_gate(
        self,
        word_ids: np.ndarray,
        pw1_arr: np.ndarray,
        pw2_arr: np.ndarray,
    ) -> np.ndarray:
        """Strictly causal canonical L4 -> L2/3 sensory-evoked structural novelty signal in [0.15, 1.0].

        At sensory onset of w_t, checks pre-existing physical L4 spine stability `stab_tr` for the
        arriving transition (w_t, w_{t-1}) in Posterior L4 and (w_t, w_{t-1}, w_{t-2}) in Anterior L4
        (strictly BEFORE updating L4 spines on this chunk; zero future words, zero word labels!):
          - Familiar boilerplate arrival (e.g. 'once upon', 'upon a', 'there was', 'was a'):
            high L4 spine stability -> low novelty (~0.15-0.30) -> suppresses redundant L2/3 latching!
          - Novel / entity arrival (e.g. 'named lily', 'named mia', 'big dog', 'the park'):
            low/absent L4 stability -> high novelty (~0.85-1.00) -> boosts L2/3 associative/semantic encoding!
        """
        W = len(word_ids)
        nov = np.ones(W, dtype=np.float32)
        src_p = self.spine_src[:self.n_post]
        sw_p  = self.spine_w[:self.n_post, 0]
        st_p  = self.stab_tr[:self.n_post]
        src_a = self.spine_src[self.n_post:]
        sw_a  = self.spine_w[self.n_post:, 0]
        st_a  = self.stab_tr[self.n_post:]
        for wi in range(W):
            w0 = int(word_ids[wi])
            p1 = int(pw1_arr[wi])
            p2 = int(pw2_arr[wi])
            if w0 <= 1 or p1 < 0:
                continue
            fam_p = 0.0
            hp = np.nonzero((src_p[:, 0] == w0) & (src_p[:, 1] == p1) & (sw_p >= 0.95))[0]
            if len(hp) > 0:
                fam_p = float(st_p[hp[0]])
            fam_a = 0.0
            if p2 >= 0 and p1 != 1:
                ha = np.nonzero((src_a[:, 0] == w0) & (src_a[:, 1] == p1) & (src_a[:, 2] == p2) & (sw_a >= 0.95))[0]
                if len(ha) > 0:
                    fam_a = float(st_a[ha[0]])
            fam = float(np.clip(0.65 * fam_p + 0.35 * fam_a, 0.0, 1.0))
            nov[wi] = 1.0 - 0.85 * fam
        return nov


class LaminarDevelopmentalClock:
    """Staggered developmental critical periods across L4 -> L2/3 -> L5 laminae!

    Biological schedule (Hensch 2005; Reh et al. 2020):
      - Staggered mode (Arm 22A):
          * L4 (Granular):      early closure (0 -> 4,000 words)
          * L2/3 (Supragran.):  intermediate closure (1,000 -> 8,000 words; hyperplastic early -> consolidated)
          * L5 (Infragran.):    basal/oblique gentle consolidation (8k..16k), L1 apical + L5-Ant LIFELONG!
      - Uniform / Simultaneous control (Arm 22B):
          * All laminae follow one simultaneous maturation ramp (0 -> 4,000 words) with flat scalar rates!
    """

    def __init__(self, staggered: bool = True, crit_l4: int = 4000, crit_l23_start: int = 1000, crit_l23_end: int = 8000):
        self.staggered = bool(staggered)
        self.crit_l4 = int(crit_l4)
        self.crit_l23_start = int(crit_l23_start)
        self.crit_l23_end = int(crit_l23_end)

    def state(self, words_seen: int) -> dict:
        t = float(words_seen)
        if self.staggered:
            mat_l4  = float(np.clip(t / max(1.0, self.crit_l4), 0.0, 1.0))
            mat_l23 = float(np.clip((t - self.crit_l23_start) / max(1.0, self.crit_l23_end - self.crit_l23_start), 0.0, 1.0))
            # L2/3 paradigmatic & ripple rates: hyperplastic during L2/3 critical period -> consolidated adult!
            eta_sens_l23 = 0.058 - 0.022 * mat_l23   # 0.058 -> 0.036
            eta_rip_l23  = 0.024 - 0.009 * mat_l23   # 0.024 -> 0.015
            # L5-Ant concept predictor & L5 L1 apical tufts: LIFELONG plasticity!
            eta_pred_l5  = 0.030
            l5_apical_mult = 1.00
            l5_basal_mult  = 1.00 - 0.12 * float(np.clip((t - 8000.0) / 8000.0, 0.0, 1.0))
        else:
            mat_all = float(np.clip(t / max(1.0, self.crit_l4), 0.0, 1.0))
            mat_l4 = mat_all
            mat_l23 = mat_all
            eta_sens_l23 = 0.045
            eta_rip_l23  = 0.018
            eta_pred_l5  = 0.028
            l5_apical_mult = 1.00
            l5_basal_mult  = 1.00
        return dict(
            mat_l4=mat_l4,
            mat_l23=mat_l23,
            eta_sens_l23=eta_sens_l23,
            eta_rip_l23=eta_rip_l23,
            eta_pred_l5=eta_pred_l5,
            l5_apical_mult=l5_apical_mult,
            l5_basal_mult=l5_basal_mult,
        )
