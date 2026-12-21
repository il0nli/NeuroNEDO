"""Area 4: Biophysical Layer-2/3 Rigotti (2013) Nonlinear Mixed-Selectivity HH Conjunctive Association Area.

Simulates N_conj = 256 (4 minicolumns of 64 2-compartment Traub-Miles HH pyramidal neurons + 16 Wang-Buzsaki
PV HH interneurons) continuously at dt = 0.10 ms on Apple Silicon Metal.

Each conjunctive HH neuron receives fixed sparse random sensory afferents from BOTH w_{t-2} and w_{t-1}
(zero learned embeddings, zero backprop). Dendritic NMDA + somatic rheobase are calibrated as a true
biophysical coincidence detector (AND gate):
  - 0 active inputs:                subthreshold (0.0 Hz)
  - 1 active input (w_{t-1} OR w_{t-2}): subthreshold (< 0.5 Hz)
  - 2 coincident inputs (w_{t-2} AND w_{t-1}): suprathreshold burst (25-55 Hz)

Outputs 10 ms-binned spike rates (256 channels) that project onto LTM oblique branches to enable
genuine non-linear trigram learning (e.g. "in the" vs "on the", "he was" vs "she was").
"""

import numpy as np
import mlx.core as mx

from .neurons import SYN_PARAMS, build_hh_lut, pyr_resting_state, pv_resting_state
from .multibranch import _MB_HEADER

NE_CJ = 64
NI_CJ = 16
TG_CJ = 128

_CONJ_HH_SOURCE = """
    const uint tid = thread_position_in_threadgroup.x;
    const uint g = threadgroup_position_in_grid.x;
    const int N = NE_CJ + NI_CJ;
    const device float4* lut4 = (const device float4*)lut;

    threadgroup atomic_int nE_at[4];
    threadgroup atomic_int nI_at[4];

    const int n_words = iprm[0];
    const int b_steps = iprm[1];
    const int n_bins_w = iprm[2];
    const int vocab_sz = iprm[3];

    const float dt = fprm[0];
    const float dA = fprm[1], dN = fprm[2], dG = fprm[3];
    const float w_ei = fprm[4], w_ie = fprm[5];
    const float I_bg_e = fprm[6], I_bg_i = fprm[7];
    const float g_ampa_in = fprm[8], g_nmda_in = fprm[9];

    bool isE = tid < (uint)NE_CJ;
    bool act = tid < (uint)N;
    const int global_e = (int)g * NE_CJ + (int)tid;
    const int tot_e = P_CJ * NE_CJ;

    const int E_SLEN = 9; // Vs, Vd, m, h, n, pM, gA, gN, gG
    const int MC_SLEN = NE_CJ * E_SLEN + NI_CJ * 4;
    const int mc_off = (int)g * MC_SLEN;

    float Vs = 0.0f, Vd = 0.0f, m = 0.0f, h = 0.0f, n = 0.0f, pM = 0.0f;
    float gA = 0.0f, gN = 0.0f, gG = 0.0f, gAi = 0.0f;

    if (isE) {
        int off = mc_off + (int)tid * E_SLEN;
        Vs = st_in[off + 0]; Vd = st_in[off + 1]; m = st_in[off + 2];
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

    for (int w = 0; w < n_words; w++) {
        int pw1 = prev1_ids[w];
        int pw2 = prev2_ids[w];
        float m1 = (isE && pw1 >= 0 && pw1 < vocab_sz) ? mask1[global_e * vocab_sz + pw1] : 0.0f;
        float m2 = (isE && pw2 >= 0 && pw2 < vocab_sz) ? mask2[global_e * vocab_sz + pw2] : 0.0f;
        float conj_hit = m1 + m2; // 0.0 = none, 1.0 = single input (subthreshold), 2.0 = coincidence (NMDA unblock + burst!)

        for (int b = 0; b < n_bins_w; b++) {
            float env = dec_env[b];
            if (isE && conj_hit > 0.5f && env > 1e-4f) {
                gA += conj_hit * env * g_ampa_in;
                gN += conj_hit * env * g_nmda_in;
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

                    // Midpoint 2-comp Traub-Miles HH + Mg2+-NMDA step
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
                    float4 w0 = mix(lut4[idx1],     lut4[idx1 + 4], f1);
                    float4 w1 = mix(lut4[idx1 + 1], lut4[idx1 + 5], f1);
                    float dm_h = dbl(w0.y), dh_h = dbl(w0.w), dn_h = dbl(w1.y), dp_h = dbl(w1.w);
                    float m_mid = m0 + (w0.x - m0) * dm_h;
                    float h_mid = h0 + (w0.z - h0) * dh_h;
                    float n_mid = n0 + (w1.x - n0) * dn_h;
                    float p_mid = pM0 + (w1.z - pM0) * dp_h;
                    m  = m0 + (w0.x - m0) * dbl(dm_h);
                    h  = h0 + (w0.z - h0) * dbl(dh_h);
                    n  = n0 + (w1.x - n0) * dbl(dn_h);
                    pM = pM0 + (w1.z - pM0) * dbl(dp_h);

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

_CONJ_HH_KERNEL = mx.fast.metal_kernel(
    name="hh_conjunctive_l23_v1",
    input_names=["lut", "iprm", "fprm", "st_in", "mask1", "mask2", "prev1_ids", "prev2_ids", "dec_env"],
    output_names=["st_out", "out_rates"],
    source=_CONJ_HH_SOURCE,
    header=_MB_HEADER,
)


class ConjunctiveL23HHArea:
    """Layer-2/3 Nonlinear Mixed-Selectivity HH Coincidence-Detector Population for (w_{t-2} AND w_{t-1})."""

    def __init__(
        self,
        vocab_size: int = 256,
        p_cj: int = 4,
        p_conn: float = 0.16,
        dt: float = 0.10,
        seed: int = 77,
    ):
        self.vocab_size = int(vocab_size)
        self.p_cj = int(p_cj)
        self.n_conj = self.p_cj * NE_CJ  # 256 conjunctive HH neurons by default
        self.dt = float(dt)
        self.lut = mx.array(build_hh_lut(dt))

        rng = np.random.default_rng(seed)
        # Fixed sparse random projections from w_{t-1} and w_{t-2} (balanced k per word so every pair hits ~6-8 cells)
        k_per_word = max(4, int(round(p_conn * self.n_conj)))
        m1 = np.zeros((self.n_conj, self.vocab_size), dtype=np.float32)
        m2 = np.zeros((self.n_conj, self.vocab_size), dtype=np.float32)
        for w in range(self.vocab_size):
            m1[rng.choice(self.n_conj, size=k_per_word, replace=False), w] = 1.0
            m2[rng.choice(self.n_conj, size=k_per_word, replace=False), w] = 1.0
        self.mask1_np = m1
        self.mask2_np = m2
        self.mask1 = mx.array(m1.reshape(-1))
        self.mask2 = mx.array(m2.reshape(-1))
        self.reset_state()

    def reset_state(self):
        Vs0, Vd0, m0, h0, n0, pM0 = pyr_resting_state()
        Vpv0, hpv0, npv0 = pv_resting_state()
        E_SLEN = 9
        MC_SLEN = NE_CJ * E_SLEN + NI_CJ * 4
        st = np.zeros(self.p_cj * MC_SLEN, dtype=np.float32)
        for g in range(self.p_cj):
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
        mx.eval(self.st)

    def run_chunk(
        self,
        prev1_ids: np.ndarray,
        prev2_ids: np.ndarray,
        I_bg_e: float = 1.0,
        g_ampa_in: float = 0.028,
        g_nmda_in: float = 0.085,
        n_bins_w: int = 20,
        sync: bool = True,
    ):
        """Run continuous dt HH coincidence detection for a chunk of words; returns (W*n_bins_w, n_conj) rates (Hz)."""
        W = len(prev1_ids)
        dt = self.dt
        b_steps = int(round(10.0 / dt))
        dec = np.exp(-np.arange(n_bins_w, dtype=np.float32) * 10.0 / 90.0)
        dec[max(1, n_bins_w - 6):] = 0.0
        iprm = mx.array(np.array([W, b_steps, n_bins_w, self.vocab_size], dtype=np.int32))
        fprm = mx.array(np.array([
            dt,
            np.exp(-dt / SYN_PARAMS.tau_AMPA),
            np.exp(-dt / SYN_PARAMS.tau_NMDA_fast),
            np.exp(-dt / SYN_PARAMS.tau_GABA),
            0.0040,  # w_ei
            0.0160,  # w_ie
            I_bg_e,
            0.14,
            g_ampa_in,
            g_nmda_in,
        ], dtype=np.float32))
        st_out, rates_mx = _CONJ_HH_KERNEL(
            inputs=[
                self.lut, iprm, fprm, self.st, self.mask1, self.mask2,
                mx.array(np.asarray(prev1_ids, dtype=np.int32)),
                mx.array(np.asarray(prev2_ids, dtype=np.int32)),
                mx.array(dec),
            ],
            grid=(self.p_cj * TG_CJ, 1, 1),
            threadgroup=(TG_CJ, 1, 1),
            template=[("NE_CJ", NE_CJ), ("NI_CJ", NI_CJ), ("P_CJ", self.p_cj)],
            output_shapes=[self.st.shape, (W * n_bins_w, self.n_conj)],
            output_dtypes=[mx.float32, mx.float32],
        )
        self.st = st_out
        if not sync:
            return rates_mx
        mx.eval(self.st, rates_mx)
        return np.array(rates_mx, dtype=np.float32)


# ---------------------------------------------------------------------------
# Area 4 (BTSP / CREB Excitability-Allocated Zero-Collision Conjunctive HH)
# ---------------------------------------------------------------------------
# Biophysical reference: Silva et al. (2009, Science) CREB excitability allocation +
# Bittner et al. (2017, Science) Behavioral Timescale Synaptic Plasticity (BTSP) +
# Frey & Morris (1997, Nature) repeated-coincidence consolidation.
# Each of N_conj (e.g. 2,048 Trigram or 512 4-Gram) real 2-comp Traub-Miles HH neurons
# starts silent and is allocated online (strictly causally, during training only) to a
# repeating (w_{t-2}, w_{t-1}) or (w_{t-3}, w_{t-2}, w_{t-1}) coincidence, eliminating
# the 29-way random-projection hash collision while running full dt=0.10ms HH ODEs!

_CONJ_BTSP_SOURCE = """
    const uint tid = thread_position_in_threadgroup.x;
    const uint g = threadgroup_position_in_grid.x;
    const int N = NE_CJ + NI_CJ;
    const device float4* lut4 = (const device float4*)lut;

    threadgroup atomic_int nE_at[4];
    threadgroup atomic_int nI_at[4];

    const int n_words  = iprm[0];
    const int b_steps  = iprm[1];
    const int n_bins_w = iprm[2];
    const int order    = iprm[3]; // 2 = (pw2, pw1) trigram; 3 = (pw3, pw2, pw1) 4-gram

    const float dt = fprm[0];
    const float dA = fprm[1], dN = fprm[2], dG = fprm[3];
    const float w_ei = fprm[4], w_ie = fprm[5];
    const float I_bg_e = fprm[6], I_bg_i = fprm[7];
    const float g_ampa_in = fprm[8], g_nmda_in = fprm[9];

    bool isE = tid < (uint)NE_CJ;
    bool act = tid < (uint)N;
    const int global_e = (int)g * NE_CJ + (int)tid;
    const int tot_e = P_CJ * NE_CJ;

    // Each allocated E neuron stores its 2 or 3 presynaptic word IDs (-1 = silent/unallocated)
    int aw1 = isE ? alloc_w[global_e * 3 + 0] : -1;
    int aw2 = isE ? alloc_w[global_e * 3 + 1] : -1;
    int aw3 = isE ? alloc_w[global_e * 3 + 2] : -1;

    const int E_SLEN = 9;
    const int MC_SLEN = NE_CJ * E_SLEN + NI_CJ * 4;
    const int mc_off = (int)g * MC_SLEN;

    float Vs = 0.0f, Vd = 0.0f, m = 0.0f, h = 0.0f, n = 0.0f, pM = 0.0f;
    float gA = 0.0f, gN = 0.0f, gG = 0.0f, gAi = 0.0f;

    if (isE) {
        int off = mc_off + (int)tid * E_SLEN;
        Vs = st_in[off + 0]; Vd = st_in[off + 1]; m = st_in[off + 2];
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
        float conj_hit = 0.0f;
        if (isE && aw1 >= 0) {
            if (pw1 == aw1) conj_hit += 1.0f;
            if (pw2 == aw2) conj_hit += 1.0f;
            if (order == 3 && pw3 == aw3) conj_hit += 1.0f;
            conj_hit *= inv_ord_sc; // 2.0 iff ALL inputs coincide, <= 1.33 on partial match (subthreshold!)
        }

        for (int b = 0; b < n_bins_w; b++) {
            float env = dec_env[b];
            if (isE && conj_hit > 0.5f && env > 1e-4f) {
                gA += conj_hit * env * g_ampa_in;
                gN += conj_hit * env * g_nmda_in;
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
                    float4 w0 = mix(lut4[idx1],     lut4[idx1 + 4], f1);
                    float4 w1 = mix(lut4[idx1 + 1], lut4[idx1 + 5], f1);
                    float dm_h = dbl(w0.y), dh_h = dbl(w0.w), dn_h = dbl(w1.y), dp_h = dbl(w1.w);
                    float m_mid = m0 + (w0.x - m0) * dm_h;
                    float h_mid = h0 + (w0.z - h0) * dh_h;
                    float n_mid = n0 + (w1.x - n0) * dn_h;
                    float p_mid = pM0 + (w1.z - pM0) * dp_h;
                    m  = m0 + (w0.x - m0) * dbl(dm_h);
                    h  = h0 + (w0.z - h0) * dbl(dh_h);
                    n  = n0 + (w1.x - n0) * dbl(dn_h);
                    pM = pM0 + (w1.z - pM0) * dbl(dp_h);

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

_CONJ_BTSP_KERNEL = mx.fast.metal_kernel(
    name="hh_conjunctive_btsp_v1",
    input_names=["lut", "iprm", "fprm", "st_in", "alloc_w", "prev1_ids", "prev2_ids", "prev3_ids", "dec_env"],
    output_names=["st_out", "out_rates"],
    source=_CONJ_BTSP_SOURCE,
    header=_MB_HEADER,
)


class ConjunctiveBTSPHHArea:
    """Zero-Collision BTSP / CREB Excitability-Allocated Conjunctive HH Area (Trigrams or 4-Grams)."""

    def __init__(
        self,
        p_cj: int = 32,
        order: int = 2,
        min_seen: int = 2,
        dt: float = 0.10,
        allow_unk: bool = False,
        allow_bos: bool = False,
    ):
        self.p_cj = int(p_cj)
        self.n_conj = self.p_cj * NE_CJ  # 2,048 for p_cj=32; 4,096 for p_cj=64; 512/1,024 for p_cj=8/16
        self.order = int(order)          # 2 = (pw2, pw1); 3 = (pw3, pw2, pw1)
        self.min_seen = int(min_seen)
        self.dt = float(dt)
        self.allow_unk = bool(allow_unk)
        self.allow_bos = bool(allow_bos)
        self.lut = mx.array(build_hh_lut(dt))
        self.reset_state(reset_alloc=True)

    def reset_state(self, reset_alloc: bool = False):
        Vs0, Vd0, m0, h0, n0, pM0 = pyr_resting_state()
        Vpv0, hpv0, npv0 = pv_resting_state()
        E_SLEN = 9
        MC_SLEN = NE_CJ * E_SLEN + NI_CJ * 4
        st = np.zeros(self.p_cj * MC_SLEN, dtype=np.float32)
        for g in range(self.p_cj):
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
        if reset_alloc or not hasattr(self, "alloc_w_np"):
            self.alloc_w_np = np.full((self.n_conj, 3), -1, dtype=np.int32)
            self.alloc_w_mx = mx.array(self.alloc_w_np.reshape(-1))
            self.alloc_has_unk = np.zeros(self.n_conj, dtype=np.bool_)
            self.alloc_birth = np.zeros(self.n_conj, dtype=np.int32)
            self.alloc_map = {}
            self.cid_to_key = {}
            self.seen_cnt = {}
            self.n_allocated = 0
            self.n_recycled = 0
            self._alloc_dirty = False
        mx.eval(self.st)

    def allocate_causal_chunk(
        self,
        prev1_ids: np.ndarray,
        prev2_ids: np.ndarray,
        prev3_ids: np.ndarray,
        fam_f: np.ndarray | None = None,
        recycle_th: float = 0.0,
        word_clock: int = 0,
        grace_words: int = 4000,
    ) -> list[int]:
        """Strictly causal online BTSP/CREB allocation + grace-protected microglia stale-neuron recycling."""
        if self.n_allocated >= self.n_conj and (recycle_th <= 0.0 or fam_f is None):
            return []
        changed = False
        recycled_cids: list[int] = []
        if self.n_allocated >= self.n_conj and recycle_th > 0.0 and fam_f is not None:
            fam_work = fam_f.copy()
            # Protect recently recruited/recycled neurons during maturation grace window!
            young_mask = (word_clock - self.alloc_birth) < grace_words
            fam_work[young_mask] = 1.0
            for wi in range(len(prev1_ids)):
                p1, p2, p3 = int(prev1_ids[wi]), int(prev2_ids[wi]), int(prev3_ids[wi])
                k_act = (p1, p2) if self.order == 2 else (p1, p2, p3)
                cid_a = self.alloc_map.get(k_act, -1)
                if cid_a >= 0:
                    fam_work[cid_a] = 1.0
        else:
            fam_work = None

        for wi in range(len(prev1_ids)):
            p1, p2, p3 = int(prev1_ids[wi]), int(prev2_ids[wi]), int(prev3_ids[wi])
            if self.order == 2:
                if p1 < 0 or p2 < 0 or p1 == 1:
                    continue
                if not self.allow_bos and p2 == 1:
                    continue
                if not self.allow_unk and (p1 == 0 or p2 == 0):
                    continue
                key = (p1, p2)
                has_unk = (p1 == 0 or p2 == 0)
            else:
                if p1 < 0 or p2 < 0 or p3 < 0 or p1 == 1 or p2 == 1:
                    continue
                if not self.allow_bos and p3 == 1:
                    continue
                if not self.allow_unk and (p1 == 0 or p2 == 0 or p3 == 0):
                    continue
                key = (p1, p2, p3)
                has_unk = (p1 == 0 or p2 == 0 or p3 == 0)
            if key in self.alloc_map:
                continue
            c = self.seen_cnt.get(key, 0) + 1
            self.seen_cnt[key] = c
            if c >= self.min_seen:
                if self.n_allocated < self.n_conj:
                    cid = self.n_allocated
                    self.n_allocated += 1
                elif fam_work is not None:
                    cid = int(np.argmin(fam_work))
                    if float(fam_work[cid]) >= recycle_th:
                        continue
                    old_key = self.cid_to_key.pop(cid, None)
                    if old_key is not None:
                        self.alloc_map.pop(old_key, None)
                    fam_work[cid] = 1.0  # Protect newly recruited neuron for rest of chunk
                    self.n_recycled += 1
                    recycled_cids.append(cid)
                else:
                    break
                self.alloc_map[key] = cid
                self.cid_to_key[cid] = key
                self.alloc_w_np[cid, 0] = p1
                self.alloc_w_np[cid, 1] = p2
                self.alloc_w_np[cid, 2] = p3 if self.order == 3 else -1
                self.alloc_has_unk[cid] = has_unk
                self.alloc_birth[cid] = word_clock
                changed = True
                if self.n_allocated >= self.n_conj and fam_work is None:
                    break
        if changed:
            self.alloc_w_mx = mx.array(self.alloc_w_np.reshape(-1))
        return recycled_cids

    def run_chunk(
        self,
        prev1_ids: np.ndarray,
        prev2_ids: np.ndarray,
        prev3_ids: np.ndarray,
        do_learn: bool = True,
        I_bg_e: float = 1.0,
        g_ampa_in: float = 0.028,
        g_nmda_in: float = 0.085,
        tau_nmda_ms: float = 100.0,
        n_bins_w: int = 15,
        sync: bool = True,
        fam_f: np.ndarray | None = None,
        recycle_th: float = 0.0,
        word_clock: int = 0,
        grace_words: int = 4000,
    ):
        W = len(prev1_ids)
        dt = self.dt
        b_steps = int(round(10.0 / dt))
        dec = np.exp(-np.arange(n_bins_w, dtype=np.float32) * 10.0 / 90.0)
        dec[min(6, max(1, n_bins_w - 5)):] = 0.0
        ibg = 0.10 if self.order == 3 else I_bg_e
        gn_eff = (0.075 if tau_nmda_ms > 50.0 else g_nmda_in) if self.order == 3 else g_nmda_in
        iprm = mx.array(np.array([W, b_steps, n_bins_w, self.order], dtype=np.int32))
        fprm = mx.array(np.array([
            dt,
            np.exp(-dt / SYN_PARAMS.tau_AMPA),
            np.exp(-dt / tau_nmda_ms),
            np.exp(-dt / SYN_PARAMS.tau_GABA),
            0.0040,
            0.0160,
            ibg,
            0.14,
            g_ampa_in,
            gn_eff,
        ], dtype=np.float32))
        st_out, rates_mx = _CONJ_BTSP_KERNEL(
            inputs=[
                self.lut, iprm, fprm, self.st, self.alloc_w_mx,
                mx.array(np.asarray(prev1_ids, dtype=np.int32)),
                mx.array(np.asarray(prev2_ids, dtype=np.int32)),
                mx.array(np.asarray(prev3_ids, dtype=np.int32)),
                mx.array(dec),
            ],
            grid=(self.p_cj * TG_CJ, 1, 1),
            threadgroup=(TG_CJ, 1, 1),
            template=[("NE_CJ", NE_CJ), ("NI_CJ", NI_CJ), ("P_CJ", self.p_cj)],
            output_shapes=[self.st.shape, (W * n_bins_w, self.n_conj)],
            output_dtypes=[mx.float32, mx.float32],
        )
        self.st = st_out
        self.last_recycled_cids = []
        if do_learn:
            # Allocate newly repeating contexts AFTER running this chunk (strictly causal: zero same-chunk leak!)
            self.last_recycled_cids = self.allocate_causal_chunk(
                prev1_ids, prev2_ids, prev3_ids, fam_f=fam_f, recycle_th=recycle_th,
                word_clock=word_clock, grace_words=grace_words,
            )
        if not sync:
            return rates_mx
        mx.eval(self.st, rates_mx)
        return np.array(rates_mx, dtype=np.float32)
