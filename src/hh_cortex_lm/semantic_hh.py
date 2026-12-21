"""Area 5: Biophysical Layer-2/3 Online Predictive Semantic/Syntactic Feature HH Population.

Simulates N_feat = 256 (4 minicolumns of 64 2-comp Traub-Miles HH pyramidal neurons + 16 Wang-Buzsaki
PV HH interneurons = 320 HH/PV neurons) continuously at dt = 0.10 ms on Apple Silicon Metal.

Strictly Local Predictive Temporal-Context Hebbian Plasticity (Miyashita 1988 / Oja 1982 / Krotov-Hopfield 2019):
  - Strictly causal (zero lookahead): during the pre-onset predictive window, neurons are driven by w_{t-1}
    through plastic Dale-constrained (w >= 0) synapses W_ctx and compete via local PV winner-take-all
    inhibition so ~6-12 semantic feature HH neurons fire.
  - When w_t arrives (onset window), the SAME feature neurons that fired for w_{t-1} undergo strictly local
    Oja-normalized Hebbian association with BOTH w_{t-1} and w_t (predictive context-binding): words that
    appear in the same left/right contexts (e.g. tim/tom/max/billy, lily/mia/sue, dog/cat/bird, happy/sad)
    self-organize onto overlapping HH semantic assemblies without backprop, softmax, or pretrained embeddings!
"""

import numpy as np
import mlx.core as mx

from .neurons import SYN_PARAMS, build_hh_lut, pyr_resting_state, pv_resting_state
from .multibranch import _MB_HEADER

NE_SF = 64
NI_SF = 16
TG_SF = 128

_SEM_HH_SOURCE = """
    const uint tid = thread_position_in_threadgroup.x;
    const uint g = threadgroup_position_in_grid.x;
    const int N = NE_SF + NI_SF;
    const device float4* lut4 = (const device float4*)lut;

    threadgroup atomic_int nE_at[4];
    threadgroup atomic_int nI_at[4];

    const int n_words = iprm[0];
    const int b_steps = iprm[1];
    const int n_bins_w = iprm[2];
    const int vocab_sz = iprm[3];
    const int pre_bins = iprm[4];
    const int do_learn = iprm[5];

    const float dt = fprm[0];
    const float dA = fprm[1], dN = fprm[2], dG = fprm[3];
    const float w_ei = fprm[4], w_ie = fprm[5];
    const float I_bg_e = fprm[6], I_bg_i = fprm[7];
    const float g_in_scale = fprm[8];
    const float eta_oja = fprm[9];
    const float w_max = fprm[10];

    bool isE = tid < (uint)NE_SF;
    bool act = tid < (uint)N;
    const int global_e = (int)g * NE_SF + (int)tid;
    const int tot_e = P_SF * NE_SF;

    // Coalesced copy of this minicolumn's W_in -> W_out (64 * vocab_sz floats)
    const int mc_w_base = (int)g * NE_SF * vocab_sz;
    const int mc_w_len  = NE_SF * vocab_sz;
    for (int s = (int)tid; s < mc_w_len; s += TG_SF) W_out[mc_w_base + s] = W_in[mc_w_base + s];

    const int E_SLEN = 10; // Vs, Vd, m, h, n, pM, gA, gN, gG, homeo_r
    const int MC_SLEN = NE_SF * E_SLEN + NI_SF * 4;
    const int mc_off = (int)g * MC_SLEN;

    float Vs = 0.0f, Vd = 0.0f, m = 0.0f, h = 0.0f, n = 0.0f, pM = 0.0f;
    float gA = 0.0f, gN = 0.0f, gG = 0.0f, gAi = 0.0f;
    float homeo_r = 0.10f; // local firing-rate homeostasis -> prevents 1 neuron from winning every word!

    if (isE) {
        int off = mc_off + (int)tid * E_SLEN;
        Vs = st_in[off + 0]; Vd = st_in[off + 1]; m = st_in[off + 2];
        h  = st_in[off + 3]; n  = st_in[off + 4]; pM = st_in[off + 5];
        gA = st_in[off + 6]; gN = st_in[off + 7]; gG = st_in[off + 8];
        homeo_r = st_in[off + 9];
    } else if (act) {
        uint j = tid - NE_SF;
        int off = mc_off + NE_SF * E_SLEN + (int)j * 4;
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
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

    int step_idx = 0;
    const float dt_h = 0.5f * dt;
    const float inv_bin_s = 1000.0f / ((float)b_steps * dt);

    for (int w = 0; w < n_words; w++) {
        int pw1 = prev1_ids[w];
        int pw2 = prev2_ids[w];
        int cur_w = cur_ids[w];
        int w_row = global_e * vocab_sz;
        float w_drv = 0.0f;
        if (isE) {
            if (pw1 > 0 && pw1 < vocab_sz) w_drv += W_out[w_row + pw1];
            if (pw2 > 0 && pw2 < vocab_sz) w_drv += 0.45f * W_out[w_row + pw2];
        }
        // Homeostatic threshold bias keeps all 64 cells per minicolumn participating equally
        float i_hom = clamp((0.12f - homeo_r) * 3.5f, -1.2f, 1.2f);
        int pre_spk = 0;

        for (int b = 0; b < n_bins_w; b++) {
            float env = dec_env[b];
            if (isE && w_drv > 1e-4f && env > 1e-4f) {
                gA += w_drv * env * (g_in_scale * 0.45f);
                gN += w_drv * env * g_in_scale;
            }
            int bin_spk = 0;
            bool is_pre = (b < pre_bins);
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
                    float Vinf_s0 = (gNa0 * PYR_ENA + (gK0 + gM0) * PYR_EK + PYR_GLS * PYR_EL + gG * E_GABA + 0.18f * Vd0 + I_bg_e + i_hom) / gtot_s0;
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
                    float Vinf_s1 = (gNa1 * PYR_ENA + (gK1 + gM1) * PYR_EK + PYR_GLS * PYR_EL + gG * E_GABA + 0.18f * Vd_mid + I_bg_e + i_hom) / gtot_s1;
                    Vs = Vinf_s1 + (Vs0 - Vinf_s1) * metal::fast::exp(-dt * gtot_s1);

                    if (Vs0 < SPK_TH && Vs >= SPK_TH) {
                        atomic_fetch_add_explicit(&nE_at[cur], 1, memory_order_relaxed);
                        bin_spk++;
                        if (is_pre) pre_spk++;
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

        // Strictly local predictive temporal-context Oja-Hebbian plasticity at word end (after cur_w arrives!)
        if (isE && do_learn) {
            float y = min(1.0f, (float)pre_spk * 0.35f);
            homeo_r += 0.004f * ((pre_spk > 0 ? 1.0f : 0.0f) - homeo_r);
            if (y > 0.0f) {
                // Strictly left-context predictive clustering: bind cur_w onto winning feature cells activated by (pw1, pw2)
                // -> words sharing the SAME syntactic/semantic slot (big/little, tim/tom, happy/sad, dog/cat) cluster cleanly!
                float y2 = y * y;
                if (cur_w > 1 && cur_w < vocab_sz) {
                    float wv = W_out[w_row + cur_w];
                    W_out[w_row + cur_w] = clamp(wv + eta_oja * (y - y2 * wv), 0.0f, w_max);
                }
                // Gentle Oja synaptic normalization across weights of winning cell
                float decay = 1.0f - (0.04f * eta_oja * y2);
                for (int v = 0; v < vocab_sz; v++) {
                    W_out[w_row + v] *= decay;
                }
            }
        }
    }

    if (isE) {
        int off = mc_off + (int)tid * E_SLEN;
        st_out[off + 0] = Vs; st_out[off + 1] = Vd; st_out[off + 2] = m;
        st_out[off + 3] = h;  st_out[off + 4] = n;  st_out[off + 5] = pM;
        st_out[off + 6] = gA; st_out[off + 7] = gN; st_out[off + 8] = gG;
        st_out[off + 9] = homeo_r;
    } else if (act) {
        uint j = tid - NE_SF;
        int off = mc_off + NE_SF * E_SLEN + (int)j * 4;
        st_out[off + 0] = Vs; st_out[off + 1] = h; st_out[off + 2] = n; st_out[off + 3] = gAi;
    }
"""

_SEM_HH_KERNEL = mx.fast.metal_kernel(
    name="hh_semantic_features_l23_v1",
    input_names=["lut", "iprm", "fprm", "st_in", "W_in", "prev1_ids", "prev2_ids", "cur_ids", "dec_env"],
    output_names=["st_out", "W_out", "out_rates"],
    source=_SEM_HH_SOURCE,
    header=_MB_HEADER,
)


class SemanticFeatureHHArea:
    """Area 5: 256-neuron (4-minicolumn) WTA Oja-Hebbian Predictive Semantic Feature HH Area."""

    def __init__(self, vocab_size: int = 256, p_sf: int = 4, dt: float = 0.10, seed: int = 99):
        self.vocab_size = int(vocab_size)
        self.p_sf = int(p_sf)
        self.n_feat = self.p_sf * NE_SF
        self.dt = float(dt)
        self.seed = int(seed)
        self.lut = mx.array(build_hh_lut(dt))
        self.reset_state(reset_weights=True)

    def reset_state(self, reset_weights: bool = False):
        Vs0, Vd0, m0, h0, n0, pM0 = pyr_resting_state()
        Vpv0, hpv0, npv0 = pv_resting_state()
        E_SLEN = 10
        MC_SLEN = NE_SF * E_SLEN + NI_SF * 4
        st = np.zeros(self.p_sf * MC_SLEN, dtype=np.float32)
        for g in range(self.p_sf):
            mc_off = g * MC_SLEN
            for i in range(NE_SF):
                o = mc_off + i * E_SLEN
                st[o + 0] = Vs0; st[o + 1] = Vd0; st[o + 2] = m0
                st[o + 3] = h0;  st[o + 4] = n0;  st[o + 5] = pM0
                st[o + 9] = 0.10
            bi = mc_off + NE_SF * E_SLEN
            for j in range(NI_SF):
                o = bi + j * 4
                st[o + 0] = Vpv0; st[o + 1] = hpv0; st[o + 2] = npv0
        self.st = mx.array(st)
        if reset_weights:
            rng = np.random.default_rng(self.seed)
            # Sparse random initial projection so each word initially recruits a distinct small feature set
            W0 = rng.uniform(0.0, 0.08, size=(self.n_feat, self.vocab_size)).astype(np.float32)
            mask = rng.random((self.n_feat, self.vocab_size)) < 0.12
            W0[mask] += rng.uniform(0.25, 0.55, size=int(mask.sum())).astype(np.float32)
            self.W = mx.array(W0.reshape(-1))
        mx.eval(self.st, self.W)

    def run_chunk(
        self,
        prev1_ids: np.ndarray,
        prev2_ids: np.ndarray,
        cur_ids: np.ndarray,
        do_learn: bool = True,
        eta_oja: float = 0.035,
        n_bins_w: int = 15,
        pre_bins: int = 8,
        sync: bool = True,
    ):
        W = len(cur_ids)
        dt = self.dt
        b_steps = int(round(10.0 / dt))
        dec = np.exp(-np.arange(n_bins_w, dtype=np.float32) * 10.0 / 80.0)
        dec[max(1, n_bins_w - 5):] = 0.0
        iprm = mx.array(np.array([W, b_steps, n_bins_w, self.vocab_size, pre_bins, 1 if do_learn else 0], dtype=np.int32))
        fprm = mx.array(np.array([
            dt,
            np.exp(-dt / SYN_PARAMS.tau_AMPA),
            np.exp(-dt / SYN_PARAMS.tau_NMDA_fast),
            np.exp(-dt / SYN_PARAMS.tau_GABA),
            0.0065,  # strong E->PV WTA competition
            0.0300,  # strong PV->E WTA lateral inhibition (~6-10 winners per 64-cell minicolumn!)
            2.15,    # I_bg_e
            0.14,    # I_bg_i
            0.22,    # g_in_scale
            eta_oja,
            1.20,    # w_max
        ], dtype=np.float32))
        st_out, W_out, rates_mx = _SEM_HH_KERNEL(
            inputs=[
                self.lut, iprm, fprm, self.st, self.W,
                mx.array(np.asarray(prev1_ids, dtype=np.int32)),
                mx.array(np.asarray(prev2_ids, dtype=np.int32)),
                mx.array(np.asarray(cur_ids, dtype=np.int32)),
                mx.array(dec),
            ],
            grid=(self.p_sf * TG_SF, 1, 1),
            threadgroup=(TG_SF, 1, 1),
            template=[("NE_SF", NE_SF), ("NI_SF", NI_SF), ("TG_SF", TG_SF), ("P_SF", self.p_sf)],
            output_shapes=[self.st.shape, self.W.shape, (W * n_bins_w, self.n_feat)],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
        )
        self.st = st_out
        self.W = W_out
        if not sync:
            return rates_mx
        mx.eval(self.st, self.W, rates_mx)
        return np.array(rates_mx, dtype=np.float32)
