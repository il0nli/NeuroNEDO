"""Exp 49 feature layer: GloVe input pools -> 254 two-compartment HH pyramidal cells + 64 Wang-Buzsaki PV cells.

Pre-registered in docs/EVIDENCE.md (Experiment 49: Embedding-Only Cortex). One persistent threadgroup on the GPU:
  - Input: each word's 800 input-pool activities a_c (50 GloVe dimensions x 16 Gaussian-tuned cells, summing to 1).
  - Each E cell j receives a dendritic AMPA conductance g_in * N_in * sum_c w_jc a_c for the word's 150 ms (rising
    over 5 ms, fluctuating as the diffusion limit of Poisson input), and a somatic intrinsic bias b_j. PV cells give
    feedback inhibition (E -> PV -> E, GABA_A) and feedforward inhibition (the input's total activity drives PV).
  - Neurons: the verified Step-1 2-compartment RS pyramidal step (pyr_step_mid_can, g_CAN = 0, no NMDA) and the
    Wang-Buzsaki PV step, dt = 0.10 ms. State is never reset inside the stream.
  - Learning, strictly local, after each word: instar  w_jc += eta * y_j * (a_c - w_jc)  with y_j = min(1, n_j / y_ref)
    (n_j the cell's own spike count; keeps sum_c w_jc = 1), and homeostasis  b_j += eta_h * (target - n_j).
Output: spike counts (W, 254) per word, and each cell's input drive (diagnostics only).
"""

import numpy as np
import mlx.core as mx

from .neurons import build_hh_lut, pyr_resting_state, pv_resting_state
from .cortex import _STM_HEADER

NE_F = 254
NI_F = 64
TG_F = 320          # >= 254 + 64, a multiple of 32
N_IN_F = 800
E_SLEN_F = 9        # Vs, Vd, m, h, n, pM, gG, OU input fluctuation x, RNG state
I_SLEN_F = 4        # V, h, n, gA

_FEATURE_SOURCE = """
    const uint tid = thread_position_in_threadgroup.x;
    const device float4* lut4 = (const device float4*)lut;
    const bool isE  = tid < (uint)NE;
    const bool isPV = (tid >= (uint)NE && tid < (uint)(NE + NI));

    threadgroup atomic_int nE_at[4];
    threadgroup atomic_int nI_at[4];

    const int W       = iprm[0];
    const int n_steps = iprm[1];
    const int learn   = iprm[2];
    const float dt     = fprm[0];
    const float dA     = fprm[1];
    const float dG     = fprm[2];
    const float w_ei   = fprm[3];
    const float w_ie   = fprm[4];
    const float I_bg_e = fprm[5];
    const float I_bg_i = fprm[6];
    const float g_in   = fprm[7];
    const float eta_w  = fprm[8];
    const float eta_h  = fprm[9];
    const float target = fprm[10];
    const float y_ref  = fprm[11];
    const float b_min  = fprm[12];
    const float b_max  = fprm[13];
    const float g_ff   = fprm[14];   // feedforward input -> PV drive per unit total input activity
    const float d_rise = fprm[15];   // exp(-dt / tau_rise): input conductance rises over the word's first ms
    const float d_ou   = fprm[16];   // exp(-dt / tau_AMPA): input fluctuation (diffusion limit of Poisson input)
    const float cv_in  = fprm[17];   // its coefficient of variation
    const int cos_drive = iprm[3];   // 1: drive = cosine(w_j, a) (bounded match); 0: N_in * (w_j . a)
    const float s_ou   = sqrt(max(0.0f, 1.0f - d_ou * d_ou));

    float Vs = -65.0f, Vd = -65.0f, m = 0.015f, h = 0.99f, n = 0.03f, pM = 0.005f;
    float gG = 0.0f, gAi = 0.0f, bias = 0.0f, x_ou = 0.0f;
    uint rng_st = 0u;
    if (isE) {
        int o = (int)tid * 9;
        Vs = st_in[o + 0]; Vd = st_in[o + 1]; m = st_in[o + 2]; h = st_in[o + 3];
        n  = st_in[o + 4]; pM = st_in[o + 5]; gG = st_in[o + 6];
        x_ou = st_in[o + 7]; rng_st = as_type<uint>(st_in[o + 8]);
        bias = bias_in[tid];
        for (int c = 0; c < NIN; c++) W_out[tid * NIN + c] = W_in[tid * NIN + c];
    } else if (isPV) {
        int o = NE * 9 + (int)(tid - NE) * 4;
        Vs = st_in[o + 0]; h = st_in[o + 1]; n = st_in[o + 2]; gAi = st_in[o + 3];
    }

    if (tid == 0) {
        for (int k = 0; k < 4; k++) {
            atomic_store_explicit(&nE_at[k], 0, memory_order_relaxed);
            atomic_store_explicit(&nI_at[k], 0, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int s_idx = 0;

    for (int w = 0; w < W; w++) {
        float drv = 0.0f;
        float a_sum = 0.0f;
        if (isE) {
            float ww = 0.0f, aa = 0.0f;
            for (int c = 0; c < NIN; c++) {
                float a = a_in[w * NIN + c];
                float wv = W_out[tid * NIN + c];
                drv = fma(wv, a, drv);
                ww = fma(wv, wv, ww);
                aa = fma(a, a, aa);
                a_sum += a;
            }
            drv = (cos_drive == 1) ? drv / sqrt(ww * aa + 1e-20f) : drv * (float)NIN;
        }
        // a_sum is the input layer's total activity, the same for every PV cell (feedforward inhibition)
        float a_tot = 0.0f;
        if (isPV) { for (int c = 0; c < NIN; c++) a_tot += a_in[w * NIN + c]; }
        const float gA_full = g_in * drv;
        float rise = 0.0f;
        int spk_cnt = 0;

        for (int s = 0; s < n_steps; s++) {
            int cur = s_idx & 3;
            int clr = (s_idx + 2) & 3;  // never the slot slower threads may still be reading
            if (tid == 0) {
                atomic_store_explicit(&nE_at[clr], 0, memory_order_relaxed);
                atomic_store_explicit(&nI_at[clr], 0, memory_order_relaxed);
            }
            rise = 1.0f - (1.0f - rise) * d_rise;
            if (isE) {
                gG *= dG;
                rng_st = rng_st * 1664525u + 1013904223u;
                float u_a = (float)(rng_st >> 8) * (1.0f / 16777216.0f);
                rng_st = rng_st * 1664525u + 1013904223u;
                float u_b = (float)(rng_st >> 8) * (1.0f / 16777216.0f);
                x_ou = x_ou * d_ou + s_ou * ((u_a + u_b - 1.0f) * 2.4494897f);
                float gA_now = gA_full * rise * max(0.0f, 1.0f + cv_in * x_ou);
                float Vp = Vs;
                pyr_step_mid_can(lut4, Vs, Vd, m, h, n, pM, I_bg_e + bias, 0.0f, gA_now, 0.0f, gG, 0.0f, dt);
                if (Vp < SPK_TH && Vs >= SPK_TH) {
                    atomic_fetch_add_explicit(&nE_at[cur], 1, memory_order_relaxed);
                    spk_cnt++;
                }
            } else if (isPV) {
                gAi *= dA;
                float Vp = Vs;
                pv_step_tpl<1>(lut4, Vs, h, n, I_bg_i + g_ff * a_tot * rise, gAi, dt);
                if (Vp < SPK_TH && Vs >= SPK_TH) {
                    atomic_fetch_add_explicit(&nI_at[cur], 1, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int nEs = atomic_load_explicit(&nE_at[cur], memory_order_relaxed);
            int nIs = atomic_load_explicit(&nI_at[cur], memory_order_relaxed);
            if (isE && nIs > 0) gG += (float)nIs * w_ie;
            else if (isPV && nEs > 0) gAi += (float)nEs * w_ei;
            s_idx++;
        }
        if (isE) {
            out_cnt[w * NE + tid] = (float)spk_cnt;
            out_drv[w * NE + tid] = drv;
            if (learn == 1 && a_sum > 0.0f) {
                float y = min(1.0f, (float)spk_cnt / y_ref);
                if (y > 0.0f) {
                    float k = eta_w * y;
                    for (int c = 0; c < NIN; c++) {
                        float wv = W_out[tid * NIN + c];
                        W_out[tid * NIN + c] = wv + k * (a_in[w * NIN + c] - wv);
                    }
                }
                bias = clamp(bias + eta_h * (target - (float)spk_cnt), b_min, b_max);
            }
        }
    }

    if (isE) {
        int o = (int)tid * 9;
        st_out[o + 0] = Vs; st_out[o + 1] = Vd; st_out[o + 2] = m; st_out[o + 3] = h;
        st_out[o + 4] = n;  st_out[o + 5] = pM; st_out[o + 6] = gG;
        st_out[o + 7] = x_ou; st_out[o + 8] = as_type<float>(rng_st);
        bias_out[tid] = bias;
    } else if (isPV) {
        int o = NE * 9 + (int)(tid - NE) * 4;
        st_out[o + 0] = Vs; st_out[o + 1] = h; st_out[o + 2] = n; st_out[o + 3] = gAi;
    }
"""

_FEATURE_KERNEL = mx.fast.metal_kernel(
    name="hh_glove_feature_layer_v1",
    input_names=["lut", "iprm", "fprm", "st_in", "W_in", "bias_in", "a_in"],
    output_names=["st_out", "W_out", "bias_out", "out_cnt", "out_drv"],
    source=_FEATURE_SOURCE,
    header=_STM_HEADER,
)

# Chosen on the F1 check (2,000 words) and its stability over all 16,000 training words (docs/EVIDENCE.md).
DEFAULT_PARAMS = dict(
    word_ms=150.0,                  # each word lasts 150 ms, as in every other area (15 x 10 ms bins)
    w_ei=0.014, w_ie=0.003,         # E -> PV and PV -> E per spike
    I_bg_e=0.40, I_bg_i=0.14,
    g_in=0.06, cv_in=0.2,           # input conductance per unit drive; its fluctuation (diffusion limit of Poisson input)
    g_ff=1.0, tau_rise=5.0,         # feedforward inhibition (input -> PV) and the input's rise time
    p_conn=0.03, w_sigma=1.0,       # sparse log-normal initial wiring
    eta_w=0.05, y_ref=6.0,          # instar rate; spikes per word for a full-size update
    # Homeostasis toward `target` spikes per word (the sparse state F1 measures). The bias cap keeps a cell that wins
    # nothing below rheobase: with a cap near it, starved cells drifted up together and the layer burst as one.
    eta_h=0.004, target=0.12, b_min=-3.0, b_max=2.5, b_init=1.0,
    cos_drive=0,                    # 1: cosine-normalised drive (tried, not used)
)


class FeatureLayer:
    def __init__(self, dt: float = 0.10, seed: int = 49, **params):
        self.dt = float(dt)
        self.seed = int(seed)
        self.prm = dict(DEFAULT_PARAMS); self.prm.update(params)
        self.lut = mx.array(build_hh_lut(dt))
        # Sparse log-normal initial wiring (each cell starts connected to ~p_conn of the input cells), so cells differ
        # in drive from the start; rows sum to 1 as the instar rule keeps them.
        rng = np.random.default_rng(self.seed)
        W = rng.lognormal(0.0, self.prm["w_sigma"], size=(NE_F, N_IN_F)) * (rng.random((NE_F, N_IN_F)) < self.prm["p_conn"])
        W[W.sum(axis=1) == 0, 0] = 1.0
        self.W = (W / W.sum(axis=1, keepdims=True)).astype(np.float32)
        self.bias = np.full(NE_F, self.prm["b_init"], dtype=np.float32)
        self.reset_state()

    def reset_state(self):
        Vs0, Vd0, m0, h0, n0, pM0 = pyr_resting_state()
        Vpv0, hpv0, npv0 = pv_resting_state()
        st = np.zeros(NE_F * E_SLEN_F + NI_F * I_SLEN_F, dtype=np.float32)
        for i in range(NE_F):
            st[i * 9:i * 9 + 7] = (Vs0, Vd0, m0, h0, n0, pM0, 0.0)
            seed_u32 = np.uint32(((i + 1) * 747796405 + self.seed * 2654435761) & 0xFFFFFFFF)
            st[i * 9 + 8] = seed_u32.view(np.float32)
        for j in range(NI_F):
            o = NE_F * 9 + j * 4
            st[o:o + 4] = (Vpv0, hpv0, npv0, 0.0)
        self.st = mx.array(st)

    MAX_STEPS_PER_DISPATCH = 7680   # 256 words x 30 ms, the FEF kernel's length (longer dispatches hit the GPU watchdog)

    def run(self, a: np.ndarray, learn: bool, keep_state: bool = True):
        """a: (W, 800) input-pool activities. Returns (counts, drive), each (W, 254). keep_state=False runs the same
        cells from their current state without advancing it (used for replay); learning is then not allowed.
        Long inputs are run in consecutive dispatches that hand state, weights and biases on (one continuous stream)."""
        assert keep_state or not learn
        a = np.ascontiguousarray(a, dtype=np.float32)
        p = self.prm
        n_steps = int(round(p["word_ms"] / self.dt))
        per = max(1, self.MAX_STEPS_PER_DISPATCH // n_steps)
        from .neurons import SYN_PARAMS
        fprm = mx.array(np.array([
            self.dt, np.exp(-self.dt / SYN_PARAMS.tau_AMPA), np.exp(-self.dt / SYN_PARAMS.tau_GABA),
            p["w_ei"], p["w_ie"], p["I_bg_e"], p["I_bg_i"], p["g_in"],
            p["eta_w"], p["eta_h"], p["target"], p["y_ref"], p["b_min"], p["b_max"],
            p["g_ff"], np.exp(-self.dt / p["tau_rise"]), np.exp(-self.dt / SYN_PARAMS.tau_AMPA), p["cv_in"],
        ], dtype=np.float32))
        st, W_cur, b_cur = self.st, mx.array(self.W.reshape(-1)), mx.array(self.bias)
        cnts, drvs = [], []
        for i in range(0, len(a), per):
            ai = a[i:i + per]
            Wn = len(ai)
            iprm = mx.array(np.array([Wn, n_steps, 1 if learn else 0, int(p["cos_drive"])], dtype=np.int32))
            st, W_new, b_new, cnt, drv = _FEATURE_KERNEL(
                inputs=[self.lut, iprm, fprm, st, W_cur, b_cur, mx.array(ai.reshape(-1))],
                grid=(TG_F, 1, 1), threadgroup=(TG_F, 1, 1),
                template=[("NE", NE_F), ("NI", NI_F), ("NIN", N_IN_F)],
                output_shapes=[self.st.shape, (NE_F * N_IN_F,), (NE_F,), (Wn, NE_F), (Wn, NE_F)],
                output_dtypes=[mx.float32] * 5,
            )
            mx.eval(st, W_new, b_new, cnt, drv)
            if learn:
                W_cur, b_cur = W_new, b_new
            cnts.append(np.array(cnt, dtype=np.float32)); drvs.append(np.array(drv, dtype=np.float32))
        if keep_state:
            self.st = st
            if learn:
                self.W = np.array(W_cur, dtype=np.float32).reshape(NE_F, N_IN_F)
                self.bias = np.array(b_cur, dtype=np.float32)
        return np.concatenate(cnts), np.concatenate(drvs)
