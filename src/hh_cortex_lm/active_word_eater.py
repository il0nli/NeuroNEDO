"""Experiment 21: Active "Word-Eating" Attention — Thalamic/Striatal Input Gate & FEF/Pulvinar Covert Saccades.

Biophysically faithful continuous dt = 0.10 ms Hodgkin-Huxley (HH) + Wang-Buzsaki PV active attention
module giving the cortical language model TWO learned, 100% causal, zero-softmax word-selection mechanisms:

  1. Thalamic / Basal Ganglia (D1-Go / D2-NoGo) + Cholinergic Surprise Input Gate (PBWM, O'Reilly & Frank 2006):
       - Learns which incoming words are worth "eating" (gating into Anterior I_CAN & PFC-SemWM) vs. ignoring.
       - Combines live Area 3 prediction surprise PE_bar[w] (ACh/NE neuromodulator) with learned Striatal
         D1-Go vs. D2-NoGo weights updated via 3-factor Dopaminergic RPE (when a gated word later contributes
         to predicting a future target word, D1-Go strengthens; otherwise D2-NoGo strengthens).
       - Zero word-type labels: autonomously discovers high Go-gate for salient story entities ("lily",
         "girl", "timmy", "boy", "dog", "park") and low Go-gate for predictable function words ("the", "a", "was").

  2. FEF / Pulvinar Spiking Covert Regressive Saccade Controller (32 HH Pyramidal + 8 Wang-Buzsaki PV):
       - Maintains a strictly causal visible-story buffer of up to 32 eaten past words (cleared at <eos>,
         ZERO future lookahead).
       - At each word's pre-onset predictive window, computes Pulvinar semantic resonance between ATL-Pred-96's
         top-down query q_pred(t) (via learned 3-factor W_pulv[96, 96] initialized near I_96) and each visible
         past word's emergent ATL-96 concept tag h_u, plus D1-Go salience and gentle recency.
       - All 32 FEF slot neurons compete via explicit continuous dt=0.10 ms HH + PV WTA lateral inhibition
         for 50 ms; winning FEF neuron(s) trigger a covert regressive saccade ("re-eating") onto past word u*,
         re-injecting u*'s fresh sensory + emergent concept drive directly into Area 3 Branch 9!
"""

import numpy as np
import mlx.core as mx

from .neurons import SYN_PARAMS, build_hh_lut, pyr_resting_state, pv_resting_state
from .cortex import _STM_HEADER

N_SLOTS_FEF = 32
NI_FEF = 8
TG_FEF = 64  # >= 32 + 8 = 40 (2 SIMD groups)


_FEF_WTA_SOURCE = """
    // Persistent Continuous-Time Spiking FEF/Pulvinar WTA Circuit (32 HH + 8 PV = 40 threads in ONE threadgroup!)
    // Includes biophysical potassium Inhibition of Return (IOR: tau_a = 900 ms, g_adapt = 0.045 * a_u, E_K)
    // so FEF dynamically shifts covert attention across story entities instead of fixating on one slot!
    const uint tid = thread_position_in_threadgroup.x;
    const device float4* lut4 = (const device float4*)lut;
    const bool isE  = tid < (uint)NE;
    const bool isPV = (tid >= (uint)NE && tid < (uint)(NE + NI));

    threadgroup atomic_int nE_at[4];
    threadgroup atomic_int nI_at[4];

    const int W       = iprm[0];
    const int n_steps = iprm[1];  // 30 ms / 0.10 ms = 300 steps per word (physically causal inside pre-window!)
    const float dt    = fprm[0];
    const float dA    = fprm[1];
    const float dG    = fprm[2];
    const float w_ei  = fprm[3];
    const float w_ie  = fprm[4];
    const float I_bg_e = fprm[5];
    const float I_bg_i = fprm[6];
    const float d_ior   = fprm[7];  // exp(-dt / 900.0 ms)
    const float g_ior_m = fprm[8];  // 0.045 mS/cm^2 potassium IOR conductance

    float Vs = -65.0f, m = 0.015f, h = 0.99f, n = 0.03f, pM = 0.005f;
    float gG = 0.0f, gAi = 0.0f, a_ior = 0.0f;
    if (isE) {
        Vs = st_in[tid * 7 + 0]; m = st_in[tid * 7 + 1]; h = st_in[tid * 7 + 2];
        n  = st_in[tid * 7 + 3]; pM = st_in[tid * 7 + 4]; gG = st_in[tid * 7 + 5];
        a_ior = st_in[tid * 7 + 6];
    } else if (isPV) {
        uint j = tid - NE;
        int o = NE * 7 + (int)j * 4;
        Vs = st_in[o + 0]; h = st_in[o + 1]; n = st_in[o + 2]; gAi = st_in[o + 3];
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

    const float dt_h = 0.5f * dt;
    const float d_ior_gap = metal::fast::exp(-120.0f / 900.0f);
    int s_idx = 0;

    for (int w = 0; w < W; w++) {
        if (is_eos_arr[w] == 1) {
            if (isE) { gG = 0.0f; a_ior = 0.0f; }
            else if (isPV) { gAi = 0.0f; }
        } else if (isE) {
            a_ior *= d_ior_gap;
        }
        float I_drive = isE ? slot_drive[w * NE + tid] : 0.0f;
        int spk_cnt = 0;

        for (int s = 0; s < n_steps; s++) {
            int cur = s_idx & 3;
            int clr = (s_idx + 2) & 3;  // never the slot slower threads may still be reading
            if (tid == 0) {
                atomic_store_explicit(&nE_at[clr], 0, memory_order_relaxed);
                atomic_store_explicit(&nI_at[clr], 0, memory_order_relaxed);
            }
            if (isE) {
                gG *= dG;
                a_ior *= d_ior;
                float g_ad = g_ior_m * a_ior;
                float Is = I_bg_e + I_drive;
            float Vs0 = Vs, m0 = m, h0 = h, n0 = n, pM0 = pM;
            float pos0 = clamp((Vs0 - LUT_VMIN) * LUT_INV_DV, 0.0f, (float)(LUT_N - 1) - 1e-4f);
            int i0 = (int)pos0; float f0 = pos0 - (float)i0; int idx0 = i0 * 4;
            float4 u0 = mix(lut4[idx0], lut4[idx0 + 4], f0);
            float4 u1 = mix(lut4[idx0 + 1], lut4[idx0 + 5], f0);
            float mp0 = m0 + (u0.x - m0) * u0.y;
            float hp0 = h0 + (u0.z - h0) * u0.w;
            float np0 = n0 + (u1.x - n0) * u1.y;
            float pp0 = pM0 + (u1.z - pM0) * u1.w;
            float gNa0 = PYR_GNA * mp0 * mp0 * mp0 * hp0;
            float gK0  = PYR_GK * np0 * np0 * np0 * np0;
            float gM0  = PYR_GM * pp0;
            float gtot0 = gNa0 + gK0 + gM0 + g_ad + PYR_GLS + gG;
            float Vinf0 = (gNa0 * PYR_ENA + (gK0 + gM0 + g_ad) * PYR_EK + PYR_GLS * PYR_EL + gG * E_GABA + Is) / gtot0;
            float Vs_mid = Vinf0 + (Vs0 - Vinf0) * metal::fast::exp(-dt_h * gtot0);

            float pos1 = clamp((Vs_mid - LUT_VMIN) * LUT_INV_DV, 0.0f, (float)(LUT_N - 1) - 1e-4f);
            int i1 = (int)pos1; float f1 = pos1 - (float)i1; int idx1 = i1 * 4;
            float4 w0 = mix(lut4[idx1], lut4[idx1 + 4], f1);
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
            float gtot1 = gNa1 + gK1 + gM1 + g_ad + PYR_GLS + gG;
            float Vinf1 = (gNa1 * PYR_ENA + (gK1 + gM1 + g_ad) * PYR_EK + PYR_GLS * PYR_EL + gG * E_GABA + Is) / gtot1;
            Vs = Vinf1 + (Vs0 - Vinf1) * metal::fast::exp(-dt * gtot1);
            if (Vs0 < SPK_TH && Vs >= SPK_TH) {
                atomic_fetch_add_explicit(&nE_at[cur], 1, memory_order_relaxed);
                a_ior += 0.35f * (1.0f - a_ior);
                spk_cnt++;
            }
        } else if (isPV) {
            gAi *= dA;
            float Vp = Vs;
            pv_step_tpl<1>(lut4, Vs, h, n, I_bg_i, gAi, dt);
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
            out_fef_spk[w * NE + tid] = (float)spk_cnt;
        }
    }

    if (isE) {
        st_out[tid * 7 + 0] = Vs; st_out[tid * 7 + 1] = m; st_out[tid * 7 + 2] = h;
        st_out[tid * 7 + 3] = n;  st_out[tid * 7 + 4] = pM; st_out[tid * 7 + 5] = gG;
        st_out[tid * 7 + 6] = a_ior;
    } else if (isPV) {
        uint j = tid - NE;
        int o = NE * 7 + (int)j * 4;
        st_out[o + 0] = Vs; st_out[o + 1] = h; st_out[o + 2] = n; st_out[o + 3] = gAi;
    }
"""


_FEF_WTA_KERNEL = mx.fast.metal_kernel(
    name="hh_fef_saccade_wta_ior_v2",
    input_names=["lut", "iprm", "fprm", "st_in", "slot_drive", "is_eos_arr"],
    output_names=["st_out", "out_fef_spk"],
    source=_FEF_WTA_SOURCE,
    header=_STM_HEADER,
)


class ActiveWordEater:
    """Learned Basal Ganglia (D1-Go/D2-NoGo) + ACh Surprise Input Gate & FEF/Pulvinar Covert Regressive Saccades."""

    def __init__(self, vocab_size: int = 256, n_concept: int = 96, dt: float = 0.10, seed: int = 21):
        self.vocab_size = int(vocab_size)
        self.n_concept = int(n_concept)
        self.dt = float(dt)
        self.seed = int(seed)
        self.lut = mx.array(build_hh_lut(dt))
        self.reset_state(reset_weights=True)

    def reset_state(self, reset_weights: bool = False):
        # Strictly causal visible-story buffer (cleared at <eos>, max 32 eaten words!)
        self.buf_words = []       # list[int] of eaten word IDs in current story (code mode: most active code channel)
        self.buf_steps = []       # list[int] of word clock indices when eaten
        self.buf_codes = []       # code mode (Exp 49): list of (vocab,) codes of the buffered words
        self.buf_clock = 0
        self.e_bg = np.zeros(self.vocab_size, dtype=np.float32)  # Striatal eligibility trace within story
        self.fast_hab = np.ones(self.vocab_size, dtype=np.float32)
        st = np.zeros(N_SLOTS_FEF * 7 + NI_FEF * 4, dtype=np.float32)
        for i in range(N_SLOTS_FEF):
            st[i * 7 + 0] = -65.0; st[i * 7 + 1] = 0.015; st[i * 7 + 2] = 0.99; st[i * 7 + 3] = 0.03; st[i * 7 + 4] = 0.005
        for j in range(NI_FEF):
            o = N_SLOTS_FEF * 7 + j * 4
            st[o + 0] = -64.0; st[o + 1] = 0.78; st[o + 2] = 0.09
        self.fef_st = mx.array(st)
        mx.eval(self.fef_st)

        if reset_weights:
            # Uniform initial D1-Go / D2-NoGo & surprise baseline (ZERO word-type labels!)
            self.g_d1 = np.full(self.vocab_size, 0.50, dtype=np.float32)
            self.g_d2 = np.full(self.vocab_size, 0.50, dtype=np.float32)
            self.pe_bar = np.full(self.vocab_size, 0.65, dtype=np.float32)
            self.r_base = 0.08  # Running dopaminergic RPE baseline (zero-centered TD/Schultz RPE!)
            # Learned Pulvinar query-to-concept resonance matrix W_pulv[n_concept, n_concept] (starts at 0.6*I + tiny random!)
            rng = np.random.default_rng(self.seed + 303)
            self.W_pulv = (0.60 * np.eye(self.n_concept, dtype=np.float32)
                           + rng.uniform(0.0, 0.03, size=(self.n_concept, self.n_concept)).astype(np.float32))

    # Code mode (Exp 49): per-word quantities are code-weighted sums over the code channels, and a per-word update moves
    # each active channel c to (1 - a_c) * x_c + a_c * target (exactly the word-mode update when the code is one-hot).
    @staticmethod
    def _val(arr: np.ndarray, code: np.ndarray):
        return np.dot(code, arr)

    @staticmethod
    def _blend(arr: np.ndarray, code: np.ndarray, target) -> None:
        on = code > 0
        a = code[on]
        arr[on] = (1.0 - a) * arr[on] + a * np.float32(target)

    def compute_eat_gains(self, word_ids: np.ndarray, use_striatal_gate: bool = True, codes: np.ndarray | None = None) -> np.ndarray:
        """Compute strictly causal thalamic 'eat' gain per word in chunk (replaces/augments passive habituation!).

        codes: optional (W, vocab) per-position codes (Exp 49); word_ids are then only flags (0, 1, > 1)."""
        W = len(word_ids)
        gains = np.ones(W, dtype=np.float32)
        rec = float(1.0 - np.exp(-0.15 / 32.0))  # 32s chronic sensory adaptation prevents boilerplate ('once','time') re-entry across stories!
        if codes is not None:
            codes = np.asarray(codes, dtype=np.float32)
            for wi in range(W):
                self.fast_hab += rec * (1.0 - self.fast_hab)
                if int(word_ids[wi]) <= 1:
                    gains[wi] = 0.0
                    continue
                a = codes[wi]
                fh = float(self._val(self.fast_hab, a))
                if use_striatal_gate:
                    go_net = float(np.clip(0.55 + (self._val(self.g_d1, a) - self._val(self.g_d2, a)), 0.05, 1.25))
                    surp = float(np.clip(self._val(self.pe_bar, a), 0.08, 1.00))
                    g_val = float(np.clip((0.55 * go_net + 0.45 * surp) * (0.28 + 0.72 * fh), 0.05, 1.15))
                else:
                    g_val = fh
                gains[wi] = g_val
                self._blend(self.fast_hab, a, max(0.05, fh * 0.42))
            return gains
        for wi in range(W):
            self.fast_hab += rec * (1.0 - self.fast_hab)
            wid = int(word_ids[wi])
            if wid <= 1:
                gains[wi] = 0.0
                continue
            fh = float(self.fast_hab[wid])
            if use_striatal_gate:
                # Basal Ganglia Go - NoGo + Cholinergic Surprise PE_bar[wid]!
                go_net = float(np.clip(0.55 + (self.g_d1[wid] - self.g_d2[wid]), 0.05, 1.25))
                surp = float(np.clip(self.pe_bar[wid], 0.08, 1.00))
                g_val = float(np.clip((0.55 * go_net + 0.45 * surp) * (0.28 + 0.72 * fh), 0.05, 1.15))
            else:
                g_val = fh
            gains[wi] = g_val
            self.fast_hab[wid] = max(0.05, fh * 0.42)
        return gains

    def run_saccade_chunk(
        self,
        word_ids: np.ndarray,
        eat_gains: np.ndarray,
        pred_queries: np.ndarray,   # (W, n_concept) ATL-Pred-96 pre-window firing vector!
        W_sens_np: np.ndarray,      # (vocab, n_concept) emergent ATL-96 concept matrix!
        eat_threshold: float = 0.46,
        random_saccades: bool = False,
        recency_weight: float = 0.25,
        codes: np.ndarray | None = None,
        keys: np.ndarray | None = None,
    ):
        """Run 50 ms spiking FEF/Pulvinar WTA covert regressive saccades for all W words in parallel on Metal!

        Returns:
            sacc_word_ids: (W, 2) top-2 re-foveated past word IDs (-1 if none)
            sacc_weights:  (W, 2) normalized spiking FEF weights in [0, 1]
            sacc_logs:     list[dict] per-word telemetry (buf_words, winner word, FEF spikes)
        """
        W = len(word_ids)
        code_mode = codes is not None
        if code_mode:
            codes = np.asarray(codes, dtype=np.float32)
            snap_buf_codes = [None] * W
        slot_drive = np.full((W, N_SLOTS_FEF), -4.0, dtype=np.float32)  # unused slots strongly hyperpolarized
        snap_buf_words = np.full((W, N_SLOTS_FEF), -1, dtype=np.int32)
        q_norm = pred_queries / (np.linalg.norm(pred_queries, axis=1, keepdims=True) + 1e-5)
        # Project top-down queries through learned Pulvinar resonance matrix W_pulv!
        q_pulv = q_norm @ self.W_pulv  # (W, n_concept)
        W_s_norm = W_sens_np / (np.linalg.norm(W_sens_np, axis=1, keepdims=True) + 1e-5)
        rng_r = np.random.default_rng(self.seed + self.buf_clock)

        for wi in range(W):
            wid = int(word_ids[wi])
            # 1) BEFORE wid arrives, run Pulvinar resonance over strictly PAST eaten words in current story!
            n_b = len(self.buf_words)
            if n_b > 0 and wid > 1:
                qv = q_pulv[wi]
                q_has = float(np.linalg.norm(qv)) > 1e-4
                raw_sc = np.zeros(n_b, dtype=np.float32)
                if code_mode:
                    snap_buf_codes[wi] = list(self.buf_codes)
                for s in range(n_b):
                    u = self.buf_words[s]
                    snap_buf_words[wi, s] = u
                    if random_saccades:
                        raw_sc[s] = float(rng_r.uniform(0.0, 1.0))
                    elif code_mode:
                        cu = self.buf_codes[s]
                        hu = cu @ W_sens_np
                        res = float(np.dot(qv, hu / (np.linalg.norm(hu[None, :], axis=1, keepdims=True)[0] + 1e-5))) if q_has else 0.0
                        sal = float(np.clip(0.5 + (self._val(self.g_d1, cu) - self._val(self.g_d2, cu)), 0.1, 1.2))
                    else:
                        res = float(np.dot(qv, W_s_norm[u])) if q_has else 0.0
                        sal = float(np.clip(0.5 + (self.g_d1[u] - self.g_d2[u]), 0.1, 1.2))
                    if not random_saccades:
                        age = max(1, self.buf_clock - self.buf_steps[s])
                        rec_b = recency_weight / (1.0 + 0.08 * age)
                        raw_sc[s] = 3.20 * res + 0.80 * sal + rec_b
                # Divisive cortical contrast normalization (Carandini & Heeger 2012):
                # keeps top resonant slot cleanly suprathreshold (3-5 spikes) while PV suppresses runners-up (zero ties!)
                if n_b == 1:
                    slot_drive[wi, 0] = 3.80
                else:
                    mu, sd = float(raw_sc.mean()), float(raw_sc.std()) + 1e-4
                    z = (raw_sc - mu) / sd
                    slot_drive[wi, :n_b] = np.clip(1.40 + 1.50 * z, -2.0, 4.80)

            # 2) AFTER wid arrives, update causal visible-story buffer (eat salient words; clear on <eos>!)
            key = int(keys[wi]) if code_mode else wid
            if wid == 1:
                self.buf_words.clear()
                self.buf_steps.clear()
                self.buf_codes.clear()
            elif wid > 1 and eat_gains[wi] >= eat_threshold:
                # Deduplicate: refresh recency if already in buffer, else append (rolling 32-word window)
                if key in self.buf_words:
                    idx_u = self.buf_words.index(key)
                    self.buf_steps[idx_u] = self.buf_clock
                    if code_mode:
                        self.buf_codes[idx_u] = codes[wi].copy()
                else:
                    if len(self.buf_words) >= N_SLOTS_FEF:
                        self.buf_words.pop(0); self.buf_steps.pop(0)
                        if code_mode:
                            self.buf_codes.pop(0)
                    self.buf_words.append(key)
                    self.buf_steps.append(self.buf_clock)
                    if code_mode:
                        self.buf_codes.append(codes[wi].copy())
            self.buf_clock += 1

        # Launch persistent continuous-time FEF/Pulvinar HH+PV+IOR threadgroup (30 ms/word = physically causal inside pre-window!)
        dt = self.dt
        n_steps = int(round(30.0 / dt))
        iprm = mx.array(np.array([W, n_steps], dtype=np.int32))
        fprm = mx.array(np.array([
            dt,
            np.exp(-dt / SYN_PARAMS.tau_AMPA),
            np.exp(-dt / SYN_PARAMS.tau_GABA),
            0.014, 0.046,
            0.40, 0.14,
            np.exp(-dt / 900.0),  # 900 ms potassium IOR decay
            0.045,                # potassium IOR conductance (mS/cm^2)
        ], dtype=np.float32))
        is_eos_arr = (np.asarray(word_ids, dtype=np.int32) == 1).astype(np.int32)
        self.fef_st, fef_spk_mx = _FEF_WTA_KERNEL(
            inputs=[self.lut, iprm, fprm, self.fef_st, mx.array(slot_drive.reshape(-1)), mx.array(is_eos_arr)],
            grid=(TG_FEF, 1, 1), threadgroup=(TG_FEF, 1, 1),
            template=[("NE", N_SLOTS_FEF), ("NI", NI_FEF), ("TG", TG_FEF)],
            output_shapes=[self.fef_st.shape, (W, N_SLOTS_FEF)],
            output_dtypes=[mx.float32, mx.float32],
        )
        mx.eval(self.fef_st, fef_spk_mx)
        fef_spk = np.array(fef_spk_mx, dtype=np.float32)

        sacc_w = np.full((W, 2), -1, dtype=np.int32)
        sacc_v = np.zeros((W, 2), dtype=np.float32)
        sacc_c = np.zeros((W, 2, self.vocab_size), dtype=np.float32) if code_mode else None
        for wi in range(W):
            row = fef_spk[wi]
            top2 = np.argsort(-row)[:2]
            for j, sl in enumerate(top2):
                if row[sl] >= 1.0 and snap_buf_words[wi, sl] > 1:
                    sacc_w[wi, j] = snap_buf_words[wi, sl]
                    sacc_v[wi, j] = float(np.clip(row[sl] / 3.0, 0.0, 1.0))
                    if code_mode:
                        sacc_c[wi, j] = snap_buf_codes[wi][sl]
        if code_mode:
            self.last_sacc_codes = sacc_c   # (W, 2, vocab): codes of the re-foveated words
        return sacc_w, sacc_v

    def update_three_factor_plasticity(
        self,
        word_ids: np.ndarray,
        eat_gains: np.ndarray,
        rate_scores: np.ndarray,    # (W, vocab) Area 3 predictive firing scores!
        sacc_w: np.ndarray,         # (W, 2) re-foveated words
        sacc_v: np.ndarray,         # (W, 2) FEF spike strengths
        pred_queries: np.ndarray,   # (W, n_concept)
        W_sens_np: np.ndarray,      # (vocab, n_concept)
        eat_threshold: float = 0.46,
        codes: np.ndarray | None = None,
        keys: np.ndarray | None = None,
        p_true_ext: np.ndarray | None = None,
    ):
        """Local 3-factor Dopaminergic RPE update for Striatal D1-Go/D2-NoGo + Pulvinar W_pulv!

        Code mode (Exp 49): codes (W, vocab) and keys (most active channel) per position; the saccade codes come from
        the last run_saccade_chunk. p_true_ext (W,), if given, replaces the decoded word probability (embedding output)."""
        W = len(word_ids)
        if codes is not None:
            return self._plasticity_codes(word_ids, eat_gains, rate_scores, sacc_v, pred_queries, W_sens_np, eat_threshold,
                                          np.asarray(codes, dtype=np.float32), keys, p_true_ext)
        q_norm = pred_queries / (np.linalg.norm(pred_queries, axis=1, keepdims=True) + 1e-5)
        W_s_norm = W_sens_np / (np.linalg.norm(W_sens_np, axis=1, keepdims=True) + 1e-5)
        dec_e = float(np.exp(-1.0 / 14.0))

        for wi in range(W):
            wid = int(word_ids[wi])
            if wid == 1:
                self.e_bg[:] = 0.0
                continue
            if wid == 0:
                continue

            # Compute Area 3 prediction probability & surprise PE(t) = 1 - p_pred(wid)
            sc = np.maximum(rate_scores[wi, 1:], 0.0) + 0.015
            p_true = float(sc[wid - 1] / sc.sum())
            pe = 1.0 - p_true

            # 1) Update local word surprise EMA PE_bar[wid] (ACh/NE surprise detector!)
            self.pe_bar[wid] += 0.04 * (pe - self.pe_bar[wid])

            # 2) Homeostatic Three-factor Striatal D1-Go / D2-NoGo update (zero saturation over 80k+ words!):
            rpe = p_true - self.r_base
            self.r_base += 0.005 * (p_true - self.r_base)
            active_e = self.e_bg > 0.05
            if np.any(active_e):
                if rpe > 0.02 and pe > 0.45:
                    da_pos = min(0.6, rpe * 2.5)
                    self.g_d1[active_e] = np.clip(self.g_d1[active_e] + 0.006 * da_pos * self.e_bg[active_e], 0.05, 0.95)
                elif rpe < -0.01:
                    da_neg = min(0.4, -rpe * 2.0)
                    self.g_d2[active_e] = np.clip(self.g_d2[active_e] + 0.003 * da_neg * self.e_bg[active_e], 0.05, 0.95)

            # 3) Bidirectional Three-factor Pulvinar W_pulv update (LTP on positive RPE, LTD on negative RPE, Dale's law >= 0!)
            if sacc_w[wi, 0] > 1 and sacc_v[wi, 0] > 0.1:
                u0 = int(sacc_w[wi, 0])
                rpe_s = float(np.clip(rpe, -0.20, 0.35))
                if abs(rpe_s) > 0.01:
                    self.W_pulv += 0.0045 * rpe_s * sacc_v[wi, 0] * np.outer(q_norm[wi], W_s_norm[u0])
                    np.clip(self.W_pulv, 0.0, 1.0, out=self.W_pulv)

            # Update striatal eligibility trace
            self.e_bg *= dec_e
            if eat_gains[wi] >= eat_threshold:
                self.e_bg[wid] = min(1.0, self.e_bg[wid] + 0.70)
            else:
                self.g_d2[wid] = min(0.95, self.g_d2[wid] + 0.0015 * (1.0 - pe))

        # 4) Chunk-end Synaptic Homeostasis (Royer & Pare 2003 conserved scaling + Striatal centering — prevents 80k+ drift!)
        self.g_d1 += 0.004 * (0.50 - self.g_d1)
        self.g_d2 += 0.004 * (0.50 - self.g_d2)
        self.W_pulv = 0.992 * self.W_pulv + 0.008 * (0.60 * np.eye(self.n_concept, dtype=np.float32))
        row_n = np.linalg.norm(self.W_pulv, axis=1, keepdims=True)
        self.W_pulv *= np.minimum(1.0, 0.85 / (row_n + 1e-6))
        col_n = np.linalg.norm(self.W_pulv, axis=0, keepdims=True)
        self.W_pulv *= np.minimum(1.0, 0.85 / (col_n + 1e-6))

    def _plasticity_codes(self, word_ids, eat_gains, rate_scores, sacc_v, pred_queries, W_sens_np, eat_threshold, codes, keys, p_true_ext):
        """update_three_factor_plasticity in code mode: same rule, per code channel (see _val / _blend)."""
        W = len(word_ids)
        q_norm = pred_queries / (np.linalg.norm(pred_queries, axis=1, keepdims=True) + 1e-5)
        sacc_c = self.last_sacc_codes
        dec_e = float(np.exp(-1.0 / 14.0))
        for wi in range(W):
            wid = int(word_ids[wi])
            if wid == 1:
                self.e_bg[:] = 0.0
                continue
            if wid == 0:
                continue
            a = codes[wi]
            if p_true_ext is not None:
                p_true = float(p_true_ext[wi])
            else:
                key = int(keys[wi])
                sc = np.maximum(rate_scores[wi, 1:], 0.0) + 0.015
                p_true = float(sc[key - 1] / sc.sum())
            pe = 1.0 - p_true
            pb = self._val(self.pe_bar, a)
            self._blend(self.pe_bar, a, pb + 0.04 * (pe - pb))
            rpe = p_true - self.r_base
            self.r_base += 0.005 * (p_true - self.r_base)
            active_e = self.e_bg > 0.05
            if np.any(active_e):
                if rpe > 0.02 and pe > 0.45:
                    da_pos = min(0.6, rpe * 2.5)
                    self.g_d1[active_e] = np.clip(self.g_d1[active_e] + 0.006 * da_pos * self.e_bg[active_e], 0.05, 0.95)
                elif rpe < -0.01:
                    da_neg = min(0.4, -rpe * 2.0)
                    self.g_d2[active_e] = np.clip(self.g_d2[active_e] + 0.003 * da_neg * self.e_bg[active_e], 0.05, 0.95)
            if sacc_c is not None and sacc_v[wi, 0] > 0.1 and sacc_c[wi, 0].any():
                rpe_s = float(np.clip(rpe, -0.20, 0.35))
                if abs(rpe_s) > 0.01:
                    hu = sacc_c[wi, 0] @ W_sens_np
                    self.W_pulv += 0.0045 * rpe_s * sacc_v[wi, 0] * np.outer(q_norm[wi], hu / (np.linalg.norm(hu[None, :], axis=1, keepdims=True)[0] + 1e-5))
                    np.clip(self.W_pulv, 0.0, 1.0, out=self.W_pulv)
            self.e_bg *= dec_e
            if eat_gains[wi] >= eat_threshold:
                self._blend(self.e_bg, a, min(1.0, self._val(self.e_bg, a) + 0.70))
            else:
                self._blend(self.g_d2, a, min(0.95, self._val(self.g_d2, a) + 0.0015 * (1.0 - pe)))
        self.g_d1 += 0.004 * (0.50 - self.g_d1)
        self.g_d2 += 0.004 * (0.50 - self.g_d2)
        self.W_pulv = 0.992 * self.W_pulv + 0.008 * (0.60 * np.eye(self.n_concept, dtype=np.float32))
        row_n = np.linalg.norm(self.W_pulv, axis=1, keepdims=True)
        self.W_pulv *= np.minimum(1.0, 0.85 / (row_n + 1e-6))
        col_n = np.linalg.norm(self.W_pulv, axis=0, keepdims=True)
        self.W_pulv *= np.minimum(1.0, 0.85 / (col_n + 1e-6))
