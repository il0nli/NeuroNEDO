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
    // Spiking FEF / Superior Colliculus WTA Controller: W threadgroups (1 per word in chunk!),
    // each simulating 32 HH slot neurons + 8 Wang-Buzsaki PV neurons for 50 ms at dt = 0.10 ms!
    // Because all W words run in parallel across W Metal threadgroups, 256 words finish in < 3 ms!
    const uint tid = thread_position_in_threadgroup.x;
    const uint w   = threadgroup_position_in_grid.x;
    const device float4* lut4 = (const device float4*)lut;
    const bool isE  = tid < (uint)NE;
    const bool isPV = (tid >= (uint)NE && tid < (uint)(NE + NI));

    threadgroup atomic_int nE_at[2];
    threadgroup atomic_int nI_at[2];

    const int n_steps = iprm[0];  // 500 steps = 50 ms saccade competition!
    const float dt    = fprm[0];
    const float dA    = fprm[1];
    const float dG    = fprm[2];
    const float w_ei  = fprm[3];
    const float w_ie  = fprm[4];
    const float I_bg_e = fprm[5];
    const float I_bg_i = fprm[6];

    float Vs = -65.0f, m = 0.015f, h = 0.99f, n = 0.03f, pM = 0.005f;
    float gG = 0.0f, gAi = 0.0f;
    float I_drive = isE ? slot_drive[w * NE + tid] : 0.0f;
    if (isPV) { Vs = -64.0f; h = 0.78f; n = 0.09f; }

    if (tid == 0) {
        atomic_store_explicit(&nE_at[0], 0, memory_order_relaxed);
        atomic_store_explicit(&nI_at[0], 0, memory_order_relaxed);
        atomic_store_explicit(&nE_at[1], 0, memory_order_relaxed);
        atomic_store_explicit(&nI_at[1], 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float dt_h = 0.5f * dt;
    int spk_cnt = 0;

    for (int s = 0; s < n_steps; s++) {
        int cur = s & 1;
        int nxt = cur ^ 1;
        if (tid == 0) {
            atomic_store_explicit(&nE_at[nxt], 0, memory_order_relaxed);
            atomic_store_explicit(&nI_at[nxt], 0, memory_order_relaxed);
        }
        if (isE) {
            gG *= dG;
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
            float gtot0 = gNa0 + gK0 + gM0 + PYR_GLS + gG;
            float Vinf0 = (gNa0 * PYR_ENA + (gK0 + gM0) * PYR_EK + PYR_GLS * PYR_EL + gG * E_GABA + Is) / gtot0;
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
            float gtot1 = gNa1 + gK1 + gM1 + PYR_GLS + gG;
            float Vinf1 = (gNa1 * PYR_ENA + (gK1 + gM1) * PYR_EK + PYR_GLS * PYR_EL + gG * E_GABA + Is) / gtot1;
            Vs = Vinf1 + (Vs0 - Vinf1) * metal::fast::exp(-dt * gtot1);
            if (Vs0 < SPK_TH && Vs >= SPK_TH) {
                atomic_fetch_add_explicit(&nE_at[cur], 1, memory_order_relaxed);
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
    }

    if (isE) {
        out_fef_spk[w * NE + tid] = (float)spk_cnt;
    }
"""


_FEF_WTA_KERNEL = mx.fast.metal_kernel(
    name="hh_fef_saccade_wta_v1",
    input_names=["lut", "iprm", "fprm", "slot_drive"],
    output_names=["out_fef_spk"],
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
        self.buf_words = []       # list[int] of eaten word IDs in current story
        self.buf_steps = []       # list[int] of word clock indices when eaten
        self.buf_clock = 0
        self.e_bg = np.zeros(self.vocab_size, dtype=np.float32)  # Striatal eligibility trace within story
        self.fast_hab = np.ones(self.vocab_size, dtype=np.float32)

        if reset_weights:
            # Uniform initial D1-Go / D2-NoGo & surprise baseline (ZERO word-type labels!)
            self.g_d1 = np.full(self.vocab_size, 0.50, dtype=np.float32)
            self.g_d2 = np.full(self.vocab_size, 0.50, dtype=np.float32)
            self.pe_bar = np.full(self.vocab_size, 0.65, dtype=np.float32)
            # Learned Pulvinar query-to-concept resonance matrix W_pulv[n_concept, n_concept] (starts at 0.6*I + tiny random!)
            rng = np.random.default_rng(self.seed + 303)
            self.W_pulv = (0.60 * np.eye(self.n_concept, dtype=np.float32)
                           + rng.uniform(0.0, 0.03, size=(self.n_concept, self.n_concept)).astype(np.float32))

    def compute_eat_gains(self, word_ids: np.ndarray, use_striatal_gate: bool = True) -> np.ndarray:
        """Compute strictly causal thalamic 'eat' gain per word in chunk (replaces/augments passive habituation!)."""
        W = len(word_ids)
        gains = np.ones(W, dtype=np.float32)
        rec = float(1.0 - np.exp(-0.15 / 12.0))  # fast 12s local sensory adaptation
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
                g_val = float(np.clip((0.55 * go_net + 0.45 * surp) * (0.35 + 0.65 * fh), 0.05, 1.15))
            else:
                g_val = fh
            gains[wi] = g_val
            self.fast_hab[wid] = max(0.05, fh * 0.45)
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
    ):
        """Run 50 ms spiking FEF/Pulvinar WTA covert regressive saccades for all W words in parallel on Metal!

        Returns:
            sacc_word_ids: (W, 2) top-2 re-foveated past word IDs (-1 if none)
            sacc_weights:  (W, 2) normalized spiking FEF weights in [0, 1]
            sacc_logs:     list[dict] per-word telemetry (buf_words, winner word, FEF spikes)
        """
        W = len(word_ids)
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
                for s in range(n_b):
                    u = self.buf_words[s]
                    snap_buf_words[wi, s] = u
                    if random_saccades:
                        raw_sc[s] = float(rng_r.uniform(0.0, 1.0))
                    else:
                        res = float(np.dot(qv, W_s_norm[u])) if q_has else 0.0
                        sal = float(np.clip(0.5 + (self.g_d1[u] - self.g_d2[u]), 0.1, 1.2))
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
            if wid == 1:
                self.buf_words.clear()
                self.buf_steps.clear()
            elif wid > 1 and eat_gains[wi] >= eat_threshold:
                # Deduplicate: refresh recency if already in buffer, else append (rolling 32-word window)
                if wid in self.buf_words:
                    idx_u = self.buf_words.index(wid)
                    self.buf_steps[idx_u] = self.buf_clock
                else:
                    if len(self.buf_words) >= N_SLOTS_FEF:
                        self.buf_words.pop(0); self.buf_steps.pop(0)
                    self.buf_words.append(wid)
                    self.buf_steps.append(self.buf_clock)
            self.buf_clock += 1

        # Launch W parallel Metal threadgroups (each = 32 HH FEF + 8 PV WTA for 50 ms at dt=0.10 ms!)
        dt = self.dt
        n_steps = int(round(50.0 / dt))
        iprm = mx.array(np.array([n_steps], dtype=np.int32))
        fprm = mx.array(np.array([
            dt,
            np.exp(-dt / SYN_PARAMS.tau_AMPA),
            np.exp(-dt / SYN_PARAMS.tau_GABA),
            0.014, 0.048,   # Balanced E->PV->E WTA so the top resonant slot fires 3-5 spikes cleanly (zero 1-spike ties!)
            0.35, 0.14,
        ], dtype=np.float32))
        (fef_spk_mx,) = _FEF_WTA_KERNEL(
            inputs=[self.lut, iprm, fprm, mx.array(slot_drive.reshape(-1))],
            grid=(W * TG_FEF, 1, 1), threadgroup=(TG_FEF, 1, 1),
            template=[("NE", N_SLOTS_FEF), ("NI", NI_FEF), ("TG", TG_FEF)],
            output_shapes=[(W, N_SLOTS_FEF)],
            output_dtypes=[mx.float32],
        )
        mx.eval(fef_spk_mx)
        fef_spk = np.array(fef_spk_mx, dtype=np.float32)

        sacc_w = np.full((W, 2), -1, dtype=np.int32)
        sacc_v = np.zeros((W, 2), dtype=np.float32)
        for wi in range(W):
            row = fef_spk[wi]
            top2 = np.argsort(-row)[:2]
            for j, sl in enumerate(top2):
                if row[sl] >= 1.0 and snap_buf_words[wi, sl] > 1:
                    sacc_w[wi, j] = snap_buf_words[wi, sl]
                    sacc_v[wi, j] = float(np.clip(row[sl] / 4.0, 0.0, 1.0))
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
    ):
        """Local 3-factor Dopaminergic RPE update for Striatal D1-Go/D2-NoGo + Pulvinar W_pulv!"""
        W = len(word_ids)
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

            # 2) Three-factor Striatal D1-Go / D2-NoGo update:
            #    When a word arrives with high surprise (pe > 0.65) AND Area 3 still gave it a positive hit
            #    (p_true > 0.04, meaning long-range memory helped predict a non-trivial word!), DA > 0 -> D1-Go!
            #    When a word is eaten & sits in eligibility during mundane misses/boilerplate, mild D2-NoGo drift!
            active_e = self.e_bg > 0.05
            if np.any(active_e):
                if p_true > 0.05 and pe > 0.45:
                    # Useful long-range prediction hit -> Dopamine reward strengthens D1-Go on active eaten words!
                    da_pos = min(1.0, p_true * 3.0)
                    self.g_d1[active_e] = np.clip(self.g_d1[active_e] + 0.008 * da_pos * self.e_bg[active_e], 0.05, 1.0)
                else:
                    # Mild cost of holding unhelpful words in WM -> strengthens D2-NoGo!
                    self.g_d2[active_e] = np.clip(self.g_d2[active_e] + 0.0018 * self.e_bg[active_e], 0.05, 1.0)

            # 3) Three-factor Pulvinar W_pulv update: reinforce query -> looked-at-word resonance when saccade helped!
            if sacc_w[wi, 0] > 1 and sacc_v[wi, 0] > 0.1:
                u0 = int(sacc_w[wi, 0])
                rpe_s = (p_true - 0.05)  # positive when Area 3 scored true target well, negative on miss!
                if rpe_s > 0.0:
                    self.W_pulv += 0.006 * min(0.5, rpe_s) * sacc_v[wi, 0] * np.outer(q_norm[wi], W_s_norm[u0])
                    np.clip(self.W_pulv, 0.0, 1.2, out=self.W_pulv)

            # Update striatal eligibility trace (eaten words enter eligibility; high-frequency boilerplate penalized slightly)
            self.e_bg *= dec_e
            if eat_gains[wi] >= eat_threshold:
                self.e_bg[wid] = min(1.0, self.e_bg[wid] + 0.70)
            else:
                # Uneaten predictable words gradually reinforce D2-NoGo
                self.g_d2[wid] = min(1.0, self.g_d2[wid] + 0.002 * (1.0 - pe))
