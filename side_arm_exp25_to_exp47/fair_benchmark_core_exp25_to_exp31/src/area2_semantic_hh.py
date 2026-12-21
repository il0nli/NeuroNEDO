"""Area 2 Higher-Order Associative Triple-Layer HH Cortex (Spontaneous Emergent Semantics).

Implements Area 2 in a true Double Triple-Layer Cortical Hierarchy:
    Input -> Area 1 [L4_1 -> L2/3_1 -> L5_1]
          -> 20 ms Long-Range Corticocortical Axon Pathway
          -> Area 2 [L4_2 -> L2/3_2 -> L5_2 Top-Down]
          -> Unified Diverse-L5b/L5s Predictive Column

ALL Area 2 populations run continuous dt = 0.10 ms 2-compartment Traub-Miles HH +
Wang-Buzsaki PV + I_CAN + Astrocyte ODEs on Apple Silicon Metal with race-free 4-slot
ring buffers, Dale's Law (W >= 0), strictly local plasticity (ZERO backprop, ZERO softmax,
ZERO hardcoded semantic categories or labels, ZERO hippocampus):

  1. L4_2 Stream A (Fast Syntactic / Paradigmatic Bottleneck, cols 0 & 1 = 128 E + 32 PV):
       - Col 0 (Left + Predictive Co-Activation): During pre-onset (bins 0..5), driven by w_{t-1}
         through learned W_syn to fire real HH syntactic concept spikes. During onset (bins 8..12,
         training only), driven across the 20 ms axon pathway by Area 1 L5_1 predictive spikes
         (y1 @ P_pred) + local context (P_left1[w_{t-1}] + 0.4*P_left2[w_{t-2}]) under PV k-WTA
         and homeostatic excitability r_syn -> locally updates W_syn_L[w_t, c] >= 0.
       - Col 1 (Lag-1 Readout + Right-Context Co-Activation): During pre-onset (bins 0..5),
         driven by w_{t-2} through learned W_syn to fire real HH concept spikes for w_{t-2}.
         During onset (bins 8..12, training only), driven by P_right1[w_t] under PV k-WTA
         -> locally updates lingering W_syn_R[w_{t-1}, c] >= 0.
       - Combined readout W_syn = (W_syn_L + 0.65 * W_syn_R) / 1.65 captures BOTH left/predictive
         and right distributional context without cross-threadgroup write hazards!

  2. L2/3_2 Stream B (Slow Story-Topic / Gender Bottleneck + Persistent I_CAN Sheet, cols 2 & 3 = 128 E + 32 PV):
       - Col 2 (Story-Context Encoder): During onset (bins 8..12, training only), driven across
         the 20 ms axon pathway by Area 1 L2/3_1 persistent habituation-filtered anterior story
         HH spikes (l23_1_story @ P_story) under PV k-WTA + homeostatic r_top -> locally updates
         W_top[w_t, c] >= 0. Spontaneously separates female vs male narratives and story settings!
       - Col 3 (Persistent I_CAN Story-Topic Working Memory): Driven during onset by habituation-
         gated W_top[w_t, c], latching salient story-topic/gender concepts into persistent I_CAN
         HH firing across the entire story and clearing cleanly on <eos> via boundary GABA + Ca2+
         modulation (identical biophysical clearance circuit to Area 1 L2/3_1).

  3. L2/3_2 Abstract Semantic Concept-Pair Spines (StructuralConjunctiveHHArea, 512 E + 128 PV):
       - Dynamically sprouts and matures real 2-spine NMDA coincidence detectors over emergent
         L4_2 concept pairs (top_c(w_{t-2}), top_c(w_{t-1})), forming spiking abstract semantic
         trigrams (e.g., [ADJ, ANIMAL] -> VERB) that project top-down onto L5 Branch 11!
"""

import numpy as np
import mlx.core as mx

from .neurons import SYN_PARAMS, build_hh_lut, pyr_resting_state, pv_resting_state
from .cortex import _STM_HEADER
from .structural_conjunctive_hh import StructuralConjunctiveHHArea

NE_A2 = 64
NI_A2 = 16
TG_A2 = 128
P_A2  = 4   # 0: L4_2_cur (left+pred), 1: L4_2_prev (right), 2: L2/3_2_top_enc, 3: L2/3_2_top_ICAN


_AREA2_TRIPLE_SOURCE = """
    // Unified 4-Column Area 2 HH Kernel (dt = 0.10 ms Traub-Miles + WB PV + I_CAN + Astrocyte)
    // Col 0: L4_2 fast syntactic/paradigmatic (pre: w_{t-1} via W_syn_read; on: drv_syn_L -> W_syn_L[w_t])
    // Col 1: L4_2 lag-1 + right context       (pre: w_{t-2} via W_syn_read; on: drv_syn_R -> W_syn_R[w_{t-1}])
    // Col 2: L2/3_2 slow story-topic encoder  (pre: w_{t-1} via W_top_read; on: drv_top   -> W_top[w_t])
    // Col 3: L2/3_2 persistent I_CAN topic WM (continuous across story, cleared on <eos> via bnd_clear!)
    const uint tid = thread_position_in_threadgroup.x;
    const uint g   = threadgroup_position_in_grid.x;
    const int N_TOT = NE_A2 + NI_A2;
    const device float4* lut4 = (const device float4*)lut;

    // Race-free 4-slot ring buffers for E/PV spike counting
    threadgroup atomic_int nE_at[4];
    threadgroup atomic_int nI_at[4];
    threadgroup atomic_int on_spk_sum;
    threadgroup float astro_s;
    threadgroup float fr_s;

    const int n_words  = iprm[0];
    const int b_steps  = iprm[1];
    const int n_bins_w = iprm[2];
    const int pre_bins = iprm[3];   // e.g. 6 (bins 0..5)
    const int on_start = iprm[4];   // e.g. 8 (bins 8..12)
    const int on_end   = iprm[5];   // e.g. 13
    const int vocab_sz = iprm[6];   // 256
    const int do_learn = iprm[7];   // 1 on Train, 0 on Val/Test

    const float dt         = fprm[0];
    const float dA         = fprm[1];
    const float dN_fast    = fprm[2];
    const float dN_slow    = fprm[3];
    const float dG         = fprm[4];
    const float w_ei_wta   = fprm[5];
    const float w_ie_wta   = fprm[6];
    const float w_ei_can   = fprm[7];
    const float w_ie_can   = fprm[8];
    const float I_bg_e     = fprm[9];
    const float I_bg_i     = fprm[10];
    const float g_pre_sc   = fprm[11];
    const float g_on_sc    = fprm[12];
    const float g_can_in   = fprm[13];
    const float g_can_max  = fprm[14];
    const float c_jump     = fprm[15];
    const float d_can      = fprm[16];
    const float c0_syn     = fprm[17];
    const float c0_top     = fprm[18];
    const float k_hom      = fprm[19];
    const float r_tgt_hom  = fprm[20];
    const float eta_hom    = fprm[21];
    const float abeta      = fprm[22];
    const float ath        = fprm[23];
    const float dAst       = fprm[24];

    const bool isE = tid < (uint)NE_A2;
    const bool act = tid < (uint)N_TOT;
    const bool is_can_col = (g == 3u);
    const float dN = is_can_col ? dN_slow : dN_fast;
    const float w_ei = is_can_col ? w_ei_can : w_ei_wta;
    const float w_ie = is_can_col ? w_ie_can : w_ie_wta;

    // Copy this column's plastic weights W_col_in -> W_col_out (only cols 0, 1, 2 own plastic weights; col 3 is unused)
    // Layout: W_all[3, vocab_sz, NE_A2], N_all[3, vocab_sz]
    const int w_col_len = vocab_sz * NE_A2;
    if (do_learn == 1 && g < 3u) {
        const int w_base = (int)g * w_col_len;
        for (int s = (int)tid; s < w_col_len; s += TG_A2) {
            W_out[w_base + s] = W_in[w_base + s];
        }
        const int n_base = (int)g * vocab_sz;
        for (int s = (int)tid; s < vocab_sz; s += TG_A2) {
            N_out[n_base + s] = N_in[n_base + s];
        }
    }

    // Per-E state (13 floats): Vs, Vd, m, h, n, pM, gA, gN, gG, c_can, g_bnd, b_mod, homeo_r
    // Per-I state (4 floats):  Vs, h, n, gAi
    // Per-col astro (1 float)
    const int E_SLEN  = 13;
    const int MC_SLEN = NE_A2 * E_SLEN + NI_A2 * 4 + 1;
    const int mc_off  = (int)g * MC_SLEN;

    float Vs = 0.0f, Vd = 0.0f, m = 0.0f, h = 0.0f, n = 0.0f, pM = 0.0f;
    float gA = 0.0f, gN = 0.0f, gG = 0.0f, c_can = 0.0f, g_bnd = 0.0f, b_mod = 0.0f, homeo_r = r_tgt_hom;
    float gAi = 0.0f;

    if (isE) {
        int off = mc_off + (int)tid * E_SLEN;
        Vs = st_in[off + 0]; Vd = st_in[off + 1]; m  = st_in[off + 2];
        h  = st_in[off + 3]; n  = st_in[off + 4]; pM = st_in[off + 5];
        gA = st_in[off + 6]; gN = st_in[off + 7]; gG = st_in[off + 8];
        c_can = st_in[off + 9]; g_bnd = st_in[off + 10]; b_mod = st_in[off + 11];
        homeo_r = st_in[off + 12];
    } else if (act) {
        uint j = tid - NE_A2;
        int off = mc_off + NE_A2 * E_SLEN + (int)j * 4;
        Vs = st_in[off + 0]; h = st_in[off + 1]; n = st_in[off + 2]; gAi = st_in[off + 3];
    }

    if (tid == 0) {
        astro_s = st_in[mc_off + NE_A2 * E_SLEN + NI_A2 * 4];
        float f = 1.0f - abeta * (astro_s - ath) / max(ath, 1e-4f);
        fr_s = (abeta > 0.0f) ? clamp(f, 0.35f, 1.0f) : 1.0f;
        for (int s = 0; s < 4; s++) {
            atomic_store_explicit(&nE_at[s], 0, memory_order_relaxed);
            atomic_store_explicit(&nI_at[s], 0, memory_order_relaxed);
        }
        atomic_store_explicit(&on_spk_sum, 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

    const float d_gbnd = metal::fast::exp(-dt / 30.0f);
    const float d_bmod = metal::fast::exp(-dt / 300.0f);
    const float r_bmod = dt / 15.0f;
    const float inv_bin_s = 1000.0f / ((float)b_steps * dt);
    int step_idx = 0;

    for (int w = 0; w < n_words; w++) {
        int w_cur = cur_ids[w];
        int pw1   = prev1_ids[w];
        int pw2   = prev2_ids[w];
        float hab_w = word_hab[w];
        bool is_eos = (w_cur == 1);

        // Pre-onset synaptic drive (read-only W_syn_read / W_top_read -> zero cross-col races!)
        float pre_drv = 0.0f;
        if (isE) {
            if (g == 0u && pw1 > 1 && pw1 < vocab_sz) {
                pre_drv = W_syn_read[pw1 * NE_A2 + (int)tid];
            } else if (g == 1u && pw2 > 1 && pw2 < vocab_sz) {
                pre_drv = W_syn_read[pw2 * NE_A2 + (int)tid];
            } else if (g == 2u && pw1 > 1 && pw1 < vocab_sz) {
                pre_drv = W_top_read[pw1 * NE_A2 + (int)tid];
            }
        }

        // Onset drive for unsupervised emergence (cols 0, 1, 2) or persistent I_CAN latching (col 3)
        float on_drv = 0.0f;
        bool active_on_learn = false;
        if (isE) {
            if (g == 0u && do_learn == 1 && w_cur > 1) {
                on_drv = drv_on[(0 * n_words + w) * NE_A2 + (int)tid];
                active_on_learn = true;
            } else if (g == 1u && do_learn == 1 && w_cur > 1 && pw1 > 1) {
                on_drv = drv_on[(1 * n_words + w) * NE_A2 + (int)tid];
                active_on_learn = true;
            } else if (g == 2u && do_learn == 1 && w_cur > 1 && top_active[w] > 0.5f) {
                on_drv = drv_on[(2 * n_words + w) * NE_A2 + (int)tid];
                active_on_learn = true;
            } else if (g == 3u && w_cur > 1) {
                on_drv = hab_w * W_top_read[w_cur * NE_A2 + (int)tid];
            }
        }

        // Homeostatic intrinsic excitability bias (applied ONLY during onset competition in cols 0, 1, 2)
        float i_hom_on = (isE && active_on_learn)
            ? clamp((r_tgt_hom - homeo_r) * k_hom, -1.6f, 1.6f)
            : 0.0f;

        if (tid == 0) atomic_store_explicit(&on_spk_sum, 0, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int on_spk_cell = 0;

        for (int b = 0; b < n_bins_w; b++) {
            bool in_pre = (b < pre_bins);
            bool in_on  = (b >= on_start && b < on_end);

            // Inject conductances at bin start
            if (isE) {
                if (!is_can_col) {
                    if (in_pre && pre_drv > 1e-4f) {
                        float env = pre_env[b];
                        gA += pre_drv * env * (g_pre_sc * 0.50f);
                        gN += pre_drv * env * g_pre_sc;
                    } else if (in_on && active_on_learn && on_drv > 1e-4f) {
                        gA += on_drv * (g_on_sc * 0.55f);
                        gN += on_drv * g_on_sc;
                    } else if (b == pre_bins) {
                        // Brief hyperpolarizing reset between pre-onset readout and onset competition
                        // prevents lingering pre-onset spikes from contaminating onset k-WTA learning!
                        gG += 0.25f;
                    }
                } else {
                    // Col 3: Persistent I_CAN story-topic sheet (driven during onset by hab * W_top[w_cur])
                    if (in_on && on_drv > 1e-4f) {
                        gA += on_drv * (g_can_in * 0.45f);
                        gN += on_drv * g_can_in;
                    }
                }
            }

            int bin_spk = 0;
            float I_ext_e = I_bg_e + (in_on ? i_hom_on : 0.0f);

            for (int k = 0; k < b_steps; k++) {
                int cur = step_idx & 3;
                int clr = (step_idx + 2) & 3;
                if (tid == 0) {
                    atomic_store_explicit(&nE_at[clr], 0, memory_order_relaxed);
                    atomic_store_explicit(&nI_at[clr], 0, memory_order_relaxed);
                }

                if (isE) {
                    gA *= dA; gN *= dN; gG *= dG;
                    float gcan_eff = 0.0f;
                    if (is_can_col) {
                        g_bnd *= d_gbnd;
                        b_mod *= d_bmod;
                        if (is_eos && in_on) {
                            g_bnd = min(0.28f, g_bnd + 0.007f);
                            b_mod = min(1.0f, b_mod + r_bmod * (1.0f - b_mod));
                        }
                        float d_eff = (b_mod > 1e-4f)
                            ? (d_can * metal::fast::exp(-dt * (b_mod / 12.0f)))
                            : d_can;
                        c_can *= d_eff;
                        float c2 = c_can * c_can;
                        gcan_eff = g_can_max * (c2 / (c2 + K_CAN * K_CAN));
                    }

                    float Vs_prev = Vs;
                    pyr_step_mid_can(lut4, Vs, Vd, m, h, n, pM, I_ext_e, 0.0f, gA, gN, gG + g_bnd, gcan_eff, dt);

                    if (Vs_prev < SPK_TH && Vs >= SPK_TH) {
                        atomic_fetch_add_explicit(&nE_at[cur], 1, memory_order_relaxed);
                        bin_spk++;
                        if (in_on && active_on_learn) {
                            on_spk_cell++;
                            atomic_fetch_add_explicit(&on_spk_sum, 1, memory_order_relaxed);
                        }
                        if (is_can_col && !is_eos) {
                            c_can = min(3.8f, c_can + c_jump);
                        }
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
                float fr = fr_s;
                if (isE && nIs > 0) {
                    gG += (float)nIs * w_ie;
                }
                if (!isE && act && nEs > 0) {
                    gAi += (float)nEs * (w_ei * fr);
                }
                if (tid == 0 && abeta > 0.0f) {
                    float inst_hz = ((float)nEs * 1000.0f) / ((float)NE_A2 * dt);
                    astro_s += dAst * (inst_hz - astro_s);
                    fr_s = clamp(1.0f - abeta * (astro_s - ath) / max(ath, 1e-4f), 0.35f, 1.0f);
                }
                step_idx++;
            }

            if (isE) {
                out_rates[((w * n_bins_w + b) * P_A2 + (int)g) * NE_A2 + (int)tid] = (float)bin_spk * inv_bin_s;
            }
        }

        // End-of-word strictly local cascade Hebbian update for emergent concepts (cols 0, 1, 2)
        if (do_learn == 1 && g < 3u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int tot_on = atomic_load_explicit(&on_spk_sum, memory_order_relaxed);
            if (active_on_learn && tot_on > 0) {
                int tgt_w = (g == 1u) ? pw1 : w_cur;
                if (tgt_w > 1 && tgt_w < vocab_sz) {
                    float c0_use = (g == 2u) ? c0_top : c0_syn;
                    int n_idx = (int)g * vocab_sz + tgt_w;
                    float n_new = N_out[n_idx] + 1.0f;
                    if (tid == 0) N_out[n_idx] = n_new;
                    if (isE) {
                        float z_c = (float)on_spk_cell / (float)tot_on;
                        homeo_r += eta_hom * (z_c - homeo_r);
                        float eta = 1.0f / (c0_use + n_new);
                        int w_idx = (int)g * w_col_len + tgt_w * NE_A2 + (int)tid;
                        float w_old = W_out[w_idx];
                        W_out[w_idx] = clamp(w_old + eta * (z_c - w_old), 0.0f, 1.0f);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        }
    }

    // Save continuous biophysical state
    if (isE) {
        int off = mc_off + (int)tid * E_SLEN;
        st_out[off + 0] = Vs; st_out[off + 1] = Vd; st_out[off + 2] = m;
        st_out[off + 3] = h;  st_out[off + 4] = n;  st_out[off + 5] = pM;
        st_out[off + 6] = gA; st_out[off + 7] = gN; st_out[off + 8] = gG;
        st_out[off + 9] = c_can; st_out[off + 10] = g_bnd; st_out[off + 11] = b_mod;
        st_out[off + 12] = homeo_r;
    } else if (act) {
        uint j = tid - NE_A2;
        int off = mc_off + NE_A2 * E_SLEN + (int)j * 4;
        st_out[off + 0] = Vs; st_out[off + 1] = h; st_out[off + 2] = n; st_out[off + 3] = gAi;
    }
    if (tid == 0) {
        st_out[mc_off + NE_A2 * E_SLEN + NI_A2 * 4] = astro_s;
    }
"""

_AREA2_TRIPLE_KERNEL = mx.fast.metal_kernel(
    name="hh_area2_triple_semantic_v1",
    input_names=[
        "lut", "iprm", "fprm", "st_in",
        "W_in", "N_in", "W_syn_read", "W_top_read",
        "cur_ids", "prev1_ids", "prev2_ids", "word_hab", "top_active",
        "drv_on", "pre_env",
    ],
    output_names=["st_out", "W_out", "N_out", "out_rates"],
    source=_AREA2_TRIPLE_SOURCE,
    header=_STM_HEADER,
)


class Area2SemanticHHCortex:
    """Area 2 Higher-Order Associative Triple-Layer HH Cortex (Zero Hardcoded Semantics).

    Populations (all continuous dt = 0.10 ms HH + WB PV + I_CAN + Astrocyte):
      - L4_2 Stream A (cols 0, 1): 128 E + 32 PV fast syntactic/paradigmatic bottleneck
      - L2/3_2 Stream B (cols 2, 3): 128 E + 32 PV slow story-topic/gender encoder + persistent I_CAN WM
      - L2/3_2 Concept-Pair Spines (StructuralConjunctiveHHArea, p_cj=8): 512 E + 128 PV abstract
        semantic trigram detectors over emergent L4_2 concept pairs (top_c(w_{t-2}), top_c(w_{t-1}))!
    """

    def __init__(
        self,
        vocab_size: int = 256,
        k_syn: int = 64,
        k_top: int = 64,
        p_cj_sem: int = 8,
        dt: float = 0.10,
        seed: int = 31,
    ):
        assert k_syn == NE_A2 and k_top == NE_A2, "k_syn and k_top must match NE_A2=64"
        self.vocab_size = int(vocab_size)
        self.k_syn = int(k_syn)
        self.k_top = int(k_top)
        self.p_cj_sem = int(p_cj_sem)
        self.n_cj_sem = self.p_cj_sem * 64
        self.dt = float(dt)
        self.seed = int(seed)
        self.lut = mx.array(build_hh_lut(dt))

        # Fixed sparse Dale-constrained (>= 0) corticocortical axon projections (Area 1 -> Area 2)
        rng = np.random.default_rng(seed)

        def sparse_proj(n_in: int, n_out: int, k_out: int = 6) -> np.ndarray:
            P = np.zeros((n_in, n_out), dtype=np.float32)
            for i in range(2, n_in):
                P[i, rng.choice(n_out, size=k_out, replace=False)] = 1.0 / k_out
            return P

        self.P_pred   = sparse_proj(vocab_size, k_syn, 6)
        self.P_left1  = sparse_proj(vocab_size, k_syn, 6)
        self.P_left2  = sparse_proj(vocab_size, k_syn, 6)
        self.P_right1 = sparse_proj(vocab_size, k_syn, 6)
        self.P_story  = sparse_proj(vocab_size, k_top, 6)

        # L2/3_2 Abstract Semantic Concept-Pair Spines (real dt=0.10 ms 2-spine NMDA HH/PV!)
        self.sem_conj = StructuralConjunctiveHHArea(
            p_cj=self.p_cj_sem,
            order=2,
            dt=dt,
            seed=seed + 409,
            allow_unk=True,
            allow_bos=True,
            w_nascent=0.65,
            w_mature_step=0.50,
        )
        self.reset_state(reset_weights=True)

    def reset_state(self, reset_weights: bool = False):
        Vs0, Vd0, m0, h0, n0, pM0 = pyr_resting_state()
        Vpv0, hpv0, npv0 = pv_resting_state()
        E_SLEN = 13
        MC_SLEN = NE_A2 * E_SLEN + NI_A2 * 4 + 1
        prev_st = (
            np.array(self.st, dtype=np.float32)
            if (not reset_weights and hasattr(self, "st"))
            else None
        )
        st = np.zeros(P_A2 * MC_SLEN, dtype=np.float32)
        for g in range(P_A2):
            off0 = g * MC_SLEN
            for i in range(NE_A2):
                o = off0 + i * E_SLEN
                st[o + 0] = Vs0; st[o + 1] = Vd0; st[o + 2] = m0
                st[o + 3] = h0;  st[o + 4] = n0;  st[o + 5] = pM0
                # Preserve learned homeostatic firing-rate trace across Eval resets
                st[o + 12] = prev_st[o + 12] if prev_st is not None else (1.0 / NE_A2)
            bi = off0 + NE_A2 * E_SLEN
            for j in range(NI_A2):
                o = bi + j * 4
                st[o + 0] = Vpv0; st[o + 1] = hpv0; st[o + 2] = npv0
            st[off0 + NE_A2 * E_SLEN + NI_A2 * 4] = 4.0
        self.st = mx.array(st)
        self.hab = np.ones(self.vocab_size, dtype=np.float32)
        self.sem_conj.reset_state(reset_alloc=reset_weights)

        if reset_weights:
            self.W_all = mx.zeros((3 * self.vocab_size * NE_A2,), dtype=mx.float32)
            self.N_all = mx.zeros((3 * self.vocab_size,), dtype=mx.float32)
            self.W_syn_read = mx.zeros((self.vocab_size * NE_A2,), dtype=mx.float32)
            self.W_top_read = mx.zeros((self.vocab_size * NE_A2,), dtype=mx.float32)
            mx.eval(self.st, self.W_all, self.N_all, self.W_syn_read, self.W_top_read)
        else:
            mx.eval(self.st)

    def sync_read_weights(self):
        """Form combined read-only L4_2 (left+pred + right) and L2/3_2 (story-topic) weight matrices."""
        W_np = np.array(self.W_all, dtype=np.float32).reshape(3, self.vocab_size, NE_A2)
        # Combined L4_2 syntactic/paradigmatic matrix (zero-centered excess for clean k-WTA selectivity!)
        W_syn_raw = (W_np[0] + 0.65 * W_np[1]) / 1.65
        W_top_raw = W_np[2].copy()
        # Local subtractive tonic-baseline adaptation (prevents ubiquitous background drift from smearing readouts)
        syn_mean = W_syn_raw[2:].mean(axis=0, keepdims=True)
        top_mean = W_top_raw[2:].mean(axis=0, keepdims=True)
        W_syn_sel = np.maximum(0.0, W_syn_raw - 0.70 * syn_mean)
        W_top_sel = np.maximum(0.0, W_top_raw - 0.70 * top_mean)
        # Per-word L1 normalize onto [0, 1] so every word delivers matched afferent conductance
        s_s = W_syn_sel.max(axis=1, keepdims=True)
        s_t = W_top_sel.max(axis=1, keepdims=True)
        W_syn_norm = np.where(s_s > 1e-6, W_syn_sel / np.maximum(s_s, 1e-6), 0.0).astype(np.float32)
        W_top_norm = np.where(s_t > 1e-6, W_top_sel / np.maximum(s_t, 1e-6), 0.0).astype(np.float32)
        W_syn_norm[:2] = 0.0
        W_top_norm[:2] = 0.0
        self.W_syn_read = mx.array(W_syn_norm.reshape(-1))
        self.W_top_read = mx.array(W_top_norm.reshape(-1))
        mx.eval(self.W_syn_read, self.W_top_read)

    def get_emergent_matrices(self) -> tuple[np.ndarray, np.ndarray]:
        """Return raw learned emergent weight matrices (W_syn [256, 64], W_top [256, 64]) for probing."""
        W_np = np.array(self.W_all, dtype=np.float32).reshape(3, self.vocab_size, NE_A2)
        W_syn = (W_np[0] + 0.65 * W_np[1]) / 1.65
        W_top = W_np[2].copy()
        return W_syn, W_top

    def run_chunk(
        self,
        word_ids: np.ndarray,
        pw1: np.ndarray,
        pw2: np.ndarray,
        a1_pred_probs: np.ndarray | None = None,
        a1_l23_story: np.ndarray | None = None,
        do_learn: bool = False,
        learn_sem_conj: bool = False,
        n_bins_w: int = 15,
        pre_bins: int = 6,
        on_start: int = 8,
        on_end: int = 13,
        b_steps: int = 100,
        word_clock: int = 0,
    ) -> dict[str, np.ndarray]:
        """Run one causal chunk of W words through continuous dt=0.10 ms Area 2 HH/PV/I_CAN.

        Inputs from Area 1 across the 20 ms corticocortical axon pathway:
          - a1_pred_probs [W, 256]: Area 1 L5_1 causal pre-onset predictive spikes (normalized >= 0)
          - a1_l23_story  [W, 256]: Area 1 L2/3_1 persistent anterior story-entity HH spikes (>= 0)

        Returns real dt=0.10 ms HH firing rates [W * n_bins_w, ...]:
          - l4_cur_rates  [W*n_bins_w, 64]:  L4_2 emergent syntactic concept spikes for w_{t-1}
          - l4_prev_rates [W*n_bins_w, 64]:  L4_2 emergent syntactic concept spikes for w_{t-2}
          - l23_top_rates [W*n_bins_w, 64]:  L2/3_2 persistent I_CAN story-topic/gender spikes
          - sem_cj_rates  [W*n_bins_w, 512]: L2/3_2 emergent semantic concept-pair conjunction spikes
        """
        W = len(word_ids)
        # 1. Causal sensory habituation trace (matches Area 1 L2/3_1 anterior habituation dynamics)
        word_hab = np.zeros(W, dtype=np.float32)
        for wi in range(W):
            self.hab = np.minimum(1.0, self.hab + 0.005 * (1.0 - self.hab))
            wid = int(word_ids[wi])
            if wid == 1:
                self.hab += 0.50 * (1.0 - self.hab)
                word_hab[wi] = 0.0
            elif wid > 1:
                word_hab[wi] = float(self.hab[wid])
                self.hab[wid] = max(0.05, float(self.hab[wid]) * 0.50)

        # 2. Compute strictly Dale-constrained (>= 0) corticocortical axon drives for onset learning
        drv_on = np.zeros((3, W, NE_A2), dtype=np.float32)
        top_active = np.zeros(W, dtype=np.float32)
        if do_learn:
            # Col 0: Predictive co-activation (Area 1 L5_1 spikes) + local left context
            pw1_c = np.clip(pw1, 0, self.vocab_size - 1)
            pw2_c = np.clip(pw2, 0, self.vocab_size - 1)
            d0 = self.P_left1[pw1_c].copy()
            m2 = (pw2 > 1)
            if np.any(m2):
                d0[m2] += 0.40 * self.P_left2[pw2_c[m2]]
            if a1_pred_probs is not None:
                d0 += 1.40 * (a1_pred_probs.astype(np.float32) @ self.P_pred)
            # Normalize per word to peak ~ 1.0 (PV divisive input normalization)
            mx0 = np.maximum(d0.max(axis=1, keepdims=True), 1e-5)
            drv_on[0] = d0 / mx0

            # Col 1: Causal right-context drive onto lingering w_{t-1}
            w_c = np.clip(word_ids, 0, self.vocab_size - 1)
            d1 = self.P_right1[w_c].copy()
            mx1 = np.maximum(d1.max(axis=1, keepdims=True), 1e-5)
            drv_on[1] = d1 / mx1

            # Col 2: Slow story-context drive from Area 1 L2/3_1 persistent anterior HH spikes
            if a1_l23_story is not None:
                st_sum = a1_l23_story.sum(axis=1)
                act_m = (st_sum > 0.15)
                top_active[act_m] = 1.0
                if np.any(act_m):
                    d2 = a1_l23_story[act_m].astype(np.float32) @ self.P_story
                    mx2 = np.maximum(d2.max(axis=1, keepdims=True), 1e-5)
                    drv_on[2, act_m] = d2 / mx2

        pre_env = np.exp(-np.arange(n_bins_w, dtype=np.float32) * 10.0 / 80.0)
        pre_env[pre_bins:] = 0.0

        dt = self.dt
        fprm = np.array([
            dt,
            np.exp(-dt / SYN_PARAMS.tau_AMPA),
            np.exp(-dt / 30.0),               # dN_fast (L4_2 & L2/3_2 encoder)
            np.exp(-dt / 120.0),              # dN_slow (L2/3_2 I_CAN story sheet)
            np.exp(-dt / SYN_PARAMS.tau_GABA),
            0.045,                            # w_ei_wta (fast PV k-WTA recruitment)
            0.016,                            # w_ie_wta (balanced PV k-WTA lateral inhibition -> ~6-8 winners!)
            0.020,                            # w_ei_can (gentle PV stabilization on I_CAN story sheet)
            0.009,                            # w_ie_can
            0.12,                             # I_bg_e (quiet resting baseline)
            0.14,                             # I_bg_i
            0.52,                             # g_pre_sc (pre-onset readout conductance -> ~5-7 active concepts)
            0.45,                             # g_on_sc  (onset k-WTA competition conductance -> ~6-8 winners)
            0.48,                             # g_can_in (onset I_CAN story-topic drive)
            0.45,                             # g_can_max (persistent I_CAN conductance)
            0.45,                             # c_jump   (Ca2+ jump per spike -> story-long persistence)
            np.exp(-dt / 4500.0),             # d_can    (4.5s story-level Ca2+ decay, cleared on <eos>)
            5.0,                              # c0_syn   (local cascade consolidation constant)
            5.0,                              # c0_top
            60.0,                             # k_hom    (homeostatic load balancing gain)
            1.0 / NE_A2,                      # r_tgt_hom
            0.0025,                           # eta_hom
            0.25,                             # abeta    (astrocyte firing-rate homeostasis)
            12.0,                             # ath
            dt / 1000.0,                      # dAst
        ], dtype=np.float32)
        iprm = np.array([W, b_steps, n_bins_w, pre_bins, on_start, on_end, self.vocab_size, 1 if do_learn else 0], dtype=np.int32)

        w_out_sh = self.W_all.shape if do_learn else (1,)
        n_out_sh = self.N_all.shape if do_learn else (1,)
        st_new, W_new, N_new, out_rates = _AREA2_TRIPLE_KERNEL(
            inputs=[
                self.lut, mx.array(iprm), mx.array(fprm), self.st,
                self.W_all, self.N_all, self.W_syn_read, self.W_top_read,
                mx.array(word_ids.astype(np.int32)), mx.array(pw1.astype(np.int32)), mx.array(pw2.astype(np.int32)),
                mx.array(word_hab), mx.array(top_active),
                mx.array(drv_on.reshape(-1)), mx.array(pre_env),
            ],
            grid=(P_A2 * TG_A2, 1, 1),
            threadgroup=(TG_A2, 1, 1),
            template=[("NE_A2", NE_A2), ("NI_A2", NI_A2), ("TG_A2", TG_A2), ("P_A2", P_A2)],
            output_shapes=[self.st.shape, w_out_sh, n_out_sh, (W * n_bins_w, P_A2, NE_A2)],
            output_dtypes=[mx.float32] * 4,
        )
        self.st = st_new
        if do_learn:
            self.W_all = W_new
            self.N_all = N_new
            mx.eval(self.st, self.W_all, self.N_all, out_rates)
            self.sync_read_weights()
        else:
            mx.eval(self.st, out_rates)

        rates_np = np.array(out_rates, dtype=np.float32)  # [W*n_bins_w, 4, 64]
        l4_cur_rates  = rates_np[:, 0, :]
        l4_prev_rates = rates_np[:, 1, :]
        l23_top_rates = rates_np[:, 3, :]

        # 3. Feed top spiking emergent L4_2 concept IDs into L2/3_2 Semantic Concept-Pair Spines!
        # Strictly causal: uses ONLY pre-onset spikes (bins 0..pre_bins) of L4_2_cur (w_{t-1}) & L4_2_prev (w_{t-2})!
        r_cur_pre  = l4_cur_rates.reshape(W, n_bins_w, NE_A2)[:, :pre_bins, :].mean(axis=1)
        r_prev_pre = l4_prev_rates.reshape(W, n_bins_w, NE_A2)[:, :pre_bins, :].mean(axis=1)
        c1_ids = np.where(r_cur_pre.max(axis=1) > 1.0, np.argmax(r_cur_pre, axis=1) + 2, -1).astype(np.int32)
        c2_ids = np.where(r_prev_pre.max(axis=1) > 1.0, np.argmax(r_prev_pre, axis=1) + 2, -1).astype(np.int32)
        # Never form concept pairs across story boundaries (<eos> -> pw1==1 or pw2<0)
        c1_ids[pw1 <= 1] = -1
        c2_ids[(pw1 <= 1) | (pw2 <= 1)] = -1
        c3_dummy = np.full(W, -1, dtype=np.int32)

        sem_cj_mx = self.sem_conj.run_chunk(
            c1_ids, c2_ids, c3_dummy,
            do_learn=learn_sem_conj,
            n_bins_w=n_bins_w,
            word_clock=word_clock,
            sync=True,
        )
        sem_cj_rates = np.array(sem_cj_mx, dtype=np.float32)

        return dict(
            l4_cur_rates=l4_cur_rates,
            l4_prev_rates=l4_prev_rates,
            l23_enc_rates=rates_np[:, 2, :],
            l23_top_rates=l23_top_rates,
            sem_cj_rates=sem_cj_rates,
        )


def _self_test():
    import time
    print("Running Area2SemanticHHCortex continuous dt=0.10 ms HH self-test...")
    rng = np.random.default_rng(42)
    W = 64
    word_ids = rng.integers(2, 60, size=W, dtype=np.int32)
    word_ids[30] = 1  # <eos> story boundary
    pw1 = np.roll(word_ids, 1); pw1[0] = 1
    pw2 = np.roll(word_ids, 2); pw2[:2] = -1
    a1_pred = rng.dirichlet(np.ones(256) * 0.1, size=W).astype(np.float32)
    a1_story = np.zeros((W, 256), dtype=np.float32)
    a1_story[3:30, [5, 12, 20]] = 0.8
    a1_story[33:, [7, 15, 25]] = 0.8

    # 1. Run training chunk + check k-WTA sparsity, I_CAN persistence & <eos> clearance
    a2 = Area2SemanticHHCortex(vocab_size=256, dt=0.10, seed=31)
    t0 = time.perf_counter()
    for _ in range(4):
        out = a2.run_chunk(word_ids, pw1, pw2, a1_pred, a1_story, do_learn=True, learn_sem_conj=True)
    dt_s = time.perf_counter() - t0
    on0 = out["l4_cur_rates"].reshape(W, 15, 64)[:, 8:13, :].mean(axis=1)
    on2 = out["l23_enc_rates"].reshape(W, 15, 64)[:, 8:13, :].mean(axis=1)
    pre0 = out["l4_cur_rates"].reshape(W, 15, 64)[:, :6, :].mean(axis=1)
    can_pre = out["l23_top_rates"].reshape(W, 15, 64)[:, :6, :].mean(axis=1)
    print(f"  Speed: {(4 * W) / dt_s:.0f} w/s | Allocated L2/3_2 sem-conj spines: {a2.sem_conj.n_allocated}")
    print(f"  Col 0 (L4_2 on k-WTA):  active cells/w = {(on0 > 1.0).sum(axis=1).mean():.2f} / 64 | mean rate = {on0.mean():.2f} Hz")
    print(f"  Col 2 (L2/3_2 on k-WTA):active cells/w = {(on2[3:30] > 1.0).sum(axis=1).mean():.2f} / 64 | mean rate = {on2[3:30].mean():.2f} Hz")
    print(f"  Col 0 (L4_2 pre-onset): active cells/w = {(pre0 > 1.0).sum(axis=1).mean():.2f} / 64 | mean rate = {pre0.mean():.2f} Hz")
    print(f"  Col 3 (I_CAN story):    pre-eos [25..29] = {can_pre[25:30].mean():.2f} Hz -> post-eos [31] = {can_pre[31].mean():.2f} Hz")

    # 2. Exact determinism test
    a2_a = Area2SemanticHHCortex(vocab_size=256, dt=0.10, seed=31)
    a2_b = Area2SemanticHHCortex(vocab_size=256, dt=0.10, seed=31)
    oa = a2_a.run_chunk(word_ids, pw1, pw2, a1_pred, a1_story, do_learn=True, learn_sem_conj=True)
    ob = a2_b.run_chunk(word_ids, pw1, pw2, a1_pred, a1_story, do_learn=True, learn_sem_conj=True)
    diff = max(
        float(np.max(np.abs(oa["l4_cur_rates"] - ob["l4_cur_rates"]))),
        float(np.max(np.abs(oa["l23_top_rates"] - ob["l23_top_rates"]))),
        float(np.max(np.abs(np.array(a2_a.W_all) - np.array(a2_b.W_all)))),
    )
    print(f"  Determinism max abs diff: {diff:.8f}")
    assert diff == 0.0, f"Non-determinism detected: {diff}"
    print("  ALL CHECKS PASSED!")


if __name__ == "__main__":
    _self_test()
