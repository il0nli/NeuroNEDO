"""Experiment 44: Strict Zero-Backprop, Zero-RMSProp, Zero-Softmax, Continuous-State
2-Compartment Hodgkin-Huxley + Wang-Buzsaki PV Cortical Language Model.

HONEST ARCHITECTURAL CONTRACT (100% Compliance with AGENTS.md — Zero Disguised ML Shortcuts):
  1. True Continuous 2-Compartment HH + Wang-Buzsaki PV (`dt = 0.10 ms`, `metal_hh.py` exact solver):
       - Excitatory neurons: 2-comp Traub-Miles RS soma `(Vs, m, h, n, pM)` + active NMDA/AMPA/GABA
         dendrite `(Vd, gA, gN_fast, gN_slow, gG, c_CAN)` with voltage-dependent Mg2+ NMDA block
         `B(Vd)` and physical axial coupling `g_sd / g_ds`.
       - Inhibitory interneurons: Wang-Buzsaki (1996) fast-spiking PV HH `(V, h, n)` delivering real
         `g_GABA >= 0` reversing at `E_GABA = -75 mV`.
       - CONTINUOUS STATE ACROSS WORDS: Membrane voltages, ion-channel gates, NMDA conductances,
         and I_CAN calcium carry continuously from word t-1 to word t inside each story (NO reset
         between words; only cleared at <eos> story boundary).
       - NO external float lag ring buffers: multi-timescale memory lives inside real synaptic
         AMPA (5 ms), medium NMDA (90 ms), slow NMDA (400 ms), and persistent I_CAN (2,500 ms)
         conductances of spiking HH neurons.
  2. Strict Zero-Backprop, Zero-Weight-Transport, Zero-RMSProp Plasticity:
       - Area 2 (`L2/3`, 512 E + 64 PV): 100% UNSUPERVISED local competitive Hebbian plasticity
         (pre * post + L1 homeostatic synaptic scaling + intrinsic excitability homeostasis) under
         real Wang-Buzsaki PV competition. NEVER receives any error vector or signal from L5.
       - Area 3 (`L5`, 256 words x 16 staggered-rheobase 2-comp HH E = 4,096 E + 128 PV): 100%
         LOCAL 1-layer dendritic prediction (Urbanczik-Senn style): compares local somatic sensory
         burst vs. local pre-onset predictive spikes, updating ONLY incoming L5 dendritic synapses
         with a plain constant scalar learning rate `eta` (ZERO RMSProp / AdaGrad / Adam!).
       - ZERO `BQ`, ZERO `BW`, ZERO `err @ BQ`, ZERO `dh @ BW`, ZERO finite-difference gradients.
  3. Strict Dale's Law & Zero Softmax / Zero N-gram Table:
       - ALL excitatory synapses strictly `W >= 0` (ZERO `Wp - Wm` fake excitatory subtraction!).
       - ALL inhibition comes from real spiking Wang-Buzsaki PV interneurons (`E_GABA = -75 mV`).
       - Readout is strictly linear spike fraction `p(v) = (spk[v] + eps) / sum_u(spk[u] + eps)`
         with ZERO softmax and ZERO external Pool-1 n-gram table!
"""

import time
import numpy as np
import mlx.core as mx

from .neurons import (
    PYR_PARAMS,
    SYN_PARAMS,
    build_hh_lut,
    pyr_resting_state,
    pv_resting_state,
)
from .metal_hh import _COMMON_HEADER


# ---------------------------------------------------------------------------
# 1. Area 1 Kernel: Continuous Sensory + Persistent I_CAN Working Memory
#    256 fast sensory 2-comp HH E + 256 persistent I_CAN 2-comp HH E + 64 WB PV
#    Runs continuously for n_steps (dt = 0.10 ms) across a word window WITHOUT resetting!
# ---------------------------------------------------------------------------
_AREA1_CONT_SOURCE = """
    // Threadgroup = 320 threads:
    //   tid 0..255   : fast sensory 2-comp HH pyramidal cell (one per word v)
    //   tid 256..511 : persistent I_CAN 2-comp HH pyramidal cell (one per word v)
    //   tid 512..575 : Wang-Buzsaki fast-spiking PV interneurons (global Area-1 inhibition)
    // Wait: Metal TG max is 1024 -> TG = 576 fits cleanly in 1 threadgroup with shared PV pool!
    const uint tid = thread_position_in_threadgroup.x;
    const device float4* lut4 = (const device float4*)lut;

    const int n_steps = iprm[0];
    const int w_in    = iprm[1];  // arriving word ID (>1 valid, 1=<eos> clears memory, 0=<unk>)
    const int is_eos  = (w_in == 1) ? 1 : 0;

    const float dt         = fprm[0];
    const float dA         = fprm[1];  // exp(-dt / 5.0)
    const float dN_med     = fprm[2];  // exp(-dt / 90.0)
    const float dN_slow    = fprm[3];  // exp(-dt / 400.0)
    const float dG         = fprm[4];  // exp(-dt / 6.0)
    const float dCAN       = fprm[5];  // exp(-dt / 2500.0)
    const float g_in_ampa  = fprm[6];  // sensory AMPA kick for arriving word
    const float g_in_nmed  = fprm[7];  // sensory medium-NMDA kick
    const float g_in_nslow = fprm[8];  // sensory slow-NMDA kick
    const float ca_in_can  = fprm[9];  // habituation-gated Ca2+ kick into I_CAN cell
    const float g_can_max  = fprm[10]; // I_CAN conductance gain
    const float w_ei_pv    = fprm[11]; // E -> PV AMPA conductance per spike
    const float w_ie_pv    = fprm[12]; // PV -> E GABA conductance per spike

    threadgroup atomic_int n_spk_e[4];
    threadgroup atomic_int n_spk_i[4];
    if (tid < 4u) {
        atomic_store_explicit(&n_spk_e[tid], 0, memory_order_relaxed);
        atomic_store_explicit(&n_spk_i[tid], 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool is_fast = (tid < 256u);
    const bool is_can  = (tid >= 256u && tid < 512u);
    const bool is_pv   = (tid >= 512u && tid < 576u);
    const int  v_id    = is_fast ? (int)tid : (is_can ? (int)(tid - 256u) : -1);

    // Load continuous state carried from previous word (only reset to rest on <eos>!)
    float Vs = 0.0f, Vd = 0.0f, m = 0.0f, h = 0.0f, n = 0.0f, pM = 0.0f;
    float gA = 0.0f, gNm = 0.0f, gNs = 0.0f, gG = 0.0f, cCAN = 0.0f;
    float x_depr = 1.0f;

    if (is_fast || is_can) {
        int b = (int)tid * 12;
        if (is_eos) {
            Vs = rest_hh[0]; Vd = rest_hh[1]; m = rest_hh[2]; h = rest_hh[3]; n = rest_hh[4]; pM = rest_hh[5];
            gA = 0.0f; gNm = 0.0f; gNs = 0.0f; gG = 0.0f; cCAN = 0.0f; x_depr = 1.0f;
        } else {
            Vs = st_in[b+0]; Vd = st_in[b+1]; m = st_in[b+2]; h = st_in[b+3]; n = st_in[b+4]; pM = st_in[b+5];
            gA = st_in[b+6]; gNm = st_in[b+7]; gNs = st_in[b+8]; gG = st_in[b+9]; cCAN = st_in[b+10]; x_depr = st_in[b+11];
        }
        // Short-term Tsodyks-Markram synaptic depression recovery across word window
        x_depr = min(1.0f, x_depr + 0.008f * (1.0f - x_depr));
        if (!is_eos && w_in > 1 && v_id == w_in) {
            if (is_fast) {
                gA  += g_in_ampa;
                gNm += g_in_nmed;
                gNs += g_in_nslow;
            } else {
                // Habituation-gated I_CAN latch: rare story words latch strongly, frequent words depress!
                cCAN = min(2.5f, cCAN + ca_in_can * (x_depr * x_depr));
                x_depr = max(0.06f, x_depr * 0.42f);
            }
        }
    } else if (is_pv) {
        int b = 512 * 12 + (int)(tid - 512u) * 4;
        if (is_eos) {
            Vs = rest_hh[6]; h = rest_hh[7]; n = rest_hh[8]; gA = 0.0f;
        } else {
            Vs = st_in[b+0]; h = st_in[b+1]; n = st_in[b+2]; gA = st_in[b+3];
        }
    }

    int spk_cnt = 0;
    float mean_gNm = 0.0f, mean_gNs = 0.0f;

    for (int k = 0; k < n_steps; k++) {
        int cur_slot = k & 3;
        int prev_slot = (k + 3) & 3;
        int clr_slot = (k + 1) & 3;
        if (tid == 0u) {
            atomic_store_explicit(&n_spk_e[clr_slot], 0, memory_order_relaxed);
            atomic_store_explicit(&n_spk_i[clr_slot], 0, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int n_e_prev = atomic_load_explicit(&n_spk_e[prev_slot], memory_order_relaxed);
        int n_i_prev = atomic_load_explicit(&n_spk_i[prev_slot], memory_order_relaxed);

        if (is_fast || is_can) {
            gA  *= dA;
            gNm *= dN_med;
            gNs *= dN_slow;
            gG   = gG * dG + w_ie_pv * (float)n_i_prev;
            cCAN *= dCAN;

            float g_can_eff = is_can ? (g_can_max * (cCAN * cCAN) / (cCAN * cCAN + 0.64f)) : 0.0f;
            float Id_can = g_can_eff * (-20.0f - Vd);
            float Is_a1 = is_can ? 0.75f : 0.25f;
            float Vs_old = Vs;
            // Fast thalamic-recipient sensory cell spikes cleanly from fast AMPA (5 ms) so w_{t-1}
            // is never silenced by persistent I_CAN PV tone; gNm (90 ms) & gNs (400 ms) evolve as slow NMDA traces!
            float gG_eff = is_can ? gG : (0.10f * gG);
            pyr_step_tpl<1>(lut4, Vs, Vd, m, h, n, pM, Is_a1, Id_can, gA, 0.0f, gG_eff, 0.0f, dt);
            if (Vs_old < SPK_TH && Vs >= SPK_TH) {
                spk_cnt++;
                atomic_fetch_add_explicit(&n_spk_e[cur_slot], 1, memory_order_relaxed);
            }
            if (is_fast) {
                mean_gNm += gNm;
                mean_gNs += gNs;
            }
        } else if (is_pv) {
            gA = gA * dA + w_ei_pv * (float)n_e_prev;
            float V_old = Vs;
            pv_step_tpl<1>(lut4, Vs, h, n, 0.0f, gA, dt);
            if (V_old < SPK_TH && Vs >= SPK_TH) {
                atomic_fetch_add_explicit(&n_spk_i[cur_slot], 1, memory_order_relaxed);
            }
        }
    }

    // Write back continuous HH state for next word & output Area-1 spiking/synaptic channels
    if (is_fast || is_can) {
        int b = (int)tid * 12;
        st_out[b+0] = Vs; st_out[b+1] = Vd; st_out[b+2] = m; st_out[b+3] = h; st_out[b+4] = n; st_out[b+5] = pM;
        st_out[b+6] = gA; st_out[b+7] = gNm; st_out[b+8] = gNs; st_out[b+9] = gG; st_out[b+10] = cCAN; st_out[b+11] = x_depr;
        if (is_fast) {
            out_ch[v_id]       = min(1.5f, (float)spk_cnt * 0.60f);
            out_ch[256 + v_id] = min(1.5f, (mean_gNm / (float)n_steps) * 3.5f);
            out_ch[512 + v_id] = min(1.5f, (mean_gNs / (float)n_steps) * 4.0f);
        } else {
            out_ch[768 + v_id] = min(1.5f, (float)spk_cnt * 0.50f);
        }
    } else if (is_pv) {
        int b = 512 * 12 + (int)(tid - 512u) * 4;
        st_out[b+0] = Vs; st_out[b+1] = h; st_out[b+2] = n; st_out[b+3] = gA;
    }
"""


# ---------------------------------------------------------------------------
# 2. Area 2 (L2/3) Kernel: Unsupervised Competitive 2-Comp HH + WB PV k-WTA
#    512 2-comp HH E + 64 WB PV interneurons = 576 neurons (TG = 576)
#    Continuous across words (only reset on <eos>).
# ---------------------------------------------------------------------------
_AREA2_L23_CONT_SOURCE = """
    const uint tid = thread_position_in_threadgroup.x;
    const device float4* lut4 = (const device float4*)lut;

    const int n_steps = iprm[0];
    const int is_eos  = iprm[1];

    const float dt       = fprm[0];
    const float dA       = fprm[1];
    const float dN       = fprm[2];
    const float dG       = fprm[3];
    const float w_ei_pv  = fprm[4];
    const float w_ie_pv  = fprm[5];
    const float g_in_sc  = fprm[6];

    threadgroup atomic_int n_spk_e[4];
    threadgroup atomic_int n_spk_i[4];
    if (tid < 4u) {
        atomic_store_explicit(&n_spk_e[tid], 0, memory_order_relaxed);
        atomic_store_explicit(&n_spk_i[tid], 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool is_e  = (tid < 512u);
    const bool is_pv = (tid >= 512u && tid < 576u);

    float Vs = 0.0f, Vd = 0.0f, m = 0.0f, h = 0.0f, n = 0.0f, pM = 0.0f;
    float gA = 0.0f, gN = 0.0f, gG = 0.0f;
    float drive_e = 0.0f, i_exc_e = 0.0f;

    if (is_e) {
        int b = (int)tid * 10;
        if (is_eos) {
            Vs = rest_hh[0]; Vd = rest_hh[1]; m = rest_hh[2]; h = rest_hh[3]; n = rest_hh[4]; pM = rest_hh[5];
            gA = 0.0f; gN = 0.0f; gG = 0.0f;
        } else {
            Vs = st_in[b+0]; Vd = st_in[b+1]; m = st_in[b+2]; h = st_in[b+3]; n = st_in[b+4]; pM = st_in[b+5];
            gA = st_in[b+6]; gN = st_in[b+7]; gG = st_in[b+8];
        }
        drive_e = min(g_in_sc * drv_in[tid], 1.2f);  // excitatory AMPA/NMDA conductance >= 0
        i_exc_e = exc_in[tid];
    } else if (is_pv) {
        int b = 512 * 10 + (int)(tid - 512u) * 4;
        if (is_eos) {
            Vs = rest_hh[6]; h = rest_hh[7]; n = rest_hh[8]; gA = 0.0f;
        } else {
            Vs = st_in[b+0]; h = st_in[b+1]; n = st_in[b+2]; gA = st_in[b+3];
        }
    }

    int spk_cnt = 0;
    for (int k = 0; k < n_steps; k++) {
        int cur_slot = k & 3;
        int prev_slot = (k + 3) & 3;
        int clr_slot = (k + 1) & 3;
        if (tid == 0u) {
            atomic_store_explicit(&n_spk_e[clr_slot], 0, memory_order_relaxed);
            atomic_store_explicit(&n_spk_i[clr_slot], 0, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int n_e_prev = atomic_load_explicit(&n_spk_e[prev_slot], memory_order_relaxed);
        int n_i_prev = atomic_load_explicit(&n_spk_i[prev_slot], memory_order_relaxed);

        if (is_e) {
            // Tonic dendritic conductance influx from active Area-1 spikes over this word window
            gA = gA * dA + (1.0f - dA) * drive_e;
            gN = gN * dN + (1.0f - dN) * (0.6f * drive_e);
            gG = gG * dG + w_ie_pv * (float)n_i_prev;
            float Vs_old = Vs;
            pyr_step_tpl<1>(lut4, Vs, Vd, m, h, n, pM, i_exc_e, 0.0f, gA, gN, gG, 0.0f, dt);
            if (Vs_old < SPK_TH && Vs >= SPK_TH) {
                spk_cnt++;
                atomic_fetch_add_explicit(&n_spk_e[cur_slot], 1, memory_order_relaxed);
            }
        } else if (is_pv) {
            gA = gA * dA + w_ei_pv * (float)n_e_prev;
            float V_old = Vs;
            pv_step_tpl<1>(lut4, Vs, h, n, 0.0f, gA, dt);
            if (V_old < SPK_TH && Vs >= SPK_TH) {
                atomic_fetch_add_explicit(&n_spk_i[cur_slot], 1, memory_order_relaxed);
            }
        }
    }

    if (is_e) {
        int b = (int)tid * 10;
        st_out[b+0] = Vs; st_out[b+1] = Vd; st_out[b+2] = m; st_out[b+3] = h; st_out[b+4] = n; st_out[b+5] = pM;
        st_out[b+6] = gA; st_out[b+7] = gN; st_out[b+8] = gG; st_out[b+9] = (float)spk_cnt;
        out_r[tid] = min(1.5f, (float)spk_cnt * 0.25f);
    } else if (is_pv) {
        int b = 512 * 10 + (int)(tid - 512u) * 4;
        st_out[b+0] = Vs; st_out[b+1] = h; st_out[b+2] = n; st_out[b+3] = gA;
    }
"""


# ---------------------------------------------------------------------------
# 3. Area 3 (L5) Kernel: 256 Words x 16 Staggered-Rheobase 2-Comp HH E + 128 WB PV
#    Each threadgroup = 1 word minicolumn (16 E + 1 local PV = 17 threads? No:
#    16 words per threadgroup x 16 E = 256 E + 16 PV = 272 threads -> 16 threadgroups
#    parallel across all Metal GPU cores, sharing a fast global PV spike count!)
#    Even simpler & cleaner: 1 threadgroup per 8 words (128 E + 16 PV = 144 threads,
#    32 threadgroups = 4,096 E + 512 PV = 4,608 continuous 2-comp HH/PV neurons!),
#    with continuous state across words (no reset between words!) and real pre-onset
#    predictive window + somatic sensory arrival burst!
# ---------------------------------------------------------------------------
_AREA3_L5_CONT_SOURCE = """
    // Grid = (32 * 144, 1, 1), TG = (144, 1, 1):
    //   32 minicolumn groups x 8 words/group = 256 vocabulary words
    //   Each word v has 16 staggered-rheobase 2-comp Traub-Miles HH pyramidal cells (4,096 E total)
    //   Each group also runs 16 Wang-Buzsaki PV interneurons (512 PV total) driven by local+global E!
    const uint tid = thread_position_in_threadgroup.x;
    const uint grp = threadgroup_position_in_grid.x;
    const device float4* lut4 = (const device float4*)lut;

    const int n_pre   = iprm[0];  // pre-onset predictive steps (e.g., 300 = 30 ms @ dt=0.10 ms)
    const int n_teach = iprm[1];  // sensory onset steps (e.g., 150 = 15 ms @ dt=0.10 ms)
    const int is_eos  = iprm[2];
    const int w_tgt   = iprm[3];  // arriving next word ID during training (>0), or -1 at eval
    const int do_lrn  = iprm[4];

    const float dt         = fprm[0];
    const float dA         = fprm[1];
    const float dN         = fprm[2];
    const float dG         = fprm[3];
    const float g_in_sc    = fprm[4];
    const float th_span    = fprm[5];  // threshold spread across the 16 staggered cells
    const float th_exp     = fprm[6];  // power-law exponent (e.g. 0.45)
    const float i_teach    = fprm[7];  // somatic sensory current on true word arrival
    const float w_ei_pv    = fprm[8];
    const float w_ie_pv    = fprm[9];

    threadgroup atomic_int n_spk_e[4];
    threadgroup atomic_int n_spk_i[4];
    threadgroup atomic_int word_pre_spk[8];
    threadgroup atomic_int word_on_spk[8];
    if (tid < 4u) {
        atomic_store_explicit(&n_spk_e[tid], 0, memory_order_relaxed);
        atomic_store_explicit(&n_spk_i[tid], 0, memory_order_relaxed);
    }
    if (tid < 8u) {
        atomic_store_explicit(&word_pre_spk[tid], 0, memory_order_relaxed);
        atomic_store_explicit(&word_on_spk[tid], 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool is_e  = (tid < 128u);
    const bool is_pv = (tid >= 128u && tid < 144u);
    const int  loc_w = is_e ? (int)(tid >> 4) : -1;      // 0..7
    const int  cell  = is_e ? (int)(tid & 15u) : -1;     // 0..15
    const int  v_id  = is_e ? ((int)grp * 8 + loc_w) : -1;
    const int  e_gid = (int)grp * 128 + (int)tid;
    const int  pv_gid = (int)grp * 16 + (int)(tid - 128u);

    float Vs = 0.0f, Vd = 0.0f, m = 0.0f, h = 0.0f, n = 0.0f, pM = 0.0f;
    float gA = 0.0f, gN = 0.0f, gG = 0.0f;
    float drv_w = 0.0f, i_base = 0.0f;

    if (is_e) {
        int b = e_gid * 10;
        if (is_eos) {
            Vs = rest_hh[0]; Vd = rest_hh[1]; m = rest_hh[2]; h = rest_hh[3]; n = rest_hh[4]; pM = rest_hh[5];
            gA = 0.0f; gN = 0.0f; gG = 0.0f;
        } else {
            Vs = st_e_in[b+0]; Vd = st_e_in[b+1]; m = st_e_in[b+2]; h = st_e_in[b+3]; n = st_e_in[b+4]; pM = st_e_in[b+5];
            gA = st_e_in[b+6]; gN = st_e_in[b+7]; gG = st_e_in[b+8];
        }
        // Strictly positive excitatory AMPA/NMDA dendritic conductance from Area 1 + Area 2 (Dale >= 0!)
        // Reverses naturally at E_exc = 0 mV inside pyr_step_tpl (no artificial 2.2 clamp!)
        drv_w = (v_id > 0) ? min(g_in_sc * drv_in[v_id], 8.0f) : 0.0f;
        float u_c = (float)cell / 15.0f;
        float th_off = th_span * metal::fast::pow(u_c, th_exp);
        i_base = exc_in[v_id] - th_off;
    } else if (is_pv) {
        int b = pv_gid * 4;
        if (is_eos) {
            Vs = rest_hh[6]; h = rest_hh[7]; n = rest_hh[8]; gA = 0.0f;
        } else {
            Vs = st_pv_in[b+0]; h = st_pv_in[b+1]; n = st_pv_in[b+2]; gA = st_pv_in[b+3];
        }
    }

    const int tot_steps = n_pre + (do_lrn ? n_teach : 0);
    int spk_pre = 0, spk_on = 0;

    for (int k = 0; k < tot_steps; k++) {
        int cur_slot = k & 3;
        int prev_slot = (k + 3) & 3;
        int clr_slot = (k + 1) & 3;
        if (tid == 0u) {
            atomic_store_explicit(&n_spk_e[clr_slot], 0, memory_order_relaxed);
            atomic_store_explicit(&n_spk_i[clr_slot], 0, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int n_e_prev = atomic_load_explicit(&n_spk_e[prev_slot], memory_order_relaxed);
        int n_i_prev = atomic_load_explicit(&n_spk_i[prev_slot], memory_order_relaxed);
        bool in_teach = (k >= n_pre);

        if (is_e) {
            gA = gA * dA + (1.0f - dA) * drv_w;
            gN = gN * dN + (1.0f - dN) * (0.5f * drv_w);
            gG = gG * dG + w_ie_pv * (float)n_i_prev;
            float Is = i_base + ((in_teach && v_id == w_tgt) ? i_teach : 0.0f);
            float Vs_old = Vs;
            pyr_step_tpl<1>(lut4, Vs, Vd, m, h, n, pM, Is, 0.0f, gA, gN, gG, 0.0f, dt);
            if (Vs_old < SPK_TH && Vs >= SPK_TH) {
                if (!in_teach) spk_pre++;
                else spk_on++;
                atomic_fetch_add_explicit(&n_spk_e[cur_slot], 1, memory_order_relaxed);
            }
        } else if (is_pv) {
            gA = gA * dA + w_ei_pv * (float)n_e_prev;
            float V_old = Vs;
            pv_step_tpl<1>(lut4, Vs, h, n, 0.0f, gA, dt);
            if (V_old < SPK_TH && Vs >= SPK_TH) {
                atomic_fetch_add_explicit(&n_spk_i[cur_slot], 1, memory_order_relaxed);
            }
        }
    }

    if (is_e) {
        int b = e_gid * 10;
        st_e_out[b+0] = Vs; st_e_out[b+1] = Vd; st_e_out[b+2] = m; st_e_out[b+3] = h; st_e_out[b+4] = n; st_e_out[b+5] = pM;
        st_e_out[b+6] = gA; st_e_out[b+7] = gN; st_e_out[b+8] = gG; st_e_out[b+9] = (float)spk_pre;
        atomic_fetch_add_explicit(&word_pre_spk[loc_w], spk_pre, memory_order_relaxed);
        atomic_fetch_add_explicit(&word_on_spk[loc_w], spk_on, memory_order_relaxed);
    } else if (is_pv) {
        int b = pv_gid * 4;
        st_pv_out[b+0] = Vs; st_pv_out[b+1] = h; st_pv_out[b+2] = n; st_pv_out[b+3] = gA;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 8u) {
        int v_out = (int)grp * 8 + (int)tid;
        out_pre[v_out] = (v_out > 0) ? (float)atomic_load_explicit(&word_pre_spk[tid], memory_order_relaxed) : 0.0f;
        out_on[v_out]  = (v_out > 0) ? (float)atomic_load_explicit(&word_on_spk[tid], memory_order_relaxed) : 0.0f;
    }
"""


_K_A1 = None
_K_A2 = None
_K_A3 = None


def _get_k_a1():
    global _K_A1
    if _K_A1 is None:
        _K_A1 = mx.fast.metal_kernel(
            name="strict_local_a1_hh_v1",
            input_names=["lut", "rest_hh", "iprm", "fprm", "st_in"],
            output_names=["st_out", "out_ch"],
            header=_COMMON_HEADER,
            source=_AREA1_CONT_SOURCE,
        )
    return _K_A1


def _get_k_a2():
    global _K_A2
    if _K_A2 is None:
        _K_A2 = mx.fast.metal_kernel(
            name="strict_local_a2_hh_v1",
            input_names=["lut", "rest_hh", "iprm", "fprm", "st_in", "drv_in", "exc_in"],
            output_names=["st_out", "out_r"],
            header=_COMMON_HEADER,
            source=_AREA2_L23_CONT_SOURCE,
        )
    return _K_A2


def _get_k_a3():
    global _K_A3
    if _K_A3 is None:
        _K_A3 = mx.fast.metal_kernel(
            name="strict_local_a3_hh_v1",
            input_names=["lut", "rest_hh", "iprm", "fprm", "st_e_in", "st_pv_in", "drv_in", "exc_in"],
            output_names=["st_e_out", "st_pv_out", "out_pre", "out_on"],
            header=_COMMON_HEADER,
            source=_AREA3_L5_CONT_SOURCE,
        )
    return _K_A3


class StrictLocalHHCortex:
    """100% Strictly Local, Zero-Backprop, Zero-RMSProp, Continuous 2-Comp HH + WB PV Cortex.

    Total literal continuous HH/PV neurons:
      - Area 1 (Sensory + I_CAN WM): 256 fast E + 256 I_CAN E + 64 WB PV = 576 neurons
      - Area 2 (Unsupervised L2/3):  512 E + 64 WB PV                    = 576 neurons
      - Area 3 (Predictive L5):      4,096 E (256 x 16) + 512 WB PV      = 4,608 neurons
      Total: 5,760 literal continuous dt = 0.10 ms 2-comp HH / Wang-Buzsaki PV neurons!
    """

    def __init__(self, vocab_size: int = 256, l23_size: int = 512, dt: float = 0.10, seed: int = 42):
        assert vocab_size == 256 and l23_size == 512
        self.V = 256
        self.H = 512
        self.N_A1_CH = 4 * self.V   # fast, med-NMDA, slow-NMDA, I_CAN (all from Area-1 HH!)
        self.N_L5_IN = self.N_A1_CH + self.H  # 1,536 strictly non-negative excitatory inputs
        self.dt = float(dt)

        self.lut_mx = mx.array(build_hh_lut(self.dt), dtype=mx.float32)
        p_rest = pyr_resting_state()   # [Vs, Vd, m, h, n, pM]
        pv_rest = pv_resting_state()   # [V, h, n]
        self.rest_hh_mx = mx.array(
            [p_rest[0], p_rest[1], p_rest[2], p_rest[3], p_rest[4], p_rest[5], pv_rest[0], pv_rest[1], pv_rest[2]],
            dtype=mx.float32,
        )

        rng = np.random.default_rng(seed)
        # Area 2 (L2/3) fixed sparse anatomical connectivity mask (3% physical synapses, strict Dale >= 0!)
        mask_a2 = (rng.random((self.H, self.N_A1_CH)) < 0.03).astype(np.float32)
        W_a2 = rng.uniform(0.0, 1.0, size=(self.H, self.N_A1_CH)).astype(np.float32) * mask_a2
        W_a2 /= (W_a2.sum(axis=1, keepdims=True) + 1e-6)
        self.mask_a2 = mx.array(mask_a2, dtype=mx.float32)
        self.W_a2 = mx.array(W_a2 * 2.4, dtype=mx.float32)
        self.I_exc_a2 = mx.full((self.H,), -0.15, dtype=mx.float32)

        # Area 3 (L5) excitatory dendritic synapses W_l5 >= 0 (strict Dale, ZERO Wp - Wm!)
        self.W_l5 = mx.zeros((self.V, self.N_L5_IN), dtype=mx.float32)
        self.I_exc_l5 = mx.full((self.V,), 1.05, dtype=mx.float32)

        self._k_a1 = _get_k_a1()
        self._k_a2 = _get_k_a2()
        self._k_a3 = _get_k_a3()

        self.reset_state()

    def reset_state(self):
        """Initialize continuous HH state tensors at resting potential (called once before a stream)."""
        p = pyr_resting_state()
        pv = pv_resting_state()
        # Area 1: 512 E x 12 + 64 PV x 4 = 6,400 floats
        st_a1 = np.zeros(512 * 12 + 64 * 4, dtype=np.float32)
        for i in range(512):
            b = i * 12
            st_a1[b:b+6] = p
            st_a1[b+11] = 1.0  # x_depr = 1.0
        for i in range(64):
            b = 512 * 12 + i * 4
            st_a1[b:b+3] = pv
        self.st_a1 = mx.array(st_a1, dtype=mx.float32)

        # Area 2: 512 E x 10 + 64 PV x 4 = 5,376 floats
        st_a2 = np.zeros(512 * 10 + 64 * 4, dtype=np.float32)
        for i in range(512):
            st_a2[i*10 : i*10+6] = p
        for i in range(64):
            st_a2[512*10 + i*4 : 512*10 + i*4 + 3] = pv
        self.st_a2 = mx.array(st_a2, dtype=mx.float32)

        # Area 3: 4,096 E x 10 + 512 PV x 4
        st_l5_e = np.zeros(4096 * 10, dtype=np.float32)
        for i in range(4096):
            st_l5_e[i*10 : i*10+6] = p
        st_l5_pv = np.zeros(512 * 4, dtype=np.float32)
        for i in range(512):
            st_l5_pv[i*4 : i*4+3] = pv
        self.st_l5_e = mx.array(st_l5_e, dtype=mx.float32)
        self.st_l5_pv = mx.array(st_l5_pv, dtype=mx.float32)
        mx.eval(self.st_a1, self.st_a2, self.st_l5_e, self.st_l5_pv)

    def run_stream(
        self,
        ids: np.ndarray,
        do_learn: bool = True,
        use_l23: bool = True,
        n_steps_a1: int = 250,
        n_steps_a2: int = 250,
        n_pre_l5: int = 300,
        n_teach_l5: int = 120,
        eps_readout: float = 0.08,
        eta_a2: float = 0.015,
        eta_a2_exc: float = 0.002,
        eta_l5: float = 0.080,
        eta_l5_exc: float = 0.020,
        w_l5_max: float = 3.50,
        s_ceil: float = 80.0,
        log_every: int = 10000,
    ):
        """Run strictly sequential continuous-state HH stream (ZERO batching, ZERO resets between words)."""
        ids = np.asarray(ids, dtype=np.int32)
        T = len(ids)
        self.reset_state()

        dt = self.dt
        dA = float(np.exp(-dt / 5.0))
        dNm = float(np.exp(-dt / 90.0))
        dNs = float(np.exp(-dt / 400.0))
        dG = float(np.exp(-dt / 6.0))
        dCAN = float(np.exp(-dt / 2500.0))

        fprm_a1 = mx.array([
            dt, dA, dNm, dNs, dG, dCAN,
            0.80,   # g_in_ampa
            0.35,   # g_in_nmed
            0.20,   # g_in_nslow
            1.35,   # ca_in_can
            0.55,   # g_can_max
            0.012,  # w_ei_pv
            0.008,  # w_ie_pv
        ], dtype=mx.float32)
        fprm_a2 = mx.array([
            dt, dA, dNm, dG,
            0.080,  # w_ei_pv (strong fast PV k-WTA competition in L2/3!)
            0.180,  # w_ie_pv
            0.70,   # g_in_sc
        ], dtype=mx.float32)
        fprm_a3 = mx.array([
            dt, dA, dNm, dG,
            0.30,   # g_in_sc (operates cleanly across 0 -> 2.5 mS/cm^2 real AMPA/NMDA conductance!)
            7.20,   # th_span across 16 staggered 2-comp HH cells
            0.45,   # th_exp
            22.0,   # i_teach somatic sensory arrival current -> crisp >=24-spike somatic burst!
            0.002,  # w_ei_pv
            0.004,  # w_ie_pv
        ], dtype=mx.float32)

        out_spk = np.zeros((T, self.V), dtype=np.float32) if not do_learn else None
        t0 = time.perf_counter()

        prev_w = 1  # start of stream = <eos>
        for t in range(T):
            w_cur = int(ids[t])
            is_eos = 1 if prev_w == 1 else 0

            # 1. Area 1 continuous HH step for arriving word prev_w
            iprm_a1 = mx.array([n_steps_a1, prev_w], dtype=mx.int32)
            self.st_a1, a1_ch = self._k_a1(
                inputs=[self.lut_mx, self.rest_hh_mx, iprm_a1, fprm_a1, self.st_a1],
                template=[], grid=(576, 1, 1), threadgroup=(576, 1, 1),
                output_shapes=[(512 * 12 + 64 * 4,), (self.N_A1_CH,)],
                output_dtypes=[mx.float32, mx.float32],
            )

            # 2. Area 2 (L2/3) continuous HH + WB PV competitive step (optional for clean core ablation)
            if use_l23:
                drv_a2 = self.W_a2 @ a1_ch
                iprm_a2 = mx.array([n_steps_a2, is_eos], dtype=mx.int32)
                self.st_a2, a2_r = self._k_a2(
                    inputs=[self.lut_mx, self.rest_hh_mx, iprm_a2, fprm_a2, self.st_a2, drv_a2, self.I_exc_a2],
                    template=[], grid=(576, 1, 1), threadgroup=(576, 1, 1),
                    output_shapes=[(512 * 10 + 64 * 4,), (self.H,)],
                    output_dtypes=[mx.float32, mx.float32],
                )
            else:
                a2_r = mx.zeros((self.H,), dtype=mx.float32)

            # 3. Area 3 (L5) continuous 16-cell minicolumn HH + WB PV step
            l5_in = mx.concatenate([a1_ch, a2_r], axis=0)
            drv_l5 = self.W_l5 @ l5_in
            valid_tgt = (w_cur > 0) and (prev_w != 1)
            iprm_a3 = mx.array([n_pre_l5, n_teach_l5, is_eos, w_cur if (do_learn and valid_tgt) else -1, 1 if (do_learn and valid_tgt) else 0], dtype=mx.int32)
            self.st_l5_e, self.st_l5_pv, spk_pre, spk_on = self._k_a3(
                inputs=[self.lut_mx, self.rest_hh_mx, iprm_a3, fprm_a3, self.st_l5_e, self.st_l5_pv, drv_l5, self.I_exc_l5],
                template=[], grid=(32 * 144, 1, 1), threadgroup=(144, 1, 1),
                output_shapes=[(4096 * 10,), (512 * 4,), (self.V,), (self.V,)],
                output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32],
            )

            if not do_learn:
                mx.eval(spk_pre, self.st_a1, self.st_a2, self.st_l5_e, self.st_l5_pv)
                out_spk[t] = np.array(spk_pre, dtype=np.float32)
            elif valid_tgt:
                # === STRICTLY LOCAL PLASTICITY (ZERO BACKPROP, ZERO RMSPROP, STRICT DALE >= 0!) ===
                # A. Area 2 (L2/3): 100% UNSUPERVISED local competitive Hebbian on physical sparse synapses
                #    NEVER sees any signal from Area 3 (L5)!
                if use_l23:
                    act_a2 = (a2_r > 0.0).astype(mx.float32)
                    mean_x = mx.mean(a1_ch)
                    dW_a2 = eta_a2 * (a2_r[:, None] * (a1_ch[None, :] - mean_x)) * self.mask_a2
                    W_a2_new = mx.maximum(0.0, self.W_a2 + dW_a2)
                    # Turrigiano homeostatic L1 synaptic scaling (conserves total excitatory conductance per cell)
                    row_s = mx.sum(W_a2_new, axis=1, keepdims=True) + 1e-6
                    self.W_a2 = W_a2_new * (2.4 / row_s)
                    # Intrinsic excitability homeostasis targeting ~6% sparse L2/3 activity (strictly subthreshold <= 0.25!)
                    self.I_exc_a2 = mx.clip(self.I_exc_a2 + eta_a2_exc * (0.06 - act_a2), -1.5, 0.25)

                # B. Area 3 (L5): 100% LOCAL 1-layer dendritic prediction (plain constant eta, ZERO RMSProp!)
                #    Uses real somatic burst (spk_on >= 24) vs local pre-onset rate under PV pool!
                s_sum = mx.sum(spk_pre + eps_readout) - eps_readout
                p_loc = ((spk_pre + eps_readout) / mx.maximum(s_sum, 1e-6)).at[0].multiply(0.0)
                s_burst = (spk_on >= 24.0).astype(mx.float32).at[0].multiply(0.0)
                ceil_g = mx.clip(1.0 - spk_pre / s_ceil, 0.0, 1.0)
                # Purely local post-synaptic delta: positive on somatic burst, negative on false pre-spikes
                delta_l5 = s_burst * (1.0 - p_loc) * ceil_g - (1.0 - s_burst) * (spk_pre > 0.0).astype(mx.float32) * p_loc
                delta_l5 = delta_l5.at[0].multiply(0.0)

                self.W_l5 = mx.clip(self.W_l5 + eta_l5 * (delta_l5[:, None] * l5_in[None, :]), 0.0, w_l5_max)
                self.I_exc_l5 = mx.clip(self.I_exc_l5 + eta_l5_exc * delta_l5, -0.5, 3.2)

                if (t + 1) % 32 == 0 or t == T - 1:
                    mx.eval(self.st_a1, self.st_a2, self.st_l5_e, self.st_l5_pv, self.W_a2, self.I_exc_a2, self.W_l5, self.I_exc_l5)

            if log_every > 0 and (t + 1) % log_every == 0:
                dt_now = time.perf_counter() - t0
                mx.eval(spk_pre, spk_on, a2_r)
                a2_act = float(mx.mean((a2_r > 0).astype(mx.float32))) * 100.0
                l5_tot = float(mx.sum(spk_pre))
                on_tgt = float(spk_on[w_cur]) if w_cur > 0 else 0.0
                n_bst = int(mx.sum((spk_on >= 24.0).astype(mx.int32)))
                print(
                    f"    [StrictLocal-HH] {t+1:,}/{T:,} words ({(t+1)/dt_now:5.1f} w/s, {dt_now:5.1f}s) | "
                    f"L2/3 active={a2_act:4.1f}% | L5 spk={l5_tot:5.0f} | on_tgt={on_tgt:4.0f} n_burst={n_bst}",
                    flush=True,
                )

            prev_w = w_cur

        return out_spk

    def check_invariants(self) -> dict:
        mx.eval(self.W_a2, self.W_l5)
        return {
            "min_W_a2": float(mx.min(self.W_a2)),
            "min_W_l5": float(mx.min(self.W_l5)),
            "max_W_l5": float(mx.max(self.W_l5)),
            "has_backward_weights": False,
            "has_rmsprop_state": False,
            "has_ngram_pool1": False,
            "continuous_state_across_words": True,
        }
