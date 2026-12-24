"""p43w_cortex: p43_cortex + the same plausible options for the hidden->input feedback (BWb, BWa).

What is happening, in plain words:
  Besides the readout feedback (output -> hidden, BQ), Exp 43 sends error from the hidden cells back to the
  word-feature layer through feedback synapses BWb (from basal) and BWa (from apical) that copy the forward
  input->hidden weights' learned changes. Here they get the same treatment as BQ:
    bw_mode 'kp'  : random start, then the same local update as the forward synapse
    bw_sleep_*    : sleep bouts - input-layer cells fire independent noise, the HH basal / apical compartments
                    answer through Wb / Wa, and each feedback synapse learns (hidden deviation x input noise) - decay
    bw_rate_sd / bw_noise : per-synapse fixed rate multipliers and per-step noise
Original header follows.

p43_cortex: copy of hh-cortex Exp 43 (bac_q6_hh_cortex.py) with switchable feedback pathways.

What is happening here, in plain words:
  The original model sends each output cell's error back to the hidden cells through feedback synapses (BQ)
  that are a perfect copy of the forward synapses (Q). This file keeps everything else identical and lets us
  swap that one pathway for biologically plausible versions:
    - fb_mode 'exact'  : original (zero start, identical updates -> perfect copy)
    - fb_mode 'fa'     : random fixed feedback (feedback alignment)
    - fb_mode 'kp'     : random start, then the same local update as the forward synapse (Kolen-Pollack, no decay)
    - fb_rate_sd/fb_noise : each feedback synapse has its own fixed rate multiplier and per-step noise
    - sleep_* : offline "sleep" bouts - hidden cells fire independent noise, output cells answer through Q,
                feedback synapses learn Hebbian (output rate deviation x hidden noise) with decay, forward frozen
    - cf_* : climbing-fibre style teaching - instead of a small graded nudge, a cell whose error crosses its own
             threshold gets one strong all-or-none depolarising input (on- or off-unit of its push-pull pair)
    - freeze_e : word-feature table E does not learn (removes the hidden->input feedback pathway)
  Each cell/synapse uses only its own signals; the only extra numbers logged are alignment diagnostics.
"""
"""Larkum BAC-Firing 2-Compartment L2/3_2 + Spiking Hebbian Induction Head + 64-Cell Q6 Quartic L5_2
Continuous dt = 0.10 ms Hodgkin-Huxley Cortical Language Model (Exp 43 — GPT-2 PPL Barrier Breaker!).

ANNOTATION (Separate, Annotated, Reversible Module — Does NOT modify existing working files):
  Ports our Exp 42b breakthrough (-3.10 PPL on Pool 2 alone, beating the non-BAC softmax ceiling with
  ZERO softmax!) directly into 100% literal continuous dt = 0.10 ms Traub-Miles HH spikes:

  1. Two-Compartment Larkum (2013) BAC-Firing L2/3_2 (8 * H literal Traub-Miles HH neurons/reader):
       - Basal HH compartment (`4 * H` HH E): integrates 8 ordered word lags + 6 slow NMDA traces +
         1-step local recurrence `h_{t-1}` (ZERO BPTT!) + story-entity trace `q_st` -> real HH rate `h_b`.
       - Apical Ca2+-plateau HH compartment (`4 * H` HH E): integrates full contextual drive + `q_st`
         -> real HH plateau gate `h_a`.
       - BAC Coincidence Output: `h = h_b * h_a` (exact multiplicative dendritic gating in real HH spikes!).
       - Phase-2 Target Echo is physically simulated in dt = 0.10 ms HH spikes for BOTH compartments
         (`dh_b` gated by `h_a`, `dh_a` gated by `h_b`) via zero-start reciprocal feedback (`BQ`, `BWb`, `BWa`).

  2. Biophysical Spiking Hebbian Induction Head (`M_ind` in L5_2 — Olsson et al. 2022, 100% local!):
       - Within each story (cleared at <eos>), local pre x post STP binds sparse quadratic NMDA keys
         `k_ind = [WK_ind @ [lag0, lag1, h]]_+^2` (96-dim) to arriving word `w_t`:
             M_ind <- 0.985 * M_ind + onehot(w_t) (x) k_ind^T,   Z_ind <- 0.985 * Z_ind + k_ind
       - Retrieves exact in-context `[A, B] ... [A] -> B` continuations in O(1) with ZERO softmax & ZERO token table!

  3. 64-Cell Q6 Cortical Minicolumn L5_2 (65,536 literal continuous dt = 0.10 ms Traub-Miles HH E/reader):
       - `th(u) = th0 + span * u^0.42` (zero background noise on z <= 0, smooth convex 380:1 dynamic range!)
       - Total at H = 1,024: **73,728 literal continuous dt = 0.10 ms HH neurons/reader** (`2.36M` across P = 32!).

  Strict Biological Invariants:
    - 100% continuous dt = 0.10 ms Traub-Miles HH ODEs (exact LUT parity with neurons.py)
    - 100% Dale's Law (`min(all synapses) >= 0.0`)
    - ZERO softmax anywhere, ZERO backprop, ZERO BPTT, ZERO weight copying (`max|Q-BQ| == 0.0`)
"""

import time
import numpy as np
import mlx.core as mx

from .neurons import build_hh_lut, pyr_resting_state, pv_resting_state
from .deep_hh_cortex import _DEEP_HEADER, _get_dk_l23, _get_dk_echo, _dale_step_mx, TG_ECHO
from .logrheo32_hh_cortex import _LOG32_HEADER


# Biophysical AMPA-Saturated 64-Cell Q6 L5_2 HH Kernel (prevents Traub-Miles Na+ depolarization block!).
# Real AMPA receptors reverse at E_AMPA = 0 mV, capping dendritic excitatory current below the ~55 uA/cm^2
# depolarization-block fold so population firing stays strictly monotonic (0 -> 695 spikes, ZERO softmax!).
_BAC_Q6_L5_HH_SOURCE = """
    const uint tid = thread_position_in_threadgroup.x;
    const uint r   = threadgroup_position_in_grid.x;
    const device float4* lut4 = (const device float4*)lut;

    const int n_steps  = iprm[0];
    const int V_dim    = iprm[1];
    const int WPT      = V_dim / 256;
    const int do_lrn   = iprm[2];

    const float dt       = fprm[0];
    const float eps_pv   = fprm[1];
    const float l5_gain  = fprm[2];
    const float l5_irheo = fprm[3];
    const float th_scale = fprm[4];
    const float exp_p    = fprm[5];
    const float r_ceil   = fprm[6];
    const float th0_l5   = fprm[7];

    threadgroup float tg_red[TG_ECHO];
    const float Vs_rest = rest_hh[0], m_rest = rest_hh[1], h_rest = rest_hh[2], n_rest = rest_hh[3], pM_rest = rest_hh[4];

    float local_r[4];
    float local_sum = 0.0f;
    const int base_r = (int)r * V_dim;

    for (int wi = 0; wi < WPT; wi++) {
        int v = wi * 256 + (int)tid;
        int spk_v = 0;
        if (v > 0) {
            float zv = z_in[base_r + v];
            float I_sig = l5_gain * zv;
            if (l5_irheo - th0_l5 + I_sig > 1.3f) {
                for (int stg = 0; stg < N_STAG_LOG32; stg++) {
                    float u_s = (float)stg / (float)(N_STAG_LOG32 - 1);
                    float th_off = th0_l5 + th_scale * metal::fast::pow(u_s, exp_p);
                    float ic = min(l5_irheo - th_off + I_sig, 46.0f);  // biophysical AMPA conductance saturation!
                    if (ic > 1.3f) {
                        float Vs = Vs_rest, m = m_rest, h = h_rest, n = n_rest, pM = pM_rest;
                        for (int k = 0; k < n_steps; k++) {
                            if (hh_pyr_step_gaba(lut4, Vs, m, h, n, pM, ic, 0.0f, dt)) spk_v++;
                        }
                    } else {
                        break;
                    }
                }
            }
        }
        float rv = (v > 0) ? (float)spk_v : 0.0f;
        local_r[wi] = rv;
        out_spk[base_r + v] = rv;
        if (v > 0) local_sum += (rv + eps_pv);
    }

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

_K_BAC_Q6_L5 = None


def _get_k_bac_q6_l5():
    global _K_BAC_Q6_L5
    if _K_BAC_Q6_L5 is None:
        _K_BAC_Q6_L5 = mx.fast.metal_kernel(
            name="bac_q6_l5_hh_v1",
            input_names=["lut", "rest_hh", "iprm", "fprm", "z_in", "cur_ids", "valid_in"],
            output_names=["out_spk", "out_p2_act", "out_err"],
            header=_LOG32_HEADER,
            source=_BAC_Q6_L5_HH_SOURCE,
        )
    return _K_BAC_Q6_L5


# Push-Pull ON/OFF Basal Dendrite L2/3_2 HH Kernel (2 ON + 2 OFF = 4 literal dt=0.10 ms Traub-Miles HH E/col).
# Produces zero-centered signed firing-rate contrast h_b = (spk_on - spk_off) / rmax in [-1.25, +1.25],
# matching cortical ON/OFF opponent microcolumns so Larkum BAC coincidence `h_b * h_a` preserves full +/- polarity!
_BAC_BASAL_HH_SOURCE = """
    const uint gid = thread_position_in_grid.x;
    const device float4* lut4 = (const device float4*)lut;
    const int n_steps    = iprm[0];
    const float dt       = fprm[0];
    const float l23_gain = fprm[1];
    const float l23_i0   = fprm[2];
    const float l23_rmax = fprm[3];

    const float Vs_rest = rest_hh[0], m_rest = rest_hh[1], h_rest = rest_hh[2], n_rest = rest_hh[3], pM_rest = rest_hh[4];
    const float a_h = a_h_in[gid];
    int spk_on = 0, spk_off = 0;
    for (int tw = 0; tw < 2; tw++) {
        float tw_off = ((float)tw - 0.5f) * 0.60f;
        float I_on  = min(l23_i0 + tw_off + l23_gain * a_h, 36.0f);
        float I_off = min(l23_i0 + tw_off - l23_gain * a_h, 36.0f);
        if (I_on > 1.3f) {
            float Vs = Vs_rest, m = m_rest, h = h_rest, n = n_rest, pM = pM_rest;
            for (int k = 0; k < n_steps; k++) {
                if (hh_pyr_step_gaba(lut4, Vs, m, h, n, pM, I_on, 0.0f, dt)) spk_on++;
            }
        }
        if (I_off > 1.3f) {
            float Vs = Vs_rest, m = m_rest, h = h_rest, n = n_rest, pM = pM_rest;
            for (int k = 0; k < n_steps; k++) {
                if (hh_pyr_step_gaba(lut4, Vs, m, h, n, pM, I_off, 0.0f, dt)) spk_off++;
            }
        }
    }
    out_h[gid] = clamp((float)(spk_on - spk_off) / l23_rmax, -1.25f, 1.25f);
"""

_BAC_BASAL_ECHO_HH_SOURCE = """
    const uint gid = thread_position_in_grid.x;
    const device float4* lut4 = (const device float4*)lut;
    const int n_steps    = iprm[0];
    const int H_dim      = iprm[1];
    const float dt       = fprm[0];
    const float echo_sc  = fprm[1];
    const float l23_gain = fprm[2];
    const float l23_i0   = fprm[3];
    const float l23_rmax = fprm[4];

    const int r = (int)(gid / (uint)H_dim);
    if (valid_in[r] < 0.5f || cur_ids[r] <= 0) {
        out_dh[gid] = 0.0f;
        return;
    }
    const float Vs_rest = rest_hh[0], m_rest = rest_hh[1], h_rest = rest_hh[2], n_rest = rest_hh[3], pM_rest = rest_hh[4];
    const float a_h = a_h_in[gid];
    const float a1  = a_h + echo_sc * a_p1_in[gid];
    const float a2  = a_h + echo_sc * a_p2_in[gid];
    int s_on1 = 0, s_off1 = 0, s_on2 = 0, s_off2 = 0;
    for (int tw = 0; tw < 2; tw++) {
        float tw_off = ((float)tw - 0.5f) * 0.60f;
        float I_on1  = min(l23_i0 + tw_off + l23_gain * a1, 36.0f);
        float I_off1 = min(l23_i0 + tw_off - l23_gain * a1, 36.0f);
        float I_on2  = min(l23_i0 + tw_off + l23_gain * a2, 36.0f);
        float I_off2 = min(l23_i0 + tw_off - l23_gain * a2, 36.0f);
        if (I_on1 > 1.3f) {
            float Vs = Vs_rest, m = m_rest, h = h_rest, n = n_rest, pM = pM_rest;
            for (int k = 0; k < n_steps; k++) if (hh_pyr_step_gaba(lut4, Vs, m, h, n, pM, I_on1, 0.0f, dt)) s_on1++;
        }
        if (I_off1 > 1.3f) {
            float Vs = Vs_rest, m = m_rest, h = h_rest, n = n_rest, pM = pM_rest;
            for (int k = 0; k < n_steps; k++) if (hh_pyr_step_gaba(lut4, Vs, m, h, n, pM, I_off1, 0.0f, dt)) s_off1++;
        }
        if (I_on2 > 1.3f) {
            float Vs = Vs_rest, m = m_rest, h = h_rest, n = n_rest, pM = pM_rest;
            for (int k = 0; k < n_steps; k++) if (hh_pyr_step_gaba(lut4, Vs, m, h, n, pM, I_on2, 0.0f, dt)) s_on2++;
        }
        if (I_off2 > 1.3f) {
            float Vs = Vs_rest, m = m_rest, h = h_rest, n = n_rest, pM = pM_rest;
            for (int k = 0; k < n_steps; k++) if (hh_pyr_step_gaba(lut4, Vs, m, h, n, pM, I_off2, 0.0f, dt)) s_off2++;
        }
    }
    float hp1 = clamp((float)(s_on1 - s_off1) / l23_rmax, -1.25f, 1.25f);
    float hp2 = clamp((float)(s_on2 - s_off2) / l23_rmax, -1.25f, 1.25f);
    out_dh[gid] = (hp2 - hp1) / echo_sc;
"""

_K_BAC_BASAL = None
_K_BAC_BASAL_ECHO = None

# ---------------- Continuous feedback (one ongoing cell, no side simulations) ----------------
# Window 1 (prediction): forward drive only, from rest, exactly as the original forward kernels; the final membrane
# state of every unit is saved. Window 2 (feedback): the same units continue from that state with forward drive plus
# the feedback current; the learning signal is late firing - early firing of the same cell.
_STATE_PREP = """
    const float Vs_rest = rest_hh[0], m_rest = rest_hh[1], h_rest = rest_hh[2], n_rest = rest_hh[3], pM_rest = rest_hh[4];
"""
_BASAL_FWD_STATE_SRC = """
    const uint gid = thread_position_in_grid.x;
    const device float4* lut4 = (const device float4*)lut;
    const int n_steps = iprm[0];
    const float dt = fprm[0], l23_gain = fprm[1], l23_i0 = fprm[2], l23_rmax = fprm[3];
""" + _STATE_PREP + """
    const float a_h = a_h_in[gid];
    int spk_on = 0, spk_off = 0;
    for (int tw = 0; tw < 2; tw++) {
        float tw_off = ((float)tw - 0.5f) * 0.60f;
        for (int pol = 0; pol < 2; pol++) {
            float I = min(l23_i0 + tw_off + (pol == 0 ? 1.0f : -1.0f) * l23_gain * a_h, 36.0f);
            float Vs = Vs_rest, m = m_rest, h = h_rest, n = n_rest, pM = pM_rest;
            int sp = 0;
            if (I > 1.3f) { for (int k = 0; k < n_steps; k++) if (hh_pyr_step_gaba(lut4, Vs, m, h, n, pM, I, 0.0f, dt)) sp++; }
            if (pol == 0) spk_on += sp; else spk_off += sp;
            int u = (int)gid * 20 + (tw * 2 + pol) * 5;
            st_out[u] = Vs; st_out[u + 1] = m; st_out[u + 2] = h; st_out[u + 3] = n; st_out[u + 4] = pM;
        }
    }
    out_h[gid] = clamp((float)(spk_on - spk_off) / l23_rmax, -1.25f, 1.25f);
"""
_BASAL_CONT_SRC = """
    const uint gid = thread_position_in_grid.x;
    const device float4* lut4 = (const device float4*)lut;
    const int n_steps = iprm[0], H_dim = iprm[1];
    const float dt = fprm[0], l23_gain = fprm[1], l23_i0 = fprm[2], l23_rmax = fprm[3];
    const int r = (int)(gid / (uint)H_dim);
    if (valid_in[r] < 0.5f || cur_ids[r] <= 0) { out_h[gid] = 0.0f; return; }
    const float a = a_h_in[gid] + a_fb_in[gid];
    int spk_on = 0, spk_off = 0;
    for (int tw = 0; tw < 2; tw++) {
        float tw_off = ((float)tw - 0.5f) * 0.60f;
        for (int pol = 0; pol < 2; pol++) {
            float I = min(l23_i0 + tw_off + (pol == 0 ? 1.0f : -1.0f) * l23_gain * a, 36.0f);
            int u = (int)gid * 20 + (tw * 2 + pol) * 5;
            float Vs = st_in[u], m = st_in[u + 1], h = st_in[u + 2], n = st_in[u + 3], pM = st_in[u + 4];
            int sp = 0;
            if (I > 1.3f || Vs > -69.0f) { for (int k = 0; k < n_steps; k++) if (hh_pyr_step_gaba(lut4, Vs, m, h, n, pM, I, 0.0f, dt)) sp++; }
            if (pol == 0) spk_on += sp; else spk_off += sp;
        }
    }
    out_h[gid] = clamp((float)(spk_on - spk_off) / l23_rmax, -1.25f, 1.25f);
"""
_APICAL_FWD_STATE_SRC = """
    const uint gid = thread_position_in_grid.x;
    const device float4* lut4 = (const device float4*)lut;
    const int n_steps = iprm[0];
    const float dt = fprm[0], l23_gain = fprm[1], l23_i0 = fprm[2], l23_rmax = fprm[3];
""" + _STATE_PREP + """
    const float a_h = a_h_in[gid];
    int spk = 0;
    for (int tw = 0; tw < 4; tw++) {
        float tw_off = ((float)tw - 1.5f) * 0.55f;
        float I = l23_i0 + tw_off + l23_gain * a_h;
        float Vs = Vs_rest, m = m_rest, h = h_rest, n = n_rest, pM = pM_rest;
        if (I > 1.3f) { for (int k = 0; k < n_steps; k++) if (hh_pyr_step_gaba(lut4, Vs, m, h, n, pM, I, 0.0f, dt)) spk++; }
        int u = (int)gid * 20 + tw * 5;
        st_out[u] = Vs; st_out[u + 1] = m; st_out[u + 2] = h; st_out[u + 3] = n; st_out[u + 4] = pM;
    }
    out_h[gid] = clamp((float)spk / l23_rmax, 0.0f, 1.25f);
"""
_APICAL_CONT_SRC = """
    const uint gid = thread_position_in_grid.x;
    const device float4* lut4 = (const device float4*)lut;
    const int n_steps = iprm[0], H_dim = iprm[1];
    const float dt = fprm[0], l23_gain = fprm[1], l23_i0 = fprm[2], l23_rmax = fprm[3];
    const int r = (int)(gid / (uint)H_dim);
    if (valid_in[r] < 0.5f || cur_ids[r] <= 0) { out_h[gid] = 0.0f; return; }
    const float a = a_h_in[gid] + a_fb_in[gid];
    int spk = 0;
    for (int tw = 0; tw < 4; tw++) {
        float tw_off = ((float)tw - 1.5f) * 0.55f;
        float I = l23_i0 + tw_off + l23_gain * a;
        int u = (int)gid * 20 + tw * 5;
        float Vs = st_in[u], m = st_in[u + 1], h = st_in[u + 2], n = st_in[u + 3], pM = st_in[u + 4];
        if (I > 1.3f || Vs > -69.0f) { for (int k = 0; k < n_steps; k++) if (hh_pyr_step_gaba(lut4, Vs, m, h, n, pM, I, 0.0f, dt)) spk++; }
    }
    out_h[gid] = clamp((float)spk / l23_rmax, 0.0f, 1.25f);
"""


# ---- Binned kernels for the cell-level calcium rule: same HH arithmetic as the continuous kernels, plus spike counts
# per time bin (bin_steps steps each) so the NMDA factor can follow each compartment's actual spike train.
# Basal writes the on-unit (depolarised side) counts; apical writes its units' counts. Max 32 bins per window.
_BASAL_BIN_SRC = """
    const uint gid = thread_position_in_grid.x;
    const device float4* lut4 = (const device float4*)lut;
    const int n_steps = iprm[0], H_dim = iprm[1], bin_steps = iprm[2], from_state = iprm[3];
    const int NB = n_steps / bin_steps;
    const float dt = fprm[0], l23_gain = fprm[1], l23_i0 = fprm[2], l23_rmax = fprm[3];
    const float Vs_rest = rest_hh[0], m_rest = rest_hh[1], h_rest = rest_hh[2], n_rest = rest_hh[3], pM_rest = rest_hh[4];
    const int r = (int)(gid / (uint)H_dim);
    const float a = a_h_in[gid] + a_fb_in[gid];
    float bins[32]; for (int b = 0; b < 32; b++) bins[b] = 0.0f;
    int spk_on = 0, spk_off = 0;
    const bool skip = (from_state == 1) && (valid_in[r] < 0.5f || cur_ids[r] <= 0);
    for (int tw = 0; tw < 2; tw++) {
        float tw_off = ((float)tw - 0.5f) * 0.60f;
        for (int pol = 0; pol < 2; pol++) {
            float I = min(l23_i0 + tw_off + (pol == 0 ? 1.0f : -1.0f) * l23_gain * a, 36.0f);
            int u = (int)gid * 20 + (tw * 2 + pol) * 5;
            float Vs = Vs_rest, m = m_rest, h = h_rest, n = n_rest, pM = pM_rest;
            if (from_state == 1) { Vs = st_in[u]; m = st_in[u + 1]; h = st_in[u + 2]; n = st_in[u + 3]; pM = st_in[u + 4]; }
            int sp = 0;
            if (!skip && (I > 1.3f || Vs > -69.0f)) {
                for (int k = 0; k < n_steps; k++) {
                    if (hh_pyr_step_gaba(lut4, Vs, m, h, n, pM, I, 0.0f, dt)) { sp++; if (pol == 0) bins[min(k / bin_steps, 31)] += 1.0f; }
                }
            }
            if (pol == 0) spk_on += sp; else spk_off += sp;
            st_out[u] = Vs; st_out[u + 1] = m; st_out[u + 2] = h; st_out[u + 3] = n; st_out[u + 4] = pM;
        }
    }
    out_h[gid] = skip ? 0.0f : clamp((float)(spk_on - spk_off) / l23_rmax, -1.25f, 1.25f);
    for (int b = 0; b < NB; b++) out_bins[(int)gid * NB + b] = bins[b];
"""
_APICAL_BIN_SRC = """
    const uint gid = thread_position_in_grid.x;
    const device float4* lut4 = (const device float4*)lut;
    const int n_steps = iprm[0], H_dim = iprm[1], bin_steps = iprm[2], from_state = iprm[3];
    const int NB = n_steps / bin_steps;
    const float dt = fprm[0], l23_gain = fprm[1], l23_i0 = fprm[2], l23_rmax = fprm[3];
    const float Vs_rest = rest_hh[0], m_rest = rest_hh[1], h_rest = rest_hh[2], n_rest = rest_hh[3], pM_rest = rest_hh[4];
    const int r = (int)(gid / (uint)H_dim);
    const float a = a_h_in[gid] + a_fb_in[gid];
    float bins[32]; for (int b = 0; b < 32; b++) bins[b] = 0.0f;
    int spk = 0;
    const bool skip = (from_state == 1) && (valid_in[r] < 0.5f || cur_ids[r] <= 0);
    for (int tw = 0; tw < 4; tw++) {
        float tw_off = ((float)tw - 1.5f) * 0.55f;
        float I = l23_i0 + tw_off + l23_gain * a;
        int u = (int)gid * 20 + tw * 5;
        float Vs = Vs_rest, m = m_rest, h = h_rest, n = n_rest, pM = pM_rest;
        if (from_state == 1) { Vs = st_in[u]; m = st_in[u + 1]; h = st_in[u + 2]; n = st_in[u + 3]; pM = st_in[u + 4]; }
        if (!skip && (I > 1.3f || Vs > -69.0f)) {
            for (int k = 0; k < n_steps; k++) if (hh_pyr_step_gaba(lut4, Vs, m, h, n, pM, I, 0.0f, dt)) { spk++; bins[min(k / bin_steps, 31)] += 1.0f; }
        }
        st_out[u] = Vs; st_out[u + 1] = m; st_out[u + 2] = h; st_out[u + 3] = n; st_out[u + 4] = pM;
    }
    out_h[gid] = skip ? 0.0f : clamp((float)spk / l23_rmax, 0.0f, 1.25f);
    for (int b = 0; b < NB; b++) out_bins[(int)gid * NB + b] = bins[b];
"""
_K_BIN = {}


def _get_k_bin(which):
    if which not in _K_BIN:
        _K_BIN[which] = mx.fast.metal_kernel(
            name="p43_bin_" + which,
            input_names=["lut", "rest_hh", "iprm", "fprm", "a_h_in", "a_fb_in", "st_in", "cur_ids", "valid_in"],
            output_names=["out_h", "st_out", "out_bins"], header=_DEEP_HEADER,
            source=_BASAL_BIN_SRC if which == "b" else _APICAL_BIN_SRC)
    return _K_BIN[which]

_K_CONT = {}


def _get_k_cont(name):
    if name not in _K_CONT:
        src = {"bf": _BASAL_FWD_STATE_SRC, "bc": _BASAL_CONT_SRC, "af": _APICAL_FWD_STATE_SRC, "ac": _APICAL_CONT_SRC}[name]
        ins = ["lut", "rest_hh", "iprm", "fprm", "a_h_in"] if name.endswith("f") else ["lut", "rest_hh", "iprm", "fprm", "a_h_in", "a_fb_in", "st_in", "cur_ids", "valid_in"]
        outs = ["out_h", "st_out"] if name.endswith("f") else ["out_h"]
        _K_CONT[name] = mx.fast.metal_kernel(name="p43_cont_" + name, input_names=ins, output_names=outs, header=_DEEP_HEADER, source=src)
    return _K_CONT[name]


# Climbing-fibre variant of the basal echo: the strong kick depolarises ONLY the on-unit (event +) or ONLY the
# off-unit (event -) of the push-pull pair; nothing is ever hyperpolarised. a_p2_in carries cf_amp * event.
_BAC_BASAL_CF_HH_SOURCE = _BAC_BASAL_ECHO_HH_SOURCE.replace(
    """        float I_on2  = min(l23_i0 + tw_off + l23_gain * a2, 36.0f);
        float I_off2 = min(l23_i0 + tw_off - l23_gain * a2, 36.0f);""",
    """        float kick = a2 - a1;
        float I_on2  = min(l23_i0 + tw_off + l23_gain * a1 + l23_gain * max(kick, 0.0f), 36.0f);
        float I_off2 = min(l23_i0 + tw_off - l23_gain * a1 + l23_gain * max(-kick, 0.0f), 36.0f);""")
assert _BAC_BASAL_CF_HH_SOURCE != _BAC_BASAL_ECHO_HH_SOURCE
_K_BAC_BASAL_CF = None


def _get_k_bac_basal_cf():
    global _K_BAC_BASAL_CF
    if _K_BAC_BASAL_CF is None:
        _K_BAC_BASAL_CF = mx.fast.metal_kernel(
            name="bac_basal_cf_hh_p43",
            input_names=["lut", "rest_hh", "iprm", "fprm", "a_h_in", "a_p1_in", "a_p2_in", "cur_ids", "valid_in"],
            output_names=["out_dh"],
            header=_DEEP_HEADER,
            source=_BAC_BASAL_CF_HH_SOURCE,
        )
    return _K_BAC_BASAL_CF



def _get_k_bac_basal():
    global _K_BAC_BASAL
    if _K_BAC_BASAL is None:
        _K_BAC_BASAL = mx.fast.metal_kernel(
            name="bac_basal_hh_v1",
            input_names=["lut", "rest_hh", "iprm", "fprm", "a_h_in"],
            output_names=["out_h"],
            header=_DEEP_HEADER,
            source=_BAC_BASAL_HH_SOURCE,
        )
    return _K_BAC_BASAL


def _get_k_bac_basal_echo():
    global _K_BAC_BASAL_ECHO
    if _K_BAC_BASAL_ECHO is None:
        _K_BAC_BASAL_ECHO = mx.fast.metal_kernel(
            name="bac_basal_echo_hh_v1",
            input_names=["lut", "rest_hh", "iprm", "fprm", "a_h_in", "a_p1_in", "a_p2_in", "cur_ids", "valid_in"],
            output_names=["out_dh"],
            header=_DEEP_HEADER,
            source=_BAC_BASAL_ECHO_HH_SOURCE,
        )
    return _K_BAC_BASAL_ECHO


class P43Cortex:
    """Larkum BAC-Firing 2-Compartment HH + Spiking Hebbian Induction + 64-Cell Q6 L5_2 Cortex."""

    K_HIST = 28

    def __init__(
        self,
        vocab_size: int = 1024,
        hidden_dim: int = 1024,
        feat_dim: int = 160,
        n_lag: int = 8,
        dk_ind: int = 96,
        use_ind: bool = False,
        alphas: tuple[float, ...] = (0.55, 0.28, 0.14, 0.06, 0.025, 0.010),
        dt: float = 0.10,
        seed: int = 32,
    ):
        assert vocab_size in (256, 512, 1024)
        assert hidden_dim % 256 == 0
        self.V = int(vocab_size)
        self.H = int(hidden_dim)
        self.D = int(feat_dim)
        self.N_LAG = int(n_lag)
        self.DK_IND = int(dk_ind)
        self.use_ind = bool(use_ind)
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

        rng = np.random.default_rng(seed)
        Ep = rng.uniform(0.0, 0.10, size=(self.V, self.D)).astype(np.float32)
        Em = rng.uniform(0.0, 0.10, size=(self.V, self.D)).astype(np.float32)
        Ep[:2] = 0.0; Em[:2] = 0.0
        self.Ep = mx.array(Ep); self.Em = mx.array(Em)

        sc_w = np.float32(1.0 / np.sqrt(self.DU))
        # Basal dendrite synapses (Dale >= 0, zero-start feedback BWb!)
        self.Wbp = mx.array(rng.uniform(0.0, 1.4 * sc_w, size=(self.H, self.DU)).astype(np.float32))
        self.Wbm = mx.array(rng.uniform(0.0, 1.4 * sc_w, size=(self.H, self.DU)).astype(np.float32))
        self.BWbp = mx.zeros_like(self.Wbp); self.BWbm = mx.zeros_like(self.Wbm)
        self.cbp = mx.zeros((self.H,), dtype=mx.float32); self.cbm = mx.zeros((self.H,), dtype=mx.float32)

        # Apical tuft BAC coincidence gate synapses (Dale >= 0, zero-start feedback BWa!)
        self.Wap = mx.array(rng.uniform(0.0, 1.4 * sc_w, size=(self.H, self.DU)).astype(np.float32))
        self.Wam = mx.array(rng.uniform(0.0, 1.4 * sc_w, size=(self.H, self.DU)).astype(np.float32))
        self.BWap = mx.zeros_like(self.Wap); self.BWam = mx.zeros_like(self.Wam)
        self.cap = mx.full((self.H,), 0.40, dtype=mx.float32); self.cam = mx.zeros((self.H,), dtype=mx.float32)

        # 1-step local recurrence h_{t-1} -> basal L2/3_2 (ZERO BPTT!) & story trace q_st -> L2/3_2
        self.Wrec_p = mx.zeros((self.H, self.H), dtype=mx.float32)
        self.Wrec_m = mx.zeros((self.H, self.H), dtype=mx.float32)
        self.Wsp = mx.zeros((self.H, self.V), dtype=mx.float32)
        self.Wsm = mx.zeros((self.H, self.V), dtype=mx.float32)

        # L5_2 Readout Q + zero-start BQ
        self.Qp = mx.zeros((self.V, self.H), dtype=mx.float32)
        self.Qm = mx.zeros((self.V, self.H), dtype=mx.float32)
        self.BQp = mx.zeros_like(self.Qp); self.BQm = mx.zeros_like(self.Qm)
        self.bp = mx.full((self.V,), 0.40, dtype=mx.float32); self.bm = mx.zeros((self.V,), dtype=mx.float32)

        # Spiking Hebbian Induction Head (fixed Dale random sparse key projection + learned per-word gain >= 0!)
        sc_k = np.float32(1.0 / np.sqrt(2 * self.D + self.H))
        self.WKp_ind = mx.array(rng.uniform(0.0, 1.5 * sc_k, size=(self.DK_IND, 2 * self.D + self.H)).astype(np.float32))
        self.WKm_ind = mx.array(rng.uniform(0.0, 1.5 * sc_k, size=(self.DK_IND, 2 * self.D + self.H)).astype(np.float32))
        self.w_ind = np.full(self.V, 0.50, dtype=np.float32)

        # Per-synapse local metaplastic stiffness + VLEAK
        self.vE = mx.full((self.V, self.D), 1e-4, dtype=mx.float32)
        self.vWb = mx.full((self.H, self.DU), 1e-4, dtype=mx.float32)
        self.vcb = mx.full((self.H,), 1e-4, dtype=mx.float32)
        self.vWa = mx.full((self.H, self.DU), 1e-4, dtype=mx.float32)
        self.vca = mx.full((self.H,), 1e-4, dtype=mx.float32)
        self.vWrec = mx.full((self.H, self.H), 1e-3, dtype=mx.float32)
        self.vWs = mx.full((self.H, self.V), 1e-3, dtype=mx.float32)
        self.vQ = mx.full((self.V, self.H), 1e-4, dtype=mx.float32)
        self.vb = mx.full((self.V,), 1e-4, dtype=mx.float32)

        self.ret_rate = np.full(self.V, 0.004, dtype=np.float32)
        self.rho_base = np.full(self.V, 1.0 / self.V, dtype=np.float32)
        self.w_ret_p2 = np.full(self.V, 0.45, dtype=np.float32)

        self._k_basal = _get_k_bac_basal()
        self._k_basal_echo = _get_k_bac_basal_echo()
        self._k_l23 = _get_dk_l23()
        self._k_echo = _get_dk_echo()
        self._k_l5 = _get_k_bac_q6_l5()
        # ---- plausibility switches (defaults reproduce the original exactly) ----
        self.fb_mode = 'exact'; self.fb_scale = 0.0; self.fb_rate_sd = 0.0; self.fb_noise = 0.0
        self.sleep_every = 0; self.sleep_n = 32; self.sleep_sig = 0.3; self.sleep_eta = 0.0; self.sleep_lam = 0.0
        self.sleep_up = 0.0
        self.cf_on = False; self.cf_amp = 3.0; self.cf_frac = 0.15
        self.freeze_e = False
        self._k_basal_cf = None
        self.online_every = 250
        self.cont_on = False; self.cont_rms_b = None; self.cont_rms_a = None; self.cont_global = False
        # calcium rule on the input->hidden synapses (Wb, Wa): where feedback lands ('dend' | 'apical' | 'soma')
        # Cell-level calcium rule on the input->hidden synapses (Wb, Wa). ca_site: where feedback lands
        # ('dend' each compartment, BAC-gated | 'apical' apical tuft only | 'soma' both compartments, ungated).
        self.ca_site = None; self.ca_bin = 20; self.ca_eta = 2e-3; self.ca_kappa = 0.05; self.ca_cal_steps = 300
        self.ca_state = None; self.ca_theta = None; self.ca_samples = []; self.ca_rms_s = None; self.ca_log = []
        # feedback calcium (v2): feedback synapses add calcium; apical feedback can trigger a BAC plateau
        self.ca_fb = False; self.ca_fb_ratio = 2.0; self.ca_fb_base = 0.6; self.ca_plateau = 4.0
        self.ca_kfb = None; self.ca_cal = dict(ff=[], fb=[], w1=[], w2=[]); self.ca_rms_e = None
        # v3 (user's design): feedback synapses work exactly like forward ones, only their maximum NMDA factor is
        # ca_nmax times higher. Output (error) cells fire at baseline + error in both windows... error only in window 2.
        self.ca_nmax = 0.0; self.ca_zero = []
        # v4: feedback glutamate driven by the output neurons' ACTUAL firing (prediction in window 1, after the real
        # next word arrives in window 2), through the feedback synapses' own weights. No error cells, no baseline+error.
        self.ca_actual = False; self.ca_rms_x = None
        # FULL calcium: every synapse with a pre and a post cell learns by its post cell's calcium (no echo, no KP)
        self.full_ca = False; self.fc = None; self.fc_theta = {}; self.fc_cal = {}; self.fc_eta_b = 2e-4
        self.fc_sleep_every = 0; self.fc_sleep_n = 32; self.fc_sleep_eta = 2e-3
        self.fc_k = {}; self.fc_inf = dict(h=[], o=[], f=[]); self.fc_bnorm = None   # per-population receptor scale; feedback scaling
        self.fc_meta = False; self.fc_tauM = 60000.0; self.fc_thp = {}                   # option 1: per-cell sliding thresholds
        self.fc_spike = False                                                            # plasticity only in bins with a post spike

        self._on_nll = mx.array(0.0); self._on_hit = mx.array(0.0); self._on_n = mx.array(0.0)
        self.bw_mode = 'exact'; self.bw_scale_b = 0.0; self.bw_scale_a = 0.0; self.bw_rate_sd = 0.0; self.bw_noise = 0.0
        self.bw_sleep_every = 0; self.bw_sleep_n = 64; self.bw_sleep_sig = 0.1
        self.bw_sleep_eta_b = 0.0; self.bw_sleep_eta_a = 0.0; self.bw_sleep_lam = 0.0
        self.bw_rate_b = None; self.bw_rate_a = None; self.hbar_b = None; self.hbar_a = None
        self.bw_params = None
        self.fb_rate_mx = None; self.ybar_sleep = None; self.cf_thr_b = None; self.cf_thr_a = None
        self.align_log = []
        self._fb_rng = np.random.default_rng(seed + 7)

    def setup_birth_all(self):
        """Synapses that start at exactly 0 in the original (readout Q, recurrence Wrec, story Ws) are born like the
        input synapses instead: each excitatory/inhibitory half ~ uniform(0, 1.4/sqrt(fan-in))."""
        rng = np.random.default_rng(1234)
        for pn, mn, shape, fan in (("Qp", "Qm", (self.V, self.H), self.H), ("Wrec_p", "Wrec_m", (self.H, self.H), self.H),
                                   ("Wsp", "Wsm", (self.H, self.V), self.V)):
            sc = 1.4 / np.sqrt(fan)
            setattr(self, pn, mx.array(rng.uniform(0.0, sc, size=shape).astype(np.float32)))
            setattr(self, mn, mx.array(rng.uniform(0.0, sc, size=shape).astype(np.float32)))
        self.Qp = self.Qp.at[:2].multiply(0.0); self.Qm = self.Qm.at[:2].multiply(0.0)

    def setup_feedback(self, q_rms_target: float = 0.0):
        """Random start for feedback synapses (fa/kp): Dale split of a Gaussian with RMS fb_scale."""
        if self.fb_mode in ('fa', 'kp') and self.fb_scale > 0:
            g = self._fb_rng.normal(0.0, self.fb_scale, size=(self.V, self.H)).astype(np.float32)
            g[:2] = 0.0
            self.BQp = mx.array(np.maximum(g, 0.0)); self.BQm = mx.array(np.maximum(-g, 0.0))
        if self.fb_rate_sd > 0:
            self.fb_rate_mx = mx.array(np.exp(self._fb_rng.normal(0.0, self.fb_rate_sd, size=(self.V, self.H))).astype(np.float32))

    def setup_abs(self, c: float):
        """Every synapse (forward and feedback, including those that start at zero in the original: readout,
        recurrence, story) born at exactly the same net weight c (excitatory half = c, inhibitory half = 0).
        Biases are not synapses and keep their original values."""
        for nm in ('E', 'Wb', 'Wa', 'BWb', 'BWa', 'Q', 'BQ', 'Ws'):
            P_ = getattr(self, nm + 'p'); setattr(self, nm + 'p', mx.full(P_.shape, c, dtype=mx.float32)); setattr(self, nm + 'm', mx.zeros(P_.shape, dtype=mx.float32))
        self.Wrec_p = mx.full(self.Wrec_p.shape, c, dtype=mx.float32); self.Wrec_m = mx.zeros(self.Wrec_m.shape, dtype=mx.float32)
        for nm in ('E', 'Q', 'BQ'):
            setattr(self, nm + 'p', getattr(self, nm + 'p').at[:2].multiply(0.0))

    def setup_const(self, c: float, wired: bool, p_conn: float = 0.5):
        """All synapses born with the same strength c x (the layer's normal birth size 1.4/sqrt(fan-in); 0.1 for the
        word-feature table). identical (wired=False): every Dale pair = (c*s, 0). wired=True: each connection exists with
        prob p_conn and is excitatory or inhibitory at random, every existing one with strength c*s - symmetry broken only
        by which cells connect. Synapses that start at zero in the original (readout Q, recurrence, story) stay zero.
        Feedback synapses (BQ, BWb, BWa) are born by the same rule."""
        rng = self._fb_rng
        def make(shape, s_layer):
            if not wired:
                return mx.full(shape, c * s_layer, dtype=mx.float32), mx.zeros(shape, dtype=mx.float32)
            exists = rng.random(shape) < p_conn; exc = rng.random(shape) < 0.5
            pp = np.where(exists & exc, c * s_layer, 0.0).astype(np.float32); mm = np.where(exists & ~exc, c * s_layer, 0.0).astype(np.float32)
            return mx.array(pp), mx.array(mm)
        self.Ep, self.Em = make((self.V, self.D), 0.1)
        self.Ep = self.Ep.at[:2].multiply(0.0); self.Em = self.Em.at[:2].multiply(0.0)
        sW = 1.4 / np.sqrt(self.DU)
        self.Wbp, self.Wbm = make((self.H, self.DU), sW); self.Wap, self.Wam = make((self.H, self.DU), sW)
        self.BWbp, self.BWbm = make((self.H, self.DU), sW); self.BWap, self.BWam = make((self.H, self.DU), sW)
        self.BQp, self.BQm = make((self.V, self.H), 1.4 / np.sqrt(self.H))
        self.BQp = self.BQp.at[:2].multiply(0.0); self.BQm = self.BQm.at[:2].multiply(0.0)

    def setup_birth(self, fb: bool, bw: bool):
        """Feedback synapses born like forward synapses: independent Dale pairs, each uniform(0, 1.4/sqrt(fan-in))
        - the birth rule this code uses for the forward input synapses Wb/Wa. Readout feedback uses fan-in H."""
        if fb:
            sc = 1.4 / np.sqrt(self.H)
            self.BQp = mx.array(self._fb_rng.uniform(0.0, sc, size=(self.V, self.H)).astype(np.float32))
            self.BQm = mx.array(self._fb_rng.uniform(0.0, sc, size=(self.V, self.H)).astype(np.float32))
            self.BQp = self.BQp.at[:2].multiply(0.0); self.BQm = self.BQm.at[:2].multiply(0.0)
        if bw:
            sc = 1.4 / np.sqrt(self.DU)
            for nm in ('BWb', 'BWa'):
                setattr(self, nm + 'p', mx.array(self._fb_rng.uniform(0.0, sc, size=(self.H, self.DU)).astype(np.float32)))
                setattr(self, nm + 'm', mx.array(self._fb_rng.uniform(0.0, sc, size=(self.H, self.DU)).astype(np.float32)))

    def setup_bw(self):
        if self.bw_mode == 'kp':
            for nm, sc in (('BWb', self.bw_scale_b), ('BWa', self.bw_scale_a)):
                g = self._fb_rng.normal(0.0, sc, size=(self.H, self.DU)).astype(np.float32)
                setattr(self, nm + 'p', mx.array(np.maximum(g, 0.0))); setattr(self, nm + 'm', mx.array(np.maximum(-g, 0.0)))
        if self.bw_rate_sd > 0:
            self.bw_rate_b = mx.array(np.exp(self._fb_rng.normal(0.0, self.bw_rate_sd, size=(self.H, self.DU))).astype(np.float32))
            self.bw_rate_a = mx.array(np.exp(self._fb_rng.normal(0.0, self.bw_rate_sd, size=(self.H, self.DU))).astype(np.float32))

    def _bw_step(self, dW, rate):
        if rate is not None: dW = dW * rate
        if self.bw_noise > 0: dW = dW * (1.0 + self.bw_noise * mx.random.normal(dW.shape))
        return dW

    def _bw_sleep_bout(self, n_steps, l23_gain, l23_i0, l23_rmax):
        """Offline mirroring of hidden->input feedback: input-layer noise x -> HH basal/apical responses -> Hebbian."""
        Ns = int(self.bw_sleep_n)
        x = mx.array(self._fb_rng.normal(0.0, self.bw_sleep_sig, size=(Ns, self.DU)).astype(np.float32))
        a_b = x @ (self.Wbp - self.Wbm).T + (self.cbp - self.cbm)[None, :]
        a_a = x @ (self.Wap - self.Wam).T + (self.cap - self.cam)[None, :]
        h_b = self._hh_basal(a_b, n_steps, l23_gain, l23_i0, 0.5 * l23_rmax)
        h_a = self._hh_l23(a_a, n_steps, 0.8 * l23_gain, l23_i0, l23_rmax)
        mb = mx.mean(h_b, axis=0); ma = mx.mean(h_a, axis=0)
        self.hbar_b = mb if self.hbar_b is None else 0.9 * self.hbar_b + 0.1 * mb
        self.hbar_a = ma if self.hbar_a is None else 0.9 * self.hbar_a + 0.1 * ma
        for nm, h, hb, eta in (('BWb', h_b, self.hbar_b, self.bw_sleep_eta_b), ('BWa', h_a, self.hbar_a, self.bw_sleep_eta_a)):
            hebb = ((h - hb[None, :]).T @ x) / float(Ns)          # (H, DU): hidden deviation x input noise
            Bp, Bm = getattr(self, nm + 'p'), getattr(self, nm + 'm')
            dB = eta * hebb - self.bw_sleep_lam * (Bp - Bm)
            Bp, Bm = _dale_step_mx(Bp, Bm, dB, cap=1.5)
            setattr(self, nm + 'p', Bp); setattr(self, nm + 'm', Bm)

    def bw_alignment(self) -> dict:
        out = {}
        for nm, W in (('b', np.array(self.Wbp - self.Wbm)), ('a', np.array(self.Wap - self.Wam))):
            B = np.array(getattr(self, 'BW' + nm + 'p') - getattr(self, 'BW' + nm + 'm'))
            out['cos_W' + nm] = round(float((W * B).sum() / (np.sqrt((W**2).sum() * (B**2).sum()) + 1e-12)), 4)
        return out

    def alignment(self) -> dict:
        Qn = np.array(self.Qp - self.Qm)[2:]; Bn = np.array(self.BQp - self.BQm)[2:]
        num = float((Qn * Bn).sum()); den = float(np.sqrt((Qn**2).sum() * (Bn**2).sum()) + 1e-12)
        rn = (Qn * Bn).sum(1); rd = np.sqrt((Qn**2).sum(1) * (Bn**2).sum(1)) + 1e-12
        act = (Qn**2).sum(1) > 1e-8
        return {"cos_all": round(num / den, 4), "cos_row_mean": round(float((rn / rd)[act].mean()) if act.any() else 0.0, 4),
                "q_rms": round(float(np.sqrt((Qn**2).mean())), 5), "b_rms": round(float(np.sqrt((Bn**2).mean())), 5)}

    def _sleep_bout(self, b_net, n_steps, eps_pv, l5_gain, l5_irheo, th_scale, exp_p, r_ceil, th0_l5, q_cap):
        """Offline mirroring: hidden noise x -> L5 HH rates y through Q; feedback learns (y - ybar) x - lam*B."""
        Ns = int(self.sleep_n)
        x = mx.array(self._fb_rng.normal(0.0, self.sleep_sig, size=(Ns, self.H)).astype(np.float32))
        z = x @ (self.Qp - self.Qm).T + b_net[None, :] + self.sleep_up
        zero_ids = mx.zeros((Ns,), dtype=mx.int32); zero_val = mx.zeros((Ns,), dtype=mx.float32)
        y, _, _ = self._hh_l5(z, zero_ids, zero_val, do_learn=False, step_seed=0, n_steps=n_steps, eps_pv=eps_pv,
                              l5_gain=l5_gain, l5_irheo=l5_irheo, th_scale=th_scale, exp_p=exp_p, r_ceil=r_ceil, th0_l5=th0_l5)
        ym = mx.mean(y, axis=0)
        self.ybar_sleep = ym if self.ybar_sleep is None else 0.9 * self.ybar_sleep + 0.1 * ym
        yc = (y - self.ybar_sleep[None, :]) / 64.0          # per-cell deviation from its own running mean rate
        hebb = (yc.T @ x) / float(Ns)                        # (V, H): output-cell deviation x hidden-cell noise
        B = self.BQp - self.BQm
        dB = self.sleep_eta * hebb - self.sleep_lam * B
        self.BQp, self.BQm = _dale_step_mx(self.BQp, self.BQm, dB, cap=q_cap)

    def _hh_basal(self, a_h: mx.array, n_steps: int, l23_gain: float, l23_i0: float, l23_rmax: float) -> mx.array:
        P = int(a_h.shape[0])
        iprm = mx.array([n_steps], dtype=mx.int32)
        fprm = mx.array([self.dt, l23_gain, l23_i0, l23_rmax], dtype=mx.float32)
        (out_h,) = self._k_basal(
            inputs=[self.lut_mx, self.rest_hh_mx, iprm, fprm, a_h.reshape(-1)],
            template=[], grid=(P * self.H, 1, 1), threadgroup=(TG_ECHO, 1, 1),
            output_shapes=[(P, self.H)], output_dtypes=[mx.float32],
        )
        return out_h

    def _hh_basal_echo(
        self, a_h: mx.array, a_p1: mx.array, a_p2: mx.array, cur_ids: mx.array, valid_in: mx.array,
        n_steps: int, echo_sc: float, l23_gain: float, l23_i0: float, l23_rmax: float,
    ) -> mx.array:
        P = int(a_h.shape[0])
        iprm = mx.array([n_steps, self.H], dtype=mx.int32)
        fprm = mx.array([self.dt, echo_sc, l23_gain, l23_i0, l23_rmax], dtype=mx.float32)
        (dh,) = self._k_basal_echo(
            inputs=[self.lut_mx, self.rest_hh_mx, iprm, fprm, a_h.reshape(-1), a_p1.reshape(-1), a_p2.reshape(-1), cur_ids, valid_in],
            template=[], grid=(P * self.H, 1, 1), threadgroup=(TG_ECHO, 1, 1),
            output_shapes=[(P, self.H)], output_dtypes=[mx.float32],
        )
        return dh

    def _cont_fwd(self, which, a_h, n_steps, gain, i0, rmax):
        P = int(a_h.shape[0]); k = _get_k_cont(which + "f")
        out_h, st = k(inputs=[self.lut_mx, self.rest_hh_mx, mx.array([n_steps], dtype=mx.int32),
                              mx.array([self.dt, gain, i0, rmax], dtype=mx.float32), a_h.reshape(-1)],
                      template=[], grid=(P * self.H, 1, 1), threadgroup=(TG_ECHO, 1, 1),
                      output_shapes=[(P, self.H), (P * self.H * 20,)], output_dtypes=[mx.float32, mx.float32])
        return out_h, st

    def _cont_late(self, which, a_h, a_fb, st, cur_ids, valid_in, n_steps, gain, i0, rmax):
        P = int(a_h.shape[0]); k = _get_k_cont(which + "c")
        (out_h,) = k(inputs=[self.lut_mx, self.rest_hh_mx, mx.array([n_steps, self.H], dtype=mx.int32),
                             mx.array([self.dt, gain, i0, rmax], dtype=mx.float32), a_h.reshape(-1), a_fb.reshape(-1), st, cur_ids, valid_in],
                     template=[], grid=(P * self.H, 1, 1), threadgroup=(TG_ECHO, 1, 1),
                     output_shapes=[(P, self.H)], output_dtypes=[mx.float32])
        return out_h

    def _bin_run(self, which, a_h, a_fb, st, cur_ids, valid_in, n_steps, gain, i0, rmax, bin_steps, from_state):
        """One window of a compartment's HH units with spike counts per bin. Returns (h, new_state, bins (P,H,NB))."""
        P = int(a_h.shape[0]); NB = n_steps // bin_steps
        if st is None: st = mx.zeros((P * self.H * 20,), dtype=mx.float32)
        h, st2, bins = _get_k_bin(which)(
            inputs=[self.lut_mx, self.rest_hh_mx, mx.array([n_steps, self.H, bin_steps, from_state], dtype=mx.int32),
                    mx.array([self.dt, gain, i0, rmax], dtype=mx.float32), a_h.reshape(-1), a_fb.reshape(-1), st, cur_ids, valid_in],
            template=[], grid=(P * self.H, 1, 1), threadgroup=(TG_ECHO, 1, 1),
            output_shapes=[(P, self.H), (P * self.H * 20,), (P * self.H * NB,)], output_dtypes=[mx.float32] * 3)
        return h, st2, bins.reshape(P, self.H, NB)

    def _fc_omega(self, pop, ca, samples, dt=2.0):
        """Cell-level thresholds per population (hidden / output / feature), one fixed pair for every cell of it,
        placed from the first 200 words (all learning paused): depression above the 2nd percentile, potentiation
        above the median. Graded BCM shape, capped at +2. Returns None while calibrating."""
        th = self.fc_theta.get(pop)
        if th is None:
            if pop in self.fc_k: samples.append(np.array(ca)[::4, ::8].ravel())
            return None
        td, tp = th
        if self.fc_meta:
            # per-cell sliding potentiation threshold: tracks the cell's own calcium with time constant fc_tauM (ms);
            # depression threshold keeps the calibrated ratio td/tp
            thp = self.fc_thp.get(pop)
            if thp is None: thp = mx.full((ca.shape[1],), tp)
            ratio = td / tp
            tp_c = thp[None, :]; td_c = ratio * tp_c
            om = mx.where(ca > td_c, mx.minimum(2.0, (ca - td_c) * (ca - tp_c) / ((tp_c - td_c) ** 2 + 1e-9)), 0.0)
            self.fc_thp[pop] = thp + mx.mean(ca - thp[None, :], axis=0) * (dt / self.fc_tauM)
            return om
        return mx.where(ca > td, mx.minimum(2.0, (ca - td) * (ca - tp) / ((tp - td) ** 2 + 1e-9)), 0.0)

    def _ca_full(self, u, h_prev, q_st, h_out, hb_e, ha_e, hb_l, ha_l, bins_b, bins_a, p_out, err, vm, hist):
        """FULL calcium rule, one word. Three cell populations, each cell with ONE calcium shared by its synapses.
        Per input: glutamate (bind ~ activity, unbind 70 ms). Per compartment/cell: NMDA factor from its activity.
        Per cell: calcium = sum of its synapses' contributions (|w|+0.01) x glutamate x N, saturating, drain 25 ms.
        Per synapse: dw = eta * dt * (|w|+0.01) * sum_t Omega(cell Ca) * N * glutamate * sign(pre).
        Feedback synapses: same rule, max NMDA factor x ca_nmax; excitatory half adds calcium, inhibitory half divides it.
        Biases (not synapses): intrinsic plasticity from the cell's own Omega x N."""
        P = u.shape[0]; NB = bins_b.shape[2]; half = NB // 2; dt = self.ca_bin * self.dt
        kg, kN, kc = float(np.exp(-dt / 70.0)), float(np.exp(-dt / 15.0)), float(np.exp(-dt / 25.0))
        if self.fc is None:
            z = lambda *sh: mx.zeros(sh)
            self.fc = dict(gu=z(P, self.DU), gr=z(P, self.H), gq=z(P, self.V), go=z(P, self.V), gh=z(P, self.H),
                           Nb=mx.full((P, self.H), 0.05), Na=mx.full((P, self.H), 0.05), cah=z(P, self.H), cao=z(P, self.V),
                           gw=z(P, self.H), caf=z(P, self.DU))
            self.fc_cal = dict(h=[], o=[], f=[])
        st = self.fc; ab = lambda W: mx.abs(W) + 0.01
        Wb, Wa = self.Wbp - self.Wbm, self.Wap - self.Wam; Wr = self.Wrec_p - self.Wrec_m; Ws = self.Wsp - self.Wsm
        Q = self.Qp - self.Qm; B = self.BQp - self.BQm; BWb = self.BWbp - self.BWbm; BWa = self.BWap - self.BWam
        Bp, Bm = mx.maximum(B, 0.0), mx.maximum(-B, 0.0)
        aWb, aWa, aWr, aWs, aQ = ab(Wb), ab(Wa), ab(Wr), ab(Ws), ab(Q)
        rel = lambda a: 1.0 - mx.exp(-0.5 * mx.abs(a) * dt)
        r_o1 = p_out * vm[:, :1]; r_o2 = mx.clip(p_out + err, 0.0, 1.0) * vm[:, :1]        # output firing per window
        sat_b = 2.0 * dt * 0.15; sat_a = 4.0 * dt * 0.15
        acc = {k: 0.0 for k in ("Wb", "Wa", "Wr", "Ws", "B", "Q", "cb", "ca", "b")}
        ch, co = [], []
        No1 = 0.05 + 0.95 * mx.minimum(1.0, 2.0 * p_out); No2 = 0.05 + 0.95 * mx.minimum(1.0, 2.0 * mx.clip(p_out + err, 0.0, 1.0))
        sgu, sgr, sgh = mx.sign(u), mx.sign(h_prev), mx.sign(h_out)
        for t in range(NB):
            late = t >= half
            # glutamate per input population
            st["gu"] = st["gu"] * kg + rel(u) * (1 - st["gu"] * kg)
            st["gr"] = st["gr"] * kg + rel(h_prev) * (1 - st["gr"] * kg)
            st["gq"] = st["gq"] * kg + rel(q_st) * (1 - st["gq"] * kg)
            st["go"] = st["go"] * kg + rel(r_o2 if late else r_o1) * (1 - st["go"] * kg)
            st["gh"] = st["gh"] * kg + rel(h_out) * (1 - st["gh"] * kg)
            # hidden cells: NMDA factor per compartment from its binned spikes
            Bb = 0.05 + 0.95 * mx.minimum(1.0, bins_b[:, :, t] / sat_b); Ba = 0.05 + 0.95 * mx.minimum(1.0, bins_a[:, :, t] / sat_a)
            st["Nb"] = mx.maximum(st["Nb"] * kN, Bb); st["Na"] = mx.maximum(st["Na"] * kN, Ba)
            Nb, Na = st["Nb"], st["Na"]; Nav = 0.5 * (Nb + Na)
            Nsite = Na if self.ca_site == 'apical' else (Nb if self.ca_site == 'dend' else mx.maximum(Na, Nb))
            gu, gr, gq, go = st["gu"] * vm, st["gr"] * vm, st["gq"] * vm, st["go"]
            exc = go @ Bp; inh = go @ Bm
            fb = self.ca_nmax * Nsite * exc / (1.0 + inh / (mx.mean(exc) + 1e-6))
            infl_h = self.ca_kappa * self.fc_k.get("h", 1.0) * (Nb * (gu @ aWb.T + gr @ aWr.T) + Na * (gu @ aWa.T) + Nav * (gq @ aWs.T) + fb)
            if "h" not in self.fc_k: self.fc_inf["h"].append(float(mx.mean(infl_h)))
            st["cah"] = st["cah"] * kc + (1 - st["cah"] * kc) * (1 - mx.exp(-infl_h * dt)); ch.append(st["cah"])
            # output cells: NMDA factor from their firing (prediction, then actual word)
            No = No2 if late else No1
            gh = st["gh"] * vm
            infl_o = self.ca_kappa * self.fc_k.get("o", 1.0) * No * (gh @ aQ.T)
            if "o" not in self.fc_k: self.fc_inf["o"].append(float(mx.mean(infl_o)))
            st["cao"] = st["cao"] * kc + (1 - st["cao"] * kc) * (1 - mx.exp(-infl_o * dt)); co.append(st["cao"])
            Oh = self._fc_omega("h", st["cah"], self.fc_cal["h"], dt); Oo = self._fc_omega("o", st["cao"], self.fc_cal["o"], dt)
            if self.fc_spike:   # weight change only where the postsynaptic compartment spiked in this bin
                spb = (bins_b[:, :, t] > 0).astype(mx.float32); spa = (bins_a[:, :, t] > 0).astype(mx.float32)
                sps = spa if self.ca_site == 'apical' else (spb if self.ca_site == 'dend' else mx.maximum(spa, spb))
                spo = mx.minimum(1.0, 2.0 * (mx.clip(p_out + err, 0.0, 1.0) if late else p_out))
            else:
                spb = spa = sps = spo = 1.0
            if Oh is not None:
                acc["Wb"] = acc["Wb"] + (Oh * Nb * spb).T @ (gu * sgu); acc["Wa"] = acc["Wa"] + (Oh * Na * spa).T @ (gu * sgu)
                acc["Wr"] = acc["Wr"] + (Oh * Nb * spb).T @ (gr * sgr); acc["Ws"] = acc["Ws"] + (Oh * Nav * mx.maximum(spa, spb) if self.fc_spike else Oh * Nav).T @ gq
                acc["B"] = acc["B"] + go.T @ (Oh * Nsite * sps)                   # (V, H): feedback synapses onto hidden cells
                acc["cb"] = acc["cb"] + mx.sum(Oh * Nb * spb, axis=0); acc["ca"] = acc["ca"] + mx.sum(Oh * Na * spa, axis=0)
            if Oo is not None:
                acc["Q"] = acc["Q"] + (Oo * No * spo).T @ (gh * sgh); acc["b"] = acc["b"] + mx.sum(Oo * No * spo, axis=0)
        # feature cells (one per feature per lag): word-cell synapses (E) + feedback from hidden cells (BW), 2 windows
        a1 = u; xf1 = hb_e @ BWb + ha_e @ BWa; xf2 = hb_l @ BWb + ha_l @ BWa
        sc = 1.0 / (mx.sqrt(mx.mean(0.5 * (xf1 * xf1 + xf2 * xf2))) + 1e-6)
        eo = {}
        for w, xf in ((0, xf1), (1, xf2)):
            Nf = 0.05 + 0.95 * mx.sigmoid(4.0 * (a1 + 0.5 * sc * xf))
            gw = mx.abs(u) > 0
            infl_f = self.ca_kappa * self.fc_k.get("f", 1.0) * 30.0 * Nf * (ab(u) * gw + self.ca_nmax * 0.1 * mx.maximum(0.0, sc * xf))
            if "f" not in self.fc_k: self.fc_inf["f"].append(float(mx.mean(infl_f)))
            st["caf"] = st["caf"] * float(np.exp(-30.0 / 25.0)) + (1 - st["caf"] * float(np.exp(-30.0 / 25.0))) * (1 - mx.exp(-infl_f * 30.0))
            Of = self._fc_omega("f", st["caf"], self.fc_cal["f"], 30.0)
            if Of is not None:
                eo[w] = Of * Nf * vm
        # calibration bookkeeping. Stage 1 (first 50 words): receptor scale per population so typical calcium is
        # mid-range (steady state ~0.4: influx ~ -ln(0.6)/25 per ms). Stage 2 (next 200 words): thresholds.
        for pop, n_need in (("h", 50 * NB), ("o", 50 * NB), ("f", 100)):
            if pop not in self.fc_k and len(self.fc_inf[pop]) >= n_need:
                m_inf = max(np.mean(self.fc_inf[pop]), 1e-12)
                self.fc_k[pop] = (-np.log(0.6) / 25.0) / (self.ca_kappa * (30.0 if pop == "f" else 1.0) * m_inf / (self.ca_kappa * (30.0 if pop == "f" else 1.0)))
                print(f"    [full-calcium] {pop} receptor scale set: x{self.fc_k[pop]:.3g}", flush=True)
        for pop, n_need in (("h", 200 * NB), ("o", 200 * NB), ("f", 400)):
            if pop not in self.fc_theta and len(self.fc_cal[pop]) >= n_need:
                z = np.concatenate(self.fc_cal[pop]); self.fc_theta[pop] = (float(np.quantile(z, 0.02)), float(np.median(z)))
                print(f"    [full-calcium] {pop} thresholds fixed: depression above {self.fc_theta[pop][0]:.4f}, potentiation above {self.fc_theta[pop][1]:.4f}", flush=True)
                self.fc_cal[pop] = []
        nv = mx.sum(vm) + 1e-6; e = self.ca_eta * dt
        out = {k: (0.0 if isinstance(v, float) else v) for k, v in acc.items()}
        res = dict(Wb=e * aWb * out["Wb"] / nv if "h" in self.fc_theta else mx.zeros_like(Wb),
                   Wa=e * aWa * out["Wa"] / nv if "h" in self.fc_theta else mx.zeros_like(Wa),
                   Wr=e * aWr * out["Wr"] / nv if "h" in self.fc_theta else mx.zeros_like(Wr),
                   Ws=e * aWs * out["Ws"] / nv if "h" in self.fc_theta else mx.zeros_like(Ws),
                   B=e * ab(B) * out["B"] / nv if "h" in self.fc_theta else mx.zeros_like(B),
                   Q=e * aQ * out["Q"] / nv if "o" in self.fc_theta else mx.zeros_like(Q),
                   cb=self.fc_eta_b * dt * out["cb"] / nv if "h" in self.fc_theta else 0.0,
                   ca=self.fc_eta_b * dt * out["ca"] / nv if "h" in self.fc_theta else 0.0,
                   b=self.fc_eta_b * dt * out["b"] / nv if "o" in self.fc_theta else 0.0)
        # word-feature synapses E (tied across the 8 lag copies, as in the original) and hidden->feature feedback BW
        if len(eo) == 2:
            om = (eo[0] + eo[1]) * 30.0                                                         # (P, DU)
            gE = mx.zeros((self.V, self.D))
            for k in range(self.N_LAG):
                ids = hist[:, k]; m = (ids > 1).astype(np.float32)
                if m.any():
                    gE = gE.at[mx.array(np.where(ids > 1, ids, 0).astype(np.int32))].add(om[:, k * self.D:(k + 1) * self.D] * mx.array(m)[:, None])
            res["E"] = self.ca_eta * (mx.abs(self.Ep - self.Em) + 0.01) * gE / nv
            hb_m = 0.5 * (hb_e + hb_l); ha_m = 0.5 * (ha_e + ha_l)
            res["BWb"] = self.ca_eta * ab(BWb) * (hb_m.T @ om) / nv
            res["BWa"] = self.ca_eta * ab(BWa) * (ha_m.T @ om) / nv
        return res

    def _ca_cell(self, u, bins_b, bins_a, vm, e_norm=None, act_b=None, xs=None):
        """Cell-level calcium rule over one word (prediction window then feedback window), in time bins.
        Per input k (shared by all its synapses): glutamate g_k binds in proportion to the input's activity |u_k|,
        unbinds over 70 ms. Per compartment: NMDA factor N follows that compartment's spikes in each bin (fast rise,
        15 ms relaxation). Per cell (shared by ALL its synapses): calcium Ca, fed by every synapse's contribution
        (|w|+eps) * g_k * N_compartment, with diminishing increases, draining over 25 ms. Two cell-level thresholds,
        the same fixed pair for every cell. Each synapse changes by Omega(Ca_cell) x its own contribution, its sign
        following which half of its excitatory/inhibitory pair is active (sign of u_k). Glutamate, N and Ca carry
        over from word to word (no reset)."""
        P = u.shape[0]; NB = bins_b.shape[2]; dt = self.ca_bin * self.dt              # ms per bin
        if self.ca_state is None:
            self.ca_state = dict(g=mx.zeros((P, self.DU)), Nb=mx.full((P, self.H), 0.05), Na=mx.full((P, self.H), 0.05),
                                 ca=mx.zeros((P, self.H)))
        st = self.ca_state
        au = mx.abs(u); sg = mx.sign(u)
        Wb_abs = mx.abs(self.Wbp - self.Wbm) + 0.01; Wa_abs = mx.abs(self.Wap - self.Wam) + 0.01
        rel = 1.0 - mx.exp(-0.5 * au * dt)                                              # release this bin
        kg, kN, kc = float(np.exp(-dt / 70.0)), float(np.exp(-dt / 15.0)), float(np.exp(-dt / 25.0))
        sat_b = 2.0 * dt * 0.15; sat_a = 4.0 * dt * 0.15                                 # spikes per bin at ~150 Hz
        accB = mx.zeros((self.H, self.DU)); accA = mx.zeros((self.H, self.DU)); cas = []
        fbv = self.ca_fb and e_norm is not None
        v3 = fbv and self.ca_nmax > 0
        if v3:
            if "gf" not in st: st["gf"] = mx.zeros((P, self.H))
            B_abs_sum = mx.sum(mx.abs(self.BQp - self.BQm), axis=0)[None, :]            # each hidden cell's feedback synapses
            calib = self.ca_theta is None
            if xs is not None:     # actual output firing through feedback synapses (+ spontaneous release ca_fb_base)
                r_base = mx.maximum(0.0, self.ca_fb_base + xs[0]) * vm
                r_late = mx.maximum(0.0, self.ca_fb_base + xs[1]) * vm
            else:
                r_base = mx.full((P, self.H), self.ca_fb_base) * vm
                r_late = mx.maximum(0.0, self.ca_fb_base + (0.0 if calib else 1.0) * e_norm) * vm
        if fbv and not v3:
            # Feedback cells fire at a baseline plus the error (rectified). Their synapses add calcium like any synapse
            # (rate x the NMDA factor where they land). Apical feedback coinciding with forward-driven activity
            # (basal activity) is amplified into a calcium plateau (BAC firing). During calibration: baseline only.
            calib = self.ca_theta is None
            f_rate = mx.maximum(0.0, self.ca_fb_base + (0.0 if calib else 1.0) * e_norm) * vm
            gate = (1.0 + self.ca_plateau * act_b) if self.ca_site == 'apical' else 1.0
        half = NB // 2
        for t in range(NB):
            st["g"] = st["g"] * kg + rel * (1.0 - st["g"] * kg)
            Bb = 0.05 + 0.95 * mx.minimum(1.0, bins_b[:, :, t] / sat_b)
            Ba = 0.05 + 0.95 * mx.minimum(1.0, bins_a[:, :, t] / sat_a)
            st["Nb"] = mx.maximum(st["Nb"] * kN, Bb); st["Na"] = mx.maximum(st["Na"] * kN, Ba)
            gin = st["g"] * vm
            influx = self.ca_kappa * (st["Nb"] * (gin @ Wb_abs.T) + st["Na"] * (gin @ Wa_abs.T))   # (P, H)
            if v3:
                # feedback glutamate (per cell, from its error-cell inputs): baseline in window 1, baseline + error in window 2
                rf = r_late if t >= half else r_base
                st["gf"] = st["gf"] * kg + (1.0 - mx.exp(-0.5 * rf * dt)) * (1.0 - st["gf"] * kg)
                Nsite = st["Na"] if self.ca_site == 'apical' else (st["Nb"] if self.ca_site == 'dend' else mx.maximum(st["Na"], st["Nb"]))
                influx = influx + self.ca_kappa * self.ca_nmax * Nsite * B_abs_sum * st["gf"]
            if fbv and not v3 and t >= half:
                Nsite = st["Na"] if self.ca_site == 'apical' else (st["Nb"] if self.ca_site == 'dend' else mx.maximum(st["Na"], st["Nb"]))
                fb_in = f_rate * Nsite * gate
                if self.ca_kfb is None:
                    self.ca_cal["ff"].append(float(mx.mean(influx))); self.ca_cal["fb"].append(float(mx.mean(fb_in)))
                else:
                    influx = influx + self.ca_kfb * fb_in
            st["ca"] = st["ca"] * kc + (1.0 - st["ca"] * kc) * (1.0 - mx.exp(-influx * dt))
            cas.append(st["ca"])
            if self.ca_theta is not None:
                td, tp = self.ca_theta
                if fbv:   # graded BCM shape: 0 below td, negative between, positive above tp (capped)
                    x = st["ca"]
                    om = mx.where(x > td, mx.minimum(2.0, (x - td) * (x - tp) / ((tp - td) ** 2 + 1e-9)), 0.0)
                else:
                    sw = 0.03 * td
                    om = 2.0 * mx.sigmoid((st["ca"] - tp) / sw) - mx.sigmoid((st["ca"] - td) / sw)
                    om = om - (2.0 * float(1 / (1 + np.exp(tp / sw))) - float(1 / (1 + np.exp(td / sw))))
                gs = gin * sg
                accB = accB + (om * st["Nb"]).T @ gs; accA = accA + (om * st["Na"]).T @ gs
        if self.ca_theta is None and v3:
            # thresholds from calcium with zero error: potentiation at its median (zero error -> no change),
            # depression from its 2nd percentile (negative error pushes calcium into the depression band)
            arr = np.array(mx.stack(cas))
            self.ca_zero.append(arr[:, ::4, ::8].ravel())
            if len(self.ca_zero) >= 200:
                z = np.concatenate(self.ca_zero)
                self.ca_theta = (float(np.quantile(z, 0.02)), float(np.median(z)))
                print(f"    [calcium] thresholds fixed from zero-error calcium: depression above {self.ca_theta[0]:.4f}, "
                      f"potentiation above {self.ca_theta[1]:.4f} (mean {z.mean():.4f})", flush=True)
                self.ca_zero = []
            return mx.zeros((self.H, self.DU)), mx.zeros((self.H, self.DU))
        if self.ca_theta is None and fbv:
            # 2-stage calibration. Stage 1: set the feedback calcium scale so baseline feedback adds ca_fb_ratio x the
            # forward calcium influx. Stage 2: record forward-only calcium (window 1) and baseline-feedback calcium
            # (window 2); depression starts just above forward-only calcium, potentiation at the baseline-feedback level.
            if self.ca_kfb is None:
                if len(self.ca_cal["ff"]) >= 150 * half:
                    self.ca_kfb = self.ca_fb_ratio * np.mean(self.ca_cal["ff"]) / (np.mean(self.ca_cal["fb"]) + 1e-12)
                    print(f"    [calcium] feedback calcium scale set: {self.ca_kfb:.4g}", flush=True)
            else:
                arr = np.array(mx.stack(cas))
                self.ca_cal["w1"].append(arr[half - 1, ::4, ::8].ravel()); self.ca_cal["w2"].append(arr[-1, ::4, ::8].ravel())
                if len(self.ca_cal["w1"]) >= 150:
                    w1 = np.concatenate(self.ca_cal["w1"]); w2 = np.concatenate(self.ca_cal["w2"])
                    td, tp = float(np.quantile(w1, 0.99)), float(np.median(w2))
                    if tp <= td * 1.05: tp = td * 1.25
                    self.ca_theta = (td, tp)
                    print(f"    [calcium] thresholds fixed: depression above {td:.4f} (99% of forward-only calcium), potentiation above "
                          f"{tp:.4f} (median calcium with baseline feedback); forward-only mean {w1.mean():.4f}", flush=True)
            return mx.zeros((self.H, self.DU)), mx.zeros((self.H, self.DU))
        if self.ca_theta is None:                                                        # calibration: record, no learning
            self.ca_samples.append(np.array(mx.stack(cas))[:, ::4, ::8].ravel())
            if len(self.ca_samples) >= self.ca_cal_steps:
                allc = np.concatenate(self.ca_samples)
                self.ca_theta = (float(np.quantile(allc, 0.5)), float(np.quantile(allc, 0.9)))
                print(f"    [calcium] thresholds fixed from {allc.size:,} samples: depression above {self.ca_theta[0]:.4f}, "
                      f"potentiation above {self.ca_theta[1]:.4f} (cell calcium mean {allc.mean():.4f})", flush=True)
                self.ca_samples = []
            return mx.zeros((self.H, self.DU)), mx.zeros((self.H, self.DU))
        nv = mx.sum(vm) + 1e-6
        return self.ca_eta * dt * Wb_abs * accB / nv, self.ca_eta * dt * Wa_abs * accA / nv

    def _hh_basal_cf(self, a_h, kick, cur_ids, valid_in, n_steps, l23_gain, l23_i0, l23_rmax):
        P = int(a_h.shape[0])
        if self._k_basal_cf is None: self._k_basal_cf = _get_k_bac_basal_cf()
        iprm = mx.array([n_steps, self.H], dtype=mx.int32)
        fprm = mx.array([self.dt, 1.0, l23_gain, l23_i0, l23_rmax], dtype=mx.float32)
        (dh,) = self._k_basal_cf(
            inputs=[self.lut_mx, self.rest_hh_mx, iprm, fprm, a_h.reshape(-1), mx.zeros_like(kick).reshape(-1), kick.reshape(-1), cur_ids, valid_in],
            template=[], grid=(P * self.H, 1, 1), threadgroup=(TG_ECHO, 1, 1),
            output_shapes=[(P, self.H)], output_dtypes=[mx.float32],
        )
        return dh

    def _hh_l23(self, a_h: mx.array, n_steps: int, l23_gain: float, l23_i0: float, l23_rmax: float) -> mx.array:
        P = int(a_h.shape[0])
        iprm = mx.array([n_steps], dtype=mx.int32)
        fprm = mx.array([self.dt, l23_gain, l23_i0, l23_rmax], dtype=mx.float32)
        (out_h,) = self._k_l23(
            inputs=[self.lut_mx, self.rest_hh_mx, iprm, fprm, a_h.reshape(-1)],
            template=[], grid=(P * self.H, 1, 1), threadgroup=(TG_ECHO, 1, 1),
            output_shapes=[(P, self.H)], output_dtypes=[mx.float32],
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
            template=[], grid=(P * self.H, 1, 1), threadgroup=(TG_ECHO, 1, 1),
            output_shapes=[(P, self.H)], output_dtypes=[mx.float32],
        )
        return dh

    def _hh_l5(
        self, z_in: mx.array, cur_ids: mx.array, valid_in: mx.array,
        do_learn: bool, step_seed: int, n_steps: int, eps_pv: float,
        l5_gain: float, l5_irheo: float, th_scale: float, exp_p: float,
        r_ceil: float, th0_l5: float,
    ):
        P = int(z_in.shape[0])
        iprm = mx.array([n_steps, self.V, 1 if do_learn else 0, int(step_seed)], dtype=mx.int32)
        fprm = mx.array([
            self.dt, eps_pv, l5_gain, l5_irheo, th_scale, exp_p,
            r_ceil, th0_l5, 0.0, 0.0, 0.0, 0.0, 0.0,
        ], dtype=mx.float32)
        spk, p2_act, err = self._k_l5(
            inputs=[self.lut_mx, self.rest_hh_mx, iprm, fprm, z_in.reshape(-1), cur_ids, valid_in],
            template=[], grid=(P * TG_ECHO, 1, 1), threadgroup=(TG_ECHO, 1, 1),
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
        echo_sc: float = 0.45,
        eps_pv: float = 0.04,
        l23_gain: float = 5.0,
        l23_i0: float = 5.2,
        l23_rmax: float = 28.0,
        l5_gain: float = 4.5,
        l5_irheo: float = 1.85,
        th_scale: float = 20.0,
        exp_p: float = 0.42,
        r_ceil: float = 420.0,
        th0_l5: float = 0.14,
        ret_sc: float = 0.65,
        lr_q: float = 0.060,
        lr_w: float = 0.045,
        lr_e: float = 0.045,
        lr_qs: float = 0.015,
        lr_rec: float = 0.015,
        q_cap: float = 2.60,
        vleak: float = 350000.0,
        return_outputs: bool = False,
        log_every: int = 0,
    ):
        S, P = prev1_mat.shape
        hist_np = np.full((P, self.K_HIST), -1, dtype=np.int32)
        tr_p = mx.zeros((P, self.N_TR, self.D), dtype=mx.float32)
        tr_m = mx.zeros((P, self.N_TR, self.D), dtype=mx.float32)
        q_st = mx.zeros((P, self.V), dtype=mx.float32)
        hab = mx.ones((P, self.V), dtype=mx.float32)
        h_prev = mx.zeros((P, self.H), dtype=mx.float32)

        M_ind = mx.zeros((P, self.V, self.DK_IND), dtype=mx.float32)
        Z_ind = mx.zeros((P, self.DK_IND), dtype=mx.float32)
        WK_net = self.WKp_ind - self.WKm_ind
        mx.eval(WK_net)

        rec_f = float(1.0 - float(P) / vleak)
        inv_P = np.float32(1.0 / float(P))
        p_vec_mx = mx.arange(P, dtype=mx.int32)

        ret_mx = mx.array(self.ret_rate, dtype=mx.float32)
        rho_mx = mx.array(self.rho_base, dtype=mx.float32)
        wret_mx = mx.array(self.w_ret_p2, dtype=mx.float32)
        wind_mx = mx.array(self.w_ind, dtype=mx.float32)

        if not do_learn:
            E_ev = self.Ep - self.Em
            Wb_ev = self.Wbp - self.Wbm; cb_ev = self.cbp - self.cbm
            Wa_ev = self.Wap - self.Wam; ca_ev = self.cap - self.cam
            Wrec_ev = self.Wrec_p - self.Wrec_m; Ws_ev = self.Wsp - self.Wsm
            Q_ev = self.Qp - self.Qm; b_ev = self.bp - self.bm
            ll_ev = mx.maximum(0.0, mx.log(mx.maximum(ret_mx, 1e-5) / (rho_mx + 1e-4))).at[:2].multiply(0.0)
            mx.eval(E_ev, Wb_ev, cb_ev, Wa_ev, ca_ev, Wrec_ev, Ws_ev, Q_ev, b_ev, ll_ev)

        out_spk = np.zeros((S, P, self.V), dtype=np.float32) if return_outputs else None
        t_start = time.perf_counter()

        for s in range(S):
            w1_row = prev1_mat[s]; w0_row = cur_mat[s]; val_row = valid_mat[s]
            is_eos = (w1_row == 1)
            for r in range(P):
                if is_eos[r]: hist_np[r, :] = -1
                else: hist_np[r, 1:] = hist_np[r, :-1]; hist_np[r, 0] = w1_row[r]

            w1_safe = np.where(w1_row > 1, w1_row, 0).astype(np.int32)
            w1_mx = mx.array(w1_safe, dtype=mx.int32)
            w1_val = mx.array((w1_row > 1).astype(np.float32))
            not_eos = mx.array((~is_eos).astype(np.float32))

            al_b = self.alphas_mx[None, :, None]
            tr_p = not_eos[:, None, None] * (tr_p * (1.0 - al_b * w1_val[:, None, None]) + (al_b * w1_val[:, None, None]) * self.Ep[w1_mx][:, None, :])
            tr_m = not_eos[:, None, None] * (tr_m * (1.0 - al_b * w1_val[:, None, None]) + (al_b * w1_val[:, None, None]) * self.Em[w1_mx][:, None, :])

            q_st = not_eos[:, None] * (0.985 * q_st)
            hab_w1 = hab[p_vec_mx, w1_mx]
            q_st = mx.minimum(1.0, q_st.at[p_vec_mx, w1_mx].add(0.80 * (hab_w1 ** 1.3) * w1_val * not_eos))
            hab = mx.minimum(1.0, hab + 0.005 * (1.0 - hab))
            hab[p_vec_mx, w1_mx] = mx.where(w1_val > 0.5, mx.maximum(0.05, hab_w1 * 0.45), hab_w1)
            h_prev = h_prev * not_eos[:, None]
            M_ind = M_ind * not_eos[:, None, None]
            Z_ind = Z_ind * not_eos[:, None]

            E_cur = (self.Ep - self.Em) if do_learn else E_ev
            lag_ids = hist_np[:, :self.N_LAG]
            lag_feats = (E_cur[mx.array(np.where(lag_ids > 1, lag_ids, 0), dtype=mx.int32)] * mx.array((lag_ids > 1).astype(np.float32))[:, :, None]).reshape(P, self.N_LAG * self.D)
            u_net = mx.concatenate([lag_feats, (tr_p - tr_m).reshape(P, self.N_TR * self.D)], axis=1)

            # === TWO-COMPARTMENT LARKUM BAC-FIRING L2/3_2 IN REAL CONTINUOUS dt=0.10 ms HH SPIKES! ===
            if do_learn:
                q_drv = q_st @ (self.Wsp - self.Wsm).T
                a_b = u_net @ (self.Wbp - self.Wbm).T + (self.cbp - self.cbm)[None, :] + h_prev @ (self.Wrec_p - self.Wrec_m).T + q_drv
                a_a = u_net @ (self.Wap - self.Wam).T + (self.cap - self.cam)[None, :] + q_drv
            else:
                q_drv = q_st @ Ws_ev.T
                a_b = u_net @ Wb_ev.T + cb_ev[None, :] + h_prev @ Wrec_ev.T + q_drv
                a_a = u_net @ Wa_ev.T + ca_ev[None, :] + q_drv

            if do_learn and self.ca_site is not None:
                zb = mx.zeros_like(a_b)
                h_b, st_b, bins_b1 = self._bin_run("b", a_b, zb, None, cur_mx := mx.array(w0_row, dtype=mx.int32), mx.array(val_row, dtype=mx.float32), n_steps, l23_gain, l23_i0, 0.5 * l23_rmax, self.ca_bin, 0)
                h_a, st_a, bins_a1 = self._bin_run("a", a_a, zb, None, cur_mx, mx.array(val_row, dtype=mx.float32), n_steps, 0.8 * l23_gain, l23_i0, l23_rmax, self.ca_bin, 0)
            elif do_learn and self.cont_on:
                h_b, st_b = self._cont_fwd("b", a_b, n_steps, l23_gain, l23_i0, 0.5 * l23_rmax)
                h_a, st_a = self._cont_fwd("a", a_a, n_steps, 0.8 * l23_gain, l23_i0, l23_rmax)
            else:
                h_b = self._hh_basal(a_b, n_steps, l23_gain, l23_i0, 0.5 * l23_rmax)
                h_a = self._hh_l23(a_a, n_steps, 0.8 * l23_gain, l23_i0, l23_rmax)
            h_bac = h_b * h_a   # Real Larkum BAC multiplicative dendritic coincidence (push-pull basal x unipolar apical)!

            # Spiking Hebbian Induction Head Retrieval (optional; O(1), ZERO softmax, ZERO token table!)
            if self.use_ind:
                k_raw = mx.concatenate([lag_feats[:, : 2 * self.D], h_bac], axis=1) @ WK_net.T
                k_ind = mx.maximum(k_raw, 0.0) ** 2
                num_i = mx.matmul(M_ind, k_ind[:, :, None]).squeeze(-1)
                den_i = mx.sum(Z_ind * k_ind, axis=1, keepdims=True) + 0.5
                ind_raw = (num_i / den_i).at[:, :2].multiply(0.0)
                ind_drive = ind_raw * wind_mx[None, :]
            else:
                ind_drive = 0.0

            if do_learn:
                log_lift = mx.maximum(0.0, mx.log(mx.maximum(ret_mx, 1e-5) / (rho_mx + 1e-4))).at[:2].multiply(0.0)
                st_drive = (q_st * log_lift[None, :]) * (ret_sc * wret_mx[None, :])
                z_l5 = h_bac @ (self.Qp - self.Qm).T + (self.bp - self.bm)[None, :] + st_drive + ind_drive
            else:
                st_drive = (q_st * ll_ev[None, :]) * (ret_sc * wret_mx[None, :])
                z_l5 = h_bac @ Q_ev.T + b_ev[None, :] + st_drive + ind_drive

            cur_mx = mx.array(w0_row, dtype=mx.int32)
            val_mx = mx.array(val_row, dtype=mx.float32)
            spk_mx, p2_act_mx, err_mx = self._hh_l5(
                z_l5, cur_mx, val_mx, do_learn=do_learn, step_seed=s + (0 if do_learn else 777777),
                n_steps=n_steps, eps_pv=eps_pv, l5_gain=l5_gain, l5_irheo=l5_irheo,
                th_scale=th_scale, exp_p=exp_p, r_ceil=r_ceil, th0_l5=th0_l5,
            )

            # === PHASE 2: PHYSICAL TWO-COMPARTMENT HH APICAL TARGET ECHO & LOCAL DALE E/I UPDATES ===
            w0_safe = mx.maximum(cur_mx, 0)
            if do_learn and self.online_every > 0:
                # Online score: the probability the readout gave the actual next word BEFORE learning from it
                # (same linear-rate normalisation as the validation score). Diagnostic only; nothing learns from it.
                rs = mx.maximum(spk_mx[:, 1:], 0.0) + eps_pv
                pt = rs[p_vec_mx, mx.maximum(w0_safe - 1, 0)] / mx.sum(rs, axis=1)
                msk = val_mx * (cur_mx > 0).astype(mx.float32)
                hit = ((mx.argmax(rs, axis=1) + 1) == cur_mx).astype(mx.float32)
                self._on_nll = self._on_nll + mx.sum(-mx.log(mx.maximum(pt, 1e-12)) * msk)
                self._on_hit = self._on_hit + mx.sum(hit * msk); self._on_n = self._on_n + mx.sum(msk)
                if (s + 1) % self.online_every == 0:
                    n_on = float(self._on_n)
                    if n_on > 0:
                        print(f"    [online] step {s+1} words {(s+1)*P:,}: ppl {np.exp(float(self._on_nll)/n_on):.2f} top1 {100*float(self._on_hit)/n_on:.2f}% (last {int(n_on):,} words)", flush=True)
                    self._on_nll = mx.array(0.0); self._on_hit = mx.array(0.0); self._on_n = mx.array(0.0)
            if do_learn and self.sleep_every > 0 and s > 0 and s % self.sleep_every == 0:
                self._sleep_bout(self.bp - self.bm, n_steps, eps_pv, l5_gain, l5_irheo, th_scale, exp_p, r_ceil, th0_l5, q_cap)
            if do_learn and self.bw_sleep_every > 0 and s > 0 and s % self.bw_sleep_every == 0:
                self._bw_sleep_bout(n_steps, l23_gain, l23_i0, l23_rmax)
            if do_learn and log_every > 0 and (s + 1) % log_every == 0:
                al = self.alignment(); al.update(self.bw_alignment()); al["step"] = s + 1; self.align_log.append(al)
                print(f"    [align] step {s+1}: {al}", flush=True)
            if do_learn:
                BQ_net = self.BQp - self.BQm
                # Biophysical Homeostatic Apical Dendritic Gain Control (Larkum 2013):
                # Normalizes the symmetric +/- 0.5*delta Phase-2 HH apical echo pulse to `echo_sc` (~0.45)
                # so Traub-Miles HH echo stays in the crisp ~3-spike linear window from step 1 to 5M+!
                d_raw = err_mx @ BQ_net
                db_in = d_raw * h_a
                da_in = d_raw * h_b
                if self.cont_on:
                    # Continuous feedback: per-cell homeostatic gain from each cell's own running feedback size
                    # (replaces the global normalisation); feedback current enters the same ongoing cell in window 2.
                    mb = mx.mean(db_in * db_in, axis=0); ma = mx.mean(da_in * da_in, axis=0)
                    self.cont_rms_b = mb if self.cont_rms_b is None else 0.99 * self.cont_rms_b + 0.01 * mb
                    self.cont_rms_a = ma if self.cont_rms_a is None else 0.99 * self.cont_rms_a + 0.01 * ma
                    g_b = echo_sc / (mx.sqrt(self.cont_rms_b) + 1e-4); g_a = echo_sc / (mx.sqrt(self.cont_rms_a) + 1e-4)
                    if self.cont_global:   # diagnostic: the echo's original global gain (one number for all cells)
                        g_b = mx.full((self.H,), echo_sc / (float(mx.sqrt(mx.mean(db_in * db_in))) + 1e-4))
                        g_a = mx.full((self.H,), echo_sc / (float(mx.sqrt(mx.mean(da_in * da_in))) + 1e-4))
                    hb2 = self._cont_late("b", a_b, g_b[None, :] * db_in, st_b, cur_mx, val_mx, n_steps, l23_gain, l23_i0, 0.5 * l23_rmax)
                    ha2 = self._cont_late("a", a_a, g_a[None, :] * da_in, st_a, cur_mx, val_mx, n_steps, 0.8 * l23_gain, l23_i0, l23_rmax)
                    vm = (val_mx * (cur_mx > 0).astype(mx.float32))[:, None]
                    dh_b = (hb2 - h_b) * vm / g_b[None, :]
                    dh_a = (ha2 - h_a) * vm / g_a[None, :]
                    if self.ca_site is not None:
                        # Feedback window for the calcium rule, with feedback landing where this arm puts it.
                        # (Other synapses keep learning from the dendrite-routed dh above.)
                        if self.ca_site == 'dend':
                            fb_b, fb_a = g_b[None, :] * db_in, g_a[None, :] * da_in
                        elif self.ca_site == 'apical':
                            fb_b, fb_a = mx.zeros_like(db_in), g_a[None, :] * da_in
                        else:
                            ms = mx.mean(d_raw * d_raw, axis=0)
                            self.ca_rms_s = ms if self.ca_rms_s is None else 0.99 * self.ca_rms_s + 0.01 * ms
                            g_s = echo_sc / (mx.sqrt(self.ca_rms_s) + 1e-4)
                            fb_b = fb_a = g_s[None, :] * d_raw
                        hb_late, _, bins_b2 = self._bin_run("b", a_b, fb_b, st_b, cur_mx, val_mx, n_steps, l23_gain, l23_i0, 0.5 * l23_rmax, self.ca_bin, 1)
                        ha_late, _, bins_a2 = self._bin_run("a", a_a, fb_a, st_a, cur_mx, val_mx, n_steps, 0.8 * l23_gain, l23_i0, l23_rmax, self.ca_bin, 1)
                        me = mx.mean(d_raw * d_raw, axis=0)
                        self.ca_rms_e = me if self.ca_rms_e is None else 0.99 * self.ca_rms_e + 0.01 * me
                        e_norm = d_raw * (echo_sc / (mx.sqrt(self.ca_rms_e) + 1e-4))[None, :]
                        act_b2 = mx.clip((h_b + 1.25) / 2.5, 0.0, 1.0)
                        xs = None
                        if self.ca_actual:
                            # what each hidden cell receives through its feedback synapses from the output neurons'
                            # firing: window 1 = prediction (p), window 2 = after the actual next word arrives (p + err)
                            Bn = self.BQp - self.BQm
                            x1 = p2_act_mx @ Bn; x2 = mx.maximum(p2_act_mx + err_mx, 0.0) @ Bn
                            mx_ = mx.mean(0.5 * (x1 * x1 + x2 * x2), axis=0)
                            self.ca_rms_x = mx_ if self.ca_rms_x is None else 0.99 * self.ca_rms_x + 0.01 * mx_
                            sc = (echo_sc / (mx.sqrt(self.ca_rms_x) + 1e-6))[None, :]
                            xs = (x1 * sc, x2 * sc)
                        if self.full_ca:
                            fcd = self._ca_full(u_net, h_prev, q_st, h_bac, h_b, h_a, hb_late, ha_late,
                                                mx.concatenate([bins_b1, bins_b2], axis=2), mx.concatenate([bins_a1, bins_a2], axis=2),
                                                p2_act_mx, err_mx, vm, hist_np)
                            ca_dWb, ca_dWa = fcd["Wb"], fcd["Wa"]
                        else:
                            ca_dWb, ca_dWa = self._ca_cell(u_net, mx.concatenate([bins_b1, bins_b2], axis=2),
                                                           mx.concatenate([bins_a1, bins_a2], axis=2), vm, e_norm, act_b2, xs)
                elif not self.cf_on:
                    gb_norm = echo_sc / (mx.sqrt(mx.mean(db_in * db_in) + 1e-10) + 1e-4)
                    ga_norm = echo_sc / (mx.sqrt(mx.mean(da_in * da_in) + 1e-10) + 1e-4)
                    dh_b = self._hh_basal_echo(a_b, -0.5 * gb_norm * db_in, 0.5 * gb_norm * db_in, cur_mx, val_mx, n_steps, 1.0, l23_gain, l23_i0, 0.5 * l23_rmax) / gb_norm
                    dh_a = self._hh_l23_echo(a_a, -0.5 * ga_norm * da_in, 0.5 * ga_norm * da_in, cur_mx, val_mx, n_steps, 1.0, 0.8 * l23_gain, l23_i0, l23_rmax) / ga_norm
                else:
                    # Climbing-fibre style: each cell compares |its error| with its own running threshold;
                    # above it, one strong all-or-none depolarising input hits the on-unit (+) or off-unit (-).
                    # The cell's learning signal is its measured response to that strong kick (one-sided: no-kick vs kick).
                    if self.cf_thr_b is None:
                        self.cf_thr_b = mx.mean(mx.abs(db_in), axis=0); self.cf_thr_a = mx.mean(mx.abs(da_in), axis=0)
                    ev_b = (mx.abs(db_in) > self.cf_thr_b[None, :]).astype(mx.float32) * mx.sign(db_in)
                    ev_a = (da_in > self.cf_thr_a[None, :]).astype(mx.float32)   # apical is one-sided: depolarise only
                    # per-cell threshold homeostasis: event rate drifts to cf_frac
                    self.cf_thr_b = self.cf_thr_b * mx.exp(0.02 * (mx.mean(mx.abs(ev_b), axis=0) - self.cf_frac) / self.cf_frac)
                    self.cf_thr_a = self.cf_thr_a * mx.exp(0.02 * (mx.mean(mx.abs(ev_a), axis=0) - self.cf_frac) / self.cf_frac)
                    zb = mx.zeros_like(ev_b)
                    dh_b = self._hh_basal_cf(a_b, self.cf_amp * ev_b, cur_mx, val_mx, n_steps, l23_gain, l23_i0, 0.5 * l23_rmax)
                    dh_a = self._hh_l23_echo(a_a, zb, self.cf_amp * ev_a, cur_mx, val_mx, n_steps, 1.0, 0.8 * l23_gain, l23_i0, l23_rmax)

                w0_hit = mx.zeros((P, self.V), dtype=mx.float32).at[p_vec_mx, w0_safe].add((cur_mx > 0).astype(mx.float32) * val_mx)
                rho_mx = rho_mx * (1.0 - 0.0005 * float(P)) + 0.0005 * mx.sum(w0_hit, axis=0)
                ret_mx = mx.clip(ret_mx + 0.010 * mx.mean(q_st * (w0_hit - q_st * ret_mx[None, :]), axis=0), 1e-5, 0.8)
                wret_mx = mx.clip(wret_mx + 0.012 * mx.mean(err_mx * (q_st * log_lift[None, :]), axis=0), 0.0, 2.5)
                if self.use_ind:
                    wind_mx = mx.clip(wind_mx + 0.015 * mx.mean(err_mx * ind_raw, axis=0), 0.0, 3.0)

                if self.full_ca:
                    # every synapse group learns by its post cell's calcium (see _ca_full); nothing else
                    f = fcd
                    for nm, key, cap in (("Q", "Q", q_cap), ("BQ", "B", q_cap), ("Wb", "Wb", 1.5), ("Wa", "Wa", 1.5),
                                         ("Wrec_", "Wr", 1.2), ("Ws", "Ws", 1.2), ("BWb", "BWb", 1.5), ("BWa", "BWa", 1.5), ("E", "E", 1.5)):
                        if key in f and not isinstance(f[key], float):
                            pn, mn = (nm + "p", nm + "m") if nm != "Wrec_" else ("Wrec_p", "Wrec_m")
                            a_, b_ = _dale_step_mx(getattr(self, pn), getattr(self, mn), f[key], cap=cap)
                            setattr(self, pn, a_); setattr(self, mn, b_)
                    # synaptic scaling: each hidden cell keeps the total strength of its incoming feedback at its birth value
                    Bn_ = mx.sqrt(mx.sum((self.BQp - self.BQm) ** 2, axis=0) + 1e-12)
                    if self.fc_bnorm is None: self.fc_bnorm = Bn_
                    scl = (self.fc_bnorm / Bn_)[None, :]
                    self.BQp = self.BQp * scl; self.BQm = self.BQm * scl
                    if not isinstance(f["cb"], float):
                        self.cbp, self.cbm = _dale_step_mx(self.cbp, self.cbm, f["cb"], cap=2.0)
                        self.cap, self.cam = _dale_step_mx(self.cap, self.cam, f["ca"], cap=2.0)
                    if not isinstance(f["b"], float):
                        self.bp, self.bm = _dale_step_mx(self.bp, self.bm, f["b"], cap=3.5)
                    self.Ep = self.Ep.at[:2].multiply(0.0); self.Em = self.Em.at[:2].multiply(0.0)
                if not self.full_ca:
                    gQ = (err_mx.T @ h_bac) * inv_P
                    self.vQ = self.vQ * rec_f + gQ * gQ
                    dQ = lr_q * gQ / (mx.sqrt(self.vQ) + 1e-5)
                    self.Qp, self.Qm = _dale_step_mx(self.Qp, self.Qm, dQ, cap=q_cap)
                    if self.fb_mode in ('exact', 'kp'):
                        dB = dQ
                        if self.fb_rate_mx is not None: dB = dB * self.fb_rate_mx
                        if self.fb_noise > 0: dB = dB * (1.0 + self.fb_noise * mx.random.normal(dB.shape))
                        self.BQp, self.BQm = _dale_step_mx(self.BQp, self.BQm, dB, cap=q_cap)

                    gb = mx.mean(err_mx, axis=0)
                    self.vb = self.vb * rec_f + gb * gb
                    db = lr_q * gb / (mx.sqrt(self.vb) + 1e-5)
                    self.bp, self.bm = _dale_step_mx(self.bp, self.bm, db, cap=3.5)

                    gu_mx = dh_b @ (self.BWbp - self.BWbm) + dh_a @ (self.BWap - self.BWam)

                    gWb = (dh_b.T @ u_net) * inv_P
                    self.vWb = self.vWb * rec_f + gWb * gWb
                    dWb = lr_w * gWb / (mx.sqrt(self.vWb) + 1e-5)
                    if self.ca_site is not None:
                        if self.ca_theta is not None and (s + 1) % 50 == 0:
                            cb_ = mx.sum(ca_dWb * gWb) / (mx.sqrt(mx.sum(ca_dWb * ca_dWb) * mx.sum(gWb * gWb)) + 1e-12)
                            hb_ = mx.sum(mx.abs(gWb) * mx.abs(u_net).mean(axis=0)[None, :]) * 0 + mx.sum(ca_dWb * ((h_b.T @ u_net) * inv_P)) / (mx.sqrt(mx.sum(ca_dWb * ca_dWb) * mx.sum(((h_b.T @ u_net) * inv_P) ** 2)) + 1e-12)
                            self.ca_log.append((s + 1, float(cb_), float(hb_)))
                            if (s + 1) % 250 == 0:
                                rec = self.ca_log[-5:]
                                print(f"    [calcium] step {s+1}: cos(calcium dW, error-gradient dW) {np.mean([r[1] for r in rec]):+.3f} | cos(calcium dW, Hebbian h*u) {np.mean([r[2] for r in rec]):+.3f}", flush=True)
                        dWb = ca_dWb
                    self.Wbp, self.Wbm = _dale_step_mx(self.Wbp, self.Wbm, dWb, cap=1.5)
                    self.BWbp, self.BWbm = _dale_step_mx(self.BWbp, self.BWbm, self._bw_step(dWb, self.bw_rate_b), cap=1.5)
                    gcb = mx.mean(dh_b, axis=0); self.vcb = self.vcb * rec_f + gcb * gcb
                    self.cbp, self.cbm = _dale_step_mx(self.cbp, self.cbm, lr_w * gcb / (mx.sqrt(self.vcb) + 1e-5), cap=2.0)

                    gWa = (dh_a.T @ u_net) * inv_P
                    self.vWa = self.vWa * rec_f + gWa * gWa
                    dWa = lr_w * gWa / (mx.sqrt(self.vWa) + 1e-5)
                    if self.ca_site is not None: dWa = ca_dWa
                    self.Wap, self.Wam = _dale_step_mx(self.Wap, self.Wam, dWa, cap=1.5)
                    self.BWap, self.BWam = _dale_step_mx(self.BWap, self.BWam, self._bw_step(dWa, self.bw_rate_a), cap=1.5)
                    gca = mx.mean(dh_a, axis=0); self.vca = self.vca * rec_f + gca * gca
                    self.cap, self.cam = _dale_step_mx(self.cap, self.cam, lr_w * gca / (mx.sqrt(self.vca) + 1e-5), cap=2.0)

                    gWrec = (dh_b.T @ h_prev) * inv_P
                    self.vWrec = self.vWrec * rec_f + gWrec * gWrec
                    self.Wrec_p, self.Wrec_m = _dale_step_mx(self.Wrec_p, self.Wrec_m, lr_rec * gWrec / (mx.sqrt(self.vWrec) + 1e-3), cap=1.2)

                    gWs = ((dh_b + dh_a).T @ q_st) * inv_P
                    self.vWs = self.vWs * rec_f + gWs * gWs
                    self.Wsp, self.Wsm = _dale_step_mx(self.Wsp, self.Wsm, lr_qs * gWs / (mx.sqrt(self.vWs) + 1e-3), cap=1.2)

                    ge_accum = mx.zeros((self.V, self.D), dtype=mx.float32)
                    for k in range(self.N_LAG):
                        ids_k = hist_np[:, k]; msk_k = (ids_k > 1).astype(np.float32)
                        if np.any(msk_k > 0.5):
                            ids_safe = np.where(ids_k > 1, ids_k, 0).astype(np.int32)
                            ge_accum = ge_accum.at[mx.array(ids_safe, dtype=mx.int32)].add(gu_mx[:, k * self.D : (k + 1) * self.D] * mx.array(msk_k)[:, None])
                    gu_tr = gu_mx[:, self.N_LAG * self.D :].reshape(P, self.N_TR, self.D)
                    ge_hist = mx.einsum("kt,ptd->pkd", self.tw_mx, gu_tr)
                    h_mask = mx.array((hist_np > 1).astype(np.float32))[:, :, None]
                    h_safe = mx.array(np.where(hist_np > 1, hist_np, 0).astype(np.int32))
                    ge_accum = ge_accum.at[h_safe.reshape(-1)].add((ge_hist * h_mask).reshape(-1, self.D))
                    ge_accum = ge_accum * inv_P
                    act_e = (mx.sum(mx.abs(ge_accum), axis=1, keepdims=True) > 1e-9).astype(mx.float32)
                    self.vE = self.vE * (1.0 - (1.0 - rec_f) * act_e) + ge_accum * ge_accum
                    dE = (lr_e * ge_accum / (mx.sqrt(self.vE) + 1e-5)) * act_e
                    if not self.freeze_e:
                        self.Ep, self.Em = _dale_step_mx(self.Ep, self.Em, dE, cap=1.5)
                    self.Ep = self.Ep.at[:2].multiply(0.0); self.Em = self.Em.at[:2].multiply(0.0)

            # Update causal fast-weight Hebbian induction matrix M_ind (during BOTH train & eval — 100% causal online STP!)
            if self.use_ind:
                w0v_c = ((cur_mx > 1).astype(mx.float32) * val_mx)
                M_ind = 0.985 * M_ind
                M_ind = M_ind.at[p_vec_mx, w0_safe].add(k_ind * w0v_c[:, None])
                Z_ind = 0.985 * Z_ind + k_ind * w0v_c[:, None]
            h_prev = h_bac

            if return_outputs:
                mx.eval(spk_mx)
                out_spk[s] = np.array(spk_mx, dtype=np.float32)
            elif (s + 1) % 16 == 0 or s == S - 1:
                mx.eval(
                    tr_p, tr_m, q_st, hab, h_prev, M_ind, Z_ind, ret_mx, rho_mx, wret_mx, wind_mx,
                    self.Ep, self.Em, self.Wbp, self.Wbm, self.BWbp, self.BWbm, self.cbp, self.cbm,
                    self.Wap, self.Wam, self.BWap, self.BWam, self.cap, self.cam,
                    self.Wrec_p, self.Wrec_m, self.Wsp, self.Wsm,
                    self.Qp, self.Qm, self.BQp, self.BQm, self.bp, self.bm,
                    self.vE, self.vWb, self.vcb, self.vWa, self.vca, self.vWrec, self.vWs, self.vQ, self.vb,
                )
            if log_every > 0 and (s + 1) % log_every == 0:
                dt_now = time.perf_counter() - t_start
                done_w = (s + 1) * P
                print(f"    [BAC-Q6-HH] {done_w:,}/{S*P:,} words ({done_w/dt_now:,.0f} w/s, {dt_now:.1f}s)", flush=True)

        if do_learn:
            mx.eval(ret_mx, rho_mx, wret_mx, wind_mx)
            self.ret_rate = np.array(ret_mx, dtype=np.float32)
            self.rho_base = np.array(rho_mx, dtype=np.float32)
            self.w_ret_p2 = np.array(wret_mx, dtype=np.float32)
            self.w_ind = np.array(wind_mx, dtype=np.float32)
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
        chunks = [[] for _ in range(P)]; lens = np.zeros(P, dtype=np.int64)
        for si in range(n_st):
            a, b = int(starts[si]), int(ends[si])
            r = int(np.argmin(lens)); chunks[r].append(ids[a:b]); lens[r] += (b - a)
        S = int(lens.max())
        prev1 = np.ones((S, P), dtype=np.int32); cur = np.zeros((S, P), dtype=np.int32); val = np.zeros((S, P), dtype=np.float32)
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
            prev1 = np.ones((S, B), dtype=np.int32); cur = np.zeros((S, B), dtype=np.int32); val = np.zeros((S, B), dtype=np.float32)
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
        all_syn = [
            self.Ep, self.Em, self.Wbp, self.Wbm, self.BWbp, self.BWbm,
            self.Wap, self.Wam, self.BWap, self.BWam,
            self.Wrec_p, self.Wrec_m, self.Wsp, self.Wsm,
            self.Qp, self.Qm, self.BQp, self.BQm, self.WKp_ind, self.WKm_ind,
        ]
        min_syn = min(float(mx.min(x)) for x in all_syn)
        return {"max_q_bq_diff": d_q, "min_synapse": min_syn}

    def save_weights(self, path: str):
        np.savez(
            path,
            Ep=np.array(self.Ep), Em=np.array(self.Em),
            Wbp=np.array(self.Wbp), Wbm=np.array(self.Wbm),
            BWbp=np.array(self.BWbp), BWbm=np.array(self.BWbm),
            cbp=np.array(self.cbp), cbm=np.array(self.cbm),
            Wap=np.array(self.Wap), Wam=np.array(self.Wam),
            BWap=np.array(self.BWap), BWam=np.array(self.BWam),
            cap=np.array(self.cap), cam=np.array(self.cam),
            Wrec_p=np.array(self.Wrec_p), Wrec_m=np.array(self.Wrec_m),
            Wsp=np.array(self.Wsp), Wsm=np.array(self.Wsm),
            Qp=np.array(self.Qp), Qm=np.array(self.Qm),
            BQp=np.array(self.BQp), BQm=np.array(self.BQm),
            bp=np.array(self.bp), bm=np.array(self.bm),
            WKp_ind=np.array(self.WKp_ind), WKm_ind=np.array(self.WKm_ind),
            ret_rate=self.ret_rate, rho_base=self.rho_base,
            w_ret_p2=self.w_ret_p2, w_ind=self.w_ind,
        )

    def load_weights(self, path: str):
        z = np.load(path)
        for k in (
            "Ep", "Em", "Wbp", "Wbm", "BWbp", "BWbm", "cbp", "cbm",
            "Wap", "Wam", "BWap", "BWam", "cap", "cam", "Wrec_p", "Wrec_m",
            "Wsp", "Wsm", "Qp", "Qm", "BQp", "BQm", "bp", "bm", "WKp_ind", "WKm_ind",
        ):
            if k in z: setattr(self, k, mx.array(z[k], dtype=mx.float32))
        for k in ("ret_rate", "rho_base", "w_ret_p2", "w_ind"):
            if k in z: setattr(self, k, z[k].astype(np.float32))
