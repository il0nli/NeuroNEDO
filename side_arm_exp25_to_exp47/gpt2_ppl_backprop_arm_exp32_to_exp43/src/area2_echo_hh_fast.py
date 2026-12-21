"""Fast Parallel-Reader Continuous dt = 0.10 ms Area 2 Two-Phase Echo HH + WB PV Cortex.

ANNOTATION (Separate, Annotated, Reversible Module):
  GPU-parallelized version of `area2_echo_hh.py` supporting runtime-selectable `P` readers
  (`P = 1` for strictly sequential single-reader online learning; `P = 16` or `32` for parallel
  readers filling all Apple Silicon GPU cores — 20x-50x faster with identical dt = 0.10 ms HH ODEs!).

  Honesty / Biological Invariant Note:
    - When `P = 1`: 100% strictly sequential single-reader online learning (zero parallel compromise).
    - When `P > 1`: P readers process disjoint story segments concurrently while sharing synapses
      (explicitly flagged idealization per SPEC_stage84_gpu.md; always check equivalence against P=1
      and turn off P>1 whenever testing sequential/episodic learning sensitive to update ordering!).
    - Eval always runs disjoint stories independently (`do_learn=False`), so parallel Eval is
      bit-exact identical to sequential Eval.
    - All biological invariants preserved identically: continuous dt = 0.10 ms Traub-Miles HH +
      Wang-Buzsaki PV ODEs, 100% Dale's Law (all synapses >= 0), ZERO softmax, ZERO backprop,
      ZERO weight copying (BQ+, BQ-, BW+, BW- start at 0 and receive identical local updates),
      VLEAK slow plasticity recovery, and local refractory plasticity ceiling on L5_2.
"""

import numpy as np
import mlx.core as mx

from .neurons import SYN_PARAMS, build_hh_lut, pyr_resting_state, pv_resting_state
from .area2_echo_hh import (
    _ECHO_HEADER,
    H_L23, N_TWIN_L23, V_L5, N_STAG_L5, NI_L5, D_FEAT, N_LAG, N_TR, DU_IN, TG_ECHO,
)


_AREA2_PARALLEL_STEP_SOURCE = """
    // Launches P threadgroups in parallel (grid = (P * 256, 1, 1), threadgroup = (256, 1, 1)).
    // Threadgroup r = threadgroup_position_in_grid.x simulates Reader r's complete continuous
    // dt = 0.10 ms Area 2 HH cortex (1,024 L2/3_2 HH E + 2,048 L5_2 HH E + 64 WB PV HH = 3,136 neurons/reader)
    // for ONE word step (Phase 1 pre-onset prediction + Phase 2 target apical echo contrast)!
    const uint tid = thread_position_in_threadgroup.x;
    const uint r   = threadgroup_position_in_grid.x;
    const device float4* lut4 = (const device float4*)lut;

    const int n_steps   = iprm[0];  // e.g. 250 steps = 25 ms gamma window at dt=0.10 ms
    const int do_learn  = iprm[1];
    const int use_story = iprm[2];

    const float dt       = fprm[0];
    const float echo_sc  = fprm[1];
    const float eps_pv   = fprm[2];
    const float l23_gain = fprm[3];
    const float l23_i0   = fprm[4];
    const float l23_rmax = fprm[5];
    const float l5_gain  = fprm[6];
    const float l5_irheo = fprm[7];
    const float l5_span  = fprm[8];
    const float st_gain  = fprm[9];
    const float al0 = fprm[10], al1 = fprm[11], al2 = fprm[12], al3 = fprm[13];
    const float dA_pv    = fprm[14];
    const float dG_pv    = fprm[15];
    const float w_ei_l5  = fprm[16];
    const float w_ie_l5  = fprm[17];
    const float r_ceil   = fprm[18];  // local Ca2+/refractory plasticity ceiling
    const float th0_l5   = fprm[19];  // sentinel cell 0 threshold offset (smaller -> lower Z0%)

    threadgroup float tg_u[DU_IN];
    threadgroup float tg_h[H_L23];
    threadgroup float tg_p2_act[V_L5];
    threadgroup float tg_red[TG_ECHO];
    threadgroup int   tg_ctx[N_LAG];
    threadgroup float tg_trp[N_TR * D_FEAT];
    threadgroup float tg_trm[N_TR * D_FEAT];
    threadgroup atomic_int nE_l5[4];
    threadgroup atomic_int nI_l5[4];

    const int ctx_base = (int)r * N_LAG;
    const int tr_base  = (int)r * (2 * N_TR * D_FEAT);
    if (tid < (uint)N_LAG) tg_ctx[tid] = ctx_in[ctx_base + (int)tid];
    tg_trp[tid] = tr_in[tr_base + (int)tid];
    tg_trm[tid] = tr_in[tr_base + N_TR * D_FEAT + (int)tid];
    if (tid == 0u) {
        for (int s = 0; s < 4; s++) {
            atomic_store_explicit(&nE_l5[s], 0, memory_order_relaxed);
            atomic_store_explicit(&nI_l5[s], 0, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float Vs_rest  = rest_hh[0];
    const float m_rest   = rest_hh[1];
    const float h_rest   = rest_hh[2];
    const float n_rest   = rest_hh[3];
    const float pM_rest  = rest_hh[4];
    const float Vpv_rest = rest_hh[5];
    const float hpv_rest = rest_hh[6];
    const float npv_rest = rest_hh[7];

    const float als[4] = {al0, al1, al2, al3};
    const int j_row_w = (int)tid * DU_IN;
    const int v_row_q = (int)tid * H_L23;
    const bool is_pv = (tid < (uint)NI_L5);
    const float pv_ibg = is_pv ? (0.10f + 0.08f * ((float)tid / (float)NI_L5)) : 0.0f;

    const int w1 = prev1_ids[r];
    const int w0 = cur_ids[r];
    const float valid_r = valid_in[r];

    // 1. Update reader r's causal lag buffer & 4 slow NMDA traces using w1 (cleared on <eos> == 1!)
    if (tid == 0u) {
        if (w1 == 1) {
            for (int k = 0; k < N_LAG; k++) tg_ctx[k] = -1;
        } else {
            for (int k = N_LAG - 1; k > 0; k--) tg_ctx[k] = tg_ctx[k - 1];
            tg_ctx[0] = w1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (w1 == 1) {
        tg_trp[tid] = 0.0f;
        tg_trm[tid] = 0.0f;
    } else if (w1 > 1) {
        int ti = (int)tid / D_FEAT;
        int di = (int)tid - ti * D_FEAT;
        float al = als[ti];
        int eidx = w1 * D_FEAT + di;
        tg_trp[tid] = (1.0f - al) * tg_trp[tid] + al * Ep_in[eidx];
        tg_trm[tid] = (1.0f - al) * tg_trm[tid] + al * Em_in[eidx];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Save updated continuous state for reader r & assemble L4_2 net E-I input tg_u[0..511]
    if (tid < (uint)N_LAG) ctx_out[ctx_base + (int)tid] = tg_ctx[tid];
    tr_out[tr_base + (int)tid] = tg_trp[tid];
    tr_out[tr_base + N_TR * D_FEAT + (int)tid] = tg_trm[tid];

    {
        int k0 = (int)tid / D_FEAT;
        int d0 = (int)tid - k0 * D_FEAT;
        int wk = tg_ctx[k0];
        float u0 = (wk > 1) ? (Ep_in[wk * D_FEAT + d0] - Em_in[wk * D_FEAT + d0]) : 0.0f;
        float u1 = tg_trp[tid] - tg_trm[tid];
        tg_u[tid] = u0;
        tg_u[N_LAG * D_FEAT + tid] = u1;
        out_u[(int)r * DU_IN + (int)tid] = u0;
        out_u[(int)r * DU_IN + N_LAG * D_FEAT + (int)tid] = u1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // === 2. PHASE 1: L2/3_2 CONTINUOUS dt=0.10 ms HH PYRAMIDAL NEURONS ===
    float a_h = cp_in[tid] - cm_in[tid];
    for (int i = 0; i < DU_IN; i++) {
        a_h += (Wp_in[j_row_w + i] - Wm_in[j_row_w + i]) * tg_u[i];
    }

    int spk_l23 = 0;
    for (int tw = 0; tw < N_TWIN_L23; tw++) {
        float I_tw = l23_i0 + ((float)tw - 1.5f) * 0.55f + l23_gain * a_h;
        if (I_tw > 1.3f) {
            float Vs = Vs_rest, m = m_rest, h = h_rest, n = n_rest, pM = pM_rest;
            spk_l23 += hh_pyr_run_window(lut4, Vs, m, h, n, pM, I_tw, dt, n_steps);
        }
    }
    float h_rate = clamp((float)spk_l23 / l23_rmax, 0.0f, 1.25f);
    tg_h[tid] = h_rate;
    out_h[(int)r * H_L23 + (int)tid] = h_rate;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // === 3. PHASE 1: L5_2 STAGGERED-RHEOBASE HH + REAL CONTINUOUS dt=0.10 ms WB PV INHIBITION ===
    float z_v = bp_in[tid] - bm_in[tid];
    for (int j = 0; j < H_L23; j++) {
        float hj = tg_h[j];
        if (hj > 1e-5f) z_v += (Qp_in[v_row_q + j] - Qm_in[v_row_q + j]) * hj;
    }
    if (use_story == 1 && tid >= 2u) {
        z_v += st_gain * story_drive[(int)r * V_L5 + (int)tid];
    }

    float I_sig = (tid > 0u) ? (l5_gain * z_v) : -10.0f;
    float e_Vs[N_STAG_L5], e_m[N_STAG_L5], e_h[N_STAG_L5], e_n[N_STAG_L5], e_pM[N_STAG_L5], e_I[N_STAG_L5];
    int n_act_e = 0;
    for (int stg = 0; stg < N_STAG_L5; stg++) {
        float u_s = (float)stg / (float)(N_STAG_L5 - 1);
        float th_off = th0_l5 + l5_span * u_s * u_s;
        float ic = l5_irheo - th_off + I_sig;
        e_I[stg] = ic;
        if (ic > 1.3f) {
            e_Vs[stg] = Vs_rest; e_m[stg] = m_rest; e_h[stg] = h_rest; e_n[stg] = n_rest; e_pM[stg] = pM_rest;
            n_act_e = stg + 1;
        }
    }
    float gG_e = 0.0f;
    float pv_V = Vpv_rest, pv_h = hpv_rest, pv_n = npv_rest, pv_gA = 0.0f;
    int spk_l5 = 0;

    for (int k = 0; k < n_steps; k++) {
        int cur = k & 3;
        int clr = (k + 2) & 3;
        if (tid == 0u) {
            atomic_store_explicit(&nE_l5[clr], 0, memory_order_relaxed);
            atomic_store_explicit(&nI_l5[clr], 0, memory_order_relaxed);
        }
        gG_e *= dG_pv;
        int step_e_spk = 0;
        for (int stg = 0; stg < n_act_e; stg++) {
            if (hh_pyr_step_gaba(lut4, e_Vs[stg], e_m[stg], e_h[stg], e_n[stg], e_pM[stg], e_I[stg], gG_e, dt)) {
                step_e_spk++;
            }
        }
        if (step_e_spk > 0) {
            spk_l5 += step_e_spk;
            atomic_fetch_add_explicit(&nE_l5[cur], step_e_spk, memory_order_relaxed);
        }
        if (is_pv) {
            pv_gA *= dA_pv;
            if (hh_pv_step(lut4, pv_V, pv_h, pv_n, pv_ibg, pv_gA, dt)) {
                atomic_fetch_add_explicit(&nI_l5[cur], 1, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int nEs = atomic_load_explicit(&nE_l5[cur], memory_order_relaxed);
        int nIs = atomic_load_explicit(&nI_l5[cur], memory_order_relaxed);
        if (nIs > 0) gG_e += (float)nIs * w_ie_l5;
        if (is_pv && nEs > 0) pv_gA += (float)nEs * w_ei_l5;
    }

    float r_v = (tid > 0u) ? (float)spk_l5 : 0.0f;
    out_l5_spk[(int)r * V_L5 + (int)tid] = r_v;

    // Divisive PV linear normalization across L5_2 pool (ZERO softmax!)
    tg_red[tid] = (tid > 0u) ? (r_v + eps_pv) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) tg_red[tid] += tg_red[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float z_sum = max(tg_red[0], 1e-6f);
    float p2_v = (tid > 0u) ? ((r_v + eps_pv) / z_sum) : 0.0f;
    tg_p2_act[tid] = (r_v > 0.0f) ? p2_v : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // === 4. PHASE 2 (ONSET TARGET y = w0): LOCAL TWO-PHASE APICAL ECHO CONTRAST ===
    float e_v = 0.0f;
    float dh_j = 0.0f;
    if (do_learn == 1 && w0 > 0 && valid_r > 0.5f) {
        if ((int)tid == w0) {
            float ceil_gate = clamp(1.0f - r_v / r_ceil, 0.0f, 1.0f);
            e_v = (1.0f - p2_v) * ceil_gate;
        } else if (tid > 0u && r_v > 0.0f) {
            e_v = -p2_v;
        }

        // Phase-1 (predicted) & Phase-2 (target burst) apical echo via ZERO-START BQp, BQm >= 0!
        float a_p1 = 0.0f;
        for (int v = 1; v < V_L5; v++) {
            float pv = tg_p2_act[v];
            if (pv > 1e-6f) {
                int idx_vq = v * H_L23 + (int)tid;
                a_p1 += pv * (BQp_in[idx_vq] - BQm_in[idx_vq]);
            }
        }
        int idx_y = w0 * H_L23 + (int)tid;
        float a_p2 = BQp_in[idx_y] - BQm_in[idx_y];

        int spk_p1 = 0, spk_p2 = 0;
        for (int tw = 0; tw < N_TWIN_L23; tw++) {
            float tw_off = ((float)tw - 1.5f) * 0.55f;
            float I1 = l23_i0 + tw_off + l23_gain * (a_h + echo_sc * a_p1);
            if (I1 > 1.3f) {
                float Vs = Vs_rest, m = m_rest, h = h_rest, n = n_rest, pM = pM_rest;
                spk_p1 += hh_pyr_run_window(lut4, Vs, m, h, n, pM, I1, dt, n_steps);
            }
            float I2 = l23_i0 + tw_off + l23_gain * (a_h + echo_sc * a_p2);
            if (I2 > 1.3f) {
                float Vs = Vs_rest, m = m_rest, h = h_rest, n = n_rest, pM = pM_rest;
                spk_p2 += hh_pyr_run_window(lut4, Vs, m, h, n, pM, I2, dt, n_steps);
            }
        }
        dh_j = ((float)(spk_p2 - spk_p1) / l23_rmax) / max(echo_sc, 1e-4f);
    }
    out_err[(int)r * V_L5 + (int)tid] = e_v;
    out_dh[(int)r * H_L23 + (int)tid] = dh_j;
"""

_AREA2_PARALLEL_STEP_KERNEL = mx.fast.metal_kernel(
    name="hh_area2_parallel_echo_step_v1",
    input_names=[
        "lut", "iprm", "fprm", "rest_hh",
        "ctx_in", "tr_in",
        "Ep_in", "Em_in", "Wp_in", "Wm_in", "Qp_in", "Qm_in", "BQp_in", "BQm_in",
        "cp_in", "cm_in", "bp_in", "bm_in",
        "cur_ids", "prev1_ids", "valid_in", "story_drive",
    ],
    output_names=[
        "ctx_out", "tr_out",
        "out_u", "out_h", "out_l5_spk", "out_err", "out_dh",
    ],
    source=_AREA2_PARALLEL_STEP_SOURCE,
    header=_ECHO_HEADER,
)


def _dale_step(Wp, Wm, v, g, lr, rec_f, cap=0.0):
    """Exact Dale-constrained (>=0) local adaptive update with VLEAK slow recovery."""
    v = v * rec_f + g * g
    d = lr * g / (mx.sqrt(v) + 2e-4)
    wp = Wp + mx.maximum(d, 0.0)
    wm = Wm + mx.maximum(-d, 0.0)
    mn = mx.minimum(wp, wm)
    wp = wp - mn
    wm = wm - mn
    if cap > 0.0:
        wp = mx.minimum(wp, cap)
        wm = mx.minimum(wm, cap)
    return wp, wm, v, d


def _dale_fb_apply(Bp, Bm, d, cap=0.0):
    """Apply identical local delta d to ZERO-START reciprocal feedback synapses (NO weight copying!)."""
    bp = Bp + mx.maximum(d, 0.0)
    bm = Bm + mx.maximum(-d, 0.0)
    mn = mx.minimum(bp, bm)
    bp = bp - mn
    bm = bm - mn
    if cap > 0.0:
        bp = mx.minimum(bp, cap)
        bm = mx.minimum(bm, cap)
    return bp, bm


class FastArea2EchoHHCortex:
    """Parallel-Reader (P = 1, 8, 16, 32) Continuous dt = 0.10 ms Area 2 Echo HH + WB PV Cortex.

    Use `n_readers = 1` for exact strictly sequential single-reader online learning,
    or `n_readers = 16 / 32` to saturate all Apple Silicon GPU cores (~20x-40x speedup!).
    """

    def __init__(self, vocab_size: int = 256, dt: float = 0.10, seed: int = 32):
        assert vocab_size == V_L5
        self.vocab_size = vocab_size
        self.dt = float(dt)
        self.seed = int(seed)
        self.lut = mx.array(build_hh_lut(dt))
        Vs0, _, m0, h0, n0, pM0 = pyr_resting_state()
        Vpv0, hpv0, npv0 = pv_resting_state()
        self.rest_hh = mx.array(np.array([Vs0, m0, h0, n0, pM0, Vpv0, hpv0, npv0], dtype=np.float32))
        self.reset_weights()

    def reset_weights(self):
        rng = np.random.default_rng(self.seed)
        Ep0 = rng.uniform(0.0, 0.12, size=(V_L5, D_FEAT)).astype(np.float32)
        Em0 = rng.uniform(0.0, 0.12, size=(V_L5, D_FEAT)).astype(np.float32)
        Ep0[:2] = 0.0; Em0[:2] = 0.0
        sc_w = float(1.0 / np.sqrt(DU_IN))
        Wp0 = rng.uniform(0.0, 1.5 * sc_w, size=(H_L23, DU_IN)).astype(np.float32)
        Wm0 = rng.uniform(0.0, 1.5 * sc_w, size=(H_L23, DU_IN)).astype(np.float32)

        self.Ep = mx.array(Ep0); self.Em = mx.array(Em0); self.vE = mx.full((V_L5, D_FEAT), 1e-4, dtype=mx.float32)
        self.Wp = mx.array(Wp0); self.Wm = mx.array(Wm0); self.vW = mx.full((H_L23, DU_IN), 1e-4, dtype=mx.float32)
        self.BWp = mx.zeros((H_L23, DU_IN), dtype=mx.float32); self.BWm = mx.zeros((H_L23, DU_IN), dtype=mx.float32)
        self.Qp = mx.zeros((V_L5, H_L23), dtype=mx.float32); self.Qm = mx.zeros((V_L5, H_L23), dtype=mx.float32)
        self.BQp = mx.zeros((V_L5, H_L23), dtype=mx.float32); self.BQm = mx.zeros((V_L5, H_L23), dtype=mx.float32)
        self.vQ = mx.full((V_L5, H_L23), 1e-4, dtype=mx.float32)
        self.cp = mx.zeros((H_L23,), dtype=mx.float32); self.cm = mx.zeros((H_L23,), dtype=mx.float32)
        self.vc = mx.full((H_L23,), 1e-4, dtype=mx.float32)
        self.bp = mx.full((V_L5,), 0.35, dtype=mx.float32); self.bm = mx.zeros((V_L5,), dtype=mx.float32)
        self.vb = mx.full((V_L5,), 1e-4, dtype=mx.float32)
        self._eval_weights()

    def _eval_weights(self):
        mx.eval(
            self.Ep, self.Em, self.vE, self.Wp, self.Wm, self.BWp, self.BWm, self.vW,
            self.Qp, self.Qm, self.BQp, self.BQm, self.vQ,
            self.cp, self.cm, self.vc, self.bp, self.bm, self.vb,
        )

    def init_reader_state(self, n_readers: int):
        ctx = mx.array(np.full((n_readers, N_LAG), -1, dtype=np.int32))
        tr = mx.zeros((n_readers, 2 * N_TR * D_FEAT), dtype=mx.float32)
        mx.eval(ctx, tr)
        return ctx, tr

    def step_readers(
        self,
        ctx: mx.array,
        tr: mx.array,
        cur_ids: mx.array,
        prev1_ids: mx.array,
        valid: mx.array,
        story_drive: mx.array | None = None,
        do_learn: bool = False,
        n_steps: int = 250,
        lr_q: float = 0.025,
        lr_w: float = 0.025,
        lr_e: float = 0.025,
        vleak: float = 50000.0,
        echo_sc: float = 0.45,
        eps_pv: float = 0.04,
        l23_gain: float = 5.0,
        l23_i0: float = 5.2,
        l23_rmax: float = 24.0,
        l5_gain: float = 4.2,
        l5_irheo: float = 1.85,
        l5_span: float = 11.0,
        st_gain: float = 1.0,
        w_ei_l5: float = 0.005,
        w_ie_l5: float = 0.0035,
        r_ceil: float = 56.0,
        q_cap: float = 0.75,
        th0_l5: float = 0.25,
    ):
        P = int(cur_ids.shape[0])
        use_st = 1 if (story_drive is not None) else 0
        st_mx = story_drive.reshape(-1) if use_st else mx.zeros((1,), dtype=mx.float32)
        iprm = mx.array(np.array([n_steps, 1 if do_learn else 0, use_st], dtype=np.int32))
        fprm = mx.array(np.array([
            self.dt, echo_sc, eps_pv,
            l23_gain, l23_i0, l23_rmax, l5_gain, l5_irheo, l5_span, st_gain,
            0.50, 0.22, 0.08, 0.025,
            np.exp(-self.dt / SYN_PARAMS.tau_AMPA),
            np.exp(-self.dt / 8.0),
            w_ei_l5, w_ie_l5, r_ceil, th0_l5,
        ], dtype=np.float32))

        ctx_new, tr_new, u_out, h_out, l5_spk, err_out, dh_out = _AREA2_PARALLEL_STEP_KERNEL(
            inputs=[
                self.lut, iprm, fprm, self.rest_hh,
                ctx.reshape(-1), tr.reshape(-1),
                self.Ep.reshape(-1), self.Em.reshape(-1),
                self.Wp.reshape(-1), self.Wm.reshape(-1),
                self.Qp.reshape(-1), self.Qm.reshape(-1),
                self.BQp.reshape(-1), self.BQm.reshape(-1),
                self.cp, self.cm, self.bp, self.bm,
                cur_ids, prev1_ids, valid, st_mx,
            ],
            grid=(P * TG_ECHO, 1, 1),
            threadgroup=(TG_ECHO, 1, 1),
            template=[
                ("H_L23", H_L23), ("N_TWIN_L23", N_TWIN_L23), ("V_L5", V_L5),
                ("N_STAG_L5", N_STAG_L5), ("NI_L5", NI_L5), ("D_FEAT", D_FEAT),
                ("N_LAG", N_LAG), ("N_TR", N_TR), ("DU_IN", DU_IN), ("TG_ECHO", TG_ECHO),
            ],
            output_shapes=[
                (P, N_LAG), (P, 2 * N_TR * D_FEAT),
                (P, DU_IN), (P, H_L23), (P, V_L5), (P, V_L5), (P, H_L23),
            ],
            output_dtypes=[mx.int32] + [mx.float32] * 6,
        )

        if do_learn:
            # Scale recovery smoothly with P readers (matches P words of VLEAK decay!)
            rec_f = float(max(0.5, 1.0 - float(P) / vleak))
            inv_p = 1.0 / float(P)

            # 1. Echo onto L4_2 via ZERO-START BWp - BWm BEFORE updating BW!
            gu = dh_out @ (self.BWp - self.BWm)  # [P, DU_IN]

            # 2. Local Q+/Q- and ZERO-START BQ+/BQ- update (identical local deltas, Dale >= 0!)
            gQ = (err_out.T @ h_out) * inv_p
            self.Qp, self.Qm, self.vQ, dQ = _dale_step(self.Qp, self.Qm, self.vQ, gQ, lr_q, rec_f, cap=q_cap)
            self.BQp, self.BQm = _dale_fb_apply(self.BQp, self.BQm, dQ, cap=q_cap)

            gb = err_out.sum(axis=0) * inv_p
            self.bp, self.bm, self.vb, _ = _dale_step(self.bp, self.bm, self.vb, gb, lr_q, rec_f)

            # 3. Local W+/W- and ZERO-START BW+/BW- update (identical local deltas, NO initial weight copy!)
            gW = (dh_out.T @ u_out) * inv_p
            self.Wp, self.Wm, self.vW, dW = _dale_step(self.Wp, self.Wm, self.vW, gW, lr_w, rec_f)
            self.BWp, self.BWm = _dale_fb_apply(self.BWp, self.BWm, dW)

            gc = dh_out.sum(axis=0) * inv_p
            self.cp, self.cm, self.vc, _ = _dale_step(self.cp, self.cm, self.vc, gc, lr_w, rec_f)

            # 4. Local L4_2 word feature update Ep, Em >= 0 for the 4 active lag words per reader
            lag_ids = ctx_new.reshape(-1)                           # [P * 4]
            lag_gu = gu[:, : N_LAG * D_FEAT].reshape(-1, D_FEAT)    # [P * 4, 64]
            m_ok = (lag_ids > 1).astype(mx.float32)[:, None]
            safe_ids = mx.maximum(lag_ids, 0)
            gE = mx.zeros((V_L5, D_FEAT), dtype=mx.float32).at[safe_ids].add(lag_gu * m_ok) * inv_p
            self.Ep, self.Em, self.vE, _ = _dale_step(self.Ep, self.Em, self.vE, gE, lr_e, rec_f)

        return ctx_new, tr_new, l5_spk, h_out

    def train_stream(
        self,
        ids: np.ndarray,
        story_ids: np.ndarray | None = None,
        story_drive_all: np.ndarray | None = None,
        n_readers: int = 16,
        eval_sync_every: int = 16,
        **step_kw,
    ) -> dict[str, float]:
        """Train on a token stream with P = n_readers concurrent continuous dt=0.10 ms HH readers.

        Story-boundary clean: reader start indices are aligned to story starts (eos_id == 1) whenever
        possible so no reader starts mid-sentence, and <eos> cleanly wipes each reader's lag & traces.
        """
        T = len(ids)
        P = int(n_readers)
        starts = np.linspace(1, T, P + 1, dtype=np.int32)
        # Snap interior reader starts to nearest <eos>+1 when available (clean story starts!)
        eos_pos = np.where(ids == 1)[0]
        if len(eos_pos) >= P and P > 1:
            for r in range(1, P):
                j = int(np.searchsorted(eos_pos, starts[r]))
                if j < len(eos_pos):
                    starts[r] = min(T - 1, int(eos_pos[j]) + 1)
        lens = starts[1:] - starts[:-1]
        T_max = int(lens.max())

        ctx, tr = self.init_reader_state(P)
        ids_mx = mx.array(ids.astype(np.int32))
        st_mx = mx.array(story_drive_all.astype(np.float32)) if story_drive_all is not None else None
        st0 = starts[:-1]
        st1 = starts[1:]

        last_spk = None
        last_h = None
        for t in range(T_max):
            ii = np.minimum(st0 + t, st1 - 1)
            val = (st0 + t < st1).astype(np.float32)
            # First step of each reader sees prev1 = 1 (<eos>) for clean story start!
            p1 = np.where(t == 0, 1, ids[np.maximum(ii - 1, 0)]).astype(np.int32)
            cur = ids[ii].astype(np.int32)
            sd = st_mx[mx.array(ii)] if st_mx is not None else None
            ctx, tr, last_spk, last_h = self.step_readers(
                ctx, tr, mx.array(cur), mx.array(p1), mx.array(val),
                story_drive=sd, do_learn=True, **step_kw,
            )
            if (t + 1) % eval_sync_every == 0 or t == T_max - 1:
                mx.eval(
                    ctx, tr, last_spk, last_h,
                    self.Ep, self.Em, self.vE, self.Wp, self.Wm, self.BWp, self.BWm, self.vW,
                    self.Qp, self.Qm, self.BQp, self.BQm, self.vQ,
                    self.cp, self.cm, self.vc, self.bp, self.bm, self.vb,
                )

        spk_np = np.array(last_spk, dtype=np.float32)
        h_np = np.array(last_h, dtype=np.float32)
        return dict(
            l23_mean_h=float(h_np.mean()),
            l5_active=float((spk_np > 0).sum(axis=1).mean()),
            l5_max_spk=float(spk_np.max()),
        )

    def eval_stream_parallel_stories(
        self,
        ids: np.ndarray,
        story_drive_all: np.ndarray | None = None,
        batch_stories: int = 32,
        **step_kw,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate held-out stories in parallel (bit-exact identical to sequential P=1 eval!)."""
        T = len(ids)
        eos_pos = np.where(ids == 1)[0]
        s_starts = [0] + [int(p) + 1 for p in eos_pos if p + 1 < T]
        s_ends   = [int(p) + 1 for p in eos_pos if p + 1 < T] + [T]
        spans = [(a, b) for a, b in zip(s_starts, s_ends) if b > a]

        l5_out = np.zeros((T, V_L5), dtype=np.float32)
        h_out_all = np.zeros((T, H_L23), dtype=np.float32)

        for b0 in range(0, len(spans), batch_stories):
            batch = spans[b0 : b0 + batch_stories]
            P = len(batch)
            st0 = np.array([a for a, _ in batch], dtype=np.int32)
            st1 = np.array([b for _, b in batch], dtype=np.int32)
            L_max = int((st1 - st0).max())
            ctx, tr = self.init_reader_state(P)
            spk_steps = []; h_steps = []; ii_steps = []; val_steps = []
            for t in range(L_max):
                ii = np.minimum(st0 + t, st1 - 1)
                val = (st0 + t < st1)
                p1 = np.where(t == 0, 1, ids[np.maximum(ii - 1, 0)]).astype(np.int32)
                cur = ids[ii].astype(np.int32)
                sd = mx.array(story_drive_all[ii].astype(np.float32)) if story_drive_all is not None else None
                ctx, tr, spk_t, h_t = self.step_readers(
                    ctx, tr, mx.array(cur), mx.array(p1), mx.array(val.astype(np.float32)),
                    story_drive=sd, do_learn=False, **step_kw,
                )
                spk_steps.append(spk_t); h_steps.append(h_t); ii_steps.append(ii); val_steps.append(val)
                if (t + 1) % 32 == 0 or t == L_max - 1:
                    mx.eval(ctx, tr, *spk_steps[-32:], *h_steps[-32:])
            for spk_t, h_t, ii, val in zip(spk_steps, h_steps, ii_steps, val_steps):
                s_np = np.array(spk_t, dtype=np.float32)
                h_np = np.array(h_t, dtype=np.float32)
                for r in range(P):
                    if val[r]:
                        l5_out[ii[r]] = s_np[r]
                        h_out_all[ii[r]] = h_np[r]
        return l5_out, h_out_all


def _self_test():
    import time
    print("Running FastArea2EchoHHCortex (P = 1, 16, 32 continuous dt=0.10 ms HH + WB PV) benchmark & invariant test...")
    rng = np.random.default_rng(7)
    N_tok = 8192
    ids = rng.integers(2, 60, size=N_tok, dtype=np.int32)
    ids[np.arange(80, N_tok, 80)] = 1  # ~100 synthetic stories

    # 1. Benchmark P = 1 vs P = 16 vs P = 32
    for P in (1, 16, 32):
        m = FastArea2EchoHHCortex(vocab_size=256, dt=0.10, seed=32)
        n_run = 1024 if P == 1 else N_tok
        # Warmup kernel compile
        if P == 1:
            m.train_stream(ids[:64], n_readers=1)
            m.reset_weights()
        t0 = time.perf_counter()
        st = m.train_stream(ids[:n_run], n_readers=P)
        dt_s = time.perf_counter() - t0
        dq = float(mx.max(mx.abs(m.Qp - m.BQp))) + float(mx.max(mx.abs(m.Qm - m.BQm)))
        mn = min(float(mx.min(x)) for x in (m.Ep, m.Em, m.Wp, m.Wm, m.BWp, m.BWm, m.Qp, m.Qm, m.BQp, m.BQm))
        print(f"  Train P={P:2d} ({n_run:4d} tok): {n_run/dt_s:7.0f} w/s ({dt_s:.2f}s) | L2/3_2 h={st['l23_mean_h']:.2f} L5 active={st['l5_active']:.1f}/255 maxSpk={st['l5_max_spk']:.0f} | max|Q-BQ|={dq:.1e} minW={mn:.4f}")
        assert dq == 0.0 and mn >= 0.0

    # 2. Verify Parallel-Story Eval speed AND 0.0 bit-exact equivalence to Sequential P=1 Eval!
    m = FastArea2EchoHHCortex(vocab_size=256, dt=0.10, seed=32)
    m.train_stream(ids[:2048], n_readers=16)
    t0 = time.perf_counter()
    l5_seq, _ = m.eval_stream_parallel_stories(ids[:1024], batch_stories=1)
    dt_seq = time.perf_counter() - t0
    t1 = time.perf_counter()
    l5_par, _ = m.eval_stream_parallel_stories(ids[:1024], batch_stories=32)
    dt_par = time.perf_counter() - t1
    diff_ev = float(np.max(np.abs(l5_seq - l5_par)))
    print(f"  Eval (1024 tok): batch=1 {1024/dt_seq:.0f} w/s vs batch=32 {1024/dt_par:.0f} w/s | bit-exact max diff = {diff_ev:.8f}")
    assert diff_ev == 0.0
    print("  ALL BENCHMARKS & INVARIANTS PASSED!")


if __name__ == "__main__":
    _self_test()
