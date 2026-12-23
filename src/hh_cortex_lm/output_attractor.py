"""Exp 49b output attractor area (pre-registered in docs/EVIDENCE.md, "Readout A").

50 pools (one per GloVe dimension) x 64 two-compartment HH pyramidal cells (pyr_step_mid_can, dt = 0.10 ms), the same
pool code as L5's output; each pool has 6 Wang-Buzsaki PV cells for its own feedback inhibition (E -> PV -> E, GABA_A).
One threadgroup per replicate copy; replicates share the weights and differ only in their noise streams.
  - Input: cell (d, c) gets a dendritic AMPA conductance (host-scaled: the teaching pattern while learning, the L5 output
    cell (d, c)'s spike count at recall), rising over 5 ms, with the feature layer's input fluctuation (CV 0.2).
  - Recurrence: all-to-all E -> E (no autapses), spike-triggered AMPA + NMDA (Mg2+ block, tau 100 ms) on the dendrite,
    w >= 0, scaled by a diffuse acetylcholine-like gain (0 while learning, 1 at recall).
  - Learning (one replicate only), after each word: y_i = min(1, n_i / y_ref);
        W_ij += eta * y_i * (y_j - W_ij)  for every j != i
    (post-gated, bounded: W_ij tends to how active cell j is when cell i is active).
  - State is never reset inside a stream.
Weights are stored transposed (Wt[j * NE + i]: from cell j onto cell i), so a spike of j reads a contiguous row.
"""

import numpy as np
import mlx.core as mx

from .cortex import _STM_HEADER
from .neurons import SYN_PARAMS, build_hh_lut, pv_resting_state, pyr_resting_state

NP_A = 50            # pools
NC_A = 64            # E cells per pool
NE_A = NP_A * NC_A   # 3200
NIP_A = 6            # PV cells per pool
NI_A = NP_A * NIP_A  # 300
TG_A = 640
CPT_A = NE_A // TG_A  # E cells per thread (5)
E_SL = 11            # Vs, Vd, m, h, n, pM, gG, gA_rec, gN_rec, x_ou, rng
I_SL = 4             # V, h, n, gA
REP_SL = NE_A * E_SL + NI_A * I_SL


_SOURCE = """
    const uint tid = thread_position_in_threadgroup.x;
    const int rep = (int)threadgroup_position_in_grid.x;
    const device float4* lut4 = (const device float4*)lut;

    threadgroup atomic_int poolE[4 * NP];
    threadgroup atomic_int poolI[4 * NP];
    threadgroup atomic_int nspk[4];
    threadgroup atomic_uint spk_mask[4][NW32];   // which E cells spiked this step (one bit per cell)
#if LEARN == 1
    threadgroup float ycnt[NE];
#endif

    const int W        = iprm[0];
    const int n_steps  = iprm[1];
    const int read_s   = iprm[2];   // first step of the readout window
    const float dt     = fprm[0];
    const float dA     = fprm[1];
    const float dN     = fprm[2];
    const float dG     = fprm[3];
    const float w_ei   = fprm[4];
    const float w_ie   = fprm[5];
    const float I_bg_e = fprm[6];
    const float I_bg_i = fprm[7];
    const float aA     = fprm[8];   // recurrent AMPA per unit weight (x ACh gain)
    const float aN     = fprm[9];   // recurrent NMDA per unit weight (x ACh gain)
    const float d_rise = fprm[10];
    const float d_ou   = fprm[11];
    const float cv_in  = fprm[12];
    const float eta    = fprm[13];
    const float y_ref  = fprm[14];
    const float s_ou   = sqrt(max(0.0f, 1.0f - d_ou * d_ou));
    const int so = rep * REPSL;

    float Vs[CPT], Vd[CPT], m[CPT], h[CPT], n[CPT], pM[CPT], gG[CPT], gA[CPT], gN[CPT], xo[CPT];
    uint rg[CPT];
    for (int k = 0; k < CPT; k++) {
        int o = so + ((int)tid + k * TG) * ESL;
        Vs[k] = st_in[o + 0]; Vd[k] = st_in[o + 1]; m[k] = st_in[o + 2]; h[k] = st_in[o + 3];
        n[k] = st_in[o + 4]; pM[k] = st_in[o + 5]; gG[k] = st_in[o + 6]; gA[k] = st_in[o + 7];
        gN[k] = st_in[o + 8]; xo[k] = st_in[o + 9]; rg[k] = as_type<uint>(st_in[o + 10]);
    }
    const bool isPV = tid < (uint)NI;
    float pV = -65.0f, ph = 0.99f, pn = 0.03f, pgA = 0.0f;
    const int ppool = isPV ? ((int)tid / NIP) : 0;
    if (isPV) {
        int o = so + NE * ESL + (int)tid * ISL;
        pV = st_in[o + 0]; ph = st_in[o + 1]; pn = st_in[o + 2]; pgA = st_in[o + 3];
    }
#if LEARN == 1
    for (int idx = (int)tid; idx < NE * NE; idx += TG) W_out[idx] = W_in[idx];
#endif
    if (tid < 4) atomic_store_explicit(&nspk[tid], 0, memory_order_relaxed);
    for (int q = (int)tid; q < 4 * NW32; q += TG) atomic_store_explicit(&spk_mask[q / NW32][q % NW32], 0u, memory_order_relaxed);
    for (int q = (int)tid; q < 4 * NP; q += TG) {
        atomic_store_explicit(&poolE[q], 0, memory_order_relaxed);
        atomic_store_explicit(&poolI[q], 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int s_idx = 0;
    for (int w = 0; w < W; w++) {
        float g_in[CPT];
        int c_all[CPT], c_read[CPT];
        for (int k = 0; k < CPT; k++) {
            g_in[k] = drive[w * NE + (int)tid + k * TG];
            c_all[k] = 0; c_read[k] = 0;
        }
        float rise = 0.0f;
        for (int s = 0; s < n_steps; s++) {
            int cur = s_idx & 3;
            int clr = (s_idx + 2) & 3;
            if (tid == 0) atomic_store_explicit(&nspk[clr], 0, memory_order_relaxed);
            if (tid < (uint)NW32) atomic_store_explicit(&spk_mask[clr][tid], 0u, memory_order_relaxed);
            if (tid < (uint)NP) {
                atomic_store_explicit(&poolE[clr * NP + (int)tid], 0, memory_order_relaxed);
                atomic_store_explicit(&poolI[clr * NP + (int)tid], 0, memory_order_relaxed);
            }
            rise = 1.0f - (1.0f - rise) * d_rise;
            for (int k = 0; k < CPT; k++) {
                int i = (int)tid + k * TG;
                gG[k] *= dG; gA[k] *= dA; gN[k] *= dN;
                rg[k] = rg[k] * 1664525u + 1013904223u;
                float u_a = (float)(rg[k] >> 8) * (1.0f / 16777216.0f);
                rg[k] = rg[k] * 1664525u + 1013904223u;
                float u_b = (float)(rg[k] >> 8) * (1.0f / 16777216.0f);
                xo[k] = xo[k] * d_ou + s_ou * ((u_a + u_b - 1.0f) * 2.4494897f);
                float g_now = g_in[k] * rise * max(0.0f, 1.0f + cv_in * xo[k]);
                float cVs = Vs[k], cVd = Vd[k], cm = m[k], ch = h[k], cn = n[k], cpM = pM[k];
                float Vp = cVs;
                pyr_step_mid_can(lut4, cVs, cVd, cm, ch, cn, cpM, I_bg_e, 0.0f, g_now + gA[k], gN[k], gG[k], 0.0f, dt);
                Vs[k] = cVs; Vd[k] = cVd; m[k] = cm; h[k] = ch; n[k] = cn; pM[k] = cpM;
                if (Vp < SPK_TH && cVs >= SPK_TH) {
                    c_all[k]++;
                    if (s >= read_s) c_read[k]++;
                    atomic_fetch_add_explicit(&nspk[cur], 1, memory_order_relaxed);
                    atomic_fetch_or_explicit(&spk_mask[cur][i >> 5], 1u << (i & 31), memory_order_relaxed);
                    atomic_fetch_add_explicit(&poolE[cur * NP + i / NC], 1, memory_order_relaxed);
                }
            }
            if (isPV) {
                pgA *= dA;
                float Vp = pV;
                pv_step_tpl<1>(lut4, pV, ph, pn, I_bg_i, pgA, dt);
                if (Vp < SPK_TH && pV >= SPK_TH) atomic_fetch_add_explicit(&poolI[cur * NP + ppool], 1, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int ns = atomic_load_explicit(&nspk[cur], memory_order_relaxed);
            if (ns > 0 && (aA > 0.0f || aN > 0.0f)) {
                for (int u = 0; u < NW32; u++) {
                    uint bm = atomic_load_explicit(&spk_mask[cur][u], memory_order_relaxed);
                    while (bm != 0u) {
                        int j = (u << 5) + ctz(bm);
                        bm &= (bm - 1u);
                        for (int k = 0; k < CPT; k++) {
                            int i = (int)tid + k * TG;
#if LEARN == 1
                            float wv = W_out[j * NE + i];
#else
                            float wv = W_in[j * NE + i];
#endif
                            gA[k] += aA * wv; gN[k] += aN * wv;   // the diagonal (autapse) weight is kept at 0
                        }
                    }
                }
            }
            for (int k = 0; k < CPT; k++) {
                int nI = atomic_load_explicit(&poolI[cur * NP + ((int)tid + k * TG) / NC], memory_order_relaxed);
                if (nI > 0) gG[k] += (float)nI * w_ie;
            }
            if (isPV) {
                int nE = atomic_load_explicit(&poolE[cur * NP + ppool], memory_order_relaxed);
                if (nE > 0) pgA += (float)nE * w_ei;
            }
            s_idx++;
        }
        for (int k = 0; k < CPT; k++) {
            int i = (int)tid + k * TG;
            out_all[(rep * W + w) * NE + i] = (float)c_all[k];
            out_read[(rep * W + w) * NE + i] = (float)c_read[k];
        }
#if LEARN == 1
        for (int k = 0; k < CPT; k++) ycnt[(int)tid + k * TG] = min(1.0f, (float)c_all[k] / y_ref);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int k = 0; k < CPT; k++) {
            int i = (int)tid + k * TG;
            float yi = ycnt[i];
            if (yi <= 0.0f) continue;
            float kk = eta * yi;
            for (int j = 0; j < NE; j++) {
                if (j == i) continue;
                int idx = j * NE + i;
                float wv = W_out[idx];
                W_out[idx] = wv + kk * (ycnt[j] - wv);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
    }

    for (int k = 0; k < CPT; k++) {
        int o = so + ((int)tid + k * TG) * ESL;
        st_out[o + 0] = Vs[k]; st_out[o + 1] = Vd[k]; st_out[o + 2] = m[k]; st_out[o + 3] = h[k];
        st_out[o + 4] = n[k]; st_out[o + 5] = pM[k]; st_out[o + 6] = gG[k]; st_out[o + 7] = gA[k];
        st_out[o + 8] = gN[k]; st_out[o + 9] = xo[k]; st_out[o + 10] = as_type<float>(rg[k]);
    }
    if (isPV) {
        int o = so + NE * ESL + (int)tid * ISL;
        st_out[o + 0] = pV; st_out[o + 1] = ph; st_out[o + 2] = pn; st_out[o + 3] = pgA;
    }
    if (tid == 0) ovfl_out[rep] = 0.0f;   // no spike buffer to overflow (bitmask)
"""

_LEARN_KERNEL = mx.fast.metal_kernel(
    name="hh_output_attractor_learn_v1",
    input_names=["lut", "iprm", "fprm", "st_in", "W_in", "drive"],
    output_names=["st_out", "W_out", "out_all", "out_read", "ovfl_out"],
    source=_SOURCE, header=_STM_HEADER,
)
_RECALL_KERNEL = mx.fast.metal_kernel(
    name="hh_output_attractor_recall_v1",
    input_names=["lut", "iprm", "fprm", "st_in", "W_in", "drive"],
    output_names=["st_out", "out_all", "out_read", "ovfl_out"],
    source=_SOURCE, header=_STM_HEADER,
)

DEFAULT_PARAMS = dict(
    word_ms=150.0, read_from_ms=75.0,
    w_ei=0.02, w_ie=0.004, I_bg_e=0.40, I_bg_i=0.14,
    g_rec_A=0.0, g_rec_N=0.0,       # recurrent gains per unit weight, at ACh gain 1
    tau_rise=5.0, cv_in=0.2,
    eta=0.02, y_ref=6.0,
)


class OutputAttractor:
    MAX_STEPS_PER_DISPATCH = 3000   # 2 words at 150 ms: each thread steps 5 E cells, so dispatches stay short

    def __init__(self, n_rep: int = 1, dt: float = 0.10, seed: int = 4949, **params):
        self.n_rep, self.dt, self.seed = int(n_rep), float(dt), int(seed)
        self.prm = dict(DEFAULT_PARAMS); self.prm.update(params)
        self.lut = mx.array(build_hh_lut(dt))
        self.W = np.zeros(NE_A * NE_A, dtype=np.float32)
        self.overflow = 0
        self.reset_state()

    def reset_state(self, n_rep: int | None = None):
        if n_rep is not None:
            self.n_rep = int(n_rep)
        Vs0, Vd0, m0, h0, n0, pM0 = pyr_resting_state()
        Vpv0, hpv0, npv0 = pv_resting_state()
        st = np.zeros(self.n_rep * REP_SL, dtype=np.float32)
        for r in range(self.n_rep):
            o = r * REP_SL
            e = st[o:o + NE_A * E_SL].reshape(NE_A, E_SL)
            e[:, :6] = (Vs0, Vd0, m0, h0, n0, pM0)
            seeds = ((np.arange(NE_A, dtype=np.uint64) + 1) * np.uint64(747796405)
                     + np.uint64((self.seed + 7919 * r) * 2654435761 & 0xFFFFFFFF)) & np.uint64(0xFFFFFFFF)
            e[:, 10] = seeds.astype(np.uint32).view(np.float32)
            p = st[o + NE_A * E_SL:o + REP_SL].reshape(NI_A, I_SL)
            p[:] = (Vpv0, hpv0, npv0, 0.0)
        self.st = mx.array(st)

    def _fprm(self, ach: float):
        p = self.prm
        return mx.array(np.array([
            self.dt, np.exp(-self.dt / SYN_PARAMS.tau_AMPA), np.exp(-self.dt / SYN_PARAMS.tau_NMDA_fast),
            np.exp(-self.dt / SYN_PARAMS.tau_GABA), p["w_ei"], p["w_ie"], p["I_bg_e"], p["I_bg_i"],
            ach * p["g_rec_A"], ach * p["g_rec_N"], np.exp(-self.dt / p["tau_rise"]),
            np.exp(-self.dt / SYN_PARAMS.tau_AMPA), p["cv_in"], p["eta"], p["y_ref"],
        ], dtype=np.float32))

    def run(self, drive: np.ndarray, learn: bool, ach: float):
        """drive: (W, 3200) input conductance per word and cell. Returns (all-window, readout-window) spike counts,
        each (n_rep, W, 3200). Consecutive dispatches hand state (and weights, when learning) on: one stream."""
        assert not learn or self.n_rep == 1
        drive = np.ascontiguousarray(drive, dtype=np.float32)
        n_steps = int(round(self.prm["word_ms"] / self.dt))
        read_s = int(round(self.prm["read_from_ms"] / self.dt))
        per = max(1, self.MAX_STEPS_PER_DISPATCH // n_steps)
        fprm = self._fprm(ach)
        tmpl = [("NP", NP_A), ("NC", NC_A), ("NE", NE_A), ("NIP", NIP_A), ("NI", NI_A), ("TG", TG_A), ("CPT", CPT_A),
                ("ESL", E_SL), ("ISL", I_SL), ("REPSL", REP_SL), ("NW32", NE_A // 32), ("LEARN", 1 if learn else 0)]
        st, Wc = self.st, mx.array(self.W)
        alls, reads = [], []
        for i in range(0, len(drive), per):
            d = drive[i:i + per]
            Wn = len(d)
            iprm = mx.array(np.array([Wn, n_steps, read_s], dtype=np.int32))
            shp = (self.n_rep * Wn * NE_A,)
            kw = dict(grid=(self.n_rep * TG_A, 1, 1), threadgroup=(TG_A, 1, 1), template=tmpl)
            if learn:
                st, Wc, ca, cr, ov = _LEARN_KERNEL(
                    inputs=[self.lut, iprm, fprm, st, Wc, mx.array(d.reshape(-1))],
                    output_shapes=[self.st.shape, (NE_A * NE_A,), shp, shp, (self.n_rep,)],
                    output_dtypes=[mx.float32] * 5, **kw)
                mx.eval(st, Wc, ca, cr, ov)
            else:
                st, ca, cr, ov = _RECALL_KERNEL(
                    inputs=[self.lut, iprm, fprm, st, Wc, mx.array(d.reshape(-1))],
                    output_shapes=[self.st.shape, shp, shp, (self.n_rep,)],
                    output_dtypes=[mx.float32] * 4, **kw)
                mx.eval(st, ca, cr, ov)
            self.overflow += int(np.array(ov).sum())
            alls.append(np.array(ca, dtype=np.float32).reshape(self.n_rep, Wn, NE_A))
            reads.append(np.array(cr, dtype=np.float32).reshape(self.n_rep, Wn, NE_A))
        self.st = st
        if learn:
            self.W = np.array(Wc, dtype=np.float32)
        return np.concatenate(alls, axis=1), np.concatenate(reads, axis=1)
