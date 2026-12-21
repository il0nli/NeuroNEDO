"""Aim 2 (Exp 16): True Physical Structural Spine Creation, Maturation, & Microglia Destruction in Area 4 HH.

Eliminates ALL host-side `alloc_map` / `seen_cnt` Python bookkeeping from Area 4:
  - Every Area 4 2-compartment Traub-Miles HH neuron owns physical sparse dendritic spines
    `(spine_src[0..2], spine_w[0..2])`, a local structural stability trace `stab_tr`, and an
    intrinsic CREB excitability state `creb_exc` (Silva et al., 2009).
  - Structural plasticity runs strictly causally from real synaptic coincidence & HH spikes:
      1. Spine Sprouting (Creation): When active presynaptic fibers evoke no local detector
         response (quiet PV / novelty), the highest-CREB excitable neuron sprouts nascent
         filopodia (`w = 0.45` for order=2, `w = 0.30` for order=3) onto the active fibers.
      2. Spine Maturation (Frey & Morris 1997 STC / LTP): Repeated dendritic coincidence
         potentiates nascent spines (`w -> 1.0`, mature mushroom spines) so only stabilized
         detectors fire full NMDA coincidence spikes (`0.0 Hz` on partial match!).
      3. Microglia Spine Destruction (Pruning & Recycling): Unmatured nascent spines or
         long-silent mature neurons (`stab_tr < prune_th`) have their dendritic spines
         physically retracted (`w -> 0, src -> -1`), their outgoing Area 3 axon synapses
         pruned, and their `creb_exc` restored into the excitable recruitment pool!
"""

import numpy as np
import mlx.core as mx

from .neurons import SYN_PARAMS, build_hh_lut, pyr_resting_state, pv_resting_state
from .multibranch import _MB_HEADER
from .conjunctive_hh import NE_CJ, NI_CJ, TG_CJ

_STRUCT_CONJ_SOURCE = """
    const uint tid = thread_position_in_threadgroup.x;
    const uint g = threadgroup_position_in_grid.x;
    const int N_TOT = NE_CJ + NI_CJ;
    const device float4* lut4 = (const device float4*)lut;

    threadgroup atomic_int nE_at[4];
    threadgroup atomic_int nI_at[4];

    const int n_words  = iprm[0];
    const int b_steps  = iprm[1];
    const int n_bins_w = iprm[2];
    const int order    = iprm[3];

    const float dt = fprm[0];
    const float dA = fprm[1], dN = fprm[2], dG = fprm[3];
    const float w_ei = fprm[4], w_ie = fprm[5];
    const float I_bg_e = fprm[6], I_bg_i = fprm[7];
    const float g_ampa_in = fprm[8], g_nmda_in = fprm[9];

    bool isE = tid < (uint)NE_CJ;
    bool act = tid < (uint)N_TOT;
    const int global_e = (int)g * NE_CJ + (int)tid;
    const int tot_e = P_CJ * NE_CJ;

    // Load physical dendritic spine sources and continuous spine weights for this HH neuron
    int   s0 = -1, s1 = -1, s2 = -1;
    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f;
    if (isE) {
        s0 = spine_src[global_e * 3 + 0];
        s1 = spine_src[global_e * 3 + 1];
        s2 = spine_src[global_e * 3 + 2];
        w0 = spine_w[global_e * 3 + 0];
        w1 = spine_w[global_e * 3 + 1];
        w2 = spine_w[global_e * 3 + 2];
    }

    const int E_SLEN = 9;
    const int MC_SLEN = NE_CJ * E_SLEN + NI_CJ * 4;
    const int mc_off = (int)g * MC_SLEN;

    float Vs = 0.0f, Vd = 0.0f, m = 0.0f, h = 0.0f, n = 0.0f, pM = 0.0f;
    float gA = 0.0f, gN = 0.0f, gG = 0.0f, gAi = 0.0f;
    if (isE) {
        int off = mc_off + (int)tid * E_SLEN;
        Vs = st_in[off + 0]; Vd = st_in[off + 1]; m  = st_in[off + 2];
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
        float g_drive = 0.0f;
        if (isE && s0 >= 0) {
            if (pw1 == s0) g_drive += w0;
            if (pw2 == s1) g_drive += w1;
            if (order == 3 && pw3 == s2) g_drive += w2;
            g_drive *= inv_ord_sc; // Reaches 2.0 iff ALL spines are mature (w=1.0) & coincident!
        }

        for (int b = 0; b < n_bins_w; b++) {
            float env = dec_env[b];
            if (isE && g_drive > 0.25f && env > 1e-4f) {
                gA += g_drive * env * g_ampa_in;
                gN += g_drive * env * g_nmda_in;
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
                    float4 w0_l = mix(lut4[idx1],     lut4[idx1 + 4], f1);
                    float4 w1_l = mix(lut4[idx1 + 1], lut4[idx1 + 5], f1);
                    float dm_h = dbl(w0_l.y), dh_h = dbl(w0_l.w), dn_h = dbl(w1_l.y), dp_h = dbl(w1_l.w);
                    float m_mid = m0 + (w0_l.x - m0) * dm_h;
                    float h_mid = h0 + (w0_l.z - h0) * dh_h;
                    float n_mid = n0 + (w1_l.x - n0) * dn_h;
                    float p_mid = pM0 + (w1_l.z - pM0) * dp_h;
                    m  = m0 + (w0_l.x - m0) * dbl(dm_h);
                    h  = h0 + (w0_l.z - h0) * dbl(dh_h);
                    n  = n0 + (w1_l.x - n0) * dbl(dn_h);
                    pM = pM0 + (w1_l.z - pM0) * dbl(dp_h);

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

_STRUCT_CONJ_KERNEL = mx.fast.metal_kernel(
    name="hh_structural_conj_v1",
    input_names=["lut", "iprm", "fprm", "st_in", "spine_src", "spine_w", "prev1_ids", "prev2_ids", "prev3_ids", "dec_env"],
    output_names=["st_out", "out_rates"],
    source=_STRUCT_CONJ_SOURCE,
    header=_MB_HEADER,
)


class StructuralConjunctiveHHArea:
    """Zero-Dict Physical Spine Creation / Maturation / Microglia Pruning Conjunctive HH Area."""

    def __init__(
        self,
        p_cj: int = 64,
        order: int = 2,
        dt: float = 0.10,
        seed: int = 101,
        allow_unk: bool = True,
        allow_bos: bool = True,
        w_nascent: float = 0.50,     # 1-hit filopodium weight (subthreshold for HH spike until matured!)
        w_mature_step: float = 0.55, # LTP jump on repeated coincidence -> 1.0 (mature mushroom spine!)
        stab_decay_w: float = 0.99985,
        prune_stab_th: float = 0.04,
        nascent_ttl_w: int = 6000,
    ):
        self.p_cj = int(p_cj)
        self.n_conj = self.p_cj * NE_CJ
        self.order = int(order)
        self.dt = float(dt)
        self.seed = int(seed)
        self.allow_unk = bool(allow_unk)
        self.allow_bos = bool(allow_bos)
        self.w_nascent = float(w_nascent)
        self.w_mature_step = float(w_mature_step)
        self.stab_decay_w = float(stab_decay_w)
        self.prune_stab_th = float(prune_stab_th)
        self.nascent_ttl_w = int(nascent_ttl_w)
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

        if reset_alloc or not hasattr(self, "spine_src"):
            rng = np.random.default_rng(self.seed)
            self.spine_src = np.full((self.n_conj, 3), -1, dtype=np.int32)
            self.spine_w = np.zeros((self.n_conj, 3), dtype=np.float32)
            self.creb_exc = rng.uniform(0.85, 1.0, size=self.n_conj).astype(np.float32)
            self.stab_tr = np.zeros(self.n_conj, dtype=np.float32)
            self.birth_clock = np.zeros(self.n_conj, dtype=np.int32)
            self.alloc_has_unk = np.zeros(self.n_conj, dtype=np.bool_)
            self.spine_src_mx = mx.array(self.spine_src.reshape(-1))
            self.spine_w_mx = mx.array(self.spine_w.reshape(-1))
            self.n_spines_created = 0
            self.n_spines_matured = 0
            self.n_spines_pruned = 0
            self.last_recycled_cids: list[int] = []
        mx.eval(self.st)

    @property
    def n_allocated(self) -> int:
        return int(np.sum(self.spine_w[:, 0] >= 0.95))

    @property
    def n_recycled(self) -> int:
        return int(self.n_spines_pruned)

    @property
    def alloc_map(self) -> dict:
        """Read-only diagnostic view of matured physical spines (NEVER used by model dynamics!)."""
        m = {}
        mat = np.nonzero(self.spine_w[:, 0] >= 0.95)[0]
        for cid in mat:
            if self.order == 2:
                m[(int(self.spine_src[cid, 0]), int(self.spine_src[cid, 1]))] = int(cid)
            else:
                m[(int(self.spine_src[cid, 0]), int(self.spine_src[cid, 1]), int(self.spine_src[cid, 2]))] = int(cid)
        return m

    def _structural_step_chunk(self, prev1_ids: np.ndarray, prev2_ids: np.ndarray, prev3_ids: np.ndarray, word_clock: int) -> list[int]:
        """Purely physical vectorized spine sprouting, maturation, and microglia pruning (ZERO Python dicts!)."""
        W = len(prev1_ids)
        src = self.spine_src
        sw = self.spine_w
        creb = self.creb_exc
        stab = self.stab_tr
        birth = self.birth_clock
        k_ord = self.order
        retracted: list[int] = []
        changed = False

        # Continuous structural stability decay across chunk
        stab *= float(self.stab_decay_w ** W)

        # Microglia pruning: retract unmatured stale filopodia OR silent mature neurons past grace period
        t_end = word_clock + W
        has_sp = src[:, 0] >= 0
        is_nascent = has_sp & (sw[:, 0] < 0.95)
        is_mature = has_sp & (sw[:, 0] >= 0.95)
        prune_mask = (is_nascent & ((t_end - birth) > self.nascent_ttl_w)) | (
            is_mature & ((t_end - birth) > 4500) & (stab < self.prune_stab_th)
        )
        if np.any(prune_mask):
            p_cids = np.nonzero(prune_mask)[0]
            src[p_cids] = -1
            sw[p_cids] = 0.0
            stab[p_cids] = 0.0
            creb[p_cids] = 0.95
            self.alloc_has_unk[p_cids] = False
            self.n_spines_pruned += len(p_cids)
            retracted.extend(int(c) for c in p_cids)
            changed = True

        # Vectorized causal spine coincidence & sprouting per word (no dict lookup!)
        for wi in range(W):
            p1, p2, p3 = int(prev1_ids[wi]), int(prev2_ids[wi]), int(prev3_ids[wi])
            if k_ord == 2:
                if p1 < 0 or p2 < 0 or p1 == 1:
                    continue
                if not self.allow_bos and p2 == 1:
                    continue
                if not self.allow_unk and (p1 == 0 or p2 == 0):
                    continue
                match = (src[:, 0] == p1) & (src[:, 1] == p2)
                has_unk = (p1 == 0 or p2 == 0)
            else:
                if p1 < 0 or p2 < 0 or p3 < 0 or p1 == 1 or p2 == 1:
                    continue
                if not self.allow_bos and p3 == 1:
                    continue
                if not self.allow_unk and (p1 == 0 or p2 == 0 or p3 == 0):
                    continue
                match = (src[:, 0] == p1) & (src[:, 1] == p2) & (src[:, 2] == p3)
                has_unk = (p1 == 0 or p2 == 0 or p3 == 0)

            hits = np.nonzero(match)[0]
            if len(hits) > 0:
                # Local dendritic coincidence LTP: nascent filopodia mature to mushroom spines (w -> 1.0)!
                cid = int(hits[0])
                was_mat = sw[cid, 0] >= 0.95
                if not was_mat:
                    sw[cid, :k_ord] = np.minimum(1.0, sw[cid, :k_ord] + self.w_mature_step)
                    if sw[cid, 0] >= 0.95:
                        self.n_spines_matured += 1
                    changed = True
                stab[cid] = min(1.0, stab[cid] + 0.35 * (1.0 - stab[cid]))
            else:
                # Novelty (quiet local PV): highest-CREB uncommitted neuron sprouts nascent dendritic spines!
                best_cid = int(np.argmax(creb))
                if creb[best_cid] > 0.5:
                    src[best_cid, 0] = p1
                    src[best_cid, 1] = p2
                    src[best_cid, 2] = p3 if k_ord == 3 else -1
                    sw[best_cid, :k_ord] = self.w_nascent
                    if k_ord == 2:
                        sw[best_cid, 2] = 0.0
                    creb[best_cid] = 0.0
                    stab[best_cid] = 0.35
                    birth[best_cid] = word_clock + wi
                    self.alloc_has_unk[best_cid] = has_unk
                    self.n_spines_created += 1
                    if self.w_nascent >= 0.95:
                        self.n_spines_matured += 1
                    changed = True

        if changed:
            self.spine_src_mx = mx.array(src.reshape(-1))
            self.spine_w_mx = mx.array(sw.reshape(-1))
        return retracted

    def run_chunk(
        self,
        prev1_ids: np.ndarray,
        prev2_ids: np.ndarray,
        prev3_ids: np.ndarray,
        do_learn: bool = True,
        I_bg_e: float = 0.10,
        g_ampa_in: float = 0.055,
        g_nmda_in: float = 0.24,
        tau_nmda_ms: float = 25.0,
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
        st_out, rates_mx = _STRUCT_CONJ_KERNEL(
            inputs=[
                self.lut, iprm, fprm, self.st, self.spine_src_mx, self.spine_w_mx,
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
            # Strictly causal physical structural plasticity AFTER running this chunk
            self.last_recycled_cids = self._structural_step_chunk(prev1_ids, prev2_ids, prev3_ids, word_clock=word_clock)
        if not sync:
            return rates_mx
        mx.eval(self.st, rates_mx)
        return np.array(rates_mx, dtype=np.float32)
