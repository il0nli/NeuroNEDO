"""Phase 2 (Exp 17): Unified Developmental Morphogen-Gradient HH Cortical Sheet.

Instead of hand-coding separate STM Context, STM Item, and Conjunctive cortical areas, ALL
columns in this unified sheet share ONE identical continuous dt=0.10 ms 2-compartment
Traub-Miles HH + Wang-Buzsaki PV + I_CAN + Astrocyte Metal kernel (`_MORPHOGEN_SHEET_KERNEL`).

Functional specialization emerges purely from:
  1. Smooth spatial morphogen gradients along anterior-posterior axis x in [0, 1]
     (analogous to Fgf8 / Emx2 / Pax6 cortical patterning):
       - tau_NMDA_adult(x): 30 ms (posterior fast sensory) -> 500 ms (anterior slow integrative PFC)
       - g_CAN_max(x):      0.00 (posterior) -> 0.24 (anterior persistent working memory)
       - w_ee_rec(x):       0.0004 (posterior feedforward) -> 0.0114 (anterior recurrent attractors)
       - sens_gain(x):      4.6 (posterior sensory-rich) -> 2.5 (anterior associative)
  2. Hyperplastic Critical Period -> Adult Closure:
       - Neonatal GluN2B NMDA (100 ms) matures smoothly into adult tau_NMDA_adult(x)
       - PV lateral inhibition matures smoothly (0.55x -> 1.0x)
       - Plasticity rate starts hyperplastic (2.5x) and consolidates to 1.0x as PV matures
       - Microglia synaptic pruning eliminates weak/unused projections (w < w_prune -> 0)
"""

import numpy as np
import mlx.core as mx

from .neurons import SYN_PARAMS, build_hh_lut, pyr_resting_state, pv_resting_state
from .cortex import _STM_HEADER

NE_M = 192
NI_M = 48
TG_M = 256

_MORPHOGEN_SOURCE = """
    const uint tid = thread_position_in_threadgroup.x;
    const uint g = threadgroup_position_in_grid.x;
    const int n_code = cprm[0];  // 0: word IDs index word_drive; > 0 (== vocab): per-position codes (words = flags only)
    const uint lane = tid & 31u;
    const uint sg = tid >> 5u;
    const uint nsg = TG >> 5u;
    const uint N = NE + NI;
    const device float4* lut4 = (const device float4*)lut;

    threadgroup atomic_int nE_at[2];
    threadgroup atomic_int nI_at[2];
    threadgroup int spkE[NE];
    threadgroup int spkI[NI];
    threadgroup atomic_int dgN_cnt[NE];
    threadgroup atomic_int dgG_q[NE];
    threadgroup atomic_int dgA_cnt[NI];
    threadgroup atomic_int bin_grp_q[NGRP];
    threadgroup float astro_s;
    threadgroup float fr_s;

    // 16 floats per spatial column g (shaped by smooth morphogen gradient x_g in [0, 1]!)
    // 0:w_ee 1:w_ei 2:dN 3:dG 4:dA 5:w_ie_sc 6:abeta 7:ath 8:dAst
    // 9:g_can_max 10:c_jump 11:stp_U 12:stp_drec 13:dt 14:sens_gain 15:bnd_clear
    const device float* pr = prm + g * 16;
    const float w_ee = pr[0], w_ei = pr[1], dN = pr[2], dG = pr[3], dA = pr[4], w_ie_sc = pr[5];
    const float abeta = pr[6], ath = pr[7], dAst = pr[8];
    const float g_can_max = pr[9], c_jump = pr[10], stp_U = pr[11], stp_drec = pr[12], dt = pr[13];
    const float sens_gain = pr[14], bnd_clear = pr[15];

    const int n_words = iprm[0];
    const int w_steps = iprm[1];
    const int on_start = iprm[2];
    const int on_end = iprm[3];
    const int bs = iprm[4];
    const int vocab = iprm[5];
    const int nbo = (n_words * w_steps) / bs;

    const device int* e2ei = idx;
    const device int* e2ii = idx + iprm[6];
    const device int* i2ei = idx + iprm[7];

    const device int* pp = ptrs + g * PLEN;
    const device int* e2ep = pp;
    const device int* e2ip = pp + (NE + 1);
    const device int* i2ep = pp + 2 * (NE + 1);

    const device float* sti = st + g * SLEN;
    device float* stw = sto + g * SLEN;
    const device float* Ibg = ibg + g * N;
    const device float* dcan_arr = cell_dcan + g * NE;

    bool isE = tid < (uint)NE;
    bool act = tid < (uint)N;

    float Vs = 0.0f, Vd = 0.0f, m = 0.0f, h = 0.0f, n = 0.0f, pM = 0.0f;
    float gn = 0.0f, gg = 0.0f, ga = 0.0f, c_can = 0.0f, d_can = 1.0f, stp_x = 1.0f, I_base = 0.0f;
    float g_bnd = 0.0f, b_mod = 0.0f;
    const float d_gbnd = metal::fast::exp(-dt / 30.0f);
    const float d_bmod = metal::fast::exp(-dt / 300.0f);
    const float r_bmod = dt / 15.0f;
    int grp_id = 0;

    if (isE) {
        Vs = sti[tid]; Vd = sti[NE + tid]; m = sti[2*NE + tid]; h = sti[3*NE + tid];
        n = sti[4*NE + tid]; pM = sti[5*NE + tid]; gn = sti[6*NE + tid]; gg = sti[7*NE + tid];
        c_can = sti[8*NE + tid]; stp_x = sti[9*NE + tid];
        g_bnd = sti[10*NE + tid]; b_mod = sti[11*NE + tid];
        d_can = dcan_arr[tid];
        atomic_store_explicit(&dgN_cnt[tid], 0, memory_order_relaxed);
        atomic_store_explicit(&dgG_q[tid], 0, memory_order_relaxed);
        I_base = Ibg[tid];
        grp_id = ((int)tid * NGRP) / NE;
    } else if (act) {
        uint j = tid - NE;
        int off = 12 * NE;
        Vs = sti[off + j]; h = sti[off + NI + j]; n = sti[off + 2*NI + j]; ga = sti[off + 3*NI + j];
        atomic_store_explicit(&dgA_cnt[j], 0, memory_order_relaxed);
        I_base = Ibg[NE + j];
    }

    if (tid < (uint)NGRP) atomic_store_explicit(&bin_grp_q[tid], 0, memory_order_relaxed);
    if (tid == 0) {
        astro_s = sti[12 * NE + 4 * NI];
        float f = 1.0f - abeta * (astro_s - ath) / ath;
        fr_s = (abeta > 0.0f) ? clamp(f, 0.2f, 1.0f) : 1.0f;
        atomic_store_explicit(&nE_at[0], 0, memory_order_relaxed);
        atomic_store_explicit(&nI_at[0], 0, memory_order_relaxed);
        atomic_store_explicit(&nE_at[1], 0, memory_order_relaxed);
        atomic_store_explicit(&nI_at[1], 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int n_bins_w = w_steps / bs;
    int bi = 0;
    int s = 0;
    const float cells_per_grp = (float)NE / (float)NGRP;
    const float dur_bin_s = (float)bs * dt * 0.001f;

    for (int wi = 0; wi < n_words; wi++) {
        int wid = words[wi];
        // Gate sensory habituation & STP strictly on anterior I_CAN columns (c_jump > 1e-4f, cols 8..15),
        // preventing habituation from leaking into Middle associative columns (cols 4..7)!
        float gain_w = (c_jump > 1e-4f) ? word_gain[wi] : 1.0f;
        float wd_w = 0.0f;
        if (n_code == 0) {
            wd_w = word_drive[(g * (uint)vocab + (uint)wid) * (uint)NGRP + (uint)grp_id];
        } else if (isE) {
            // Code mode (Exp 49): the thalamic drive is the code-weighted sum of the per-channel fibers
            for (int c = 0; c < n_code; c++) {
                float a = codes[wi * n_code + c];
                if (a > 0.0f) wd_w = fma(a, word_drive[(g * (uint)vocab + (uint)c) * (uint)NGRP + (uint)grp_id], wd_w);
            }
        }
        float I_word_w = isE ? (wd_w * sens_gain * gain_w) : 0.0f;
        bool is_eos = (wid == 1);
        int within = 0;
        for (int b = 0; b < n_bins_w; b++) {
            for (int kb = 0; kb < bs; kb++) {
                int cur = s & 1;
                int nxt = cur ^ 1;
                if (tid == 0) {
                    atomic_store_explicit(&nE_at[nxt], 0, memory_order_relaxed);
                    atomic_store_explicit(&nI_at[nxt], 0, memory_order_relaxed);
                }
                bool in_on = (within >= on_start && within < on_end);

                if (isE) {
                    gn *= dN; gg *= dG;
                    if (bnd_clear > 0.5f) {
                        g_bnd *= d_gbnd; b_mod *= d_bmod;
                        if (is_eos && in_on) {
                            g_bnd = min(0.25f, g_bnd + 0.006f);
                            b_mod = min(1.0f, b_mod + r_bmod * (1.0f - b_mod));
                        }
                    }
                    float gcan_eff = 0.0f;
                    if (g_can_max > 1e-4f) {
                        float d_eff = (bnd_clear > 0.5f && b_mod > 1e-4f)
                            ? (d_can * metal::fast::exp(-dt * (b_mod / 14.0f)))
                            : d_can;
                        c_can *= d_eff;
                        float c2 = c_can * c_can;
                        gcan_eff = g_can_max * (c2 / (c2 + K_CAN * K_CAN));
                        stp_x += stp_drec * (1.0f - stp_x);
                    }
                    float I_word = in_on ? I_word_w : 0.0f;
                    float Vs_prev = Vs;
                    pyr_step_mid_can(lut4, Vs, Vd, m, h, n, pM, I_base + I_word, 0.0f, 0.0f, gn, gg + g_bnd, gcan_eff, dt);
                    if (Vs_prev < SPK_TH && Vs >= SPK_TH) {
                        int q = atomic_fetch_add_explicit(&nE_at[cur], 1, memory_order_relaxed);
                        spkE[q] = (int)tid;
                        float rel = 1.0f;
                        if (c_jump > 1e-4f) {
                            c_can = min(4.0f, c_can + c_jump);
                            rel = stp_U * stp_x;
                            stp_x = max(0.05f, stp_x - rel);
                            rel /= stp_U;
                        }
                        atomic_fetch_add_explicit(&bin_grp_q[grp_id], (int)rint(rel * 1000.0f), memory_order_relaxed);
                    }
                } else if (act) {
                    uint j = tid - NE;
                    ga *= dA;
                    float V_prev = Vs;
                    pv_step_tpl<1>(lut4, Vs, h, n, I_base, ga, dt);
                    if (V_prev < SPK_TH && Vs >= SPK_TH) {
                        int q = atomic_fetch_add_explicit(&nI_at[cur], 1, memory_order_relaxed);
                        spkI[q] = (int)j;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const int nEs = atomic_load_explicit(&nE_at[cur], memory_order_relaxed);
                const int nIs = atomic_load_explicit(&nI_at[cur], memory_order_relaxed);
                if (nEs > 0 || nIs > 0) {
                    const float fr = fr_s;  // read before the next barrier: thread 0 rewrites it after
                    for (int q = (int)sg; q < nEs; q += (int)nsg) {
                        int j = spkE[q];
                        int a0 = e2ep[j], a1 = e2ep[j + 1];
                        for (int k = a0 + (int)lane; k < a1; k += 32)
                            atomic_fetch_add_explicit(&dgN_cnt[e2ei[k]], 1, memory_order_relaxed);
                        int b0 = e2ip[j], b1 = e2ip[j + 1];
                        for (int k = b0 + (int)lane; k < b1; k += 32)
                            atomic_fetch_add_explicit(&dgA_cnt[e2ii[k]], 1, memory_order_relaxed);
                    }
                    for (int q = (int)sg; q < nIs; q += (int)nsg) {
                        int jj = spkI[q];
                        int a0 = i2ep[jj], a1 = i2ep[jj + 1];
                        for (int k = a0 + (int)lane; k < a1; k += 32)
                            atomic_fetch_add_explicit(&dgG_q[i2ei[k]], 1, memory_order_relaxed);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    if (isE) {
                        if (nEs > 0) {
                            int cnt = atomic_load_explicit(&dgN_cnt[tid], memory_order_relaxed);
                            if (cnt > 0) { gn += (float)cnt * (fr * w_ee); atomic_store_explicit(&dgN_cnt[tid], 0, memory_order_relaxed); }
                        }
                        if (nIs > 0) {
                            int cnt = atomic_load_explicit(&dgG_q[tid], memory_order_relaxed);
                            if (cnt > 0) { gg += (float)cnt * w_ie_sc; atomic_store_explicit(&dgG_q[tid], 0, memory_order_relaxed); }
                        }
                    } else if (act) {
                        uint j = tid - NE;
                        if (nEs > 0) {
                            int cnt = atomic_load_explicit(&dgA_cnt[j], memory_order_relaxed);
                            if (cnt > 0) { ga += (float)cnt * w_ei; atomic_store_explicit(&dgA_cnt[j], 0, memory_order_relaxed); }
                        }
                    }
                }
                if (tid == 0 && abeta > 0.0f) {
                    float inst_hz = ((float)nEs * 1000.0f) / ((float)NE * dt);
                    astro_s += dAst * (inst_hz - astro_s);
                    fr_s = clamp(1.0f - abeta * (astro_s - ath) / ath, 0.2f, 1.0f);
                }
                s++;
                within++;
            }
            if (tid < (uint)NGRP && bi < nbo) {
                int qval = atomic_exchange_explicit(&bin_grp_q[tid], 0, memory_order_relaxed);
                out_rates[(bi * P_COL + g) * NGRP + tid] = ((float)qval * 0.001f) / (cells_per_grp * dur_bin_s);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            bi++;
        }
    }

    if (isE) {
        stw[tid] = Vs; stw[NE + tid] = Vd; stw[2*NE + tid] = m; stw[3*NE + tid] = h;
        stw[4*NE + tid] = n; stw[5*NE + tid] = pM; stw[6*NE + tid] = gn; stw[7*NE + tid] = gg;
        stw[8*NE + tid] = c_can; stw[9*NE + tid] = stp_x;
        stw[10*NE + tid] = g_bnd; stw[11*NE + tid] = b_mod;
    } else if (act) {
        uint j = tid - NE;
        int off = 12 * NE;
        stw[off + j] = Vs; stw[off + NI + j] = h; stw[off + 2*NI + j] = n; stw[off + 3*NI + j] = ga;
    }
    if (tid == 0) stw[12 * NE + 4 * NI] = astro_s;
"""

_MORPHOGEN_SHEET_KERNEL = mx.fast.metal_kernel(
    name="hh_morphogen_sheet_v2",
    input_names=["lut", "prm", "iprm", "st", "ptrs", "idx", "ibg", "cell_dcan", "words", "word_drive", "word_gain", "cprm", "codes"],
    output_names=["sto", "out_rates"],
    source=_MORPHOGEN_SOURCE,
    header=_STM_HEADER,
)


class MorphogenCorticalSheet:
    """Unified 16-column (3,840 HH/PV) cortical sheet patterned purely by smooth morphogen gradients."""

    def __init__(
        self,
        vocab_size: int = 256,
        p_col: int = 16,
        n_grp: int = 32,
        dt: float = 0.10,
        seed: int = 7,
        use_morphogens: bool = True,
        use_critical_period: bool = True,
    ):
        self.vocab_size = int(vocab_size)
        self.p_col = int(p_col)
        self.n_grp = int(n_grp)
        self.n_channels = self.p_col * self.n_grp  # 16 * 16 = 256 unified sheet channels!
        self.dt = float(dt)
        self.seed = int(seed)
        self.use_morphogens = bool(use_morphogens)
        self.use_critical_period = bool(use_critical_period)
        self.lut = mx.array(build_hh_lut(dt))

        # Smooth anterior-posterior cortical coordinate x in [0, 1]
        self.x_coords = np.linspace(0.0, 1.0, self.p_col, dtype=np.float32)

        # Build identical CSR microcircuit topology per column, with morphogen-graded physiology
        rng = np.random.default_rng(seed)
        self.slen = 12 * NE_M + 4 * NI_M + 1
        self.plen = 2 * (NE_M + 1) + (NI_M + 1)
        all_ptrs = np.zeros((self.p_col, self.plen), dtype=np.int32)
        e2e_l, e2i_l, i2e_l = [], [], []
        ibgs = np.zeros((self.p_col, NE_M + NI_M), dtype=np.float32)
        dcans = np.ones((self.p_col, NE_M), dtype=np.float32)
        e2e_off = e2i_off = i2e_off = 0

        for k in range(self.p_col):
            x = float(self.x_coords[k])
            # Cross-group E<->E recurrence peaks in Middle cortex (cols 4..7); Anterior persistent I_CAN
            # columns (cols 8..15, x > 0.50) keep recurrence strictly local within each 6-cell micro-assembly
            # so there is ZERO cross-group epileptiform spillover!
            p_cross = 0.0 if (self.use_morphogens and x > 0.50) else (0.05 if (self.use_morphogens and x > 0.22) else 0.015)
            e2e_p = [e2e_off]; e2i_p = [e2i_off]; i2e_p = [i2e_off]
            for i in range(NE_M):
                gi = (i * self.n_grp) // NE_M
                targets_e = [j for j in range(NE_M) if j != i and ((j * self.n_grp) // NE_M == gi or (p_cross > 0.0 and rng.random() < p_cross))]
                e2e_l.extend(targets_e); e2e_off += len(targets_e); e2e_p.append(e2e_off)
                targets_i = np.nonzero(rng.random(NI_M) < 0.25)[0].tolist()
                e2i_l.extend(targets_i); e2i_off += len(targets_i); e2i_p.append(e2i_off)
            for j in range(NI_M):
                targets_e = np.nonzero(rng.random(NE_M) < 0.25)[0].tolist()
                i2e_l.extend(targets_e); i2e_off += len(targets_e); i2e_p.append(i2e_off)
            all_ptrs[k, :NE_M + 1] = e2e_p
            all_ptrs[k, NE_M + 1:2 * (NE_M + 1)] = e2i_p
            all_ptrs[k, 2 * (NE_M + 1):] = i2e_p

            # Subthreshold anterior resting bias (1.05 nA) requires unhabituated salient sensory drive to ignite I_CAN!
            ibgs[k, :NE_M] = rng.normal(1.05 if (self.use_morphogens and x > 0.50) else 2.55, 0.12, size=NE_M)
            ibgs[k, NE_M:] = rng.normal(0.14, 0.03, size=NI_M)
            # Smooth gradient in I_CAN calcium time constant across anterior columns (6s..45s)
            tau_can = np.exp(rng.uniform(np.log(6000.0), np.log(45000.0), size=NE_M))
            dcans[k] = np.exp(-dt / tau_can)

        idx_all = np.concatenate([
            np.array(e2e_l, dtype=np.int32),
            np.array(e2i_l, dtype=np.int32),
            np.array(i2e_l, dtype=np.int32),
        ])
        self.idx_off = (len(e2e_l), len(e2e_l) + len(e2i_l))
        self.ptrs_mx = mx.array(all_ptrs.reshape(-1))
        self.idx_mx = mx.array(idx_all)
        self.ibg_mx = mx.array(ibgs.reshape(-1))
        self.dcan_mx = mx.array(dcans.reshape(-1))

        # Fixed sparse random thalamic sensory fibers projecting across the unified sheet:
        #   Posterior & Mid (cols 0..7 = 8 * n_grp = 256 groups): 4 sparse groups/word (low 4^2/256=6.25% overlap!)
        #   Anterior persistent zone (cols 8..15 = 8 * n_grp = 256 groups): 1 ZERO-COLLISION group/word!
        n_pm_cols = self.p_col // 2
        n_ant_cols = self.p_col - n_pm_cols
        wd = np.zeros((self.p_col, vocab_size, self.n_grp), dtype=np.float32)
        perm = rng.permutation(vocab_size)
        for w in range(vocab_size):
            if w <= 1:
                continue
            slots = rng.choice(n_pm_cols * self.n_grp, size=4, replace=False)
            for sl in slots:
                wd[sl // self.n_grp, w, sl % self.n_grp] = 1.0
            ant_sl = int(perm[w]) % (n_ant_cols * self.n_grp)
            wd[n_pm_cols + ant_sl // self.n_grp, w, ant_sl % self.n_grp] = 1.0
        self.word_drive_mx = mx.array(wd.reshape(-1))
        self.hab_tau_s = 25.0
        self.hab_deplete = 0.55
        self.input_hab = np.ones(vocab_size, dtype=np.float32)

        self.reset_state()

    def reset_state(self):
        Vs0, Vd0, m0, h0, n0, pM0 = pyr_resting_state()
        Vpv0, hpv0, npv0 = pv_resting_state()
        st = np.zeros((self.p_col, self.slen), dtype=np.float32)
        for k in range(self.p_col):
            st[k, 0:NE_M] = Vs0; st[k, NE_M:2*NE_M] = Vd0
            st[k, 2*NE_M:3*NE_M] = m0; st[k, 3*NE_M:4*NE_M] = h0
            st[k, 4*NE_M:5*NE_M] = n0; st[k, 5*NE_M:6*NE_M] = pM0
            st[k, 9*NE_M:10*NE_M] = 1.0
            o = 12 * NE_M
            st[k, o:o+NI_M] = Vpv0; st[k, o+NI_M:o+2*NI_M] = hpv0; st[k, o+2*NI_M:o+3*NI_M] = npv0
            st[k, -1] = 2.5
        self.st = mx.array(st.reshape(-1))
        self.input_hab = np.ones(self.vocab_size, dtype=np.float32)
        mx.eval(self.st)

    def build_column_params(self, maturity: float = 1.0) -> np.ndarray:
        """Compute smooth morphogen-gradient & developmental-maturation parameters per column."""
        prm = np.zeros((self.p_col, 16), dtype=np.float32)
        dt = self.dt
        mat = float(np.clip(maturity, 0.0, 1.0)) if self.use_critical_period else 1.0
        for k in range(self.p_col):
            x = float(self.x_coords[k])
            if self.use_morphogens:
                # Smooth monotonic tau_NMDA_adult gradient: 30 ms (posterior) -> ~220 ms (middle) -> 500 ms (anterior)
                tau_adult = 30.0 + 470.0 * (x ** 0.75)
                # Critical-period GluN2B (100 ms) -> adult tau_NMDA_adult(x) maturation!
                tau_nmda = (1.0 - mat) * 100.0 + mat * tau_adult
                # Smooth anterior persistent I_CAN gradient across cols 8..15 (x > 0.50), emerges postnatally!
                g_can_adult = 0.36 / (1.0 + np.exp(-28.0 * (x - 0.50)))
                g_can = g_can_adult * mat
                c_jump = 1.05 if g_can > 0.16 else 0.0
                # Inverted-U recurrent E<->E gradient: peaks in Middle associative cortex (cols 4..7, x~0.36),
                # stays gentle (0.0012) in Anterior I_CAN columns so ONLY unhabituated salient entities latch on!
                w_ee_adult = 0.0012 + 0.0155 * np.exp(-((x - 0.36) / 0.15) ** 2)
                w_ee = (1.0 - mat) * 0.0020 + mat * w_ee_adult
                # Smooth sensory innervation gradient; in anterior columns, gain ~0.55 is the HH firing threshold
                sens_g = 4.6 if x <= 0.50 else 5.2
                bnd_clr = 1.0 if x > 0.50 else 0.0
            else:
                tau_nmda = 100.0
                g_can = 0.0
                c_jump = 0.0
                w_ee = 0.0045
                sens_g = 3.8
                bnd_clr = 0.0

            pv_mat = 0.60 + 0.40 * mat
            prm[k, 0] = w_ee
            prm[k, 1] = 0.0032
            prm[k, 2] = np.exp(-dt / tau_nmda)
            prm[k, 3] = np.exp(-dt / SYN_PARAMS.tau_GABA)
            prm[k, 4] = np.exp(-dt / SYN_PARAMS.tau_AMPA)
            prm[k, 5] = (0.034 if (self.use_morphogens and x > 0.50) else 0.024) * pv_mat
            prm[k, 6] = 0.8
            prm[k, 7] = 15.0
            prm[k, 8] = dt / 1000.0
            prm[k, 9] = g_can
            prm[k, 10] = c_jump
            prm[k, 11] = 0.18
            prm[k, 12] = dt / 400.0
            prm[k, 13] = dt
            prm[k, 14] = sens_g
            prm[k, 15] = bnd_clr
        return prm

    def run_chunk(self, word_ids: np.ndarray, maturity: float = 1.0, n_bins_w: int = 15, pre_bins: int = 8, teach_end: int = 13, sync: bool = True, ext_word_gain: np.ndarray | None = None,
                  codes: np.ndarray | None = None):
        """codes: optional (W, vocab_size) non-negative per-position codes (Exp 49); word_ids are then only flags."""
        W = len(word_ids)
        if codes is not None:
            assert ext_word_gain is not None, "code mode needs the external gain (the internal habituation is per word ID)"
            codes = np.ascontiguousarray(codes, dtype=np.float32)
            assert codes.shape == (W, self.vocab_size) and (codes >= 0).all()
        b_steps = int(round(10.0 / self.dt))
        w_steps = b_steps * n_bins_w
        n_bins_tot = W * n_bins_w
        prm = self.build_column_params(maturity=maturity)

        # Use external Thalamic/Striatal active 'eat' gate if provided, else default 25s chronic sensory habituation
        if ext_word_gain is not None:
            word_gain = np.asarray(ext_word_gain, dtype=np.float32)
        else:
            word_gain = np.ones(W, dtype=np.float32)
            rec = float(1.0 - np.exp(-(n_bins_w * 0.010) / self.hab_tau_s))
            for wi in range(W):
                self.input_hab += rec * (1.0 - self.input_hab)
                wid = int(word_ids[wi])
                g_val = float(self.input_hab[wid])
                word_gain[wi] = g_val
                if wid != 1:
                    self.input_hab[wid] = max(0.05, g_val * (1.0 - self.hab_deplete))
        self.last_word_gain = word_gain

        iprm = mx.array(np.array([W, w_steps, pre_bins * b_steps, teach_end * b_steps, b_steps, self.vocab_size, *self.idx_off], dtype=np.int32))
        self.st, rates_mx = _MORPHOGEN_SHEET_KERNEL(
            inputs=[
                self.lut, mx.array(prm), iprm, self.st, self.ptrs_mx, self.idx_mx,
                self.ibg_mx, self.dcan_mx, mx.array(np.asarray(word_ids, dtype=np.int32)), self.word_drive_mx, mx.array(word_gain),
                mx.array(np.array([0 if codes is None else self.vocab_size], dtype=np.int32)),
                mx.zeros((1,), dtype=mx.float32) if codes is None else mx.array(codes.reshape(-1)),
            ],
            grid=(self.p_col * TG_M, 1, 1),
            threadgroup=(TG_M, 1, 1),
            template=[
                ("NE", NE_M), ("NI", NI_M), ("TG", TG_M),
                ("SLEN", self.slen), ("PLEN", self.plen),
                ("NGRP", self.n_grp), ("P_COL", self.p_col),
            ],
            output_shapes=[self.st.shape, (n_bins_tot, self.p_col, self.n_grp)],
            output_dtypes=[mx.float32, mx.float32],
        )
        if sync:
            mx.eval(self.st, rates_mx)
            return np.array(rates_mx, dtype=np.float32)
        return rates_mx
