"""Experiment 28h: Cortical L5 Subpopulation Diversity (L5b Linear PT + L5a Mid-Gain IT + L5s High-R_in Sentinel IT).

Biophysical Motivation (Harris & Shepherd 2015, Nature Neuroscience; Buzsaki & Mizuseki 2014):
  Exp 28f (K4) & Exp 28g (U4) proved on our frozen Law-1 checkpoint (`results/exp28_law1_core_80k.npz`, Raw Drive = 30.66):
    - High-gain L5s cells (K4) solve the silent tail (Z0=10.99%; [0.005..0.015] Z0=3.0%) but shunt P >= 0.15 (0.70 -> 0.27).
    - Low-gain unshunted L5b cells (U4) nail the top end (P_HH([0.40..1.0]) = 0.620 vs 0.696!) with zero saturation,
      but stay silent on P < 0.05.

Real mammalian L5 neocortex solves this 3-decade dynamic range naturally by combining distinct pyramidal cell types
within the SAME cortical column (same weights W_5area, same dt=0.10 ms HH ODEs, pure integer spike counts, ZERO softmax!):
  - L5b Thick-Tufted PT cells (low R_in, unshunted linear high-range: P in [0.05 .. 1.00])
  - L5a Intratelencephalic IT cells (medium R_in, mid-range: P in [0.01 .. 0.25])
  - L5s High-R_in Sentinel IT cells (high R_in, tail-range: P in [0.001 .. 0.03])

Since the 64 minicolumns in L5 are independent Metal threadgroups (16 disjoint cells/word across blocks m=0..15),
we collect exact real `dt = 0.10 ms` HH spike arrays for 4 physiological cell types (4 passes = ~3 min total),
assemble exact integer-cell cortical columns (`n_b + n_a + n_s = 16` cells/word, zero post-hoc reweighting!),
and evaluate exact Zero-Softmax Linear-Rate PPL + 8-bin calibration + 95% paired story bootstrap CIs vs MKN-2 & MKN-3!
"""
import json
import time
import numpy as np
import mlx.core as mx

from hh_cortex_lm.benchmark import (
    load_fair_splits,
    ModifiedKneserNeyLM,
    evaluate_predictions,
    rate_scores_to_linear_probs,
    paired_story_bootstrap,
    strip_private,
)
from hh_cortex_lm.laminar_morphogen_cortex import L4MorphogenGranularSheet
from hh_cortex_lm.cortex_5area import (
    FiveAreaHHCortex, _LTM11_SPARSE_KERNEL, NE_MC, NI_MC, NI_DEND, TG_MC, MAX_ACT_BIN, MAX_ELIG_W,
)
from hh_cortex_lm.neurons import SYN_PARAMS
from experiments.exp04_code_sparsity_graded import decode_reverse_cosine
from experiments.exp08_disjoint_calibrated_hh import build_disjoint_minicolumn_code

CKPT_PATH = "results/exp28_law1_core_80k.npz"


def main():
    sp = load_fair_splits(80000, 10000, 20000, vocab_size=256)
    tr_ids, va_ids = sp["train_ids"], sp["val_ids"]
    va_sid, vocab, w2i, eos_id = sp["val_story_ids"], sp["vocab"], sp["w2i"], sp["eos_id"]

    print("=" * 155)
    print("EXP 28h: BIOLOGICAL L5 SUBPOPULATION DIVERSITY (L5b PT + L5a IT + L5s SENTINEL) ON LAW-1 CORE (Raw = 30.66)")
    print("=" * 155)
    mkn2 = ModifiedKneserNeyLM(256, eos_id, order=2); mkn2.fit(tr_ids)
    mkn3 = ModifiedKneserNeyLM(256, eos_id, order=3); mkn3.fit(tr_ids)
    r_m2 = evaluate_predictions(mkn2.score_split(va_ids, False), va_ids, va_sid, vocab, w2i)
    r_m3 = evaluate_predictions(mkn3.score_split(va_ids, False), va_ids, va_sid, vocab, w2i)
    print(f"  MKN-2: T1={r_m2['top1']:5.2f}% T5={r_m2['top5']:5.2f}% PPL={r_m2['ppl']:5.2f} | MKN-3: T1={r_m3['top1']:5.2f}% T5={r_m3['top5']:5.2f}% PPL={r_m3['ppl']:5.2f}\n")

    seed = 7
    p_post, p_ant = 96, 64
    l4 = L4MorphogenGranularSheet(p_post=p_post, p_ant=p_ant, dt=0.10, seed=seed + 101, use_l4_morphogens=True, crit_words=10000)
    l5 = FiveAreaHHCortex(
        vocab_size=256, p_ltm=64, dt=0.10, seed=seed,
        use_stm=False, use_conj_tri=True, use_conj_4g=True, use_semantic=False,
        allow_unk_conj=True, allow_bos=True, use_item256=True, boundary_circuit=True,
        p_tri_mc=p_post, p_4g_mc=p_ant, structural_conj=True, w_nascent_tri=1.00, w_nascent_4g=0.50,
        extra_stm_ch=0, n_branches=10,
    )
    C, mc_ibg_base = build_disjoint_minicolumn_code(256, p_ltm=64, hetero_span=0.85, seed=seed)
    l5.word_ltm_codes = C
    l5.reset_state(reset_weights=True)
    ch_bos, ch_uni = l5.ch_bank_0 + 0, l5.ch_bank_0 + 1
    l5.ch2br[ch_bos] = 8; l5.ch2br[ch_uni] = 8

    z = np.load(CKPT_PATH)
    l5.W_5area = mx.array(z["W_5area"])
    l5.fam_f = z["fam_f"].copy(); l5.fam_t = z["fam_t"].copy()
    l5.consol_c = z["consol_c"].copy(); l5.consol_t = z["consol_t"].copy()
    l5.word_clock = int(z["word_clock"])
    l4.spine_src = z["spine_src"].copy(); l4.spine_w = z["spine_w"].copy()
    l4.stab_tr = z["stab_tr"].copy(); l4.alloc_has_unk = z["alloc_has_unk"].copy()
    l4.spine_src_mx = mx.array(l4.spine_src.reshape(-1))
    l4.spine_w_mx = mx.array(l4.spine_w.reshape(-1))
    W_zero = mx.zeros_like(l5.W_5area)
    mx.eval(l5.W_5area, l4.spine_src_mx, l4.spine_w_mx, W_zero)

    W_np = np.array(z["W_5area"], dtype=np.float32).reshape(l5.p_ltm, l5.n_pre_5, NE_MC).transpose(1, 0, 2).reshape(l5.n_pre_5, -1)
    c_l1 = np.maximum(C.sum(axis=1, keepdims=True), 1e-6)
    W_ch_word = (W_np @ C.T) / c_l1.T

    def find_rheo(gsc: float, ou: float) -> float:
        i_est = 9.8 + (gsc - 1.0) * 11.0
        i_grid = np.linspace(i_est - 6.0, i_est + 10.0, NE_MC, dtype=np.float32)
        ibg = np.zeros((l5.p_ltm, NE_MC + NI_MC), dtype=np.float32)
        ibg[0, :NE_MC] = i_grid - i_est
        l5.mc_ibg = mx.array(ibg.reshape(-1))
        l5.reset_state(reset_weights=False, preserve_i_exc=False)
        W_s = 12; n_bins_w = 15; b_steps = 100; pre_start = 2; pre_bins = 8; teach_end = 13
        raw_pre = np.zeros((W_s * n_bins_w, l5.n_pre_5), dtype=np.float32)
        packed = l5._pack_sparse_active(raw_pre, W_s, n_bins_w, pre_start, pre_bins, False, 0.0, 0.004, 300.0, 0.0, False, 600.0, 0.18, 0.25, 0.35)
        bin_cnt, bin_ch, bin_br, bin_val, bin_di_drv, w_cnt, w_ch, w_br, w_val, w_eta, w_mat = packed
        dt = 0.10
        fprm = np.array([
            dt, np.exp(-dt / SYN_PARAMS.tau_AMPA), np.exp(-dt / 30.0), np.exp(-dt / SYN_PARAMS.tau_GABA),
            0.0, 0.0, i_est, 0.14, 13.8, 0.52, 1.60, 1.00, 0.30, 0.30, 0.0, 50.0, dt / 1000.0,
            6.0, 0.02, 0.0, 0.0, 0.0, 0.0, -16.5, 6.5, -34.0, 2.5,
            0.074 * gsc, 0.092 * gsc, 0.068 * gsc, 0.72, 0.045, 0.28, ou, 1.0, 0.06, 0.15,
            0.0, 0.0, np.exp(-dt / 15.0), 0.75, 1.35, 0.0, 0.022, 0.115, 0.0, 0.0, 0.075, 0.068 * gsc, 0.006, 1.15, 0.65,
        ], dtype=np.float32)
        iprm = mx.array(np.array([W_s, b_steps, n_bins_w, pre_bins, teach_end, 7, pre_start, 5, -1], dtype=np.int32))
        out = _LTM11_SPARSE_KERNEL(
            inputs=[l5.lut, iprm, mx.array(fprm), l5.mc_st_5, W_zero, mx.zeros((1,), dtype=mx.float32), l5.mc_ibg, l5.di_prm_het, mx.zeros((W_s, l5.n_ltm_e), dtype=mx.float32),
                    mx.array(bin_cnt), mx.array(bin_ch.reshape(-1)), mx.array(bin_br.reshape(-1)), mx.array(bin_val.reshape(-1)), mx.array(bin_di_drv),
                    mx.array(w_cnt), mx.array(w_ch.reshape(-1)), mx.array(w_br.reshape(-1)), mx.array(w_val.reshape(-1)), mx.array(w_eta.reshape(-1)), mx.array(w_mat.reshape(-1))],
            grid=(l5.p_ltm * TG_MC, 1, 1), threadgroup=(TG_MC, 1, 1),
            template=[("NE_MC", NE_MC), ("NI_MC", NI_MC), ("NI_DEND", NI_DEND), ("TG_MC", TG_MC),
                      ("P_LTM", l5.p_ltm), ("NPRE", l5.n_pre_5), ("MAX_ACT", MAX_ACT_BIN), ("MAX_ELIG", MAX_ELIG_W), ("LEARN", 0)],
            output_shapes=[l5.mc_st_5.shape, (1,), (1,), (W_s, l5.n_ltm_e), (W_s, l5.n_ltm_e), (W_s, l5.n_ltm_e)],
            output_dtypes=[mx.float32] * 6,
        )
        ps = np.array(out[3], dtype=np.float32)[2:, :NE_MC].mean(axis=0)
        above = np.where(ps > 0.02)[0]
        return float(i_grid[max(0, int(above[0]) - 1)]) if len(above) > 0 else float(i_grid[-1])

    def run_cell_type(tag: str, gsc: float, i_off_lo: float, i_off_hi: float, ou: float, ag: float, ng: float, pv: float, wk_a: float, wk_n: float, uni_amp: float = 3.0, collect_raw: bool = False):
        ir = find_rheo(gsc, ou)
        ladder = np.linspace(ir + i_off_lo, ir + i_off_hi, 16)
        I_mean = float(ladder.mean())
        ibg = mc_ibg_base.copy().reshape(l5.p_ltm, NE_MC + NI_MC)
        for m in range(16):
            ibg[4 * m : 4 * m + 4, :NE_MC] = float(ladder[m]) - I_mean
        l5.mc_ibg = mx.array(ibg.reshape(-1))
        l4.reset_state(reset_alloc=False)
        l5.reset_state(reset_weights=False, preserve_i_exc=False)

        t0 = time.perf_counter()
        all_ps, all_drv = [], []
        dt = 0.10; n_bins_w = 15; b_steps = 100; pre_start = 2; pre_bins = 8; teach_end = 13
        for i in range(0, len(va_ids), 256):
            word_ids = va_ids[i:i + 256]
            W = len(word_ids); n_bins_tot = W * n_bins_w
            pw1 = np.empty(W, dtype=np.int32); pw2 = np.empty(W, dtype=np.int32); pw3 = np.empty(W, dtype=np.int32)
            bos_arr = np.zeros(W, dtype=np.float32)
            p1, p2, p3 = l5.prev_word_id, l5.prev2_word_id, l5.prev3_word_id
            bos_tr = l5.bos_trace; bos_dec = float(np.exp(-(n_bins_w * 0.010) / 0.30))
            for wi in range(W):
                pw1[wi] = p1; pw2[wi] = -1 if (p1 == 1) else p2; pw3[wi] = -1 if (p1 == 1 or p2 == 1) else p3
                bos_arr[wi] = bos_tr; wc = int(word_ids[wi])
                p3, p2, p1 = p2, p1, wc; bos_tr = 1.0 if (wc == 1) else (bos_tr * bos_dec)
            l5.prev_word_id, l5.prev2_word_id, l5.prev3_word_id = p1, p2, p3; l5.bos_trace = bos_tr

            l4_mx = l4.run_chunk(pw1, pw2, pw3, do_learn=False, mat_l4=1.0, n_bins_w=n_bins_w, word_clock=l5.word_clock, sync=False)
            mx.eval(l4.st, l4_mx)
            l4_rates = np.array(l4_mx, dtype=np.float32)
            l5.conj_tri.alloc_has_unk[:] = l4.alloc_has_unk[:l4.n_post]
            l5.conj_4g.alloc_has_unk[:]  = l4.alloc_has_unk[l4.n_post:]

            raw_pre = np.zeros((n_bins_tot, l5.n_pre_5), dtype=np.float32)
            dec1 = np.exp(-np.arange(n_bins_w, dtype=np.float32) * 10.0 / 90.0) * 1.8; dec1[6:] = 0.0
            dec2 = np.exp(-np.arange(n_bins_w, dtype=np.float32) * 10.0 / 120.0) * 1.4; dec2[6:] = 0.0
            dec_u = np.full(n_bins_w, uni_amp, dtype=np.float32); dec_u[6:] = 0.0
            for wi in range(W):
                b0 = wi * n_bins_w; p1_i, p2_i = int(pw1[wi]), int(pw2[wi])
                if 0 <= p1_i < 256: raw_pre[b0:b0 + n_bins_w, p1_i] = dec1
                if 0 <= p2_i < 256: raw_pre[b0:b0 + n_bins_w, 256 + p2_i] = dec2
                if bos_arr[wi] > 0.05: raw_pre[b0:b0 + 6, ch_bos] = bos_arr[wi] * 1.4
                raw_pre[b0:b0 + n_bins_w, ch_uni] = dec_u
            raw_pre[:, l5.ch_tri_0:l5.ch_tri_1] = np.clip(l4_rates[:, :l4.n_post] / 60.0, 0.0, 2.0) * 1.9
            raw_pre[:, l5.ch_4g_0:l5.ch_4g_1]   = np.clip(l4_rates[:, l4.n_post:] / 50.0, 0.0, 2.0) * 1.8

            delayed_pre = np.empty_like(raw_pre)
            delayed_pre[:2] = l5.delay_tail_5; delayed_pre[2:] = raw_pre[:-2]; l5.delay_tail_5 = raw_pre[-2:].copy()
            if collect_raw:
                pre_s = delayed_pre.reshape(W, n_bins_w, l5.n_pre_5)[:, pre_start:pre_bins, :].sum(axis=1)
                pre_s[:, ch_uni] /= max(uni_amp, 1e-6)
                all_drv.append(pre_s @ W_ch_word)

            packed = l5._pack_sparse_active(delayed_pre, W, n_bins_w, pre_start, pre_bins, False, 0.0, 0.004, 300.0, 0.0, True, 600.0, 0.18, 0.25, 0.35)
            bin_cnt, bin_ch, bin_br, bin_val, bin_di_drv, w_cnt, w_ch, w_br, w_val, w_eta, w_mat = packed
            fprm = np.array([
                dt, np.exp(-dt / SYN_PARAMS.tau_AMPA), np.exp(-dt / 30.0), np.exp(-dt / SYN_PARAMS.tau_GABA),
                0.0012 * (512.0 / NE_MC) * pv, 0.0080 * (128.0 / NI_MC) * pv,
                I_mean, 0.14, 13.8, 0.52, 1.60, 1.00,
                ag, ng, 0.0, 50.0, dt / 1000.0,
                6.0, 0.02, 0.0, 0.0, 0.0, 0.0, -16.5, 6.5, -34.0, 2.5,
                0.074 * gsc, 0.092 * gsc, 0.068 * gsc, 0.72, 0.045,
                0.28, ou, 1.0, 0.06, 0.15,
                0.055, 0.045, np.exp(-dt / 15.0),
                0.75, 1.35, wk_a, 0.018, 0.115,
                wk_n, 0.0, 0.075, 0.068 * gsc, 0.006, 1.15, 0.65,
            ], dtype=np.float32)
            iprm = mx.array(np.array([W, b_steps, n_bins_w, pre_bins, teach_end, 7, pre_start, 5, -1], dtype=np.int32))
            out = _LTM11_SPARSE_KERNEL(
                inputs=[l5.lut, iprm, mx.array(fprm), l5.mc_st_5, l5.W_5area, mx.zeros((1,), dtype=mx.float32), l5.mc_ibg, l5.di_prm_het, mx.array(C[word_ids]),
                        mx.array(bin_cnt), mx.array(bin_ch.reshape(-1)), mx.array(bin_br.reshape(-1)), mx.array(bin_val.reshape(-1)), mx.array(bin_di_drv),
                        mx.array(w_cnt), mx.array(w_ch.reshape(-1)), mx.array(w_br.reshape(-1)), mx.array(w_val.reshape(-1)), mx.array(w_eta.reshape(-1)), mx.array(w_mat.reshape(-1))],
                grid=(l5.p_ltm * TG_MC, 1, 1), threadgroup=(TG_MC, 1, 1),
                template=[("NE_MC", NE_MC), ("NI_MC", NI_MC), ("NI_DEND", NI_DEND), ("TG_MC", TG_MC),
                          ("P_LTM", l5.p_ltm), ("NPRE", l5.n_pre_5), ("MAX_ACT", MAX_ACT_BIN), ("MAX_ELIG", MAX_ELIG_W), ("LEARN", 0)],
                output_shapes=[l5.mc_st_5.shape, (1,), (1,), (W, l5.n_ltm_e), (W, l5.n_ltm_e), (W, l5.n_ltm_e)],
                output_dtypes=[mx.float32] * 6,
            )
            l5.mc_st_5, _, _, pred_spk, _, _ = out
            mx.eval(l5.mc_st_5, pred_spk)
            all_ps.append(np.array(pred_spk, dtype=np.float32))
        ps_full = np.concatenate(all_ps, axis=0)  # (T, 4096)
        # Decode per-block (16 blocks of 256 cells = 1 cell per word per block!) -> shape (16, T, 256)
        blk_spk = np.zeros((16, len(va_ids), 256), dtype=np.float32)
        for m in range(16):
            c_m = C[:, m * 256 : (m + 1) * 256]  # (256, 256) permutation matrix!
            blk_spk[m] = ps_full[:, m * 256 : (m + 1) * 256] @ c_m.T
        rs_avg = blk_spk.mean(axis=0)
        res = evaluate_predictions(rate_scores_to_linear_probs(rs_avg, eps=0.015), va_ids, va_sid, vocab, w2i, raw_scores=rs_avg)
        print(f"  [Subpop {tag:30s}] Ir={ir:4.1f} sum={rs_avg[:,1:].sum(axis=1).mean():5.1f} | T1={res['top1']:5.2f}% T5={res['top5']:5.2f}% PPL={res['ppl']:5.2f} Z0={res['z0_pct']:5.2f}% ({len(va_ids)/(time.perf_counter()-t0):.0f}w/s)")
        p_raw = rate_scores_to_linear_probs(np.concatenate(all_drv, axis=0), eps=0.001) if collect_raw else None
        return blk_spk, p_raw

    # Collect 4 pure physiological L5 cell types (each 16 independent cells/word on frozen Law-1 W_5area!)
    # 1) L5b_hi: Unshunted thick-tufted PT cells (nails P in [0.15 .. 1.00], zero saturation!)
    b_hi, p_raw = run_cell_type("L5b-PT (gsd3.5 ag.70 NoWk)",  3.5, -14.0, -2.0, 1.0, 0.70, 0.70, 0.15, 0.0, 0.0, 1.5, collect_raw=True)
    # 2) L5b_mid: Unshunted mid-range PT cells (covers P in [0.03 .. 0.40])
    b_mid, _    = run_cell_type("L5b-Mid (gsd2.5 ag1.40 NoWk)", 2.5, -10.0, -0.5, 1.0, 1.40, 1.40, 0.20, 0.0, 0.0, 2.5)
    # 3) L5a_it: Sensitive IT pyramidal cells (covers P in [0.005 .. 0.10])
    a_it, _     = run_cell_type("L5a-IT (gsd1.0 ag2.8 Wk1.5)",  1.0,  -4.0, +0.1, 1.2, 2.80, 3.00, 0.20, 1.5, 2.5, 3.5)
    # 4) L5s_sen: Ultra-sensitive Sentinel IT cells (covers P in [0.0005 .. 0.015] -> kills Z0 cliff!)
    s_sen, _    = run_cell_type("L5s-Sen (gsd1.0 ag5.0 Wk4/7)", 1.0,  -1.5, +0.3, 1.2, 5.00, 6.00, 0.10, 4.0, 7.0, 6.0)

    print("\n  === EXACT DISJOINT 16-CELL CORTICAL COLUMN ALLOCATIONS (n_b_hi + n_b_mid + n_a + n_s = 16 REAL HH CELLS/WORD) ===")
    # Each allocation picks exact disjoint blocks from (b_hi, b_mid, a_it, s_sen) and averages the 16 real HH spike counts!
    allocs = [
        ("16 cells: 10 L5b_hi + 4 L5a + 2 L5s",         10, 0, 4, 2),
        ("16 cells: 12 L5b_hi + 2 L5a + 2 L5s",         12, 0, 2, 2),
        ("16 cells: 13 L5b_hi + 2 L5a + 1 L5s",         13, 0, 2, 1),
        ("16 cells: 11 L5b_hi + 3 L5b_mid + 1 L5a + 1s",11, 3, 1, 1),
        ("16 cells:  9 L5b_hi + 4 L5b_mid + 2 L5a + 1s", 9, 4, 2, 1),
        ("16 cells:  8 L5b_hi + 5 L5b_mid + 2 L5a + 1s", 8, 5, 2, 1),
        ("16 cells: 10 L5b_hi + 4 L5b_mid + 1 L5a + 1s",10, 4, 1, 1),
        ("16 cells: 12 L5b_hi + 3 L5b_mid + 0 L5a + 1s",12, 3, 0, 1),
        ("16 cells: 14 L5b_hi + 0 L5b_mid + 1 L5a + 1s",14, 0, 1, 1),
        ("32 cells: 22 L5b_hi + 6 L5b_mid + 2 L5a + 2s",22, 6, 2, 2),  # scaled 32-cell column check (using 2x copies w/ distinct cells)
    ]

    best_rec = None
    best_rs = None
    out_allocs = []
    for name, nb, nm, na, ns in allocs:
        tot_c = nb + nm + na + ns
        # Pick distinct disjoint rung slices evenly spaced across each cell type's 16 blocks!
        parts = []
        if nb > 0:
            idx = np.linspace(0, 15, min(nb, 16), dtype=int) if nb <= 16 else np.concatenate([np.arange(16), np.linspace(0, 15, nb - 16, dtype=int)])
            parts.append(b_hi[idx].sum(axis=0))
        if nm > 0:
            idx = np.linspace(0, 15, nm, dtype=int)
            parts.append(b_mid[idx].sum(axis=0))
        if na > 0:
            idx = np.linspace(0, 15, na, dtype=int)
            parts.append(a_it[idx].sum(axis=0))
        if ns > 0:
            idx = np.linspace(16 - ns, 15, ns, dtype=int)  # top sentinel rungs
            parts.append(s_sen[idx].sum(axis=0))
        rs_mix = sum(parts) / float(tot_c)
        mean_sum = float(rs_mix[:, 1:].sum(axis=1).mean())
        p_hh = rate_scores_to_linear_probs(rs_mix, eps=0.015)
        res = evaluate_predictions(p_hh, va_ids, va_sid, vocab, w2i, raw_scores=rs_mix)
        b_m2 = paired_story_bootstrap(res, r_m2)
        b_m3 = paired_story_bootstrap(res, r_m3)
        best_ep, best_eppl = 0.015, res["ppl"]
        for ep in (0.003, 0.008, 0.015, 0.03, 0.06):
            rt = evaluate_predictions(rate_scores_to_linear_probs(rs_mix, eps=ep), va_ids, va_sid, vocab, w2i, raw_scores=rs_mix)
            if rt["ppl"] < best_eppl: best_eppl, best_ep = rt["ppl"], ep
        print(
            f"  [{name:45s}] sum={mean_sum:5.1f} | T1={res['top1']:5.2f}% T5={res['top5']:5.2f}% | "
            f"PPL={res['ppl']:5.2f} (NLL={res['nll']:.4f}) Z0={res['z0_pct']:5.2f}% Act={res['active_ppl']:5.2f} | "
            f"ΔMKN2={b_m2['delta_nll']:+.4f} {b_m2['ci95_nll']} p={b_m2['p_nll_better']:.3f} | ΔMKN3={b_m3['delta_nll']:+.4f} | ep*={best_ep:.3f}->{best_eppl:5.2f}"
        )
        rec = dict(name=name, mean_sum=round(mean_sum, 2), metrics=strip_private(res), vs_mkn2=b_m2, vs_mkn3=b_m3, best_ep=best_ep, best_eppl=best_eppl)
        out_allocs.append(rec)
        if best_rec is None or res["ppl"] < best_rec["metrics"]["ppl"]:
            best_rec = rec; best_rs = rs_mix

    # Print 8-bin calibration autopsy of the BEST biological L5b/L5a/L5s column!
    print(f"\n  === 8-BIN CALIBRATION AUTOPSY OF BEST COLUMN: {best_rec['name']} (PPL = {best_rec['metrics']['ppl']:.2f}) ===")
    p_hh = rate_scores_to_linear_probs(best_rs, eps=0.015)
    scored = [t for t in range(1, len(va_ids)) if va_ids[t] not in (0, eos_id)]
    idx_t = np.array(scored, dtype=np.int32)
    tgt = va_ids[idx_t]
    pr_t, ph_t, rs_t = p_raw[idx_t, tgt], p_hh[idx_t, tgt], best_rs[idx_t, tgt]
    edges = [0.0, 0.0005, 0.002, 0.005, 0.015, 0.05, 0.15, 0.40, 1.01]
    tot_dn = 0.0
    for b0, b1 in zip(edges[:-1], edges[1:]):
        m = (pr_t >= b0) & (pr_t < b1)
        cnt = int(m.sum())
        if cnt == 0: continue
        fr = cnt / len(idx_t)
        n_r = float(-np.log(np.maximum(pr_t[m], 1e-12)).mean())
        n_h = float(-np.log(np.maximum(ph_t[m], 1e-12)).mean())
        contrib = (n_h - n_r) * fr; tot_dn += contrib
        z0b = 100.0 * float((rs_t[m] <= 0.0).mean())
        print(f"    [{b0:6.4f},{b1:6.4f}) | N={cnt:4d} | P_raw={pr_t[m].mean():.5f} P_HH={ph_t[m].mean():.5f} | ΔNLL*f={contrib:+.4f} | Z0={z0b:5.1f}%")
    print(f"    TOTAL ΔNLL (HH - Raw) = {tot_dn:+.4f} nats")

    with open("results/step2_exp28h_l5ab_val10k.json", "w") as f:
        json.dump(dict(experiment="Exp28h_L5b_L5a_L5s_Subpopulations_Val10k", baselines=dict(mkn2=strip_private(r_m2), mkn3=strip_private(r_m3)), allocs=out_allocs), f, indent=2)
    print("\nSaved results/step2_exp28h_l5ab_val10k.json")


if __name__ == "__main__":
    main()
