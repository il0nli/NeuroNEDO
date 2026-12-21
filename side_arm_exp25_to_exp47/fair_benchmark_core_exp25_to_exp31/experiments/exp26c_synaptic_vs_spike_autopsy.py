"""Experiment 26c: Synaptic-Drive vs HH-Spike Decomposition & Pure Selective Weak-Synapse / Henneman Recruitment Screens.

Scientific question answered directly on the frozen 80k Minimal HH Core (`results/exp26_minimal_core_80k.npz`):
  1. Exact Gap Decomposition (Val 10k, 7,140 scored tokens, 64 stories):
       - What is the exact Zero-Softmax Linear-Rate PPL of the RAW pre-window synaptic drive `drv(w)`
         (and per-pathway: Basal w1, Skip2 w2, L4 Tri, L4 4G, L2/3 Sheet) BEFORE HH spike thresholding?
       - What is the exact power-law calibration `gamma` of `drv(w)^gamma` and `HH_spikes(w)^gamma`?
       This cleanly separates Weight/Learning Gap (`PPL(drv) - MKN3`) from HH f-I Transfer Gap (`PPL(HH) - PPL(drv)`).
  2. Pure Selective Biophysical Rescues (C1-C6):
       - Exp 26b proved 98.3% of silent targets ALREADY have positive learned synaptic drive (mean 0.17 vs 2.60 active),
         and unselective noise (`OU=3.2-3.8`) HURT PPL by making ~200 wrong (`W=0`) words fire!
       - Here we keep background noise LOW (`OU=0.5-1.2`, `Ast <= 2.5 Hz`, zero wrong-word flood!) and selectively
         amplify subthreshold `W > 0` signals via:
           (a) High-gain weak synapses (`ampa_weak_boost=5-8, nmda_weak_boost=9-14`),
           (b) Henneman recruitment ladder (widening 16-cell `mc_ibg` rheobase gradient `0.85 -> 1.50-1.65`),
           (c) Non-negative unigram excitability (`i_exc >= 0`, zero rare-word suppression).

Usage:
  PYTHONPATH=.:src .venv/bin/python -u experiments/exp26c_synaptic_vs_spike_autopsy.py
"""

import json
import os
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
from hh_cortex_lm.morphogen_cortex import MorphogenCorticalSheet
from hh_cortex_lm.laminar_morphogen_cortex import L4MorphogenGranularSheet
from hh_cortex_lm.cortex_5area import (
    FiveAreaHHCortex,
    _LTM11_SPARSE_KERNEL,
    NE_MC, NI_MC, NI_DEND, TG_MC, MAX_ACT_BIN, MAX_ELIG_W,
)
from hh_cortex_lm.neurons import SYN_PARAMS
from experiments.exp04_code_sparsity_graded import decode_reverse_cosine
from experiments.exp08_disjoint_calibrated_hh import build_disjoint_minicolumn_code
from experiments.exp14_calibrated_sst_consolidation import base_kw_exp13_anchor

CKPT_PATH = "results/exp26_minimal_core_80k.npz"


def main():
    sp = load_fair_splits(80000, 10000, 20000, vocab_size=256)
    tr_ids, va_ids = sp["train_ids"], sp["val_ids"]
    va_sid, vocab, w2i, eos_id = sp["val_story_ids"], sp["vocab"], sp["w2i"], sp["eos_id"]

    print("=" * 150)
    print("EXP 26c: SYNAPTIC-DRIVE vs HH-SPIKE AUTOPSY + SELECTIVE WEAK-SYNAPSE & HENNEMAN RECRUITMENT (Val 10k, 64 stories)")
    print("=" * 150)

    mkn2 = ModifiedKneserNeyLM(256, eos_id, order=2); mkn2.fit(tr_ids)
    mkn3 = ModifiedKneserNeyLM(256, eos_id, order=3); mkn3.fit(tr_ids)
    r_m2 = evaluate_predictions(mkn2.score_split(va_ids, False), va_ids, va_sid, vocab, w2i)
    r_m3 = evaluate_predictions(mkn3.score_split(va_ids, False), va_ids, va_sid, vocab, w2i)
    r_mc = evaluate_predictions(mkn3.score_split(va_ids, True),  va_ids, va_sid, vocab, w2i)
    print(f"  MKN-2        : T1={r_m2['top1']:5.2f}% T5={r_m2['top5']:5.2f}% NLL={r_m2['nll']:.4f} PPL={r_m2['ppl']:5.2f}")
    print(f"  MKN-3        : T1={r_m3['top1']:5.2f}% T5={r_m3['top5']:5.2f}% NLL={r_m3['nll']:.4f} PPL={r_m3['ppl']:5.2f}")
    print(f"  MKN-3 + Cache: T1={r_mc['top1']:5.2f}% T5={r_mc['top5']:5.2f}% NLL={r_mc['nll']:.4f} PPL={r_mc['ppl']:5.2f}\n")

    # Train-only empirical unigram probability (strictly causal!)
    uni_cnt = np.bincount(tr_ids, minlength=256).astype(np.float64)
    uni_cnt[0] = 0.0
    p_uni = uni_cnt / max(1.0, uni_cnt.sum())

    seed = 7
    p_post, p_ant = 96, 64
    l4 = L4MorphogenGranularSheet(p_post=p_post, p_ant=p_ant, dt=0.10, seed=seed + 101, use_l4_morphogens=True, crit_words=10000)
    l23_sheet = MorphogenCorticalSheet(vocab_size=256, p_col=16, n_grp=32, dt=0.10, seed=seed, use_morphogens=True, use_critical_period=True)
    l5 = FiveAreaHHCortex(
        vocab_size=256, p_ltm=64, dt=0.10, seed=seed,
        use_stm=False, use_conj_tri=True, use_conj_4g=True, use_semantic=False,
        allow_unk_conj=True, allow_bos=True, use_item256=True, boundary_circuit=True,
        p_tri_mc=p_post, p_4g_mc=p_ant, structural_conj=True, w_nascent_tri=1.00, w_nascent_4g=0.50,
        extra_stm_ch=256, n_branches=10,
    )
    C, mc_ibg_base = build_disjoint_minicolumn_code(256, p_ltm=64, hetero_span=0.85, seed=seed)
    l5.word_ltm_codes = C
    l5.mc_ibg = mx.array(mc_ibg_base)
    l5.reset_state(reset_weights=True)

    ch0 = l5.ch_bank_0
    ch_bos = ch0 + 512
    l5.ch2br[ch0 : ch0 + 256] = 8
    l5.ch2br[ch0 + 256 : ch0 + 512] = 9
    l5.ch2br[ch_bos] = 8

    z = np.load(CKPT_PATH)
    l5.W_5area = mx.array(z["W_5area"])
    l5.mc_st_5 = mx.array(z["mc_st_5"])
    l5.fam_f = z["fam_f"].copy(); l5.fam_t = z["fam_t"].copy()
    l5.consol_c = z["consol_c"].copy(); l5.consol_t = z["consol_t"].copy()
    l5.word_clock = int(z["word_clock"])
    l4.spine_src = z["spine_src"].copy(); l4.spine_w = z["spine_w"].copy()
    l4.stab_tr = z["stab_tr"].copy(); l4.alloc_has_unk = z["alloc_has_unk"].copy()
    l4.spine_src_mx = mx.array(l4.spine_src.reshape(-1))
    l4.spine_w_mx = mx.array(l4.spine_w.reshape(-1))
    mx.eval(l5.W_5area, l5.mc_st_5, l4.spine_src_mx, l4.spine_w_mx)

    W_np = np.array(z["W_5area"], dtype=np.float32).reshape(l5.p_ltm, l5.n_pre_5, NE_MC).transpose(1, 0, 2).reshape(l5.n_pre_5, -1)
    c_l1 = np.maximum(C.sum(axis=1, keepdims=True), 1e-6)
    W_ch_word = (W_np @ C.T) / c_l1.T  # (n_pre_5, 256)
    trained_mc_st = np.array(z["mc_st_5"], dtype=np.float32).copy()
    E_SLEN = 12 + 3 * l5.n_branches
    MC_SLEN = NE_MC * E_SLEN + (NI_MC + NI_DEND) * 4 + 1

    # Map each L5 E cell to its owning word ID (for biological unigram excitability screen C6)
    cell_word = np.argmax(C, axis=0)  # (4096,)
    uni_log = np.log1p(uni_cnt)
    uni_norm = (uni_log - uni_log[1:].min()) / max(1e-6, uni_log[1:].max() - uni_log[1:].min())

    kw = base_kw_exp13_anchor()
    kw.update(
        tau_NMDA_ltm=30.0, dec_cut=6, dec1_amp=1.8, dec2_amp=1.4, tri_amp=1.9, g4_amp=1.8,
        ampa_gain=1.40, nmda_gain=1.50, us_v_half=-16.5, us_v_beta=6.5,
        g_sd_basal=0.074, g_sd_obl=0.092, g_sd_api=0.060, g_sd_9=0.078,
        w_max=0.52, w_max_obl=0.68, w_max_api=0.28,
        I_bg_e=6.80, I_teach=13.8, burst_th=7,
        eta_skip2=0.75, eta_tri=1.60, eta_4g=1.35, eta_distal=2.80,
        exc_spk_scale=0.060, exc_v_scale=0.15, eta_exc=0.005, exc_max=2.5, exc_min=-1.5,
        w_conj_to_di=0.055, w_di_to_basal=0.032, tau_GABA_basal=15.0,
        di_fam_gated=True, di_het=True, unk_rel=0.25,
        tri_rule_mode=2, alpha_tri_hebb=0.115,
        ampa_weak_boost=0.80, ampa_weak_K=0.022, nmda_weak_boost=1.60,
        w_prune=0.0015,
        eta_min=0.004, cons_tau_s=300.0, cons_inc=0.025,
    )

    def run_chunk_core(word_ids: np.ndarray, kw_ov: dict | None = None, collect_pathways: bool = False):
        k = kw if kw_ov is None else {**kw, **kw_ov}
        word_ids = np.asarray(word_ids, dtype=np.int32)
        W = len(word_ids)
        dt = 0.10; n_bins_w = 15; b_steps = 100; pre_start = 2; pre_bins = 8; teach_end = 13
        n_bins_tot = W * n_bins_w

        pw1 = np.empty(W, dtype=np.int32)
        pw2 = np.empty(W, dtype=np.int32)
        pw3 = np.empty(W, dtype=np.int32)
        bos_arr = np.zeros(W, dtype=np.float32)
        p1, p2, p3 = l5.prev_word_id, l5.prev2_word_id, l5.prev3_word_id
        bos_tr = l5.bos_trace
        bos_dec = float(np.exp(-(n_bins_w * 0.010) / 0.30))
        for wi in range(W):
            pw1[wi] = p1
            pw2[wi] = -1 if (p1 == 1) else p2
            pw3[wi] = -1 if (p1 == 1 or p2 == 1) else p3
            bos_arr[wi] = bos_tr
            wc = int(word_ids[wi])
            p3, p2, p1 = p2, p1, wc
            bos_tr = 1.0 if (wc == 1) else (bos_tr * bos_dec)
        l5.prev_word_id, l5.prev2_word_id, l5.prev3_word_id = p1, p2, p3
        l5.bos_trace = bos_tr

        l4_mx = l4.run_chunk(pw1, pw2, pw3, do_learn=False, mat_l4=1.0, n_bins_w=n_bins_w, word_clock=l5.word_clock, sync=False)
        sh_mx = l23_sheet.run_chunk(word_ids, maturity=1.0, n_bins_w=n_bins_w, pre_bins=pre_bins, teach_end=teach_end, sync=False)
        mx.eval(l4.st, l4_mx, l23_sheet.st, sh_mx)
        l4_rates = np.array(l4_mx, dtype=np.float32)
        sh_flat = np.array(sh_mx, dtype=np.float32).reshape(n_bins_tot, 512)

        l5.conj_tri.alloc_has_unk[:] = l4.alloc_has_unk[:l4.n_post]
        l5.conj_4g.alloc_has_unk[:]  = l4.alloc_has_unk[l4.n_post:]

        raw_pre = np.zeros((n_bins_tot, l5.n_pre_5), dtype=np.float32)
        dec1 = np.exp(-np.arange(n_bins_w, dtype=np.float32) * 10.0 / 90.0) * k["dec1_amp"]; dec1[6:] = 0.0
        dec2 = np.exp(-np.arange(n_bins_w, dtype=np.float32) * 10.0 / 120.0) * k["dec2_amp"]; dec2[6:] = 0.0
        for wi in range(W):
            b0 = wi * n_bins_w
            p1_i, p2_i = int(pw1[wi]), int(pw2[wi])
            if 0 <= p1_i < 256: raw_pre[b0:b0 + n_bins_w, p1_i] = dec1
            if 0 <= p2_i < 256: raw_pre[b0:b0 + n_bins_w, 256 + p2_i] = dec2
            if bos_arr[wi] > 0.05: raw_pre[b0:b0 + 6, ch_bos] = bos_arr[wi] * 1.2

        raw_pre[:, l5.ch_tri_0:l5.ch_tri_1] = np.clip(l4_rates[:, :l4.n_post] / 60.0, 0.0, 2.0) * k["tri_amp"]
        raw_pre[:, l5.ch_4g_0:l5.ch_4g_1]   = np.clip(l4_rates[:, l4.n_post:] / 50.0, 0.0, 2.0) * k["g4_amp"]
        raw_pre[:, ch0:ch0 + 256] = np.clip(np.maximum(0.0, sh_flat[:, :256] - 2.0) / 35.0, 0.0, 1.3)
        raw_pre[:, ch0 + 256:ch0 + 512] = np.clip(np.maximum(0.0, sh_flat[:, 256:] - 2.0) / 12.0, 0.0, 1.3)

        delayed_pre = np.empty_like(raw_pre)
        delayed_pre[:2] = l5.delay_tail_5
        delayed_pre[2:] = raw_pre[:-2]
        l5.delay_tail_5 = raw_pre[-2:].copy()

        pw_out = None
        if collect_pathways:
            pre_s = delayed_pre.reshape(W, n_bins_w, l5.n_pre_5)[:, pre_start:pre_bins, :].sum(axis=1)
            d_w1  = pre_s[:, 0:256] @ W_ch_word[0:256, :]
            d_w2  = pre_s[:, 256:512] @ W_ch_word[256:512, :]
            d_tri = pre_s[:, l5.ch_tri_0:l5.ch_tri_1] @ W_ch_word[l5.ch_tri_0:l5.ch_tri_1, :]
            d_4g  = pre_s[:, l5.ch_4g_0:l5.ch_4g_1] @ W_ch_word[l5.ch_4g_0:l5.ch_4g_1, :]
            d_l23 = pre_s[:, ch0:] @ W_ch_word[ch0:, :]
            pw_out = (d_w1, d_w2, d_tri, d_4g, d_l23)

        packed = l5._pack_sparse_active(
            delayed_pre, W, n_bins_w, pre_start, pre_bins, do_learn=False,
            eta_max=0.0, eta_min=k["eta_min"], cons_tau_s=k["cons_tau_s"], cons_inc=k["cons_inc"],
            di_fam_gated=True, fam_tau_s=600.0, fam_inc=0.18, unk_rel=0.25, di_4g_scale=0.35,
        )
        bin_cnt, bin_ch, bin_br, bin_val, bin_di_drv, w_cnt, w_ch, w_br, w_val, w_eta, w_mat = packed
        targets = C[word_ids]
        fprm = np.array([
            dt, np.exp(-dt / SYN_PARAMS.tau_AMPA), np.exp(-dt / k["tau_NMDA_ltm"]), np.exp(-dt / SYN_PARAMS.tau_GABA),
            0.0012 * (512.0 / NE_MC) * k["pv_scale"], 0.0080 * (128.0 / NI_MC) * k["pv_scale"],
            k["I_bg_e"], 0.14, k["I_teach"], k["w_max"], k["eta_tri"], k["eta_distal"],
            k["ampa_gain"], k["nmda_gain"], k["ast_beta"], k["ast_th_hz"], dt / 1000.0,
            6.0, 0.02, 0.0, k["eta_exc"], k["exc_max"], k["exc_min"],
            k["us_v_half"], k["us_v_beta"], k["soma_v_half"], k["soma_v_beta"],
            k["g_sd_basal"], k["g_sd_obl"], k["g_sd_api"], k["w_max_obl"], k["w_max_api"],
            k["spk_scale"], k["i_noise_std"], 1.0, k["exc_spk_scale"], k["exc_v_scale"],
            k["w_conj_to_di"], k["w_di_to_basal"], np.exp(-dt / k["tau_GABA_basal"]),
            k["eta_skip2"], k["eta_4g"], k["ampa_weak_boost"], k["ampa_weak_K"], k["alpha_tri_hebb"],
            k["nmda_weak_boost"], k["w_prune"], 0.05,
            k["g_sd_9"], 0.006, 1.15, 0.65,
        ], dtype=np.float32)
        iprm = mx.array(np.array([W, b_steps, n_bins_w, pre_bins, teach_end, int(k["burst_th"]), pre_start, 2, -1], dtype=np.int32))
        p9_dummy = mx.zeros((1,), dtype=mx.float32)
        out = _LTM11_SPARSE_KERNEL(
            inputs=[
                l5.lut, iprm, mx.array(fprm), l5.mc_st_5, l5.W_5area, p9_dummy, l5.mc_ibg, l5.di_prm_het, mx.array(targets),
                mx.array(bin_cnt), mx.array(bin_ch.reshape(-1)), mx.array(bin_br.reshape(-1)), mx.array(bin_val.reshape(-1)), mx.array(bin_di_drv),
                mx.array(w_cnt), mx.array(w_ch.reshape(-1)), mx.array(w_br.reshape(-1)), mx.array(w_val.reshape(-1)), mx.array(w_eta.reshape(-1)), mx.array(w_mat.reshape(-1)),
            ],
            grid=(l5.p_ltm * TG_MC, 1, 1), threadgroup=(TG_MC, 1, 1),
            template=[("NE_MC", NE_MC), ("NI_MC", NI_MC), ("NI_DEND", NI_DEND), ("TG_MC", TG_MC),
                      ("P_LTM", l5.p_ltm), ("NPRE", l5.n_pre_5), ("MAX_ACT", MAX_ACT_BIN), ("MAX_ELIG", MAX_ELIG_W), ("LEARN", 0)],
            output_shapes=[l5.mc_st_5.shape, (1,), (1,), (W, l5.n_ltm_e), (W, l5.n_ltm_e), (W, l5.n_ltm_e)],
            output_dtypes=[mx.float32] * 6,
        )
        l5.mc_st_5, _, _, pred_spk, _, _ = out
        mx.eval(l5.mc_st_5, pred_spk)
        return np.array(pred_spk, dtype=np.float32), pw_out

    def set_henneman_mc_ibg(span_scale: float = 1.0, top_shift: float = 0.0):
        # Scale E-cell mc_ibg (first 64 of every 80-float minicolumn block) cleanly!
        ibg = mc_ibg_base.copy().reshape(l5.p_ltm, NE_MC + NI_MC)
        ibg[:, :NE_MC] = ibg[:, :NE_MC] * span_scale + top_shift
        l5.mc_ibg = mx.array(ibg.reshape(-1))
        mx.eval(l5.mc_ibg)

    chunk_size = 256

    def eval_screen(tag: str, kw_ov=None, span_scale: float = 1.0, top_shift: float = 0.0, uni_exc_amp: float = 0.0, do_decomp: bool = False):
        set_henneman_mc_ibg(span_scale=span_scale, top_shift=top_shift)
        st_use = trained_mc_st.copy()
        preserve = (uni_exc_amp > 0.0)
        if preserve:
            for g in range(l5.p_ltm):
                mc_off = g * MC_SLEN
                for i in range(NE_MC):
                    wid = int(cell_word[g * NE_MC + i])
                    st_use[mc_off + i * E_SLEN + 7] = float(uni_exc_amp * uni_norm[wid])
        l5.mc_st_5 = mx.array(st_use)
        mx.eval(l5.mc_st_5)
        l4.reset_state(reset_alloc=False)
        l23_sheet.reset_state()
        l5.reset_state(reset_weights=False, preserve_i_exc=preserve)

        t_ev = time.perf_counter()
        all_rs = []
        pws = [[] for _ in range(5)]
        for i in range(0, len(va_ids), chunk_size):
            ps, pw = run_chunk_core(va_ids[i:i + chunk_size], kw_ov=kw_ov, collect_pathways=do_decomp)
            _, rs = decode_reverse_cosine(ps, C)
            all_rs.append(rs)
            if do_decomp:
                for k_i in range(5): pws[k_i].append(pw[k_i])
        ev_s = time.perf_counter() - t_ev
        rs_all = np.concatenate(all_rs, axis=0)

        st_end = np.array(l5.mc_st_5, dtype=np.float32)
        ast_hz = np.array([st_end[g * MC_SLEN + NE_MC * E_SLEN + (NI_MC + NI_DEND) * 4] for g in range(l5.p_ltm)])
        probs = rate_scores_to_linear_probs(rs_all, eps=0.015)
        res = evaluate_predictions(probs, va_ids, va_sid, vocab, w2i, raw_scores=rs_all)
        b_m2 = paired_story_bootstrap(res, r_m2)
        b_m3 = paired_story_bootstrap(res, r_m3)

        # Diagnostic power-law exponent check on rs_all (checks whether HH f-I is over-sharp gamma<1 or under-sharp gamma>1)
        best_g, best_gppl = 1.0, res["ppl"]
        for g_exp in (0.55, 0.70, 0.85, 1.0, 1.25, 1.50):
            r_g = evaluate_predictions(rate_scores_to_linear_probs(np.power(np.maximum(rs_all, 0.0), g_exp), eps=0.015), va_ids, va_sid, vocab, w2i, raw_scores=rs_all)
            if r_g["ppl"] < best_gppl:
                best_gppl, best_g = r_g["ppl"], g_exp

        print(
            f"  [{tag:38s}] T1={res['top1']:5.2f}% T5={res['top5']:5.2f}% PPL={res['ppl']:5.2f} (NLL={res['nll']:.4f}) | "
            f"Z0={res['z0_pct']:5.2f}% ActPPL={res['active_ppl']:5.2f} SilNLL={res['silent_nll']:.2f} | "
            f"ΔMKN2={b_m2['delta_nll']:+.4f} {b_m2['ci95_nll']} | ΔMKN3={b_m3['delta_nll']:+.4f} | "
            f"Ast={ast_hz.mean():4.1f}Hz | g*={best_g:.2f}->{best_gppl:5.2f}"
        )

        decomp = None
        if do_decomp:
            d_w1, d_w2, d_tri, d_4g, d_l23 = [np.concatenate(p, axis=0) for p in pws]
            d_tot = d_w1 + d_w2 + d_tri + d_4g + d_l23
            # Also electrotonic-weighted dendritic drive (exact axial conductance ratios g_sd_basal/obl/api)
            d_elec = 0.074 * d_w1 + 0.092 * (d_w2 + d_tri + d_4g) + 0.068 * d_l23
            print("\n  === PART 1: EXACT WEIGHT-LEARNING vs HH-SPIKE-TRANSFER DECOMPOSITION (Zero-Softmax Linear) ===")
            decomp = {}
            for nm, arr in [
                ("Raw Drive: Basal w1 only", d_w1),
                ("Raw Drive: w1 + w2 (Skip2)", d_w1 + d_w2),
                ("Raw Drive: w1 + w2 + L4 Tri", d_w1 + d_w2 + d_tri),
                ("Raw Drive: w1 + w2 + L4 (Tri+4G)", d_w1 + d_w2 + d_tri + d_4g),
                ("Raw Drive: ALL (w1+w2+L4+L2/3)", d_tot),
                ("Raw Drive: Electrotonic-weighted", d_elec),
            ]:
                for ep in (0.003, 0.015):
                    rr = evaluate_predictions(rate_scores_to_linear_probs(arr, eps=ep), va_ids, va_sid, vocab, w2i, raw_scores=arr)
                    if ep == 0.003:
                        r003 = rr
                    else:
                        r015 = rr
                print(f"    {nm:34s} | eps=.003: T1={r003['top1']:5.2f}% T5={r003['top5']:5.2f}% PPL={r003['ppl']:5.2f} Z0={r003['z0_pct']:4.2f}% | eps=.015: PPL={r015['ppl']:5.2f} | Pron={r003['pron_1v1']:4.1f}%")
                decomp[nm] = dict(t1=r003["top1"], t5=r003["top5"], ppl_003=r003["ppl"], ppl_015=r015["ppl"], z0=r003["z0_pct"], pron=r003["pron_1v1"])

            # Check power-law exponent on Raw Drive d_elec (does W need sublinear or superlinear f-I transfer?)
            print("    --- Power-Law Transfer Curve Sweep on Raw Electrotonic Drive (d_elec^gamma, eps=0.003) ---")
            for g_e in (0.60, 0.75, 0.90, 1.00, 1.20, 1.40, 1.65, 2.00):
                rr = evaluate_predictions(rate_scores_to_linear_probs(np.power(np.maximum(d_elec, 0.0), g_e), eps=0.003), va_ids, va_sid, vocab, w2i)
                print(f"      gamma={g_e:4.2f} -> T1={rr['top1']:5.2f}% T5={rr['top5']:5.2f}% PPL={rr['ppl']:5.2f} (NLL={rr['nll']:.4f}) | Pron={rr['pron_1v1']:4.1f}%")
            # Check Raw Drive + linear train unigram prior (exact Kneser-Ney continuation analog!)
            for alpha in (0.02, 0.05, 0.12):
                arr_u = d_elec + alpha * p_uni[None, :] * np.maximum(d_elec.sum(axis=1, keepdims=True), 1e-3)
                rr = evaluate_predictions(rate_scores_to_linear_probs(arr_u, eps=1e-4), va_ids, va_sid, vocab, w2i)
                print(f"      d_elec + {alpha:.2f}*P_uni (linear) -> T1={rr['top1']:5.2f}% PPL={rr['ppl']:5.2f} (NLL={rr['nll']:.4f})")
            print("")

        return dict(tag=tag, metrics=strip_private(res), vs_mkn2=b_m2, vs_mkn3=b_m3, best_g=best_g, best_gppl=best_gppl, ast_hz=round(float(ast_hz.mean()), 2), decomp=decomp), res

    screens = [
        ("C0: S0 Baseline + FULL DECOMP",        None, 1.0, 0.0, 0.0, True),
        ("C1: LowOU(0.8)+WeakBoost(5/9)+PV.25",  dict(I_bg_e=6.75, i_noise_std=0.8, pv_scale=0.25, ast_th_hz=18.0, ampa_gain=1.15, nmda_gain=1.25, ampa_weak_boost=5.0, nmda_weak_boost=9.0, ampa_weak_K=0.030), 1.0, 0.0, 0.0, False),
        ("C2: UltraClean OU(0.5)+Wk(8/14)+PV20", dict(I_bg_e=6.75, i_noise_std=0.5, pv_scale=0.20, ast_th_hz=18.0, ampa_gain=1.05, nmda_gain=1.15, ampa_weak_boost=8.0, nmda_weak_boost=14.0, ampa_weak_K=0.035), 1.0, 0.0, 0.0, False),
        ("C3: Henneman(1.8x)+OU(0.8)+Wk(4/7)",   dict(I_bg_e=6.55, i_noise_std=0.8, pv_scale=0.25, ast_th_hz=18.0, ampa_gain=1.20, nmda_gain=1.35, ampa_weak_boost=4.0, nmda_weak_boost=7.0, ampa_weak_K=0.030), 1.80, 0.0, 0.0, False),
        ("C4: PureHenneman(1.7x)+OU(1.0)+Wk2.5", dict(I_bg_e=6.60, i_noise_std=1.0, pv_scale=0.30, ast_th_hz=18.0, ampa_gain=1.25, nmda_gain=1.40, ampa_weak_boost=2.5, nmda_weak_boost=4.5, ampa_weak_K=0.025), 1.70, 0.0, 0.0, False),
        ("C5: Clean OU(1.2)+Wk(6/11)+Ibg6.60",   dict(I_bg_e=6.60, i_noise_std=1.2, pv_scale=0.30, ast_th_hz=18.0, ampa_gain=1.10, nmda_gain=1.20, ampa_weak_boost=6.0, nmda_weak_boost=11.0, ampa_weak_K=0.040), 1.0, 0.0, 0.0, False),
        ("C6: C2 + Pos Unigram i_exc (+0.65nA)", dict(I_bg_e=6.65, i_noise_std=0.6, pv_scale=0.20, ast_th_hz=18.0, ampa_gain=1.05, nmda_gain=1.15, ampa_weak_boost=7.0, nmda_weak_boost=12.0, ampa_weak_K=0.035), 1.0, 0.0, 0.65, False),
    ]

    out_list = []
    for tag, kov, sc, sh, ue, dec in screens:
        rec, _ = eval_screen(tag, kw_ov=kov, span_scale=sc, top_shift=sh, uni_exc_amp=ue, do_decomp=dec)
        out_list.append(rec)

    out = dict(
        experiment="Exp26c_Synaptic_Vs_Spike_Decomp_And_Selective_Rescue",
        baselines=dict(mkn2=strip_private(r_m2), mkn3=strip_private(r_m3), mkn3_cache=strip_private(r_mc)),
        screens=out_list,
    )
    with open("results/step2_exp26c_decomp_val10k.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved results/step2_exp26c_decomp_val10k.json")


if __name__ == "__main__":
    main()
