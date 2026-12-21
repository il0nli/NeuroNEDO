"""Experiment 27: Ultra-Minimal Unified-Rule HH Core (18,176 HH/PV/DI) on Locked Fair MKN Benchmark.

Directly fixes all 4 root causes proven by Exp 26 / 26b / 26c autopsies:
  1. Unified Local Learning Rule Everywhere (`tri_rule_mode = 4`):
       - Exact local bounded-efficacy Hebbian rule `dw = a * x_e * (w_cap * S_obs - wv)` across ALL pathways
         (Basal w1, Skip2 w2, L4 Tri, L4 4G, AND Tonic Unigram/BOS on Branch 8!).
       - Fixes the +7.85 PPL Basal w1 distortion caused by Urbanczik-Senn sigmoid saturation (`43.15 -> ~35.3`).
  2. Zero Destructive Synaptic Pruning (`w_prune = 0.0`):
       - Preserves rare bigrams & trigrams instead of deleting legitimate P < 0.008 transitions.
  3. Removes Un-Baseline-Subtracted L2/3 Flood from Minimal Core:
       - Exp 26c proved L2/3 without baseline subtraction HURT Raw Drive PPL by +3.05 (34.03 -> 37.08)
         and polluted weak-synapse amplification. L2/3 returns ONLY in Step 5 under baseline-subtracted
         excess association (`br9_ch0`) and ONLY if it beats this Minimal Core outside the 95% bootstrap CI!
  4. Biological Tonic Background Afferent (`ch_uni`, 1 channel on Branch 8, constant r=1.0):
       - Learns `w_uni* = w_max_api * P(w_t)` via the EXACT same local synapse (Dale's Law W >= 0, zero rare
         suppression!), giving smooth Kneser-Ney-like unigram backoff for unseen/rare contexts.

Usage:
  PYTHONPATH=.:src .venv/bin/python -u experiments/exp27_unified_core_mkn.py
  PYTHONPATH=.:src .venv/bin/python -u experiments/exp27_unified_core_mkn.py --load-ckpt
"""

import argparse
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

CKPT_PATH = "results/exp27_unified_core_80k.npz"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--load-ckpt", action="store_true", help="Reload saved 80k unified core checkpoint for fast Val screening")
    args = ap.parse_args()

    sp = load_fair_splits(80000, 10000, 20000, vocab_size=256)
    tr_ids, va_ids = sp["train_ids"], sp["val_ids"]
    va_sid, vocab, w2i, eos_id = sp["val_story_ids"], sp["vocab"], sp["w2i"], sp["eos_id"]

    print("=" * 150)
    print("EXP 27: ULTRA-MINIMAL UNIFIED-RULE HH CORE (18,176 HH/PV/DI, ONE LEARNING RULE EVERYWHERE, ZERO L2/3 NOISE)")
    print("=" * 150)
    print(f"  Train: {len(tr_ids):,} toks ({sp['n_train_stories']} stories) | Val: {len(va_ids):,} toks ({sp['n_val_stories']} stories) | Test: LOCKED ({len(sp['test_ids']):,} toks)")

    mkn2 = ModifiedKneserNeyLM(256, eos_id, order=2); mkn2.fit(tr_ids)
    mkn3 = ModifiedKneserNeyLM(256, eos_id, order=3); mkn3.fit(tr_ids)
    r_m2 = evaluate_predictions(mkn2.score_split(va_ids, False), va_ids, va_sid, vocab, w2i)
    r_m3 = evaluate_predictions(mkn3.score_split(va_ids, False), va_ids, va_sid, vocab, w2i)
    r_mc = evaluate_predictions(mkn3.score_split(va_ids, True),  va_ids, va_sid, vocab, w2i)
    print(f"  MKN-2        : T1={r_m2['top1']:5.2f}% T5={r_m2['top5']:5.2f}% NLL={r_m2['nll']:.4f} PPL={r_m2['ppl']:5.2f} | Pron={r_m2['pron_1v1']:5.1f}%")
    print(f"  MKN-3        : T1={r_m3['top1']:5.2f}% T5={r_m3['top5']:5.2f}% NLL={r_m3['nll']:.4f} PPL={r_m3['ppl']:5.2f} | Pron={r_m3['pron_1v1']:5.1f}%")
    print(f"  MKN-3 + Cache: T1={r_mc['top1']:5.2f}% T5={r_mc['top5']:5.2f}% NLL={r_mc['nll']:.4f} PPL={r_mc['ppl']:5.2f} | Pron={r_mc['pron_1v1']:5.1f}%\n")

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
    l5.mc_ibg = mx.array(mc_ibg_base)
    l5.reset_state(reset_weights=True)

    # Branch 8 holds ONLY 2 minimal global channels: BOS onset (ch_bos) + Tonic Unigram Background Afferent (ch_uni)!
    ch_bos = l5.ch_bank_0 + 0
    ch_uni = l5.ch_bank_0 + 1
    l5.ch2br[ch_bos] = 8
    l5.ch2br[ch_uni] = 8

    kw = base_kw_exp13_anchor()
    kw.update(
        tau_NMDA_ltm=30.0, dec_cut=6, dec1_amp=1.8, dec2_amp=1.4, tri_amp=1.9, g4_amp=1.8,
        ampa_gain=1.40, nmda_gain=1.50, us_v_half=-16.5, us_v_beta=6.5,
        g_sd_basal=0.074, g_sd_obl=0.092, g_sd_api=0.068, g_sd_9=0.068,
        w_max=0.52, w_max_obl=0.72, w_max_api=0.12,
        I_bg_e=6.80, I_teach=13.8, burst_th=7,
        eta_skip2=0.75, eta_tri=1.60, eta_4g=1.35, eta_distal=1.00,
        exc_spk_scale=0.060, exc_v_scale=0.15, eta_exc=0.0, exc_max=0.0, exc_min=0.0,
        w_conj_to_di=0.055, w_di_to_basal=0.032, tau_GABA_basal=15.0,
        di_fam_gated=True, di_het=True, unk_rel=0.25,
        tri_rule_mode=4, alpha_bas_hebb=0.075, alpha_tri_hebb=0.115,
        ampa_weak_boost=0.80, ampa_weak_K=0.022, nmda_weak_boost=1.60,
        w_prune=0.0,
        eta_min=0.004, cons_tau_s=300.0, cons_inc=0.025,
        uni_amp=0.80,
    )

    def run_chunk_core(word_ids: np.ndarray, do_learn: bool, words_seen: int, kw_ov: dict | None = None, W_ch_word=None):
        k = kw if kw_ov is None else {**kw, **kw_ov}
        word_ids = np.asarray(word_ids, dtype=np.int32)
        W = len(word_ids)
        dt = 0.10; n_bins_w = 15; b_steps = 100; pre_start = 2; pre_bins = 8; teach_end = 13
        n_bins_tot = W * n_bins_w
        mat_l4 = float(np.clip(words_seen / 10000.0, 0.0, 1.0))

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

        l4_mx = l4.run_chunk(pw1, pw2, pw3, do_learn=do_learn, mat_l4=mat_l4, n_bins_w=n_bins_w, word_clock=l5.word_clock, sync=False)
        mx.eval(l4.st, l4_mx)
        l4_rates = np.array(l4_mx, dtype=np.float32)

        l5.conj_tri.alloc_has_unk[:] = l4.alloc_has_unk[:l4.n_post]
        l5.conj_4g.alloc_has_unk[:]  = l4.alloc_has_unk[l4.n_post:]
        recycled_chs = []
        if l4.last_recycled_post: recycled_chs.extend(l5.ch_tri_0 + cid for cid in l4.last_recycled_post)
        if l4.last_recycled_ant:  recycled_chs.extend(l5.ch_4g_0 + cid for cid in l4.last_recycled_ant)

        raw_pre = np.zeros((n_bins_tot, l5.n_pre_5), dtype=np.float32)
        dec1 = np.exp(-np.arange(n_bins_w, dtype=np.float32) * 10.0 / 90.0) * k["dec1_amp"]; dec1[6:] = 0.0
        dec2 = np.exp(-np.arange(n_bins_w, dtype=np.float32) * 10.0 / 120.0) * k["dec2_amp"]; dec2[6:] = 0.0
        dec_u = np.full(n_bins_w, k["uni_amp"], dtype=np.float32); dec_u[6:] = 0.0
        for wi in range(W):
            b0 = wi * n_bins_w
            p1_i, p2_i = int(pw1[wi]), int(pw2[wi])
            if 0 <= p1_i < 256: raw_pre[b0:b0 + n_bins_w, p1_i] = dec1
            if 0 <= p2_i < 256: raw_pre[b0:b0 + n_bins_w, 256 + p2_i] = dec2
            if bos_arr[wi] > 0.05: raw_pre[b0:b0 + 6, ch_bos] = bos_arr[wi] * 1.4
            raw_pre[b0:b0 + n_bins_w, ch_uni] = dec_u

        raw_pre[:, l5.ch_tri_0:l5.ch_tri_1] = np.clip(l4_rates[:, :l4.n_post] / 60.0, 0.0, 2.0) * k["tri_amp"]
        raw_pre[:, l5.ch_4g_0:l5.ch_4g_1]   = np.clip(l4_rates[:, l4.n_post:] / 50.0, 0.0, 2.0) * k["g4_amp"]

        delayed_pre = np.empty_like(raw_pre)
        delayed_pre[:2] = l5.delay_tail_5
        delayed_pre[2:] = raw_pre[:-2]
        l5.delay_tail_5 = raw_pre[-2:].copy()

        pw_out = None
        if W_ch_word is not None:
            pre_s = delayed_pre.reshape(W, n_bins_w, l5.n_pre_5)[:, pre_start:pre_bins, :].sum(axis=1)
            d_w1  = pre_s[:, 0:256] @ W_ch_word[0:256, :]
            d_w2  = pre_s[:, 256:512] @ W_ch_word[256:512, :]
            d_tri = pre_s[:, l5.ch_tri_0:l5.ch_tri_1] @ W_ch_word[l5.ch_tri_0:l5.ch_tri_1, :]
            d_4g  = pre_s[:, l5.ch_4g_0:l5.ch_4g_1] @ W_ch_word[l5.ch_4g_0:l5.ch_4g_1, :]
            d_uni = pre_s[:, ch_bos:ch_uni + 1] @ W_ch_word[ch_bos:ch_uni + 1, :]
            pw_out = (d_w1, d_w2, d_tri, d_4g, d_uni)

        eta_now = 0.020
        packed = l5._pack_sparse_active(
            delayed_pre, W, n_bins_w, pre_start, pre_bins, do_learn=do_learn,
            eta_max=eta_now, eta_min=k["eta_min"], cons_tau_s=k["cons_tau_s"], cons_inc=k["cons_inc"],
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
            k["nmda_weak_boost"], k["w_prune"], k["alpha_bas_hebb"],
            k["g_sd_9"], 0.006, 1.15, 0.65,
        ], dtype=np.float32)
        iprm = mx.array(np.array([W, b_steps, n_bins_w, pre_bins, teach_end, int(k["burst_th"]), pre_start, int(k["tri_rule_mode"]), -1], dtype=np.int32))
        w_out_shape = l5.W_5area.shape if do_learn else (1,)
        p9_dummy = mx.zeros((1,), dtype=mx.float32)
        out = _LTM11_SPARSE_KERNEL(
            inputs=[
                l5.lut, iprm, mx.array(fprm), l5.mc_st_5, l5.W_5area, p9_dummy, l5.mc_ibg, l5.di_prm_het, mx.array(targets),
                mx.array(bin_cnt), mx.array(bin_ch.reshape(-1)), mx.array(bin_br.reshape(-1)), mx.array(bin_val.reshape(-1)), mx.array(bin_di_drv),
                mx.array(w_cnt), mx.array(w_ch.reshape(-1)), mx.array(w_br.reshape(-1)), mx.array(w_val.reshape(-1)), mx.array(w_eta.reshape(-1)), mx.array(w_mat.reshape(-1)),
            ],
            grid=(l5.p_ltm * TG_MC, 1, 1), threadgroup=(TG_MC, 1, 1),
            template=[("NE_MC", NE_MC), ("NI_MC", NI_MC), ("NI_DEND", NI_DEND), ("TG_MC", TG_MC),
                      ("P_LTM", l5.p_ltm), ("NPRE", l5.n_pre_5), ("MAX_ACT", MAX_ACT_BIN), ("MAX_ELIG", MAX_ELIG_W), ("LEARN", 1 if do_learn else 0)],
            output_shapes=[l5.mc_st_5.shape, w_out_shape, (1,), (W, l5.n_ltm_e), (W, l5.n_ltm_e), (W, l5.n_ltm_e)],
            output_dtypes=[mx.float32] * 6,
        )
        l5.mc_st_5, W_new, _, pred_spk, teach_spk, _ = out
        if do_learn:
            if recycled_chs:
                m_np = np.ones((1, l5.n_pre_5, 1), dtype=np.float32)
                m_np[0, recycled_chs, 0] = 0.0
                W_new = (W_new.reshape(l5.p_ltm, l5.n_pre_5, NE_MC) * mx.array(m_np)).reshape(-1)
            l5.W_5area = W_new
        mx.eval(l5.mc_st_5, l5.W_5area, pred_spk, teach_spk)
        return np.array(pred_spk, dtype=np.float32), np.array(teach_spk, dtype=np.float32), pw_out

    chunk_size = 256
    if args.load_ckpt and os.path.exists(CKPT_PATH):
        print(f"  Reloading trained 80k Unified Core checkpoint from {CKPT_PATH}...")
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
    else:
        print("  Training Ultra-Minimal Unified-Rule HH Core ONCE on Train (80,058 tokens, 492 stories)...")
        t0 = time.perf_counter()
        t_b = t_p = t_f = t_n = 0
        for i in range(0, len(tr_ids), chunk_size):
            ch = tr_ids[i:i + chunk_size]
            _, ts, _ = run_chunk_core(ch, do_learn=True, words_seen=i)
            tg = C[ch] > 0.5
            t_b += int(((ts >= kw["burst_th"]) & tg).sum()); t_p += int(tg.sum())
            t_f += int(((ts >= kw["burst_th"]) & (~tg)).sum()); t_n += int((~tg).sum())
            if (i + len(ch)) % 16384 == 0:
                el = time.perf_counter() - t0
                print(f"    ... {i+len(ch):,}/{len(tr_ids):,} words ({(i+len(ch))/el:.1f} w/s) | L4={l4.n_allocated_post}/{l4.n_allocated_ant} | Ovfl={l5.overflow_bins}/{l5.overflow_elig}")
        t_tr = time.perf_counter() - t0
        print(
            f"  Training done: {len(tr_ids):,} words in {t_tr:.1f}s ({len(tr_ids)/t_tr:.1f} w/s) | "
            f"Burst={100*t_b/max(1,t_p):.2f}%/FP={100*t_f/max(1,t_n):.5f}% | "
            f"L4={l4.n_allocated_post}/{l4.n_allocated_ant} | Ovfl={l5.overflow_bins}/{l5.overflow_elig} maxAct={l5.max_act_seen}"
        )
        os.makedirs("results", exist_ok=True)
        np.savez(
            CKPT_PATH,
            W_5area=np.array(l5.W_5area, dtype=np.float32),
            mc_st_5=np.array(l5.mc_st_5, dtype=np.float32),
            fam_f=l5.fam_f, fam_t=l5.fam_t, consol_c=l5.consol_c, consol_t=l5.consol_t,
            word_clock=np.int32(l5.word_clock),
            spine_src=l4.spine_src, spine_w=l4.spine_w, stab_tr=l4.stab_tr, alloc_has_unk=l4.alloc_has_unk,
        )
        print(f"  Saved checkpoint -> {CKPT_PATH}")

    W_np = np.array(l5.W_5area, dtype=np.float32).reshape(l5.p_ltm, l5.n_pre_5, NE_MC).transpose(1, 0, 2).reshape(l5.n_pre_5, -1)
    c_l1 = np.maximum(C.sum(axis=1, keepdims=True), 1e-6)
    W_ch_word = (W_np @ C.T) / c_l1.T
    print(f"  Learned W_bi > 0 fraction: {100.0 * (W_ch_word[:256] > 1e-6).mean():.2f}% | W_uni sum: {W_ch_word[ch_uni].sum():.4f} (expected ~{kw['w_max_api']:.3f})\n")

    E_SLEN = 12 + 3 * l5.n_branches
    MC_SLEN = NE_MC * E_SLEN + (NI_MC + NI_DEND) * 4 + 1

    def set_henneman(span_scale: float = 1.0):
        ibg = mc_ibg_base.copy().reshape(l5.p_ltm, NE_MC + NI_MC)
        ibg[:, :NE_MC] = ibg[:, :NE_MC] * span_scale
        l5.mc_ibg = mx.array(ibg.reshape(-1))
        mx.eval(l5.mc_ibg)

    def eval_screen(tag: str, kw_ov=None, span_scale: float = 1.0, do_decomp: bool = False):
        set_henneman(span_scale)
        l4.reset_state(reset_alloc=False)
        l5.reset_state(reset_weights=False, preserve_i_exc=False)
        t_ev = time.perf_counter()
        all_rs = []
        pws = [[] for _ in range(5)]
        for i in range(0, len(va_ids), chunk_size):
            ps, _, pw = run_chunk_core(va_ids[i:i + chunk_size], do_learn=False, words_seen=len(tr_ids), kw_ov=kw_ov, W_ch_word=(W_ch_word if do_decomp else None))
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

        best_ep, best_eppl = 0.015, res["ppl"]
        for ep in (0.005, 0.015, 0.03, 0.06):
            r_ep = evaluate_predictions(rate_scores_to_linear_probs(rs_all, eps=ep), va_ids, va_sid, vocab, w2i, raw_scores=rs_all)
            if r_ep["ppl"] < best_eppl: best_eppl, best_ep = r_ep["ppl"], ep

        print(
            f"  [{tag:38s}] T1={res['top1']:5.2f}% T5={res['top5']:5.2f}% PPL={res['ppl']:5.2f} (NLL={res['nll']:.4f}) | "
            f"Z0={res['z0_pct']:5.2f}% ActPPL={res['active_ppl']:5.2f} | "
            f"ΔMKN2={b_m2['delta_nll']:+.4f} {b_m2['ci95_nll']} | ΔMKN3={b_m3['delta_nll']:+.4f} {b_m3['ci95_nll']} | "
            f"Ast={ast_hz.mean():4.1f}Hz | ep*={best_ep:.3f}->{best_eppl:5.2f} ({len(va_ids)/ev_s:.0f}w/s)"
        )

        decomp = None
        if do_decomp:
            d_w1, d_w2, d_tri, d_4g, d_uni = [np.concatenate(p, axis=0) for p in pws]
            print("\n  === PART 1: UNIFIED-RULE RAW SYNAPTIC DRIVE DECOMPOSITION (Zero-Softmax Linear) ===")
            decomp = {}
            for nm, arr in [
                ("Raw Drive: Basal w1 only",           d_w1),
                ("Raw Drive: Basal w1 + Tonic Uni",    d_w1 + d_uni),
                ("Raw Drive: w1 + w2 + Tonic Uni",     d_w1 + d_w2 + d_uni),
                ("Raw Drive: w1 + w2 + L4 Tri + Uni",  d_w1 + d_w2 + d_tri + d_uni),
                ("Raw Drive: ALL (w1+w2+L4+Uni/BOS)",  d_w1 + d_w2 + d_tri + d_4g + d_uni),
                ("Raw Drive: w1 + L4 (Tri+4G) + Uni",  d_w1 + d_tri + d_4g + d_uni),
            ]:
                r001 = evaluate_predictions(rate_scores_to_linear_probs(arr, eps=0.001), va_ids, va_sid, vocab, w2i, raw_scores=arr)
                r015 = evaluate_predictions(rate_scores_to_linear_probs(arr, eps=0.015), va_ids, va_sid, vocab, w2i, raw_scores=arr)
                b2_d = paired_story_bootstrap(r001, r_m2)
                b3_d = paired_story_bootstrap(r001, r_m3)
                print(f"    {nm:35s} | eps=.001: T1={r001['top1']:5.2f}% T5={r001['top5']:5.2f}% PPL={r001['ppl']:5.2f} Z0={r001['z0_pct']:4.2f}% (ΔMKN2={b2_d['delta_nll']:+.4f}, ΔMKN3={b3_d['delta_nll']:+.4f}) | eps=.015: PPL={r015['ppl']:5.2f}")
                decomp[nm] = dict(t1=r001["top1"], t5=r001["top5"], ppl_001=r001["ppl"], ppl_015=r015["ppl"], z0=r001["z0_pct"])
            print("")

        return dict(tag=tag, metrics=strip_private(res), vs_mkn2=b_m2, vs_mkn3=b_m3, best_ep=best_ep, best_eppl=best_eppl, ast_hz=round(float(ast_hz.mean()), 2), decomp=decomp), res

    screens = [
        ("E0: Anchor HH Transfer (PV.60,OU2.2)", None, 1.0, True),
        ("E1: SoftPV(.25)+Wk(2.5/4.5)+OU1.6",    dict(I_bg_e=6.85, i_noise_std=1.6, pv_scale=0.25, ast_th_hz=18.0, ampa_gain=1.25, nmda_gain=1.40, ampa_weak_boost=2.5, nmda_weak_boost=4.5, ampa_weak_K=0.025), 1.0, False),
        ("E2: CleanOU(1.2)+Wk(4.5/8.0)+PV.20",   dict(I_bg_e=6.80, i_noise_std=1.2, pv_scale=0.20, ast_th_hz=18.0, ampa_gain=1.15, nmda_gain=1.25, ampa_weak_boost=4.5, nmda_weak_boost=8.0, ampa_weak_K=0.030), 1.0, False),
        ("E3: Henneman(1.6x)+OU1.2+Wk(3.0/5.5)", dict(I_bg_e=6.95, i_noise_std=1.2, pv_scale=0.20, ast_th_hz=20.0, ampa_gain=1.20, nmda_gain=1.35, ampa_weak_boost=3.0, nmda_weak_boost=5.5, ampa_weak_K=0.025), 1.60, False),
        ("E4: HighHenn(1.9x)+OU0.9+Wk(3.5/6.5)", dict(I_bg_e=7.05, i_noise_std=0.9, pv_scale=0.15, ast_th_hz=20.0, ampa_gain=1.15, nmda_gain=1.30, ampa_weak_boost=3.5, nmda_weak_boost=6.5, ampa_weak_K=0.030), 1.90, False),
        ("E5: ZeroPV(.00)+OU1.4+Wk(3.0/5.5)",    dict(I_bg_e=7.00, i_noise_std=1.4, pv_scale=0.00, ast_th_hz=20.0, ampa_gain=1.25, nmda_gain=1.40, ampa_weak_boost=3.0, nmda_weak_boost=5.5, ampa_weak_K=0.025), 1.0, False),
        ("E6: Lift(7.15)+OU1.6+Wk(4.0/7.0)PV20", dict(I_bg_e=7.15, i_noise_std=1.6, pv_scale=0.20, ast_th_hz=22.0, ampa_gain=1.20, nmda_gain=1.35, ampa_weak_boost=4.0, nmda_weak_boost=7.0, ampa_weak_K=0.030), 1.0, False),
    ]

    results_list = []
    for tag, kov, sc, dec in screens:
        rec, _ = eval_screen(tag, kw_ov=kov, span_scale=sc, do_decomp=dec)
        results_list.append(rec)

    out = dict(
        experiment="Exp27_Unified_Rule_Minimal_HH_Core_Val10k",
        baselines=dict(mkn2=strip_private(r_m2), mkn3=strip_private(r_m3), mkn3_cache=strip_private(r_mc)),
        screens=results_list,
    )
    with open("results/step2_exp27_unified_core_val10k.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved results/step2_exp27_unified_core_val10k.json")


if __name__ == "__main__":
    main()
