"""Experiment 26b: Silent-Target (Z0%) Autopsy & Real Biophysical Rescue Sweep on Minimal HH Core.

Root-cause catch from Exp 26:
  - `base_kw_exp13_anchor()` had `i_noise_std = 2.2`, `pv_scale = 0.60`, `ast_beta = 0.35`, `ast_th_hz = 4.5`.
  - Exp 26 screens S2-S6 accidentally SLASHED `i_noise_std` from 2.2 -> 0.30-0.55 (turning off stochastic
    resonance!) and RAISED `pv_scale` from 0.60 -> 0.72-0.78 while leaving `ast_th_hz = 4.5` (causing
    astrocytes to clamp `fr_rel_s -> 0.30` and slash synaptic gain by 70% when `I_bg_e` rose!).

This script reloads the frozen 80k Minimal HH Core checkpoint (`results/exp26_minimal_core_80k.npz`) with ZERO
retraining and runs:
  1. Exact Silent-Target Weight Autopsy: decomposes the 21.04% silent Val tokens into:
       (a) Zero synaptic weight on all active channels (unseen / w_prune killed) vs.
       (b) Positive synaptic weight (subthreshold / PV / astrocyte suppressed!).
  2. Real biophysical screens (B0-B8) in the TRUE direction:
       - Lower PV (`0.35, 0.25, 0.20, 0.00`), higher `ast_th_hz` (`18-30 Hz`),
       - Stronger cortical stochastic resonance (`i_noise_std = 2.8 - 4.0`),
       - Weak-synapse AMPA/NMDA boost,
       - Non-negative unigram `i_exc` (`clip(i_exc, 0, ...)`, NEVER driving rare words negative!).

Usage:
  PYTHONPATH=.:src .venv/bin/python -u experiments/exp26b_silent_target_rescue.py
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

    print("=" * 148)
    print("EXP 26b: SILENT-TARGET (Z0%) AUTOPSY & TRUE BIOPHYSICAL RESCUE SWEEP ON MINIMAL HH CORE (Val 10k, 64 stories)")
    print("=" * 148)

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
    l23_sheet = MorphogenCorticalSheet(vocab_size=256, p_col=16, n_grp=32, dt=0.10, seed=seed, use_morphogens=True, use_critical_period=True)
    l5 = FiveAreaHHCortex(
        vocab_size=256, p_ltm=64, dt=0.10, seed=seed,
        use_stm=False, use_conj_tri=True, use_conj_4g=True, use_semantic=False,
        allow_unk_conj=True, allow_bos=True, use_item256=True, boundary_circuit=True,
        p_tri_mc=p_post, p_4g_mc=p_ant, structural_conj=True, w_nascent_tri=1.00, w_nascent_4g=0.50,
        extra_stm_ch=256, n_branches=10,
    )
    C, mc_ibg = build_disjoint_minicolumn_code(256, p_ltm=64, hetero_span=0.85, seed=seed)
    l5.word_ltm_codes = C
    l5.mc_ibg = mx.array(mc_ibg)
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

    # Pre-index W_np for instant weight autopsy: shape (p_ltm, n_pre_5, NE_MC) -> (n_pre_5, 4096)
    W_np = np.array(z["W_5area"], dtype=np.float32).reshape(l5.p_ltm, l5.n_pre_5, NE_MC).transpose(1, 0, 2).reshape(l5.n_pre_5, -1)
    # Average synaptic weight from each presynaptic channel into each word's 16 target E cells: (n_pre_5, 256)
    c_l1 = np.maximum(C.sum(axis=1, keepdims=True), 1e-6)
    W_ch_word = (W_np @ C.T) / c_l1.T  # (n_pre_5, 256)
    # Specifically bigram weights W[0..255, word] and skip2 weights W[256..511, word]
    W_bi = W_ch_word[:256, :]
    print(f"  Loaded {CKPT_PATH} | W_bi > 0 fraction: {100.0 * (W_bi > 1e-6).mean():.2f}% | W_bi > 0.005 fraction: {100.0 * (W_bi > 0.005).mean():.2f}%")

    trained_mc_st = np.array(z["mc_st_5"], dtype=np.float32).copy()
    E_SLEN = 12 + 3 * l5.n_branches
    MC_SLEN = NE_MC * E_SLEN + (NI_MC + NI_DEND) * 4 + 1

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
    print(f"  Verified S0 defaults: I_bg_e={kw['I_bg_e']}, i_noise_std={kw['i_noise_std']}, pv_scale={kw['pv_scale']}, ast_beta={kw['ast_beta']}, ast_th_hz={kw['ast_th_hz']}\n")

    def run_chunk_core(word_ids: np.ndarray, kw_ov: dict | None = None, collect_drv: bool = False):
        k = kw if kw_ov is None else {**kw, **kw_ov}
        word_ids = np.asarray(word_ids, dtype=np.int32)
        W = len(word_ids)
        dt = 0.10; n_bins_w = 15; b_steps = 100; pre_start = 2; pre_bins = 8; teach_end = 13
        n_bins_tot = W * n_bins_w
        mat_l4 = 1.0; mat_l23 = 1.0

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

        l4_mx = l4.run_chunk(pw1, pw2, pw3, do_learn=False, mat_l4=mat_l4, n_bins_w=n_bins_w, word_clock=l5.word_clock, sync=False)
        sh_mx = l23_sheet.run_chunk(word_ids, maturity=mat_l23, n_bins_w=n_bins_w, pre_bins=pre_bins, teach_end=teach_end, sync=False)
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

        # Optional per-word total synaptic drive to target word during pre-window (bins 2..7)
        tgt_drv = None
        if collect_drv:
            pre_sum = delayed_pre.reshape(W, n_bins_w, l5.n_pre_5)[:, pre_start:pre_bins, :].sum(axis=1)  # (W, n_pre_5)
            # Compute drive specifically for each true target word_ids[wi]
            tgt_drv = np.einsum("wc,wc->w", pre_sum, W_ch_word[:, word_ids].T)  # (W,)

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
        return np.array(pred_spk, dtype=np.float32), tgt_drv

    chunk_size = 256

    def eval_screen(tag: str, i_exc_fn=None, kw_ov: dict | None = None, do_autopsy: bool = False):
        st_use = trained_mc_st.copy()
        preserve = (i_exc_fn is not None)
        if preserve:
            for g in range(l5.p_ltm):
                mc_off = g * MC_SLEN
                for i in range(NE_MC):
                    o = mc_off + i * E_SLEN + 7
                    st_use[o] = float(i_exc_fn(st_use[o]))
        l5.mc_st_5 = mx.array(st_use)
        mx.eval(l5.mc_st_5)
        l4.reset_state(reset_alloc=False)
        l23_sheet.reset_state()
        l5.reset_state(reset_weights=False, preserve_i_exc=preserve)

        t_ev = time.perf_counter()
        all_rs, all_drv = [], []
        for i in range(0, len(va_ids), chunk_size):
            ps, drv = run_chunk_core(va_ids[i:i + chunk_size], kw_ov=kw_ov, collect_drv=do_autopsy)
            _, rs = decode_reverse_cosine(ps, C)
            all_rs.append(rs)
            if do_autopsy: all_drv.append(drv)
        ev_s = time.perf_counter() - t_ev
        rs_all = np.concatenate(all_rs, axis=0)

        # Inspect final astrocyte pop rates across 64 minicolumns
        st_end = np.array(l5.mc_st_5, dtype=np.float32)
        ast_hz = np.array([st_end[g * MC_SLEN + NE_MC * E_SLEN + (NI_MC + NI_DEND) * 4] for g in range(l5.p_ltm)])
        k_eff = kw if kw_ov is None else {**kw, **kw_ov}
        fr_end = np.clip(1.0 - k_eff["ast_beta"] * (ast_hz - k_eff["ast_th_hz"]) / max(k_eff["ast_th_hz"], 0.5), 0.30, 1.0)

        probs = rate_scores_to_linear_probs(rs_all, eps=0.015)
        res = evaluate_predictions(probs, va_ids, va_sid, vocab, w2i, raw_scores=rs_all)
        b_m2 = paired_story_bootstrap(res, r_m2)
        b_m3 = paired_story_bootstrap(res, r_m3)

        # Also check eps sensitivity on exact same spikes (diagnostic only, headline stays eps=0.015)
        best_eps, best_eppl = 0.015, res["ppl"]
        for ep in (0.03, 0.06, 0.10, 0.15):
            r_ep = evaluate_predictions(rate_scores_to_linear_probs(rs_all, eps=ep), va_ids, va_sid, vocab, w2i, raw_scores=rs_all)
            if r_ep["ppl"] < best_eppl:
                best_eppl, best_eps = r_ep["ppl"], ep

        print(
            f"  [{tag:36s}] T1={res['top1']:5.2f}% T5={res['top5']:5.2f}% PPL={res['ppl']:5.2f} (NLL={res['nll']:.4f}) | "
            f"Z0={res['z0_pct']:5.2f}% ActPPL={res['active_ppl']:5.2f} SilNLL={res['silent_nll']:.2f} | "
            f"ΔMKN2={b_m2['delta_nll']:+.4f} {b_m2['ci95_nll']} | ΔMKN3={b_m3['delta_nll']:+.4f} {b_m3['ci95_nll']} | "
            f"Ast={ast_hz.mean():4.1f}Hz(fr={fr_end.mean():.2f}) | eps*={best_eps:.2f}->{best_eppl:5.2f}"
        )

        autopsy = None
        if do_autopsy:
            drv_all = np.concatenate(all_drv, axis=0)
            scored_mask = np.zeros(len(va_ids), dtype=bool)
            for t in range(1, len(va_ids)):
                if va_ids[t] not in (0, eos_id):
                    scored_mask[t] = True
            idx_sc = np.where(scored_mask)[0]
            tgt_sc = va_ids[idx_sc]
            rs_tgt = rs_all[idx_sc, tgt_sc]
            drv_tgt = drv_all[idx_sc]
            sil = (rs_tgt <= 0.0)
            act = ~sil
            n_tot = len(idx_sc); n_sil = int(sil.sum())
            sil_zero_w = int((sil & (drv_tgt <= 1e-6)).sum())
            sil_tiny_w = int((sil & (drv_tgt > 1e-6) & (drv_tgt <= 0.05)).sum())
            sil_mod_w  = int((sil & (drv_tgt > 0.05) & (drv_tgt <= 0.25)).sum())
            sil_big_w  = int((sil & (drv_tgt > 0.25)).sum())
            # Check how many zero-weight silent targets were ACTUALLY seen as bigrams in train!
            tr_bi_set = set()
            for t in range(1, len(tr_ids)):
                tr_bi_set.add((int(tr_ids[t - 1]), int(tr_ids[t])))
            sil_idx = idx_sc[sil]
            sil_zw_idx = idx_sc[sil & (drv_tgt <= 1e-6)]
            zw_seen_in_tr = sum(1 for t in sil_zw_idx if (int(va_ids[t - 1]), int(va_ids[t])) in tr_bi_set)
            autopsy = dict(
                n_scored=n_tot, n_silent=n_sil, z0_pct=round(100.0 * n_sil / n_tot, 2),
                sil_zero_drv=sil_zero_w, sil_zero_drv_pct=round(100.0 * sil_zero_w / n_sil, 1),
                sil_zero_drv_seen_in_train=zw_seen_in_tr,
                sil_tiny_drv_0_to_0p05=sil_tiny_w,
                sil_mod_drv_0p05_to_0p25=sil_mod_w,
                sil_big_drv_gt_0p25=sil_big_w,
                act_mean_drv=round(float(drv_tgt[act].mean()), 4),
                sil_mean_drv=round(float(drv_tgt[sil].mean()), 4),
            )
            print("\n  === SILENT-TARGET (Z0%) AUTOPSY ON S0 ===")
            print(f"    Total scored: {n_tot} | Silent (0 spk): {n_sil} ({100*n_sil/n_tot:.2f}%)")
            print(f"    -> ZERO synaptic drive (W==0 on all active ch): {sil_zero_w} ({100*sil_zero_w/n_sil:.1f}% of silent; {zw_seen_in_tr} WERE seen in Train -> pruned/under-trained!)")
            print(f"    -> TINY drive (0 < drv <= 0.05)               : {sil_tiny_w} ({100*sil_tiny_w/n_sil:.1f}% of silent)")
            print(f"    -> MODERATE drive (0.05 < drv <= 0.25)        : {sil_mod_w} ({100*sil_mod_w/n_sil:.1f}% of silent)")
            print(f"    -> STRONG drive (drv > 0.25, blocked by PV/th): {sil_big_w} ({100*sil_big_w/n_sil:.1f}% of silent)")
            print(f"    -> Mean target drive: Active={drv_tgt[act].mean():.4f} vs Silent={drv_tgt[sil].mean():.4f}\n")

        return dict(tag=tag, metrics=strip_private(res), vs_mkn2=b_m2, vs_mkn3=b_m3, best_eps=best_eps, best_eps_ppl=best_eppl, ast_hz=round(float(ast_hz.mean()), 2), fr_end=round(float(fr_end.mean()), 3), autopsy=autopsy), res

    screens = [
        ("B0: S0 Anchor (OU=2.2,PV.60,Ast4.5)",  None, None, True),
        ("B1: SoftPV(.25)+AstTh18 (OU=2.2)",     None, dict(pv_scale=0.25, ast_th_hz=18.0), False),
        ("B2: ZeroPV(.00)+AstTh18 (OU=2.2)",     None, dict(pv_scale=0.00, ast_th_hz=18.0), False),
        ("B3: StochRes OU=3.4 + PV.35 + Ast18",  None, dict(i_noise_std=3.4, pv_scale=0.35, ast_th_hz=18.0), False),
        ("B4: Lift Ibg=7.25 + OU=3.2 + PV.25",   None, dict(I_bg_e=7.25, i_noise_std=3.2, pv_scale=0.25, ast_th_hz=20.0), False),
        ("B5: WeakBoost(1.8/3.2)+PV.25+OU=2.8",  None, dict(I_bg_e=7.05, i_noise_std=2.8, pv_scale=0.25, ast_th_hz=20.0, ampa_gain=1.75, nmda_gain=2.00, ampa_weak_boost=1.80, nmda_weak_boost=3.20), False),
        ("B6: Pos i_exc>=0 + PV.25 + OU=3.0",    lambda x: max(0.0, min(2.0, 0.8 * x)), dict(I_bg_e=7.00, i_noise_std=3.0, pv_scale=0.25, ast_th_hz=20.0, ampa_weak_boost=1.60, nmda_weak_boost=2.80), False),
        ("B7: Shift+i_exc + OU=3.5 + PV.20",     lambda x: max(0.0, min(2.2, 0.6 * x + 0.50)), dict(I_bg_e=7.05, i_noise_std=3.5, pv_scale=0.20, ast_th_hz=25.0, ampa_gain=1.65, nmda_gain=1.90, ampa_weak_boost=1.80, nmda_weak_boost=3.00), False),
        ("B8: Spont Ibg=7.6 + OU=3.8 + PV.20",   lambda x: max(0.0, min(1.5, 0.5 * x)), dict(I_bg_e=7.60, i_noise_std=3.8, pv_scale=0.20, ast_th_hz=30.0, ampa_gain=1.55, nmda_gain=1.75), False),
    ]

    out_list = []
    for tag, fn, kov, aut in screens:
        rec, _ = eval_screen(tag, i_exc_fn=fn, kw_ov=kov, do_autopsy=aut)
        out_list.append(rec)

    out = dict(
        experiment="Exp26b_Silent_Target_Autopsy_And_Rescue",
        baselines=dict(mkn2=strip_private(r_m2), mkn3=strip_private(r_m3), mkn3_cache=strip_private(r_mc)),
        screens=out_list,
    )
    with open("results/step2_exp26b_silent_rescue_val10k.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved results/step2_exp26b_silent_rescue_val10k.json")


if __name__ == "__main__":
    main()
