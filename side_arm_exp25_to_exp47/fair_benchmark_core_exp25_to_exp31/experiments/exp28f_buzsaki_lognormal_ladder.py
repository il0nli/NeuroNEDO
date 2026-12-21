"""Experiment 28f: Exact 8-Bin P_raw vs P_HH Calibration Autopsy + Buzsaki Lognormal Cortical Excitability Ladders.

On frozen Law-1 checkpoint (`results/exp28_law1_core_80k.npz`, Raw Drive PPL = 30.66, BEATING MKN-3 = 31.12!):
  1. Prints the exact 8-bin NLL breakdown comparing `P_raw` (30.66) vs `P_HH` (H4 anchor) across probability regimes
     [0..0.0005, 0.0005..0.002, 0.002..0.005, 0.005..0.015, 0.015..0.05, 0.05..0.15, 0.15..0.40, 0.40..1.0],
     pinpointing to 4 decimal places where every single nat of the 30.66 -> 40.4 gap lives!
  2. Tests Buzsaki-Mizuseki (2014) Asymmetric Lognormal Excitability Ladders across the 16 HH cells per word:
       - Top 1-3 sentinel cells right near rheobase (~9.6-10.1 nA) to capture P = 0.001..0.01 with tiny spike count,
       - Middle cells stepping across 7.0-9.2 nA for P = 0.01..0.15,
       - High-threshold cells down at 3.5-6.5 nA so P = 0.20..0.95 NEVER hits refractory saturation!
     Goal: match `P_HH(bin) ≈ P_raw(bin)` across all 3 decades of probability -> smash MKN-2 (35.30) & attack MKN-3 (31.12)
     using PURE positive discrete `dt = 0.10 ms` HH spikes (zero softmax, zero baseline subtraction!).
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
from experiments.exp14_calibrated_sst_consolidation import base_kw_exp13_anchor

CKPT_PATH = "results/exp28_law1_core_80k.npz"


def main():
    sp = load_fair_splits(80000, 10000, 20000, vocab_size=256)
    tr_ids, va_ids = sp["train_ids"], sp["val_ids"]
    va_sid, vocab, w2i, eos_id = sp["val_story_ids"], sp["vocab"], sp["w2i"], sp["eos_id"]

    print("=" * 155)
    print("EXP 28f: 8-BIN P_raw vs P_HH CALIBRATION AUTOPSY + BUZSAKI LOGNORMAL EXCITABILITY LADDERS (Val 10k, 64 stories)")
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
    mx.eval(l5.W_5area, l4.spine_src_mx, l4.spine_w_mx)

    W_np = np.array(z["W_5area"], dtype=np.float32).reshape(l5.p_ltm, l5.n_pre_5, NE_MC).transpose(1, 0, 2).reshape(l5.n_pre_5, -1)
    c_l1 = np.maximum(C.sum(axis=1, keepdims=True), 1e-6)
    W_ch_word = (W_np @ C.T) / c_l1.T

    # Map each minicolumn g (0..63) to its exact ladder rung m = g // 4 (0..15)!
    # Remember build_disjoint_minicolumn_code places rung m in minicolumns [4*m .. 4*m + 3]!
    def install_ladder(ladder_16: np.ndarray) -> float:
        """Install exact 16-rung baseline currents across the 16 minicolumn blocks; returns mean I_bg_e."""
        assert len(ladder_16) == 16
        I_mean = float(np.mean(ladder_16))
        ibg = mc_ibg_base.copy().reshape(l5.p_ltm, NE_MC + NI_MC)
        for m in range(16):
            ibg[4 * m : 4 * m + 4, :NE_MC] = float(ladder_16[m]) - I_mean
        l5.mc_ibg = mx.array(ibg.reshape(-1))
        mx.eval(l5.mc_ibg)
        return I_mean

    kw = base_kw_exp13_anchor()
    kw.update(
        tau_NMDA_ltm=30.0, dec_cut=6, dec1_amp=1.8, dec2_amp=1.4, tri_amp=1.9, g4_amp=1.8,
        ampa_gain=2.80, nmda_gain=3.00, us_v_half=-16.5, us_v_beta=6.5,
        g_sd_basal=0.074, g_sd_obl=0.092, g_sd_api=0.068, g_sd_9=0.068,
        w_max=0.52, w_max_obl=0.72, w_max_api=0.045,
        I_bg_e=8.00, I_teach=13.8, burst_th=7,
        eta_skip2=0.75, eta_tri=1.60, eta_4g=1.35, eta_distal=1.00,
        exc_spk_scale=0.060, exc_v_scale=0.15, eta_exc=0.0, exc_max=0.0, exc_min=0.0,
        w_conj_to_di=0.055, w_di_to_basal=0.040, tau_GABA_basal=15.0,
        di_fam_gated=True, di_het=True, unk_rel=0.25,
        tri_rule_mode=5, cascade_c0=3.0, alpha_bas_hebb=0.075, alpha_tri_hebb=0.115,
        ampa_weak_boost=0.0, ampa_weak_K=0.022, nmda_weak_boost=0.0,
        w_prune=0.0, eta_min=0.004, cons_tau_s=300.0, cons_inc=0.0, uni_amp=1.0,
        ast_beta=0.0, ast_th_hz=50.0, pv_scale=0.25,
    )

    p_raw_cache = [None]

    def eval_ladder(tag: str, ladder_16: np.ndarray, ou: float, ag: float, ng: float, pv: float,
                    wk_a: float = 0.0, wk_n: float = 0.0, wk_K: float = 0.020, uni_amp: float = 2.0,
                    w_di: float = 0.040, print_bins: bool = False):
        I_mean = install_ladder(ladder_16)
        k = {**kw, "I_bg_e": I_mean, "i_noise_std": ou, "ampa_gain": ag, "nmda_gain": ng, "pv_scale": pv,
             "ampa_weak_boost": wk_a, "nmda_weak_boost": wk_n, "ampa_weak_K": wk_K, "uni_amp": uni_amp, "w_di_to_basal": w_di}
        l4.reset_state(reset_alloc=False)
        l5.reset_state(reset_weights=False, preserve_i_exc=False)

        t0 = time.perf_counter()
        all_rs, all_drv = [], []
        need_drv = (p_raw_cache[0] is None)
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
            dec1 = np.exp(-np.arange(n_bins_w, dtype=np.float32) * 10.0 / 90.0) * k["dec1_amp"]; dec1[6:] = 0.0
            dec2 = np.exp(-np.arange(n_bins_w, dtype=np.float32) * 10.0 / 120.0) * k["dec2_amp"]; dec2[6:] = 0.0
            dec_u = np.full(n_bins_w, k["uni_amp"], dtype=np.float32); dec_u[6:] = 0.0
            for wi in range(W):
                b0 = wi * n_bins_w; p1_i, p2_i = int(pw1[wi]), int(pw2[wi])
                if 0 <= p1_i < 256: raw_pre[b0:b0 + n_bins_w, p1_i] = dec1
                if 0 <= p2_i < 256: raw_pre[b0:b0 + n_bins_w, 256 + p2_i] = dec2
                if bos_arr[wi] > 0.05: raw_pre[b0:b0 + 6, ch_bos] = bos_arr[wi] * 1.4
                raw_pre[b0:b0 + n_bins_w, ch_uni] = dec_u
            raw_pre[:, l5.ch_tri_0:l5.ch_tri_1] = np.clip(l4_rates[:, :l4.n_post] / 60.0, 0.0, 2.0) * k["tri_amp"]
            raw_pre[:, l5.ch_4g_0:l5.ch_4g_1]   = np.clip(l4_rates[:, l4.n_post:] / 50.0, 0.0, 2.0) * k["g4_amp"]

            delayed_pre = np.empty_like(raw_pre)
            delayed_pre[:2] = l5.delay_tail_5; delayed_pre[2:] = raw_pre[:-2]; l5.delay_tail_5 = raw_pre[-2:].copy()
            if need_drv:
                pre_s = delayed_pre.reshape(W, n_bins_w, l5.n_pre_5)[:, pre_start:pre_bins, :].sum(axis=1)
                # Use unit uni_amp=1.0 for canonical raw drive reference (30.66)
                pre_s[:, ch_uni] /= max(k["uni_amp"], 1e-6)
                all_drv.append(pre_s @ W_ch_word)

            packed = l5._pack_sparse_active(
                delayed_pre, W, n_bins_w, pre_start, pre_bins, do_learn=False,
                eta_max=0.0, eta_min=0.004, cons_tau_s=300.0, cons_inc=0.0,
                di_fam_gated=True, fam_tau_s=600.0, fam_inc=0.18, unk_rel=0.25, di_4g_scale=0.35,
            )
            bin_cnt, bin_ch, bin_br, bin_val, bin_di_drv, w_cnt, w_ch, w_br, w_val, w_eta, w_mat = packed
            fprm = np.array([
                dt, np.exp(-dt / SYN_PARAMS.tau_AMPA), np.exp(-dt / 30.0), np.exp(-dt / SYN_PARAMS.tau_GABA),
                0.0012 * (512.0 / NE_MC) * k["pv_scale"], 0.0080 * (128.0 / NI_MC) * k["pv_scale"],
                k["I_bg_e"], 0.14, 13.8, 0.52, 1.60, 1.00,
                k["ampa_gain"], k["nmda_gain"], 0.0, 50.0, dt / 1000.0,
                6.0, 0.02, 0.0, 0.0, 0.0, 0.0, -16.5, 6.5, -34.0, 2.5,
                k["g_sd_basal"], k["g_sd_obl"], k["g_sd_api"], 0.72, 0.045,
                0.28, k["i_noise_std"], 1.0, 0.06, 0.15,
                k["w_conj_to_di"], k["w_di_to_basal"], np.exp(-dt / 15.0),
                0.75, 1.35, k["ampa_weak_boost"], k["ampa_weak_K"], 0.115,
                k["nmda_weak_boost"], 0.0, 0.075, k["g_sd_9"], 0.006, 1.15, 0.65,
            ], dtype=np.float32)
            iprm = mx.array(np.array([W, b_steps, n_bins_w, pre_bins, teach_end, 7, pre_start, 5, -1], dtype=np.int32))
            out = _LTM11_SPARSE_KERNEL(
                inputs=[
                    l5.lut, iprm, mx.array(fprm), l5.mc_st_5, l5.W_5area, mx.zeros((1,), dtype=mx.float32), l5.mc_ibg, l5.di_prm_het, mx.array(C[word_ids]),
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
            _, rs = decode_reverse_cosine(np.array(pred_spk, dtype=np.float32), C)
            all_rs.append(rs)

        if need_drv:
            drv_all = np.concatenate(all_drv, axis=0)
            p_raw_cache[0] = rate_scores_to_linear_probs(drv_all, eps=0.001)

        rs_all = np.concatenate(all_rs, axis=0)
        mean_sum = float(rs_all[:, 1:].sum(axis=1).mean())
        p_hh = rate_scores_to_linear_probs(rs_all, eps=0.015)
        res = evaluate_predictions(p_hh, va_ids, va_sid, vocab, w2i, raw_scores=rs_all)
        b_m2 = paired_story_bootstrap(res, r_m2)
        b_m3 = paired_story_bootstrap(res, r_m3)

        best_ep, best_eppl = 0.015, res["ppl"]
        for ep in (0.005, 0.015, 0.03, 0.06, 0.12):
            rt = evaluate_predictions(rate_scores_to_linear_probs(rs_all, eps=ep), va_ids, va_sid, vocab, w2i, raw_scores=rs_all)
            if rt["ppl"] < best_eppl: best_eppl, best_ep = rt["ppl"], ep

        ev_s = time.perf_counter() - t0
        print(
            f"  [{tag:36s}] sum={mean_sum:5.1f} | T1={res['top1']:5.2f}% T5={res['top5']:5.2f}% | "
            f"PPL={res['ppl']:5.2f} (NLL={res['nll']:.4f}) Z0={res['z0_pct']:5.2f}% Act={res['active_ppl']:5.2f} | "
            f"ΔMKN2={b_m2['delta_nll']:+.4f} {b_m2['ci95_nll']} | ΔMKN3={b_m3['delta_nll']:+.4f} | ep*={best_ep:.3f}->{best_eppl:5.2f} ({len(va_ids)/ev_s:.0f}w/s)"
        )

        if print_bins:
            p_raw = p_raw_cache[0]
            scored = [t for t in range(1, len(va_ids)) if va_ids[t] not in (0, eos_id)]
            idx_t = np.array(scored, dtype=np.int32)
            tgt = va_ids[idx_t]
            pr_t = p_raw[idx_t, tgt]
            ph_t = p_hh[idx_t, tgt]
            rs_t = rs_all[idx_t, tgt]
            edges = [0.0, 0.0005, 0.002, 0.005, 0.015, 0.05, 0.15, 0.40, 1.01]
            print("\n  === 8-BIN EXACT CALIBRATION AUTOPSY (P_raw [30.66] vs P_HH) ===")
            print(f"    {'P_raw bin':16s} | {'N (%Val)':11s} | {'mean P_raw':10s} | {'mean P_HH':10s} | {'NLL_raw':7s} | {'NLL_HH':7s} | {'ΔNLL*frac':9s} | {'Z0%':6s}")
            tot_dn = 0.0
            for b0, b1 in zip(edges[:-1], edges[1:]):
                m = (pr_t >= b0) & (pr_t < b1)
                cnt = int(m.sum())
                if cnt == 0: continue
                fr = cnt / len(idx_t)
                n_r = float(-np.log(np.maximum(pr_t[m], 1e-12)).mean())
                n_h = float(-np.log(np.maximum(ph_t[m], 1e-12)).mean())
                contrib = (n_h - n_r) * fr
                tot_dn += contrib
                z0b = 100.0 * float((rs_t[m] <= 0.0).mean())
                print(f"    [{b0:6.4f},{b1:6.4f}) | {cnt:4d} ({100*fr:4.1f}%) | {pr_t[m].mean():10.5f} | {ph_t[m].mean():10.5f} | {n_r:7.3f} | {n_h:7.3f} | {contrib:+9.4f} | {z0b:5.1f}%")
            print(f"    TOTAL ΔNLL (HH - Raw) = {tot_dn:+.4f} nats\n")

        return dict(tag=tag, mean_sum=round(mean_sum, 2), metrics=strip_private(res), vs_mkn2=b_m2, vs_mkn3=b_m3, best_ep=best_ep, best_eppl=best_eppl)

    # 1) H4 Anchor + 8-Bin Autopsy!
    lad_h4 = np.linspace(7.15, 8.85, 16)
    # 2) Buzsaki Lognormal Ladder A: 2 sentinels near 9.8, wide tail down to 3.5 so winners NEVER saturate!
    lad_buzA = np.array([3.5, 4.2, 4.9, 5.5, 6.1, 6.6, 7.1, 7.5, 7.9, 8.3, 8.6, 8.9, 9.2, 9.5, 9.8, 10.1])
    # 3) Buzsaki Lognormal Ladder B: sharper sentinel + steeper high-threshold half [2.0 .. 10.0]
    lad_buzB = np.array([2.0, 3.0, 4.0, 4.8, 5.6, 6.2, 6.8, 7.3, 7.8, 8.2, 8.6, 9.0, 9.3, 9.6, 9.85, 10.05])
    # 4) Buzsaki Lognormal Ladder C: 3 ultra-sensitive sentinels + moderate core [4.5 .. 10.1]
    lad_buzC = np.array([4.5, 5.2, 5.8, 6.3, 6.8, 7.2, 7.6, 8.0, 8.4, 8.8, 9.1, 9.4, 9.65, 9.85, 10.0, 10.15])
    # 5) Buzsaki Lognormal Ladder D: very steep high-threshold [1.0 .. 10.0] + higher gain so P=0.50 recruits all 16 cleanly!
    lad_buzD = np.array([1.0, 2.2, 3.3, 4.3, 5.2, 6.0, 6.7, 7.3, 7.9, 8.4, 8.8, 9.2, 9.5, 9.75, 9.95, 10.10])

    screens = [
        ("K0: H4 Anchor + 8-BIN AUTOPSY",       lad_h4,   1.6, 3.20, 3.50, 0.25, 1.5, 2.5, 0.025, 1.0, 0.040, True),
        ("K1: Buzsaki-A [3.5..10.1] g=2.2/2.4", lad_buzA, 1.2, 2.20, 2.40, 0.20, 1.5, 2.5, 0.020, 3.0, 0.045, True),
        ("K2: Buzsaki-B [2.0..10.05] g=2.8/3.0",lad_buzB, 1.0, 2.80, 3.00, 0.15, 2.0, 3.5, 0.018, 3.5, 0.045, False),
        ("K3: Buzsaki-C [4.5..10.15] g=1.8/2.0",lad_buzC, 1.0, 1.80, 2.00, 0.15, 2.0, 3.5, 0.018, 3.0, 0.045, False),
        ("K4: Buzsaki-D [1.0..10.1] g=3.5/4.0", lad_buzD, 1.0, 3.50, 4.00, 0.10, 2.0, 3.5, 0.018, 4.0, 0.050, True),
        ("K5: Buzsaki-B NoWk g=2.5/2.8 OU=1.4", lad_buzB, 1.4, 2.50, 2.80, 0.25, 0.0, 0.0, 0.020, 3.0, 0.045, False),
    ]

    out_list = [eval_ladder(*s) for s in screens]
    out = dict(experiment="Exp28f_Buzsaki_Lognormal_Val10k", baselines=dict(mkn2=strip_private(r_m2), mkn3=strip_private(r_m3)), screens=out_list)
    with open("results/step2_exp28f_buzsaki_val10k.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved results/step2_exp28f_buzsaki_val10k.json")


if __name__ == "__main__":
    main()
