"""Experiment 28g: Unshunted Linear Dendrite (g_sd = 2.5-5x, low ampa/nmda = 0.15-0.55) + Auto-Calibrated Buzsaki Ladder.

Directly targets the exact 8-bin autopsy discovery from Exp 28f (K4):
  - K4 solved the silent-target tail (Z0 dropped to 10.99%; [0.005..0.015] Z0 = 3.0%) and hit PPL = 39.39 (new Val 10k record!).
  - 73% (+0.2168 / +0.2976 nats = -8 full PPL points!) of K4's remaining gap to Raw Drive (30.66) was PURE TOP-END
    DENDRITIC SHUNTING: ampa_gain=3.5 pushed g_syn(P=0.03) >> g_quiet_d=0.165, saturating Vd at P=0.03 and crushing
    mean P_HH([0.40..1.00]) from 0.696 down to 0.272!

Physics Fix (100% pure dt = 0.10 ms multi-compartment HH, zero softmax, zero baseline subtraction):
  - Lower ampa_gain / nmda_gain by 5x-15x (0.15..0.55) so g_syn stays BELOW dendritic shunting saturation (g_quiet_d=0.165)
    from P=0.002 all the way to P=0.70!
  - Raise physiological axial conductance g_sd by 2.5x-5.0x so unshunted dendritic EPSPs drive the soma across a 20 nA
    dynamic range!
  - Auto-probe exact W=0 rheobase I_rheo(g_sd, ou) in 0.2s, then install a Buzsaki lognormal 16-cell ladder stepping down
    from I_rheo to (I_rheo - span_lo) so P=0.002 recruits 1-2 sentinel cells while P=0.70 recruits all 16 cleanly!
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
    print("EXP 28g: UNSHUNTED LINEAR DENDRITE (g_sd=2.5-5x, low ampa/nmda) + BUZSAKI LOGNORMAL LADDER ON LAW-1 CORE (Raw = 30.66)")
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

    def find_exact_rheobase(gsc: float, ou: float) -> float:
        """0.3s Metal probe: tests 64 I_bg levels in parallel on MC 0 (W=0) and returns highest I_bg with < 0.01 spk."""
        # Expected rheobase scales ~linearly with g_sd_tot * 13 mV: ~9.8 at gsc=1.0 -> ~9.8 + (gsc-1)*10.5
        i_est = 9.8 + (gsc - 1.0) * 11.0
        i_grid = np.linspace(i_est - 6.0, i_est + 10.0, NE_MC, dtype=np.float32)
        ibg = np.zeros((l5.p_ltm, NE_MC + NI_MC), dtype=np.float32)
        ibg[0, :NE_MC] = i_grid - i_est
        l5.mc_ibg = mx.array(ibg.reshape(-1))
        l5.reset_state(reset_weights=False, preserve_i_exc=False)
        W_s = 12; n_bins_w = 15; b_steps = 100; pre_start = 2; pre_bins = 8; teach_end = 13
        raw_pre = np.zeros((W_s * n_bins_w, l5.n_pre_5), dtype=np.float32)
        packed = l5._pack_sparse_active(
            raw_pre, W_s, n_bins_w, pre_start, pre_bins, do_learn=False,
            eta_max=0.0, eta_min=0.004, cons_tau_s=300.0, cons_inc=0.0,
            di_fam_gated=False, fam_tau_s=600.0, fam_inc=0.18, unk_rel=0.25, di_4g_scale=0.35,
        )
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
            inputs=[
                l5.lut, iprm, mx.array(fprm), l5.mc_st_5, W_zero, mx.zeros((1,), dtype=mx.float32), l5.mc_ibg, l5.di_prm_het, mx.zeros((W_s, l5.n_ltm_e), dtype=mx.float32),
                mx.array(bin_cnt), mx.array(bin_ch.reshape(-1)), mx.array(bin_br.reshape(-1)), mx.array(bin_val.reshape(-1)), mx.array(bin_di_drv),
                mx.array(w_cnt), mx.array(w_ch.reshape(-1)), mx.array(w_br.reshape(-1)), mx.array(w_val.reshape(-1)), mx.array(w_eta.reshape(-1)), mx.array(w_mat.reshape(-1)),
            ],
            grid=(l5.p_ltm * TG_MC, 1, 1), threadgroup=(TG_MC, 1, 1),
            template=[("NE_MC", NE_MC), ("NI_MC", NI_MC), ("NI_DEND", NI_DEND), ("TG_MC", TG_MC),
                      ("P_LTM", l5.p_ltm), ("NPRE", l5.n_pre_5), ("MAX_ACT", MAX_ACT_BIN), ("MAX_ELIG", MAX_ELIG_W), ("LEARN", 0)],
            output_shapes=[l5.mc_st_5.shape, (1,), (1,), (W_s, l5.n_ltm_e), (W_s, l5.n_ltm_e), (W_s, l5.n_ltm_e)],
            output_dtypes=[mx.float32] * 6,
        )
        ps = np.array(out[3], dtype=np.float32)[2:, :NE_MC].mean(axis=0)
        # First index where spontaneous spikes exceed 0.02
        above = np.where(ps > 0.02)[0]
        i_rheo = float(i_grid[max(0, int(above[0]) - 1)]) if len(above) > 0 else float(i_grid[-1])
        return i_rheo

    # Pre-probe exact rheobases!
    for gsc in (2.5, 3.5, 5.0):
        ir = find_exact_rheobase(gsc, 1.0)
        print(f"  Auto-probed exact W=0 rheobase at g_sd={gsc:.1f}x, OU=1.0 -> I_rheo = {ir:.2f} nA")
    print("")

    def install_ladder(ladder_16: np.ndarray) -> float:
        I_mean = float(np.mean(ladder_16))
        ibg = mc_ibg_base.copy().reshape(l5.p_ltm, NE_MC + NI_MC)
        for m in range(16):
            ibg[4 * m : 4 * m + 4, :NE_MC] = float(ladder_16[m]) - I_mean
        l5.mc_ibg = mx.array(ibg.reshape(-1))
        mx.eval(l5.mc_ibg)
        return I_mean

    p_raw_cache = [None]

    def eval_unshunted(tag: str, gsc: float, span_lo: float, top_off: float, exp_p: float,
                       ou: float, ag: float, ng: float, pv: float, wk_a: float = 0.0, wk_n: float = 0.0,
                       uni_amp: float = 3.0, w_di: float = 0.045, print_bins: bool = True):
        i_rheo = find_exact_rheobase(gsc, ou)
        # Asymmetric Buzsaki lognormal ladder: u in [0..1], rung[m] = (i_rheo + top_off) - span_lo * ((1 - u)^exp_p)
        u = np.linspace(0.0, 1.0, 16)
        ladder = (i_rheo + top_off) - span_lo * np.power(1.0 - u, exp_p)
        I_mean = install_ladder(ladder)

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
            if need_drv:
                pre_s = delayed_pre.reshape(W, n_bins_w, l5.n_pre_5)[:, pre_start:pre_bins, :].sum(axis=1)
                pre_s[:, ch_uni] /= max(uni_amp, 1e-6)
                all_drv.append(pre_s @ W_ch_word)

            packed = l5._pack_sparse_active(
                delayed_pre, W, n_bins_w, pre_start, pre_bins, do_learn=False,
                eta_max=0.0, eta_min=0.004, cons_tau_s=300.0, cons_inc=0.0,
                di_fam_gated=True, fam_tau_s=600.0, fam_inc=0.18, unk_rel=0.25, di_4g_scale=0.35,
            )
            bin_cnt, bin_ch, bin_br, bin_val, bin_di_drv, w_cnt, w_ch, w_br, w_val, w_eta, w_mat = packed
            fprm = np.array([
                dt, np.exp(-dt / SYN_PARAMS.tau_AMPA), np.exp(-dt / 30.0), np.exp(-dt / SYN_PARAMS.tau_GABA),
                0.0012 * (512.0 / NE_MC) * pv, 0.0080 * (128.0 / NI_MC) * pv,
                I_mean, 0.14, 13.8, 0.52, 1.60, 1.00,
                ag, ng, 0.0, 50.0, dt / 1000.0,
                6.0, 0.02, 0.0, 0.0, 0.0, 0.0, -16.5, 6.5, -34.0, 2.5,
                0.074 * gsc, 0.092 * gsc, 0.068 * gsc, 0.72, 0.045,
                0.28, ou, 1.0, 0.06, 0.15,
                0.055, w_di, np.exp(-dt / 15.0),
                0.75, 1.35, wk_a, 0.018, 0.115,
                wk_n, 0.0, 0.075, 0.068 * gsc, 0.006, 1.15, 0.65,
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
        for ep in (0.003, 0.008, 0.015, 0.03, 0.06):
            rt = evaluate_predictions(rate_scores_to_linear_probs(rs_all, eps=ep), va_ids, va_sid, vocab, w2i, raw_scores=rs_all)
            if rt["ppl"] < best_eppl: best_eppl, best_ep = rt["ppl"], ep

        ev_s = time.perf_counter() - t0
        print(
            f"  [{tag:36s}] Ir={i_rheo:4.1f} sum={mean_sum:5.1f} | T1={res['top1']:5.2f}% T5={res['top5']:5.2f}% | "
            f"PPL={res['ppl']:5.2f} (NLL={res['nll']:.4f}) Z0={res['z0_pct']:5.2f}% Act={res['active_ppl']:5.2f} | "
            f"ΔMKN2={b_m2['delta_nll']:+.4f} {b_m2['ci95_nll']} | ΔMKN3={b_m3['delta_nll']:+.4f} | ep*={best_ep:.3f}->{best_eppl:5.2f} ({len(va_ids)/ev_s:.0f}w/s)"
        )

        if print_bins:
            p_raw = p_raw_cache[0]
            scored = [t for t in range(1, len(va_ids)) if va_ids[t] not in (0, eos_id)]
            idx_t = np.array(scored, dtype=np.int32)
            tgt = va_ids[idx_t]
            pr_t, ph_t, rs_t = p_raw[idx_t, tgt], p_hh[idx_t, tgt], rs_all[idx_t, tgt]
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
                print(f"    [{b0:6.4f},{b1:6.4f}) | P_raw={pr_t[m].mean():.5f} P_HH={ph_t[m].mean():.5f} | ΔNLL*f={contrib:+.4f} | Z0={z0b:5.1f}%")
            print(f"    TOTAL ΔNLL (HH - Raw) = {tot_dn:+.4f} nats\n")

        return dict(tag=tag, i_rheo=round(i_rheo, 2), mean_sum=round(mean_sum, 2), metrics=strip_private(res), vs_mkn2=b_m2, vs_mkn3=b_m3, best_ep=best_ep, best_eppl=best_eppl)

    screens = [
        # (tag, gsc, span_lo, top_off, exp_p, ou, ag, ng, pv, wk_a, wk_n, uni_amp, w_di, print_bins)
        ("U1: gsd=3.0x ag=.45/.45 NoWk span14", 3.0, 14.0, +0.10, 1.6, 1.2, 0.45, 0.45, 0.15, 0.0, 0.0, 2.5, 0.045, True),
        ("U2: gsd=3.5x ag=.35/.35 NoWk span18", 3.5, 18.0, +0.20, 1.8, 1.2, 0.35, 0.35, 0.10, 0.0, 0.0, 3.0, 0.045, True),
        ("U3: gsd=5.0x ag=.22/.22 NoWk span26", 5.0, 26.0, +0.20, 1.8, 1.4, 0.22, 0.22, 0.10, 0.0, 0.0, 3.0, 0.045, True),
        ("U4: gsd=3.5x ag=.50/.50 Wk1/1.5 sp22",3.5, 22.0, +0.15, 1.8, 1.2, 0.50, 0.50, 0.20, 1.0, 1.5, 3.0, 0.050, True),
        ("U5: gsd=5.0x ag=.32/.32 Wk1/1.5 sp32",5.0, 32.0, +0.25, 2.0, 1.4, 0.32, 0.32, 0.15, 1.0, 1.5, 3.5, 0.050, True),
        ("U6: gsd=2.5x ag=.70/.70 PV.30 sp16",  2.5, 16.0, +0.15, 1.7, 1.2, 0.70, 0.70, 0.30, 0.8, 1.2, 2.5, 0.050, False),
    ]
    out_list = [eval_unshunted(*s) for s in screens]
    out = dict(experiment="Exp28g_Unshunted_Buzsaki_Val10k", baselines=dict(mkn2=strip_private(r_m2), mkn3=strip_private(r_m3)), screens=out_list)
    with open("results/step2_exp28g_unshunted_val10k.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved results/step2_exp28g_unshunted_val10k.json")


if __name__ == "__main__":
    main()
