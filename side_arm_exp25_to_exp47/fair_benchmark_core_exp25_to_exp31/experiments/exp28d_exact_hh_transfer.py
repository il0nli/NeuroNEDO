"""Experiment 28d: Zero-Noise Pacemaker E/I-Balanced vs High-Gain Sub-Rheobase HH Transfer on Frozen Law-1 Core.

Tested on `results/exp28_law1_core_80k.npz` (18,176 HH/PV/DI, Raw Drive PPL = 30.66, BEATING MKN-3 = 31.12!).
Tests TWO physics breakthroughs identified from Exp 28c:
  1. Regime A (Zero-Noise Deterministic Pacemaker + E/I Baseline Cancellation, OU = 0.0!):
       Exp 28c proved OU=0.6 at I_bg=10.8 created +7.0 rectified noise spikes across 200 wrong words.
       With OU = 0.0 and staggered ladder across 16 cells, every wrong word fires exact deterministic r_0
       (SD = 0.000!), eliminating rectified noise completely while turning tiny w > 0 into smooth phase-shifted spikes!
  2. Regime B (High-Gain Sub-Rheobase Pure Positive Spikes — ZERO baseline subtraction, r_0 = 0.00!):
       Exp 28 weights have sum_i W_bi = 0.52 (3x sparser conductance than Exp 26, Ast = 0.6 Hz at ampa=1.40).
       Raising ampa/nmda gain (2.5-4.5) + moderate weak-synapse boost + I_bg near sub-rheobase (7.8-9.2) keeps
       W=0 silent while lifting P = 0.005..0.05 targets over HH rheobase!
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

    print("=" * 150)
    print("EXP 28d: ZERO-NOISE PACEMAKER (OU=0) vs HIGH-GAIN SUB-RHEOBASE HH TRANSFER ON LAW-1 CORE (Raw Drive = 30.66)")
    print("=" * 150)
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

    kw = base_kw_exp13_anchor()
    kw.update(
        tau_NMDA_ltm=30.0, dec_cut=6, dec1_amp=1.8, dec2_amp=1.4, tri_amp=1.9, g4_amp=1.8,
        ampa_gain=1.40, nmda_gain=1.50, us_v_half=-16.5, us_v_beta=6.5,
        g_sd_basal=0.074, g_sd_obl=0.092, g_sd_api=0.068, g_sd_9=0.068,
        w_max=0.52, w_max_obl=0.72, w_max_api=0.045,
        I_bg_e=6.80, I_teach=13.8, burst_th=7,
        eta_skip2=0.75, eta_tri=1.60, eta_4g=1.35, eta_distal=1.00,
        exc_spk_scale=0.060, exc_v_scale=0.15, eta_exc=0.0, exc_max=0.0, exc_min=0.0,
        w_conj_to_di=0.055, w_di_to_basal=0.040, tau_GABA_basal=15.0,
        di_fam_gated=True, di_het=True, unk_rel=0.25,
        tri_rule_mode=5, cascade_c0=3.0, alpha_bas_hebb=0.075, alpha_tri_hebb=0.115,
        ampa_weak_boost=0.0, ampa_weak_K=0.022, nmda_weak_boost=0.0,
        w_prune=0.0, eta_min=0.004, cons_tau_s=300.0, cons_inc=0.0, uni_amp=1.0,
        ast_beta=0.0, ast_th_hz=50.0, pv_scale=0.0,
    )

    def make_fprm(k):
        dt = 0.10
        return np.array([
            dt, np.exp(-dt / SYN_PARAMS.tau_AMPA), np.exp(-dt / k["tau_NMDA_ltm"]), np.exp(-dt / SYN_PARAMS.tau_GABA),
            0.0012 * (512.0 / NE_MC) * k["pv_scale"], 0.0080 * (128.0 / NI_MC) * k["pv_scale"],
            k["I_bg_e"], 0.14, k["I_teach"], k["w_max"], k["eta_tri"], k["eta_distal"],
            k["ampa_gain"], k["nmda_gain"], k["ast_beta"], k["ast_th_hz"], dt / 1000.0,
            6.0, 0.02, 0.0, 0.0, 0.0, 0.0, -16.5, 6.5, -34.0, 2.5,
            k["g_sd_basal"], k["g_sd_obl"], k["g_sd_api"], k["w_max_obl"], k["w_max_api"],
            0.28, k["i_noise_std"], 1.0, 0.06, 0.15,
            k["w_conj_to_di"], k["w_di_to_basal"], np.exp(-dt / 15.0),
            0.75, 1.35, k["ampa_weak_boost"], k["ampa_weak_K"], 0.115,
            k["nmda_weak_boost"], 0.0, 0.075, k["g_sd_9"], 0.006, 1.15, 0.65,
        ], dtype=np.float32)

    def measure_r0(k):
        l5.reset_state(reset_weights=False, preserve_i_exc=False)
        W_s = 32; n_bins_w = 15; b_steps = 100; pre_start = 2; pre_bins = 8; teach_end = 13
        raw_pre = np.zeros((W_s * n_bins_w, l5.n_pre_5), dtype=np.float32)
        packed = l5._pack_sparse_active(
            raw_pre, W_s, n_bins_w, pre_start, pre_bins, do_learn=False,
            eta_max=0.0, eta_min=0.004, cons_tau_s=300.0, cons_inc=0.0,
            di_fam_gated=False, fam_tau_s=600.0, fam_inc=0.18, unk_rel=0.25, di_4g_scale=0.35,
        )
        bin_cnt, bin_ch, bin_br, bin_val, bin_di_drv, w_cnt, w_ch, w_br, w_val, w_eta, w_mat = packed
        iprm = mx.array(np.array([W_s, b_steps, n_bins_w, pre_bins, teach_end, 7, pre_start, 5, -1], dtype=np.int32))
        out = _LTM11_SPARSE_KERNEL(
            inputs=[
                l5.lut, iprm, mx.array(make_fprm(k)), l5.mc_st_5, W_zero, mx.zeros((1,), dtype=mx.float32), l5.mc_ibg, l5.di_prm_het, mx.zeros((W_s, l5.n_ltm_e), dtype=mx.float32),
                mx.array(bin_cnt), mx.array(bin_ch.reshape(-1)), mx.array(bin_br.reshape(-1)), mx.array(bin_val.reshape(-1)), mx.array(bin_di_drv),
                mx.array(w_cnt), mx.array(w_ch.reshape(-1)), mx.array(w_br.reshape(-1)), mx.array(w_val.reshape(-1)), mx.array(w_eta.reshape(-1)), mx.array(w_mat.reshape(-1)),
            ],
            grid=(l5.p_ltm * TG_MC, 1, 1), threadgroup=(TG_MC, 1, 1),
            template=[("NE_MC", NE_MC), ("NI_MC", NI_MC), ("NI_DEND", NI_DEND), ("TG_MC", TG_MC),
                      ("P_LTM", l5.p_ltm), ("NPRE", l5.n_pre_5), ("MAX_ACT", MAX_ACT_BIN), ("MAX_ELIG", MAX_ELIG_W), ("LEARN", 0)],
            output_shapes=[l5.mc_st_5.shape, (1,), (1,), (W_s, l5.n_ltm_e), (W_s, l5.n_ltm_e), (W_s, l5.n_ltm_e)],
            output_dtypes=[mx.float32] * 6,
        )
        ps = np.array(out[3], dtype=np.float32)[4:]
        _, rs0 = decode_reverse_cosine(ps, C)
        return float(rs0.mean()), float(rs0.std())

    def eval_screen(tag: str, I_bg: float, span: float, ou: float, ag: float, ng: float, pv: float = 0.0, wk_a: float = 0.0, wk_n: float = 0.0, wk_K: float = 0.022, use_ei: bool = False):
        ibg = mc_ibg_base.copy().reshape(l5.p_ltm, NE_MC + NI_MC)
        ibg[:, :NE_MC] = np.clip(ibg[:, :NE_MC] / 0.85, -1.0, 1.0) * span
        l5.mc_ibg = mx.array(ibg.reshape(-1))
        k = {**kw, "I_bg_e": I_bg, "i_noise_std": ou, "ampa_gain": ag, "nmda_gain": ng, "pv_scale": pv,
             "ampa_weak_boost": wk_a, "nmda_weak_boost": wk_n, "ampa_weak_K": wk_K}

        r0, r0_sd = measure_r0(k) if use_ei else (0.0, 0.0)
        l4.reset_state(reset_alloc=False)
        l5.reset_state(reset_weights=False, preserve_i_exc=False)

        t0 = time.perf_counter()
        all_rs = []
        n_bins_w = 15; b_steps = 100; pre_start = 2; pre_bins = 8; teach_end = 13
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

            packed = l5._pack_sparse_active(
                delayed_pre, W, n_bins_w, pre_start, pre_bins, do_learn=False,
                eta_max=0.0, eta_min=0.004, cons_tau_s=300.0, cons_inc=0.0,
                di_fam_gated=True, fam_tau_s=600.0, fam_inc=0.18, unk_rel=0.25, di_4g_scale=0.35,
            )
            bin_cnt, bin_ch, bin_br, bin_val, bin_di_drv, w_cnt, w_ch, w_br, w_val, w_eta, w_mat = packed
            iprm = mx.array(np.array([W, b_steps, n_bins_w, pre_bins, teach_end, 7, pre_start, 5, -1], dtype=np.int32))
            out = _LTM11_SPARSE_KERNEL(
                inputs=[
                    l5.lut, iprm, mx.array(make_fprm(k)), l5.mc_st_5, l5.W_5area, mx.zeros((1,), dtype=mx.float32), l5.mc_ibg, l5.di_prm_het, mx.array(C[word_ids]),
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

        rs_all = np.concatenate(all_rs, axis=0)
        rs_use = np.maximum(0.0, rs_all - r0) if use_ei else rs_all
        res = evaluate_predictions(rate_scores_to_linear_probs(rs_use, eps=0.015), va_ids, va_sid, vocab, w2i, raw_scores=rs_use)
        b_m2 = paired_story_bootstrap(res, r_m2)
        b_m3 = paired_story_bootstrap(res, r_m3)
        best_ep, best_eppl = 0.015, res["ppl"]
        for ep in (0.002, 0.005, 0.015, 0.04, 0.08):
            rt = evaluate_predictions(rate_scores_to_linear_probs(rs_use, eps=ep), va_ids, va_sid, vocab, w2i, raw_scores=rs_use)
            if rt["ppl"] < best_eppl: best_eppl, best_ep = rt["ppl"], ep
        ev_s = time.perf_counter() - t0
        print(
            f"  [{tag:38s}] r0={r0:4.2f}({r0_sd:.2f}) | T1={res['top1']:5.2f}% T5={res['top5']:5.2f}% PPL={res['ppl']:5.2f} (NLL={res['nll']:.4f}) | "
            f"Z0={res['z0_pct']:5.2f}% ActPPL={res['active_ppl']:5.2f} | ΔMKN2={b_m2['delta_nll']:+.4f} {b_m2['ci95_nll']} | ΔMKN3={b_m3['delta_nll']:+.4f} | ep*={best_ep:.3f}->{best_eppl:5.2f} ({len(va_ids)/ev_s:.0f}w/s)"
        )
        return dict(tag=tag, r0=round(r0, 4), r0_sd=round(r0_sd, 4), metrics=strip_private(res), vs_mkn2=b_m2, vs_mkn3=b_m3, best_ep=best_ep, best_eppl=best_eppl)

    screens = [
        # Regime A: Zero-Noise Deterministic Pacemaker + E/I baseline subtraction
        ("H1: ZeroOU Pacemaker 10.8±.6 g=.6/.3", 10.80, 0.60, 0.0, 0.60, 0.30, 0.00, 0.0, 0.0, 0.022, True),
        ("H2: ZeroOU Pacemaker 11.2±.8 g=1.4/1.5",11.20, 0.80, 0.0, 1.40, 1.50, 0.00, 0.0, 0.0, 0.022, True),
        ("H3: ZeroOU Pacemaker 10.6±.5 g=1.0/.4",10.60, 0.50, 0.0, 1.00, 0.40, 0.00, 0.0, 0.0, 0.022, True),
        # Regime B: High-Gain Sub-Rheobase PURE POSITIVE SPIKES (ZERO subtraction!)
        ("H4: HiGain SubRheo 8.0±.85 g=3.2/3.5",  8.00, 0.85, 1.6, 3.20, 3.50, 0.25, 1.5, 2.5, 0.025, False),
        ("H5: HiGain SubRheo 8.6±.85 g=2.8/3.2",  8.60, 0.85, 1.2, 2.80, 3.20, 0.20, 2.5, 4.0, 0.025, False),
        ("H6: HiGain Clean 9.1±.60 OU.6 g=3/2.5", 9.10, 0.60, 0.6, 3.00, 2.50, 0.15, 2.0, 3.0, 0.025, False),
    ]
    out_list = [eval_screen(*s) for s in screens]
    out = dict(experiment="Exp28d_Exact_HH_Transfer_Val10k", baselines=dict(mkn2=strip_private(r_m2), mkn3=strip_private(r_m3)), screens=out_list)
    with open("results/step2_exp28d_hh_transfer_val10k.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved results/step2_exp28d_hh_transfer_val10k.json")


if __name__ == "__main__":
    main()
