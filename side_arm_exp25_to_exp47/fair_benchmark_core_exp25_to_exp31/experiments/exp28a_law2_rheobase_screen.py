"""Exp 28a: 2.5-Minute Law 2 Validation on Frozen Exp 27 Checkpoint (`results/exp27_unified_core_80k.npz`).

Tests the exact Metal HH rheobase discovery (`I_rheo ≈ 10.2 nA` at `OU = 0.8`, vs legacy `I_bg = 6.8 nA` which sat
3.4 nA below rheobase and silenced all `w < 0.16`!).
Goal: verify that moving the 16-cell Henneman ladder up to the TRUE rheobase edge (`[6.8..10.2]` / `[7.4..10.3]`)
collapses `Z0%` from `38.0% -> < 2%` and closes the ENTIRE HH spike transfer gap (`55.27 -> ~38.4` Raw Drive floor!)
with ZERO unselective wrong-word noise flood (`Ast` low, `T1` preserved/improved!).
"""
import time
import numpy as np
import mlx.core as mx

from hh_cortex_lm.benchmark import (
    load_fair_splits,
    ModifiedKneserNeyLM,
    evaluate_predictions,
    rate_scores_to_linear_probs,
)
from hh_cortex_lm.laminar_morphogen_cortex import L4MorphogenGranularSheet
from hh_cortex_lm.cortex_5area import (
    FiveAreaHHCortex, _LTM11_SPARSE_KERNEL, NE_MC, NI_MC, NI_DEND, TG_MC, MAX_ACT_BIN, MAX_ELIG_W,
)
from hh_cortex_lm.neurons import SYN_PARAMS
from experiments.exp04_code_sparsity_graded import decode_reverse_cosine
from experiments.exp08_disjoint_calibrated_hh import build_disjoint_minicolumn_code
from experiments.exp14_calibrated_sst_consolidation import base_kw_exp13_anchor

CKPT_PATH = "results/exp27_unified_core_80k.npz"


def main():
    sp = load_fair_splits(80000, 10000, 20000, vocab_size=256)
    va_ids, va_sid, vocab, w2i = sp["val_ids"], sp["val_story_ids"], sp["vocab"], sp["w2i"]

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
        ampa_weak_boost=0.0, ampa_weak_K=0.022, nmda_weak_boost=0.0,
        w_prune=0.0, eta_min=0.004, cons_tau_s=300.0, cons_inc=0.025, uni_amp=0.80,
    )

    E_SLEN = 12 + 3 * l5.n_branches
    MC_SLEN = NE_MC * E_SLEN + (NI_MC + NI_DEND) * 4 + 1
    ibg_norm = mc_ibg_base.copy().reshape(l5.p_ltm, NE_MC + NI_MC)
    # Normalize E-cell ladder from [-0.85, +0.85] -> [-1.0, +1.0]
    e_unit = np.clip(ibg_norm[:, :NE_MC] / 0.85, -1.0, 1.0)

    def run_val(tag: str, I_lo: float, I_hi: float, ou: float, pv: float, ampa_g: float = 1.40, nmda_g: float = 1.50, wk_a: float = 0.0, wk_n: float = 0.0):
        I_mid = 0.5 * (I_lo + I_hi)
        I_half = 0.5 * (I_hi - I_lo)
        ibg = ibg_norm.copy()
        ibg[:, :NE_MC] = e_unit * I_half
        l5.mc_ibg = mx.array(ibg.reshape(-1))
        l4.reset_state(reset_alloc=False)
        l5.reset_state(reset_weights=False, preserve_i_exc=False)

        k = {**kw, "I_bg_e": I_mid, "i_noise_std": ou, "pv_scale": pv, "ast_th_hz": 30.0,
             "ampa_gain": ampa_g, "nmda_gain": nmda_g, "ampa_weak_boost": wk_a, "nmda_weak_boost": wk_n}
        all_rs = []
        t0 = time.perf_counter()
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

            packed = l5._pack_sparse_active(
                delayed_pre, W, n_bins_w, pre_start, pre_bins, do_learn=False,
                eta_max=0.0, eta_min=0.004, cons_tau_s=300.0, cons_inc=0.025,
                di_fam_gated=True, fam_tau_s=600.0, fam_inc=0.18, unk_rel=0.25, di_4g_scale=0.35,
            )
            bin_cnt, bin_ch, bin_br, bin_val, bin_di_drv, w_cnt, w_ch, w_br, w_val, w_eta, w_mat = packed
            fprm = np.array([
                dt, np.exp(-dt / SYN_PARAMS.tau_AMPA), np.exp(-dt / 30.0), np.exp(-dt / SYN_PARAMS.tau_GABA),
                0.0012 * (512.0 / NE_MC) * k["pv_scale"], 0.0080 * (128.0 / NI_MC) * k["pv_scale"],
                k["I_bg_e"], 0.14, 13.8, 0.52, 1.60, 1.00,
                k["ampa_gain"], k["nmda_gain"], 0.35, k["ast_th_hz"], dt / 1000.0,
                6.0, 0.02, 0.0, 0.0, 0.0, 0.0, -16.5, 6.5, -34.0, 2.5,
                0.074, 0.092, 0.068, 0.72, 0.12, 0.28, k["i_noise_std"], 1.0, 0.06, 0.15,
                0.055, 0.032, np.exp(-dt / 15.0), 0.75, 1.35, k["ampa_weak_boost"], 0.022, 0.115,
                k["nmda_weak_boost"], 0.0, 0.075, 0.068, 0.006, 1.15, 0.65,
            ], dtype=np.float32)
            iprm = mx.array(np.array([W, b_steps, n_bins_w, pre_bins, teach_end, 7, pre_start, 4, -1], dtype=np.int32))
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
        rs_all = np.concatenate(all_rs, axis=0)
        st_end = np.array(l5.mc_st_5, dtype=np.float32)
        ast_hz = np.array([st_end[g * MC_SLEN + NE_MC * E_SLEN + (NI_MC + NI_DEND) * 4] for g in range(l5.p_ltm)])
        r015 = evaluate_predictions(rate_scores_to_linear_probs(rs_all, eps=0.015), va_ids, va_sid, vocab, w2i, raw_scores=rs_all)
        r003 = evaluate_predictions(rate_scores_to_linear_probs(rs_all, eps=0.003), va_ids, va_sid, vocab, w2i, raw_scores=rs_all)
        print(f"  [{tag:36s}] T1={r015['top1']:5.2f}% T5={r015['top5']:5.2f}% | eps=.015 PPL={r015['ppl']:5.2f} | eps=.003 PPL={r003['ppl']:5.2f} | Z0={r015['z0_pct']:5.2f}% ActPPL={r015['active_ppl']:5.2f} | Ast={ast_hz.mean():4.1f}Hz ({len(va_ids)/(time.perf_counter()-t0):.0f}w/s)")

    print("=== EXP 28a: LAW 2 RHEOBASE LADDER VALIDATION ON EXP 27 CHECKPOINT (Raw Drive Floor = 38.38) ===")
    run_val("L0: RheoLadder [6.8..10.2] OU=0.8 PV0",  6.8, 10.2, 0.8, 0.00)
    run_val("L1: RheoLadder [7.4..10.4] OU=0.8 PV0",  7.4, 10.4, 0.8, 0.00)
    run_val("L2: RheoLadder [7.0..10.3] OU=0.8 PV.15",7.0, 10.3, 0.8, 0.15)
    run_val("L3: RheoLadder [7.6..10.4] OU=1.2 PV.15",7.6, 10.4, 1.2, 0.15)
    run_val("L4: RheoLadder [6.8..10.2] OU=0.6 Wk1/2",6.8, 10.2, 0.6, 0.10, ampa_g=1.20, nmda_g=1.30, wk_a=1.0, wk_n=2.0)


if __name__ == "__main__":
    main()
