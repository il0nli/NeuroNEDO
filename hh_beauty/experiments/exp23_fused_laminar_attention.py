"""Experiment 23: Fused 3-Lamina Morphogen-Patterned Cortex + Active "Word-Eating" Attention (16k & 80k).

Fuses our two independently verified breakthroughs into ONE unified continuous dt = 0.10 ms HH cortex:
  - Exp 22 (Staggered 3-Lamina Morphogen Cortex):
      * L4 (L4MorphogenGranularSheet): smooth tau_NMDA_L4(x): 20->46 ms, graded spine maturation,
        early critical-period closure, canonical sensory-evoked L4 -> L2/3 novelty gating.
      * L2/3 (MorphogenCorticalSheet + ATL-96/SemWM-96): smooth tau_NMDA_L23(x): 30->500 ms + g_CAN(x)
        + conserved axonal-budget paradigmatic hub + ripples, intermediate critical-period closure.
      * L5 (L5-Ant ATL-Pred-96 + L5-Post 64-mc Multi-Branch Predictive): top-down L5-Ant -> L1 apical
        feedback onto Branch 9, gentle basal consolidation, lifelong L1 apical & L5-Ant plasticity.
  - Exp 21 (Active "Word-Eating" Attention):
      * Convergent Thalamic/Striatal Input Gate: D1-Go/D2-NoGo + ACh Surprise converges with L4->L2/3
        structural novelty (`l23_gain = clip(striatal_gain * (0.72 + 0.42 * l4_nov), 0.05, 1.15)`).
      * Calibrated L5-Ant -> FEF/Pulvinar Covert Regressive Saccades (32 HH + 8 PV WTA on Metal,
        divisive contrast normalization, sacc_gain=0.55, recency_weight=0.14 so semantic resonance +
        Striatal salience beats 2-word recency and augments SemWM-96 cleanly!).

Usage:
  PYTHONPATH=.:src .venv/bin/python -u experiments/exp23_fused_laminar_attention.py --scale 16k
  PYTHONPATH=.:src .venv/bin/python -u experiments/exp23_fused_laminar_attention.py --scale 80k
"""

import argparse
import json
import os
import time
import numpy as np
import mlx.core as mx

from hh_cortex_lm.morphogen_cortex import MorphogenCorticalSheet
from hh_cortex_lm.hierarchical_atl import HierarchicalATL96, NE_H
from hh_cortex_lm.laminar_morphogen_cortex import (
    L4MorphogenGranularSheet,
    LaminarDevelopmentalClock,
)
from hh_cortex_lm.active_word_eater import ActiveWordEater
from hh_cortex_lm.cortex_5area import (
    FiveAreaHHCortex,
    _LTM11_SPARSE_KERNEL,
    NE_MC, NI_MC, NI_DEND, TG_MC, MAX_ACT_BIN, MAX_ELIG_W,
)
from hh_cortex_lm.neurons import SYN_PARAMS
from experiments.exp01_stm_ltm_plasticity import load_tinystories, COMMON_NAMES
from experiments.exp04_code_sparsity_graded import decode_reverse_cosine
from experiments.exp08_disjoint_calibrated_hh import build_disjoint_minicolumn_code
from experiments.exp10_thermometer_stm_16k import compute_exact_ceilings
from experiments.exp11_4area_conjunctive_hh import compute_trigram_ceiling
from experiments.exp14_calibrated_sst_consolidation import base_kw_exp13_anchor
from experiments.exp18_unified_morphogen_spines import PROBE_PASSAGE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", choices=("16k", "80k"), default="16k")
    args = ap.parse_args()

    is_80k = (args.scale == "80k")
    n_train, n_eval = (80000, 2500) if is_80k else (16000, 2500)
    p_post, p_ant = (96, 64) if is_80k else (64, 48)
    crit_l4, crit_l23_s, crit_l23_e = (10000, 2500, 22000) if is_80k else (4000, 1000, 8000)
    n_total = 3840 + 360 + 40 + 5376 + (p_post + p_ant) * 80

    print("=" * 140)
    print(f"EXP 23 ({args.scale.upper()}): FUSED 3-LAMINA MORPHOGEN CORTEX + ACTIVE 'WORD-EATING' ATTENTION ({n_total:,} HH/PV/DI)")
    print("=" * 140)

    ids, vocab, w2i = load_tinystories(max_tokens=n_train + n_eval, vocab_size=256)
    train_ids, eval_ids = ids[:n_train], ids[n_train:]
    ceil = compute_exact_ceilings(train_ids, eval_ids, len(vocab), w2i["<eos>"])
    ceil.update(compute_trigram_ceiling(train_ids, eval_ids, len(vocab), w2i["<eos>"]))
    print(
        f"  Corpus: {n_train:,} train + {n_eval:,} eval | "
        f"Bigram: T1={ceil['bigram_top1_pct']}% PPL={ceil['bigram_ppl']} | "
        f"Trigram: T1={ceil['trigram_top1_pct']}% PPL={ceil['trigram_ppl']}\n"
    )

    seed = 7
    l4 = L4MorphogenGranularSheet(p_post=p_post, p_ant=p_ant, dt=0.10, seed=seed + 101, use_l4_morphogens=True, crit_words=crit_l4)
    l23_sheet = MorphogenCorticalSheet(vocab_size=256, p_col=16, n_grp=32, dt=0.10, seed=seed, use_morphogens=True, use_critical_period=True)
    hatl = HierarchicalATL96(vocab_size=256, n_ant_ch=256, dt=0.10, seed=seed + 12)
    eater = ActiveWordEater(vocab_size=256, n_concept=NE_H, dt=0.10, seed=seed + 21)
    dev_clock = LaminarDevelopmentalClock(staggered=True, crit_l4=crit_l4, crit_l23_start=crit_l23_s, crit_l23_end=crit_l23_e)

    l5_cortex = FiveAreaHHCortex(
        vocab_size=256, p_ltm=64, dt=0.10, seed=seed,
        use_stm=False, use_conj_tri=True, use_conj_4g=True, use_semantic=False,
        allow_unk_conj=True, allow_bos=True, use_item256=True, boundary_circuit=True,
        p_tri_mc=p_post, p_4g_mc=p_ant, structural_conj=True, w_nascent_tri=1.00, w_nascent_4g=0.50,
        extra_stm_ch=704,  # 256 L2/3 Ant + 96 L2/3 SemWM + 96 L5-Ant->L1 + 256 FEF Re-Foveated Word channels!
    )
    C, mc_ibg = build_disjoint_minicolumn_code(256, p_ltm=64, hetero_span=0.85, seed=seed)
    l5_cortex.word_ltm_codes = C
    l5_cortex.mc_ibg = mx.array(mc_ibg)
    l5_cortex.reset_state(reset_weights=True)

    ch0 = l5_cortex.ch_bank_0
    ch_bos = ch0 + 512
    ch_wm_0, ch_wm_1 = ch0 + 513, ch0 + 513 + NE_H
    ch_pr_0, ch_pr_1 = ch_wm_1, ch_wm_1 + NE_H
    ch_sc_0, ch_sc_1 = ch_pr_1, ch_pr_1 + 256
    l5_cortex.ch2br[ch0 : ch0 + 256] = 8
    l5_cortex.ch2br[ch0 + 256 : ch0 + 512] = 9
    l5_cortex.ch2br[ch_bos] = 8
    l5_cortex.ch2br[ch_wm_0 : ch_wm_1] = 9
    l5_cortex.ch2br[ch_pr_0 : ch_pr_1] = 9
    l5_cortex.ch2br[ch_sc_0 : ch_sc_1] = 9

    kw = base_kw_exp13_anchor()
    kw.update(
        tau_NMDA_ltm=30.0, dec_cut=6, dec1_amp=1.8, dec2_amp=1.4, tri_amp=1.9, g4_amp=1.8,
        ampa_gain=1.40, nmda_gain=1.50, us_v_half=-16.5, us_v_beta=6.5,
        g_sd_basal=0.074, g_sd_obl=0.092, g_sd_api=0.060, g_sd_9=0.078,
        w_max=0.52, w_max_obl=0.68, w_max_api=0.28,
        I_bg_e=6.80, I_teach=13.8, burst_th=7,
        eta_skip2=0.75, eta_tri=1.60, eta_4g=1.35, eta_distal=2.80,
        exc_spk_scale=0.060, exc_v_scale=0.15, eta_exc=0.003,
        w_conj_to_di=0.055, w_di_to_basal=0.032, tau_GABA_basal=15.0,
        di_fam_gated=True, di_het=True, unk_rel=0.25,
        tri_rule_mode=2, alpha_tri_hebb=0.115,
        ampa_weak_boost=0.80, ampa_weak_K=0.022, nmda_weak_boost=1.60,
        w_prune=0.0015,
        eta_min=0.004, cons_tau_s=300.0, cons_inc=0.025,
    )

    def reset_online_state():
        l4.reset_state(reset_alloc=False)
        l23_sheet.reset_state()
        hatl.reset_state(reset_weights=False)
        eater.reset_state(reset_weights=False)
        l5_cortex.reset_state(reset_weights=False)

    def run_chunk_fused(
        word_ids: np.ndarray,
        do_learn: bool,
        words_seen: int,
        l4_to_l23_on: bool = True,
        sacc_gain: float = 0.55,
        g_l5_fb: float = 0.30,
        random_saccades: bool = False,
        return_sacc: bool = False,
    ):
        word_ids = np.asarray(word_ids, dtype=np.int32)
        W = len(word_ids)
        dt = 0.10; n_bins_w = 15; b_steps = 100; pre_start = 2; pre_bins = 8; teach_end = 13
        n_bins_tot = W * n_bins_w
        ds = dev_clock.state(words_seen)

        pw1_arr = np.empty(W, dtype=np.int32)
        pw2_arr = np.empty(W, dtype=np.int32)
        pw3_arr = np.empty(W, dtype=np.int32)
        bos_arr = np.zeros(W, dtype=np.float32)
        p1, p2, p3 = l5_cortex.prev_word_id, l5_cortex.prev2_word_id, l5_cortex.prev3_word_id
        bos_tr = l5_cortex.bos_trace
        bos_dec = float(np.exp(-(n_bins_w * 0.010) / 0.30))
        for wi in range(W):
            pw1_arr[wi] = p1
            pw2_arr[wi] = -1 if (p1 == 1) else p2
            pw3_arr[wi] = -1 if (p1 == 1 or p2 == 1) else p3
            bos_arr[wi] = bos_tr
            wc = int(word_ids[wi])
            p3, p2, p1 = p2, p1, wc
            bos_tr = 1.0 if (wc == 1) else (bos_tr * bos_dec)
        l5_cortex.prev_word_id, l5_cortex.prev2_word_id, l5_cortex.prev3_word_id = p1, p2, p3
        l5_cortex.bos_trace = bos_tr

        # 1. Convergent Thalamic / L2/3 Input Gate: Striatal D1/D2 + ACh Surprise x L4->L2/3 Structural Novelty!
        striatal_gains = eater.compute_eat_gains(word_ids, use_striatal_gate=True)
        l4_nov = l4.compute_l4_novelty_gate(word_ids, pw1_arr, pw2_arr)
        if l4_to_l23_on:
            # Mean-preserving convergent gate (0.86..1.14x): suppresses boilerplate without starving frequent protagonists (lily/timmy) below I_CAN threshold!
            eat_gains = np.clip(striatal_gains * (0.86 + 0.28 * l4_nov), 0.05, 1.15).astype(np.float32)
        else:
            eat_gains = striatal_gains

        # 2. CONCURRENT Metal Dispatch: L4 Morphogen Granular Sheet + L2/3 Morphogen Sheet!
        l4_mx = l4.run_chunk(
            pw1_arr, pw2_arr, pw3_arr, do_learn=do_learn,
            mat_l4=ds["mat_l4"], n_bins_w=n_bins_w, word_clock=l5_cortex.word_clock, sync=False,
        )
        sh_mx = l23_sheet.run_chunk(
            word_ids, maturity=ds["mat_l23"], n_bins_w=n_bins_w,
            pre_bins=pre_bins, teach_end=teach_end, sync=False, ext_word_gain=eat_gains,
        )
        mx.eval(l4.st, l4_mx, l23_sheet.st, sh_mx)
        l4_rates = np.array(l4_mx, dtype=np.float32)
        sh_flat = np.array(sh_mx, dtype=np.float32).reshape(n_bins_tot, 512)

        l5_cortex.conj_tri.alloc_has_unk[:] = l4.alloc_has_unk[:l4.n_post]
        l5_cortex.conj_4g.alloc_has_unk[:] = l4.alloc_has_unk[l4.n_post:]
        recycled_chs = []
        if l4.last_recycled_post:
            recycled_chs.extend(l5_cortex.ch_tri_0 + cid for cid in l4.last_recycled_post)
        if l4.last_recycled_ant:
            recycled_chs.extend(l5_cortex.ch_4g_0 + cid for cid in l4.last_recycled_ant)

        # 3. Fused L2/3 Paradigmatic ATL-96 + SemWM-96 & L5-Ant ATL-Pred-96 (staggered plasticity!)
        ant_pre = np.clip(np.maximum(0.0, sh_flat.reshape(W, n_bins_w, 512)[:, 2:8, 256:].mean(axis=1) - 2.0) / 12.0, 0.0, 1.3)
        _, wm_r, pred_r = hatl.run_chunk(
            word_ids, pw1_arr, pw2_arr, ant_pre, eat_gains,
            do_learn=do_learn, n_bins_w=n_bins_w, pre_bins=pre_bins, teach_end=teach_end,
            eta_sens=ds["eta_sens_l23"], eta_pred=ds["eta_pred_l5"],
        )

        # 4. L5-Ant -> FEF/Pulvinar Covert Regressive Saccades (semantic resonance + salience > 2-word recency!)
        pred_q = pred_r.reshape(W, n_bins_w, NE_H)[:, 2:8, :].mean(axis=1)
        W_sens_np = np.array(hatl.W_sens, dtype=np.float32).reshape(256, NE_H)
        sacc_w, sacc_v = eater.run_saccade_chunk(
            word_ids, eat_gains, pred_q, W_sens_np,
            eat_threshold=0.45, random_saccades=random_saccades, recency_weight=0.14,
        )

        # 5. L5-Post Multi-Branch Predictive Layer (receiving L4 + L2/3 + L5-Ant->L1 + FEF Re-Foveation!)
        raw_pre = np.zeros((n_bins_tot, l5_cortex.n_pre_5), dtype=np.float32)
        dec1 = np.exp(-np.arange(n_bins_w, dtype=np.float32) * 10.0 / 90.0) * kw["dec1_amp"]; dec1[6:] = 0.0
        dec2 = np.exp(-np.arange(n_bins_w, dtype=np.float32) * 10.0 / 120.0) * kw["dec2_amp"]; dec2[6:] = 0.0
        dec_sc = np.exp(-np.arange(n_bins_w, dtype=np.float32) * 10.0 / 80.0); dec_sc[6:] = 0.0
        for wi in range(W):
            b0 = wi * n_bins_w
            p1_i, p2_i = int(pw1_arr[wi]), int(pw2_arr[wi])
            if 0 <= p1_i < 256: raw_pre[b0:b0 + n_bins_w, p1_i] = dec1
            if 0 <= p2_i < 256: raw_pre[b0:b0 + n_bins_w, 256 + p2_i] = dec2
            if bos_arr[wi] > 0.05: raw_pre[b0:b0 + 6, ch_bos] = bos_arr[wi] * 1.2
            if sacc_gain > 0.0:
                for j in range(2):
                    sw = int(sacc_w[wi, j]); sv = float(sacc_v[wi, j])
                    if sw > 1 and sv > 0.05:
                        raw_pre[b0:b0 + 6, ch_sc_0 + sw] += dec_sc[:6] * sv * sacc_gain
                        h_u = W_sens_np[sw]
                        if h_u.max() > 0.02:
                            raw_pre[b0:b0 + 6, ch_wm_0:ch_wm_1] += (dec_sc[:6, None] * (h_u[None, :] / 0.16) * sv * 0.24 * sacc_gain)

        raw_pre[:, l5_cortex.ch_tri_0:l5_cortex.ch_tri_1] = np.clip(l4_rates[:, :l4.n_post] / 60.0, 0.0, 2.0) * kw["tri_amp"]
        raw_pre[:, l5_cortex.ch_4g_0:l5_cortex.ch_4g_1]   = np.clip(l4_rates[:, l4.n_post:] / 50.0, 0.0, 2.0) * kw["g4_amp"]
        raw_pre[:, ch0:ch0 + 256] = np.clip(np.maximum(0.0, sh_flat[:, :256] - 2.0) / 35.0, 0.0, 1.3)
        raw_pre[:, ch0 + 256:ch0 + 512] = np.clip(np.maximum(0.0, sh_flat[:, 256:] - 2.0) / 12.0, 0.0, 1.3)
        raw_pre[:, ch_wm_0:ch_wm_1] = np.clip(raw_pre[:, ch_wm_0:ch_wm_1] + np.clip(np.maximum(0.0, wm_r - 2.0) / 25.0, 0.0, 1.3) * 0.45, 0.0, 1.4)
        if g_l5_fb > 0.0:
            raw_pre[:, ch_pr_0:ch_pr_1] = np.clip(np.maximum(0.0, pred_r - 2.0) / 25.0, 0.0, 1.3) * g_l5_fb

        delayed_pre = np.empty_like(raw_pre)
        delayed_pre[:2] = l5_cortex.delay_tail_5
        delayed_pre[2:] = raw_pre[:-2]
        l5_cortex.delay_tail_5 = raw_pre[-2:].copy()

        eta_now = 0.020 * (1.35 - 0.35 * ds["mat_l23"]) * ds["l5_basal_mult"]
        eta_dist_eff = kw["eta_distal"] * ds["l5_apical_mult"] / max(0.5, ds["l5_basal_mult"])
        packed = l5_cortex._pack_sparse_active(
            delayed_pre, W, n_bins_w, pre_start, pre_bins, do_learn=do_learn,
            eta_max=eta_now, eta_min=kw["eta_min"], cons_tau_s=kw["cons_tau_s"], cons_inc=kw["cons_inc"],
            di_fam_gated=True, fam_tau_s=600.0, fam_inc=0.18, unk_rel=0.25, di_4g_scale=0.35,
        )
        bin_cnt, bin_ch, bin_br, bin_val, bin_di_drv, w_cnt, w_ch, w_br, w_val, w_eta, w_mat = packed
        targets = C[word_ids]
        fprm = np.array([
            dt, np.exp(-dt / SYN_PARAMS.tau_AMPA), np.exp(-dt / kw["tau_NMDA_ltm"]), np.exp(-dt / SYN_PARAMS.tau_GABA),
            0.0012 * (512.0 / NE_MC) * kw["pv_scale"], 0.0080 * (128.0 / NI_MC) * kw["pv_scale"],
            kw["I_bg_e"], 0.14, kw["I_teach"], kw["w_max"], kw["eta_tri"], eta_dist_eff,
            kw["ampa_gain"], kw["nmda_gain"], kw["ast_beta"], kw["ast_th_hz"], dt / 1000.0,
            6.0, 0.02, 0.0, kw["eta_exc"], kw["exc_max"], kw["exc_min"],
            kw["us_v_half"], kw["us_v_beta"], kw["soma_v_half"], kw["soma_v_beta"],
            kw["g_sd_basal"], kw["g_sd_obl"], kw["g_sd_api"], kw["w_max_obl"], kw["w_max_api"],
            kw["spk_scale"], kw["i_noise_std"], 1.0, kw["exc_spk_scale"], kw["exc_v_scale"],
            kw["w_conj_to_di"], kw["w_di_to_basal"], np.exp(-dt / kw["tau_GABA_basal"]),
            kw["eta_skip2"], kw["eta_4g"], kw["ampa_weak_boost"], kw["ampa_weak_K"], kw["alpha_tri_hebb"],
            kw["nmda_weak_boost"], kw["w_prune"], 0.05,
            kw["g_sd_9"], 0.006, 1.15, 0.65,
        ], dtype=np.float32)
        iprm = mx.array(np.array([W, b_steps, n_bins_w, pre_bins, teach_end, int(kw["burst_th"]), pre_start, 2, -1], dtype=np.int32))
        w_out_shape = l5_cortex.W_5area.shape if do_learn else (1,)
        p9_dummy = mx.zeros((1,), dtype=mx.float32)
        out = _LTM11_SPARSE_KERNEL(
            inputs=[
                l5_cortex.lut, iprm, mx.array(fprm), l5_cortex.mc_st_5, l5_cortex.W_5area, p9_dummy,
                l5_cortex.mc_ibg, l5_cortex.di_prm_het, mx.array(targets),
                mx.array(bin_cnt), mx.array(bin_ch.reshape(-1)), mx.array(bin_br.reshape(-1)), mx.array(bin_val.reshape(-1)), mx.array(bin_di_drv),
                mx.array(w_cnt), mx.array(w_ch.reshape(-1)), mx.array(w_br.reshape(-1)), mx.array(w_val.reshape(-1)), mx.array(w_eta.reshape(-1)), mx.array(w_mat.reshape(-1)),
            ],
            grid=(l5_cortex.p_ltm * TG_MC, 1, 1), threadgroup=(TG_MC, 1, 1),
            template=[("NE_MC", NE_MC), ("NI_MC", NI_MC), ("NI_DEND", NI_DEND), ("TG_MC", TG_MC),
                      ("P_LTM", l5_cortex.p_ltm), ("NPRE", l5_cortex.n_pre_5), ("MAX_ACT", MAX_ACT_BIN), ("MAX_ELIG", MAX_ELIG_W), ("LEARN", 1 if do_learn else 0)],
            output_shapes=[l5_cortex.mc_st_5.shape, w_out_shape, (1,), (W, l5_cortex.n_ltm_e), (W, l5_cortex.n_ltm_e), (W, l5_cortex.n_ltm_e)],
            output_dtypes=[mx.float32] * 6,
        )
        l5_cortex.mc_st_5, W_new, _, pred_spk, teach_spk, _ = out
        if do_learn:
            if recycled_chs:
                m_np = np.ones((1, l5_cortex.n_pre_5, 1), dtype=np.float32)
                m_np[0, recycled_chs, 0] = 0.0
                W_new = (W_new.reshape(l5_cortex.p_ltm, l5_cortex.n_pre_5, NE_MC) * mx.array(m_np)).reshape(-1)
            l5_cortex.W_5area = W_new
        mx.eval(l5_cortex.mc_st_5, l5_cortex.W_5area, pred_spk, teach_spk)
        ps_np = np.array(pred_spk, dtype=np.float32)
        ts_np = np.array(teach_spk, dtype=np.float32)

        if do_learn:
            _, rs = decode_reverse_cosine(ps_np, C)
            # Three-factor Dopaminergic RPE updates for Striatal Go/NoGo + Pulvinar W_pulv!
            eater.update_three_factor_plasticity(word_ids, eat_gains, rs, sacc_w, sacc_v, pred_q, W_sens_np, eat_threshold=0.45)
            # Inter-chunk 30 ms Sharp-Wave Ripple Replay in L2/3 ATL-96!
            p_a, p_b, p_w = [], [], []
            for wi in range(W):
                obs = int(word_ids[wi])
                if obs <= 1 or eat_gains[wi] < 0.25:
                    continue
                sc = rs[wi].copy(); sc[0] = -1e9; sc[1] = -1e9
                pred_w = int(np.argmax(sc))
                if pred_w > 1 and pred_w != obs and sc[pred_w] > 0.15:
                    p_a.append(pred_w); p_b.append(obs); p_w.append(float(eat_gains[wi]))
            if p_a:
                hatl.run_ripple_replay(
                    np.array(p_a, dtype=np.int32), np.array(p_b, dtype=np.int32),
                    np.array(p_w, dtype=np.float32), eta_rip=ds["eta_rip_l23"],
                )

        if return_sacc:
            return ps_np, eat_gains, sacc_w, sacc_v
        return ps_np, ts_np

    # 1. Online Developmental Training
    t0 = time.perf_counter()
    chunk_size = 256
    t_b = t_p = t_f = t_n = 0
    for i in range(0, len(train_ids), chunk_size):
        chunk = train_ids[i:i + chunk_size]
        _, ts = run_chunk_fused(chunk, do_learn=True, words_seen=i, l4_to_l23_on=True, sacc_gain=0.55)
        tg = C[chunk] > 0.5
        t_b += int(((ts >= kw["burst_th"]) & tg).sum()); t_p += int(tg.sum())
        t_f += int(((ts >= kw["burst_th"]) & (~tg)).sum()); t_n += int((~tg).sum())
        if is_80k and (i + len(chunk)) % 20480 == 0:
            el = time.perf_counter() - t0
            print(f"    ... {i+len(chunk):,}/{n_train:,} words ({(i+len(chunk))/el:.1f} w/s) | L4={l4.n_allocated_post}/{l4.n_allocated_ant} | Ovfl={l5_cortex.overflow_bins}/{l5_cortex.overflow_elig}")

    t_tr = time.perf_counter() - t0
    wps = len(train_ids) / t_tr
    b_pct = 100.0 * t_b / max(1, t_p)
    fp_pct = 100.0 * t_f / max(1, t_n)
    W_np = np.array(l5_cortex.W_5area, dtype=np.float32)
    l5_pruned = 100.0 * float((W_np == 0.0).mean())
    print(
        f"  Training done: {len(train_ids):,} words in {t_tr:.1f}s ({wps:.1f} w/s) | "
        f"Burst={b_pct:.2f}%/FP={fp_pct:.5f}% | L4={l4.n_allocated_post}Post/{l4.n_allocated_ant}Ant | "
        f"L5 Pruned={l5_pruned:.1f}% | Ovfl={l5_cortex.overflow_bins}/{l5_cortex.overflow_elig} maxAct={l5_cortex.max_act_seen}"
    )

    # Test 1: Striatal Gate Selectivity
    ent_ws = [w for w in ["lily", "mia", "girl", "timmy", "boy", "dog", "cat", "park", "store"] if w in w2i]
    fun_ws = [w for w in ["the", "a", "and", "to", "was", "upon", "time", "there"] if w in w2i]
    ent_g = [float(0.55 * np.clip(0.55 + eater.g_d1[w2i[w]] - eater.g_d2[w2i[w]], 0.05, 1.25) + 0.45 * eater.pe_bar[w2i[w]]) for w in ent_ws]
    fun_g = [float(0.55 * np.clip(0.55 + eater.g_d1[w2i[w]] - eater.g_d2[w2i[w]], 0.05, 1.25) + 0.45 * eater.pe_bar[w2i[w]]) for w in fun_ws]
    print(f"\n  --- Test 1: Convergent Striatal D1/D2 + ACh Gate Selectivity (Zero Word Labels!) ---")
    print(f"    Mean Gate Drive: Entities = {np.mean(ent_g):.3f}  vs  Function = {np.mean(fun_g):.3f}  (Selectivity Δ = {np.mean(ent_g)-np.mean(fun_g):+.3f})")

    # Test 2: Live FEF-LookBack Trace on Lily/Park/Dog Story
    print("\n  --- Test 2: Live Fused 'Word-Eating' & Covert Regressive Saccade Trace ---")
    reset_online_state()
    _ = run_chunk_fused(np.append(eval_ids[:256], w2i["<eos>"]), do_learn=False, words_seen=n_train, sacc_gain=0.55)
    p_ids = np.array([w2i[w] for w in PROBE_PASSAGE if w in w2i], dtype=np.int32)
    ps_p, eg_p, sw_p, sv_p = run_chunk_fused(p_ids, do_learn=False, words_seen=n_train, sacc_gain=0.55, return_sacc=True)
    _, rs_p = decode_reverse_cosine(ps_p, C)
    sacc_trace = []
    for t, wid in enumerate(p_ids):
        eaten = "EAT" if eg_p[t] >= 0.45 else "   "
        looks = [f"{vocab[int(sw_p[t,j])]}({sv_p[t,j]:.2f})" for j in range(2) if sw_p[t, j] > 1]
        sc = rs_p[t].copy(); sc[0] = -1e9
        top3 = [vocab[int(j)] for j in np.argsort(-sc)[:3]]
        rk = (1 + int(np.sum(sc[1:] > sc[wid]))) if t > 0 else None
        sacc_trace.append(dict(step=t, word=vocab[wid], eat_gain=round(float(eg_p[t]), 2), eaten=bool(eg_p[t] >= 0.45), looked_back=looks, rank=rk, top3=top3))
        if t in (0, 7, 8, 10, 11, 15, 17, 21, 22, 27, 29, 31):
            print(f"    {t:2d} {vocab[wid]:7s} [{eaten} g={eg_p[t]:.2f}] FEF-LookBack={str(looks):28s} | rk={str(rk):>3s} top3={top3}")

    # Test 3: End-to-End Benchmark + Causal Ablations
    print(f"\n  --- Test 3: End-to-End {args.scale.upper()}/2.5k Benchmark & Causal Ablations ---")
    eos_id = w2i["<eos>"]
    amap = l4.post_alloc_map
    ext_names = list(dict.fromkeys(list(COMMON_NAMES) + ["timmy", "tim", "tom", "sam", "max", "ben", "lily", "mia", "lucy", "anna", "emma"]))
    name_ids = [w2i[w] for w in ext_names if w in w2i]

    def eval_arm(tag: str, l4_to_l23_on: bool = True, sacc_gain: float = 0.55, g_l5_fb: float = 0.30, rand_sacc: bool = False) -> dict:
        reset_online_state()
        t_ev = time.perf_counter()
        all_rate = []
        for i in range(0, len(eval_ids), chunk_size):
            ps, _ = run_chunk_fused(
                eval_ids[i:i + chunk_size], do_learn=False, words_seen=n_train,
                l4_to_l23_on=l4_to_l23_on, sacc_gain=sacc_gain, g_l5_fb=g_l5_fb, random_saccades=rand_sacc,
            )
            _, rs = decode_reverse_cosine(ps, C)
            all_rate.append(rs)
        ev_wps = len(eval_ids) / (time.perf_counter() - t_ev)
        rs_all = np.concatenate(all_rate, axis=0)

        t1_l, t5_l, nll_l, kt_nll = [], [], [], []
        pron_pair_l, pron_pair_m, pron_pair_f, pron_cued_l, pron_uncued_l, name_l = [], [], [], [], [], []
        w_he, w_she = w2i.get("he", -1), w2i.get("she", -1)
        w_his, w_him, w_her = w2i.get("his", -1), w2i.get("him", -1), w2i.get("her", -1)
        m_cues = {w2i[w] for w in ("timmy", "boy") if w in w2i}
        f_cues = {w2i[w] for w in ("lily", "girl") if w in w2i}
        seen_story = set(); last_nm = {}
        for t in range(1, len(eval_ids)):
            wid = int(eval_ids[t])
            if wid == eos_id: last_nm.clear(); seen_story.clear(); continue
            if wid == 0: continue
            sc = rs_all[t].copy(); sc[0] = -1e9
            better = int(np.sum(sc[1:] > sc[wid]))
            tied = int(np.sum(sc[1:] == sc[wid])) - 1
            rk = 1.0 + better + 0.5 * max(0, tied)
            t1_l.append(1.0 if rk <= 1.0 else 0.0); t5_l.append(1.0 if rk <= 5.0 else 0.0)
            rs_v = np.maximum(rs_all[t, 1:], 0.0) + 0.015
            nll = -float(np.log(rs_v[wid - 1] / rs_v.sum()))
            nll_l.append(nll)
            p1, p2 = int(eval_ids[t - 1]), (int(eval_ids[t - 2]) if t >= 2 else -1)
            if p1 > 1 and p2 > 1 and ((p1, p2) in amap): kt_nll.append(nll)
            tgt_sc = cmp_sc = None; is_male_p = None
            if wid == w_he and w_she >= 0: tgt_sc, cmp_sc, is_male_p = float(sc[w_he]), float(sc[w_she]), True
            elif wid == w_she and w_he >= 0: tgt_sc, cmp_sc, is_male_p = float(sc[w_she]), float(sc[w_he]), False
            elif wid == w_his and w_her >= 0: tgt_sc, cmp_sc, is_male_p = float(sc[w_his]), float(sc[w_her]), True
            elif wid == w_him and w_her >= 0: tgt_sc, cmp_sc, is_male_p = float(sc[w_him]), float(sc[w_her]), True
            elif wid == w_her and w_his >= 0:
                nxt_w = vocab[int(eval_ids[t + 1])] if t + 1 < len(eval_ids) else "<eos>"
                is_obj = nxt_w in ("<eos>", "and", "to", "in", "on", "with", "that", "was", "so", "for", "at", "up", "away", "out", "down")
                cmp_id = w_him if (is_obj and w_him >= 0) else w_his
                tgt_sc, cmp_sc, is_male_p = float(sc[w_her]), float(sc[cmp_id]), False
            if tgt_sc is not None:
                ok = 1.0 if tgt_sc > cmp_sc else (0.5 if tgt_sc == cmp_sc else 0.0)
                pron_pair_l.append(ok)
                if is_male_p: pron_pair_m.append(ok)
                else: pron_pair_f.append(ok)
                has_m = bool(seen_story & m_cues); has_f = bool(seen_story & f_cues)
                if has_m ^ has_f: pron_cued_l.append(ok)
                else: pron_uncued_l.append(ok)
            seen_story.add(wid)
            if wid in name_ids:
                if wid in last_nm and (t - last_nm[wid]) >= 10:
                    oth = [j for j in name_ids if j != wid]
                    name_l.append(float((np.sum(sc[wid] > sc[oth]) + 0.5 * np.sum(sc[wid] == sc[oth])) / len(oth)))
                last_nm[wid] = t

        # Dynamic in-vocab counterbalanced Rare-Name Gender Transfer Probe
        f_rare = [n for n in ("mia", "anna", "lucy") if n in w2i][:2]
        m_rare = [n for n in ("sam", "jack", "tom", "max") if n in w2i][:2]
        frames = [
            ("once upon a time there was a little {role} named {nm} went to the park and", ("she", "he")),
            ("once upon a time there was a little {role} named {nm} was so happy that",    ("she", "he")),
            ("one day {nm} went to the park and played with",                              ("her", "his")),
            ("one day {nm} saw a big dog and",                                             ("she", "he")),
            ("{nm} was very happy and",                                                    ("she", "he")),
            ("{nm} played with",                                                           ("her", "his")),
        ]
        rx_l, rx_m = [], []
        for tmpl, (fp, mp) in frames:
            for nm_i in range(min(len(f_rare), len(m_rare))):
                for nm, role, tgt_w, opp_w in [(f_rare[nm_i], "girl", fp, mp), (m_rare[nm_i], "boy", mp, fp)]:
                    toks = [w2i.get(w, 0) for w in tmpl.format(role=role, nm=nm).split()] + [w2i[tgt_w]]
                    reset_online_state()
                    ps_r, _ = run_chunk_fused(
                        np.array([eos_id] + toks, dtype=np.int32), do_learn=False, words_seen=n_train,
                        l4_to_l23_on=l4_to_l23_on, sacc_gain=sacc_gain, g_l5_fb=g_l5_fb, random_saccades=rand_sacc,
                    )
                    _, rs_r = decode_reverse_cosine(ps_r, C)
                    s_t = float(rs_r[-1, w2i[tgt_w]]); s_o = float(rs_r[-1, w2i[opp_w]])
                    rx_l.append(1.0 if s_t > s_o else (0.5 if s_t == s_o else 0.0))
                    rx_m.append(s_t - s_o)

        res = dict(
            tag=tag, top1=round(100.0 * float(np.mean(t1_l)), 2), top5=round(100.0 * float(np.mean(t5_l)), 2),
            lin_ppl=round(float(np.exp(np.mean(nll_l))), 2),
            kt_ppl=round(float(np.exp(np.mean(kt_nll))) if kt_nll else 0.0, 2),
            pron_1v1=round(100.0 * float(np.mean(pron_pair_l)), 1),
            pron_bal=round(50.0 * (float(np.mean(pron_pair_m)) + float(np.mean(pron_pair_f))), 1),
            pron_cued=round(100.0 * float(np.mean(pron_cued_l)), 1),
            pron_uncued=round(100.0 * float(np.mean(pron_uncued_l)), 1),
            rare_xfer=round(100.0 * float(np.mean(rx_l)), 1),
            rare_margin=round(float(np.mean(rx_m)), 3),
            name_auc=round(100.0 * float(np.mean(name_l)) if name_l else 0.0, 1),
            eval_wps=round(ev_wps, 1),
        )
        print(
            f"  [{tag:30s}] T1={res['top1']:5.2f}% T5={res['top5']:5.2f}% LinPPL={res['lin_ppl']:5.2f} KT_PPL={res['kt_ppl']:5.2f} | "
            f"Pron1v1={res['pron_1v1']:5.1f}% Bal={res['pron_bal']:5.1f}% (Cued={res['pron_cued']:5.1f}% Uncued={res['pron_uncued']:5.1f}%) | "
            f"RareXfer={res['rare_xfer']:5.1f}% (m={res['rare_margin']:+.3f}) | Name={res['name_auc']:5.1f}% | {ev_wps:.0f}w/s"
        )
        return res

    evals = {}
    evals["full"] = eval_arm("Full (3Lam+Striatal+FEF)", l4_to_l23_on=True, sacc_gain=0.55, g_l5_fb=0.30)
    evals["no_saccades"] = eval_arm("Silence FEF Saccades Only", l4_to_l23_on=True, sacc_gain=0.0, g_l5_fb=0.30)
    evals["random_saccades"] = eval_arm("Random-Saccade Control", l4_to_l23_on=True, sacc_gain=0.55, g_l5_fb=0.30, rand_sacc=True)
    evals["no_l4_to_l23"] = eval_arm("Silence L4->L2/3 NovGate", l4_to_l23_on=False, sacc_gain=0.55, g_l5_fb=0.30)
    evals["no_l5_to_l1"] = eval_arm("Silence L5-Ant->L1 Feedback", l4_to_l23_on=True, sacc_gain=0.55, g_l5_fb=0.0)

    out = dict(
        experiment=f"Exp23_Fused_Laminar_Attention_{args.scale}",
        n_neurons=n_total,
        ceilings=ceil,
        train_wps=round(wps, 1), burst_pct=round(b_pct, 2), fp_pct=round(fp_pct, 5),
        l4_post_mat=l4.n_allocated_post, l4_ant_mat=l4.n_allocated_ant, l5_pruned_pct=round(l5_pruned, 1),
        ovfl_bins=l5_cortex.overflow_bins, ovfl_words=l5_cortex.overflow_elig, max_act=l5_cortex.max_act_seen,
        striatal_entities=round(float(np.mean(ent_g)), 3), striatal_function=round(float(np.mean(fun_g)), 3),
        sacc_trace=sacc_trace,
        evals=evals,
    )
    os.makedirs("results", exist_ok=True)
    path = f"results/step2_exp23_fused_{args.scale}.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
