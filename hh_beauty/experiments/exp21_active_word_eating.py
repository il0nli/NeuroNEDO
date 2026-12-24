"""Experiment 21: Active "Word-Eating" Attention — Thalamic/Striatal Input Gate & FEF/Pulvinar Covert Regressive Saccades.

Tests two biologically plausible, 100% causal, zero-softmax active attention circuits on 16k/2.5k TinyStories
(added cleanly on top of our verified Exp 20a Hierarchical ATL-96 + Morphogen Sheet + Physical Spines cortex):

  1. Learned Thalamic / Basal Ganglia (D1-Go / D2-NoGo) + ACh Surprise Input Gate:
       Replaces fixed passive habituation with a 3-factor Dopamine RPE Striatal gate that learns which
       words are worth "eating" into Anterior I_CAN & PFC-SemWM-96 (zero word-type labels!).
  2. Spiking FEF / Pulvinar Covert Regressive Saccade Controller (32 HH + 8 PV WTA per word on Metal):
       Matches ATL-Pred-96's top-down semantic query against emergent ATL-96 concepts of eaten past words
       in the current story (strictly causal buffer cleared at <eos>), selects the winning past word via
       50 ms HH/PV WTA competition, and re-foveates ("re-eats") that word's sensory + semantic spikes into
       Area 3 Branch 9!

Evaluates:
  - Autonomous Striatal D1-Go/D2-NoGo + Surprise gate selectivity (entities vs. function words)
  - Word-by-word covert regressive saccade trace on the Lily/Park/Dog story
  - Full 16k/2.5k benchmark + Rare-Name Transfer + Causal Ablations (Full vs. Saccades Silenced vs. Random Saccades!)

Usage:
  PYTHONPATH=.:src .venv/bin/python -u experiments/exp21_active_word_eating.py
"""

import json
import os
import time
import numpy as np
import mlx.core as mx

from hh_cortex_lm.morphogen_cortex import MorphogenCorticalSheet
from hh_cortex_lm.hierarchical_atl import HierarchicalATL96, NE_H
from hh_cortex_lm.active_word_eater import ActiveWordEater
from hh_cortex_lm.cortex_5area import (
    FiveAreaHHCortex,
    _LTM11_SPARSE_KERNEL,
    NE_MC, NI_MC, NI_DEND, TG_MC, MAX_ACT_BIN, MAX_ELIG_W,
)
from hh_cortex_lm.neurons import SYN_PARAMS
from experiments.exp01_stm_ltm_plasticity import (
    load_tinystories,
    COMMON_NAMES,
)
from experiments.exp04_code_sparsity_graded import decode_reverse_cosine
from experiments.exp06_20core_scale_and_us import calibrated_softmax_ppl
from experiments.exp08_disjoint_calibrated_hh import build_disjoint_minicolumn_code
from experiments.exp10_thermometer_stm_16k import compute_exact_ceilings
from experiments.exp11_4area_conjunctive_hh import compute_trigram_ceiling
from experiments.exp14_calibrated_sst_consolidation import base_kw_exp13_anchor
from experiments.exp18_unified_morphogen_spines import PROBE_PASSAGE


def main():
    n_train, n_eval = 16000, 2500
    n_total = 3840 + 360 + 40 + 5376 + (64 + 48) * 80
    print("=" * 140)
    print(f"EXP 21: ACTIVE 'WORD-EATING' ATTENTION — STRIATAL D1/D2 GATE + FEF/PULVINAR REGRESSIVE SACCADES ({n_total:,} HH/PV/DI)")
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
    sheet = MorphogenCorticalSheet(vocab_size=256, p_col=16, n_grp=32, dt=0.10, seed=seed, use_morphogens=True, use_critical_period=True)
    hatl = HierarchicalATL96(vocab_size=256, n_ant_ch=256, dt=0.10, seed=seed + 12)
    eater = ActiveWordEater(vocab_size=256, n_concept=NE_H, dt=0.10, seed=seed + 21)
    cortex = FiveAreaHHCortex(
        vocab_size=256, p_ltm=64, dt=0.10, seed=seed,
        use_stm=False, use_conj_tri=True, use_conj_4g=True, use_semantic=False,
        allow_unk_conj=True, allow_bos=True, use_item256=True, boundary_circuit=True,
        p_tri_mc=64, p_4g_mc=48, structural_conj=True, w_nascent_tri=1.00, w_nascent_4g=0.50,
        extra_stm_ch=704,  # 256 Ant + 96 SemWM + 96 ATL-Pred + 256 FEF Re-Foveated Word channels!
    )
    C, mc_ibg = build_disjoint_minicolumn_code(256, p_ltm=64, hetero_span=0.85, seed=seed)
    cortex.word_ltm_codes = C
    cortex.mc_ibg = mx.array(mc_ibg)
    cortex.reset_state(reset_weights=True)

    # Channel layout (all apical semantic/working-memory/saccade signals on Branch 9!):
    ch0 = cortex.ch_bank_0
    ch_bos = ch0 + 512
    ch_wm_0, ch_wm_1 = ch0 + 513, ch0 + 513 + NE_H
    ch_pr_0, ch_pr_1 = ch_wm_1, ch_wm_1 + NE_H
    ch_sc_0, ch_sc_1 = ch_pr_1, ch_pr_1 + 256
    cortex.ch2br[ch0 : ch0 + 256] = 8
    cortex.ch2br[ch0 + 256 : ch0 + 512] = 9
    cortex.ch2br[ch_bos] = 8
    cortex.ch2br[ch_wm_0 : ch_wm_1] = 9
    cortex.ch2br[ch_pr_0 : ch_pr_1] = 9
    cortex.ch2br[ch_sc_0 : ch_sc_1] = 9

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
        conj_tau_nmda_ms=25.0, conj_g_ampa_in=0.040, conj_g_nmda_in=0.20, conj_g_nmda_4g=0.19, conj_I_bg_e=0.10,
        eta_min=0.004, cons_tau_s=300.0, cons_inc=0.025,
    )

    def run_chunk_active(
        word_ids: np.ndarray,
        do_learn: bool,
        maturity: float,
        sacc_gain: float = 0.85,
        random_saccades: bool = False,
        return_sacc: bool = False,
    ):
        word_ids = np.asarray(word_ids, dtype=np.int32)
        W = len(word_ids)
        dt = 0.10; n_bins_w = 15; b_steps = 100; pre_start = 2; pre_bins = 8; teach_end = 13
        n_bins_tot = W * n_bins_w

        pw1_arr = np.empty(W, dtype=np.int32)
        pw2_arr = np.empty(W, dtype=np.int32)
        pw3_arr = np.empty(W, dtype=np.int32)
        bos_arr = np.zeros(W, dtype=np.float32)
        p1, p2, p3 = cortex.prev_word_id, cortex.prev2_word_id, cortex.prev3_word_id
        bos_tr = cortex.bos_trace
        bos_dec = float(np.exp(-(n_bins_w * 0.010) / 0.30))
        for wi in range(W):
            pw1_arr[wi] = p1
            pw2_arr[wi] = -1 if (p1 == 1) else p2
            pw3_arr[wi] = -1 if (p1 == 1 or p2 == 1) else p3
            bos_arr[wi] = bos_tr
            wc = int(word_ids[wi])
            p3, p2, p1 = p2, p1, wc
            bos_tr = 1.0 if (wc == 1) else (bos_tr * bos_dec)
        cortex.prev_word_id, cortex.prev2_word_id, cortex.prev3_word_id = p1, p2, p3
        cortex.bos_trace = bos_tr

        # 1. Learned Thalamic / Basal Ganglia (D1-Go/D2-NoGo) + ACh Surprise Input Gate ("what to eat"!)
        eat_gains = eater.compute_eat_gains(word_ids, use_striatal_gate=True)

        # 2. CONCURRENT Metal Dispatch: Morphogen Sheet (gated by eat_gains!) + Structural Spines Tri + 4G
        recycled_chs = []
        sh_mx = sheet.run_chunk(word_ids, maturity=maturity, n_bins_w=n_bins_w, pre_bins=pre_bins, teach_end=teach_end, sync=False, ext_word_gain=eat_gains)
        tri_mx = cortex.conj_tri.run_chunk(
            pw1_arr, pw2_arr, pw3_arr, do_learn=do_learn,
            I_bg_e=kw["conj_I_bg_e"], g_ampa_in=kw["conj_g_ampa_in"], g_nmda_in=kw["conj_g_nmda_in"],
            tau_nmda_ms=kw["conj_tau_nmda_ms"], n_bins_w=n_bins_w, sync=False, word_clock=cortex.word_clock,
        )
        if cortex.conj_tri.last_recycled_cids:
            recycled_chs.extend(cortex.ch_tri_0 + cid for cid in cortex.conj_tri.last_recycled_cids)
        g4_mx = cortex.conj_4g.run_chunk(
            pw1_arr, pw2_arr, pw3_arr, do_learn=do_learn,
            g_ampa_in=kw["conj_g_ampa_in"], g_nmda_in=kw["conj_g_nmda_4g"],
            tau_nmda_ms=kw["conj_tau_nmda_ms"], n_bins_w=n_bins_w, sync=False, word_clock=cortex.word_clock,
        )
        if cortex.conj_4g.last_recycled_cids:
            recycled_chs.extend(cortex.ch_4g_0 + cid for cid in cortex.conj_4g.last_recycled_cids)
        mx.eval(sheet.st, sh_mx, cortex.conj_tri.st, tri_mx, cortex.conj_4g.st, g4_mx)

        # 3. Fused 3-Population Hierarchical Semantic Cortex (ATL-96 + SemWM-96 + ATL-Pred-96)
        sh_flat = np.array(sh_mx, dtype=np.float32).reshape(n_bins_tot, 512)
        ant_pre = np.clip(np.maximum(0.0, sh_flat.reshape(W, n_bins_w, 512)[:, 2:8, 256:].mean(axis=1) - 2.0) / 12.0, 0.0, 1.3)
        _, wm_r, pred_r = hatl.run_chunk(
            word_ids, pw1_arr, pw2_arr, ant_pre, eat_gains,
            do_learn=do_learn, n_bins_w=n_bins_w, pre_bins=pre_bins, teach_end=teach_end,
        )

        # 4. Spiking FEF / Pulvinar Covert Regressive Saccades ("which earlier word to look back at"!)
        pred_q = pred_r.reshape(W, n_bins_w, NE_H)[:, 2:8, :].mean(axis=1)
        W_sens_np = np.array(hatl.W_sens, dtype=np.float32).reshape(256, NE_H)
        sacc_w, sacc_v = eater.run_saccade_chunk(
            word_ids, eat_gains, pred_q, W_sens_np,
            eat_threshold=0.46, random_saccades=random_saccades,
        )

        # 5. Assemble delayed presynaptic stream -> Area 3 (injecting FEF re-foveated word + concept spikes!)
        raw_pre = np.zeros((n_bins_tot, cortex.n_pre_5), dtype=np.float32)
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
                        # Re-foveated sensory word channel on Branch 9 (active during bins 0..5 -> delayed 2..7!)
                        raw_pre[b0:b0 + 6, ch_sc_0 + sw] += dec_sc[:6] * sv * sacc_gain
                        # Re-foveated emergent ATL concept boost into SemWM channels on Branch 9!
                        h_u = W_sens_np[sw]
                        if h_u.max() > 0.02:
                            raw_pre[b0:b0 + 6, ch_wm_0:ch_wm_1] += (dec_sc[:6, None] * (h_u[None, :] / 0.16) * sv * 0.28 * sacc_gain)

        raw_pre[:, cortex.ch_tri_0:cortex.ch_tri_1] = np.clip(np.array(tri_mx, dtype=np.float32) / 60.0, 0.0, 2.0) * kw["tri_amp"]
        raw_pre[:, cortex.ch_4g_0:cortex.ch_4g_1] = np.clip(np.array(g4_mx, dtype=np.float32) / 50.0, 0.0, 2.0) * kw["g4_amp"]
        raw_pre[:, ch0:ch0 + 256] = np.clip(np.maximum(0.0, sh_flat[:, :256] - 2.0) / 35.0, 0.0, 1.3)
        raw_pre[:, ch0 + 256:ch0 + 512] = np.clip(np.maximum(0.0, sh_flat[:, 256:] - 2.0) / 12.0, 0.0, 1.3)
        raw_pre[:, ch_wm_0:ch_wm_1] = np.clip(raw_pre[:, ch_wm_0:ch_wm_1] + np.clip(np.maximum(0.0, wm_r - 2.0) / 25.0, 0.0, 1.3) * 0.45, 0.0, 1.4)
        raw_pre[:, ch_pr_0:ch_pr_1] = np.clip(np.maximum(0.0, pred_r - 2.0) / 25.0, 0.0, 1.3) * 0.30

        delayed_pre = np.empty_like(raw_pre)
        delayed_pre[:2] = cortex.delay_tail_5
        delayed_pre[2:] = raw_pre[:-2]
        cortex.delay_tail_5 = raw_pre[-2:].copy()

        eta_now = 0.020 * (1.35 - 0.35 * maturity)
        packed = cortex._pack_sparse_active(
            delayed_pre, W, n_bins_w, pre_start, pre_bins, do_learn=do_learn,
            eta_max=eta_now, eta_min=kw["eta_min"], cons_tau_s=kw["cons_tau_s"], cons_inc=kw["cons_inc"],
            di_fam_gated=True, fam_tau_s=600.0, fam_inc=0.18, unk_rel=0.25, di_4g_scale=0.35,
        )
        bin_cnt, bin_ch, bin_br, bin_val, bin_di_drv, w_cnt, w_ch, w_br, w_val, w_eta, w_mat = packed
        targets = C[word_ids]
        fprm = np.array([
            dt, np.exp(-dt / SYN_PARAMS.tau_AMPA), np.exp(-dt / kw["tau_NMDA_ltm"]), np.exp(-dt / SYN_PARAMS.tau_GABA),
            0.0012 * (512.0 / NE_MC) * kw["pv_scale"], 0.0080 * (128.0 / NI_MC) * kw["pv_scale"],
            kw["I_bg_e"], 0.14, kw["I_teach"], kw["w_max"], kw["eta_tri"], kw["eta_distal"],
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
        w_out_shape = cortex.W_5area.shape if do_learn else (1,)
        p9_dummy = mx.zeros((1,), dtype=mx.float32)
        out = _LTM11_SPARSE_KERNEL(
            inputs=[
                cortex.lut, iprm, mx.array(fprm), cortex.mc_st_5, cortex.W_5area, p9_dummy, cortex.mc_ibg, cortex.di_prm_het, mx.array(targets),
                mx.array(bin_cnt), mx.array(bin_ch.reshape(-1)), mx.array(bin_br.reshape(-1)), mx.array(bin_val.reshape(-1)), mx.array(bin_di_drv),
                mx.array(w_cnt), mx.array(w_ch.reshape(-1)), mx.array(w_br.reshape(-1)), mx.array(w_val.reshape(-1)), mx.array(w_eta.reshape(-1)), mx.array(w_mat.reshape(-1)),
            ],
            grid=(cortex.p_ltm * TG_MC, 1, 1), threadgroup=(TG_MC, 1, 1),
            template=[("NE_MC", NE_MC), ("NI_MC", NI_MC), ("NI_DEND", NI_DEND), ("TG_MC", TG_MC),
                      ("P_LTM", cortex.p_ltm), ("NPRE", cortex.n_pre_5), ("MAX_ACT", MAX_ACT_BIN), ("MAX_ELIG", MAX_ELIG_W), ("LEARN", 1 if do_learn else 0)],
            output_shapes=[cortex.mc_st_5.shape, w_out_shape, (1,), (W, cortex.n_ltm_e), (W, cortex.n_ltm_e), (W, cortex.n_ltm_e)],
            output_dtypes=[mx.float32] * 6,
        )
        cortex.mc_st_5, W_new, _, pred_spk, teach_spk, _ = out
        if do_learn:
            if recycled_chs:
                m_np = np.ones((1, cortex.n_pre_5, 1), dtype=np.float32)
                m_np[0, recycled_chs, 0] = 0.0
                W_new = (W_new.reshape(cortex.p_ltm, cortex.n_pre_5, NE_MC) * mx.array(m_np)).reshape(-1)
                cortex.fam_f[recycled_chs] = 0.0; cortex.fam_t[recycled_chs] = cortex.word_clock
                cortex.consol_c[recycled_chs] = 0.0; cortex.consol_t[recycled_chs] = cortex.word_clock
            cortex.W_5area = W_new
        mx.eval(cortex.mc_st_5, cortex.W_5area, pred_spk, teach_spk)
        ps_np = np.array(pred_spk, np.float32)

        # 6. Local 3-factor Dopamine RPE update for Striatal D1/D2 Gate + Pulvinar W_pulv + Habituated Ripples!
        if do_learn:
            _, rs_tr = decode_reverse_cosine(ps_np, C)
            eater.update_three_factor_plasticity(word_ids, eat_gains, rs_tr, sacc_w, sacc_v, pred_q, W_sens_np, eat_threshold=0.46)
            rs_tr[:, :2] = -1e9
            top_pred = np.argmax(rs_tr, axis=1)
            top_sc = rs_tr[np.arange(W), top_pred]
            pa, pb, pw = [], [], []
            for wi in range(W):
                obs_w = int(word_ids[wi]); pr_w = int(top_pred[wi])
                if obs_w > 1 and pr_w > 1 and obs_w != pr_w and top_sc[wi] > 0.25:
                    w_sal = float(eater.pe_bar[obs_w] * eater.pe_bar[pr_w])
                    if w_sal > 0.30:
                        pa.append(pr_w); pb.append(obs_w); pw.append(w_sal)
            if pa:
                hatl.run_ripple_replay(np.array(pa[:40], np.int32), np.array(pb[:40], np.int32), np.array(pw[:40], np.float32), eta_rip=0.018)

        if return_sacc:
            return ps_np, eat_gains, sacc_w, sacc_v
        return ps_np, np.array(teach_spk, np.float32)

    # Train 16,000 continuous words
    t_tr = time.perf_counter()
    chunk_size = 256
    burst_tp = burst_fn = burst_fp = burst_tn = 0
    for i in range(0, len(train_ids), chunk_size):
        mat = min(1.0, float(i) / 4000.0)
        chunk = train_ids[i:i + chunk_size]
        _, t_spk = run_chunk_active(chunk, do_learn=True, maturity=mat, sacc_gain=0.85)
        is_tgt = C[chunk] > 0.5; is_bst = t_spk >= 7
        burst_tp += int(np.sum(is_tgt & is_bst)); burst_fn += int(np.sum(is_tgt & ~is_bst))
        burst_fp += int(np.sum(~is_tgt & is_bst)); burst_tn += int(np.sum(~is_tgt & ~is_bst))
    train_s = time.perf_counter() - t_tr
    print(f"  Training done: {n_train:,} words in {train_s:.1f}s ({n_train/train_s:.1f} w/s) | Burst={100*burst_tp/max(1,burst_tp+burst_fn):.2f}%/FP={100*burst_fp/max(1,burst_fp+burst_tn):.5f}% | Ovfl={cortex.overflow_bins}/{cortex.overflow_elig} maxAct={cortex.max_act_seen}\n")

    # Inspect what the Striatal D1-Go / D2-NoGo + ACh Surprise gate autonomously learned to eat (ZERO labels!)
    print("  --- Test 1: Learned Striatal D1-Go/D2-NoGo + ACh Surprise Input Gate (Zero Word-Type Labels!) ---")
    ent_ws = [w for w in ["lily", "mia", "girl", "timmy", "boy", "dog", "cat", "park", "store"] if w in w2i]
    fun_ws = [w for w in ["the", "a", "and", "to", "was", "upon", "time", "there"] if w in w2i]
    ent_g = [float(0.55 * np.clip(0.55 + eater.g_d1[w2i[w]] - eater.g_d2[w2i[w]], 0.05, 1.25) + 0.45 * eater.pe_bar[w2i[w]]) for w in ent_ws]
    fun_g = [float(0.55 * np.clip(0.55 + eater.g_d1[w2i[w]] - eater.g_d2[w2i[w]], 0.05, 1.25) + 0.45 * eater.pe_bar[w2i[w]]) for w in fun_ws]
    print(f"    Mean Gate Drive: Entities = {np.mean(ent_g):.3f}  vs  Function/Boilerplate = {np.mean(fun_g):.3f}  (Selectivity Δ = {np.mean(ent_g)-np.mean(fun_g):+.3f})")
    print("    Entities : " + "  ".join(f"{w}:{v:.2f}(PE={eater.pe_bar[w2i[w]]:.2f})" for w, v in zip(ent_ws, ent_g)))
    print("    Function : " + "  ".join(f"{w}:{v:.2f}(PE={eater.pe_bar[w2i[w]]:.2f})" for w, v in zip(fun_ws, fun_g)))

    # Inspect live covert regressive saccade trace on the Lily/Park/Dog probe passage!
    print("\n  --- Test 2: Live 'Word-Eating' & Covert Regressive Saccade Trace on Lily/Park/Dog Story ---")
    sheet.reset_state(); hatl.reset_state(reset_weights=False); eater.reset_state(reset_weights=False); cortex.reset_state(reset_weights=False)
    _ = run_chunk_active(np.append(eval_ids[:256], w2i["<eos>"]), do_learn=False, maturity=1.0, sacc_gain=0.85)
    p_ids = np.array([w2i[w] for w in PROBE_PASSAGE], dtype=np.int32)
    ps_p, eg_p, sw_p, sv_p = run_chunk_active(p_ids, do_learn=False, maturity=1.0, sacc_gain=0.85, return_sacc=True)
    _, rs_p = decode_reverse_cosine(ps_p, C)
    sacc_trace = []
    for t, wid in enumerate(p_ids):
        eaten = "EAT" if eg_p[t] >= 0.46 else "   "
        looks = [f"{vocab[int(sw_p[t,j])]}({sv_p[t,j]:.2f})" for j in range(2) if sw_p[t, j] > 1]
        sc = rs_p[t].copy(); sc[0] = -1e9
        top3 = [vocab[int(j)] for j in np.argsort(-sc)[:3]]
        rk = (1 + int(np.sum(sc[1:] > sc[wid]))) if t > 0 else None
        sacc_trace.append(dict(step=t, word=vocab[wid], eat_gain=round(float(eg_p[t]), 2), eaten=bool(eg_p[t] >= 0.46), looked_back=looks, rank=rk, top3=top3))
        if t in (0, 2, 5, 7, 8, 10, 11, 14, 15, 16, 17, 21, 22, 26, 27, 29, 30, 31):
            print(f"    {t:2d} {vocab[wid]:7s} [{eaten} g={eg_p[t]:.2f}] FEF-LookBack={str(looks):26s} | rk={str(rk):>3s} top3={top3}")

    # Full 2,500-word evaluation + Causal Ablations (Full vs. Saccades Silenced vs. Random Saccade Control!)
    print("\n  --- Test 3: End-to-End 16k/2.5k Benchmark & Causal Ablations ---")
    def eval_arm(sacc_g: float, rand_sacc: bool, tag: str) -> dict:
        sheet.reset_state(); hatl.reset_state(reset_weights=False); eater.reset_state(reset_weights=False); cortex.reset_state(reset_weights=False)
        t_ev = time.perf_counter()
        all_rate = []
        for i in range(0, len(eval_ids), chunk_size):
            ps, _ = run_chunk_active(eval_ids[i:i + chunk_size], do_learn=False, maturity=1.0, sacc_gain=sacc_g, random_saccades=rand_sacc)
            _, rs = decode_reverse_cosine(ps, C)
            all_rate.append(rs)
        eval_s = time.perf_counter() - t_ev
        rate_scores = np.concatenate(all_rate, axis=0)

        eos_id = w2i["<eos>"]
        ext_names = list(dict.fromkeys(list(COMMON_NAMES) + ["timmy", "tim", "tom", "sam", "max", "ben", "lily", "mia", "lucy", "anna", "emma"]))
        name_ids = [w2i[w] for w in ext_names if w in w2i]
        tri_map = cortex.conj_tri.alloc_map

        t1_l, t5_l, rr_l, nll_l, kt_nll, pron_pair_l, pron_pair_m, pron_pair_f, pron_cued_l, pron_uncued_l, name_l = (
            [], [], [], [], [], [], [], [], [], [], []
        )
        w_he, w_she = w2i.get("he", -1), w2i.get("she", -1)
        w_his, w_him, w_her = w2i.get("his", -1), w2i.get("him", -1), w2i.get("her", -1)
        m_cues = {w2i[w] for w in ("timmy", "boy") if w in w2i}
        f_cues = {w2i[w] for w in ("lily", "girl") if w in w2i}
        seen_story = set(); last_nm = {}
        for t in range(1, len(eval_ids)):
            wid = int(eval_ids[t])
            if wid == eos_id:
                last_nm.clear(); seen_story.clear(); continue
            if wid == 0: continue
            sc = rate_scores[t].copy(); sc[0] = -1e9
            better = int(np.sum(sc[1:] > sc[wid]))
            tied = int(np.sum(sc[1:] == sc[wid])) - 1
            rk = 1.0 + better + 0.5 * max(0, tied)
            t1_l.append(1.0 if rk <= 1.0 else 0.0); t5_l.append(1.0 if rk <= 5.0 else 0.0); rr_l.append(1.0 / rk)
            rs = np.maximum(rate_scores[t, 1:], 0.0) + 0.015
            nll = -float(np.log(rs[wid - 1] / rs.sum()))
            nll_l.append(nll)
            p1, p2 = int(eval_ids[t - 1]), (int(eval_ids[t - 2]) if t >= 2 else -1)
            if p1 > 1 and p2 > 1 and ((p1, p2) in tri_map): kt_nll.append(nll)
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

        # In-vocab counterbalanced rare-name probes
        f_rare = [n for n in ("mia", "anna", "lucy") if n in w2i][:2]
        m_rare = [n for n in ("sam", "jack", "tom", "max") if n in w2i][:2]
        frames = [
            ("once upon a time there was a little {role} named {nm} went to the park and", ("she", "he")),
            ("once upon a time there was a little {role} named {nm} was so happy that",    ("she", "he")),
            ("one day {nm} went to the park and played with",                              ("her", "his")),
            ("one day {nm} saw a big dog and",                                             ("she", "he")),
            ("{nm} was very happy and",                                                    ("she", "he")),
            ("{nm} wanted to go to the store and",                                         ("she", "he")),
        ]
        t_hits, t_margs = [], []
        for idx_f, (tmpl, (fw, mw)) in enumerate(frames):
            for role, nm, tw, cw in [("girl", f_rare[idx_f % len(f_rare)], fw, mw), ("boy", m_rare[idx_f % len(m_rare)], mw, fw)]:
                prefix = tmpl.format(role=role, nm=nm)
                if not all(w in w2i for w in prefix.split() + [tw, cw]): continue
                sheet.reset_state(); hatl.reset_state(reset_weights=False); eater.reset_state(reset_weights=False); cortex.reset_state(reset_weights=False)
                _ = run_chunk_active(np.append(eval_ids[:256], w2i["<eos>"]), do_learn=False, maturity=1.0, sacc_gain=sacc_g, random_saccades=rand_sacc)
                seq = [w2i[w] for w in prefix.split()] + [w2i[tw]]
                ps_q, _ = run_chunk_active(np.array(seq, np.int32), do_learn=False, maturity=1.0, sacc_gain=sacc_g, random_saccades=rand_sacc)
                _, rs_q = decode_reverse_cosine(ps_q, C)
                tv, cv = float(rs_q[-1, w2i[tw]]), float(rs_q[-1, w2i[cw]])
                t_hits.append(1.0 if tv > cv else (0.5 if tv == cv else 0.0)); t_margs.append(tv - cv)

        log_ppl, _ = calibrated_softmax_ppl(np.log(np.maximum(rate_scores, 0.0) + 0.015), eval_ids, eos_id, cal_n=250)
        res = dict(
            tag=tag,
            top1_pct=round(100.0 * float(np.mean(t1_l)), 2),
            top5_pct=round(100.0 * float(np.mean(t5_l)), 2),
            mrr=round(float(np.mean(rr_l)), 4),
            linear_spiking_ppl=round(float(np.exp(np.mean(nll_l))), 2),
            diag_log_rate_ppl=round(log_ppl, 2),
            known_tri_ppl=round(float(np.exp(np.mean(kt_nll))), 2),
            pronoun_pair_acc=round(100.0 * float(np.mean(pron_pair_l)), 2),
            pronoun_balanced_acc=round(50.0 * (float(np.mean(pron_pair_m)) + float(np.mean(pron_pair_f))), 2),
            pronoun_cued_acc=round(100.0 * float(np.mean(pron_cued_l)), 2),
            pronoun_uncued_acc=round(100.0 * float(np.mean(pron_uncued_l)), 2),
            rare_transfer_acc=round(100.0 * float(np.mean(t_hits)), 2),
            rare_transfer_margin=round(float(np.mean(t_margs)), 4),
            name_auc=round(100.0 * float(np.mean(name_l)), 2),
            overflow=f"{cortex.overflow_bins}/{cortex.overflow_elig}",
            max_act=cortex.max_act_seen,
            train_wps=round(n_train / train_s, 1),
        )
        print(
            f"  [{tag:28s}] T1={res['top1_pct']:5.2f}% T5={res['top5_pct']:5.2f}% LinPPL={res['linear_spiking_ppl']:5.2f} "
            f"KT_PPL={res['known_tri_ppl']:5.2f} | Pron1v1={res['pronoun_pair_acc']:5.1f}% Bal={res['pronoun_balanced_acc']:5.1f}% "
            f"(Cued={res['pronoun_cued_acc']:5.1f}% Uncued={res['pronoun_uncued_acc']:5.1f}%) | RareXfer={res['rare_transfer_acc']:5.1f}% "
            f"(m={res['rare_transfer_margin']:+.3f}) | Name={res['name_auc']:5.1f}% | Ovfl={res['overflow']} | {res['train_wps']:.0f}w/s"
        )
        return res

    r_full = eval_arm(0.85, False, "Full (Striatal + FEF Saccade)")
    r_nos  = eval_arm(0.0,  False, "Silence FEF Saccades Only")
    r_rand = eval_arm(0.85, True,  "Random-Saccade Control")

    os.makedirs("results", exist_ok=True)
    out_path = "results/step2_exp21_active_word_eating.json"
    with open(out_path, "w") as f:
        json.dump(dict(
            n_total_hh_neurons=n_total,
            ceilings=ceil,
            striatal_gate_selectivity=dict(entities_mean=round(float(np.mean(ent_g)), 3), function_mean=round(float(np.mean(fun_g)), 3)),
            saccade_trace=sacc_trace,
            evals=[r_full, r_nos, r_rand],
        ), f, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
