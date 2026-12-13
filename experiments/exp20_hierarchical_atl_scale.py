"""Phase 3 — Experiment 20: Fused Hierarchical Concept-Predicting ATL-96 + Concurrent GPU Pipeline + 80k Scale.

Unites:
  1. Single-Threadgroup Fused 3-Population Semantic Hierarchy (`HierarchicalATL96`, 360 HH/PV neurons):
       - ATL-96: Collapse-proof emergent paradigmatic concept hub (conserved 0.96 axonal budget + habituated ripples)
       - PFC-SemWM-96: Real-time dt=0.10 ms spike-by-spike persistent I_CAN story concept memory (cleared at <eos>)
       - ATL-Pred-96: Hierarchical concept-to-concept predictor (predicts next word's emergent ATL-96 concept
         from H(w_{t-1}) + SemWM(story) + w_{t-1} via local voltage-predictive plasticity -> top-down bias to Area 3!)
  2. Concurrent Metal Dispatch: Morphogen Sheet + Structural Conjunctive Tri + 4-Gram run simultaneously in one mx.eval().
  3. Scale modes:
       --mode 16k  (Exp 20a: 16,000 train + 2,500 eval, 18,536 HH/PV/DI neurons, ~2.2 min)
       --mode 80k  (Exp 20b: 80,000 train + 2,500 eval, 22,696 HH/PV/DI neurons, ~8.5 min)

Usage:
  PYTHONPATH=.:src .venv/bin/python -u experiments/exp20_hierarchical_atl_scale.py --mode 16k
  PYTHONPATH=.:src .venv/bin/python -u experiments/exp20_hierarchical_atl_scale.py --mode 80k
"""

import argparse
import json
import os
import time
import numpy as np
import mlx.core as mx

from hh_cortex_lm.morphogen_cortex import MorphogenCorticalSheet
from hh_cortex_lm.hierarchical_atl import HierarchicalATL96, NE_H
from hh_cortex_lm.cortex_5area import (
    FiveAreaHHCortex,
    _LTM11_SPARSE_KERNEL,
    NE_MC, NI_MC, NI_DEND, TG_MC, MAX_ACT_BIN, MAX_ELIG_W,
)
from hh_cortex_lm.neurons import SYN_PARAMS
from experiments.exp01_stm_ltm_plasticity import (
    load_tinystories,
    MALE_PRONOUNS,
    FEMALE_PRONOUNS,
    COMMON_NAMES,
)
from experiments.exp04_code_sparsity_graded import decode_reverse_cosine
from experiments.exp06_20core_scale_and_us import calibrated_softmax_ppl
from experiments.exp08_disjoint_calibrated_hh import build_disjoint_minicolumn_code
from experiments.exp10_thermometer_stm_16k import compute_exact_ceilings
from experiments.exp11_4area_conjunctive_hh import compute_trigram_ceiling
from experiments.exp14_calibrated_sst_consolidation import base_kw_exp13_anchor
from experiments.exp19_atl_semantic_hub import EVAL_SEMANTIC_GROUPS, RARE_TRANSFER_PROBES


def measure_hier_atl_geometry(hatl: HierarchicalATL96, sheet: MorphogenCorticalSheet, eval_ids: np.ndarray, vocab: list, w2i: dict) -> dict:
    """Measure Test A (emergent isolated basal HH spike geometry) + Test C (ATL-Pred-96 next-concept prediction!)."""
    snap_sh = (sheet.st, sheet.input_hab.copy())
    snap_h = hatl.st

    # 1) Contextual eval pass: measure ATL-Pred-96 (bins 2..7) vs ATL-96 observed (bins 8..12) cosine accuracy!
    sheet.reset_state()
    hatl.reset_state(reset_weights=False)
    W_ev = len(eval_ids)
    p1 = p2 = -1
    all_atl, all_pred = [], []
    for i in range(0, W_ev, 256):
        ch = eval_ids[i:i + 256]; Wn = len(ch)
        pw1 = np.empty(Wn, np.int32); pw2 = np.empty(Wn, np.int32)
        for wi in range(Wn):
            pw1[wi] = p1; pw2[wi] = -1 if p1 == 1 else p2
            p2, p1 = p1, int(ch[wi])
        sr = sheet.run_chunk(ch, maturity=1.0)
        ant_r = np.clip(np.maximum(0.0, sr.reshape(Wn, 15, 512)[:, 2:8, 256:].mean(axis=1) - 2.0) / 12.0, 0.0, 1.3)
        ar, _, pr = hatl.run_chunk(ch, pw1, pw2, ant_r, sheet.last_word_gain, do_learn=False)
        all_atl.append(ar.reshape(Wn, 15, NE_H)[:, 8:13, :].mean(axis=1))
        all_pred.append(pr.reshape(Wn, 15, NE_H)[:, 2:8, :].mean(axis=1))
    atl_post = np.concatenate(all_atl, axis=0)
    pred_pre = np.concatenate(all_pred, axis=0)

    def cos(a, b):
        na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        return float(np.dot(a, b) / (na * nb)) if (na > 1e-6 and nb > 1e-6) else 0.0

    # Real vs shuffled-order next-concept prediction cosine & top-5 concept recall!
    pred_cos, shuf_cos, top5_hit = [], [], []
    rng_s = np.random.default_rng(42)
    perm_ev = rng_s.permutation(W_ev)
    for t in range(1, W_ev):
        if eval_ids[t] <= 1:
            continue
        obs = atl_post[t]; prd = pred_pre[t]
        if np.linalg.norm(obs) > 1e-5:
            pred_cos.append(cos(prd, obs))
            shuf_cos.append(cos(pred_pre[perm_ev[t]], obs))
            top5_p = set(np.argsort(-prd)[:5].tolist())
            top5_o = set(np.where(obs > 5.0)[0].tolist())
            if top5_o:
                top5_hit.append(1.0 if (top5_p & top5_o) else 0.0)

    # 2) Isolated-word basal HH spike responses (zero context!)
    probe_words = list(dict.fromkeys(w for grp in EVAL_SEMANTIC_GROUPS.values() for w in grp if w in w2i))
    iso_seq = []
    for w in probe_words:
        iso_seq.extend([1, w2i[w]])
    iso_ids = np.array(iso_seq, dtype=np.int32)
    sheet.reset_state(); hatl.reset_state(reset_weights=False)
    pw1 = np.full(len(iso_ids), -1, dtype=np.int32)
    pw2 = np.full(len(iso_ids), -1, dtype=np.int32)
    ar_iso, _, _ = hatl.run_chunk(iso_ids, pw1, pw2, np.zeros((len(iso_ids), 256), np.float32), np.ones(len(iso_ids), np.float32), do_learn=False)
    iso_post = ar_iso.reshape(len(iso_ids), 15, NE_H)[1::2, 8:13, :].mean(axis=1)
    iso_vecs = {w: iso_post[i] for i, w in enumerate(probe_words)}

    sheet.st, sheet.input_hab[:] = snap_sh[0], snap_sh[1]
    hatl.st = snap_h

    grp_lists = {g: [w for w in ws if w in iso_vecs] for g, ws in EVAL_SEMANTIC_GROUPS.items()}
    grp_out = {}
    for g, ws in grp_lists.items():
        within = [cos(iso_vecs[ws[i]], iso_vecs[ws[j]]) for i in range(len(ws)) for j in range(i + 1, len(ws))]
        others = [w for g2, ws2 in grp_lists.items() if g2 != g for w in ws2]
        between = [cos(iso_vecs[w1], iso_vecs[w2]) for w1 in ws for w2 in others]
        grp_out[g] = dict(
            within=round(float(np.mean(within)), 3),
            between=round(float(np.mean(between)), 3),
            delta=round(float(np.mean(within) - np.mean(between)), 3),
        )
    f_ws, m_ws = grp_lists["female"], grp_lists["male"]
    fm_cross = float(np.mean([cos(iso_vecs[w1], iso_vecs[w2]) for w1 in f_ws for w2 in m_ws]))
    nns = {}
    for q in ["lily", "mia", "anna", "lucy", "timmy", "sam", "jack", "dog", "park"]:
        if q in iso_vecs:
            sims = sorted([(cos(iso_vecs[q], iso_vecs[o]), o) for o in probe_words if o != q], reverse=True)
            nns[q] = [(o, round(s, 2)) for s, o in sims[:4]]

    return dict(
        active_atl_cells=int(np.sum(atl_post.max(axis=0) > 5.0)),
        mean_atl_k=round(float((atl_post > 5.0).sum(axis=1).mean()), 2),
        active_pred_cells=int(np.sum(pred_pre.max(axis=0) > 5.0)),
        mean_pred_k=round(float((pred_pre > 5.0).sum(axis=1).mean()), 2),
        next_concept_cos=round(float(np.mean(pred_cos)), 3),
        next_concept_shuf_cos=round(float(np.mean(shuf_cos)), 3),
        next_concept_top5_hit_pct=round(100.0 * float(np.mean(top5_hit)), 1),
        groups=grp_out,
        female_vs_male_cross=round(fm_cross, 3),
        nearest_neighbors=nns,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["16k", "80k"], default="16k")
    ap.add_argument("--wm-gain", type=float, default=0.50)
    ap.add_argument("--pred-gain", type=float, default=0.35)
    args = ap.parse_args()

    n_train = 16000 if args.mode == "16k" else 80000
    n_eval = 2500
    p_tri_mc = 64 if args.mode == "16k" else 96
    p_4g_mc = 48 if args.mode == "16k" else 64
    crit_words = 4000.0 if args.mode == "16k" else 8000.0
    n_total = 3840 + 360 + 5376 + (p_tri_mc + p_4g_mc) * 80

    print("=" * 140)
    print(f"EXP 20 ({args.mode.upper()}): HIERARCHICAL CONCEPT-PREDICTING ATL-96 + CONCURRENT GPU PIPELINE ({n_total:,} HH/PV/DI NEURONS)")
    print("=" * 140)

    ids, vocab, w2i = load_tinystories(max_tokens=n_train + n_eval, vocab_size=256)
    train_ids, eval_ids = ids[:n_train], ids[n_train:]
    ceil = compute_exact_ceilings(train_ids, eval_ids, len(vocab), w2i["<eos>"])
    ceil.update(compute_trigram_ceiling(train_ids, eval_ids, len(vocab), w2i["<eos>"]))
    print(
        f"  Corpus: {n_train:,} train + {n_eval:,} eval | "
        f"Bigram: T1={ceil['bigram_top1_pct']}% T5={ceil['bigram_top5_pct']}% PPL={ceil['bigram_ppl']} | "
        f"Trigram: T1={ceil['trigram_top1_pct']}% T5={ceil['trigram_top5_pct']}% PPL={ceil['trigram_ppl']}\n"
    )

    seed = 7
    sheet = MorphogenCorticalSheet(vocab_size=256, p_col=16, n_grp=32, dt=0.10, seed=seed, use_morphogens=True, use_critical_period=True)
    hatl = HierarchicalATL96(vocab_size=256, n_ant_ch=256, dt=0.10, seed=seed + 12)
    cortex = FiveAreaHHCortex(
        vocab_size=256, p_ltm=64, dt=0.10, seed=seed,
        use_stm=False, use_conj_tri=True, use_conj_4g=True, use_semantic=False,
        allow_unk_conj=True, allow_bos=True, use_item256=True, boundary_circuit=True,
        p_tri_mc=p_tri_mc, p_4g_mc=p_4g_mc, structural_conj=True, w_nascent_tri=1.00, w_nascent_4g=0.50,
        extra_stm_ch=448,
    )
    C, mc_ibg = build_disjoint_minicolumn_code(256, p_ltm=64, hetero_span=0.85, seed=seed)
    cortex.word_ltm_codes = C
    cortex.mc_ibg = mx.array(mc_ibg)
    cortex.reset_state(reset_weights=True)

    # Channel routing:
    #   ch0 .. ch0+255       -> Branch 8 (Posterior + Middle Morphogen Sheet)
    #   ch0+256 .. ch0+511   -> Branch 9 (Anterior Zero-Collision Entity I_CAN)
    #   ch0+512              -> Branch 8 (BOS onset)
    #   ch0+513 .. ch0+608   -> Branch 9 (PFC-SemWM-96 persistent story concepts!)
    #   ch0+609 .. ch0+704   -> Branch 9 (ATL-Pred-96 top-down predicted next-concept bias!)
    ch0 = cortex.ch_bank_0
    ch_bos = ch0 + 512
    ch_wm_0, ch_wm_1 = ch0 + 513, ch0 + 513 + NE_H
    ch_pr_0, ch_pr_1 = ch_wm_1, ch_wm_1 + NE_H
    cortex.ch2br[ch0 : ch0 + 256] = 8
    cortex.ch2br[ch0 + 256 : ch0 + 512] = 9
    cortex.ch2br[ch_bos] = 8
    cortex.ch2br[ch_wm_0 : ch_wm_1] = 9
    cortex.ch2br[ch_pr_0 : ch_pr_1] = 9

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

    def run_chunk_hier(word_ids: np.ndarray, do_learn: bool, maturity: float, wm_g: float, pr_g: float):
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

        # 1. CONCURRENT Metal Dispatch: Morphogen Sheet + Structural Conjunctive Tri + 4-Gram ALL IN PARALLEL!
        recycled_chs = []
        sh_mx = sheet.run_chunk(word_ids, maturity=maturity, n_bins_w=n_bins_w, pre_bins=pre_bins, teach_end=teach_end, sync=False)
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

        # 2. Single-Threadgroup Fused 3-Population Hierarchical Semantic Cortex (ATL-96 + SemWM-96 + ATL-Pred-96)!
        sh_flat = np.array(sh_mx, dtype=np.float32).reshape(n_bins_tot, 512)
        ant_pre = np.clip(np.maximum(0.0, sh_flat.reshape(W, n_bins_w, 512)[:, 2:8, 256:].mean(axis=1) - 2.0) / 12.0, 0.0, 1.3)
        _, wm_r, pred_r = hatl.run_chunk(
            word_ids, pw1_arr, pw2_arr, ant_pre, sheet.last_word_gain,
            do_learn=do_learn, n_bins_w=n_bins_w, pre_bins=pre_bins, teach_end=teach_end,
        )

        # 3. Delayed presynaptic stream -> Area 3 (64 mc = 5,376 HH/PV/DI)
        raw_pre = np.zeros((n_bins_tot, cortex.n_pre_5), dtype=np.float32)
        dec1 = np.exp(-np.arange(n_bins_w, dtype=np.float32) * 10.0 / 90.0) * kw["dec1_amp"]; dec1[6:] = 0.0
        dec2 = np.exp(-np.arange(n_bins_w, dtype=np.float32) * 10.0 / 120.0) * kw["dec2_amp"]; dec2[6:] = 0.0
        for wi in range(W):
            b0 = wi * n_bins_w
            p1_i, p2_i = int(pw1_arr[wi]), int(pw2_arr[wi])
            if 0 <= p1_i < 256: raw_pre[b0:b0 + n_bins_w, p1_i] = dec1
            if 0 <= p2_i < 256: raw_pre[b0:b0 + n_bins_w, 256 + p2_i] = dec2
            if bos_arr[wi] > 0.05: raw_pre[b0:b0 + 6, ch_bos] = bos_arr[wi] * 1.2

        raw_pre[:, cortex.ch_tri_0:cortex.ch_tri_1] = np.clip(np.array(tri_mx, dtype=np.float32) / 60.0, 0.0, 2.0) * kw["tri_amp"]
        raw_pre[:, cortex.ch_4g_0:cortex.ch_4g_1] = np.clip(np.array(g4_mx, dtype=np.float32) / 50.0, 0.0, 2.0) * kw["g4_amp"]
        raw_pre[:, ch0:ch0 + 256] = np.clip(np.maximum(0.0, sh_flat[:, :256] - 2.0) / 35.0, 0.0, 1.3)
        raw_pre[:, ch0 + 256:ch0 + 512] = np.clip(np.maximum(0.0, sh_flat[:, 256:] - 2.0) / 12.0, 0.0, 1.3)
        if wm_g > 0.0:
            raw_pre[:, ch_wm_0:ch_wm_1] = np.clip(np.maximum(0.0, wm_r - 2.0) / 25.0, 0.0, 1.3) * wm_g
        if pr_g > 0.0:
            raw_pre[:, ch_pr_0:ch_pr_1] = np.clip(np.maximum(0.0, pred_r - 2.0) / 25.0, 0.0, 1.3) * pr_g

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

        # 4. Habituation-weighted 30 ms Sharp-Wave Ripple Replay of Area 3 pred<->obs substitution pairs
        if do_learn:
            _, rs_tr = decode_reverse_cosine(ps_np, C)
            rs_tr[:, :2] = -1e9
            top_pred = np.argmax(rs_tr, axis=1)
            top_sc = rs_tr[np.arange(W), top_pred]
            hab = sheet.input_hab
            pa, pb, pw = [], [], []
            for wi in range(W):
                obs_w = int(word_ids[wi]); pr_w = int(top_pred[wi])
                if obs_w > 1 and pr_w > 1 and obs_w != pr_w and top_sc[wi] > 0.25:
                    w_sal = float(hab[obs_w] * hab[pr_w])
                    if w_sal > 0.20:
                        pa.append(pr_w); pb.append(obs_w); pw.append(w_sal)
            if pa:
                hatl.run_ripple_replay(np.array(pa[:40], np.int32), np.array(pb[:40], np.int32), np.array(pw[:40], np.float32), eta_rip=0.018)
        return ps_np, np.array(teach_spk, np.float32)

    # Train across n_train continuous words
    t_tr = time.perf_counter()
    chunk_size = 256
    burst_tp = burst_fn = burst_fp = burst_tn = 0
    for i in range(0, len(train_ids), chunk_size):
        mat = min(1.0, float(i) / crit_words)
        chunk = train_ids[i:i + chunk_size]
        _, t_spk = run_chunk_hier(chunk, do_learn=True, maturity=mat, wm_g=args.wm_gain, pr_g=args.pred_gain)
        is_tgt = C[chunk] > 0.5; is_bst = t_spk >= 7
        burst_tp += int(np.sum(is_tgt & is_bst)); burst_fn += int(np.sum(is_tgt & ~is_bst))
        burst_fp += int(np.sum(~is_tgt & is_bst)); burst_tn += int(np.sum(~is_tgt & ~is_bst))
        if (i + chunk_size) % 16384 == 0:
            el = time.perf_counter() - t_tr
            print(f"    ... trained {i + chunk_size:6d}/{n_train} words in {el:5.1f}s ({(i + chunk_size)/el:5.1f} w/s) | Ovfl={cortex.overflow_bins}/{cortex.overflow_elig} maxAct={cortex.max_act_seen}")
    train_s = time.perf_counter() - t_tr
    print(f"  Training done: {n_train:,} words in {train_s:.1f}s ({n_train/train_s:.1f} w/s) | Burst={100*burst_tp/max(1,burst_tp+burst_fn):.2f}%/FP={100*burst_fp/max(1,burst_fp+burst_tn):.5f}%\n")

    # Test A + Test C: Emergent ATL-96 geometry + Hierarchical ATL-Pred-96 next-concept prediction!
    geom = measure_hier_atl_geometry(hatl, sheet, eval_ids, vocab, w2i)
    print("  --- Test A & C: Emergent ATL-96 Geometry + Hierarchical Concept-to-Concept Prediction ---")
    print(
        f"    ATL-96 active={geom['active_atl_cells']}/96 (k/w={geom['mean_atl_k']}) | "
        f"ATL-Pred-96 active={geom['active_pred_cells']}/96 (k/w={geom['mean_pred_k']}) | "
        f"Next-Concept Cos={geom['next_concept_cos']:.3f} (vs Shuffled={geom['next_concept_shuf_cos']:.3f}) | "
        f"Top-5 Concept Hit={geom['next_concept_top5_hit_pct']}%"
    )
    g = geom["groups"]
    print(
        f"    Isolated Basal W_sens | Female Δ={g['female']['delta']:+.3f} ({g['female']['within']:.2f}v{g['female']['between']:.2f}) "
        f"| Male Δ={g['male']['delta']:+.3f} ({g['male']['within']:.2f}v{g['male']['between']:.2f}) "
        f"| Animal Δ={g['animals']['delta']:+.3f} | Place Δ={g['places']['delta']:+.3f} | F×M cross={geom['female_vs_male_cross']:.3f}"
    )
    for q, nns in geom["nearest_neighbors"].items():
        print(f"      {q:7s} -> {nns}")

    # Test B + Separate Acute Causal Ablations
    print("\n  --- Test B: End-to-End Evaluation & Separate Causal Ablations ---")
    def eval_mode(wm_g: float, pr_g: float, tag: str, verbose_probes: bool = False) -> dict:
        sheet.reset_state(); hatl.reset_state(reset_weights=False); cortex.reset_state(reset_weights=False)
        t_ev = time.perf_counter()
        all_rate = []
        for i in range(0, len(eval_ids), chunk_size):
            ps, _ = run_chunk_hier(eval_ids[i:i + chunk_size], do_learn=False, maturity=1.0, wm_g=wm_g, pr_g=pr_g)
            _, rs = decode_reverse_cosine(ps, C)
            all_rate.append(rs)
        eval_s = time.perf_counter() - t_ev
        rate_scores = np.concatenate(all_rate, axis=0)

        eos_id = w2i["<eos>"]
        ext_names = list(dict.fromkeys(list(COMMON_NAMES) + ["timmy", "tim", "tom", "sam", "max", "ben", "lily", "mia", "lucy", "anna", "emma"]))
        name_ids = [w2i[w] for w in ext_names if w in w2i]
        tri_map = cortex.conj_tri.alloc_map

        t1_l, t5_l, rr_l, nll_l, kt_t1, kt_nll, pron_pair_l, pron_pair_m, pron_pair_f, pron_cued_l, pron_uncued_l, name_l = (
            [], [], [], [], [], [], [], [], [], [], [], []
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
            hit1 = 1.0 if rk <= 1.0 else 0.0
            t1_l.append(hit1); t5_l.append(1.0 if rk <= 5.0 else 0.0); rr_l.append(1.0 / rk)
            rs = np.maximum(rate_scores[t, 1:], 0.0) + 0.015
            nll = -float(np.log(rs[wid - 1] / rs.sum()))
            nll_l.append(nll)
            p1, p2 = int(eval_ids[t - 1]), (int(eval_ids[t - 2]) if t >= 2 else -1)
            if p1 > 1 and p2 > 1 and ((p1, p2) in tri_map):
                kt_t1.append(hit1); kt_nll.append(nll)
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

        # Build in-vocab counterbalanced rare-name transfer probes (works across both 16k and 80k vocabs!)
        f_rare = [n for n in ("mia", "anna", "lucy") if n in w2i][:2]
        m_rare = [n for n in ("sam", "jack", "tom", "max") if n in w2i][:2]
        dyn_probes = []
        frames = [
            ("once upon a time there was a little {role} named {nm} went to the park and", ("she", "he")),
            ("once upon a time there was a little {role} named {nm} was so happy that",    ("she", "he")),
            ("one day {nm} went to the park and played with",                              ("her", "his")),
            ("one day {nm} saw a big dog and",                                             ("she", "he")),
            ("{nm} was very happy and",                                                    ("she", "he")),
            ("{nm} wanted to go to the store and",                                         ("she", "he")),
        ]
        for idx_f, (tmpl, (fw, mw)) in enumerate(frames):
            fn = f_rare[idx_f % len(f_rare)]
            mn = m_rare[idx_f % len(m_rare)]
            dyn_probes.append(("female", fn, tmpl.format(role="girl", nm=fn), fw, mw))
            dyn_probes.append(("male",   mn, tmpl.format(role="boy",  nm=mn), mw, fw))

        transfer_hits, transfer_margins = [], []
        for g_lbl, nm, prefix, tgt_w, cmp_w in dyn_probes:
            toks = prefix.split() + [tgt_w, cmp_w]
            if not all(w in w2i for w in toks):
                continue
            sheet.reset_state(); hatl.reset_state(reset_weights=False); cortex.reset_state(reset_weights=False)
            _ = run_chunk_hier(np.append(eval_ids[:256], w2i["<eos>"]), do_learn=False, maturity=1.0, wm_g=wm_g, pr_g=pr_g)
            seq = [w2i[w] for w in prefix.split()] + [w2i[tgt_w]]
            ps_q, _ = run_chunk_hier(np.array(seq, np.int32), do_learn=False, maturity=1.0, wm_g=wm_g, pr_g=pr_g)
            _, rs_q = decode_reverse_cosine(ps_q, C)
            sc_last = rs_q[-1]
            t_v, c_v = float(sc_last[w2i[tgt_w]]), float(sc_last[w2i[cmp_w]])
            h = 1.0 if t_v > c_v else (0.5 if t_v == c_v else 0.0)
            transfer_hits.append(h); transfer_margins.append(t_v - c_v)
            if verbose_probes:
                print(f"      RareProbe [{g_lbl:6s} {nm:4s}] {tgt_w}({t_v:.2f}) vs {cmp_w}({c_v:.2f}) -> {'WIN' if h==1 else ('TIE' if h==0.5 else 'LOSS')}")

        log_ppl, _ = calibrated_softmax_ppl(np.log(np.maximum(rate_scores, 0.0) + 0.015), eval_ids, eos_id, cal_n=250)
        res = dict(
            tag=tag,
            top1_pct=round(100.0 * float(np.mean(t1_l)), 2),
            top5_pct=round(100.0 * float(np.mean(t5_l)), 2),
            mrr=round(float(np.mean(rr_l)), 4),
            linear_spiking_ppl=round(float(np.exp(np.mean(nll_l))), 2),
            diag_log_rate_ppl=round(log_ppl, 2),
            known_tri_top1_pct=round(100.0 * float(np.mean(kt_t1)), 2) if kt_t1 else None,
            known_tri_ppl=round(float(np.exp(np.mean(kt_nll))), 2) if kt_nll else None,
            pronoun_pair_acc=round(100.0 * float(np.mean(pron_pair_l)), 2),
            pronoun_balanced_acc=round(50.0 * (float(np.mean(pron_pair_m)) + float(np.mean(pron_pair_f))), 2),
            pronoun_cued_acc=round(100.0 * float(np.mean(pron_cued_l)), 2),
            pronoun_uncued_acc=round(100.0 * float(np.mean(pron_uncued_l)), 2),
            rare_transfer_acc=round(100.0 * float(np.mean(transfer_hits)), 2),
            rare_transfer_margin=round(float(np.mean(transfer_margins)), 4),
            name_auc=round(100.0 * float(np.mean(name_l)), 2),
            overflow=f"{cortex.overflow_bins}/{cortex.overflow_elig}",
            max_act=cortex.max_act_seen,
            train_wps=round(n_train / train_s, 1),
            eval_wps=round(n_eval / eval_s, 1),
        )
        print(
            f"  [{tag:28s}] T1={res['top1_pct']:5.2f}% T5={res['top5_pct']:5.2f}% LinPPL={res['linear_spiking_ppl']:5.2f} "
            f"KT_PPL={res['known_tri_ppl']:5.2f} | Pron1v1={res['pronoun_pair_acc']:5.1f}% Bal={res['pronoun_balanced_acc']:5.1f}% "
            f"(Cued={res['pronoun_cued_acc']:5.1f}% Uncued={res['pronoun_uncued_acc']:5.1f}%) | RareXfer={res['rare_transfer_acc']:5.1f}% "
            f"(m={res['rare_transfer_margin']:+.3f}) | Name={res['name_auc']:5.1f}% | Ovfl={res['overflow']} | {res['train_wps']:.0f}w/s"
        )
        return res

    r_full = eval_mode(args.wm_gain, args.pred_gain, "Full (SemWM + ATL-Pred)", verbose_probes=True)
    r_nopr = eval_mode(args.wm_gain, 0.0, "Silence ATL-Pred Only")
    r_nowm = eval_mode(0.0, args.pred_gain, "Silence SemWM Only")
    r_none = eval_mode(0.0, 0.0, "Silence Both SemWM & Pred")

    os.makedirs("results", exist_ok=True)
    out_path = f"results/step2_exp20_hier_atl_{args.mode}.json"
    with open(out_path, "w") as f:
        json.dump(dict(
            mode=args.mode,
            n_total_hh_neurons=n_total,
            ceilings=ceil,
            geometry_and_concept_pred=geom,
            evals=[r_full, r_nopr, r_nowm, r_none],
        ), f, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
