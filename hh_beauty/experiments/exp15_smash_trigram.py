"""Step 2 Experiment 15: Smash the Trigram Ceiling with Familiarity-Gated Heterogeneous DI,
Mature Conditional Trigram Plasticity, Weak-Synapse AMPA Calibration, Zero-Collision 256-ch
Area 2 I_CAN Story Memory, Physiological BOS Event-Boundary Clearance, and 1,024 4-Grams.

Usage:
  PYTHONPATH=.:src .venv/bin/python -u experiments/exp15_smash_trigram.py --mode abl16k
  PYTHONPATH=.:src .venv/bin/python -u experiments/exp15_smash_trigram.py --mode scale80k
"""

import argparse
import json
import os
import time
import numpy as np
import mlx.core as mx

from hh_cortex_lm.cortex_5area import FiveAreaHHCortex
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
from experiments.exp14_calibrated_sst_consolidation import base_kw_exp13_anchor, generate_exp14_prose


def run_exp15_arm(
    name: str,
    train_ids: np.ndarray,
    eval_ids: np.ndarray,
    vocab: list[str],
    w2i: dict[str, int],
    model_kw: dict,
    kw_override: dict,
    eta_ltm: float = 0.020,
    chunk_size: int = 256,
    do_gen: bool = False,
):
    p_ltm = int(model_kw.pop("p_ltm", 40)) if "p_ltm" in model_kw else 40
    cortex = FiveAreaHHCortex(
        vocab_size=len(vocab),
        p_ltm=p_ltm,
        seed=7,
        use_stm=True,
        use_conj_tri=True,
        use_conj_4g=True,
        use_semantic=False,
        allow_unk_conj=True,
        hab_tau_s=15.0,
        hab_deplete=0.35,
        **model_kw,
    )
    C, mc_ibg = build_disjoint_minicolumn_code(len(vocab), p_ltm=p_ltm, hetero_span=0.85, seed=7)
    cortex.word_ltm_codes = C
    cortex.mc_ibg = mx.array(mc_ibg)
    cortex.reset_state(reset_weights=True)

    # Anchor on Exp 14H-2 winning baseline
    kw = base_kw_exp13_anchor()
    kw.update(
        tau_NMDA_ltm=30.0,
        dec_cut=6,
        dec1_amp=1.8,
        dec2_amp=1.4,
        tri_amp=1.9,
        g4_amp=1.8,
        ampa_gain=1.40,
        nmda_gain=0.95,
        us_v_half=-20.0,
        us_v_beta=8.0,
        g_sd_basal=0.076,
        g_sd_obl=0.088,
        g_sd_api=0.040,
        w_max=0.55,
        w_max_obl=0.50,
        w_max_api=0.08,
        I_bg_e=6.80,
        eta_skip2=0.75,
        eta_tri=1.60,
        eta_4g=1.35,
        eta_distal=1.20,
        exc_spk_scale=0.060,
        exc_v_scale=0.15,
        eta_exc=0.003,
        w_conj_to_di=0.055,
        w_di_to_basal=0.018,
        tau_GABA_basal=12.0,
        di_fam_gated=True,
        di_het=True,
        unk_rel=0.25,
        conj_g_ampa_in=0.036,
        eta_min=0.004,
        cons_tau_s=300.0,
        cons_inc=0.025,
    )
    kw.update(kw_override)

    # Full-stream burst confusion measurement across ALL training chunks (GPT-6.3 audit requirement!)
    t0 = time.perf_counter()
    burst_tp = burst_fn = burst_fp = burst_tn = 0
    burst_th = int(kw["burst_th"])
    for i in range(0, len(train_ids), chunk_size):
        chunk = train_ids[i:i + chunk_size]
        out_tr = cortex.run_chunk(chunk, do_learn=True, eta_ltm=eta_ltm, plasticity_kwargs=dict(kw, return_arrays=True))
        t_spk = out_tr["teach_spk"]
        is_tgt = C[chunk] > 0.5
        is_bst = t_spk >= burst_th
        burst_tp += int(np.sum(is_tgt & is_bst))
        burst_fn += int(np.sum(is_tgt & ~is_bst))
        burst_fp += int(np.sum(~is_tgt & is_bst))
        burst_tn += int(np.sum(~is_tgt & ~is_bst))
    train_s = time.perf_counter() - t0

    # Eval
    t1 = time.perf_counter()
    all_rate, all_pred, all_plat = [], [], []
    for i in range(0, len(eval_ids), chunk_size):
        out = cortex.run_chunk(eval_ids[i:i + chunk_size], do_learn=False, eta_ltm=0.0, plasticity_kwargs=kw)
        _, rs = decode_reverse_cosine(out["pred_spk"], C)
        all_rate.append(rs)
        all_pred.append(out["pred_spk"])
        all_plat.append(out["n_plateaus"])
    eval_s = time.perf_counter() - t1

    rate_scores = np.concatenate(all_rate, axis=0)
    pred_spk = np.concatenate(all_pred, axis=0)
    n_plat = np.concatenate(all_plat, axis=0)
    W_all = cortex.get_W_dense()
    i_exc = cortex.get_i_exc()

    male_ids = [w2i[w] for w in MALE_PRONOUNS if w in w2i]
    fem_ids = [w2i[w] for w in FEMALE_PRONOUNS if w in w2i]
    name_ids = [w2i[w] for w in COMMON_NAMES if w in w2i]
    eos_id = w2i["<eos>"]
    tri_map = cortex.conj_tri.alloc_map if cortex.conj_tri is not None else {}

    top1_hits, top5_hits, rr_list, nll_list = [], [], [], []
    top1_known_tri, nll_known_tri = [], []
    top1_longlag, nll_longlag = [], []
    silent_tgt, tie_at_top1 = [], []
    nll_silent, nll_active = [], []
    pronoun_hits, name_hits = [], []
    last_name_pos = {}
    last_word_pos = {}

    for t in range(1, len(eval_ids)):
        wid = int(eval_ids[t])
        if wid == eos_id:
            last_name_pos.clear()
            last_word_pos.clear()
            continue
        if wid == 0:
            continue

        sc = rate_scores[t].copy()
        sc[0] = -1e9
        target_sc = sc[wid]
        better = int(np.sum(sc[1:] > target_sc))
        tied = int(np.sum(sc[1:] == target_sc)) - 1
        rank = 1.0 + better + 0.5 * max(0, tied)
        t1_hit = 1.0 if rank <= 1.0 else 0.0
        top1_hits.append(t1_hit)
        top5_hits.append(1.0 if rank <= 5.0 else 0.0)
        rr_list.append(1.0 / rank)
        is_sil = (target_sc <= 1e-6)
        silent_tgt.append(1.0 if is_sil else 0.0)
        tie_at_top1.append(1.0 if (better == 0 and tied > 0) else 0.0)

        rs = np.maximum(rate_scores[t, 1:], 0.0) + 0.015
        nll = -float(np.log(rs[wid - 1] / np.sum(rs)))
        nll_list.append(nll)
        if is_sil:
            nll_silent.append(nll)
        else:
            nll_active.append(nll)

        p1 = int(eval_ids[t - 1])
        p2 = int(eval_ids[t - 2]) if t >= 2 else -1
        if p1 > 1 and p2 > 1 and ((p1, p2) in tri_map):
            top1_known_tri.append(t1_hit)
            nll_known_tri.append(nll)

        if wid in last_word_pos and (t - last_word_pos[wid]) >= 10:
            top1_longlag.append(t1_hit)
            nll_longlag.append(nll)
        last_word_pos[wid] = t

        if wid in male_ids and fem_ids:
            s_m, s_f = float(np.mean(sc[male_ids])), float(np.mean(sc[fem_ids]))
            pronoun_hits.append(1.0 if s_m > s_f else (0.5 if s_m == s_f else 0.0))
        elif wid in fem_ids and male_ids:
            s_m, s_f = float(np.mean(sc[male_ids])), float(np.mean(sc[fem_ids]))
            pronoun_hits.append(1.0 if s_f > s_m else (0.5 if s_f == s_m else 0.0))

        if wid in name_ids:
            if wid in last_name_pos and (t - last_name_pos[wid]) >= 10:
                others = [nid for nid in name_ids if nid != wid]
                if others:
                    s_t, s_o = sc[wid], sc[others]
                    name_hits.append(float((np.sum(s_t > s_o) + 0.5 * np.sum(s_t == s_o)) / len(others)))
            last_name_pos[wid] = t

    sm_rate_ppl, sm_b = calibrated_softmax_ppl(rate_scores, eval_ids, eos_id, cal_n=250)
    log_rate_ppl, _ = calibrated_softmax_ppl(np.log(np.maximum(rate_scores, 0.0) + 0.015), eval_ids, eos_id, cal_n=250)

    gen_samples = []
    if do_gen:
        for prm in [
            ["once", "upon", "a"],
            ["tim", "was", "a", "little"],
            ["lily", "went", "to", "the"],
            ["she", "wanted", "to"],
            ["one", "day", "he"],
        ]:
            gen_samples.append(generate_exp14_prose(cortex, C, vocab, w2i, kw, prm, n_gen=32, top_k=5))

    n_tri_alloc = cortex.conj_tri.n_allocated if cortex.conj_tri is not None else 0
    n_4g_alloc = cortex.conj_4g.n_allocated if cortex.conj_4g is not None else 0
    exc_lo_pct = 100.0 * float(np.mean(i_exc <= kw["exc_min"] + 1e-4))
    b_sens = 100.0 * burst_tp / max(1, burst_tp + burst_fn)
    b_fp = 100.0 * burst_fp / max(1, burst_fp + burst_tn)
    total_words = len(train_ids) + len(eval_ids)
    total_wall = train_s + eval_s

    res = dict(
        name=name,
        n_total_hh_neurons=3000 + 3360 + cortex.p_tri_mc * 80 + cortex.p_4g_mc * 80,
        n_tri_allocated=n_tri_alloc,
        n_4g_allocated=n_4g_alloc,
        n_train=len(train_ids),
        n_eval_tokens=len(top1_hits),
        top1_pct=round(100.0 * float(np.mean(top1_hits)), 2),
        top5_pct=round(100.0 * float(np.mean(top5_hits)), 2),
        mrr=round(float(np.mean(rr_list)), 4),
        linear_spiking_ppl=round(float(np.exp(np.mean(nll_list))), 2),
        diag_softmax_rate_ppl=round(sm_rate_ppl, 2),
        diag_log_rate_ppl=round(log_rate_ppl, 2),
        known_tri_top1_pct=round(100.0 * float(np.mean(top1_known_tri)), 2) if top1_known_tri else None,
        known_tri_ppl=round(float(np.exp(np.mean(nll_known_tri))), 2) if nll_known_tri else None,
        longlag_top1_pct=round(100.0 * float(np.mean(top1_longlag)), 2) if top1_longlag else None,
        longlag_ppl=round(float(np.exp(np.mean(nll_longlag))), 2) if nll_longlag else None,
        pronoun_acc=round(100.0 * float(np.mean(pronoun_hits)), 2) if pronoun_hits else None,
        name_auc=round(100.0 * float(np.mean(name_hits)), 2) if name_hits else None,
        ltm_pre_hz=round(float(pred_spk.mean() / 0.060), 2),
        diagnostics=dict(
            silent_target_pct=round(100.0 * float(np.mean(silent_tgt)), 2),
            top1_tie_pct=round(100.0 * float(np.mean(tie_at_top1)), 2),
            nll_silent_mean=round(float(np.mean(nll_silent)), 3) if nll_silent else 0.0,
            nll_active_mean=round(float(np.mean(nll_active)), 3) if nll_active else 0.0,
            burst_sens_pct=round(b_sens, 3),
            burst_fp_pct=round(b_fp, 5),
            i_exc_mean=round(float(i_exc.mean()), 3),
            i_exc_lo_clamp_pct=round(exc_lo_pct, 2),
            overflow_bins=cortex.overflow_bins,
            overflow_elig=cortex.overflow_elig,
            max_act_seen=cortex.max_act_seen,
            max_elig_seen=cortex.max_elig_seen,
        ),
        wmax_zones=dict(
            basal=round(float(W_all[:, 0:256].max()), 3),
            w2=round(float(W_all[:, 256:512].max()), 3),
            tri=round(float(W_all[:, cortex.ch_tri_0:cortex.ch_tri_1].max()), 3),
            g4=round(float(W_all[:, cortex.ch_4g_0:cortex.ch_4g_1].max()), 3),
            bank256=round(float(W_all[:, cortex.ch_bank_0:cortex.ch_bank_1].max()), 3),
            stm=round(float(W_all[:, cortex.ch_stm_0:cortex.ch_stm_1].max()), 3),
        ),
        gen_samples=gen_samples,
        words_per_sec=round(total_words / total_wall, 1),
        train_wps=round(len(train_ids) / train_s, 1),
        eval_wps=round(len(eval_ids) / eval_s, 1),
        wall_s=round(total_wall, 2),
    )
    d = res["diagnostics"]
    print(
        f"  {name:<38s} | T1={res['top1_pct']:5.2f}% T5={res['top5_pct']:5.2f}% MRR={res['mrr']:.4f} "
        f"LinPPL={res['linear_spiking_ppl']:5.2f} SmRt={res['diag_softmax_rate_ppl']:5.2f} LogRt={res['diag_log_rate_ppl']:5.2f} | "
        f"Pron={res['pronoun_acc']:5.1f}% Name={res['name_auc']:5.1f}% | Pre={res['ltm_pre_hz']:4.2f}Hz | {res['words_per_sec']:.0f}w/s"
    )
    print(
        f"    KnownTri({len(top1_known_tri)}): T1={res['known_tri_top1_pct']}% PPL={res['known_tri_ppl']} | "
        f"LongLag({len(top1_longlag)}): T1={res['longlag_top1_pct']}% PPL={res['longlag_ppl']} | "
        f"Sil={d['silent_target_pct']:.1f}% Tie={d['top1_tie_pct']:.1f}% | "
        f"Burst(FULL)={d['burst_sens_pct']:.2f}%/FP={d['burst_fp_pct']:.5f}% | "
        f"Ovfl={d['overflow_bins']}/{d['overflow_elig']} maxAct={d['max_act_seen']}"
    )
    n_tri_rec = cortex.conj_tri.n_recycled if cortex.conj_tri is not None else 0
    n_4g_rec = cortex.conj_4g.n_recycled if cortex.conj_4g is not None else 0
    print(f"    Wmax: {res['wmax_zones']} | Alloc(tri/4g)={n_tri_alloc}/{n_4g_alloc} | Recycled(tri/4g)={n_tri_rec}/{n_4g_rec}")
    for gs in gen_samples:
        print(f"    [EXP15 HH] {gs}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["abl16k", "smash16k", "ko16k", "final16k", "break16k", "smash_final16k", "aim1_16k", "scale80k"], default="abl16k")
    args = ap.parse_args()

    n_train, n_eval = (80000, 2500) if args.mode == "scale80k" else (16000, 2500)
    print("=" * 154)
    print(f"STEP 2 EXP 15 ({args.mode}): Familiarity-Gated Het-DI + Mature Trigrams + WeakAMPA + Zero-Collision 256-ch Item STM + Phys BOS + 1024-4G")
    print("=" * 154)

    ids, vocab, w2i = load_tinystories(max_tokens=n_train + n_eval, vocab_size=256)
    train_ids, eval_ids = ids[:n_train], ids[n_train:]
    unk_pct = 100.0 * float(np.mean(ids == 0))
    ceil = compute_exact_ceilings(train_ids, eval_ids, len(vocab), w2i["<eos>"])
    ceil.update(compute_trigram_ceiling(train_ids, eval_ids, len(vocab), w2i["<eos>"]))
    print(f"  Corpus: {n_train} train + {n_eval} eval | vocab={len(vocab)} | <unk>={unk_pct:.1f}% (excluded from target)")
    print(
        f"  Exact Ceilings: Unigram={ceil['unigram_ppl']} | "
        f"Bigram+Uni: T1={ceil['bigram_top1_pct']}% T5={ceil['bigram_top5_pct']}% PPL={ceil['bigram_ppl']} | "
        f"Trigram+Bi+Uni: T1={ceil['trigram_top1_pct']}% T5={ceil['trigram_top5_pct']}% PPL={ceil['trigram_ppl']}\n"
    )

    if args.mode == "abl16k":
        arms = [
            (
                "15A1: SmoothFamTri + HetFamDI",
                dict(),
                dict(tri_rule_mode=1),
                0.020, False,
            ),
            (
                "15A2: HebbBoundTri + HetFamDI",
                dict(),
                dict(tri_rule_mode=2, alpha_tri_hebb=0.08, w_max_obl=0.40),
                0.020, False,
            ),
            (
                "15B1: 15A1 + WeakAMPA(0.60,K=.015)",
                dict(),
                dict(tri_rule_mode=1, ampa_weak_boost=0.60, ampa_weak_K=0.015),
                0.020, False,
            ),
            (
                "15C1: 15B1 + Item256 + PhysBOS + 1024-4G",
                dict(use_item256=True, item_diag_w=0.006, boundary_circuit=True, allow_bos=True, p_4g_mc=16),
                dict(tri_rule_mode=1, ampa_weak_boost=0.60, ampa_weak_K=0.015, item_stp_U=0.20, item_stp_tau_ms=500.0),
                0.020, True,
            ),
            (
                "15C2: 15A2(Hebb) + WkAMPA + Item256+BOS+4G",
                dict(use_item256=True, item_diag_w=0.006, boundary_circuit=True, allow_bos=True, p_4g_mc=16),
                dict(tri_rule_mode=2, alpha_tri_hebb=0.08, w_max_obl=0.40, ampa_weak_boost=0.60, ampa_weak_K=0.015, item_stp_U=0.20, item_stp_tau_ms=500.0),
                0.020, True,
            ),
        ]
    elif args.mode == "smash16k":
        m_full = dict(use_item256=True, item_diag_w=0.006, boundary_circuit=True, allow_bos=True, p_4g_mc=16)
        m_fast_tri = dict(use_item256=True, item_diag_w=0.006, boundary_circuit=True, allow_bos=True, p_tri_mc=64, p_4g_mc=16, min_seen_tri=1)
        b_hebb = dict(
            burst_th=6,
            ampa_weak_boost=0.60, ampa_weak_K=0.020, nmda_weak_boost=0.80,
            w_prune=0.0015, item_stp_U=0.20, item_stp_tau_ms=500.0,
        )
        arms = [
            (
                "15S-1: 15C2 + Burst6 + WkNMDA(.8) + Prune",
                m_full,
                {**b_hebb, "tri_rule_mode": 2, "alpha_tri_hebb": 0.08, "w_max_obl": 0.45},
                0.020, False,
            ),
            (
                "15S-2: UnifiedHebb(ALL) + WkNMDA + DI(.024)",
                m_full,
                {**b_hebb, "tri_rule_mode": 3, "alpha_bas_hebb": 0.055, "alpha_tri_hebb": 0.09, "w_max": 0.42, "w_max_obl": 0.50, "w_di_to_basal": 0.024, "tau_GABA_basal": 15.0},
                0.020, True,
            ),
            (
                "15S-3: UnifiedHebb + HighNMDA(1.30,Wk1.2) + DI(.028)",
                m_full,
                {**b_hebb, "tri_rule_mode": 3, "alpha_bas_hebb": 0.055, "alpha_tri_hebb": 0.09, "w_max": 0.42, "w_max_obl": 0.50, "nmda_gain": 1.30, "nmda_weak_boost": 1.20, "w_di_to_basal": 0.028, "tau_GABA_basal": 15.0},
                0.020, True,
            ),
            (
                "15S-4: UnifiedHebb + 4096Tri(min1) + HighNMDA",
                m_fast_tri,
                {**b_hebb, "tri_rule_mode": 3, "alpha_bas_hebb": 0.055, "alpha_tri_hebb": 0.10, "w_max": 0.42, "w_max_obl": 0.50, "nmda_gain": 1.25, "nmda_weak_boost": 1.10, "w_di_to_basal": 0.026, "tau_GABA_basal": 15.0},
                0.020, True,
            ),
        ]
    elif args.mode == "ko16k":
        m_ko40 = dict(use_item256=True, item_diag_w=0.006, boundary_circuit=True, allow_bos=True, p_tri_mc=64, p_4g_mc=16, min_seen_tri=1, min_seen_4g=2)
        m_ko48 = dict(**m_ko40, p_ltm=48)
        k_base = dict(
            burst_th=6, tri_rule_mode=2, alpha_tri_hebb=0.095, w_max=0.50, w_max_obl=0.50,
            nmda_gain=1.25, ampa_weak_boost=0.70, ampa_weak_K=0.022, nmda_weak_boost=1.20,
            w_prune=0.0015, w_di_to_basal=0.024, tau_GABA_basal=15.0,
            item_stp_U=0.20, item_stp_tau_ms=500.0,
        )
        arms = [
            (
                "15K-1: 15S1(VoltBas+HebbTri)+4096Tri(m1)+4G(m2)",
                dict(m_ko40),
                {**k_base},
                0.020, True,
            ),
            (
                "15K-2: 15K1 + DeepWeakCal(gN=1.5,Wk=1.6,Vh=-24)",
                dict(m_ko40),
                {**k_base, "nmda_gain": 1.50, "nmda_weak_boost": 1.60, "ampa_weak_boost": 0.90, "ampa_weak_K": 0.025, "us_v_half": -24.0, "us_v_beta": 9.0, "w_di_to_basal": 0.028},
                0.020, True,
            ),
            (
                "15K-3: 15K1 + 48mc (k=12 cells/word, 13.4k HH)",
                dict(m_ko48),
                {**k_base, "nmda_gain": 1.35, "nmda_weak_boost": 1.40},
                0.020, True,
            ),
        ]
    elif args.mode == "final16k":
        m_f48 = dict(use_item256=True, item_diag_w=0.006, boundary_circuit=True, allow_bos=True, p_tri_mc=64, p_4g_mc=16, min_seen_tri=1, min_seen_4g=2, p_ltm=48)
        m_f64 = dict(use_item256=True, item_diag_w=0.006, boundary_circuit=True, allow_bos=True, p_tri_mc=64, p_4g_mc=32, min_seen_tri=1, min_seen_4g=2, p_ltm=64)
        f_base = dict(
            burst_th=6, tri_rule_mode=2, alpha_tri_hebb=0.11, w_max=0.55, w_max_obl=0.55,
            us_v_half=-16.5, us_v_beta=6.5,
            nmda_gain=1.45, ampa_weak_boost=0.80, ampa_weak_K=0.022, nmda_weak_boost=1.50,
            w_prune=0.0015, w_di_to_basal=0.026, tau_GABA_basal=15.0,
            item_stp_U=0.20, item_stp_tau_ms=500.0,
        )
        arms = [
            (
                "15F-1: 48mc + Vh=-16.5 + HighNMDA(1.45,Wk1.5)",
                dict(m_f48),
                {**f_base},
                0.020, True,
            ),
            (
                "15F-2: 64mc(k=16) + 2048-4G + Vh=-16.5 + HighNMDA",
                dict(m_f64),
                {**f_base},
                0.020, True,
            ),
        ]
    elif args.mode == "break16k":
        m_b64 = dict(use_item256=True, item_diag_w=0.010, boundary_circuit=True, allow_bos=True, p_tri_mc=64, p_4g_mc=48, min_seen_tri=1, min_seen_4g=2, p_ltm=64)
        b_base = dict(
            burst_th=7, tri_rule_mode=2, alpha_tri_hebb=0.115, w_max=0.52, w_max_obl=0.65,
            us_v_half=-18.0, us_v_beta=7.0, g_sd_basal=0.074, g_sd_obl=0.092,
            nmda_gain=1.45, ampa_weak_boost=0.80, ampa_weak_K=0.022, nmda_weak_boost=1.55,
            w_prune=0.0015, w_di_to_basal=0.032, tau_GABA_basal=15.0,
            item_stp_U=0.20, item_stp_tau_ms=500.0,
        )
        arms = [
            (
                "15B-1: 64mc + 3072-4G + Vh=-18 + OblCap.65 + DI.032",
                dict(m_b64),
                {**b_base},
                0.020, True,
            ),
            (
                "15B-2: 64mc + 3072-4G + Vh=-15.5 + gN=1.60 + DI.035",
                dict(m_b64),
                {**b_base, "us_v_half": -15.5, "us_v_beta": 6.5, "nmda_gain": 1.60, "nmda_weak_boost": 1.80, "w_di_to_basal": 0.035, "alpha_tri_hebb": 0.125},
                0.020, True,
            ),
        ]
    elif args.mode == "smash_final16k":
        m_sf = dict(use_item256=True, item_diag_w=0.012, boundary_circuit=True, allow_bos=True, p_tri_mc=64, p_4g_mc=48, min_seen_tri=1, min_seen_4g=2, p_ltm=64)
        sf_kw = dict(
            I_teach=13.8, burst_th=7, tri_rule_mode=2, alpha_tri_hebb=0.115, w_max=0.52, w_max_obl=0.68,
            us_v_half=-16.5, us_v_beta=6.5, g_sd_basal=0.074, g_sd_obl=0.092,
            nmda_gain=1.50, ampa_weak_boost=0.80, ampa_weak_K=0.022, nmda_weak_boost=1.60,
            w_prune=0.0015, w_di_to_basal=0.032, tau_GABA_basal=15.0,
            conj_tau_nmda_ms=25.0, conj_g_ampa_in=0.055, conj_g_nmda_in=0.24, conj_g_nmda_4g=0.22, conj_I_bg_e=0.10,
            item_stp_U=0.20, item_stp_tau_ms=500.0,
        )
        arms = [
            (
                "15T3-16k: StrictZeroLeakA4(tau25,ga.055,gn.24/.22)",
                dict(m_sf),
                sf_kw,
                0.020, True,
            ),
        ]
    elif args.mode == "aim1_16k":
        m_a1 = dict(use_item256=True, item_diag_w=0.022, boundary_circuit=True, allow_bos=True, p_tri_mc=64, p_4g_mc=48, min_seen_tri=1, min_seen_4g=2, p_ltm=64)
        a1_kw = dict(
            I_teach=13.8, burst_th=7, tri_rule_mode=2, alpha_tri_hebb=0.115, w_max=0.52, w_max_obl=0.68,
            w_max_api=0.18, g_sd_api=0.055,
            us_v_half=-16.5, us_v_beta=6.5, g_sd_basal=0.074, g_sd_obl=0.092,
            nmda_gain=1.50, ampa_weak_boost=0.80, ampa_weak_K=0.022, nmda_weak_boost=1.60,
            w_prune=0.0015, w_di_to_basal=0.032, tau_GABA_basal=15.0,
            conj_tau_nmda_ms=25.0, conj_g_ampa_in=0.040, conj_g_nmda_in=0.20, conj_g_nmda_4g=0.19, conj_I_bg_e=0.10,
            item_stp_U=0.20, item_stp_tau_ms=500.0,
        )
        arms = [
            (
                "Aim1-16k: ZeroLeakA4(ga.04,gn.20/.19)+ApicalItem+DI",
                dict(m_a1),
                a1_kw,
                0.020, True,
            ),
            (
                "Aim1-16k-V2: Same + Vh=-17.5 + Obl.72 + alpha.125",
                dict(m_a1),
                {**a1_kw, "us_v_half": -17.5, "us_v_beta": 6.8, "w_max_obl": 0.72, "alpha_tri_hebb": 0.125, "w_di_to_basal": 0.035},
                0.020, True,
            ),
        ]
    else:
        arms = [
            (
                "Aim1-80k: ZeroLeakA4(tau25)+64mc+4096Tri+2048-4G+GraceRec",
                dict(use_item256=True, item_diag_w=0.020, boundary_circuit=True, allow_bos=True, p_tri_mc=64, p_4g_mc=32, min_seen_tri=2, min_seen_4g=3, p_ltm=64),
                dict(
                    I_teach=13.8, burst_th=7, tri_rule_mode=2, alpha_tri_hebb=0.115, w_max=0.52, w_max_obl=0.68,
                    w_max_api=0.18, g_sd_api=0.055,
                    us_v_half=-16.5, us_v_beta=6.5, g_sd_basal=0.074, g_sd_obl=0.092,
                    nmda_gain=1.50, ampa_weak_boost=0.80, ampa_weak_K=0.022, nmda_weak_boost=1.60,
                    w_prune=0.0015, recycle_th=0.03, recycle_th_4g=0.01, recycle_grace_words=4000,
                    w_di_to_basal=0.032, tau_GABA_basal=15.0,
                    conj_tau_nmda_ms=25.0, conj_g_ampa_in=0.040, conj_g_nmda_in=0.20, conj_g_nmda_4g=0.19, conj_I_bg_e=0.10,
                    item_stp_U=0.20, item_stp_tau_ms=500.0, eta_min=0.0025, cons_tau_s=600.0, cons_inc=0.020,
                ),
                0.018, True,
            ),
        ]

    results = []
    for name, mkw, ov, eta_ltm, do_gen in arms:
        results.append(run_exp15_arm(
            name=name,
            train_ids=train_ids,
            eval_ids=eval_ids,
            vocab=vocab,
            w2i=w2i,
            model_kw=mkw,
            kw_override=ov,
            eta_ltm=eta_ltm,
            do_gen=do_gen,
        ))

    os.makedirs("results", exist_ok=True)
    out_path = f"results/step2_exp15_{args.mode}.json"
    with open(out_path, "w") as f:
        json.dump(dict(mode=args.mode, ceilings=ceil, arms=results), f, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
