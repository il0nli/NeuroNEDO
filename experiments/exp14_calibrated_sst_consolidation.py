"""Step 2 Experiment 14: Calibrated Intrinsic Excitability, Fast GluN2A Dendritic Decay,
160 Explicit Dendrite-Targeting Inhibitory HH Neurons, and Local Presynaptic Consolidation.

Implements the exact diagnostic interventions identified by persistent GPT-6.3 audit
(docs/codex_diag_exp14_out.md) + dendritic non-decay bug caught in viz/hh_cortex_mesh.html:
  - Arm 14A: Anchor (Exp 13b Arm A reproduction on upgraded coalesced/persistent-OU kernel + full diagnostics)
  - Arm 14B: + Separated r_intrinsic (exc_spk_scale=0.060, exc_v_scale=0.15, eta_exc=0.003) + allow_unk_conj
  - Arm 14C: + Fast Cortical GluN2A NMDA Decay (tau_NMDA_ltm=30ms, cut=6, gN=0.35, us_v_half=-22, beta=9.0)
  - Arm 14D: + 160 Explicit Dendrite-Targeting Inhibitory HH Interneurons (w_conj_to_di=0.040, w_di_to_basal=0.015)
  - Arm 14E: + Local Presynaptic Consolidation (eta: 0.020 -> 0.004, cons_tau_s=300s, cons_inc=0.025)

Usage:
  PYTHONPATH=src .venv/bin/python experiments/exp14_calibrated_sst_consolidation.py --mode abl16k
  PYTHONPATH=src .venv/bin/python experiments/exp14_calibrated_sst_consolidation.py --mode scale80k
"""

import argparse
import json
import os
import time
import numpy as np
import mlx.core as mx

from hh_cortex_lm.cortex_5area import FiveAreaHHCortex, N_PRE_5AREA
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


def generate_exp14_prose(
    cortex: FiveAreaHHCortex,
    C: np.ndarray,
    vocab: list[str],
    w2i: dict[str, int],
    kw: dict,
    prompt_words: list[str],
    n_gen: int = 34,
    top_k: int = 5,
    seed: int = 42,
) -> str:
    """Closed-loop autoregressive text generation driven purely by 4-Area HH spikes (zero softmax!)."""
    rng = np.random.default_rng(seed)
    cortex.reset_state(reset_weights=False)
    eos_id = w2i["<eos>"]
    p_ids = [w2i.get(w, 0) for w in prompt_words]
    if len(p_ids) > 1:
        cortex.run_chunk(np.array(p_ids[:-1], dtype=np.int32), do_learn=False, eta_ltm=0.0, plasticity_kwargs=kw)
    cur_id = p_ids[-1]
    out_words = list(prompt_words)
    for _ in range(n_gen):
        cortex.run_chunk(np.array([cur_id], dtype=np.int32), do_learn=False, eta_ltm=0.0, plasticity_kwargs=kw)
        snap = (
            cortex.stm_st, cortex.stm_wG, cortex.mc_st_5,
            cortex.delay_tail_5.copy(), cortex.prev_word_id, cortex.prev2_word_id, cortex.prev3_word_id,
            cortex.input_hab.copy(),
            cortex.conj_tri.st if cortex.conj_tri is not None else None,
            cortex.conj_4g.st if cortex.conj_4g is not None else None,
            cortex.sem_area.st if cortex.sem_area is not None else None,
        )
        probe = cortex.run_chunk(np.array([0], dtype=np.int32), do_learn=False, eta_ltm=0.0, plasticity_kwargs=kw)
        (
            cortex.stm_st, cortex.stm_wG, cortex.mc_st_5, cortex.delay_tail_5,
            cortex.prev_word_id, cortex.prev2_word_id, cortex.prev3_word_id, cortex.input_hab,
            s_tri, s_4g, s_sem,
        ) = snap
        if s_tri is not None: cortex.conj_tri.st = s_tri
        if s_4g is not None: cortex.conj_4g.st = s_4g
        if s_sem is not None: cortex.sem_area.st = s_sem

        _, rs = decode_reverse_cosine(probe["pred_spk"], C)
        scores = np.maximum(rs[0], 0.0)
        scores[0] = 0.0
        scores[eos_id] *= 0.25
        top_idx = np.argsort(-scores)[:top_k]
        w_probs = scores[top_idx]
        next_id = int(top_idx[0]) if w_probs.sum() <= 0 else int(rng.choice(top_idx, p=w_probs / w_probs.sum()))
        out_words.append(vocab[next_id])
        cur_id = next_id
    return " ".join(out_words)


def base_kw_exp13_anchor() -> dict:
    return dict(
        n_bins_w=15,
        pre_start=2,
        pre_bins=8,
        teach_end=13,
        burst_th=5,
        I_teach=12.5,
        I_bg_e=6.80,
        pv_scale=0.60,
        w_max=0.40,
        w_max_obl=0.35,
        w_max_api=0.08,
        eta_conj=1.00,
        eta_distal=2.20,
        ampa_gain=1.40,
        nmda_gain=1.80,
        tau_NMDA_ltm=100.0,
        dec_cut=10,
        dec1_amp=2.5,
        dec2_amp=1.8,
        tri_amp=2.20,
        g4_amp=2.00,
        ast_beta=0.35,
        ast_th_hz=4.5,
        dser_gain=0.0,
        eta_exc=0.010,
        exc_max=0.85,
        exc_min=-0.20,
        us_v_half=-15.0,
        us_v_beta=5.5,
        soma_v_half=-34.0,
        soma_v_beta=2.5,
        g_sd_basal=0.080,
        g_sd_obl=0.080,
        g_sd_api=0.035,
        spk_scale=0.28,
        exc_spk_scale=0.28,
        exc_v_scale=1.0,
        i_noise_std=2.2,
        res_mix=1.0,
        w_conj_to_di=0.0,
        w_di_to_basal=0.0,
        cons_tau_s=300.0,
        cons_inc=0.0,
    )


def run_exp14_arm(
    name: str,
    train_ids: np.ndarray,
    eval_ids: np.ndarray,
    vocab: list[str],
    w2i: dict[str, int],
    kw_override: dict,
    eta_ltm: float = 0.016,
    allow_unk_conj: bool = False,
    use_semantic: bool = False,
    chunk_size: int = 256,
    do_gen: bool = False,
):
    cortex = FiveAreaHHCortex(
        vocab_size=len(vocab),
        p_ltm=40,
        seed=7,
        use_stm=True,
        use_conj_tri=True,
        use_conj_4g=True,
        use_semantic=use_semantic,
        allow_unk_conj=allow_unk_conj,
        hab_tau_s=15.0,
        hab_deplete=0.35,
    )
    C, mc_ibg = build_disjoint_minicolumn_code(len(vocab), p_ltm=40, hetero_span=0.85, seed=7)
    cortex.word_ltm_codes = C
    cortex.mc_ibg = mx.array(mc_ibg)
    cortex.reset_state(reset_weights=True)

    kw = base_kw_exp13_anchor()
    kw.update(kw_override)

    # Train (collect burst confusion matrix on final 2 chunks to check burst_th calibration)
    t0 = time.perf_counter()
    burst_tp = 0
    burst_fn = 0
    burst_fp = 0
    burst_tn = 0
    burst_th = int(kw["burst_th"])
    n_chunks = (len(train_ids) + chunk_size - 1) // chunk_size
    for ci, i in enumerate(range(0, len(train_ids), chunk_size)):
        chunk = train_ids[i:i + chunk_size]
        need_diag = (ci >= n_chunks - 2)
        kw_run = dict(kw, return_arrays=need_diag)
        out_tr = cortex.run_chunk(chunk, do_learn=True, eta_ltm=eta_ltm, plasticity_kwargs=kw_run)
        if need_diag and out_tr is not None:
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
    top1_tri, top1_notri, nll_tri, nll_notri = [], [], [], []
    silent_tgt, tie_at_top1 = [], []
    pronoun_hits, name_hits = [], []
    last_name_pos = {}

    for t in range(1, len(eval_ids)):
        wid = int(eval_ids[t])
        if wid == eos_id:
            last_name_pos.clear()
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
        silent_tgt.append(1.0 if target_sc <= 1e-6 else 0.0)
        tie_at_top1.append(1.0 if (better == 0 and tied > 0) else 0.0)

        rs = np.maximum(rate_scores[t, 1:], 0.0) + 0.015
        nll = -float(np.log(rs[wid - 1] / np.sum(rs)))
        nll_list.append(nll)

        has_tri = (t >= 2) and ((int(eval_ids[t - 1]), int(eval_ids[t - 2])) in tri_map)
        if has_tri:
            top1_tri.append(t1_hit)
            nll_tri.append(nll)
        else:
            top1_notri.append(t1_hit)
            nll_notri.append(nll)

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
    exc_hi_pct = 100.0 * float(np.mean(i_exc >= kw["exc_max"] - 1e-4))
    b_sens = 100.0 * burst_tp / max(1, burst_tp + burst_fn)
    b_fp = 100.0 * burst_fp / max(1, burst_fp + burst_tn)
    w_bas_sat = 100.0 * float(np.mean(W_all[:, :256] >= kw["w_max"] - 1e-4))
    w_tri_sat = 100.0 * float(np.mean(W_all[:, 512:2560] >= kw["w_max_obl"] - 1e-4))

    total_words = len(train_ids) + len(eval_ids)
    total_wall = train_s + eval_s
    res = dict(
        name=name,
        n_total_hh_neurons=3000 + 3360 + 2560 + 640 + (320 if use_semantic else 0),
        n_tri_allocated=n_tri_alloc,
        n_4g_allocated=n_4g_alloc,
        n_train=len(train_ids),
        n_eval_tokens=len(top1_hits),
        top1_pct=round(100.0 * float(np.mean(top1_hits)), 2),
        top5_pct=round(100.0 * float(np.mean(top5_hits)), 2),
        mrr=round(float(np.mean(rr_list)), 4),
        linear_spiking_ppl=round(float(np.exp(np.mean(nll_list))), 2),
        diag_softmax_rate_ppl=round(sm_rate_ppl, 2),
        sm_rate_beta=sm_b,
        diag_log_rate_ppl=round(log_rate_ppl, 2),
        tri_ctx_top1_pct=round(100.0 * float(np.mean(top1_tri)), 2) if top1_tri else None,
        tri_ctx_ppl=round(float(np.exp(np.mean(nll_tri))), 2) if nll_tri else None,
        n_tri_ctx=len(top1_tri),
        notri_ctx_top1_pct=round(100.0 * float(np.mean(top1_notri)), 2) if top1_notri else None,
        notri_ctx_ppl=round(float(np.exp(np.mean(nll_notri))), 2) if nll_notri else None,
        pronoun_acc=round(100.0 * float(np.mean(pronoun_hits)), 2) if pronoun_hits else None,
        name_auc=round(100.0 * float(np.mean(name_hits)), 2) if name_hits else None,
        ltm_pre_hz=round(float(pred_spk.mean() / 0.060), 2),
        plateaus_per_cell=round(float(n_plat.mean()), 3),
        diagnostics=dict(
            silent_target_pct=round(100.0 * float(np.mean(silent_tgt)), 2),
            top1_tie_pct=round(100.0 * float(np.mean(tie_at_top1)), 2),
            burst_sens_pct=round(b_sens, 3),
            burst_fp_pct=round(b_fp, 4),
            i_exc_mean=round(float(i_exc.mean()), 3),
            i_exc_lo_clamp_pct=round(exc_lo_pct, 2),
            i_exc_hi_clamp_pct=round(exc_hi_pct, 2),
            w_basal_sat_pct=round(w_bas_sat, 4),
            w_tri_sat_pct=round(w_tri_sat, 4),
            overflow_bins=cortex.overflow_bins,
            overflow_elig=cortex.overflow_elig,
            max_act_seen=cortex.max_act_seen,
            max_elig_seen=cortex.max_elig_seen,
        ),
        wmax_zones=dict(
            basal=round(float(W_all[:, :256].max()), 3),
            w2=round(float(W_all[:, 256:512].max()), 3),
            tri2048=round(float(W_all[:, 512:2560].max()), 3),
            g4_512=round(float(W_all[:, 2560:3072].max()), 3),
            stm=round(float(W_all[:, 3328:].max()), 3),
        ),
        gen_samples=gen_samples,
        words_per_sec=round(total_words / total_wall, 1),
        train_wps=round(len(train_ids) / train_s, 1),
        eval_wps=round(len(eval_ids) / eval_s, 1),
        wall_s=round(total_wall, 2),
    )
    d = res["diagnostics"]
    print(
        f"  {name:<36s} | T1={res['top1_pct']:5.2f}% T5={res['top5_pct']:5.2f}% MRR={res['mrr']:.4f} "
        f"LinPPL={res['linear_spiking_ppl']:5.2f} SmRt={res['diag_softmax_rate_ppl']:5.2f} LogRt={res['diag_log_rate_ppl']:5.2f} | "
        f"Pron={res['pronoun_acc']:5.1f}% Name={res['name_auc']:5.1f}% | Pre={res['ltm_pre_hz']:4.2f}Hz | {res['words_per_sec']:.0f}w/s"
    )
    print(
        f"    TriCtx({res['n_tri_ctx']}): T1={res['tri_ctx_top1_pct']}% PPL={res['tri_ctx_ppl']} | "
        f"NoTri: T1={res['notri_ctx_top1_pct']}% PPL={res['notri_ctx_ppl']} | "
        f"SilentTgt={d['silent_target_pct']:.1f}% Tie={d['top1_tie_pct']:.1f}% | "
        f"Burst={d['burst_sens_pct']:.2f}%/FP={d['burst_fp_pct']:.4f}% | "
        f"iExc(mu={d['i_exc_mean']:+.3f},lo={d['i_exc_lo_clamp_pct']:.1f}%) | "
        f"Ovfl={d['overflow_bins']}/{d['overflow_elig']} maxAct={d['max_act_seen']}"
    )
    print(f"    Wmax: {res['wmax_zones']} | Alloc(tri/4g)={n_tri_alloc}/{n_4g_alloc}")
    for gs in gen_samples:
        print(f"    [EXP14 HH] {gs}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["abl16k", "unify16k", "highsnr16k", "scale80k"], default="abl16k")
    args = ap.parse_args()

    n_train, n_eval = (80000, 2500) if args.mode == "scale80k" else (16000, 2500)
    print("=" * 150)
    print(f"STEP 2 EXP 14 ({args.mode}): Calibrated r_intrinsic + Fast GluN2A NMDA (30ms) + 160 Dend-Inh HH + Local Consolidation (9,560 HH/PV/DI Neurons)")
    print("=" * 150)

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

    fast_nmda = dict(
        tau_NMDA_ltm=30.0,
        dec_cut=6,
        dec1_amp=1.5,
        dec2_amp=1.2,
        tri_amp=1.5,
        g4_amp=1.4,
        ampa_gain=1.40,
        nmda_gain=0.35,
        us_v_half=-22.0,
        us_v_beta=9.0,
        g_sd_basal=0.095,
        g_sd_obl=0.095,
    )
    cal_exc = dict(
        exc_spk_scale=0.060,
        exc_v_scale=0.15,
        eta_exc=0.003,
    )
    sst_di = dict(
        w_conj_to_di=0.040,
        w_di_to_basal=0.015,
    )
    consol = dict(
        eta_min=0.004,
        cons_tau_s=300.0,
        cons_inc=0.025,
    )

    if args.mode == "abl16k":
        arms = [
            ("14A: Anchor (Exp13b + persistOU)", {}, 0.016, False, False),
            ("14B: +Calib r_intr +allowUnk",     dict(**cal_exc), 0.016, True, False),
            ("14C: +Fast GluN2A NMDA (30ms)",    dict(**cal_exc, **fast_nmda), 0.016, True, False),
            ("14D: +160 Dend-Inh HH (SST)",      dict(**cal_exc, **fast_nmda, **sst_di), 0.016, True, False),
            ("14E: +Local Consol (Full Exp14)",  dict(**cal_exc, **fast_nmda, **sst_di, **consol), 0.020, True, True),
        ]
    elif args.mode == "unify16k":
        u_base = dict(
            **cal_exc, **consol,
            tau_NMDA_ltm=30.0, dec_cut=6, dec1_amp=1.5, dec2_amp=1.2, tri_amp=1.6, g4_amp=1.5,
            ampa_gain=1.40, nmda_gain=0.55, us_v_half=-22.0, us_v_beta=9.0,
            g_sd_basal=0.080, g_sd_obl=0.080, w_max=0.60, w_max_obl=0.55,
        )
        arms = [
            ("14U-1: FastNMDA(30ms) Ibg=7.30",            {**u_base, "I_bg_e": 7.30}, 0.020, True, False),
            ("14U-2: FastNMDA(30ms) Ibg=7.65",            {**u_base, "I_bg_e": 7.65}, 0.020, True, False),
            ("14U-3: FastNMDA(30ms) Ibg=7.65 +DI(0.006)", {**u_base, "I_bg_e": 7.65, "w_conj_to_di": 0.040, "w_di_to_basal": 0.006}, 0.020, True, True),
            ("14U-4: FastNMDA(35ms) gN=.65 +DI(0.006)",   {**u_base, "tau_NMDA_ltm": 35.0, "nmda_gain": 0.65, "I_bg_e": 7.55, "g_sd_obl": 0.085, "w_conj_to_di": 0.040, "w_di_to_basal": 0.006}, 0.020, True, True),
        ]
    elif args.mode == "highsnr16k":
        h_base = dict(
            **cal_exc, **consol,
            tau_NMDA_ltm=30.0, dec_cut=6, dec1_amp=1.8, dec2_amp=1.4, tri_amp=1.9, g4_amp=1.8,
            ampa_gain=1.40, nmda_gain=0.95, us_v_half=-20.0, us_v_beta=8.0,
            g_sd_basal=0.080, g_sd_obl=0.080, w_max=0.55, w_max_obl=0.50,
            I_bg_e=6.80,
        )
        arms = [
            ("14H-1: HighSNR(30ms) Ibg=6.80 NoDI",          {**h_base}, 0.020, True, False),
            ("14H-2: +TriBoost(eta1.6,o.088)+DI(.012)",     {**h_base, "eta_conj": 1.60, "g_sd_basal": 0.076, "g_sd_obl": 0.088, "w_conj_to_di": 0.045, "w_di_to_basal": 0.012}, 0.020, True, True),
            ("14H-3: +Ibg=7.00 +TriBoost +DI(.015)",        {**h_base, "I_bg_e": 7.00, "eta_conj": 1.60, "g_sd_basal": 0.076, "g_sd_obl": 0.088, "w_conj_to_di": 0.045, "w_di_to_basal": 0.015}, 0.020, True, True),
        ]
    else:
        h_win = dict(
            **cal_exc,
            tau_NMDA_ltm=30.0, dec_cut=6, dec1_amp=1.8, dec2_amp=1.4, tri_amp=1.9, g4_amp=1.8,
            ampa_gain=1.40, nmda_gain=1.15, us_v_half=-20.0, us_v_beta=8.0,
            g_sd_basal=0.076, g_sd_obl=0.088, w_max=0.55, w_max_obl=0.50,
            I_bg_e=6.80, eta_conj=1.60, w_conj_to_di=0.045, w_di_to_basal=0.012,
            eta_min=0.0025, cons_tau_s=600.0, cons_inc=0.020,
        )
        arms = [
            ("14S-Flagship: 80k HighSNR(30ms)+DI+Consol", h_win, 0.018, True, True),
        ]

    results = []
    for name, ov, eta_ltm, allow_unk, do_gen in arms:
        results.append(run_exp14_arm(
            name=name,
            train_ids=train_ids,
            eval_ids=eval_ids,
            vocab=vocab,
            w2i=w2i,
            kw_override=ov,
            eta_ltm=eta_ltm,
            allow_unk_conj=allow_unk,
            do_gen=do_gen,
        ))

    os.makedirs("results", exist_ok=True)
    out_path = f"results/step2_exp14_{args.mode}.json"
    with open(out_path, "w") as f:
        json.dump(dict(mode=args.mode, ceilings=ceil, arms=results), f, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
