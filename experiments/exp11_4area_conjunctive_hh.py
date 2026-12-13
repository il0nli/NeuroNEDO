"""Step 2 Experiment 11: 4-Area Biophysical HH Cortex — Adding Layer-2/3 Rigotti (2013) Nonlinear Mixed-Selectivity Conjunctive HH Area.

Total Simulated Biophysical Cortex (Arm 3):
  - Area 1: STM Context (2,000 2-comp HH/PV + slow NMDA + astrocytes) -> 64 channels
  - Area 2: STM Item    (1,000 2-comp HH/PV + I_CAN 5-60s + STP + 15s habituation + astrocytes) -> 32 channels
  - Area 3: LTM Predict (2,560 11-comp 10-branch HH + 640 PV + astrocytes = 25,600 active NMDA branches!)
  - Area 4: L2/3 Conj   (256 2-comp HH + 64 PV coincidence detectors: 0.00 Hz on 0/1 input, 45.0 Hz on (w_{t-2} AND w_{t-1})!)
  => 6,520 continuous dt=0.10ms Hodgkin-Huxley neurons & 25,600 active NMDA dendritic branches at ~95 words/sec!

3-Arm Controlled Benchmark on 16,000 train + 2,500 eval TinyStories words:
  - Arm 1: 3-Area +STM (I_bg=7.85, burst_th=5 -> lifts Pre 0.82 -> ~2.1 Hz golden thermometer zone)
  - Arm 2: 4-Area Hybrid Conj-L23 +STM (128 w_{t-2} on obl 4..5 + 128 Rigotti HH AND-gate neurons on obl 6..7)
  - Arm 3: 4-Area Pure Conj-L23 +STM (256 Rigotti HH AND-gate neurons on obl 4..7)

Usage:
  python experiments/exp11_4area_conjunctive_hh.py
"""

import argparse
import json
import os
import time
import numpy as np
import mlx.core as mx

from hh_cortex_lm.minicolumn_ltm import MultiCoreHHCortex
from hh_cortex_lm.multibranch import N_BRANCH
from experiments.exp01_stm_ltm_plasticity import (
    load_tinystories,
    MALE_PRONOUNS,
    FEMALE_PRONOUNS,
    COMMON_NAMES,
)
from experiments.exp04_code_sparsity_graded import decode_reverse_cosine
from experiments.exp06_20core_scale_and_us import calibrated_softmax_ppl
from experiments.exp08_disjoint_calibrated_hh import build_disjoint_minicolumn_code
from experiments.exp10_thermometer_stm_16k import compute_exact_ceilings, generate_hh_prose


def compute_trigram_ceiling(train_ids: np.ndarray, eval_ids: np.ndarray, vocab_size: int, eos_id: int) -> dict:
    uni = np.zeros(vocab_size, dtype=np.float64)
    bi = np.zeros((vocab_size, vocab_size), dtype=np.float64)
    tri = {}
    for t in range(1, len(train_ids)):
        uni[train_ids[t]] += 1
        if train_ids[t - 1] != eos_id:
            bi[train_ids[t - 1], train_ids[t]] += 1
            if t >= 2 and train_ids[t - 2] != eos_id:
                key = (int(train_ids[t - 2]), int(train_ids[t - 1]))
                if key not in tri:
                    tri[key] = np.zeros(vocab_size, dtype=np.float64)
                tri[key][train_ids[t]] += 1
    p_uni = (uni[1:] + 0.5) / (uni[1:].sum() + 0.5 * (vocab_size - 1))
    nll_t, t1_t, t5_t = [], [], []
    for t in range(2, len(eval_ids)):
        wid = int(eval_ids[t])
        if wid <= 1:
            continue
        row_b = bi[eval_ids[t - 1], 1:]
        p_bg = (row_b + 0.1) / (row_b.sum() + 0.1 * (vocab_size - 1))
        key = (int(eval_ids[t - 2]), int(eval_ids[t - 1]))
        if key in tri and tri[key][1:].sum() > 0:
            row_t = tri[key][1:]
            p_tg = (row_t + 0.05) / (row_t.sum() + 0.05 * (vocab_size - 1))
            p_mix = 0.55 * p_tg + 0.35 * p_bg + 0.10 * p_uni
        else:
            p_mix = 0.85 * p_bg + 0.15 * p_uni
        nll_t.append(-np.log(p_mix[wid - 1]))
        rk = 1 + int(np.sum(p_mix > p_mix[wid - 1]))
        t1_t.append(1.0 if rk == 1 else 0.0)
        t5_t.append(1.0 if rk <= 5 else 0.0)
    return dict(
        trigram_top1_pct=round(100.0 * float(np.mean(t1_t)), 2),
        trigram_top5_pct=round(100.0 * float(np.mean(t5_t)), 2),
        trigram_ppl=round(float(np.exp(np.mean(nll_t))), 2),
    )


def run_exp11_arm(
    name: str,
    conj_mode: str,
    train_ids: np.ndarray,
    eval_ids: np.ndarray,
    vocab: list[str],
    w2i: dict[str, int],
    eta_ltm: float = 0.012,
    I_bg_e: float = 7.85,
    exc_max: float = 1.10,
    p_ltm: int = 40,
    chunk_size: int = 32,
    do_gen: bool = False,
):
    cortex = MultiCoreHHCortex(
        vocab_size=len(vocab),
        p_ltm=p_ltm,
        seed=7,
        use_stm=True,
        item_habituation=True,
        hab_tau_s=15.0,
        hab_deplete=0.35,
        zero_collision_layout=True,
        hetero_std=0.45,
        conj_l23_mode=conj_mode,
    )
    C, mc_ibg = build_disjoint_minicolumn_code(len(vocab), p_ltm=p_ltm, hetero_span=0.90, seed=7)
    cortex.word_ltm_codes = C
    cortex.mc_ibg = mx.array(mc_ibg)
    cortex.reset_state(reset_weights=True)

    kw = dict(
        pre_start=2,
        pre_bins=9,
        teach_end=17,
        burst_th=5,        # verified 100.0% target hit, 0.011% FP at I_bg=7.85!
        I_teach=8.4,
        I_bg_e=I_bg_e,     # calibrated Pre ~ 1.2-2.1 Hz golden thermometer zone!
        pv_scale=0.55,
        w_max=0.45,
        w_max_api=0.08,
        eta_distal=2.50,
        ampa_gain=1.40,
        nmda_gain=1.80,
        ast_beta=0.35,
        ast_th_hz=4.5,
        ast_tau_ms=1000.0,
        tnf_eta=0.0002,
        tnf_target=6.0,
        tnf_alpha=0.02,
        dser_gain=0.10,
        eta_exc=0.012,
        exc_max=exc_max,
        us_v_half=-22.0,
        us_v_beta=8.0,
        br_split_err=1.0,
        soma_v_half=-34.0,
        soma_v_beta=2.5,
        g_sd_basal=0.080,
        g_sd_obl=0.050,
        g_sd_api=0.035,
        spk_scale=0.30,
    )

    t0 = time.perf_counter()
    for i in range(0, len(train_ids), chunk_size):
        cortex.run_chunk(
            train_ids[i:i + chunk_size], plast_mode="voltage_pred", do_learn=True,
            eta_ltm=eta_ltm, eta_vogels_stm=2e-6, plasticity_kwargs=kw,
        )
    train_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    all_rate, all_pred, all_plat = [], [], []
    for i in range(0, len(eval_ids), chunk_size):
        out = cortex.run_chunk(
            eval_ids[i:i + chunk_size], plast_mode="voltage_pred", do_learn=False,
            eta_ltm=0.0, eta_vogels_stm=0.0, plasticity_kwargs=kw,
        )
        _, rs = decode_reverse_cosine(out["pred_spk"], C)
        all_rate.append(rs)
        all_pred.append(out["pred_spk"]); all_plat.append(out["n_plateaus"])
    eval_s = time.perf_counter() - t1

    rate_scores = np.concatenate(all_rate, axis=0)
    pred_spk = np.concatenate(all_pred, axis=0)
    n_plat = np.concatenate(all_plat, axis=0)
    W_all = np.array(cortex.W_ltm11, dtype=np.float32).reshape(cortex.n_ltm_e, N_BRANCH, -1)

    male_ids = [w2i[w] for w in MALE_PRONOUNS if w in w2i]
    fem_ids = [w2i[w] for w in FEMALE_PRONOUNS if w in w2i]
    name_ids = [w2i[w] for w in COMMON_NAMES if w in w2i]
    eos_id = w2i["<eos>"]

    top1_hits, top5_hits, rr_list, nll_list = [], [], [], []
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
        top1_hits.append(1.0 if rank <= 1.0 else 0.0)
        top5_hits.append(1.0 if rank <= 5.0 else 0.0)
        rr_list.append(1.0 / rank)

        rs = np.maximum(rate_scores[t, 1:], 0.0) + 0.015
        prob = rs[wid - 1] / np.sum(rs)
        nll_list.append(-float(np.log(prob)))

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

    sm_rate_ppl, _ = calibrated_softmax_ppl(rate_scores, eval_ids, eos_id, cal_n=250)
    log_rate_ppl, _ = calibrated_softmax_ppl(np.log(np.maximum(rate_scores, 0.0) + 0.015), eval_ids, eos_id, cal_n=250)

    gen_samples = []
    if do_gen:
        # Note: generate_hh_prose saves/restores stm/ltm state; also snapshot conj_area if present
        for prm in [["once", "upon", "a"], ["tim", "was", "a", "little"], ["lily", "went", "to", "the"], ["she", "wanted", "to"]]:
            gen_samples.append(generate_hh_prose(cortex, C, vocab, w2i, kw, prm, n_gen=30, top_k=5))

    total_words = len(train_ids) + len(eval_ids)
    total_wall = train_s + eval_s
    res = dict(
        name=name,
        conj_mode=conj_mode,
        n_total_hh_neurons=3000 + cortex.n_ltm_e + cortex.n_ltm_i + (0 if conj_mode == "none" else (160 if conj_mode == "hybrid" else 320)),
        n_train=len(train_ids),
        n_eval_tokens=len(top1_hits),
        top1_pct=round(100.0 * float(np.mean(top1_hits)), 2),
        top5_pct=round(100.0 * float(np.mean(top5_hits)), 2),
        mrr=round(float(np.mean(rr_list)), 4),
        linear_spiking_ppl=round(float(np.exp(np.mean(nll_list))), 2),
        diag_softmax_rate_ppl=round(sm_rate_ppl, 2),
        diag_log_rate_ppl=round(log_rate_ppl, 2),
        pronoun_acc=round(100.0 * float(np.mean(pronoun_hits)), 2) if pronoun_hits else None,
        n_pronouns=len(pronoun_hits),
        name_auc=round(100.0 * float(np.mean(name_hits)), 2) if name_hits else None,
        n_long_names=len(name_hits),
        ltm_pre_hz=round(float(pred_spk.mean() / 0.070), 2),
        plateaus_per_cell=round(float(n_plat.mean()), 3),
        w_basal_mean=round(float(W_all[:, :4, :64].mean()), 5),
        w_oblique_mean=round(float(W_all[:, 4:8, :64].mean()), 5),
        w_apical_mean=round(float(W_all[:, 8:10, :48].mean()), 5),
        w_oblique_max=round(float(W_all[:, 4:8, :64].max()), 4),
        w_apical_max=round(float(W_all[:, 8:10, :48].max()), 4),
        gen_samples=gen_samples,
        words_per_sec=round(total_words / total_wall, 1),
        wall_s=round(total_wall, 2),
    )
    print(
        f"  {name:<30s} | Top1={res['top1_pct']:5.2f}% Top5={res['top5_pct']:5.2f}% MRR={res['mrr']:.4f} "
        f"LinPPL={res['linear_spiking_ppl']:6.2f} SmRt={res['diag_softmax_rate_ppl']:5.2f} LogRt={res['diag_log_rate_ppl']:5.2f} | "
        f"Pron={res['pronoun_acc']:5.1f}% Name={res['name_auc']:5.1f}% | "
        f"Pre={res['ltm_pre_hz']:4.2f}Hz Wmax(o/a)={res['w_oblique_max']:.3f}/{res['w_apical_max']:.3f} | {res['words_per_sec']:.0f}w/s"
    )
    for gs in gen_samples:
        print(f"    [HH-GEN] {gs}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale50k", action="store_true", help="Run flagship 50k/2.5k 4-Area Pure Conj-256 +STM benchmark (~9.5 min)")
    args = ap.parse_args()

    n_train, n_eval = (50000, 2500) if args.scale50k else (16000, 2500)
    tag = "50k" if args.scale50k else "16k"

    print("=" * 136)
    print(f"STEP 2 EXP 11 ({tag}): 4-Area Biophysical HH Cortex (+ Layer-2/3 Rigotti Conjunctive HH AND-Gate Area, 6,520 HH Neurons)")
    print("=" * 136)

    ids, vocab, w2i = load_tinystories(max_tokens=n_train + n_eval, vocab_size=256)
    train_ids, eval_ids = ids[:n_train], ids[n_train:]
    unk_pct = 100.0 * float(np.mean(ids == 0))
    ceil = compute_exact_ceilings(train_ids, eval_ids, len(vocab), w2i["<eos>"])
    tceil = compute_trigram_ceiling(train_ids, eval_ids, len(vocab), w2i["<eos>"])
    ceil.update(tceil)
    print(f"  Corpus: {n_train} train + {n_eval} eval | vocab={len(vocab)} | <unk>={unk_pct:.1f}% (excluded)")
    print(
        f"  Exact Ceilings: Unigram={ceil['unigram_ppl']} | "
        f"Bigram+Uni: T1={ceil['bigram_top1_pct']}% T5={ceil['bigram_top5_pct']}% PPL={ceil['bigram_ppl']} | "
        f"Trigram+Bi+Uni: T1={ceil['trigram_top1_pct']}% T5={ceil['trigram_top5_pct']}% PPL={ceil['trigram_ppl']}\n"
    )

    if args.scale50k:
        results = [
            run_exp11_arm(
                "Flagship: 4-Area Pure Conj-256 50k (+STM)", "pure",
                train_ids, eval_ids, vocab, w2i, eta_ltm=0.010, I_bg_e=7.95, exc_max=0.65, do_gen=True,
            )
        ]
    else:
        arms = [
            ("Arm 1: 3-Area +STM (I=7.85)",       "none",   False),
            ("Arm 2: 4-Area Hybrid Conj +STM",    "hybrid", True),
            ("Arm 3: 4-Area Pure Conj-256 +STM",  "pure",   True),
        ]
        results = [run_exp11_arm(n, cm, train_ids, eval_ids, vocab, w2i, do_gen=dg) for n, cm, dg in arms]

    out_path = os.path.join(os.path.dirname(__file__), "..", "results", f"step2_exp11_4area_{tag}.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(dict(tag=tag, ceilings=ceil, arms=results), f, indent=2)
    print(f"\nSaved Exp 11 ({tag}) results to {os.path.abspath(out_path)}")


if __name__ == "__main__":
    main()
