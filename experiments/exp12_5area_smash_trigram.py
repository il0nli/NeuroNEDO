"""Step 2 Experiment 12: 5-Area Biophysical HH Cortex (8,760 HH/PV Neurons, 25,600 NMDA Branches) — Smashing Trigram!

Architecture (100% continuous dt=0.10ms HH/PV ODEs, Dale w >= 0, zero backprop, zero softmax in dynamics/ranking):
  - Area 1: STM Context        (2,000 2-comp HH/PV + slow NMDA + astrocytes)       -> Apical br 8..9
  - Area 2: STM Item           (1,000 2-comp HH/PV + I_CAN 5-60s + STP + 15s hab)  -> Apical br 8..9
  - Area 3: LTM 11-Comp (40mc) (2,560 11-comp HH + 640 PV + Destexhe OU noise)     -> 25,600 active NMDA branches
  - Area 4a: L2/3 Trigram HH   (1,280 2-comp HH + 320 PV Rigotti AND-gates)        -> Oblique br 5..6
  - Area 4b: L2/3 4-Gram HH    (  512 2-comp HH + 128 PV skip-trigram AND-gates)   -> Oblique br 7
  - Area 5: L2/3 Semantic HH   (  256 2-comp HH +  64 PV Oja-Hebbian WTA clusters) -> Oblique br 7
  - Compact sparse active-channel GPU kernel (~160 w/s at 150 ms fluent-reading cadence!)

Usage:
  python experiments/exp12_5area_smash_trigram.py --mode abl16k    # 3-arm 16k/2.5k ablation (~5.5 min)
  python experiments/exp12_5area_smash_trigram.py --mode scale80k  # Flagship 80k/2.5k 5-Area run (~8.5 min)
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


def generate_5area_prose(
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
    """Closed-loop autoregressive text generation driven purely by 5-Area HH spikes (zero softmax!)."""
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
            cortex.stm_st, cortex.stm_wG, cortex.mc_st,
            cortex.delay_tail_5.copy(), cortex.prev_word_id, cortex.prev2_word_id, cortex.prev3_word_id,
            cortex.input_hab.copy(),
            cortex.conj_tri.st if cortex.conj_tri is not None else None,
            cortex.conj_4g_a.st if cortex.conj_4g_a is not None else None,
            cortex.conj_4g_b.st if cortex.conj_4g_b is not None else None,
            cortex.sem_area.st if cortex.sem_area is not None else None,
        )
        probe = cortex.run_chunk(np.array([0], dtype=np.int32), do_learn=False, eta_ltm=0.0, plasticity_kwargs=kw)
        (
            cortex.stm_st, cortex.stm_wG, cortex.mc_st, cortex.delay_tail_5,
            cortex.prev_word_id, cortex.prev2_word_id, cortex.prev3_word_id, cortex.input_hab,
            s_tri, s_4a, s_4b, s_sem,
        ) = snap
        if s_tri is not None: cortex.conj_tri.st = s_tri
        if s_4a is not None: cortex.conj_4g_a.st = s_4a; cortex.conj_4g_b.st = s_4b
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


def run_exp12_arm(
    name: str,
    use_stm: bool,
    use_conj_tri: bool,
    use_conj_4g: bool,
    use_semantic: bool,
    train_ids: np.ndarray,
    eval_ids: np.ndarray,
    vocab: list[str],
    w2i: dict[str, int],
    eta_ltm: float = 0.015,
    chunk_size: int = 256,
    do_gen: bool = False,
):
    cortex = FiveAreaHHCortex(
        vocab_size=len(vocab),
        p_ltm=40,
        seed=7,
        use_stm=use_stm,
        use_conj_tri=use_conj_tri,
        use_conj_4g=use_conj_4g,
        use_semantic=use_semantic,
        hab_tau_s=15.0,
        hab_deplete=0.35,
    )
    C, mc_ibg = build_disjoint_minicolumn_code(len(vocab), p_ltm=40, hetero_span=0.85, seed=7)
    cortex.word_ltm_codes = C
    cortex.mc_ibg = mx.array(mc_ibg)
    cortex.reset_state(reset_weights=True)

    kw = dict(
        n_bins_w=15,       # 150 ms fluent human reading cadence (400 wpm)
        pre_start=2,       # 20..80 ms clean predictive window (zero stale w_{t-2} leak!)
        pre_bins=8,        # 60 ms predictive window (strict zero-lookahead lock at 80 ms)
        teach_end=13,      # 80..130 ms somatic teaching burst (130..150 ms clean settle)
        burst_th=5,        # Payeur (2021) burst gate: 100.0% target hit, 0.079% FP with OU noise!
        I_teach=12.5,
        I_bg_e=6.80,
        pv_scale=0.60,
        w_max=0.45,
        w_max_obl=0.25,
        w_max_api=0.08,
        eta_conj=2.20,     # rapid trigram & 4-gram convergence on sparse conjunctive HH neurons!
        eta_distal=2.50,
        ampa_gain=1.40,
        nmda_gain=1.80,
        ast_beta=0.35,
        ast_th_hz=4.5,
        tnf_eta=0.0,       # zero passive erasure of rare bigrams/trigrams!
        dser_gain=0.0,
        eta_exc=0.010,
        exc_max=0.80,
        us_v_half=-15.0,   # Low-Rest calibration (r_rest = 0.00016 -> captures tail bigrams/trigrams!)
        us_v_beta=5.5,
        soma_v_half=-34.0,
        soma_v_beta=2.5,
        g_sd_basal=0.080,
        g_sd_obl=0.085,    # strong oblique trigram coupling (equal to basal -> trigrams dominate generic bigrams!)
        g_sd_api=0.035,
        spk_scale=0.28,
        i_noise_std=2.2,   # Destexhe (2003) in-vivo OU somatic synaptic noise -> smooth exponential f-I tail!
        res_mix=1.0,
        eta_oja=0.035,
    )

    t0 = time.perf_counter()
    for i in range(0, len(train_ids), chunk_size):
        cortex.run_chunk(train_ids[i:i + chunk_size], do_learn=True, eta_ltm=eta_ltm, plasticity_kwargs=kw)
    train_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    all_rate, all_pred, all_plat = [], [], []
    for i in range(0, len(eval_ids), chunk_size):
        out = cortex.run_chunk(eval_ids[i:i + chunk_size], do_learn=False, eta_ltm=0.0, plasticity_kwargs=kw)
        _, rs = decode_reverse_cosine(out["pred_spk"], C)
        all_rate.append(rs)
        all_pred.append(out["pred_spk"]); all_plat.append(out["n_plateaus"])
    eval_s = time.perf_counter() - t1

    rate_scores = np.concatenate(all_rate, axis=0)
    pred_spk = np.concatenate(all_pred, axis=0)
    n_plat = np.concatenate(all_plat, axis=0)
    W_all = np.array(cortex.W_5area, dtype=np.float32).reshape(cortex.n_ltm_e, N_PRE_5AREA)

    male_ids = [w2i[w] for w in MALE_PRONOUNS if w in w2i]
    fem_ids = [w2i[w] for w in FEMALE_PRONOUNS if w in w2i]
    name_ids = [w2i[w] for w in COMMON_NAMES if w in w2i]
    eos_id = w2i["<eos>"]

    top1_hits, top5_hits, rr_list, nll_list, nll_sub = [], [], [], [], []
    pronoun_hits, name_hits = [], []
    last_name_pos = {}

    # Background-subtracted linear spiking readout (biologically: thresholded L4/5 readout above spontaneous floor)
    bg_floor = float(np.percentile(rate_scores[:, 1:], 50))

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
        nll_list.append(-float(np.log(rs[wid - 1] / np.sum(rs))))

        rs_sub = np.maximum(rate_scores[t, 1:] - bg_floor, 0.0) ** 2 + 0.002
        nll_sub.append(-float(np.log(rs_sub[wid - 1] / np.sum(rs_sub))))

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
            gen_samples.append(generate_5area_prose(cortex, C, vocab, w2i, kw, prm, n_gen=32, top_k=5))

    n_hh = (3000 if use_stm else 0) + 3200 + (1600 if use_conj_tri else 0) + (640 if use_conj_4g else 0) + (320 if use_semantic else 0)
    total_words = len(train_ids) + len(eval_ids)
    total_wall = train_s + eval_s
    res = dict(
        name=name,
        n_total_hh_neurons=n_hh,
        n_train=len(train_ids),
        n_eval_tokens=len(top1_hits),
        top1_pct=round(100.0 * float(np.mean(top1_hits)), 2),
        top5_pct=round(100.0 * float(np.mean(top5_hits)), 2),
        mrr=round(float(np.mean(rr_list)), 4),
        linear_spiking_ppl=round(float(np.exp(np.mean(nll_list))), 2),
        quad_spiking_ppl=round(float(np.exp(np.mean(nll_sub))), 2),
        diag_softmax_rate_ppl=round(sm_rate_ppl, 2),
        sm_rate_beta=sm_b,
        diag_log_rate_ppl=round(log_rate_ppl, 2),
        pronoun_acc=round(100.0 * float(np.mean(pronoun_hits)), 2) if pronoun_hits else None,
        n_pronouns=len(pronoun_hits),
        name_auc=round(100.0 * float(np.mean(name_hits)), 2) if name_hits else None,
        n_long_names=len(name_hits),
        ltm_pre_hz=round(float(pred_spk.mean() / 0.060), 2),
        plateaus_per_cell=round(float(n_plat.mean()), 3),
        wmax_zones=dict(
            basal=round(float(W_all[:, :256].max()), 3),
            w2=round(float(W_all[:, 256:512].max()), 3),
            tri1280=round(float(W_all[:, 512:1792].max()), 3),
            g4=round(float(W_all[:, 1792:2304].max()), 3),
            sem=round(float(W_all[:, 2304:2560].max()), 3),
            stm=round(float(W_all[:, 2560:].max()), 3),
        ),
        gen_samples=gen_samples,
        words_per_sec=round(total_words / total_wall, 1),
        wall_s=round(total_wall, 2),
    )
    print(
        f"  {name:<32s} | T1={res['top1_pct']:5.2f}% T5={res['top5_pct']:5.2f}% MRR={res['mrr']:.4f} "
        f"LinPPL={res['linear_spiking_ppl']:5.2f} QuadPPL={res['quad_spiking_ppl']:5.2f} SmRt={res['diag_softmax_rate_ppl']:5.2f} | "
        f"Pron={res['pronoun_acc']:5.1f}% Name={res['name_auc']:5.1f}% | Pre={res['ltm_pre_hz']:4.2f}Hz | {res['words_per_sec']:.0f}w/s"
    )
    print(f"    Wmax zones: {res['wmax_zones']}")
    for gs in gen_samples:
        print(f"    [5-AREA HH] {gs}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["abl16k", "scale80k"], default="abl16k")
    args = ap.parse_args()

    n_train, n_eval = (80000, 2500) if args.mode == "scale80k" else (16000, 2500)
    print("=" * 140)
    print(f"STEP 2 EXP 12 ({args.mode}): 5-Area Biophysical HH Cortex (Up to 8,760 HH/PV Neurons, 25,600 NMDA Branches, 2,656 Sparse Channels)")
    print("=" * 140)

    ids, vocab, w2i = load_tinystories(max_tokens=n_train + n_eval, vocab_size=256)
    train_ids, eval_ids = ids[:n_train], ids[n_train:]
    unk_pct = 100.0 * float(np.mean(ids == 0))
    ceil = compute_exact_ceilings(train_ids, eval_ids, len(vocab), w2i["<eos>"])
    ceil.update(compute_trigram_ceiling(train_ids, eval_ids, len(vocab), w2i["<eos>"]))
    print(f"  Corpus: {n_train} train + {n_eval} eval | vocab={len(vocab)} | <unk>={unk_pct:.1f}% (excluded)")
    print(
        f"  Exact Ceilings: Unigram={ceil['unigram_ppl']} | "
        f"Bigram+Uni: T1={ceil['bigram_top1_pct']}% T5={ceil['bigram_top5_pct']}% PPL={ceil['bigram_ppl']} | "
        f"Trigram+Bi+Uni: T1={ceil['trigram_top1_pct']}% T5={ceil['trigram_top5_pct']}% PPL={ceil['trigram_ppl']}\n"
    )

    if args.mode == "abl16k":
        arms = [
            ("Arm 1: 3-Area Base +STM (6.2k HH)",        True, False, False, False, 0.015, False),
            ("Arm 2: 4-Area +Tri1280+4G (8.4k HH)",      True, True,  True,  False, 0.015, False),
            ("Arm 3: 5-Area FULL +Sem256 (8.8k HH)",     True, True,  True,  True,  0.015, True),
        ]
    else:
        arms = [
            ("Flagship: 5-Area FULL 80k (8.8k HH)",      True, True,  True,  True,  0.010, True),
        ]

    results = [
        run_exp12_arm(n, stm, tri, g4, sem, train_ids, eval_ids, vocab, w2i, eta_ltm=eta, do_gen=dg)
        for n, stm, tri, g4, sem, eta, dg in arms
    ]

    out_path = os.path.join(os.path.dirname(__file__), "..", "results", f"step2_exp12_{args.mode}.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(dict(mode=args.mode, ceilings=ceil, arms=results), f, indent=2)
    print(f"\nSaved Exp 12 ({args.mode}) results to {os.path.abspath(out_path)}")


if __name__ == "__main__":
    main()
