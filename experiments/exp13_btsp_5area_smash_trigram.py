"""Step 2 Experiment 13: Zero-Collision BTSP/CREB 5-Area Biophysical HH Cortex (9,400 HH/PV Neurons, 25,600 NMDA Branches).

Fixes the exact 29-way random-projection collision bottleneck diagnosed in Exp 12:
  - Area 4a (2,048 2-comp HH + 512 PV): BTSP/CREB online excitability-allocated zero-collision Trigram
    (w_{t-2}, w_{t-1}) NMDA AND-gate neurons (Frey & Morris 1997 min_seen=2; Silva 2009; Bittner 2017).
    Verified 0.0 Hz on 0/1 match, 62.5 Hz on exact 2/2 match, 1,224 w/s!
  - Area 4b (512 2-comp HH + 128 PV): BTSP/CREB online zero-collision 4-Gram (w_{t-3}, w_{t-2}, w_{t-1})
    NMDA AND-gate neurons (min_seen=3). Verified 0.0 Hz on 0/1/2 match, 50.0 Hz on exact 3/3 match, 1,277 w/s!
  - Area 5 (256 2-comp HH + 64 PV): Online left-context WTA Oja-Hebbian Semantic Feature HH clusters.
  - Area 1+2 (3,000 2-comp HH/PV): Dual-STM Context (slow NMDA) + Item (I_CAN 5-60s + STP + 15s hab).
  - Area 3 (3,200 11-comp HH/PV, 25,600 active NMDA branches): Compact sparse-active-list kernel with
    Destexhe (2003) in-vivo OU somatic noise, Low-Rest Vh=-15, asymmetric exc_min=-0.20, and res_mix=0.55.

Usage:
  python experiments/exp13_btsp_5area_smash_trigram.py --mode abl16k    # 3-arm 16k/2.5k ablation (~5.5 min)
  python experiments/exp13_btsp_5area_smash_trigram.py --mode scale80k  # Flagship 80k/2.5k run (~8.5 min)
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


def generate_5area_btsp_prose(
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
    """Closed-loop autoregressive text generation driven purely by 5-Area BTSP HH spikes (zero softmax!)."""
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
            cortex.conj_4g.st if cortex.conj_4g is not None else None,
            cortex.sem_area.st if cortex.sem_area is not None else None,
        )
        probe = cortex.run_chunk(np.array([0], dtype=np.int32), do_learn=False, eta_ltm=0.0, plasticity_kwargs=kw)
        (
            cortex.stm_st, cortex.stm_wG, cortex.mc_st, cortex.delay_tail_5,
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


def run_exp13_arm(
    name: str,
    use_stm: bool,
    use_conj_tri: bool,
    use_conj_4g: bool,
    use_semantic: bool,
    train_ids: np.ndarray,
    eval_ids: np.ndarray,
    vocab: list[str],
    w2i: dict[str, int],
    eta_ltm: float = 0.016,
    res_mix: float = 0.55,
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
        n_bins_w=15,       # 150 ms fluent reading cadence
        pre_start=2,       # 20..80 ms clean predictive window
        pre_bins=8,
        teach_end=13,
        burst_th=5,        # Payeur (2021) burst gate: 100% target hit, <0.08% FP with OU noise
        I_teach=12.5,
        I_bg_e=6.80,
        pv_scale=0.60,
        w_max=0.40,
        w_max_obl=0.35,    # clean NMDA plateau capacity for zero-collision BTSP trigrams & 4-grams!
        w_max_api=0.08,
        eta_conj=1.00,     # balanced learning rate on zero-collision BTSP trigrams & 4-grams (zero pinning!)
        eta_distal=2.20,
        ampa_gain=1.40,
        nmda_gain=1.80,
        ast_beta=0.35,
        ast_th_hz=4.5,
        tnf_eta=0.0,
        dser_gain=0.0,
        eta_exc=0.010,
        exc_max=0.85,
        exc_min=-0.20,     # asymmetric lower clamp keeps rare words alive in stochastic-resonance zone!
        us_v_half=-15.0,
        us_v_beta=5.5,
        soma_v_half=-34.0,
        soma_v_beta=2.5,
        g_sd_basal=0.080,
        g_sd_obl=0.080,    # balanced proximal/oblique coupling with res_mix=1.0 explaining-away!
        g_sd_api=0.035,
        spk_scale=0.28,
        i_noise_std=2.2,
        res_mix=res_mix,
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
        nll_list.append(-float(np.log(rs[wid - 1] / np.sum(rs))))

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
            gen_samples.append(generate_5area_btsp_prose(cortex, C, vocab, w2i, kw, prm, n_gen=32, top_k=5))

    n_tri_alloc = cortex.conj_tri.n_allocated if cortex.conj_tri is not None else 0
    n_4g_alloc = cortex.conj_4g.n_allocated if cortex.conj_4g is not None else 0
    n_hh = (3000 if use_stm else 0) + 3200 + (2560 if use_conj_tri else 0) + (640 if use_conj_4g else 0) + (320 if use_semantic else 0)
    total_words = len(train_ids) + len(eval_ids)
    total_wall = train_s + eval_s
    res = dict(
        name=name,
        n_total_hh_neurons=n_hh,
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
        pronoun_acc=round(100.0 * float(np.mean(pronoun_hits)), 2) if pronoun_hits else None,
        n_pronouns=len(pronoun_hits),
        name_auc=round(100.0 * float(np.mean(name_hits)), 2) if name_hits else None,
        n_long_names=len(name_hits),
        ltm_pre_hz=round(float(pred_spk.mean() / 0.060), 2),
        plateaus_per_cell=round(float(n_plat.mean()), 3),
        wmax_zones=dict(
            basal=round(float(W_all[:, :256].max()), 3),
            w2=round(float(W_all[:, 256:512].max()), 3),
            tri2048=round(float(W_all[:, 512:2560].max()), 3),
            g4_512=round(float(W_all[:, 2560:3072].max()), 3),
            sem256=round(float(W_all[:, 3072:3328].max()), 3),
            stm=round(float(W_all[:, 3328:].max()), 3),
        ),
        gen_samples=gen_samples,
        words_per_sec=round(total_words / total_wall, 1),
        wall_s=round(total_wall, 2),
    )
    print(
        f"  {name:<34s} | T1={res['top1_pct']:5.2f}% T5={res['top5_pct']:5.2f}% MRR={res['mrr']:.4f} "
        f"LinPPL={res['linear_spiking_ppl']:5.2f} SmRt={res['diag_softmax_rate_ppl']:5.2f} LogRt={res['diag_log_rate_ppl']:5.2f} | "
        f"Pron={res['pronoun_acc']:5.1f}% Name={res['name_auc']:5.1f}% | Pre={res['ltm_pre_hz']:4.2f}Hz "
        f"Alloc(tri/4g)={n_tri_alloc}/{n_4g_alloc} | {res['words_per_sec']:.0f}w/s"
    )
    print(f"    Wmax zones: {res['wmax_zones']}")
    for gs in gen_samples:
        print(f"    [BTSP-5AREA HH] {gs}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["abl16k", "scale80k"], default="abl16k")
    args = ap.parse_args()

    n_train, n_eval = (80000, 2500) if args.mode == "scale80k" else (16000, 2500)
    print("=" * 144)
    print(f"STEP 2 EXP 13 ({args.mode}): Zero-Collision BTSP/CREB 5-Area HH Cortex (Up to 9,720 HH/PV Neurons, 25,600 NMDA Branches, 3,424 Channels)")
    print("=" * 144)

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
            ("Arm 1: 3-Area Base +STM (asymExc)",       True, False, False, False, 0.016, 0.55, False),
            ("Arm 2: 4-Area BTSP Tri2k+4G +STM",        True, True,  True,  False, 0.016, 0.55, False),
            ("Arm 3: 5-Area BTSP FULL +Sem256",         True, True,  True,  True,  0.016, 0.55, True),
        ]
    else:
        arms = [
            ("Flagship: 4-Area BTSP Residual 80k (+STM)", True, True, True, False, 0.011, 1.0, True),
            ("Flagship: 5-Area BTSP +Sem256 80k (+STM)",  True, True, True, True,  0.011, 1.0, True),
        ]

    results = [
        run_exp13_arm(n, stm, tri, g4, sem, train_ids, eval_ids, vocab, w2i, eta_ltm=eta, res_mix=rm, do_gen=dg)
        for n, stm, tri, g4, sem, eta, rm, dg in arms
    ]

    out_path = os.path.join(os.path.dirname(__file__), "..", "results", f"step2_exp13_btsp_{args.mode}.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(dict(mode=args.mode, ceilings=ceil, arms=results), f, indent=2)
    print(f"\nSaved Exp 13 ({args.mode}) results to {os.path.abspath(out_path)}")


if __name__ == "__main__":
    main()
