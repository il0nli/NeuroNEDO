"""Step 2 Experiment 03: 10-Branch Active-NMDA Pyramidal Neurons (11-Comp HH) vs 1-Branch Baseline.

Pre-registered hypothesis:
  In Exp 02, adding STM to a 1-branch (2-comp) LTM pyramidal cell still degraded short-range
  Top-1/Top-5 (10.74% -> 6.51%, 34.09% -> 25.62%) because prev_word, STM Context, and STM Item
  shared a single Vd and calcium pool, causing cross-talk LTD.

  Exp 03 replaces the single lumped LTM dendrite with 10 independent active Mg2+-NMDA branches
  (11-compartment HH: 1 HH soma + 4 basal prev_word branches + 3 oblique prev_word*STM_Context
  conjunctive branches + 3 distal STM_Context*STM_Item branches) with branch-specific bAP calcium
  plasticity and multi-branch somatic AND/OR summation.

Pre-registered criteria (same 16,000 train + 2,500 eval TinyStories split as Exp 02):
  1. 11-comp RK4 (dt=0.01ms) vs Metal (dt=0.10ms) exact spike match + >15 mV within-branch NMDA
     clustering supralinearity + zero cross-branch calcium leakage.
  2. Arm MB-STM (10-branch + STM) recovers or beats 1-branch Arm B-Hab (+STM: 6.51% Top-1,
     25.62% Top-5, 168.17 PPL) and eliminates/reduces the STM-vs-NoSTM short-range interference gap,
     while achieving positive STM gains on Pronoun and/or returning NameAUC vs Arm MB-NoSTM.

Saves results to `results/step2_exp03_multibranch.json`.
"""

import json
import os
import time
import numpy as np

from hh_cortex_lm.multibranch import (
    MultiBranchHHCortex,
    verify_11comp_rk4_and_logic,
    N_BRANCH,
)
from experiments.exp01_stm_ltm_plasticity import (
    load_tinystories,
    MALE_PRONOUNS,
    FEMALE_PRONOUNS,
    COMMON_NAMES,
)


def run_mb_arm(
    name: str,
    use_stm: bool,
    train_ids: np.ndarray,
    eval_ids: np.ndarray,
    vocab: list[str],
    w2i: dict[str, int],
    kw: dict,
    eta_ltm: float = 0.16,
    chunk_size: int = 32,
):
    cortex = MultiBranchHHCortex(
        vocab_size=len(vocab),
        seed=7,
        use_stm=use_stm,
        item_habituation=True,
        hab_tau_s=120.0,
        hab_deplete=0.25,
    )

    t0 = time.perf_counter()
    for i in range(0, len(train_ids), chunk_size):
        cortex.run_chunk(
            train_ids[i:i + chunk_size],
            plast_mode="calcium_bap",
            do_learn=True,
            eta_ltm=eta_ltm,
            eta_vogels_stm=2e-6,
            plasticity_kwargs=kw,
        )
    train_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    all_scores, all_pred_spk, all_plat, ctx_hz, item_hz = [], [], [], [], []
    for i in range(0, len(eval_ids), chunk_size):
        out = cortex.run_chunk(
            eval_ids[i:i + chunk_size],
            plast_mode="calcium_bap",
            do_learn=False,
            eta_ltm=0.0,
            eta_vogels_stm=0.0,
            plasticity_kwargs=kw,
        )
        all_scores.append(cortex.score_words_from_spikes(out["pred_spk"]))
        all_pred_spk.append(out["pred_spk"])
        all_plat.append(out["n_plateaus"])
        ctx_hz.append(float(out["stm_rates"][:, :cortex.p_ctx, :].mean()))
        item_hz.append(float(out["stm_rates"][:, cortex.p_ctx:, :].mean()))
    eval_s = time.perf_counter() - t1

    scores = np.concatenate(all_scores, axis=0)
    pred_spk = np.concatenate(all_pred_spk, axis=0)
    n_plat = np.concatenate(all_plat, axis=0)
    W_all = np.array(cortex.W_ltm11, dtype=np.float32).reshape(cortex.n_ltm_e, N_BRANCH, -1)
    valid = cortex.conn_idx_np >= 0
    w_max = kw.get("w_max", 0.16)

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

        sc = scores[t].copy()
        sc[0] = -1e9
        target_sc = sc[wid]
        better = int(np.sum(sc[1:] > target_sc))
        tied = int(np.sum(sc[1:] == target_sc)) - 1
        rank = 1.0 + better + 0.5 * max(0, tied)
        top1_hits.append(1.0 if rank <= 1.0 else 0.0)
        top5_hits.append(1.0 if rank <= 5.0 else 0.0)
        rr_list.append(1.0 / rank)

        rates_pos = np.maximum(sc[1:], 0.0) + 0.02
        prob = rates_pos[wid - 1] / np.sum(rates_pos)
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

    total_words = len(train_ids) + len(eval_ids)
    total_wall = train_s + eval_s
    res = dict(
        name=name,
        n_branches=N_BRANCH,
        use_stm=use_stm,
        n_eval_tokens=len(top1_hits),
        top1_pct=round(100.0 * float(np.mean(top1_hits)), 2),
        top5_pct=round(100.0 * float(np.mean(top5_hits)), 2),
        mrr=round(float(np.mean(rr_list)), 4),
        spiking_ppl=round(float(np.exp(np.mean(nll_list))), 2),
        pronoun_acc=round(100.0 * float(np.mean(pronoun_hits)), 2) if pronoun_hits else None,
        n_pronouns=len(pronoun_hits),
        name_auc=round(100.0 * float(np.mean(name_hits)), 2) if name_hits else None,
        n_long_names=len(name_hits),
        ltm_pre_hz=round(float(pred_spk.mean() / 0.050), 2),
        plateaus_per_cell=round(float(n_plat.mean()), 3),
        stm_ctx_hz=round(float(np.mean(ctx_hz)), 2),
        stm_item_hz=round(float(np.mean(item_hz)), 2),
        w_pinned_pct=round(100.0 * float(np.mean(W_all[valid] >= 0.95 * w_max)), 2),
        w_basal_mean=round(float(W_all[:, :4, :32].mean()), 5),
        w_oblique_mean=round(float(W_all[:, 4:7, :64].mean()), 5),
        w_apical_mean=round(float(W_all[:, 7:10, :56].mean()), 5),
        words_per_sec=round(total_words / total_wall, 1),
        x_real_time=round((total_words * 0.200) / total_wall, 1),
        wall_s=round(total_wall, 2),
    )
    print(
        f"  {name:<26s} | Top1={res['top1_pct']:5.2f}% Top5={res['top5_pct']:5.2f}% MRR={res['mrr']:.4f} "
        f"PPL={res['spiking_ppl']:6.2f} | Pron={res['pronoun_acc']}%({res['n_pronouns']}) "
        f"NameAUC={res['name_auc']}%({res['n_long_names']}) | "
        f"LTM={res['ltm_pre_hz']:4.1f}Hz Plat={res['plateaus_per_cell']:.2f}/cell Item={res['stm_item_hz']:4.1f}Hz "
        f"Pin={res['w_pinned_pct']:4.1f}% | {res['words_per_sec']:.0f}w/s"
    )
    return res


def main():
    print("=" * 78)
    print("STEP 2 EXP 03: 10-Branch Active-NMDA Pyramidal Neurons (11-Comp HH, 5,120 Branches)")
    print("=" * 78)

    probe = verify_11comp_rk4_and_logic()

    ids, vocab, w2i = load_tinystories(max_tokens=18500, vocab_size=256)
    train_ids, eval_ids = ids[:16000], ids[16000:]
    unk_pct = 100.0 * float(np.mean(ids == 0))
    print(f"\n  Corpus: {len(train_ids)} train + {len(eval_ids)} eval tokens | vocab={len(vocab)} | <unk>={unk_pct:.1f}% (excluded)\n")

    kw = dict(
        I_bg_e=2.95,
        w_max=0.18,
        th_d=0.12,
        th_p=0.95,
        gamma_p=1.2,
        gamma_d=0.60,
        eta_distal=0.45,
        ampa_gain=0.70,
        nmda_gain=1.35,
    )

    results = [
        run_mb_arm("Arm MB-STM (10-br + STM)", True,  train_ids, eval_ids, vocab, w2i, kw),
        run_mb_arm("Arm MB-NoSTM (10-br Ctrl)", False, train_ids, eval_ids, vocab, w2i, kw),
    ]

    out_path = os.path.join(os.path.dirname(__file__), "..", "results", "step2_exp03_multibranch.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(dict(rk4_and_logic_probe=probe, kwargs=kw, arms=results), f, indent=2)
    print(f"\nSaved Exp 03 results to {os.path.abspath(out_path)}")


if __name__ == "__main__":
    main()
