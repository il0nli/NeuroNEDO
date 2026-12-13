"""Step 2 Experiment 02: Input-Side Synaptic Habituation (Novelty Gating) + Distal Plasticity Scaling.

Pre-registered hypothesis:
  In Exp 01, bAP-segregated 2-comp calcium plasticity (Arm B) beat Voltage Prediction and Plain STDP,
  and STM Item I_CAN gave +16.5 pp causal gain on long-range returning character names (78.2% vs 61.8%),
  but unhabituated STM lowered short-range Top-1/Top-5 (10.1% -> 6.1%) because common function words
  entered STM Item and STM synapses learned at the same rate as sharp proximal prev-word inputs.

Exp 02 tests two strictly local biological additions on 16,000 train + 2,500 eval continuous TinyStories words:
  1. Local presynaptic habituation (tau_hab = 12 s, deplete = 0.65) on sensory afferents into STM Item I_CAN
     (function words habituate to <0.35 gain; rare nouns/names stay >0.70 gain — zero frequency tables).
  2. Slower distal apical plasticity rate (eta_stm_scale = 0.25) on long-range STM -> LTM synapses.

3 Arms (identical 3,640-neuron 2-comp HH kernel, zero resets, pure spiking readout, <unk> excluded):
  - Arm B-Hab:   bAP Calcium + Habituated STM + distal eta 0.25x
  - Arm B-Raw:   bAP Calcium + Raw STM + distal eta 1.00x (Exp 01 baseline at 16k scale)
  - Arm B-NoSTM: bAP Calcium (No STM control at 16k scale)

Saves results to `results/step2_exp02_novelty_stm.json`.
"""

import json
import os
import time
import numpy as np

from hh_cortex_lm.cortex import UnifiedHHCortex
from experiments.exp01_stm_ltm_plasticity import (
    load_tinystories,
    check_milestone_2_1,
    MALE_PRONOUNS,
    FEMALE_PRONOUNS,
    COMMON_NAMES,
)

FUNCTION_WORDS = {"the", "and", "to", "a", "was", "in", "it", "of", "that"}


def verify_habituation_selectivity(ids: np.ndarray, w2i: dict[str, int], hab_tau_s: float = 120.0, hab_deplete: float = 0.25):
    """Verify purely local synaptic habituation suppresses frequent function words while sparing rare names."""
    hab = np.ones(len(w2i), dtype=np.float32)
    rec = float(1.0 - np.exp(-0.200 / hab_tau_s))
    fn_ids = {w2i[w] for w in FUNCTION_WORDS if w in w2i}
    nm_ids = {w2i[w] for w in COMMON_NAMES if w in w2i}
    fn_gains, nm_gains = [], []
    for t, wid in enumerate(ids[:6000]):
        hab += rec * (1.0 - hab)
        g = float(hab[wid])
        if t >= 500:  # after brief burn-in
            if int(wid) in fn_ids:
                fn_gains.append(g)
            elif int(wid) in nm_ids:
                nm_gains.append(g)
        hab[wid] = max(0.05, g * (1.0 - hab_deplete))
    fn_m = float(np.mean(fn_gains)) if fn_gains else 0.0
    nm_m = float(np.mean(nm_gains)) if nm_gains else 0.0
    print(f"  [Novelty Gate Check] Function-word gain={fn_m:.3f} vs Character-name gain={nm_m:.3f} (ratio={nm_m/max(fn_m,1e-4):.2f}x)")
    return dict(function_word_gain=round(fn_m, 4), name_word_gain=round(nm_m, 4), selectivity_ratio=round(nm_m / max(fn_m, 1e-4), 3))


def run_arm(
    name: str,
    use_stm: bool,
    item_habituation: bool,
    eta_stm_scale: float,
    train_ids: np.ndarray,
    eval_ids: np.ndarray,
    vocab: list[str],
    w2i: dict[str, int],
    th_d: float,
    th_p: float,
    chunk_size: int = 32,
):
    cortex = UnifiedHHCortex(
        vocab_size=len(vocab),
        seed=7,
        use_stm=use_stm,
        item_habituation=item_habituation,
        hab_tau_s=120.0,
        hab_deplete=0.25,
    )
    kw = dict(w_max=0.14, th_d=th_d, th_p=th_p, gamma_p=1.2, gamma_d=0.65, eta_stm_scale=eta_stm_scale)

    t0 = time.perf_counter()
    for i in range(0, len(train_ids), chunk_size):
        cortex.run_chunk(train_ids[i:i + chunk_size], plast_mode="calcium_bap", do_learn=True, eta_ltm=0.140, eta_vogels_stm=2e-6, plasticity_kwargs=kw)
    train_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    all_scores, all_pred_spk, ctx_hz, item_hz = [], [], [], []
    for i in range(0, len(eval_ids), chunk_size):
        out = cortex.run_chunk(eval_ids[i:i + chunk_size], plast_mode="calcium_bap", do_learn=False, eta_ltm=0.0, eta_vogels_stm=0.0, plasticity_kwargs=kw)
        all_scores.append(cortex.score_words_from_spikes(out["pred_spk"]))
        all_pred_spk.append(out["pred_spk"])
        ctx_hz.append(float(out["stm_rates"][:, :cortex.p_ctx, :].mean()))
        item_hz.append(float(out["stm_rates"][:, cortex.p_ctx:, :].mean()))
    eval_s = time.perf_counter() - t1

    scores = np.concatenate(all_scores, axis=0)
    pred_spk = np.concatenate(all_pred_spk, axis=0)
    W_final = np.array(cortex.W_ltm, dtype=np.float32)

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
        use_stm=use_stm,
        item_habituation=item_habituation,
        eta_stm_scale=eta_stm_scale,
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
        stm_ctx_hz=round(float(np.mean(ctx_hz)), 2),
        stm_item_hz=round(float(np.mean(item_hz)), 2),
        w_pinned_pct=round(100.0 * float(np.mean(W_final >= 0.95 * 0.14)), 2),
        w_prev_mean=round(float(W_final[:, :cortex.n_prev_ch].mean()), 5),
        w_stm_mean=round(float(W_final[:, cortex.n_prev_ch:].mean()), 5),
        words_per_sec=round(total_words / total_wall, 1),
        x_real_time=round((total_words * 0.200) / total_wall, 1),
        wall_s=round(total_wall, 2),
    )
    print(
        f"  {name:<26s} | Top1={res['top1_pct']:5.2f}% Top5={res['top5_pct']:5.2f}% MRR={res['mrr']:.4f} "
        f"PPL={res['spiking_ppl']:6.2f} | Pron={res['pronoun_acc']}%({res['n_pronouns']}) "
        f"NameAUC={res['name_auc']}%({res['n_long_names']}) | "
        f"LTM={res['ltm_pre_hz']:4.1f}Hz Item={res['stm_item_hz']:4.1f}Hz Pin={res['w_pinned_pct']:4.1f}% | {res['words_per_sec']:.0f}w/s"
    )
    return res


def main():
    print("=" * 78)
    print("STEP 2 EXP 02: Habituated STM Item (Novelty Gate) + Distal Scaling (16k words)")
    print("=" * 78)

    ids, vocab, w2i = load_tinystories(max_tokens=18500, vocab_size=256)
    train_ids, eval_ids = ids[:16000], ids[16000:]
    unk_pct = 100.0 * float(np.mean(ids == 0))
    print(f"  Corpus: {len(train_ids)} train + {len(eval_ids)} eval tokens | vocab={len(vocab)} | <unk>={unk_pct:.1f}% (excluded)")

    hab_check = verify_habituation_selectivity(ids, w2i)
    m21 = check_milestone_2_1(vocab_size=256)
    th_d = round(m21["ca_quiet"] + 0.25 * (m21["ca_pred_only"] - m21["ca_quiet"]), 3)
    th_p = round(0.5 * (m21["ca_pred_only"] + m21["ca_taught_bap"]), 3)
    print(f"\n  Running 3 arms on {len(train_ids)} train + {len(eval_ids)} eval words (th_d={th_d}, th_p={th_p})...\n")

    results = [
        run_arm("Arm B-Hab (Hab+0.25x)", True,  True,  0.25, train_ids, eval_ids, vocab, w2i, th_d, th_p),
        run_arm("Arm B-Raw (Exp01 1.0x)", True, False, 1.00, train_ids, eval_ids, vocab, w2i, th_d, th_p),
        run_arm("Arm B-NoSTM (Control)",  False, False, 1.00, train_ids, eval_ids, vocab, w2i, th_d, th_p),
    ]

    out_path = os.path.join(os.path.dirname(__file__), "..", "results", "step2_exp02_novelty_stm.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(dict(habituation_check=hab_check, milestone_2_1=m21, th_d=th_d, th_p=th_p, arms=results), f, indent=2)
    print(f"\nSaved Exp 02 results to {os.path.abspath(out_path)}")


if __name__ == "__main__":
    main()
