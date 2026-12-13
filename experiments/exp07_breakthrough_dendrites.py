"""Step 2 Experiment 07: Zero-Collision 10-Branch Residual HH Cortex (Breaking the Bigram/Trigram Wall).

Fixes the 3 exact root causes diagnosed from Exp 06 (SmPPL = 130 vs Bigram 27.9 / Trigram 23.8):
  1. Zero-collision sensory layout (N_pre = 608):
       - Basal branches 0..3:   all 256 exact w_{t-1} sensory channels (0.000 pairwise collision!)
       - Oblique branches 4..7: all 256 exact w_{t-2} delayed sensory channels (order-sensitive trigram!)
       - Apical branches 8..9:  all 96 STM Context (64) + STM Item I_CAN (32) channels
  2. Zone-segregated residual Urbanczik-Senn plasticity:
       - Basal (0..3) learns via basal-only max-branch prediction (100% immune to STM noise!)
       - Oblique (4..7) & Apical (8..9) learn via actual post-PV-competition somatic pre-onset potential
         (boosting residual: learns ONLY what basal bigrams failed to predict — trigrams, pronouns, names!)
  3. Population-code threshold heterogeneity (hetero_std = 0.35 across each word's k=24 HH assembly)
     + 80 ms pre-onset prediction window (zero lookahead: STM & LTM onset both locked to t = 80 ms!)
     so weak probabilities (p = 0.01..0.10) still elicit graded spikes on the most excitable assembly cells.

Pre-registered targets (vs Exp 06 Arm 3 best: 14.22% Top-1, 29.15% Top-5, 130.1 SmPPL, 161.5 LinPPL):
  - Top-1 >= 22%, Top-5 >= 45%, Calib Softmax PPL <= 55, Linear Spiking PPL <= 85
  - +STM arm does NOT degrade Top-1/Top-5/PPL (>=-1 pp) while improving Pronoun & NameAUC vs NoSTM.

Usage:
  python experiments/exp07_breakthrough_dendrites.py          # fast 6k/1.5k smoke (~3.5 min)
  python experiments/exp07_breakthrough_dendrites.py --full   # full 16k/2.5k run (~9.5 min)
"""

import argparse
import json
import os
import time
import numpy as np

from hh_cortex_lm.minicolumn_ltm import MultiCoreHHCortex
from hh_cortex_lm.multibranch import N_BRANCH
from experiments.exp01_stm_ltm_plasticity import (
    load_tinystories,
    MALE_PRONOUNS,
    FEMALE_PRONOUNS,
    COMMON_NAMES,
)
from experiments.exp04_code_sparsity_graded import (
    build_unified_code,
    decode_reverse_cosine,
)
from experiments.exp06_20core_scale_and_us import calibrated_softmax_ppl


def run_exp07_arm(
    name: str,
    use_stm: bool,
    hetero_std: float,
    train_ids: np.ndarray,
    eval_ids: np.ndarray,
    vocab: list[str],
    w2i: dict[str, int],
    eta_ltm: float = 0.28,
    chunk_size: int = 32,
):
    cortex = MultiCoreHHCortex(
        vocab_size=len(vocab),
        p_ltm=20,  # 20 GPU cores: 1,280 11-comp E + 320 PV = 12,800 active NMDA branches!
        seed=7,
        use_stm=use_stm,
        item_habituation=True,
        hab_tau_s=120.0,
        hab_deplete=0.25,
        zero_collision_layout=True,
        hetero_std=hetero_std,
    )
    # Unified k = 24 / 1,280 (1.875% sparse binary) LTM assembly codes
    C = build_unified_code(len(vocab), cortex.n_ltm_e, "binary", 24.0 / cortex.n_ltm_e, seed=7)
    cortex.word_ltm_codes = C.astype(np.float32)
    cortex.reset_state(reset_weights=True)

    kw = dict(
        pre_bins=8,      # 80 ms pre-onset predictive window (zero lookahead: STM starts at 80 ms too!)
        teach_end=16,    # 80..160 ms somatic teaching burst
        I_bg_e=3.55,     # ~0.4 uA below somatic rheobase -> 1 strong basal NMDA plateau reliably fires soma!
        w_max=0.45,
        eta_distal=0.25,
        ampa_gain=0.85,
        nmda_gain=1.80,
        ast_beta=0.35,
        ast_th_hz=4.0,
        ast_tau_ms=1000.0,
        tnf_eta=0.0004,
        tnf_target=5.0,
        tnf_alpha=0.02,
        dser_gain=0.15,
        eta_exc=0.025,
        exc_max=0.80,
        us_v_half=-42.0,   # rest Vd=-64.5mV -> r_basal=0.011 < 0.0188; plateau -25mV -> 0.97!
        us_v_beta=5.0,
        br_split_err=True, # basal=branch-local bigram error; oblique/apical=somatic residual error!
        soma_v_half=-51.0, # rest Vs=-59.5mV -> r_vs=0.014 < 0.0188; firing cells use pred_spk*0.25!
        soma_v_beta=2.0,
    )

    t0 = time.perf_counter()
    for i in range(0, len(train_ids), chunk_size):
        cortex.run_chunk(
            train_ids[i:i + chunk_size], plast_mode="voltage_pred", do_learn=True,
            eta_ltm=eta_ltm, eta_vogels_stm=2e-6, plasticity_kwargs=kw,
        )
    train_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    all_cos, all_rate, all_pred, all_plat = [], [], [], []
    for i in range(0, len(eval_ids), chunk_size):
        out = cortex.run_chunk(
            eval_ids[i:i + chunk_size], plast_mode="voltage_pred", do_learn=False,
            eta_ltm=0.0, eta_vogels_stm=0.0, plasticity_kwargs=kw,
        )
        cs, rs = decode_reverse_cosine(out["pred_spk"], C)
        all_cos.append(cs); all_rate.append(rs)
        all_pred.append(out["pred_spk"]); all_plat.append(out["n_plateaus"])
    eval_s = time.perf_counter() - t1

    cos_scores = np.concatenate(all_cos, axis=0)
    rate_scores = np.concatenate(all_rate, axis=0)
    pred_spk = np.concatenate(all_pred, axis=0)
    n_plat = np.concatenate(all_plat, axis=0)

    W_all = np.array(cortex.W_ltm11, dtype=np.float32).reshape(cortex.n_ltm_e, N_BRANCH, -1)
    valid = cortex.conn_idx_np >= 0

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

        sc = cos_scores[t].copy()
        sc[0] = -1e9
        target_sc = sc[wid]
        better = int(np.sum(sc[1:] > target_sc))
        tied = int(np.sum(sc[1:] == target_sc)) - 1
        rank = 1.0 + better + 0.5 * max(0, tied)
        top1_hits.append(1.0 if rank <= 1.0 else 0.0)
        top5_hits.append(1.0 if rank <= 5.0 else 0.0)
        rr_list.append(1.0 / rank)

        rs = np.maximum(rate_scores[t, 1:], 0.0) + 0.02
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

    sm_cos_ppl, sm_cos_b = calibrated_softmax_ppl(cos_scores, eval_ids, eos_id, cal_n=250)
    sm_rate_ppl, sm_rate_b = calibrated_softmax_ppl(rate_scores, eval_ids, eos_id, cal_n=250)
    total_words = len(train_ids) + len(eval_ids)
    total_wall = train_s + eval_s
    res = dict(
        name=name,
        use_stm=use_stm,
        hetero_std=hetero_std,
        n_train=len(train_ids),
        n_eval_tokens=len(top1_hits),
        top1_pct=round(100.0 * float(np.mean(top1_hits)), 2),
        top5_pct=round(100.0 * float(np.mean(top5_hits)), 2),
        mrr=round(float(np.mean(rr_list)), 4),
        linear_spiking_ppl=round(float(np.exp(np.mean(nll_list))), 2),
        diag_softmax_cos_ppl=round(sm_cos_ppl, 2),
        diag_softmax_rate_ppl=round(sm_rate_ppl, 2),
        pronoun_acc=round(100.0 * float(np.mean(pronoun_hits)), 2) if pronoun_hits else None,
        n_pronouns=len(pronoun_hits),
        name_auc=round(100.0 * float(np.mean(name_hits)), 2) if name_hits else None,
        n_long_names=len(name_hits),
        ltm_pre_hz=round(float(pred_spk.mean() / 0.080), 2),
        plateaus_per_cell=round(float(n_plat.mean()), 3),
        w_pinned_pct=round(100.0 * float(np.mean(W_all[valid] >= 0.95 * kw["w_max"])), 2),
        w_basal_mean=round(float(W_all[:, :4, :64].mean()), 5),
        w_oblique_mean=round(float(W_all[:, 4:8, :64].mean()), 5),
        w_apical_mean=round(float(W_all[:, 8:10, :48].mean()), 5),
        words_per_sec=round(total_words / total_wall, 1),
        wall_s=round(total_wall, 2),
    )
    print(
        f"  {name:<28s} | Top1={res['top1_pct']:5.2f}% Top5={res['top5_pct']:5.2f}% MRR={res['mrr']:.4f} "
        f"LinPPL={res['linear_spiking_ppl']:6.2f} SmCos={res['diag_softmax_cos_ppl']:5.2f} SmRt={res['diag_softmax_rate_ppl']:5.2f} | "
        f"Pron={res['pronoun_acc']:5.1f}% Name={res['name_auc']:5.1f}% | "
        f"Pre={res['ltm_pre_hz']:4.1f}Hz Plat={res['plateaus_per_cell']:.2f} Pin={res['w_pinned_pct']:4.1f}% | {res['words_per_sec']:.0f}w/s"
    )
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="Run full 16k train + 2.5k eval (default: 6k/1.5k smoke)")
    args = ap.parse_args()

    n_train, n_eval = (16000, 2500) if args.full else (6000, 1500)
    tag = "full16k" if args.full else "smoke6k"

    print("=" * 112)
    print(f"STEP 2 EXP 07 ({tag}): Zero-Collision 10-Branch Residual HH Cortex (1,280E / 12,800 NMDA Branches, 20 GPU Cores)")
    print("=" * 112)

    ids, vocab, w2i = load_tinystories(max_tokens=n_train + n_eval, vocab_size=256)
    train_ids, eval_ids = ids[:n_train], ids[n_train:]
    unk_pct = 100.0 * float(np.mean(ids == 0))
    print(f"  Corpus: {len(train_ids)} train + {len(eval_ids)} eval tokens | vocab={len(vocab)} | <unk>={unk_pct:.1f}% (excluded)\n")

    arms = [
        ("Arm 1: ZeroCol+Res+STM",        True,  0.35),
        ("Arm 2: ZeroCol+Res (NoSTM)",    False, 0.35),
        ("Arm 3: ZeroCol+Res+STM (lowH)", True,  0.08),
    ]
    results = [run_exp07_arm(n, stm, hs, train_ids, eval_ids, vocab, w2i) for n, stm, hs in arms]

    out_path = os.path.join(os.path.dirname(__file__), "..", "results", f"step2_exp07_{tag}.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(dict(tag=tag, arms=results), f, indent=2)
    print(f"\nSaved Exp 07 ({tag}) results to {os.path.abspath(out_path)}")


if __name__ == "__main__":
    main()
