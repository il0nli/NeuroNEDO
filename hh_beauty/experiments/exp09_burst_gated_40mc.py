"""Step 2 Experiment 09: Burst-Gated (Payeur 2021) 40-Minicolumn Disjoint HH Cortex (2,560E + 640PV, 25,600 Branches).

Builds directly on the two major discoveries from Exp 08 + post-run diagnostics:
  1. Payeur et al. (2021, Nat Neurosci) burst-dependent somatic teaching gate (burst_th = 4, I_teach = 6.5):
       Eliminated the 1.08% single-spike self-reinforcement false positives (108x drop -> 0.00010!) while
       keeping 100.0% target hit rate, slashing Disjoint k=10 LinPPL 329 -> 117.1 and SmRt 155 -> 95.1 on 6k words.
  2. Thermometer-ladder excitability & learning-rate calibration:
       In the burst-gated test, Disjoint k=10 had Pre = 0.25 Hz (too far below rheobase; only top 1-3 words fired).
       Raising I_bg_e into the rheobase sweet spot (5.95-6.25 with hetero_span = 0.65-0.70) + eta_ltm = 0.050
       lets the 10-neuron staggered ladder per word produce smooth graded spike counts across top 15-30 candidates.

4-Arm Controlled Sweep (p_ltm=40, Disjoint k=10, 25,600 active NMDA branches):
  - Arm 1: Split-US (br_split=1.0), I_bg=5.95, NoSTM
  - Arm 2: Split-US (br_split=1.0), I_bg=6.25, high-gain dendrite (ampa=1.3, nmda=1.5), NoSTM
  - Arm 3: Split-US (br_split=1.0), I_bg=5.95, +STM (silent-synapse apical, w_max_api=0.04)
  - Arm 4: Full-Somatic-US (br_split=2.0), I_bg=5.95, +STM (direct somatic-spike calibration across all 10 branches!)

Usage:
  python experiments/exp09_burst_gated_40mc.py          # fast 6k/1.5k smoke (~4.5 min)
  python experiments/exp09_burst_gated_40mc.py --full   # full 16k/2.5k run (~12 min)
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


def run_exp09_arm(
    name: str,
    use_stm: bool,
    br_split_err: float,
    I_bg_e: float,
    hetero_span: float,
    ampa_gain: float,
    nmda_gain: float,
    eta_ltm: float,
    train_ids: np.ndarray,
    eval_ids: np.ndarray,
    vocab: list[str],
    w2i: dict[str, int],
    p_ltm: int = 40,
    chunk_size: int = 32,
):
    cortex = MultiCoreHHCortex(
        vocab_size=len(vocab),
        p_ltm=p_ltm,  # 40 minicolumns (2 TGs/core on M5 Pro): 2,560E + 640PV = 25,600 active NMDA branches!
        seed=7,
        use_stm=use_stm,
        item_habituation=True,
        hab_tau_s=120.0,
        hab_deplete=0.25,
        zero_collision_layout=True,
        hetero_std=0.45,
    )
    C, mc_ibg = build_disjoint_minicolumn_code(len(vocab), p_ltm=p_ltm, hetero_span=hetero_span, seed=7)
    cortex.word_ltm_codes = C
    cortex.mc_ibg = mx.array(mc_ibg)
    cortex.reset_state(reset_weights=True)

    kw = dict(
        pre_bins=8,
        teach_end=16,
        burst_th=4,        # Payeur et al. (2021) burst-dependent somatic teaching gate (0.01% FP!)
        I_teach=6.8,       # clean somatic burst (6-12 spikes) on target, 0-2 spikes on non-target
        I_bg_e=I_bg_e,
        w_max=0.45,
        w_max_api=0.05,
        eta_distal=0.45,
        ampa_gain=ampa_gain,
        nmda_gain=nmda_gain,
        ast_beta=0.35,
        ast_th_hz=4.5,
        ast_tau_ms=1000.0,
        tnf_eta=0.0002,
        tnf_target=6.0,
        tnf_alpha=0.02,
        dser_gain=0.10,
        eta_exc=0.006,
        exc_max=0.90,
        us_v_half=-24.0,
        us_v_beta=8.0,
        br_split_err=br_split_err,
        soma_v_half=-40.0,
        soma_v_beta=2.5,
        g_sd_basal=0.055,
        g_sd_obl=0.030,
        g_sd_api=0.020,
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

    # Pure W_basal diagnostic readout (separates weight quality from spiking readout!)
    k_norm = C.sum(axis=1)
    w_scores = np.zeros((len(eval_ids), len(vocab)), dtype=np.float32)
    for t in range(1, len(eval_ids)):
        pw = int(eval_ids[t - 1])
        w_scores[t] = (C @ W_all[:, pw // 64, pw % 64]) / k_norm

    male_ids = [w2i[w] for w in MALE_PRONOUNS if w in w2i]
    fem_ids = [w2i[w] for w in FEMALE_PRONOUNS if w in w2i]
    name_ids = [w2i[w] for w in COMMON_NAMES if w in w2i]
    eos_id = w2i["<eos>"]

    top1_hits, top5_hits, rr_list, nll_list = [], [], [], []
    w_t1, w_t5 = [], []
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

        rs = np.maximum(rate_scores[t, 1:], 0.0) + 0.005
        prob = rs[wid - 1] / np.sum(rs)
        nll_list.append(-float(np.log(prob)))

        sw = w_scores[t].copy(); sw[0] = -1e9
        rkw = 1 + int(np.sum(sw[1:] > sw[wid]))
        w_t1.append(1.0 if rkw == 1 else 0.0)
        w_t5.append(1.0 if rkw <= 5 else 0.0)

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

    sm_rate_ppl, sm_rate_b = calibrated_softmax_ppl(rate_scores, eval_ids, eos_id, cal_n=250)
    sm_w_ppl, sm_w_b = calibrated_softmax_ppl(w_scores, eval_ids, eos_id, cal_n=250)

    total_words = len(train_ids) + len(eval_ids)
    total_wall = train_s + eval_s
    res = dict(
        name=name,
        use_stm=use_stm,
        br_split_err=br_split_err,
        I_bg_e=I_bg_e,
        eta_ltm=eta_ltm,
        n_train=len(train_ids),
        n_eval_tokens=len(top1_hits),
        top1_pct=round(100.0 * float(np.mean(top1_hits)), 2),
        top5_pct=round(100.0 * float(np.mean(top5_hits)), 2),
        mrr=round(float(np.mean(rr_list)), 4),
        linear_spiking_ppl=round(float(np.exp(np.mean(nll_list))), 2),
        diag_softmax_rate_ppl=round(sm_rate_ppl, 2),
        sm_rate_beta=sm_rate_b,
        w_basal_top1_pct=round(100.0 * float(np.mean(w_t1)), 2),
        w_basal_top5_pct=round(100.0 * float(np.mean(w_t5)), 2),
        w_basal_sm_ppl=round(sm_w_ppl, 2),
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
        f"  {name:<30s} | Top1={res['top1_pct']:5.2f}% Top5={res['top5_pct']:5.2f}% MRR={res['mrr']:.4f} "
        f"LinPPL={res['linear_spiking_ppl']:6.2f} SmRt={res['diag_softmax_rate_ppl']:5.2f} (Wb:{res['w_basal_sm_ppl']:5.1f}) | "
        f"Pron={res['pronoun_acc']:5.1f}% Name={res['name_auc']:5.1f}% | "
        f"Pre={res['ltm_pre_hz']:4.2f}Hz W={res['w_basal_mean']:.4f}/{res['w_oblique_mean']:.4f}/{res['w_apical_mean']:.4f} | {res['words_per_sec']:.0f}w/s"
    )
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="Run full 16k train + 2.5k eval (default: 6k/1.5k smoke)")
    args = ap.parse_args()

    n_train, n_eval = (16000, 2500) if args.full else (6000, 1500)
    tag = "full16k" if args.full else "smoke6k"

    print("=" * 132)
    print(f"STEP 2 EXP 09 ({tag}): Burst-Gated (Payeur 2021) 40-Minicolumn Disjoint HH Cortex (2,560E + 640PV, 25,600 Branches)")
    print("=" * 132)

    ids, vocab, w2i = load_tinystories(max_tokens=n_train + n_eval, vocab_size=256)
    train_ids, eval_ids = ids[:n_train], ids[n_train:]
    unk_pct = 100.0 * float(np.mean(ids == 0))
    print(f"  Corpus: {len(train_ids)} train + {len(eval_ids)} eval tokens | vocab={len(vocab)} | <unk>={unk_pct:.1f}% (excluded)\n")

    arms = [
        ("Arm 1: SplitUS I=5.95 NoSTM",   False, 1.0, 5.95, 0.65, 1.00, 1.20, 0.050),
        ("Arm 2: SplitUS I=6.25 HiG NoS", False, 1.0, 6.25, 0.70, 1.30, 1.50, 0.050),
        ("Arm 3: SplitUS I=5.95 +STM",    True,  1.0, 5.95, 0.65, 1.00, 1.20, 0.050),
        ("Arm 4: SomaUS  I=5.95 +STM",    True,  2.0, 5.95, 0.65, 1.00, 1.20, 0.050),
    ]
    results = [
        run_exp09_arm(n, stm, bse, ibg, hsp, ag, ng, eta, train_ids, eval_ids, vocab, w2i)
        for n, stm, bse, ibg, hsp, ag, ng, eta in arms
    ]

    out_path = os.path.join(os.path.dirname(__file__), "..", "results", f"step2_exp09_{tag}.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(dict(tag=tag, arms=results), f, indent=2)
    print(f"\nSaved Exp 09 ({tag}) results to {os.path.abspath(out_path)}")


if __name__ == "__main__":
    main()
