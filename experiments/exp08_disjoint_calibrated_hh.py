"""Step 2 Experiment 08: Calibrated Proximal-Coupled 10-Branch HH + Disjoint Staggered-Threshold Assemblies.

Directly fixes all 3 root causes diagnosed from Exp 07 instrumentation:
  1. Zone-specific electrotonic axial coupling (Spruston 2008 / Larkum 2009):
       g_sd_basal = 0.055, g_sd_obl = 0.030, g_sd_api = 0.020 + I_bg_e = 5.30
     so a single proximal basal branch smoothly drives 0 -> 3 somatic HH spikes across W in [0.00, 0.40].
  2. Smooth 80 ms mean dendritic potential + self-limiting residual Urbanczik-Senn:
       - Basal (0..3, w_{t-1}): branch-local r_br_local matched directly to the HH f-I curve
         (us_v_half = -22 mV, us_v_beta = 8.0 mV; rest -63 mV -> 0.0059).
       - Oblique (4..7, w_{t-2}) & Apical (8..9, STM): max(r_pred_soma, r_br_local) with silent-synapse init
         (W_api ~ 0.0001), e_norm_api = 1.0, w_max_api = 0.04 -> strictly self-limiting, zero STM flood!
  3. Disjoint staggered-threshold cortical assemblies (k=5 at p_ltm=20, k=10 at p_ltm=40):
       - Zero inter-word assembly crosstalk (each word owns k dedicated HH pyramidal neurons distributed
         across k different minicolumns so each minicolumn holds 64 competing words with PV inhibition).
       - Staggered intrinsic rheobase ladder across the k neurons -> biophysical thermometer code!

Pre-registered targets (6k/1.5k smoke, vs Exp 07 best 11.45% Top-1 / 25.23% Top-5 / 135.4 SmRt / 174.6 LinPPL):
  - Top-1 >= 22%, Top-5 >= 45%, SmRt PPL <= 55, Linear Spiking PPL <= 95
  - +STM stays <= 5.0 Hz, within +/-1.5 pp of NoSTM on Top-1/Top-5/PPL, and improves Pronoun & NameAUC.

Usage:
  python experiments/exp08_disjoint_calibrated_hh.py          # fast 6k/1.5k smoke (~4.5 min)
  python experiments/exp08_disjoint_calibrated_hh.py --full   # full 16k/2.5k run (~12 min)
"""

import argparse
import json
import os
import time
import numpy as np
import mlx.core as mx

from hh_cortex_lm.minicolumn_ltm import MultiCoreHHCortex, NE_MC, NI_MC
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


def build_disjoint_minicolumn_code(
    vocab_size: int,
    p_ltm: int,
    hetero_span: float = 0.55,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    """Build zero-collision cortical assemblies with staggered intrinsic thresholds across minicolumns.

    Each word owns k = (p_ltm * NE_MC) // vocab_size dedicated 11-comp HH neurons placed in k distinct
    minicolumns (shuffled per block so every 64-cell minicolumn holds 64 competing words under local PV
    inhibition) with staggered baseline currents linspace(-hetero_span, +hetero_span, k).
    """
    n_e = p_ltm * NE_MC
    assert n_e % vocab_size == 0 and vocab_size % NE_MC == 0, "Need n_e divisible by vocab_size and vocab_size by 64"
    k = n_e // vocab_size
    mc_per_block = vocab_size // NE_MC  # 4 minicolumns = 256 cells per block

    rng = np.random.default_rng(seed + 101)
    C = np.zeros((vocab_size, n_e), dtype=np.float32)
    ibg_e = np.zeros(n_e, dtype=np.float32)
    ladder = np.linspace(-hetero_span, +hetero_span, k, dtype=np.float32)

    for m in range(k):
        perm = rng.permutation(vocab_size)
        base_cell = m * mc_per_block * NE_MC
        for w in range(vocab_size):
            cell_id = base_cell + int(perm[w])
            C[w, cell_id] = 1.0
            ibg_e[cell_id] = float(ladder[m] + rng.normal(0.0, 0.02))

    # Pack into mc_ibg layout: per minicolumn [NE_MC E cells, NI_MC PV cells]
    mc_ibg_blocks = []
    for g in range(p_ltm):
        e_slice = ibg_e[g * NE_MC:(g + 1) * NE_MC]
        i_slice = rng.normal(0.0, 0.02, size=NI_MC).astype(np.float32)
        mc_ibg_blocks.append(np.concatenate([e_slice, i_slice]))
    mc_ibg = np.concatenate(mc_ibg_blocks).astype(np.float32)
    return C, mc_ibg


def run_exp08_arm(
    name: str,
    disjoint: bool,
    p_ltm: int,
    use_stm: bool,
    train_ids: np.ndarray,
    eval_ids: np.ndarray,
    vocab: list[str],
    w2i: dict[str, int],
    eta_ltm: float = 0.22,
    chunk_size: int = 32,
):
    cortex = MultiCoreHHCortex(
        vocab_size=len(vocab),
        p_ltm=p_ltm,
        seed=7,
        use_stm=use_stm,
        item_habituation=True,
        hab_tau_s=120.0,
        hab_deplete=0.25,
        zero_collision_layout=True,
        hetero_std=0.45,
    )
    if disjoint:
        C, mc_ibg = build_disjoint_minicolumn_code(len(vocab), p_ltm=p_ltm, hetero_span=0.55, seed=7)
        cortex.word_ltm_codes = C
        cortex.mc_ibg = mx.array(mc_ibg)
    else:
        C = build_unified_code(len(vocab), cortex.n_ltm_e, "binary", 24.0 / cortex.n_ltm_e, seed=7)
        cortex.word_ltm_codes = C.astype(np.float32)
    cortex.reset_state(reset_weights=True)

    kw = dict(
        pre_bins=8,        # 80 ms pre-onset predictive window (zero lookahead: STM starts at 80 ms too!)
        teach_end=16,      # 80..160 ms somatic teaching burst
        I_bg_e=5.30,       # calibrated right below rheobase for g_sd_tot=0.38 -> 0..3+ spikes smoothly!
        w_max=0.45,
        w_max_api=0.04,    # prevents 48-ch STM flood on apical tuft
        eta_distal=0.20,
        ampa_gain=1.00,
        nmda_gain=1.20,
        ast_beta=0.35,
        ast_th_hz=4.5,
        ast_tau_ms=1000.0,
        tnf_eta=0.0003,
        tnf_target=5.0,
        tnf_alpha=0.02,
        dser_gain=0.15,
        eta_exc=0.020,
        exc_max=0.80,
        us_v_half=-22.0,   # matched directly to HH Vd f-I curve: rest -63mV -> 0.006, -39mV -> 0.11, -22mV -> 0.50!
        us_v_beta=8.0,
        br_split_err=1.0,  # basal = local branch Vd_mean; oblique/apical = max(r_pred_soma, r_br_local)
        soma_v_half=-41.0, # rest Vs=-54mV -> r_vs=0.0055 (matches 1/256 baseline, zero DC drift!)
        soma_v_beta=2.5,
        g_sd_basal=0.055,  # proximal basal dendrites (Spruston 2008)
        g_sd_obl=0.030,    # oblique dendrites
        g_sd_api=0.020,    # distal apical tuft
        spk_scale=0.35,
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

        rs = np.maximum(rate_scores[t, 1:], 0.0) + 0.005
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

    # Quick diagnostic on canonical bigrams
    bg_diag = {}
    for w1, w2 in [("once", "upon"), ("in", "the"), ("a", "little"), ("he", "was"), ("she", "was")]:
        if w1 in w2i and w2 in w2i:
            i1, i2 = w2i[w1], w2i[w2]
            br, slot = i1 // 64, i1 % 64
            tgt = C[i2] > 0.5
            bg_diag[f"{w1}->{w2}"] = round(float(W_all[tgt, br, slot].mean()), 3)

    total_words = len(train_ids) + len(eval_ids)
    total_wall = train_s + eval_s
    res = dict(
        name=name,
        disjoint=disjoint,
        p_ltm=p_ltm,
        n_ltm_e=cortex.n_ltm_e,
        use_stm=use_stm,
        n_train=len(train_ids),
        n_eval_tokens=len(top1_hits),
        top1_pct=round(100.0 * float(np.mean(top1_hits)), 2),
        top5_pct=round(100.0 * float(np.mean(top5_hits)), 2),
        mrr=round(float(np.mean(rr_list)), 4),
        linear_spiking_ppl=round(float(np.exp(np.mean(nll_list))), 2),
        diag_softmax_cos_ppl=round(sm_cos_ppl, 2),
        diag_softmax_rate_ppl=round(sm_rate_ppl, 2),
        sm_rate_beta=sm_rate_b,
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
        bigram_w=bg_diag,
        words_per_sec=round(total_words / total_wall, 1),
        wall_s=round(total_wall, 2),
    )
    print(
        f"  {name:<30s} | Top1={res['top1_pct']:5.2f}% Top5={res['top5_pct']:5.2f}% MRR={res['mrr']:.4f} "
        f"LinPPL={res['linear_spiking_ppl']:6.2f} SmRt={res['diag_softmax_rate_ppl']:5.2f} | "
        f"Pron={res['pronoun_acc']:5.1f}% Name={res['name_auc']:5.1f}% | "
        f"Pre={res['ltm_pre_hz']:4.1f}Hz Plat={res['plateaus_per_cell']:.2f} "
        f"W(b/o/a)={res['w_basal_mean']:.4f}/{res['w_oblique_mean']:.4f}/{res['w_apical_mean']:.4f} | {res['words_per_sec']:.0f}w/s"
    )
    print(f"    bigram W: {bg_diag}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="Run full 16k train + 2.5k eval (default: 6k/1.5k smoke)")
    args = ap.parse_args()

    n_train, n_eval = (16000, 2500) if args.full else (6000, 1500)
    tag = "full16k" if args.full else "smoke6k"

    print("=" * 124)
    print(f"STEP 2 EXP 08 ({tag}): Calibrated Proximal 10-Branch HH + Disjoint Staggered-Threshold Cortical Assemblies")
    print("=" * 124)

    ids, vocab, w2i = load_tinystories(max_tokens=n_train + n_eval, vocab_size=256)
    train_ids, eval_ids = ids[:n_train], ids[n_train:]
    unk_pct = 100.0 * float(np.mean(ids == 0))
    print(f"  Corpus: {len(train_ids)} train + {len(eval_ids)} eval tokens | vocab={len(vocab)} | <unk>={unk_pct:.1f}% (excluded)\n")

    arms = [
        ("Arm 1: Overlap k=24 (NoSTM)",       False, 20, False),
        ("Arm 2: Disjoint k=5 (NoSTM)",       True,  20, False),
        ("Arm 3: Disjoint k=5 (+STM)",        True,  20, True),
        ("Arm 4: Disjoint k=10 (+STM, 40mc)", True,  40, True),
    ]
    results = [run_exp08_arm(n, disj, p, stm, train_ids, eval_ids, vocab, w2i) for n, disj, p, stm in arms]

    out_path = os.path.join(os.path.dirname(__file__), "..", "results", f"step2_exp08_{tag}.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(dict(tag=tag, arms=results), f, indent=2)
    print(f"\nSaved Exp 08 ({tag}) results to {os.path.abspath(out_path)}")


if __name__ == "__main__":
    main()
