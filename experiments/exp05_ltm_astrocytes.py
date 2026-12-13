"""Step 2 Experiment 05: Unified HH + PV + Astrocyte Cortex (LTM Tripartite Astrocytes).

Extends the astrocyte layer from STM into LTM so all 3 areas share the same unified
Excitatory HH + Wang-Buzsaki PV HH + Astrocyte architecture.

Three strictly local LTM astrocyte mechanisms (Araque 2014; Stellwagen & Malenka 2006; Papouin 2017):
  1. Adenosine homeostatic release brake (population pre-onset sensor, target 2.5 Hz)
  2. Per-neuron TNF-a multiplicative synaptic scaling (~10 s window, target 2.5 Hz, preserves branch ratios)
  3. Per-neuron D-serine NMDA LTP co-agonist gating (prevents high-frequency word dominance)

Pre-registered 4-arm comparison on continuous TinyStories (6,000 train + 1,500 eval, <unk> excluded):
  1. Arm 1: 10-br + STM (No LTM Astro, Binary 3% k=16)  — exact Exp 04 baseline
  2. Arm 2: 10-br + STM + LTM Astro (Binary 3% k=16)    — direct LTM astrocyte ablation
  3. Arm 3: 10-br + STM + LTM Astro (Binary 1.5% k=8)   — highest-capacity sparsity + LTM astrocytes
  4. Arm 4: 10-br NoSTM + LTM Astro (Binary 1.5% k=8)   — clean causal STM control with astrocytes

Saves results to `results/step2_exp05_ltm_astrocytes.json`.
"""

import json
import os
import time
import numpy as np

from hh_cortex_lm.multibranch import MultiBranchHHCortex, N_BRANCH
from experiments.exp01_stm_ltm_plasticity import (
    load_tinystories,
    MALE_PRONOUNS,
    FEMALE_PRONOUNS,
    COMMON_NAMES,
)
from experiments.exp04_code_sparsity_graded import (
    build_unified_code,
    install_unified_code,
    decode_reverse_cosine,
)


def run_astro_arm(
    name: str,
    sparsity: float,
    use_stm: bool,
    use_ltm_astro: bool,
    train_ids: np.ndarray,
    eval_ids: np.ndarray,
    vocab: list[str],
    w2i: dict[str, int],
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
    C = build_unified_code(len(vocab), cortex.n_ltm_e, "binary", sparsity, seed=7)
    install_unified_code(cortex, C, seed=101)
    cortex.reset_state(reset_weights=True)

    kw = dict(
        I_bg_e=2.70,
        w_max=0.18,
        th_d=0.12,
        th_p=0.95,
        gamma_p=1.2,
        gamma_d=0.60,
        eta_distal=0.45,
        ampa_gain=0.70,
        nmda_gain=1.35,
        sk_ca_sat=0.60,
        # LTM Astrocyte tripartite mechanisms (all 0.0 when use_ltm_astro=False)
        ast_beta=0.45 if use_ltm_astro else 0.0,
        ast_th_hz=2.5,
        ast_tau_ms=1000.0,
        tnf_eta=0.0012 if use_ltm_astro else 0.0,
        tnf_target=2.5,
        tnf_alpha=0.02,
        dser_gain=0.35 if use_ltm_astro else 0.0,
    )

    t0 = time.perf_counter()
    for i in range(0, len(train_ids), chunk_size):
        cortex.run_chunk(train_ids[i:i + chunk_size], do_learn=True, eta_ltm=0.16, eta_vogels_stm=2e-6, plasticity_kwargs=kw)
    train_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    all_cos, all_rate, all_pred, all_plat = [], [], [], []
    for i in range(0, len(eval_ids), chunk_size):
        out = cortex.run_chunk(eval_ids[i:i + chunk_size], do_learn=False, eta_ltm=0.0, eta_vogels_stm=0.0, plasticity_kwargs=kw)
        cs, rs = decode_reverse_cosine(out["pred_spk"], C)
        all_cos.append(cs); all_rate.append(rs)
        all_pred.append(out["pred_spk"]); all_plat.append(out["n_plateaus"])
    eval_s = time.perf_counter() - t1

    cos_scores = np.concatenate(all_cos, axis=0)
    rate_scores = np.concatenate(all_rate, axis=0)
    pred_spk = np.concatenate(all_pred, axis=0)
    n_plat = np.concatenate(all_plat, axis=0)

    # Extract final per-cell astrocyte rate dispersion & global astrocyte rate from ltm11_st
    st_np = np.array(cortex.ltm11_st, dtype=np.float32)
    E_SLEN = 7 + 4 * N_BRANCH
    r_cells = np.array([st_np[i * E_SLEN + 6] for i in range(cortex.n_ltm_e)], dtype=np.float32)
    astro_pop_final = float(st_np[-1])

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

    total_words = len(train_ids) + len(eval_ids)
    total_wall = train_s + eval_s
    res = dict(
        name=name,
        sparsity=sparsity,
        use_stm=use_stm,
        use_ltm_astro=use_ltm_astro,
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
        ltm_rate_std_hz=round(float(r_cells.std()), 2),
        astro_pop_hz=round(astro_pop_final, 2),
        plateaus_per_cell=round(float(n_plat.mean()), 3),
        w_pinned_pct=round(100.0 * float(np.mean(W_all[valid] >= 0.95 * kw["w_max"])), 2),
        words_per_sec=round(total_words / total_wall, 1),
        wall_s=round(total_wall, 2),
    )
    print(
        f"  {name:<30s} | Top1={res['top1_pct']:5.2f}% Top5={res['top5_pct']:5.2f}% MRR={res['mrr']:.4f} "
        f"PPL={res['spiking_ppl']:6.2f} | Pron={res['pronoun_acc']:5.1f}% NameAUC={res['name_auc']:5.1f}% | "
        f"Pre={res['ltm_pre_hz']:4.1f}Hz (std={res['ltm_rate_std_hz']:4.1f}) Plat={res['plateaus_per_cell']:.2f} "
        f"Pin={res['w_pinned_pct']:4.1f}% | {res['words_per_sec']:.0f}w/s"
    )
    return res


def main():
    print("=" * 90)
    print("STEP 2 EXP 05: Unified 3-Area HH + PV + Astrocyte Cortex (LTM Tripartite Astrocytes)")
    print("=" * 90)

    ids, vocab, w2i = load_tinystories(max_tokens=7500, vocab_size=256)
    train_ids, eval_ids = ids[:6000], ids[6000:]
    unk_pct = 100.0 * float(np.mean(ids == 0))
    print(f"  Corpus: {len(train_ids)} train + {len(eval_ids)} eval tokens | vocab={len(vocab)} | <unk>={unk_pct:.1f}% (excluded)\n")

    arms = [
        ("Arm 1: 10-br+STM (NoAstro 3%)", 0.03,   True,  False),
        ("Arm 2: 10-br+STM +Astro  3%",   0.03,   True,  True),
        ("Arm 3: 10-br+STM +Astro 1.5%",  0.0156, True,  True),
        ("Arm 4: 10-br NoSTM+Astro 1.5%", 0.0156, False, True),
    ]

    results = []
    for name, sp, use_stm, use_ast in arms:
        results.append(run_astro_arm(name, sp, use_stm, use_ast, train_ids, eval_ids, vocab, w2i))

    out_path = os.path.join(os.path.dirname(__file__), "..", "results", "step2_exp05_ltm_astrocytes.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(dict(arms=results), f, indent=2)
    print(f"\nSaved Exp 05 results to {os.path.abspath(out_path)}")


if __name__ == "__main__":
    main()
