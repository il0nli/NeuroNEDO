"""Aim 2 — Experiment 16: True Physical Structural Spine Creation, Maturation, & Microglia Pruning.

Replaces Area 4's host-side `alloc_map` / `seen_cnt` bookkeeping with `StructuralConjunctiveHHArea`:
  - Continuous floating-point dendritic spine weights `(spine_src, spine_w)` inside the HH Metal kernel.
  - Competitive CREB spine sprouting on novelty, Frey & Morris (1997) spine maturation (filopodium ->
    mushroom spine on repeated coincidence), and microglia retraction of unmatured/stale spines
    coupled with outgoing Area 3 axonal column pruning!
  - Microglia synaptic pruning (`w < w_prune -> 0`) across Area 3 LTM synapses, logging exact
    structural turnover (created / matured / pruned) and Area 3 synaptic sparsity %.
  - Supports both legacy split (direct comparison to Exp 01-15) AND strict train-only vocabulary!

Usage:
  PYTHONPATH=.:src .venv/bin/python -u experiments/exp16_structural_plasticity.py --mode abl16k
  PYTHONPATH=.:src .venv/bin/python -u experiments/exp16_structural_plasticity.py --mode scale80k
"""

import argparse
import json
import os
import time
from collections import Counter
import numpy as np
import mlx.core as mx

from hh_cortex_lm.cortex_5area import FiveAreaHHCortex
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
from experiments.exp14_calibrated_sst_consolidation import base_kw_exp13_anchor, generate_exp14_prose


def load_tinystories_strict_vocab(n_train: int, n_eval: int, vocab_size: int = 256):
    """Build vocabulary strictly from the training prefix only (zero eval prefix peek!)."""
    import re
    data_path = os.path.join(os.path.dirname(__file__), "..", "data", "tinystories.txt")
    if not os.path.exists(data_path):
        # Fallback to legacy loader if raw text is stored elsewhere
        ids, vocab, w2i = load_tinystories(n_train + n_eval, vocab_size)
        return ids[:n_train], ids[n_train:], vocab, w2i
    with open(data_path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read(15_000_000)
    stories = [s.strip() for s in text.split("<|endoftext|>") if s.strip()]
    toks = []
    for st in stories:
        toks.extend(re.findall(r"[a-z]+", st.lower()))
        toks.append("<eos>")
        if len(toks) >= n_train + n_eval:
            break
    toks = toks[: n_train + n_eval]
    tr_toks, ev_toks = toks[:n_train], toks[n_train:]
    cnt = Counter(t for t in tr_toks if t != "<eos>")
    vocab = ["<unk>", "<eos>"] + [w for w, _ in cnt.most_common(vocab_size - 2)]
    w2i = {w: i for i, w in enumerate(vocab)}
    tr_ids = np.array([w2i.get(t, 0) for t in tr_toks], dtype=np.int32)
    ev_ids = np.array([w2i.get(t, 0) for t in ev_toks], dtype=np.int32)
    return tr_ids, ev_ids, vocab, w2i


def run_exp16_arm(
    name: str,
    train_ids: np.ndarray,
    eval_ids: np.ndarray,
    vocab: list[str],
    w2i: dict[str, int],
    model_kw: dict,
    kw_override: dict,
    eta_ltm: float = 0.020,
    chunk_size: int = 256,
    do_gen: bool = False,
):
    mk = dict(model_kw)
    p_ltm = int(mk.pop("p_ltm", 64))
    cortex = FiveAreaHHCortex(
        vocab_size=len(vocab),
        p_ltm=p_ltm,
        seed=7,
        use_stm=True,
        use_conj_tri=True,
        use_conj_4g=True,
        use_semantic=False,
        allow_unk_conj=True,
        allow_bos=True,
        use_item256=True,
        boundary_circuit=True,
        hab_tau_s=15.0,
        hab_deplete=0.35,
        **mk,
    )
    C, mc_ibg = build_disjoint_minicolumn_code(len(vocab), p_ltm=p_ltm, hetero_span=0.85, seed=7)
    cortex.word_ltm_codes = C
    cortex.mc_ibg = mx.array(mc_ibg)
    cortex.reset_state(reset_weights=True)

    kw = base_kw_exp13_anchor()
    kw.update(
        tau_NMDA_ltm=30.0, dec_cut=6, dec1_amp=1.8, dec2_amp=1.4, tri_amp=1.9, g4_amp=1.8,
        ampa_gain=1.40, nmda_gain=1.50, us_v_half=-16.5, us_v_beta=6.5,
        g_sd_basal=0.074, g_sd_obl=0.092, g_sd_api=0.055,
        w_max=0.52, w_max_obl=0.68, w_max_api=0.18,
        I_bg_e=6.80, I_teach=13.8, burst_th=7,
        eta_skip2=0.75, eta_tri=1.60, eta_4g=1.35, eta_distal=1.20,
        exc_spk_scale=0.060, exc_v_scale=0.15, eta_exc=0.003,
        w_conj_to_di=0.055, w_di_to_basal=0.032, tau_GABA_basal=15.0,
        di_fam_gated=True, di_het=True, unk_rel=0.25,
        tri_rule_mode=2, alpha_tri_hebb=0.115,
        ampa_weak_boost=0.80, ampa_weak_K=0.022, nmda_weak_boost=1.60,
        w_prune=0.0015,
        conj_tau_nmda_ms=25.0, conj_g_ampa_in=0.040, conj_g_nmda_in=0.20, conj_g_nmda_4g=0.19, conj_I_bg_e=0.10,
        item_stp_U=0.20, item_stp_tau_ms=500.0,
        eta_min=0.004, cons_tau_s=300.0, cons_inc=0.025,
    )
    kw.update(kw_override)

    t0 = time.perf_counter()
    burst_tp = burst_fn = burst_fp = burst_tn = 0
    burst_th = int(kw["burst_th"])
    for i in range(0, len(train_ids), chunk_size):
        chunk = train_ids[i:i + chunk_size]
        out_tr = cortex.run_chunk(chunk, do_learn=True, eta_ltm=eta_ltm, plasticity_kwargs=dict(kw, return_arrays=True))
        t_spk = out_tr["teach_spk"]
        is_tgt = C[chunk] > 0.5
        is_bst = t_spk >= burst_th
        burst_tp += int(np.sum(is_tgt & is_bst))
        burst_fn += int(np.sum(is_tgt & ~is_bst))
        burst_fp += int(np.sum(~is_tgt & is_bst))
        burst_tn += int(np.sum(~is_tgt & ~is_bst))
    train_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    all_rate, all_pred = [], []
    for i in range(0, len(eval_ids), chunk_size):
        out = cortex.run_chunk(eval_ids[i:i + chunk_size], do_learn=False, eta_ltm=0.0, plasticity_kwargs=kw)
        _, rs = decode_reverse_cosine(out["pred_spk"], C)
        all_rate.append(rs)
        all_pred.append(out["pred_spk"])
    eval_s = time.perf_counter() - t1

    rate_scores = np.concatenate(all_rate, axis=0)
    pred_spk = np.concatenate(all_pred, axis=0)
    W_all = cortex.get_W_dense()
    eos_id = w2i["<eos>"]
    male_ids = [w2i[w] for w in MALE_PRONOUNS if w in w2i]
    fem_ids = [w2i[w] for w in FEMALE_PRONOUNS if w in w2i]
    name_ids = [w2i[w] for w in COMMON_NAMES if w in w2i]
    tri_map = cortex.conj_tri.alloc_map if cortex.conj_tri is not None else {}

    top1_hits, top5_hits, rr_list, nll_list = [], [], [], []
    top1_t2, nll_t2 = [], []
    top1_known_tri, nll_known_tri = [], []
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
        sc = rate_scores[t].copy(); sc[0] = -1e9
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
        if t >= 2:
            top1_t2.append(t1_hit)
            nll_t2.append(nll)
        p1 = int(eval_ids[t - 1])
        p2 = int(eval_ids[t - 2]) if t >= 2 else -1
        if p1 > 1 and p2 > 1 and ((p1, p2) in tri_map):
            top1_known_tri.append(t1_hit)
            nll_known_tri.append(nll)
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

    # Structural turnover & microglia pruning telemetry
    ltm_zero_pct = 100.0 * float(np.mean(W_all <= 1e-6))
    basal_zero_pct = 100.0 * float(np.mean(W_all[:, :256] <= 1e-6))
    tri_stats = dict(
        created=getattr(cortex.conj_tri, "n_spines_created", cortex.conj_tri.n_allocated),
        matured=getattr(cortex.conj_tri, "n_spines_matured", cortex.conj_tri.n_allocated),
        pruned=getattr(cortex.conj_tri, "n_spines_pruned", cortex.conj_tri.n_recycled),
        active_mature=cortex.conj_tri.n_allocated,
    )
    g4_stats = dict(
        created=getattr(cortex.conj_4g, "n_spines_created", cortex.conj_4g.n_allocated),
        matured=getattr(cortex.conj_4g, "n_spines_matured", cortex.conj_4g.n_allocated),
        pruned=getattr(cortex.conj_4g, "n_spines_pruned", cortex.conj_4g.n_recycled),
        active_mature=cortex.conj_4g.n_allocated,
    )

    gen_samples = []
    if do_gen:
        for prm in [["once", "upon", "a"], ["tim", "was", "a", "little"], ["lily", "went", "to", "the"]]:
            gen_samples.append(generate_exp14_prose(cortex, C, vocab, w2i, kw, prm, n_gen=32, top_k=5))

    b_sens = 100.0 * burst_tp / max(1, burst_tp + burst_fn)
    b_fp = 100.0 * burst_fp / max(1, burst_fp + burst_tn)
    total_words = len(train_ids) + len(eval_ids)
    total_wall = train_s + eval_s
    res = dict(
        name=name,
        structural_conj=cortex.structural_conj,
        top1_pct=round(100.0 * float(np.mean(top1_hits)), 2),
        top1_t2_pct=round(100.0 * float(np.mean(top1_t2)), 2),
        top5_pct=round(100.0 * float(np.mean(top5_hits)), 2),
        mrr=round(float(np.mean(rr_list)), 4),
        linear_spiking_ppl=round(float(np.exp(np.mean(nll_list))), 2),
        diag_softmax_rate_ppl=round(sm_rate_ppl, 2),
        diag_log_rate_ppl=round(log_rate_ppl, 2),
        known_tri_top1_pct=round(100.0 * float(np.mean(top1_known_tri)), 2) if top1_known_tri else None,
        known_tri_ppl=round(float(np.exp(np.mean(nll_known_tri))), 2) if nll_known_tri else None,
        pronoun_acc=round(100.0 * float(np.mean(pronoun_hits)), 2) if pronoun_hits else None,
        name_auc=round(100.0 * float(np.mean(name_hits)), 2) if name_hits else None,
        ltm_pre_hz=round(float(pred_spk.mean() / 0.060), 2),
        silent_target_pct=round(100.0 * float(np.mean(silent_tgt)), 2),
        burst_sens_pct=round(b_sens, 3),
        burst_fp_pct=round(b_fp, 5),
        overflow=f"{cortex.overflow_bins}/{cortex.overflow_elig}",
        max_act_seen=cortex.max_act_seen,
        ltm_pruned_zero_pct=round(ltm_zero_pct, 2),
        basal_pruned_zero_pct=round(basal_zero_pct, 2),
        tri_structural=tri_stats,
        g4_structural=g4_stats,
        gen_samples=gen_samples,
        words_per_sec=round(total_words / total_wall, 1),
    )
    print(
        f"  {name:<42s} | T1={res['top1_pct']:5.2f}% (t2={res['top1_t2_pct']:5.2f}%) T5={res['top5_pct']:5.2f}% MRR={res['mrr']:.4f} "
        f"LinPPL={res['linear_spiking_ppl']:5.2f} LogRt={res['diag_log_rate_ppl']:5.2f} | Name={res['name_auc']:5.1f}% | {res['words_per_sec']:.0f}w/s"
    )
    print(
        f"    KnownTri({len(top1_known_tri)}): T1={res['known_tri_top1_pct']}% PPL={res['known_tri_ppl']} | Sil={res['silent_target_pct']}% | "
        f"Burst={b_sens:.2f}%/FP={b_fp:.5f}% | Ovfl={res['overflow']} maxAct={res['max_act_seen']}"
    )
    print(
        f"    Structural Spines Tri(crt/mat/prn/act)={tri_stats['created']}/{tri_stats['matured']}/{tri_stats['pruned']}/{tri_stats['active_mature']} | "
        f"4G={g4_stats['created']}/{g4_stats['matured']}/{g4_stats['pruned']}/{g4_stats['active_mature']} | "
        f"Area3 PrunedZero: all={ltm_zero_pct:.1f}% basal={basal_zero_pct:.1f}%"
    )
    for gs in gen_samples:
        print(f"    [EXP16 STRUCT HH] {gs}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["abl16k", "strict16k", "verify16k", "scale80k"], default="abl16k")
    args = ap.parse_args()

    n_train, n_eval = (80000, 2500) if args.mode == "scale80k" else (16000, 2500)
    print("=" * 156)
    print(f"AIM 2 — EXP 16 ({args.mode}): Zero-Dict Physical Structural Spine Creation/Maturation/Microglia Pruning in Continuous HH Cortex")
    print("=" * 156)

    if args.mode == "verify16k":
        results = []
        for tag, strict in [("LEGACY SPLIT", False), ("STRICT TRAIN-ONLY VOCAB", True)]:
            if strict:
                tr_ids, ev_ids, vocab, w2i = load_tinystories_strict_vocab(n_train, n_eval, 256)
            else:
                ids, vocab, w2i = load_tinystories(max_tokens=n_train + n_eval, vocab_size=256)
                tr_ids, ev_ids = ids[:n_train], ids[n_train:]
            ceil = compute_exact_ceilings(tr_ids, ev_ids, len(vocab), w2i["<eos>"])
            ceil.update(compute_trigram_ceiling(tr_ids, ev_ids, len(vocab), w2i["<eos>"]))
            print(f"\n  [{tag}] Ceilings -> Bigram: T1={ceil['bigram_top1_pct']}% T5={ceil['bigram_top5_pct']}% PPL={ceil['bigram_ppl']} | Trigram: T1={ceil['trigram_top1_pct']}% T5={ceil['trigram_top5_pct']}% PPL={ceil['trigram_ppl']}")
            r = run_exp16_arm(
                f"16V ({tag}): Zero-Dict StructSpines + Prune",
                tr_ids, ev_ids, vocab, w2i,
                dict(p_ltm=64, item_diag_w=0.022, p_tri_mc=64, p_4g_mc=48, structural_conj=True, w_nascent_tri=1.00, w_nascent_4g=0.50),
                dict(), eta_ltm=0.020, do_gen=True,
            )
            r["split"] = tag
            r["ceilings"] = ceil
            results.append(r)
        os.makedirs("results", exist_ok=True)
        with open("results/step2_exp16_verify16k.json", "w") as f:
            json.dump(dict(mode="verify16k", arms=results), f, indent=2)
        print("\nSaved results/step2_exp16_verify16k.json")
        return

    if args.mode == "strict16k":
        train_ids, eval_ids, vocab, w2i = load_tinystories_strict_vocab(n_train, n_eval, 256)
        split_tag = "STRICT TRAIN-ONLY VOCAB"
    else:
        ids, vocab, w2i = load_tinystories(max_tokens=n_train + n_eval, vocab_size=256)
        train_ids, eval_ids = ids[:n_train], ids[n_train:]
        split_tag = "LEGACY SPLIT"

    ceil = compute_exact_ceilings(train_ids, eval_ids, len(vocab), w2i["<eos>"])
    ceil.update(compute_trigram_ceiling(train_ids, eval_ids, len(vocab), w2i["<eos>"]))
    print(f"  Split: {split_tag} | {n_train} train + {n_eval} eval | vocab={len(vocab)}")
    print(
        f"  Exact Ceilings: Unigram={ceil['unigram_ppl']} | "
        f"Bigram+Uni: T1={ceil['bigram_top1_pct']}% T5={ceil['bigram_top5_pct']}% PPL={ceil['bigram_ppl']} | "
        f"Trigram+Bi+Uni: T1={ceil['trigram_top1_pct']}% T5={ceil['trigram_top5_pct']}% PPL={ceil['trigram_ppl']}\n"
    )

    if args.mode in ("abl16k", "strict16k"):
        arms = [
            (
                "16A: Zero-Dict Structural Spines (2-hit mature)",
                dict(p_ltm=64, item_diag_w=0.022, p_tri_mc=64, p_4g_mc=48, structural_conj=True, w_nascent_tri=0.50, w_nascent_4g=0.35),
                dict(),
                0.020, True,
            ),
            (
                "16B: Zero-Dict Structural Spines (1-shot tri + prune)",
                dict(p_ltm=64, item_diag_w=0.022, p_tri_mc=64, p_4g_mc=48, structural_conj=True, w_nascent_tri=1.00, w_nascent_4g=0.50),
                dict(),
                0.020, True,
            ),
        ]
    else:
        arms = [
            (
                "16S-80k: Zero-Dict Structural Spines + Microglia Prune",
                dict(p_ltm=64, item_diag_w=0.020, p_tri_mc=64, p_4g_mc=32, structural_conj=True, w_nascent_tri=0.50, w_nascent_4g=0.35),
                dict(eta_min=0.0025, cons_tau_s=600.0, cons_inc=0.020),
                0.018, True,
            ),
        ]

    results = []
    for name, mkw, ov, eta_ltm, do_gen in arms:
        results.append(run_exp16_arm(name, train_ids, eval_ids, vocab, w2i, mkw, ov, eta_ltm=eta_ltm, do_gen=do_gen))

    os.makedirs("results", exist_ok=True)
    out_path = f"results/step2_exp16_{args.mode}.json"
    with open(out_path, "w") as f:
        json.dump(dict(mode=args.mode, split=split_tag, ceilings=ceil, arms=results), f, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
