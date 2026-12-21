"""Experiment 38b (Fast V = 1,024 300k -> 20k Calibration, Depth & Asymmetric-Feedback Proof):
Tests our GPT-2-killer upgrades in continuous dt = 0.10 ms Traub-Miles HH spikes (`deep_hh_cortex.py`):
  - D0: 16-cell Heterogeneous Noisy-OU L5_2 + 4-Head Time-Cell Lookback (1-layer, H=512)
        -> directly measures Z0 collapse (13.8% -> <2%) & Pool 2 PPL drop vs Exp 37 (26.65 -> ?)
  - D1: Same + 2-Layer Deep HH Hierarchy (L2/3_2 -> L2/3_3 -> L5_2, 20,480 continuous HH neurons/reader!)
  - D2: Asymmetric-Feedback Control (BQ initialized randomly != Q + independent decay -> breaks exact
        Kolen-Pollack symmetry to verify genuine non-backprop learning!)
  - Also supports `--full-2500k` or `--n-train` to immediately scale the winner to 2.5M / 10M words!
"""
import argparse
import json
import time
import numpy as np

from hh_cortex_lm.benchmark import (
    ModifiedKneserNeyLM,
    evaluate_predictions,
    rate_scores_to_linear_probs,
    paired_story_bootstrap,
    strip_private,
)
from hh_cortex_lm.deep_hh_cortex import DeepMultiHeadHHCortex
from experiments.exp37_scale_v1024_prose import load_scaled_splits, LocalArea1Pool1


def run_cfg(tag: str, tr_ids, va_ids, va_sid, vocab, w2i, p1_va, r_m3, r_mc, model_kw: dict, step_kw: dict, n_readers: int = 16):
    m = DeepMultiHeadHHCortex(**model_kw)
    n_hh = (m.H * 4 * (2 if m.use_layer2 else 1)) + m.V * 16
    t0 = time.perf_counter()
    m.train_stream(tr_ids, n_readers=n_readers, log_every=4000, **step_kw)
    dt_tr = time.perf_counter() - t0
    inv = m.check_invariants()
    spk_va = m.eval_stream_parallel_stories(va_ids, batch_stories=32, **step_kw)
    p2_va = rate_scores_to_linear_probs(spk_va, eps=step_kw["eps_pv"])
    r_p2 = evaluate_predictions(p2_va, va_ids, va_sid, vocab, w2i, raw_scores=spk_va)

    best_al = 0.55; best_r2p = None
    for al in (0.45, 0.55, 0.65, 0.75, 0.85):
        r_tmp = evaluate_predictions((1.0 - al) * p1_va + al * p2_va, va_ids, va_sid, vocab, w2i)
        if best_r2p is None or r_tmp["ppl"] < best_r2p["ppl"]:
            best_r2p = r_tmp; best_al = al

    b_m3 = paired_story_bootstrap(best_r2p, r_m3)
    b_mc = paired_story_bootstrap(best_r2p, r_mc)
    b_p2_m3 = paired_story_bootstrap(r_p2, r_m3)
    print(
        f"  [{tag:28s}] ({n_hh:,} HH/r, {len(tr_ids)/dt_tr:5.0f}w/s, {dt_tr:5.1f}s) | "
        f"P2_HH: T1={r_p2['top1']:5.2f}% PPL={r_p2['ppl']:5.2f} (act={r_p2['active_ppl']:4.2f} Z0={r_p2['z0_pct']:4.1f}% Pron={r_p2['pron_1v1']:5.1f}%) | "
        f"2P(al={best_al:.2f}): T1={best_r2p['top1']:5.2f}% T5={best_r2p['top5']:5.2f}% PPL={best_r2p['ppl']:5.2f} Pron={best_r2p['pron_1v1']:5.1f}% Name={best_r2p['name_auc']:4.1f}% | "
        f"ΔCache={b_mc['delta_nll']:+.4f} p={b_mc['p_nll_better']:.3f}",
        flush=True,
    )
    print(f"      inv: max|Q-BQ|={inv['max_q_bq_diff']:.3f}, max|W2-BW2|={inv['max_w2_bw2_diff']:.1e}, max|Wr-BWr|={inv['max_wr_bwr_diff']:.1e}, min_syn={inv['min_synapse']:.4f}", flush=True)
    return dict(
        tag=tag, n_hh=n_hh, wps=round(len(tr_ids)/dt_tr, 1), train_s=round(dt_tr, 1),
        inv=inv, best_al=best_al, p2=strip_private(r_p2), twopool=strip_private(best_r2p),
        vs_mkn3=b_m3, vs_cache=b_mc, p2_vs_mkn3=b_p2_m3,
    ), m, r_p2, best_r2p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=300000)
    ap.add_argument("--n-val", type=int, default=20000)
    ap.add_argument("--readers", type=int, default=16)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--mode", type=str, default="screen", choices=("screen", "deep_only"))
    ap.add_argument("--sigma-ou", type=float, default=1.60)
    ap.add_argument("--th0-l5", type=float, default=-0.35)
    ap.add_argument("--l5-span", type=float, default=34.0)
    ap.add_argument("--eps-pv", type=float, default=0.015)
    ap.add_argument("--vleak", type=float, default=150000.0)
    args = ap.parse_args()

    print("=" * 165)
    print(f"EXP 38b: DEEP MULTI-HEAD HETEROGENEOUS-16 NOISY-OU L5 HH CORTEX (V=1024, H={args.hidden}, {args.n_train:,} -> Val {args.n_val:,})")
    print("=" * 165)

    sp = load_scaled_splits(args.n_train, args.n_val, vocab_size=1024)
    tr_ids, va_ids = sp["train_ids"], sp["val_ids"]
    va_sid, vocab, w2i, eos_id = sp["val_story_ids"], sp["vocab"], sp["w2i"], sp["eos_id"]

    mkn3 = ModifiedKneserNeyLM(1024, eos_id, order=3); mkn3.fit(tr_ids)
    r_m3 = evaluate_predictions(mkn3.score_split(va_ids, False), va_ids, va_sid, vocab, w2i)
    r_mc = evaluate_predictions(mkn3.score_split(va_ids, True),  va_ids, va_sid, vocab, w2i)
    pool1 = LocalArea1Pool1(1024, eos_id); pool1.fit(tr_ids)
    p1_va = pool1.score_split(va_ids)
    print(f"  MKN-3       : T1={r_m3['top1']:5.2f}% T5={r_m3['top5']:5.2f}% PPL={r_m3['ppl']:5.2f} | Pron={r_m3['pron_1v1']:5.1f}% Name={r_m3['name_auc']:4.1f}%")
    print(f"  MKN-3+Cache : T1={r_mc['top1']:5.2f}% T5={r_mc['top5']:5.2f}% PPL={r_mc['ppl']:5.2f} | Pron={r_mc['pron_1v1']:5.1f}% Name={r_mc['name_auc']:4.1f}%\n", flush=True)

    step_kw = dict(
        n_steps=300, n_steps_p1=80,
        eps_pv=args.eps_pv, l23_gain=5.0, l23_i0=5.2, l23_rmax=28.0,
        l5_gain=5.0, l5_span=args.l5_span, r_ceil=185.0, th0_l5=args.th0_l5,
        sigma_ou=args.sigma_ou, power_p=2.4, ret_sc=0.55,
        lr_q=0.055, lr_w=0.045, lr_w2=0.035, lr_e=0.045, lr_qs=0.014, lr_ret=0.008, lr_sel=0.04,
        q_cap=1.85, vleak=args.vleak,
    )

    recs = []
    if args.mode == "screen":
        r0, _, rp2_0, r2p_0 = run_cfg(
            "D0: 1L Noisy16 + 4H-TC", tr_ids, va_ids, va_sid, vocab, w2i, p1_va, r_m3, r_mc,
            dict(vocab_size=1024, hidden_dim=args.hidden, feat_dim=128, n_heads=4, use_layer2=False, seed=32),
            step_kw, n_readers=args.readers,
        )
        recs.append(r0)
        r1, _, rp2_1, r2p_1 = run_cfg(
            "D1: 2L Deep Noisy16 + 4H-TC", tr_ids, va_ids, va_sid, vocab, w2i, p1_va, r_m3, r_mc,
            dict(vocab_size=1024, hidden_dim=args.hidden, feat_dim=128, n_heads=4, use_layer2=True, seed=32),
            step_kw, n_readers=args.readers,
        )
        recs.append(r1)
        r2, _, rp2_2, r2p_2 = run_cfg(
            "D2: 2L ASYMMETRIC BQ!=Q", tr_ids, va_ids, va_sid, vocab, w2i, p1_va, r_m3, r_mc,
            dict(vocab_size=1024, hidden_dim=args.hidden, feat_dim=128, n_heads=4, use_layer2=True, seed=32, asymmetric_fb_noise=0.12),
            step_kw, n_readers=args.readers,
        )
        recs.append(r2)
        b_10 = paired_story_bootstrap(r2p_1, r2p_0)
        b_p2_10 = paired_story_bootstrap(rp2_1, rp2_0)
        b_21 = paired_story_bootstrap(r2p_2, r2p_1)
        print("\n  === PAIRED BOOTSTRAP ===")
        print(f"    D1 (2L Deep) vs D0 (1L) [Two-Pool]: ΔNLL={b_10['delta_nll']:+.4f} {b_10['ci95_nll']} p={b_10['p_nll_better']:.3f}")
        print(f"    D1 (2L Deep) vs D0 (1L) [P2 alone]: ΔNLL={b_p2_10['delta_nll']:+.4f} {b_p2_10['ci95_nll']} p={b_p2_10['p_nll_better']:.3f}")
        print(f"    D2 (Asym BQ!=Q) vs D1 (Sym)       : ΔNLL={b_21['delta_nll']:+.4f} {b_21['ci95_nll']} p={b_21['p_nll_better']:.3f}")
    else:
        r1, m1, _, _ = run_cfg(
            f"Deep2L_H{args.hidden}_{args.n_train//1000}k", tr_ids, va_ids, va_sid, vocab, w2i, p1_va, r_m3, r_mc,
            dict(vocab_size=1024, hidden_dim=args.hidden, feat_dim=128, n_heads=4, use_layer2=True, seed=32),
            step_kw, n_readers=args.readers,
        )
        recs.append(r1)

    out_path = f"results/exp38b_deep_hh_{args.mode}_{args.n_train//1000}k.json"
    with open(out_path, "w") as f:
        json.dump(recs, f, indent=2)
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
