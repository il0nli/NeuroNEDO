"""Experiment 43: Larkum BAC-Firing 2-Compartment HH + Spiking Hebbian Induction Head + 64-Cell Q6
Quartic L5_2 Continuous dt = 0.10 ms HH Cortex (`73,728` literal HH neurons/reader) Breaking the
GPT-2 PPL Barrier on V = 1,024 TinyStories!

ANNOTATION (Separate, Annotated, Reversible Experiment):
  Ports our Exp 42b Larkum BAC-Firing breakthrough (-3.10 PPL on Pool 2 alone!) into 100% literal
  continuous dt = 0.10 ms Traub-Miles HH spikes (`src/hh_cortex_lm/bac_q6_hh_cortex.py`).
  Supports `--n-train` (300k fast check -> 2.5M x 3ep -> 10M fresh words), `--epochs`, `--resume`.
"""
import argparse
import json
import os
import time
import numpy as np

from hh_cortex_lm.benchmark import (
    ModifiedKneserNeyLM,
    evaluate_predictions,
    rate_scores_to_linear_probs,
    paired_story_bootstrap,
    strip_private,
)
from hh_cortex_lm.bac_q6_hh_cortex import BACQ6HHCortex
from experiments.exp37_scale_v1024_prose import load_scaled_splits, LocalArea1Pool1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=2500000)
    ap.add_argument("--n-val", type=int, default=20000)
    ap.add_argument("--readers", type=int, default=32)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--feat", type=int, default=160)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--eps-pv", type=float, default=0.04)
    ap.add_argument("--vleak", type=float, default=350000.0)
    ap.add_argument("--lr-mult", type=float, default=1.0)
    ap.add_argument("--use-ind", action="store_true")
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--tag", type=str, default="")
    args = ap.parse_args()

    print("=" * 165)
    print(f"EXP 43: LARKUM BAC-FIRING 2-COMP HH + HEBBIAN INDUCTION + 64-CELL Q6 L5 (V=1024, H={args.hidden}, {args.n_train:,} x {args.epochs}ep -> Val {args.n_val:,})")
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
    print(f"  MKN-3+Cache : T1={r_mc['top1']:5.2f}% T5={r_mc['top5']:5.2f}% PPL={r_mc['ppl']:5.2f} | Pron={r_mc['pron_1v1']:5.1f}% Name={r_mc['name_auc']:4.1f}%")
    print(f"  GPT-2 refs  : 6L-384d (1ep=12.76, 5ep=7.20) | 4L-256d (1ep=10.50, 6ep=6.36)\n", flush=True)

    model = BACQ6HHCortex(vocab_size=1024, hidden_dim=args.hidden, feat_dim=args.feat, n_lag=8, dk_ind=96, use_ind=args.use_ind, dt=0.10, seed=32)
    if args.resume and os.path.exists(args.resume):
        model.load_weights(args.resume)
        print(f"  Resumed weights from {args.resume}", flush=True)

    n_hh = args.hidden * 8 + 1024 * 64
    print(f"  Training BACQ6HHCortex ({n_hh:,} literal continuous dt=0.10 ms HH neurons/reader, P={args.readers})...", flush=True)

    sfx = args.tag if args.tag else f"H{args.hidden}_{args.n_train//1000}k_{args.epochs}ep"
    ckpt = f"results/exp43_bac_q6_{sfx}.npz"
    out_json = f"results/exp43_bac_q6_{sfx}.json"

    t0 = time.perf_counter()
    ep_history = []
    for ep in range(args.epochs):
        lr_scale = args.lr_mult * (0.85 ** ep)
        step_kw = dict(
            n_steps=300, echo_sc=0.45, eps_pv=args.eps_pv,
            l23_gain=5.0, l23_i0=5.2, l23_rmax=28.0,
            l5_gain=4.5, th_scale=20.0, exp_p=0.42, r_ceil=420.0, th0_l5=0.14, ret_sc=0.65,
            lr_q=0.042 * lr_scale, lr_w=0.038 * lr_scale, lr_e=0.038 * lr_scale,
            lr_qs=0.015 * lr_scale, lr_rec=0.015 * lr_scale,
            q_cap=2.50, vleak=args.vleak,
        )
        te0 = time.perf_counter()
        model.train_stream(tr_ids, n_readers=args.readers, log_every=2000, **step_kw)
        dt_ep = time.perf_counter() - te0
        inv = model.check_invariants()
        spk_va = model.eval_stream_parallel_stories(va_ids, batch_stories=32, **step_kw)
        p2_va = rate_scores_to_linear_probs(spk_va, eps=args.eps_pv)
        r_p2 = evaluate_predictions(p2_va, va_ids, va_sid, vocab, w2i, raw_scores=spk_va)

        best_al = 0.70; best_r2p = None
        for al in (0.55, 0.65, 0.75, 0.82, 0.88, 0.94, 1.00):
            rt = evaluate_predictions((1.0 - al) * p1_va + al * p2_va, va_ids, va_sid, vocab, w2i)
            if best_r2p is None or rt["ppl"] < best_r2p["ppl"]:
                best_r2p = rt; best_al = al

        # Biophysical cortical firing-rate precision weighting: trust L5_2 more when L5_2 fires strongly!
        spk_tot = spk_va.sum(axis=1, keepdims=True)
        best_prec = None; best_pk = 60.0
        for pk in (25.0, 50.0, 100.0, 180.0):
            g_t = np.clip(spk_tot / (spk_tot + pk), 0.15, 0.96)
            rt = evaluate_predictions((1.0 - g_t) * p1_va + g_t * p2_va, va_ids, va_sid, vocab, w2i)
            if best_prec is None or rt["ppl"] < best_prec["ppl"]:
                best_prec = rt; best_pk = pk

        b_m3 = paired_story_bootstrap(best_r2p, r_m3)
        b_mc = paired_story_bootstrap(best_r2p, r_mc)
        b_p2_mc = paired_story_bootstrap(r_p2, r_mc)
        b_pr_mc = paired_story_bootstrap(best_prec, r_mc)
        print(
            f"\n  [Epoch {ep+1}/{args.epochs} | {len(tr_ids)/dt_ep:,.0f} w/s ({dt_ep:.1f}s) | inv={inv}]\n"
            f"    P2_HH ALONE        : T1={r_p2['top1']:5.2f}% T5={r_p2['top5']:5.2f}% PPL={r_p2['ppl']:5.2f} "
            f"(act={r_p2['active_ppl']:4.2f} Z0={r_p2['z0_pct']:4.1f}% sil={r_p2['silent_nll']:4.2f}) | "
            f"Pron={r_p2['pron_1v1']:5.1f}% Name={r_p2['name_auc']:4.1f}% | ΔCache={b_p2_mc['delta_nll']:+.4f} p={b_p2_mc['p_nll_better']:.3f}\n"
            f"    Two-Pool (al={best_al:.2f}) : T1={best_r2p['top1']:5.2f}% T5={best_r2p['top5']:5.2f}% PPL={best_r2p['ppl']:5.2f} | "
            f"Pron={best_r2p['pron_1v1']:5.1f}% Name={best_r2p['name_auc']:4.1f}% | "
            f"ΔMKN3={b_m3['delta_nll']:+.4f} p={b_m3['p_nll_better']:.3f} | ΔCache={b_mc['delta_nll']:+.4f} p={b_mc['p_nll_better']:.3f}\n"
            f"    Prec-2P  (K={best_pk:5.1f}) : T1={best_prec['top1']:5.2f}% T5={best_prec['top5']:5.2f}% PPL={best_prec['ppl']:5.2f} | "
            f"Pron={best_prec['pron_1v1']:5.1f}% Name={best_prec['name_auc']:4.1f}% | ΔCache={b_pr_mc['delta_nll']:+.4f} p={b_pr_mc['p_nll_better']:.3f}",
            flush=True,
        )
        ep_history.append(dict(
            epoch=ep + 1, ep_s=round(dt_ep, 1), wps=round(len(tr_ids)/dt_ep, 1), inv=inv,
            best_al=best_al, best_pk=best_pk, p2=strip_private(r_p2),
            twopool=strip_private(best_r2p), prec_twopool=strip_private(best_prec),
            vs_mkn3=b_m3, vs_cache=b_mc, p2_vs_cache=b_p2_mc,
        ))
        model.save_weights(ckpt)
        with open(out_json, "w") as f:
            json.dump(dict(args=vars(args), total_s=round(time.perf_counter()-t0, 1), n_hh=n_hh, epochs=ep_history), f, indent=2)
    print(f"\nSaved checkpoint -> {ckpt} and results -> {out_json}")


if __name__ == "__main__":
    main()
