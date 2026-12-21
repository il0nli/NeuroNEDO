"""Experiment 44: Clean Reset — 100% Strictly Local, Zero-Backprop, Zero-RMSProp,
Zero-Softmax, Zero-Pool1-Table, Continuous-State 2-Compartment HH + Wang-Buzsaki PV Cortex
on Locked Fair V = 256 (Train 80k -> Val 10k, 64 stories).

STRICT COMPLIANCE WITH AGENTS.md:
  - 5,760 literal continuous dt = 0.10 ms 2-comp Traub-Miles HH + Wang-Buzsaki PV neurons
  - NO state resets between words inside a story (only cleared at <eos>)
  - NO backward error vectors across layers (`L2/3` is 100% unsupervised Hebbian + PV k-WTA)
  - NO weight transport (`BQ`/`BW`), NO RMSProp/Adam, NO `Wp - Wm` fake subtraction
  - NO softmax, NO external n-gram Pool 1 table, NO external float lag ring buffer
"""
import argparse
import json
import time
import numpy as np

from hh_cortex_lm.benchmark import (
    load_fair_splits,
    ModifiedKneserNeyLM,
    evaluate_predictions,
    rate_scores_to_linear_probs,
    paired_story_bootstrap,
    strip_private,
)
from hh_cortex_lm.strict_local_hh import StrictLocalHHCortex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=80058)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--eta-l5", type=float, default=0.035)
    ap.add_argument("--eta-l5-exc", type=float, default=0.025)
    ap.add_argument("--eta-a2", type=float, default=0.015)
    ap.add_argument("--eps", type=float, default=0.08)
    ap.add_argument("--no-l23", action="store_true")
    ap.add_argument("--tag", type=str, default="80k_1ep")
    args = ap.parse_args()

    print("=" * 120)
    print(f"EXP 44: STRICT ZERO-BACKPROP CONTINUOUS 2-COMP HH + WB PV CORTEX (V=256, n_train={args.n_train:,}, epochs={args.epochs})")
    print("  ZERO backprop | ZERO weight transport | ZERO RMSProp | ZERO softmax | ZERO Pool-1 n-gram table | STRICT Dale W >= 0")
    print("=" * 120, flush=True)

    sp = load_fair_splits()
    tr_ids = sp["train_ids"][:args.n_train]
    va_ids = sp["val_ids"]
    va_sid = sp["val_story_ids"]
    vocab = sp["vocab"]
    w2i = sp["w2i"]
    eos_id = sp["eos_id"]

    mkn2 = ModifiedKneserNeyLM(256, eos_id, order=2); mkn2.fit(sp["train_ids"])
    mkn3 = ModifiedKneserNeyLM(256, eos_id, order=3); mkn3.fit(sp["train_ids"])
    r_m2 = evaluate_predictions(mkn2.score_split(va_ids, False), va_ids, va_sid, vocab, w2i)
    r_m3 = evaluate_predictions(mkn3.score_split(va_ids, False), va_ids, va_sid, vocab, w2i)
    r_mc = evaluate_predictions(mkn3.score_split(va_ids, True),  va_ids, va_sid, vocab, w2i)
    print(f"  Fair Val 10k Baselines (fit on full 80k train):")
    print(f"    MKN-2        : T1={r_m2['top1']:5.2f}% T5={r_m2['top5']:5.2f}% PPL={r_m2['ppl']:5.2f} | Pron={r_m2['pron_1v1']:5.1f}% Name={r_m2['name_auc']:4.1f}%")
    print(f"    MKN-3        : T1={r_m3['top1']:5.2f}% T5={r_m3['top5']:5.2f}% PPL={r_m3['ppl']:5.2f} | Pron={r_m3['pron_1v1']:5.1f}% Name={r_m3['name_auc']:4.1f}%")
    print(f"    MKN-3+Cache  : T1={r_mc['top1']:5.2f}% T5={r_mc['top5']:5.2f}% PPL={r_mc['ppl']:5.2f} | Pron={r_mc['pron_1v1']:5.1f}% Name={r_mc['name_auc']:4.1f}%")
    print(f"    Exp 31 D0 HH : T1=26.83% T5=51.53% PPL=33.85 (prev strict-local HH benchmark)\n", flush=True)

    model = StrictLocalHHCortex(vocab_size=256, l23_size=512, dt=0.10, seed=42)

    t0 = time.perf_counter()
    ep_logs = []
    for ep in range(args.epochs):
        te0 = time.perf_counter()
        model.run_stream(
            tr_ids, do_learn=True, use_l23=not args.no_l23,
            eta_a2=args.eta_a2, eta_l5=args.eta_l5, eta_l5_exc=args.eta_l5_exc,
            eps_readout=args.eps, log_every=max(2500, len(tr_ids) // 4),
        )
        dt_tr = time.perf_counter() - te0
        inv = model.check_invariants()
        assert inv["min_W_a2"] >= 0.0 and inv["min_W_l5"] >= 0.0, f"Dale violation: {inv}"

        spk_va = model.run_stream(va_ids, do_learn=False, use_l23=not args.no_l23, eps_readout=args.eps, log_every=0)
        p_va = rate_scores_to_linear_probs(spk_va, eps=args.eps)
        r_hh = evaluate_predictions(p_va, va_ids, va_sid, vocab, w2i, raw_scores=spk_va)
        b_m2 = paired_story_bootstrap(r_hh, r_m2)
        b_m3 = paired_story_bootstrap(r_hh, r_m3)

        print(
            f"\n  [Epoch {ep+1}/{args.epochs} | {len(tr_ids)/dt_tr:5.1f} w/s ({dt_tr:.1f}s) | inv={inv}]\n"
            f"    StrictLocal HH : T1={r_hh['top1']:5.2f}% T5={r_hh['top5']:5.2f}% PPL={r_hh['ppl']:5.2f} "
            f"(act={r_hh['active_ppl']:5.2f} Z0={r_hh['z0_pct']:4.1f}% sil={r_hh['silent_nll']:4.2f}) | "
            f"Pron={r_hh['pron_1v1']:5.1f}% Name={r_hh['name_auc']:4.1f}%\n"
            f"    vs MKN-2       : ΔNLL={b_m2['delta_nll']:+.4f} (p={b_m2['p_nll_better']:.3f}) | "
            f"vs MKN-3: ΔNLL={b_m3['delta_nll']:+.4f} (p={b_m3['p_nll_better']:.3f})",
            flush=True,
        )
        ep_logs.append(dict(
            epoch=ep + 1, train_s=round(dt_tr, 1), wps=round(len(tr_ids) / dt_tr, 1),
            inv=inv, metrics=strip_private(r_hh), vs_mkn2=b_m2, vs_mkn3=b_m3,
        ))

    out_path = f"results/exp44_strict_local_{args.tag}.json"
    with open(out_path, "w") as f:
        json.dump(dict(args=vars(args), total_s=round(time.perf_counter() - t0, 1), epochs=ep_logs), f, indent=2)
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
