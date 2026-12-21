"""Experiment 45: Strictly Neuron-Local Segregated 5-Compartment HH + Unsupervised Conjunctive L2/3
on Locked Fair V = 256 (Train 80k -> Val 10k, 64 stories).

3-Arm Clean Ablation (ALL arms 100% ZERO backprop, ZERO s_sum in training, ZERO mean_x,
ZERO RMSProp, ZERO softmax, ZERO Pool-1 n-gram table, STRICT Dale W >= 0, continuous HH state):
  - S0: Segregated 4-Branch Area 1 -> L5 Core ONLY (no L2/3)
  - S1: S0 + 1,024-E / 128-PV Unsupervised Conjunctive L2/3 (dW = eta * r_i * (x_j - W_ij), ZERO signal from L5!)
  - S2: S1 + Single Global Surprise Scalar modulating L2/3 plasticity rate (3-factor Hebbian, NEVER a vector!)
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
from hh_cortex_lm.strict_local_v2_hh import StrictLocalMultiCompHH


def run_arm(name: str, tr_ids, va_ids, va_sid, vocab, w2i, r_m2, r_m3, r_s0=None, use_l23=False, use_surprise=False, epochs=1, eps=0.05, s_scale=45.0):
    print(f"\n--- {name} ---", flush=True)
    m = StrictLocalMultiCompHH(vocab_size=256, l23_size=1024, dt=0.10, seed=42)
    t0 = time.perf_counter()
    for ep in range(epochs):
        m.run_stream(
            tr_ids, do_learn=True, use_l23=use_l23, use_surprise_mod=use_surprise,
            s_scale=s_scale, log_every=max(2500, len(tr_ids) // 4),
        )
    dt_tr = time.perf_counter() - t0
    inv = m.check_invariants()
    assert inv["min_synapse"] >= 0.0, f"Dale violation: {inv}"

    spk_va = m.run_stream(va_ids, do_learn=False, use_l23=use_l23, s_scale=s_scale, log_every=0)
    p_va = rate_scores_to_linear_probs(spk_va, eps=eps)
    r = evaluate_predictions(p_va, va_ids, va_sid, vocab, w2i, raw_scores=spk_va)
    b_m2 = paired_story_bootstrap(r, r_m2)
    b_m3 = paired_story_bootstrap(r, r_m3)
    b_s0 = paired_story_bootstrap(r, r_s0) if r_s0 is not None else None

    s0_str = f" | vs S0: ΔNLL={b_s0['delta_nll']:+.4f} (p={b_s0['p_nll_better']:.3f})" if b_s0 else ""
    print(
        f"  [{name:34s} | {len(tr_ids)*epochs/dt_tr:5.1f} w/s ({dt_tr:.1f}s) | inv={inv}]\n"
        f"    Val 10k: T1={r['top1']:5.2f}% T5={r['top5']:5.2f}% PPL={r['ppl']:5.2f} "
        f"(act={r['active_ppl']:5.2f} Z0={r['z0_pct']:4.1f}% sil={r['silent_nll']:4.2f}) | "
        f"Pron={r['pron_1v1']:5.1f}% Name={r['name_auc']:4.1f}%\n"
        f"    vs MKN-2: ΔNLL={b_m2['delta_nll']:+.4f} (p={b_m2['p_nll_better']:.3f}) | "
        f"vs MKN-3: ΔNLL={b_m3['delta_nll']:+.4f} (p={b_m3['p_nll_better']:.3f}){s0_str}",
        flush=True,
    )
    return r, dict(name=name, train_s=round(dt_tr, 1), inv=inv, metrics=strip_private(r), vs_mkn2=b_m2, vs_mkn3=b_m3, vs_s0=b_s0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=80058)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--s-scale", type=float, default=45.0)
    ap.add_argument("--eps", type=float, default=0.05)
    ap.add_argument("--tag", type=str, default="80k_1ep")
    args = ap.parse_args()

    print("=" * 125)
    print(f"EXP 45: STRICT NEURON-LOCAL 5-COMP HH + UNSUPERVISED CONJUNCTIVE L2/3 (V=256, n_train={args.n_train:,}, ep={args.epochs})")
    print("  ZERO backprop | ZERO s_sum in training | ZERO mean_x | ZERO RMSProp | ZERO softmax | ZERO Pool-1 table | STRICT Dale >= 0")
    print("=" * 125, flush=True)

    sp = load_fair_splits()
    tr_ids = sp["train_ids"][:args.n_train]
    va_ids, va_sid, vocab, w2i, eos_id = sp["val_ids"], sp["val_story_ids"], sp["vocab"], sp["w2i"], sp["eos_id"]

    mkn2 = ModifiedKneserNeyLM(256, eos_id, order=2); mkn2.fit(sp["train_ids"])
    mkn3 = ModifiedKneserNeyLM(256, eos_id, order=3); mkn3.fit(sp["train_ids"])
    r_m2 = evaluate_predictions(mkn2.score_split(va_ids, False), va_ids, va_sid, vocab, w2i)
    r_m3 = evaluate_predictions(mkn3.score_split(va_ids, False), va_ids, va_sid, vocab, w2i)
    r_mc = evaluate_predictions(mkn3.score_split(va_ids, True),  va_ids, va_sid, vocab, w2i)
    print(f"  Baselines: MKN-2={r_m2['ppl']:.2f} (T1={r_m2['top1']:.2f}%) | MKN-3={r_m3['ppl']:.2f} (T1={r_m3['top1']:.2f}%) | Cache={r_mc['ppl']:.2f} (T1={r_mc['top1']:.2f}%) | Exp31 D0=33.85", flush=True)

    r_s0, d_s0 = run_arm("S0: Segregated 4-Br Core ONLY",       tr_ids, va_ids, va_sid, vocab, w2i, r_m2, r_m3, None, use_l23=False, use_surprise=False, epochs=args.epochs, eps=args.eps, s_scale=args.s_scale)
    r_s1, d_s1 = run_arm("S1: + Unsupervised Conj L2/3",        tr_ids, va_ids, va_sid, vocab, w2i, r_m2, r_m3, r_s0, use_l23=True,  use_surprise=False, epochs=args.epochs, eps=args.eps, s_scale=args.s_scale)
    r_s2, d_s2 = run_arm("S2: + Global Surprise Scalar L2/3",   tr_ids, va_ids, va_sid, vocab, w2i, r_m2, r_m3, r_s0, use_l23=True,  use_surprise=True,  epochs=args.epochs, eps=args.eps, s_scale=args.s_scale)

    out_path = f"results/exp45_strict_v2_{args.tag}.json"
    with open(out_path, "w") as f:
        json.dump(dict(args=vars(args), arms=[d_s0, d_s1, d_s2]), f, indent=2)
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
