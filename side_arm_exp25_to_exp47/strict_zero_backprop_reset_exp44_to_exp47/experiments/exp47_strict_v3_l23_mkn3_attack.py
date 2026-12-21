"""Experiment 47: Attacking MKN-3 (31.12 PPL / 26.96% T1) with 12,096-Neuron 100% Strictly Local,
Zero-Backprop, Zero-s_sum, Zero-RMSProp, Zero-Softmax Multi-Compartment HH Cortex + Ultra-Sparse
2-Spine Unsupervised L2/3 Coincidence Neurons.

Paired Ablation on Locked Fair 80k -> Val 10k (64 stories; Locked Test 20k untouched):
  - V3_A: Clean GluN2A/2B Area 1 + 32-cell 5-comp L5 (W0 + W1 + W3 + W_inh_fast), NO L2/3.
  - V3_B: V3_A + 2,048 Ultra-Sparse 2-Spine Unsupervised L2/3 Coincidence HH Neurons
          (W2_l23 + W_inh_l23, ZERO signal from L5!).
"""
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
from hh_cortex_lm.strict_local_v3_hh import StrictLocalV3HH


def run_arm(
    name, tr_ids, va_ids, va_sid, vocab, w2i, r_m2, r_m3, r_m3c,
    use_l23=True, l23_size=2048, epochs=3, eps=0.15,
):
    print(f"\n=== {name} (use_l23={use_l23}, H={l23_size}, ep={epochs}) ===", flush=True)
    m = StrictLocalV3HH(vocab_size=256, l23_size=l23_size, dt=0.10, seed=42)
    ep_res = []
    sched = [1.0, 0.55, 0.30, 0.20]
    last_r = None
    for ep in range(epochs):
        t0 = time.perf_counter()
        sc = sched[min(ep, len(sched) - 1)]
        # Epoch 1: unsupervised L2/3 structural recruitment + survival pruning across 80k words.
        # Epochs 2-3: L2/3 receptive fields frozen so L5 dendritic synapses converge cleanly!
        m.run_stream(
            tr_ids, do_learn=True, learn_l23=(use_l23 and ep == 0),
            use_l23=use_l23, use_nmda=True, use_can=True,
            use_ff_gaba=True, use_can_gaba=False, use_l23_gaba=use_l23,
            eta_w0=0.028 * sc, eta_w1=0.005 * sc, eta_w2=0.045 * sc, eta_w3=0.016 * sc,
            eta_inh_fast=0.010 * sc, eta_inh_l23=0.009 * sc, eta_l5_exc=0.030 * sc,
            s_scale=360.0, gsd1_val=0.035, gsd2_val=0.15, log_every=40000,
        )
        dt_ep = time.perf_counter() - t0
        inv = m.check_invariants()
        assert inv["min_synapse"] >= 0.0
        spk_va = m.run_stream(
            va_ids, do_learn=False, learn_l23=False,
            use_l23=use_l23, use_nmda=True, use_can=True,
            use_ff_gaba=True, use_can_gaba=False, use_l23_gaba=use_l23,
            s_scale=360.0, gsd1_val=0.035, gsd2_val=0.15, log_every=0,
        )
        p_va = rate_scores_to_linear_probs(spk_va, eps=eps)
        r = evaluate_predictions(p_va, va_ids, va_sid, vocab, w2i, raw_scores=spk_va)
        last_r = r
        b_m2 = paired_story_bootstrap(r, r_m2)
        b_m3 = paired_story_bootstrap(r, r_m3)
        b_m3c = paired_story_bootstrap(r, r_m3c)
        print(
            f"  [Ep {ep+1}/{epochs} | {len(tr_ids)/dt_ep:5.1f} w/s ({dt_ep:.1f}s) | "
            f"maxW=({inv['max_W0']},{inv['max_W1']},{inv['max_W2']},{inv['max_W3']}) "
            f"Winh=({inv['max_Winh_fast']},{inv['max_Winh_l23']}) L23={inv['l23_live_cells']}]\n"
            f"    Val 10k: T1={r['top1']:5.2f}% T5={r['top5']:5.2f}% PPL={r['ppl']:5.2f} "
            f"(act={r['active_ppl']:5.2f} Z0={r['z0_pct']:4.1f}% sil={r['silent_nll']:4.2f}) | "
            f"Pron={r['pron_1v1']:5.1f}% Name={r['name_auc']:4.1f}%\n"
            f"    vs MKN-2: ΔNLL={b_m2['delta_nll']:+.4f} (p={b_m2['p_nll_better']:.3f}) | "
            f"vs MKN-3: ΔNLL={b_m3['delta_nll']:+.4f} (p={b_m3['p_nll_better']:.3f}) | "
            f"vs MKN-3+C: ΔNLL={b_m3c['delta_nll']:+.4f} (p={b_m3c['p_nll_better']:.3f})",
            flush=True,
        )
        ep_res.append(dict(
            epoch=ep + 1, ep_s=round(dt_ep, 1), inv=inv,
            metrics=strip_private(r), vs_mkn2=b_m2, vs_mkn3=b_m3, vs_mkn3c=b_m3c,
        ))
    return dict(name=name, epochs=ep_res), last_r, m


def main():
    print("=" * 125)
    print("EXP 47: 12,096-NEURON STRICTLY LOCAL ZERO-BACKPROP HH CORTEX + 2-SPINE UNSUPERVISED L2/3 vs MKN-3 (31.12)")
    print("  ZERO backprop | ZERO L5->L2/3 signal | ZERO s_sum | ZERO RMSProp | ZERO softmax | ZERO Pool-1 | Dale >= 0")
    print("=" * 125, flush=True)
    sp = load_fair_splits()
    tr_ids, va_ids, va_sid, vocab, w2i, eos_id = (
        sp["train_ids"], sp["val_ids"], sp["val_story_ids"], sp["vocab"], sp["w2i"], sp["eos_id"]
    )

    mkn2 = ModifiedKneserNeyLM(256, eos_id, order=2); mkn2.fit(tr_ids)
    mkn3 = ModifiedKneserNeyLM(256, eos_id, order=3); mkn3.fit(tr_ids)
    r_m2  = evaluate_predictions(mkn2.score_split(va_ids, False), va_ids, va_sid, vocab, w2i)
    r_m3  = evaluate_predictions(mkn3.score_split(va_ids, False), va_ids, va_sid, vocab, w2i)
    r_m3c = evaluate_predictions(mkn3.score_split(va_ids, True),  va_ids, va_sid, vocab, w2i)
    print(
        f"  Baselines: MKN-2={r_m2['ppl']:.2f} (T1={r_m2['top1']:.2f}%) | "
        f"MKN-3={r_m3['ppl']:.2f} (T1={r_m3['top1']:.2f}%) | "
        f"MKN-3+Cache={r_m3c['ppl']:.2f} (T1={r_m3c['top1']:.2f}%)",
        flush=True,
    )

    res_a, r_a, _ = run_arm(
        "V3_A: Core Only (Clean GluN2A/2B Area 1 + 32c L5 + GABA, NO L2/3)",
        tr_ids, va_ids, va_sid, vocab, w2i, r_m2, r_m3, r_m3c, use_l23=False, epochs=3,
    )
    res_b, r_b, m_b = run_arm(
        "V3_B: Full Cortex (+ 2,048 Ultra-Sparse 2-Spine Unsupervised L2/3 HH)",
        tr_ids, va_ids, va_sid, vocab, w2i, r_m2, r_m3, r_m3c, use_l23=True, l23_size=2048, epochs=3,
    )

    b_ab = paired_story_bootstrap(r_b, r_a)
    print("\n" + "=" * 125)
    print(f"PAIRED ABLATION (V3_B +L2/3 vs V3_A Core): ΔNLL={b_ab['delta_nll']:+.4f} "
          f"[{b_ab['ci95_low']:+.4f}, {b_ab['ci95_high']:+.4f}] (p={b_ab['p_nll_better']:.3f}) | "
          f"ΔT1={r_b['top1']-r_a['top1']:+.2f} pp | ΔPPL={r_b['ppl']-r_a['ppl']:+.2f}")
    print("=" * 125, flush=True)

    # Print top 15 unsupervised L2/3 pairs
    top_cells = np.argsort(m_b.r_ema_a2)[::-1][:20]
    pairs_str = [f"({vocab[int(np.argmax(m_b.W_a2_nmed[c]))]} {vocab[int(np.argmax(m_b.W_a2_fast[c]))]})" for c in top_cells]
    print("Top 20 unsupervised L2/3 coincidence pairs:", ", ".join(pairs_str), flush=True)

    out_path = "results/exp47_strict_v3_l23_mkn3.json"
    with open(out_path, "w") as f:
        json.dump(dict(arms=[res_a, res_b], ablation_b_vs_a=b_ab, top20_l23_pairs=pairs_str), f, indent=2)
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
