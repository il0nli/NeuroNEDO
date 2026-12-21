"""Experiment 46: Attacking MKN-2 (35.30 PPL / 23.11% T1) with 100% Strictly Neuron-Local,
Zero-Backprop, Zero-s_sum, Zero-RMSProp, Zero-Softmax 32-Cell 5-Compartment HH Core.

Tests the exact 1 / s_scale resolution theorem (32 staggered 5-comp HH cells/word = 8,192 E + 1,024 PV,
s_scale = 360 -> resolves conditional probabilities down to P ~ 0.003 with >= 1 spike!) and isolates
W0_fast (bigram) vs W3_can (I_CAN story memory) vs gentle W1_nmda (90/400 ms NMDA) over 2-3 epochs.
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
from hh_cortex_lm.strict_local_v2_hh import StrictLocalMultiCompHH


def run_cfg(name, tr_ids, va_ids, va_sid, vocab, w2i, r_m2, r_m3, n_cells=32, s_scale=360.0, epochs=2, use_nmda=False, use_can=False, gsd1=0.05, eta_w0=0.055, eta_w1=0.005, eta_w3=0.020, eta_exc=0.065, eps=0.15):
    print(f"\n=== {name} (n_cells={n_cells}, s_scale={s_scale}, ep={epochs}) ===", flush=True)
    m = StrictLocalMultiCompHH(vocab_size=256, l23_size=1024, n_cells_l5=n_cells, dt=0.10, seed=42)
    ep_res = []
    for ep in range(epochs):
        t0 = time.perf_counter()
        # Gentle epoch-level decay on constant scalar eta (no RMSProp!)
        sc = 1.0 if ep == 0 else (0.7 if ep == 1 else 0.5)
        m.run_stream(
            tr_ids, do_learn=True, use_l23=False, use_nmda=use_nmda, use_can=use_can,
            gsd1_val=gsd1, eta_w0=eta_w0 * sc, eta_w1=eta_w1 * sc, eta_w3=eta_w3 * sc,
            eta_l5_exc=eta_exc * sc, s_scale=s_scale, log_every=40000,
        )
        dt_ep = time.perf_counter() - t0
        inv = m.check_invariants()
        assert inv["min_synapse"] >= 0.0
        spk_va = m.run_stream(va_ids, do_learn=False, use_l23=False, use_nmda=use_nmda, use_can=use_can, gsd1_val=gsd1, s_scale=s_scale, log_every=0)
        p_va = rate_scores_to_linear_probs(spk_va, eps=eps)
        r = evaluate_predictions(p_va, va_ids, va_sid, vocab, w2i, raw_scores=spk_va)
        b_m2 = paired_story_bootstrap(r, r_m2)
        b_m3 = paired_story_bootstrap(r, r_m3)
        print(
            f"  [Ep {ep+1}/{epochs} | {len(tr_ids)/dt_ep:5.1f} w/s ({dt_ep:.1f}s) | maxW=({inv['max_W0']},{inv['max_W1']},{inv['max_W3']})]\n"
            f"    Val 10k: T1={r['top1']:5.2f}% T5={r['top5']:5.2f}% PPL={r['ppl']:5.2f} "
            f"(act={r['active_ppl']:5.2f} Z0={r['z0_pct']:4.1f}% sil={r['silent_nll']:4.2f}) | "
            f"Pron={r['pron_1v1']:5.1f}% Name={r['name_auc']:4.1f}%\n"
            f"    vs MKN-2: ΔNLL={b_m2['delta_nll']:+.4f} (p={b_m2['p_nll_better']:.3f}) | "
            f"vs MKN-3: ΔNLL={b_m3['delta_nll']:+.4f} (p={b_m3['p_nll_better']:.3f})",
            flush=True,
        )
        ep_res.append(dict(epoch=ep + 1, ep_s=round(dt_ep, 1), inv=inv, metrics=strip_private(r), vs_mkn2=b_m2, vs_mkn3=b_m3))
    return dict(name=name, epochs=ep_res)


def main():
    print("=" * 125)
    print("EXP 46: STRICT NEURON-LOCAL 32-CELL 5-COMP HH CORE ABLATION vs MKN-2 (35.30) ON FAIR 80k -> Val 10k")
    print("  ZERO backprop | ZERO s_sum in training | ZERO RMSProp | ZERO softmax | ZERO Pool-1 table | STRICT Dale >= 0")
    print("=" * 125, flush=True)
    sp = load_fair_splits()
    tr_ids, va_ids, va_sid, vocab, w2i, eos_id = sp["train_ids"], sp["val_ids"], sp["val_story_ids"], sp["vocab"], sp["w2i"], sp["eos_id"]

    mkn2 = ModifiedKneserNeyLM(256, eos_id, order=2); mkn2.fit(tr_ids)
    mkn3 = ModifiedKneserNeyLM(256, eos_id, order=3); mkn3.fit(tr_ids)
    r_m2 = evaluate_predictions(mkn2.score_split(va_ids, False), va_ids, va_sid, vocab, w2i)
    r_m3 = evaluate_predictions(mkn3.score_split(va_ids, False), va_ids, va_sid, vocab, w2i)
    print(f"  Baselines: MKN-2={r_m2['ppl']:.2f} (T1={r_m2['top1']:.2f}%) | MKN-3={r_m3['ppl']:.2f} (T1={r_m3['top1']:.2f}%)", flush=True)

    res = []
    res.append(run_cfg("C0: Fast Bigram ONLY (W0 + I_exc)",        tr_ids, va_ids, va_sid, vocab, w2i, r_m2, r_m3, n_cells=32, s_scale=360.0, epochs=2, use_nmda=False, use_can=False))
    res.append(run_cfg("C1: Fast Bigram + I_CAN Story Memory",     tr_ids, va_ids, va_sid, vocab, w2i, r_m2, r_m3, n_cells=32, s_scale=360.0, epochs=2, use_nmda=False, use_can=True))
    res.append(run_cfg("C2: Fast + Gentle NMDA + I_CAN (3ep)",     tr_ids, va_ids, va_sid, vocab, w2i, r_m2, r_m3, n_cells=32, s_scale=360.0, epochs=3, use_nmda=True,  use_can=True, gsd1=0.03, eta_w1=0.005))

    out_path = "results/exp46_strict_core_mkn2.json"
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
