"""Experiment 46b: Strictly Neuron-Local, Zero-Backprop, Zero-s_sum, Zero-RMSProp, Zero-Softmax
32-Cell 5-Compartment HH Core + Clean AMPA Area 1 + Disynaptic Feedforward GABA-A vs MKN-2 (35.30).

All mechanisms in plain literal math:
  - Area 1: 256 fast AMPA-only sensory HH cells + 256 persistent I_CAN HH cells + 64 WB PV interneurons
    (continuous dt=0.10 ms across words; resets only on <eos>).
  - Area 3 (L5): 256 words x 32 staggered 5-comp HH E (8,192 E) + 1,024 WB PV interneurons.
  - Excitatory weights W0_fast, W1_nmda, W3_can >= 0 driving active NMDA/AMPA dendritic branches (E_exc = 0 mV).
  - Inhibitory weights W_inh_fast >= 0 driving real somatic GABA-A shunting conductance (E_GABA = -75 mV).
  - Plasticity: 100% neuron-private (zero s_sum, zero RMSProp, zero backward weights):
      p_self   = clip(spk_pre / 360.0, 0, 1)
      s_burst  = ((spk_on - 0.24 * spk_pre) >= 60.0)
      delta    = s_burst * (1 - p_self) - (1 - s_burst) * (spk_pre > 0) * p_self
      W_exc   += eta_exc * (delta[:, None] * x[None, :]), clipped >= 0
      W_inh   -= eta_inh * (delta[:, None] * x_fast[None, :]), clipped >= 0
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


def run_cfg(
    name, tr_ids, va_ids, va_sid, vocab, w2i, r_m2, r_m3,
    n_cells=32, s_scale=360.0, epochs=3, use_nmda=False, use_can=False,
    use_ff_gaba=True, gsd1=0.03, eta_w0=0.028, eta_inh=0.010,
    eta_w1=0.004, eta_w3=0.016, eta_exc=0.030, eps=0.15,
):
    print(f"\n=== {name} (n_cells={n_cells}, s_scale={s_scale}, ep={epochs}) ===", flush=True)
    m = StrictLocalMultiCompHH(vocab_size=256, l23_size=1024, n_cells_l5=n_cells, dt=0.10, seed=42)
    ep_res = []
    sched = [1.0, 0.55, 0.30, 0.20]
    for ep in range(epochs):
        t0 = time.perf_counter()
        sc = sched[min(ep, len(sched) - 1)]
        m.run_stream(
            tr_ids, do_learn=True, use_l23=False, use_nmda=use_nmda, use_can=use_can,
            use_ff_gaba=use_ff_gaba, gsd1_val=gsd1,
            eta_w0=eta_w0 * sc, eta_inh=eta_inh * sc, eta_w1=eta_w1 * sc,
            eta_w3=eta_w3 * sc, eta_l5_exc=eta_exc * sc, s_scale=s_scale, log_every=40000,
        )
        dt_ep = time.perf_counter() - t0
        inv = m.check_invariants()
        assert inv["min_synapse"] >= 0.0
        spk_va = m.run_stream(
            va_ids, do_learn=False, use_l23=False, use_nmda=use_nmda, use_can=use_can,
            use_ff_gaba=use_ff_gaba, gsd1_val=gsd1, s_scale=s_scale, log_every=0,
        )
        p_va = rate_scores_to_linear_probs(spk_va, eps=eps)
        r = evaluate_predictions(p_va, va_ids, va_sid, vocab, w2i, raw_scores=spk_va)
        b_m2 = paired_story_bootstrap(r, r_m2)
        b_m3 = paired_story_bootstrap(r, r_m3)
        p_va35 = rate_scores_to_linear_probs(spk_va, eps=0.35)
        r35 = evaluate_predictions(p_va35, va_ids, va_sid, vocab, w2i, raw_scores=spk_va)
        print(
            f"  [Ep {ep+1}/{epochs} | {len(tr_ids)/dt_ep:5.1f} w/s ({dt_ep:.1f}s) | "
            f"maxW=({inv['max_W0']},{inv['max_W1']},{inv['max_W3']}), Winh={inv['max_Winh']}]\n"
            f"    Val 10k (eps=0.15): T1={r['top1']:5.2f}% T5={r['top5']:5.2f}% PPL={r['ppl']:5.2f} "
            f"(act={r['active_ppl']:5.2f} Z0={r['z0_pct']:4.1f}% sil={r['silent_nll']:4.2f}) | "
            f"Pron={r['pron_1v1']:5.1f}% Name={r['name_auc']:4.1f}%\n"
            f"    Val 10k (eps=0.35): PPL={r35['ppl']:5.2f} (act={r35['active_ppl']:5.2f}) | "
            f"vs MKN-2: ΔNLL={b_m2['delta_nll']:+.4f} (p={b_m2['p_nll_better']:.3f}) | "
            f"vs MKN-3: ΔNLL={b_m3['delta_nll']:+.4f} (p={b_m3['p_nll_better']:.3f})",
            flush=True,
        )
        ep_res.append(dict(
            epoch=ep + 1, ep_s=round(dt_ep, 1), inv=inv,
            metrics=strip_private(r), ppl_eps035=round(r35["ppl"], 3),
            vs_mkn2=b_m2, vs_mkn3=b_m3,
        ))
    return dict(name=name, epochs=ep_res)


def main():
    print("=" * 125)
    print("EXP 46b: STRICT NEURON-LOCAL 32-CELL 5-COMP HH + DISYNAPTIC GABA CORE vs MKN-2 (35.30) ON FAIR 80k -> Val 10k")
    print("  ZERO backprop | ZERO s_sum in training | ZERO RMSProp | ZERO softmax | ZERO Pool-1 table | STRICT Dale >= 0")
    print("=" * 125, flush=True)
    sp = load_fair_splits()
    tr_ids, va_ids, va_sid, vocab, w2i, eos_id = (
        sp["train_ids"], sp["val_ids"], sp["val_story_ids"], sp["vocab"], sp["w2i"], sp["eos_id"]
    )

    mkn2 = ModifiedKneserNeyLM(256, eos_id, order=2); mkn2.fit(tr_ids)
    mkn3 = ModifiedKneserNeyLM(256, eos_id, order=3); mkn3.fit(tr_ids)
    r_m2 = evaluate_predictions(mkn2.score_split(va_ids, False), va_ids, va_sid, vocab, w2i)
    r_m3 = evaluate_predictions(mkn3.score_split(va_ids, False), va_ids, va_sid, vocab, w2i)
    print(f"  Baselines: MKN-2={r_m2['ppl']:.2f} (T1={r_m2['top1']:.2f}%) | MKN-3={r_m3['ppl']:.2f} (T1={r_m3['top1']:.2f}%)", flush=True)

    res = []
    res.append(run_cfg(
        "C0_gaba: Fast Bigram + Disynaptic GABA (W0 + W_inh + I_exc)",
        tr_ids, va_ids, va_sid, vocab, w2i, r_m2, r_m3,
        n_cells=32, s_scale=360.0, epochs=3, use_nmda=False, use_can=False, use_ff_gaba=True,
    ))
    res.append(run_cfg(
        "C2_gaba: Fast + Disynaptic GABA + Gentle NMDA + I_CAN (3ep)",
        tr_ids, va_ids, va_sid, vocab, w2i, r_m2, r_m3,
        n_cells=32, s_scale=360.0, epochs=3, use_nmda=True, use_can=True, use_ff_gaba=True,
        gsd1=0.03, eta_w1=0.004, eta_w3=0.016,
    ))

    out_path = "results/exp46b_strict_core_gaba_mkn2.json"
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
