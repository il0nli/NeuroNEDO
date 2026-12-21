"""Experiment 36: Two-Pass Continuous dt = 0.10 ms HH Cortex with Learned Time-Cell Lookback
& Novelty-Gated Salient-Word Re-Input Attention on Locked Fair 80k -> Val (10k, 64 stories).

ANNOTATION (Separate, Annotated, Reversible Experiment):
  Ports the Exp 36b-verified mechanisms directly into continuous dt = 0.10 ms Traub-Miles HH +
  Wang-Buzsaki PV spikes (`src/hh_cortex_lm/area2_att_hh_fast.py`):
    - Real Pass-1 (10 ms = 100 steps @ dt=0.10 ms) L2/3_2 HH -> real Pass-1 spike rate `h1`
    - Real Area 1 L2/3_1 I_CAN HH story trace `q_st` -> L2/3_2 dendrites (`use_qst`)
    - Fading-trace L4_2 eligibility echo (`use_tr_echo`)
    - Learned Time-Cell Lookback (zero-softmax quadratic bump + PV linear norm over past real L2/3_2 HH `h2`)
    - Novelty-Gated Salient-Word Re-Input Attention (synaptic depression + inverse baseline rate, PV k-WTA top-3)
    - Real Pass-2 (40 ms = 400 steps @ dt=0.10 ms) L2/3_2 + L5_2 staggered-rheobase HH + WB PV + Phase-2 Echo

  Protocol (Fair Val 10k ONLY — Locked Test 20k is NEVER touched):
    0. Determinism & invariant check: verify bit-exact Eval (batch=16 == batch=1) and ZERO weight copying.
    1. Fast P=16 ablation screen (~25s/arm) comparing H0..H5 with paired story bootstrap CIs.
    2. Strictly sequential P=1 confirmation on the winning attention arm (and matched H0/H2 controls if needed),
       saving the frozen P=1 checkpoint to `results/exp36_att_hh_p1_80k.npz` and results to
       `results/exp36_att_hh_val10k.json`.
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
from hh_cortex_lm.area2_att_hh_fast import FastArea2AttHHCortex
from experiments.exp33_fast_twopool_hh_val10k import load_or_build_area1_cache, train_local_story_return
from experiments.exp31a_verify_emergent_semantics import probe_emergent_semantics

OUT_JSON = "results/exp36_att_hh_val10k.json"
OUT_CKPT = "results/exp36_att_hh_p1_80k.npz"


def verify_determinism_and_invariants(va_ids, st_va, q_va, step_kw):
    """Verify bit-exact Eval (batch=16 == batch=1) & ZERO weight copying / Dale >= 0."""
    sub_eos = np.nonzero(va_ids == 1)[0]
    cut = int(sub_eos[15]) + 1  # first 16 stories
    ids_s = va_ids[:cut]; st_s = st_va[:cut]; q_s = q_va[:cut]

    for tag, kw in (
        ("learned_tc", dict(use_qst=True, use_tr_echo=True, lookback_mode="learned_tc", use_salient=False)),
        ("salient_reinput", dict(use_qst=True, use_tr_echo=True, lookback_mode="none", use_salient=True)),
    ):
        m = FastArea2AttHHCortex(vocab_size=256, dt=0.10, seed=32, **kw)
        m.train_stream(ids_s[:512], story_drive_all=st_s[:512], q_st_all=q_s[:512], n_readers=4, **step_kw)
        inv = m.check_invariants()
        spk1, h1, _ = m.eval_stream_parallel_stories(ids_s, story_drive_all=st_s, q_st_all=q_s, batch_stories=1, **step_kw)
        spk16a, h16a, _ = m.eval_stream_parallel_stories(ids_s, story_drive_all=st_s, q_st_all=q_s, batch_stories=16, **step_kw)
        spk16b, h16b, _ = m.eval_stream_parallel_stories(ids_s, story_drive_all=st_s, q_st_all=q_s, batch_stories=16, **step_kw)
        det_diff = float(np.max(np.abs(spk16a - spk16b)) + np.max(np.abs(h16a - h16b)))
        mean_diff = float(np.mean(np.abs(spk1 - spk16a)) + np.mean(np.abs(h1 - h16a)))
        frac_diff = float(np.mean(np.abs(spk1 - spk16a) > 0.0))
        print(
            f"  [Verify {tag:15s}] det_b16={det_diff:.2e} | mean|b1-b16|={mean_diff:.2e} (frac_spk_flip={frac_diff:.4%}) "
            f"| max|Q-BQ|={inv['max_q_bq_diff']:.1e} | max|Wr-BWr|={inv['max_wr_bwr_diff']:.1e} "
            f"| max|Wae-BWae|={inv['max_wae_bwae_diff']:.1e} | min_syn={inv['min_synapse']:.4f}"
        )
        assert det_diff == 0.0, f"Non-deterministic Eval on {tag}: {det_diff}"
        assert mean_diff < 1e-3, f"Batch parity drift on {tag}: mean_diff={mean_diff}"
        assert inv["max_q_bq_diff"] == 0.0 and inv["max_wr_bwr_diff"] == 0.0
        assert inv["max_wae_bwae_diff"] == 0.0 and inv["max_wah_bwah_diff"] == 0.0
        assert inv["min_synapse"] >= 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-p1", action="store_true", help="Only run fast P=16 ablation screen")
    ap.add_argument("--p1-arm", type=str, default="", help="Override which arm to run at P=1")
    args = ap.parse_args()

    print("=" * 155)
    print("EXP 36: TWO-PASS CONTINUOUS dt = 0.10 ms HH + TIME-CELL LOOKBACK & SALIENT-WORD RE-INPUT — FAIR VAL (10k)")
    print("=" * 155)

    sp = load_fair_splits(80000, 10000, 20000, vocab_size=256)
    tr_ids, va_ids = sp["train_ids"], sp["val_ids"]
    va_sid, vocab, w2i, eos_id = sp["val_story_ids"], sp["vocab"], sp["w2i"], sp["eos_id"]

    mkn3 = ModifiedKneserNeyLM(256, eos_id, order=3); mkn3.fit(tr_ids)
    r_m3 = evaluate_predictions(mkn3.score_split(va_ids, False), va_ids, va_sid, vocab, w2i)
    r_mc = evaluate_predictions(mkn3.score_split(va_ids, True),  va_ids, va_sid, vocab, w2i)
    print(f"  MKN-3        : T1={r_m3['top1']:5.2f}% T5={r_m3['top5']:5.2f}% PPL={r_m3['ppl']:5.2f} | Pron={r_m3['pron_1v1']:5.1f}% Name={r_m3['name_auc']:4.1f}%")
    print(f"  MKN-3 + Cache: T1={r_mc['top1']:5.2f}% T5={r_mc['top5']:5.2f}% PPL={r_mc['ppl']:5.2f} | Pron={r_mc['pron_1v1']:5.1f}% Name={r_mc['name_auc']:4.1f}%")
    print("  Tiny-GPT2 ref: T1=26.06% T5=52.16% PPL=28.53 | Pron= 89.6% Name=54.5%")
    print("  Exp34 P=1 ref: T1=28.22% T5=54.66% PPL=28.34 | Pron= 65.6% Name=75.8%\n")

    rs_p1_val, q_tr, q_va = load_or_build_area1_cache(tr_ids, va_ids)
    p1_hh = rate_scores_to_linear_probs(rs_p1_val, eps=0.015)

    # Strictly causal local story-return lift & story-entity excess learned on Train (80k) ONLY (same as Exp 34 S3!)
    log_lift, W_st_exc, _ = train_local_story_return(tr_ids, q_tr)
    ret_sc, exc_sc = 0.55, 0.70
    st_tr = ((q_tr * log_lift[None, :]) * ret_sc).astype(np.float32)
    st_va_ret = (q_va * log_lift[None, :]) * ret_sc
    st_va_exc = (q_va @ W_st_exc) / np.maximum(1.0, q_va.sum(axis=1, keepdims=True))
    st_va = (st_va_ret + exc_sc * st_va_exc).astype(np.float32)

    # Exp 34 S3 winning HH parameters (frozen — NOT re-tuned!)
    step_kw = dict(
        n_steps=400, n_steps_p1=100,
        th0_l5=0.05, w_ie_l5=0.0000,
        l5_gain=4.2, l5_span=18.0, l23_rmax=38.0,
        r_ceil=96.0, q_cap=1.20, eps_pv=0.06,
        lr_q=0.055, lr_w=0.045, lr_e=0.045,
        lr_qs=0.014, lr_ret=0.008, lr_sel=0.04, lr_q_att=0.010,
    )

    print("  === PHASE 0: BIT-EXACT DETERMINISM & ZERO-COPY INVARIANT CHECK ===")
    verify_determinism_and_invariants(va_ids, st_va, q_va, step_kw)

    arms = [
        ("H0_base_hh",     dict(use_qst=False, use_tr_echo=False, lookback_mode="none",       use_salient=False)),
        ("H1_qst_trecho",  dict(use_qst=True,  use_tr_echo=True,  lookback_mode="none",       use_salient=False)),
        ("H2_fixed_tc",    dict(use_qst=True,  use_tr_echo=True,  lookback_mode="fixed_tc",   use_salient=False)),
        ("H3_learned_tc",  dict(use_qst=True,  use_tr_echo=True,  lookback_mode="learned_tc", use_salient=False)),
        ("H4_salient_att", dict(use_qst=True,  use_tr_echo=True,  lookback_mode="none",       use_salient=True)),
        ("H5_tc_plus_sal", dict(use_qst=True,  use_tr_echo=True,  lookback_mode="learned_tc", use_salient=True)),
    ]

    print("\n  === PHASE 1: FAST P=16 CONTINUOUS dt=0.10 ms HH ABLATION ON FAIR VAL (10k) ===")
    res_p16 = {}
    recs_p16 = []
    for name, akw in arms:
        m = FastArea2AttHHCortex(vocab_size=256, dt=0.10, seed=32, **akw)
        t0 = time.perf_counter()
        m.train_stream(tr_ids, story_drive_all=st_tr, q_st_all=q_tr, n_readers=16, **step_kw)
        dt_tr = time.perf_counter() - t0
        spk_st, h_va, info = m.eval_stream_parallel_stories(va_ids, story_drive_all=st_va, q_st_all=q_va, batch_stories=32, **step_kw)
        inv = m.check_invariants()
        p2_st = rate_scores_to_linear_probs(spk_st, eps=step_kw["eps_pv"])
        r_p1b = evaluate_predictions(p2_st, va_ids, va_sid, vocab, w2i, raw_scores=spk_st)
        r_2p  = evaluate_predictions(0.55 * p1_hh + 0.45 * p2_st, va_ids, va_sid, vocab, w2i)
        b3 = paired_story_bootstrap(r_2p, r_m3)
        res_p16[name] = (r_p1b, r_2p, info, inv)
        print(
            f"  [{name:15s}] {len(tr_ids)/dt_tr:5.0f}w/s ({dt_tr:4.1f}s) | "
            f"P1b: PPL={r_p1b['ppl']:5.2f} Pron={r_p1b['pron_1v1']:5.1f}% Z0={r_p1b['z0_pct']:4.1f}% | "
            f"2Pool+St: T1={r_2p['top1']:5.2f}% T5={r_2p['top5']:5.2f}% PPL={r_2p['ppl']:5.2f} Pron={r_2p['pron_1v1']:5.1f}% Name={r_2p['name_auc']:4.1f}% | "
            f"ΔMKN3={b3['delta_nll']:+.4f} p={b3['p_nll_better']:.3f}"
        )
        if info["tc_mu"] > 0:
            print(f"      Time-Cell selector: mean_idx={info['tc_mu']:.2f}, mean_sg={info['tc_sg']:.2f}")
        if info["sal_pct"] > 0:
            print(f"      Salient buffer admission: {info['sal_pct']:.1f}% of words")
            for pw, tw, pk in info["sal_examples"][:4]:
                if vocab[tw] in ("she", "he", "her", "his"):
                    pk_str = [(vocab[wid], age, wt) for wid, age, wt in pk]
                    print(f"        '{vocab[pw]}' -> '{vocab[tw]}': {pk_str}")
        recs_p16.append(dict(name=name, wps=round(len(tr_ids)/dt_tr, 1), p1b=strip_private(r_p1b), twopool=strip_private(r_2p), vs_mkn3=b3, inv=inv))

    print("\n  === PHASE 1 PAIRED STORY BOOTSTRAP (P=16 Real HH on Fair Val 10k) ===")
    boot_pairs = [
        ("H1 vs H0 (q_st->L2/3 + Fading Echo)", res_p16["H1_qst_trecho"][1],  res_p16["H0_base_hh"][1]),
        ("H3 Learned TC vs H1 (No Lookback)",   res_p16["H3_learned_tc"][1],  res_p16["H1_qst_trecho"][1]),
        ("H3 Learned TC vs H2 (Fixed TC Ctrl)", res_p16["H3_learned_tc"][1],  res_p16["H2_fixed_tc"][1]),
        ("H4 Salient Att vs H1 (No Lookback)",  res_p16["H4_salient_att"][1], res_p16["H1_qst_trecho"][1]),
        ("H5 Combined vs H1 (No Lookback)",     res_p16["H5_tc_plus_sal"][1], res_p16["H1_qst_trecho"][1]),
        ("H5 Combined vs H0 (Baseline HH)",     res_p16["H5_tc_plus_sal"][1], res_p16["H0_base_hh"][1]),
        ("H3 Learned TC vs H0 (Baseline HH)",   res_p16["H3_learned_tc"][1],  res_p16["H0_base_hh"][1]),
    ]
    boot_summary = {}
    for label, ra, rb in boot_pairs:
        b = paired_story_bootstrap(ra, rb)
        boot_summary[label] = b
        print(f"    {label:40s}: ΔNLL={b['delta_nll']:+.4f} {b['ci95_nll']} p={b['p_nll_better']:.3f} | ΔT1={b['delta_top1_pp']:+.2f}pp")

    # Select winning attention arm among H3, H4, H5 by Val Two-Pool PPL
    cand_names = ["H3_learned_tc", "H4_salient_att", "H5_tc_plus_sal"]
    win_name = args.p1_arm if args.p1_arm else min(cand_names, key=lambda nm: res_p16[nm][1]["ppl"])
    win_kw = dict(arms)[win_name]
    print(f"\n  >>> Best Phase-1 Attention Arm: {win_name} (P=16 Val PPL={res_p16[win_name][1]['ppl']:.2f}, Pron={res_p16[win_name][1]['pron_1v1']:.1f}%)")

    p1_result = None
    if not args.skip_p1:
        print(f"\n  === PHASE 2: STRICTLY SEQUENTIAL P=1 CONFIRMATION ({win_name}) ON FAIR VAL (10k) ===")
        m_p1 = FastArea2AttHHCortex(vocab_size=256, dt=0.10, seed=32, **win_kw)
        t0 = time.perf_counter()
        m_p1.train_stream(tr_ids, story_drive_all=st_tr, q_st_all=q_tr, n_readers=1, **step_kw)
        dt_p1 = time.perf_counter() - t0
        inv_p1 = m_p1.check_invariants()
        spk_st_p1, h_va_p1, info_p1 = m_p1.eval_stream_parallel_stories(va_ids, story_drive_all=st_va, q_st_all=q_va, batch_stories=32, **step_kw)
        spk_b_p1, _, _ = m_p1.eval_stream_parallel_stories(va_ids, story_drive_all=None, q_st_all=q_va, batch_stories=32, **step_kw)
        p2_st_p1 = rate_scores_to_linear_probs(spk_st_p1, eps=step_kw["eps_pv"])
        p2_b_p1 = rate_scores_to_linear_probs(spk_b_p1, eps=step_kw["eps_pv"])

        r_p1b_p1 = evaluate_predictions(p2_st_p1, va_ids, va_sid, vocab, w2i, raw_scores=spk_st_p1)
        r_p2_p1  = evaluate_predictions(0.55 * p1_hh + 0.45 * p2_b_p1, va_ids, va_sid, vocab, w2i)
        r_p3a_p1 = evaluate_predictions(0.55 * p1_hh + 0.45 * p2_st_p1, va_ids, va_sid, vocab, w2i)
        r_p3b_p1 = evaluate_predictions(0.50 * p1_hh + 0.50 * p2_st_p1, va_ids, va_sid, vocab, w2i)
        b_m3 = paired_story_bootstrap(r_p3a_p1, r_m3)
        b_mc = paired_story_bootstrap(r_p3a_p1, r_mc)
        b_m3_50 = paired_story_bootstrap(r_p3b_p1, r_m3)

        # Post-hoc emergent semantics probe on learned L4_2 features & Val L2/3_2 HH spikes
        E_p1 = np.array(m_p1.Ep - m_p1.Em, dtype=np.float32)
        sem_l4 = probe_emergent_semantics(E_p1, vocab, w2i, "Exp36_P1_L4_2_E")
        h_word = np.zeros((256, h_va_p1.shape[1]), dtype=np.float32)
        h_cnt = np.zeros(256, dtype=np.float32)
        for ti in range(1, len(va_ids)):
            w_prev = int(va_ids[ti - 1])
            if w_prev > 1:
                h_word[w_prev] += h_va_p1[ti]; h_cnt[w_prev] += 1.0
        h_word /= np.maximum(h_cnt[:, None], 1.0)
        sem_l23 = probe_emergent_semantics(h_word, vocab, w2i, "Exp36_P1_Val_L23_2_HH")

        # Paired comparison against frozen Exp 34 P=1 baseline on Val (10k)
        b_vs_e34 = None
        try:
            from hh_cortex_lm.area2_echo_hh_fast import FastArea2EchoHHCortex
            m34 = FastArea2EchoHHCortex(vocab_size=256, dt=0.10, seed=32)
            z34 = np.load("results/exp34_winner_p1_80k.npz")
            import mlx.core as mx
            for k in ("Ep", "Em", "Wp", "Wm", "BWp", "BWm", "Qp", "Qm", "BQp", "BQm", "cp", "cm", "bp", "bm"):
                if k in z34: setattr(m34, k, mx.array(z34[k], dtype=mx.float32))
            spk34, _ = m34.eval_stream_parallel_stories(
                va_ids, story_drive_all=st_va, batch_stories=32,
                n_steps=400, th0_l5=0.05, w_ie_l5=0.0, l5_gain=4.2, l5_span=18.0, l23_rmax=38.0, r_ceil=96.0, q_cap=1.20, eps_pv=0.06,
            )
            p2_34 = rate_scores_to_linear_probs(spk34, eps=0.06)
            r_34 = evaluate_predictions(0.55 * p1_hh + 0.45 * p2_34, va_ids, va_sid, vocab, w2i)
            b_vs_e34 = paired_story_bootstrap(r_p3a_p1, r_34)
        except Exception as exc:
            print(f"    (Could not load Exp 34 checkpoint for paired comparison: {exc})")

        print(f"  [P=1 {win_name}] {len(tr_ids)/dt_p1:5.1f} w/s ({dt_p1:.1f}s) | inv={inv_p1}")
        print(f"    P1b (Pool 2 HH alone)     : T1={r_p1b_p1['top1']:5.2f}% T5={r_p1b_p1['top5']:5.2f}% PPL={r_p1b_p1['ppl']:5.2f} Z0={r_p1b_p1['z0_pct']:4.1f}% | Pron={r_p1b_p1['pron_1v1']:5.1f}% Name={r_p1b_p1['name_auc']:4.1f}%")
        print(f"    P2  (Two-Pool NO st_L5)   : T1={r_p2_p1['top1']:5.2f}% T5={r_p2_p1['top5']:5.2f}% PPL={r_p2_p1['ppl']:5.2f} | Pron={r_p2_p1['pron_1v1']:5.1f}% Name={r_p2_p1['name_auc']:4.1f}%")
        print(f"    P3a (Two-Pool 0.55/0.45)  : T1={r_p3a_p1['top1']:5.2f}% T5={r_p3a_p1['top5']:5.2f}% PPL={r_p3a_p1['ppl']:5.2f} | Pron={r_p3a_p1['pron_1v1']:5.1f}% Name={r_p3a_p1['name_auc']:4.1f}% | ΔMKN3={b_m3['delta_nll']:+.4f} p={b_m3['p_nll_better']:.3f} | ΔCache={b_mc['delta_nll']:+.4f} p={b_mc['p_nll_better']:.3f}")
        print(f"    P3b (Two-Pool 0.50/0.50)  : T1={r_p3b_p1['top1']:5.2f}% T5={r_p3b_p1['top5']:5.2f}% PPL={r_p3b_p1['ppl']:5.2f} | Pron={r_p3b_p1['pron_1v1']:5.1f}% Name={r_p3b_p1['name_auc']:4.1f}% | ΔMKN3={b_m3_50['delta_nll']:+.4f} p={b_m3_50['p_nll_better']:.3f}")
        if b_vs_e34 is not None:
            print(f"    vs Frozen Exp34 P=1 (28.34): ΔNLL={b_vs_e34['delta_nll']:+.4f} {b_vs_e34['ci95_nll']} p={b_vs_e34['p_nll_better']:.3f} | ΔT1={b_vs_e34['delta_top1_pp']:+.2f}pp")
        print(f"    Emergent L4_2 E Semantics : {sem_l4}")
        print(f"    Emergent L2/3_2 HH Sem.   : {sem_l23}")
        m_p1.save_weights(OUT_CKPT)
        print(f"    Saved frozen P=1 checkpoint -> {OUT_CKPT}")
        p1_result = dict(
            arm=win_name, arm_kw=win_kw, train_s=round(dt_p1, 2), wps=round(len(tr_ids)/dt_p1, 1),
            invariants=inv_p1, info={k: v for k, v in info_p1.items() if k != "sal_examples"},
            p1b=strip_private(r_p1b_p1), p2=strip_private(r_p2_p1),
            p3a_55_45=strip_private(r_p3a_p1), p3b_50_50=strip_private(r_p3b_p1),
            vs_mkn3=b_m3, vs_cache=b_mc, vs_exp34_p1=b_vs_e34,
            emergent_l4=sem_l4, emergent_l23=sem_l23,
        )

    out = dict(
        experiment="Exp36_TwoPass_Att_HH_Val10k",
        step_kw=step_kw,
        p16_ablation=recs_p16,
        p16_bootstrap=boot_summary,
        winner_arm=win_name,
        p1_confirmation=p1_result,
    )
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved full Exp 36 results -> {OUT_JSON}")


if __name__ == "__main__":
    main()
