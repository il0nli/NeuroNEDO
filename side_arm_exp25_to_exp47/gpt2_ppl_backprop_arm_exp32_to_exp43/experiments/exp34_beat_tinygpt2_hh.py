"""Experiment 34: Closing the Final 0.72 PPL Gap to Beat Tiny-GPT2 (28.53) on Fair 80k -> Val 10k
with Pure Continuous dt = 0.10 ms Two-Pool Double Triple-Layer HH Spikes!

ANNOTATION (Separate, Annotated, Reversible Experiment):
  Builds directly on Exp 33 (29.25 PPL @ P=1, beating MKN-3 31.12 at p=1.000!) using cached real
  Area 1 Diverse-L5 HH + L2/3_1 I_CAN story spikes (`results/exp33_area1_cache_80k_10k.npz`).
  Targets the exact remaining bottleneck in Exp 33 (`P1b = 40.43, Z0 = 18.5%` vs theory `31.55`):
    1. Hot-sentinel L5_2 cell (`th0_l5 = 0.05` / `0.00`) + 40 ms gamma-burst window (`n_steps = 400`)
       + gentler WB PV (`w_ie_l5 = 0.0008..0.0012`) to slash silent targets Z0% from 18.5% -> ~8-10%!
    2. Stronger causal L2/3_1 story-return + story-entity excess drive onto L5_2 during BOTH Train & Val!
    3. Full P = 1 STRICTLY SEQUENTIAL single-reader confirmation of the top Val winner (ZERO parallel
       reader idealization!), plus Shuffled Area 2 control & optional `--eval-locked-test` (ONLY after
       freezing on Val 10k!).

ZERO hippocampus, ZERO softmax, ZERO backprop, ZERO weight copying (max|Q-BQ|=0.0), 100% Dale >= 0!
"""
import argparse
import json
import time
import numpy as np
import mlx.core as mx

from hh_cortex_lm.benchmark import (
    load_fair_splits,
    ModifiedKneserNeyLM,
    evaluate_predictions,
    rate_scores_to_linear_probs,
    paired_story_bootstrap,
    strip_private,
)
from hh_cortex_lm.area2_echo_hh_fast import FastArea2EchoHHCortex, H_L23
from experiments.exp33_fast_twopool_hh_val10k import load_or_build_area1_cache, train_local_story_return

OUT_JSON = "results/exp34_beat_tinygpt2_val10k.json"
OUT_CKPT = "results/exp34_winner_p1_80k.npz"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-screen", action="store_true", help="Skip P=16 screen and run P=1 directly")
    args = ap.parse_args()

    sp = load_fair_splits(80000, 10000, 20000, vocab_size=256)
    tr_ids, va_ids = sp["train_ids"], sp["val_ids"]
    va_sid, vocab, w2i, eos_id = sp["val_story_ids"], sp["vocab"], sp["w2i"], sp["eos_id"]

    print("=" * 158)
    print("EXP 34: CLOSING THE 0.72 PPL GAP TO BEAT TINY-GPT2 (28.53) WITH PURE CONTINUOUS dt=0.10 ms HH SPIKES (FAIR 80k -> VAL 10k)")
    print("=" * 158)
    mkn2 = ModifiedKneserNeyLM(256, eos_id, order=2); mkn2.fit(tr_ids)
    mkn3 = ModifiedKneserNeyLM(256, eos_id, order=3); mkn3.fit(tr_ids)
    r_m2 = evaluate_predictions(mkn2.score_split(va_ids, False), va_ids, va_sid, vocab, w2i)
    r_m3 = evaluate_predictions(mkn3.score_split(va_ids, False), va_ids, va_sid, vocab, w2i)
    r_mc = evaluate_predictions(mkn3.score_split(va_ids, True),  va_ids, va_sid, vocab, w2i)
    print(f"  MKN-3        : T1={r_m3['top1']:5.2f}% T5={r_m3['top5']:5.2f}% PPL={r_m3['ppl']:5.2f} | Pron={r_m3['pron_1v1']:5.1f}% Name={r_m3['name_auc']:4.1f}%")
    print(f"  MKN-3 + Cache: T1={r_mc['top1']:5.2f}% T5={r_mc['top5']:5.2f}% PPL={r_mc['ppl']:5.2f} | Pron={r_mc['pron_1v1']:5.1f}% Name={r_mc['name_auc']:4.1f}%")
    print("  Tiny-GPT2 ref: T1=26.06% T5=52.16% PPL=28.53 | Pron= 89.6% Name=54.5% (TARGET TO BEAT!)\n")

    rs_p1_val, q_tr, q_va = load_or_build_area1_cache(tr_ids, va_ids)
    p1_hh = rate_scores_to_linear_probs(rs_p1_val, eps=0.015)
    r_p0 = evaluate_predictions(p1_hh, va_ids, va_sid, vocab, w2i, raw_scores=rs_p1_val)
    print(f"  [P0: Area 1 Diverse-L5 HH ONLY        ] T1={r_p0['top1']:5.2f}% T5={r_p0['top5']:5.2f}% PPL={r_p0['ppl']:5.2f} Z0={r_p0['z0_pct']:5.2f}% | Pron={r_p0['pron_1v1']:5.1f}% Name={r_p0['name_auc']:4.1f}%\n")

    # Strictly causal local story-return lift & story-entity excess learned on Train (80k) ONLY!
    log_lift, W_st_exc, _ = train_local_story_return(tr_ids, q_tr)

    def make_st_drives(ret_sc: float, exc_sc: float):
        st_tr = ((q_tr * log_lift[None, :]) * ret_sc).astype(np.float32)
        st_va_ret = (q_va * log_lift[None, :]) * ret_sc
        st_va_exc = (q_va @ W_st_exc) / np.maximum(1.0, q_va.sum(axis=1, keepdims=True))
        st_va = (st_va_ret + exc_sc * st_va_exc).astype(np.float32)
        return st_tr, st_va

    # Fast P=16 screen (~14s/config!) over L5_2 silent-target rescue & story-return strength
    screen_cfgs = [
        ("S1: 40ms th0=.05 wie=.0010 ret=.45", dict(n_steps=400, th0_l5=0.05, w_ie_l5=0.0010, l5_gain=4.5, l5_span=15.0, l23_rmax=38.0, r_ceil=92.0, q_cap=1.10, eps_pv=0.06, lr_q=0.055, lr_w=0.045, lr_e=0.045, ret_sc=0.45, exc_sc=0.60)),
        ("S2: 40ms th0=.00 wie=.0006 ret=.55", dict(n_steps=400, th0_l5=0.00, w_ie_l5=0.0006, l5_gain=4.5, l5_span=16.0, l23_rmax=38.0, r_ceil=96.0, q_cap=1.20, eps_pv=0.06, lr_q=0.055, lr_w=0.045, lr_e=0.045, ret_sc=0.55, exc_sc=0.70)),
        ("S3: 40ms th0=.05 wie=.0000 ret=.55", dict(n_steps=400, th0_l5=0.05, w_ie_l5=0.0000, l5_gain=4.2, l5_span=18.0, l23_rmax=38.0, r_ceil=96.0, q_cap=1.20, eps_pv=0.06, lr_q=0.055, lr_w=0.045, lr_e=0.045, ret_sc=0.55, exc_sc=0.70)),
        ("S4: 25ms th0=.00 wie=.0008 ret=.55", dict(n_steps=250, th0_l5=0.00, w_ie_l5=0.0008, l5_gain=4.8, l5_span=15.0, l23_rmax=24.0, r_ceil=60.0, q_cap=1.20, eps_pv=0.05, lr_q=0.060, lr_w=0.050, lr_e=0.050, ret_sc=0.55, exc_sc=0.70)),
        ("S5: 40ms th0=-.05 wie=.0008 ret=.65", dict(n_steps=400, th0_l5=-0.05, w_ie_l5=0.0008, l5_gain=4.6, l5_span=17.0, l23_rmax=38.0, r_ceil=96.0, q_cap=1.25, eps_pv=0.05, lr_q=0.060, lr_w=0.050, lr_e=0.050, ret_sc=0.65, exc_sc=0.80)),
    ]

    best_cfg = None; best_tag = ""; best_ppl = 999.0
    screen_recs = []

    if not args.skip_screen:
        print("  === PHASE 1: FAST P=16 SCREEN ON FAIR VAL (10k) ===")
        for tag, cfg in screen_cfgs:
            ret_sc, exc_sc = cfg["ret_sc"], cfg["exc_sc"]
            step_kw = {k: v for k, v in cfg.items() if k not in ("ret_sc", "exc_sc")}
            st_tr, st_va = make_st_drives(ret_sc, exc_sc)
            m = FastArea2EchoHHCortex(vocab_size=256, dt=0.10, seed=32)
            t0 = time.perf_counter()
            m.train_stream(tr_ids, story_drive_all=st_tr, n_readers=16, **step_kw)
            dt_tr = time.perf_counter() - t0
            spk_st, _ = m.eval_stream_parallel_stories(va_ids, story_drive_all=st_va, batch_stories=32, **step_kw)
            p2_st = rate_scores_to_linear_probs(spk_st, eps=step_kw["eps_pv"])
            r_p1b = evaluate_predictions(p2_st, va_ids, va_sid, vocab, w2i, raw_scores=spk_st)
            r_2p = evaluate_predictions(0.50 * p1_hh + 0.50 * p2_st, va_ids, va_sid, vocab, w2i)
            b3 = paired_story_bootstrap(r_2p, r_m3)
            print(
                f"  [{tag:36s}] {len(tr_ids)/dt_tr:5.0f}w/s ({dt_tr:4.1f}s) | P1b={r_p1b['ppl']:5.2f} (T1={r_p1b['top1']:5.2f}% Z0={r_p1b['z0_pct']:4.1f}%) | "
                f"2Pool+St: T1={r_2p['top1']:5.2f}% T5={r_2p['top5']:5.2f}% PPL={r_2p['ppl']:5.2f} Pron={r_2p['pron_1v1']:4.1f}% Name={r_2p['name_auc']:4.1f}% | ΔMKN3={b3['delta_nll']:+.4f} p={b3['p_nll_better']:.3f}"
            )
            screen_recs.append(dict(tag=tag, cfg=cfg, p1b=strip_private(r_p1b), twopool=strip_private(r_2p), vs_mkn3=b3))
            if r_2p["ppl"] < best_ppl:
                best_ppl = r_2p["ppl"]; best_cfg = cfg; best_tag = tag
    else:
        best_tag, best_cfg = screen_cfgs[1]

    # PHASE 2: STRICTLY SEQUENTIAL P=1 SINGLE-READER CONFIRMATION OF WINNER (ZERO parallel idealization!)
    print(f"\n  === PHASE 2: STRICTLY SEQUENTIAL P=1 SINGLE-READER CONFIRMATION ({best_tag}) ===")
    ret_sc, exc_sc = best_cfg["ret_sc"], best_cfg["exc_sc"]
    p1_kw = {k: v for k, v in best_cfg.items() if k not in ("ret_sc", "exc_sc")}
    # Sequential P=1 uses gentler per-word lr (0.025 vs 0.055 for P=16!)
    p1_kw["lr_q"] = 0.025; p1_kw["lr_w"] = 0.022; p1_kw["lr_e"] = 0.022
    st_tr, st_va = make_st_drives(ret_sc, exc_sc)

    m_seq = FastArea2EchoHHCortex(vocab_size=256, dt=0.10, seed=32)
    t0 = time.perf_counter()
    m_seq.train_stream(tr_ids, story_drive_all=st_tr, n_readers=1, **p1_kw)
    dt_seq = time.perf_counter() - t0
    dq = float(mx.max(mx.abs(m_seq.Qp - m_seq.BQp))) + float(mx.max(mx.abs(m_seq.Qm - m_seq.BQm)))
    mn = min(float(mx.min(x)) for x in (m_seq.Ep, m_seq.Em, m_seq.Wp, m_seq.Wm, m_seq.BWp, m_seq.BWm, m_seq.Qp, m_seq.Qm, m_seq.BQp, m_seq.BQm))
    print(f"  P=1 Sequential trained in {dt_seq:.1f}s ({len(tr_ids)/dt_seq:.0f} w/s) | Zero-copy max|Q-BQ|={dq:.1e} | Dale minW={mn:.4f}")
    assert dq == 0.0 and mn >= 0.0

    # Save frozen P=1 checkpoint!
    np.savez_compressed(
        OUT_CKPT,
        Ep=np.array(m_seq.Ep), Em=np.array(m_seq.Em),
        Wp=np.array(m_seq.Wp), Wm=np.array(m_seq.Wm),
        BWp=np.array(m_seq.BWp), BWm=np.array(m_seq.BWm),
        Qp=np.array(m_seq.Qp), Qm=np.array(m_seq.Qm),
        BQp=np.array(m_seq.BQp), BQm=np.array(m_seq.BQm),
        cp=np.array(m_seq.cp), cm=np.array(m_seq.cm),
        bp=np.array(m_seq.bp), bm=np.array(m_seq.bm),
        log_lift=log_lift, W_st_exc=W_st_exc,
    )

    spk_base, _ = m_seq.eval_stream_parallel_stories(va_ids, story_drive_all=None, batch_stories=32, **p1_kw)
    spk_st, _   = m_seq.eval_stream_parallel_stories(va_ids, story_drive_all=st_va, batch_stories=32, **p1_kw)

    # Shuffled control
    perm = mx.array(np.random.default_rng(999).permutation(H_L23))
    qp0, qm0 = m_seq.Qp, m_seq.Qm
    m_seq.Qp = qp0[:, perm]; m_seq.Qm = qm0[:, perm]; mx.eval(m_seq.Qp, m_seq.Qm)
    spk_shuf, _ = m_seq.eval_stream_parallel_stories(va_ids, story_drive_all=None, batch_stories=32, **p1_kw)
    m_seq.Qp, m_seq.Qm = qp0, qm0; mx.eval(m_seq.Qp, m_seq.Qm)

    p2_b    = rate_scores_to_linear_probs(spk_base, eps=p1_kw["eps_pv"])
    p2_st   = rate_scores_to_linear_probs(spk_st,   eps=p1_kw["eps_pv"])
    p2_shuf = rate_scores_to_linear_probs(spk_shuf, eps=p1_kw["eps_pv"])

    p1_arms = []
    for tag, pr, raws in [
        ("P0: Area 1 Diverse-L5 HH ONLY",             p1_hh,                         rs_p1_val),
        ("P1: Area 2 Echo L5_2 HH ONLY (no story)",   p2_b,                          spk_base),
        ("P1b: Area 2 Echo L5_2 HH (+ L2/3_1 Story)", p2_st,                         spk_st),
        ("P2: Two-Pool HH (NO story, 0.55/0.45)",     0.55 * p1_hh + 0.45 * p2_b,    None),
        ("P3a: Two-Pool HH (+Story, 0.55/0.45)",      0.55 * p1_hh + 0.45 * p2_st,   None),
        ("P3b: Two-Pool HH (+Story, 0.50/0.50)",      0.50 * p1_hh + 0.50 * p2_st,   None),
        ("P3c: Two-Pool HH (+Story, 0.45/0.55)",      0.45 * p1_hh + 0.55 * p2_st,   None),
        ("P4: Shuffled Area 2 HH Control (0.55/45)",  0.55 * p1_hh + 0.45 * p2_shuf, None),
    ]:
        r = evaluate_predictions(pr, va_ids, va_sid, vocab, w2i, raw_scores=raws)
        b0 = paired_story_bootstrap(r, r_p0) if not tag.startswith("P0:") else None
        b3 = paired_story_bootstrap(r, r_m3)
        bc = paired_story_bootstrap(r, r_mc)
        z0_s = f"Z0={r['z0_pct']:4.1f}%" if raws is not None else "Z0= -- "
        s0 = f"ΔP0={b0['delta_nll']:+.4f} p={b0['p_nll_better']:.3f}" if b0 else "ANCHOR"
        print(
            f"  [{tag:42s}] T1={r['top1']:5.2f}% T5={r['top5']:5.2f}% PPL={r['ppl']:5.2f} {z0_s} | "
            f"Pron={r['pron_1v1']:5.1f}% Name={r['name_auc']:4.1f}% | {s0} | "
            f"ΔMKN3={b3['delta_nll']:+.4f} {b3['ci95_nll']} p={b3['p_nll_better']:.3f} | ΔCache={bc['delta_nll']:+.4f} p={bc['p_nll_better']:.3f}"
        )
        p1_arms.append(dict(tag=tag, metrics=strip_private(r), vs_p0=b0, vs_mkn3=b3, vs_cache=bc))

    with open(OUT_JSON, "w") as f:
        json.dump(dict(
            experiment="Exp34_Beat_TinyGPT2_HH_Val10k",
            baselines=dict(mkn2=strip_private(r_m2), mkn3=strip_private(r_m3), mkn3_cache=strip_private(r_mc)),
            screen_p16=screen_recs,
            best_screen_tag=best_tag,
            p1_sequential_cfg=dict(ret_sc=ret_sc, exc_sc=exc_sc, **p1_kw),
            p1_sequential_arms=p1_arms,
        ), f, indent=2)
    print(f"\nSaved {OUT_JSON} & {OUT_CKPT}")


if __name__ == "__main__":
    main()
