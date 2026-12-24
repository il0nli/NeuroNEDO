"""run43w: like run43p, plus plausible options for the hidden->input feedback (BWb/BWa). run43p: one test arm of "Exp 43 with plausible feedback".

What is happening, in plain words:
  We train hh-cortex's Exp 43 spiking language model (two-compartment HH cells, spiking readout) on 300k words
  of TinyStories, exactly as in their 300k proof run, but with ONE change to how error reaches the hidden cells.
  Then we score next-word prediction on their 20k-word validation split (HH pool only, no n-gram blend).
  Arms: exact copy (reference), random fixed feedback, random start + same local update, + sleep mirroring,
  + noisy unequal feedback rates, climbing-fibre style all-or-none teaching, frozen word features.
  We also log how well the feedback weights point the same way as the forward weights (cosine).
"""
import argparse
import json
import time
import numpy as np

from hh_cortex_lm.benchmark import evaluate_predictions, rate_scores_to_linear_probs, strip_private
from hh_cortex_lm.p43c_cortex import P43Cortex
from experiments.exp37_scale_v1024_prose import load_scaled_splits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n-train", type=int, default=300000)
    ap.add_argument("--n-val", type=int, default=20000)
    ap.add_argument("--readers", type=int, default=32)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--feat", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--vleak", type=float, default=350000.0)
    ap.add_argument("--lr-mult", type=float, default=1.0)
    ap.add_argument("--eps-pv", type=float, default=0.04)
    ap.add_argument("--fb-mode", default="exact", choices=["exact", "fa", "kp"])
    ap.add_argument("--fb-scale", type=float, default=0.0)
    ap.add_argument("--fb-rate-sd", type=float, default=0.0)
    ap.add_argument("--fb-noise", type=float, default=0.0)
    ap.add_argument("--sleep-every", type=int, default=0)
    ap.add_argument("--sleep-n", type=int, default=32)
    ap.add_argument("--sleep-sig", type=float, default=0.3)
    ap.add_argument("--sleep-eta", type=float, default=0.0)
    ap.add_argument("--sleep-lam", type=float, default=0.0)
    ap.add_argument("--sleep-up", type=float, default=0.0)
    ap.add_argument("--cf", action="store_true")
    ap.add_argument("--cf-amp", type=float, default=3.0)
    ap.add_argument("--cf-frac", type=float, default=0.15)
    ap.add_argument("--freeze-e", action="store_true")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--seed", type=int, default=32)
    ap.add_argument("--bw-mode", default="exact", choices=["exact", "kp"])
    ap.add_argument("--const-init", type=float, default=-1.0, help="all synapses born at this x normal birth size")
    ap.add_argument("--abs-init", type=float, default=-1.0, help="every synapse born at exactly this net weight")
    ap.add_argument("--const-wired", action="store_true", help="same strength but random wiring and sign")
    ap.add_argument("--ca-site", default=None, choices=["dend", "apical", "soma"], help="calcium rule on Wb/Wa; where feedback lands")
    ap.add_argument("--ca-eta", type=float, default=2e-3)
    ap.add_argument("--ca-kappa", type=float, default=0.05)
    ap.add_argument("--ca-bin", type=int, default=20, help="HH steps per calcium bin: 20 = 2 ms, 300 = whole window")
    ap.add_argument("--ca-fb", action="store_true", help="feedback synapses add calcium (+ apical BAC plateau), thresholds relative to feedforward")
    ap.add_argument("--ca-nmax", type=float, default=0.0, help="feedback synapses = forward ones with this x higher max NMDA factor")
    ap.add_argument("--fc-spike", action="store_true", help="plasticity only in time bins where the post cell spiked")
    ap.add_argument("--fc-tauM", type=float, default=60000.0)
    ap.add_argument("--fc-meta", action="store_true", help="per-cell sliding potentiation threshold (tau 60 s)")
    ap.add_argument("--birth-all", action="store_true", help="readout, recurrence and story synapses born random instead of 0")
    ap.add_argument("--full-ca", action="store_true", help="every synapse learns by its post cell's calcium")
    ap.add_argument("--ca-actual", action="store_true", help="feedback driven by the output neurons' actual firing in each window")
    ap.add_argument("--cont-global", action="store_true", help="continuous feedback with the echo's global gain")
    ap.add_argument("--cont", action="store_true", help="continuous feedback: same ongoing cell, late - early firing")
    ap.add_argument("--birth", action="store_true", help="feedback synapses born like forward synapses (small uniform Dale pairs)")
    ap.add_argument("--bw-scale-b", type=float, default=0.05)
    ap.add_argument("--bw-scale-a", type=float, default=0.043)
    ap.add_argument("--bw-rate-sd", type=float, default=0.0)
    ap.add_argument("--bw-noise", type=float, default=0.0)
    ap.add_argument("--bw-sleep-every", type=int, default=0)
    ap.add_argument("--bw-sleep-n", type=int, default=64)
    ap.add_argument("--bw-sleep-sig", type=float, default=0.1)
    ap.add_argument("--bw-sleep-eta-b", type=float, default=0.0)
    ap.add_argument("--bw-sleep-eta-a", type=float, default=0.0)
    ap.add_argument("--bw-sleep-lam", type=float, default=0.0)
    ap.add_argument("--fb-seed", type=int, default=-1)
    args = ap.parse_args()
    print(f"RUN43P {args.tag}: {vars(args)}", flush=True)

    sp = load_scaled_splits(args.n_train, args.n_val, vocab_size=1024)
    tr_ids, va_ids = sp["train_ids"], sp["val_ids"]
    va_sid, vocab, w2i = sp["val_story_ids"], sp["vocab"], sp["w2i"]

    m = P43Cortex(vocab_size=1024, hidden_dim=args.hidden, feat_dim=args.feat, n_lag=8, dk_ind=96, use_ind=False, dt=0.10, seed=args.seed)
    if args.fb_seed >= 0: m._fb_rng = np.random.default_rng(args.fb_seed)
    m.fb_mode = args.fb_mode; m.fb_scale = args.fb_scale; m.fb_rate_sd = args.fb_rate_sd; m.fb_noise = args.fb_noise
    m.sleep_every = args.sleep_every; m.sleep_n = args.sleep_n; m.sleep_sig = args.sleep_sig
    m.sleep_eta = args.sleep_eta; m.sleep_lam = args.sleep_lam; m.sleep_up = args.sleep_up
    m.cf_on = args.cf; m.cf_amp = args.cf_amp; m.cf_frac = args.cf_frac; m.freeze_e = args.freeze_e
    m.setup_feedback()
    m.bw_mode = args.bw_mode; m.bw_scale_b = args.bw_scale_b; m.bw_scale_a = args.bw_scale_a
    m.bw_rate_sd = args.bw_rate_sd; m.bw_noise = args.bw_noise; m.bw_sleep_every = args.bw_sleep_every
    m.bw_sleep_n = args.bw_sleep_n; m.bw_sleep_sig = args.bw_sleep_sig; m.bw_sleep_eta_b = args.bw_sleep_eta_b
    m.bw_sleep_eta_a = args.bw_sleep_eta_a; m.bw_sleep_lam = args.bw_sleep_lam
    m.setup_bw()
    m.cont_on = args.cont or (args.ca_site is not None)
    m.cont_global = args.cont_global
    m.ca_fb = args.ca_fb or args.ca_nmax > 0
    m.ca_nmax = args.ca_nmax; m.ca_actual = args.ca_actual; m.full_ca = args.full_ca; m.fc_meta = args.fc_meta; m.fc_spike = args.fc_spike; m.fc_tauM = args.fc_tauM
    if args.birth_all: m.setup_birth_all()
    m.ca_site = args.ca_site; m.ca_eta = args.ca_eta; m.ca_kappa = args.ca_kappa; m.ca_bin = args.ca_bin
    if args.abs_init >= 0: m.setup_abs(args.abs_init)
    if args.const_init >= 0: m.setup_const(args.const_init, args.const_wired)
    if args.birth: m.setup_birth(fb=(args.fb_mode == 'kp'), bw=(args.bw_mode == 'kp'))
    print(f"  after birth: {m.alignment()} {m.bw_alignment()}", flush=True)
    print(f"  start alignment: {m.alignment()}", flush=True)

    t0 = time.perf_counter(); hist = []
    for ep in range(args.epochs):
        lr_scale = args.lr_mult * (0.85 ** ep)
        kw = dict(n_steps=300, echo_sc=0.45, eps_pv=args.eps_pv, l23_gain=5.0, l23_i0=5.2, l23_rmax=28.0,
                  l5_gain=4.5, th_scale=20.0, exp_p=0.42, r_ceil=420.0, th0_l5=0.14, ret_sc=0.65,
                  lr_q=0.042 * lr_scale, lr_w=0.038 * lr_scale, lr_e=0.038 * lr_scale,
                  lr_qs=0.015 * lr_scale, lr_rec=0.015 * lr_scale, q_cap=2.50, vleak=args.vleak)
        te = time.perf_counter()
        m.train_stream(tr_ids, n_readers=args.readers, log_every=2000, **kw)
        dt_ep = time.perf_counter() - te
        spk = m.eval_stream_parallel_stories(va_ids, batch_stories=32, **kw)
        r = evaluate_predictions(rate_scores_to_linear_probs(spk, eps=args.eps_pv), va_ids, va_sid, vocab, w2i, raw_scores=spk)
        al = m.alignment(); al.update(m.bw_alignment())
        print(f"  [ep {ep+1}] {len(tr_ids)/dt_ep:,.0f} w/s | P2 PPL={r['ppl']:.2f} T1={r['top1']:.2f}% Pron={r['pron_1v1']:.1f} "
              f"Name={r['name_auc']:.1f} | align {al}", flush=True)
        hist.append(dict(epoch=ep + 1, ep_s=round(dt_ep, 1), wps=round(len(tr_ids) / dt_ep, 1), p2=strip_private(r), align=al))
        with open(f"results/run43c_{args.tag}.json", "w") as f:
            json.dump(dict(args=vars(args), total_s=round(time.perf_counter() - t0, 1), epochs=hist, align_log=m.align_log), f, indent=1)
    if args.save:
        np.savez_compressed(f"results/run43c_{args.tag}.npz", Qn=np.array(m.Qp - m.Qm), bn=np.array(m.bp - m.bm),
                            Bn=np.array(m.BQp - m.BQm))


if __name__ == "__main__":
    main()
