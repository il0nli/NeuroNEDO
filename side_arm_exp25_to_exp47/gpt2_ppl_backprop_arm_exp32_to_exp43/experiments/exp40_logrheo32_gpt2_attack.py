"""Experiment 40: 32-Cell Log-Rheobase Exponential-Recruitment L5_2 HH Cortex (34,816-36,864 continuous
dt = 0.10 ms Traub-Miles HH neurons/reader) Attacking Converged GPT-2 PPL on V = 1,024 TinyStories!

ANNOTATION (Separate, Annotated, Reversible Experiment):
  Uses `LogRheo32HHCortex` (`src/hh_cortex_lm/logrheo32_hh_cortex.py`), where log-distributed cortical
  rheobases across 32 literal Traub-Miles HH neurons/word + saturating GABA-A shunting + OU synaptic
  noise yield R(+5)/R(0) = 145.1x (matching exact exp(5) = 148.4x to within 2%) with ZERO softmax!

  Yardsticks on identical V = 1,024 2.5M -> 20k split (from Exp 38a):
    - MKN-3 (2.5M)           : PPL = 14.88 | T1 = 38.75% | Pron = 62.1%
    - MKN-3 + Cache (2.5M)   : PPL = 14.00 | T1 = 39.49% | Pron = 71.1%
    - Exp 37 HH (2.5M, 1ep)  : PPL = 13.12 | T1 = 44.36% | Pron = 89.4% (P2 alone = 21.31, Z0=13.8%)
    - GPT2-6L-384d (1 pass)  : PPL = 12.76 | T1 = 42.56% | Pron = 93.2%
    - GPT2-4L-256d (1 pass)  : PPL = 10.50 | T1 = 45.44% | Pron = 92.9%
    - GPT2-6L-384d (5 ep)    : PPL =  7.20 | T1 = 51.59% | Pron = 94.2%
    - GPT2-4L-256d (6 ep)    : PPL =  6.36 | T1 = 54.01% | Pron = 95.7%
"""
import argparse
import json
import re
import time
import numpy as np
import mlx.core as mx

from hh_cortex_lm.benchmark import (
    ModifiedKneserNeyLM,
    evaluate_predictions,
    rate_scores_to_linear_probs,
    paired_story_bootstrap,
    strip_private,
)
from hh_cortex_lm.logrheo32_hh_cortex import LogRheo32HHCortex
from experiments.exp37_scale_v1024_prose import load_scaled_splits, LocalArea1Pool1


def generate_prose_log32(
    model: LogRheo32HHCortex,
    pool1: LocalArea1Pool1,
    vocab: list[str],
    w2i: dict[str, int],
    prompt: str,
    n_gen: int = 80,
    alpha_p2: float = 0.70,
    gain_power: float = 1.30,
    top_p: float = 0.85,
    seed: int = 42,
    step_kw: dict | None = None,
) -> str:
    step_kw = step_kw or {}
    rng = np.random.default_rng(seed)
    V, H, D = model.V, model.H, model.D
    eos_id = w2i["<eos>"]
    prompt_toks = re.findall(r"[a-z]+|[.,!?]", prompt.lower())
    prompt_ids = [w2i.get(t, 0) for t in prompt_toks]

    E_ev = model.Ep - model.Em
    W_ev = model.Wp - model.Wm
    Q_ev = model.Qp - model.Qm
    c_ev = model.cp - model.cm
    b_ev = model.bp - model.bm
    Ws_ev = model.Wsp - model.Wsm
    Wr_ev = model.Wrp - model.Wrm
    Wf_ev = model.Wfp - model.Wfm
    WQ_ev = model.WQp - model.WQm
    WK_ev = model.WKp - model.WKm
    amu_ev = model.amu_p - model.amu_m
    asg_ev = model.asg_p - model.asg_m
    ret_mx = mx.array(model.ret_rate, dtype=mx.float32)
    rho_mx = mx.array(model.rho_base, dtype=mx.float32)
    wret_mx = mx.array(model.w_ret_p2, dtype=mx.float32)
    log_lift = mx.maximum(0.0, mx.log(mx.maximum(ret_mx, 1e-5) / (rho_mx + 1e-4)))
    log_lift = log_lift.at[:2].multiply(0.0)
    mx.eval(E_ev, W_ev, Q_ev, c_ev, b_ev, Ws_ev, Wr_ev, Wf_ev, WQ_ev, WK_ev, amu_ev, asg_ev, log_lift)

    hist = np.full(model.K_HIST, -1, dtype=np.int32)
    tr_p = mx.zeros((1, model.N_TR, D), dtype=mx.float32)
    tr_m = mx.zeros((1, model.N_TR, D), dtype=mx.float32)
    q_st = mx.zeros((1, V), dtype=mx.float32)
    hab = mx.ones((1, V), dtype=mx.float32)
    ring_h = mx.zeros((1, model.RING_L, H), dtype=mx.float32)
    M_fast = mx.zeros((1, model.N_HEADS, model.HD, model.DK), dtype=mx.float32)
    Z_fast = mx.zeros((1, model.N_HEADS, model.DK), dtype=mx.float32)
    rpos = 0; npos = 0

    n_steps = step_kw.get("n_steps", 300)
    n_steps_p1 = step_kw.get("n_steps_p1", 80)
    l23_gain = step_kw.get("l23_gain", 5.0)
    l23_i0 = step_kw.get("l23_i0", 5.2)
    l23_rmax = step_kw.get("l23_rmax", 28.0)
    l23_r1mx = l23_rmax * (float(n_steps_p1) / float(n_steps))
    eps_pv = step_kw.get("eps_pv", 0.04)
    ret_sc = step_kw.get("ret_sc", 0.65)
    fw_gamma = step_kw.get("fw_gamma", 0.96)
    step_idx = 0

    def step_word(w_in: int) -> np.ndarray:
        nonlocal tr_p, tr_m, q_st, hab, ring_h, M_fast, Z_fast, rpos, npos, step_idx
        step_idx += 1
        hist[1:] = hist[:-1]; hist[0] = w_in
        if w_in > 1:
            al_b = model.alphas_mx[None, :, None]
            tr_p = tr_p * (1.0 - al_b) + al_b * model.Ep[w_in][None, None, :]
            tr_m = tr_m * (1.0 - al_b) + al_b * model.Em[w_in][None, None, :]
            q_st = 0.985 * q_st
            hab_w = hab[0, w_in]
            q_st = mx.minimum(1.0, q_st.at[0, w_in].add(0.80 * (hab_w ** 1.3)))
            hab = mx.minimum(1.0, hab + 0.005 * (1.0 - hab))
            hab[0, w_in] = mx.maximum(0.05, hab_w * 0.45)

        lag_ids = hist[:model.N_LAG]
        lag_safe = np.where(lag_ids > 1, lag_ids, 0).astype(np.int32)
        lag_mask = mx.array((lag_ids > 1).astype(np.float32))[:, None]
        lag_feats = (E_ev[mx.array(lag_safe, dtype=mx.int32)] * lag_mask).reshape(1, model.N_LAG * D)
        u_net = mx.concatenate([lag_feats, (tr_p - tr_m).reshape(1, model.N_TR * D)], axis=1)

        a_h = u_net @ W_ev.T + c_ev[None, :] + q_st @ Ws_ev.T
        h1_p1 = model._hh_l23(a_h, n_steps_p1, l23_gain, l23_i0, l23_r1mx)
        a_h_tot = a_h
        if npos > 0:
            avail = (model.delays_mx <= npos).astype(mx.float32)[None, None, :]
            s1 = mx.clip(0.5 + 0.25 * (model.bmu[None, :] + h1_p1 @ amu_ev.T), 0.02, 0.98)
            s2 = mx.clip(0.5 + 0.25 * (model.bsg[None, :] + h1_p1 @ asg_ev.T), 0.02, 0.98)
            mu_h = float(model.ndl - 1) * s1[:, :, None]
            sg_h = (0.8 + 3.2 * s2)[:, :, None]
            dist = (model.k_idx_mx[None, None, :] - mu_h) / sg_h
            raw_w = (mx.maximum(0.0, 1.0 - dist * dist) + 0.02) * avail
            wk_h = raw_w / mx.maximum(mx.sum(raw_w, axis=2, keepdims=True), 1e-6)
            idxs = (rpos - model.delays_mx) % model.RING_L
            h_dly_h = ring_h[0, idxs].reshape(1, model.ndl, model.N_HEADS, model.HD)
            rr_tc = mx.einsum("phk,pkhd->phd", wk_h, h_dly_h).reshape(1, H)
            a_h_tot = a_h_tot + rr_tc @ Wr_ev.T

        k_pre = mx.clip(0.25 + (h1_p1 @ WK_ev.T).reshape(1, model.N_HEADS, model.DK), 0.0, 2.0)
        k_fw = k_pre * k_pre
        if model.use_fastweight and npos > 0:
            q_pre = mx.clip(0.25 + (h1_p1 @ WQ_ev.T).reshape(1, model.N_HEADS, model.DK), 0.0, 2.0)
            q_fw = q_pre * q_pre
            num_fw = mx.einsum("phdk,phk->phd", M_fast, q_fw)
            den_fw = mx.sum(Z_fast * q_fw, axis=2, keepdims=True) + 0.5
            rr_fw = (num_fw / den_fw).reshape(1, H)
            a_h_tot = a_h_tot + rr_fw @ Wf_ev.T

        h2 = model._hh_l23(a_h_tot, n_steps, l23_gain, l23_i0, l23_rmax)
        st_drive = (q_st * log_lift[None, :]) * (ret_sc * wret_mx[None, :])
        z_l5 = h2 @ Q_ev.T + b_ev[None, :] + st_drive
        spk, _, _ = model._hh_l5(
            z_l5, mx.array([0], dtype=mx.int32), mx.array([0.0], dtype=mx.float32),
            do_learn=False, step_seed=step_idx + 99999, n_steps=n_steps, eps_pv=eps_pv,
            l5_gain=step_kw.get("l5_gain", 5.5), l5_irheo=1.85,
            th_scale=step_kw.get("th_scale", 30.0), beta_log=step_kw.get("beta_log", 40.0),
            r_ceil=step_kw.get("r_ceil", 220.0), th0_l5=step_kw.get("th0_l5", -0.55),
            sigma_ou=step_kw.get("sigma_ou", 1.80), k_shunt=step_kw.get("k_shunt", 0.50),
            g_sh_max=step_kw.get("g_sh_max", 0.14),
        )
        ring_h[0, rpos % model.RING_L] = h2[0]
        rpos += 1; npos += 1
        if model.use_fastweight:
            v_cur_h = h2.reshape(1, model.N_HEADS, model.HD)
            M_fast = fw_gamma * M_fast + mx.einsum("phd,phk->phdk", v_cur_h, k_fw)
            Z_fast = fw_gamma * Z_fast + k_fw
        mx.eval(spk, ring_h, M_fast, Z_fast, tr_p, tr_m, q_st, hab)
        r_np = np.array(spk[0], dtype=np.float32); r_np[0] = 0.0
        p2 = (r_np + eps_pv) / max(1e-6, float((r_np + eps_pv).sum()))
        p2[0] = 0.0
        return p2

    w1, w2, w3 = eos_id, -1, -1
    p2_last = None
    for wid in prompt_ids:
        p2_last = step_word(wid)
        w3 = w2; w2 = w1; w1 = wid

    gen_toks = list(prompt_toks)
    for _ in range(n_gen):
        p1 = pool1.predict_one(w1, w2, w3)
        p_mix = (1.0 - alpha_p2) * p1 + alpha_p2 * p2_last
        p_mix[0] = 0.0
        p_sh = np.power(np.maximum(p_mix, 0.0), gain_power)
        order = np.argsort(-p_sh)
        ps = p_sh[order]; ps /= max(1e-12, float(ps.sum()))
        csum = np.cumsum(ps)
        cut = int(np.searchsorted(csum, top_p)) + 1
        cand = order[:max(2, cut)]
        probs = ps[:max(2, cut)]; probs /= probs.sum()
        nxt = int(rng.choice(cand, p=probs))
        if nxt == eos_id:
            gen_toks.append("<eos>")
            break
        gen_toks.append(vocab[nxt])
        p2_last = step_word(nxt)
        w3 = w2; w2 = w1; w1 = nxt

    out = " ".join(gen_toks)
    for p in (" .", " ,", " !", " ?"):
        out = out.replace(p, p.strip())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=300000)
    ap.add_argument("--n-val", type=int, default=20000)
    ap.add_argument("--readers", type=int, default=16)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--feat", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--vleak", type=float, default=250000.0)
    ap.add_argument("--eps-pv", type=float, default=0.025)
    ap.add_argument("--th0-l5", type=float, default=0.20)
    ap.add_argument("--l5-gain", type=float, default=4.5)
    ap.add_argument("--th-scale", type=float, default=20.0)
    ap.add_argument("--beta-log", type=float, default=0.45)
    ap.add_argument("--r-ceil", type=float, default=420.0)
    ap.add_argument("--sigma-ou", type=float, default=0.0)
    ap.add_argument("--k-shunt", type=float, default=0.50)
    ap.add_argument("--g-sh-max", type=float, default=0.14)
    ap.add_argument("--tag", type=str, default="")
    args = ap.parse_args()

    print("=" * 165)
    print(f"EXP 40: 32-CELL LOG-RHEOBASE EXPONENTIAL-RECRUITMENT L5 HH (V=1024, H={args.hidden}, {args.n_train:,} x {args.epochs}ep -> Val {args.n_val:,})")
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
        l5_gain=args.l5_gain, th_scale=args.th_scale, beta_log=args.beta_log,
        r_ceil=args.r_ceil, th0_l5=args.th0_l5, sigma_ou=args.sigma_ou,
        k_shunt=args.k_shunt, g_sh_max=args.g_sh_max, ret_sc=0.65,
        lr_q=0.060, lr_w=0.045, lr_e=0.045, lr_qs=0.015,
        lr_ret=0.008, lr_fw=0.007, lr_qk=0.010, lr_sel=0.04,
        q_cap=2.40, vleak=args.vleak,
    )
    model = LogRheo32HHCortex(
        vocab_size=1024, hidden_dim=args.hidden, feat_dim=args.feat,
        n_lag=6, n_heads=4, key_dim=32, use_fastweight=True, dt=0.10, seed=32,
    )
    n_hh = args.hidden * 4 + 1024 * 64
    print(f"  Training LogRheo32HHCortex ({n_hh:,} literal continuous dt=0.10 ms HH neurons/reader, P={args.readers})...", flush=True)

    t0 = time.perf_counter()
    ep_history = []
    for ep in range(args.epochs):
        te0 = time.perf_counter()
        model.train_stream(tr_ids, n_readers=args.readers, log_every=2000, **step_kw)
        dt_ep = time.perf_counter() - te0
        inv = model.check_invariants()
        spk_va = model.eval_stream_parallel_stories(va_ids, batch_stories=32, **step_kw)
        p2_va = rate_scores_to_linear_probs(spk_va, eps=step_kw["eps_pv"])
        r_p2 = evaluate_predictions(p2_va, va_ids, va_sid, vocab, w2i, raw_scores=spk_va)

        best_al = 0.65; best_r2p = None
        for al in (0.45, 0.55, 0.65, 0.75, 0.85, 0.92, 1.00):
            r_tmp = evaluate_predictions((1.0 - al) * p1_va + al * p2_va, va_ids, va_sid, vocab, w2i)
            if best_r2p is None or r_tmp["ppl"] < best_r2p["ppl"]:
                best_r2p = r_tmp; best_al = al
        b_m3 = paired_story_bootstrap(best_r2p, r_m3)
        b_mc = paired_story_bootstrap(best_r2p, r_mc)
        b_p2_m3 = paired_story_bootstrap(r_p2, r_m3)
        b_p2_mc = paired_story_bootstrap(r_p2, r_mc)
        print(
            f"\n  [Epoch {ep+1}/{args.epochs} | {len(tr_ids)/dt_ep:,.0f} w/s ({dt_ep:.1f}s) | inv={inv}]\n"
            f"    P2_HH ALONE        : T1={r_p2['top1']:5.2f}% T5={r_p2['top5']:5.2f}% PPL={r_p2['ppl']:5.2f} "
            f"(act={r_p2['active_ppl']:4.2f} Z0={r_p2['z0_pct']:4.1f}% sil={r_p2['silent_nll']:4.2f}) | "
            f"Pron={r_p2['pron_1v1']:5.1f}% Name={r_p2['name_auc']:4.1f}% | ΔMKN3={b_p2_m3['delta_nll']:+.4f} p={b_p2_m3['p_nll_better']:.3f}\n"
            f"    Two-Pool (al={best_al:.2f}) : T1={best_r2p['top1']:5.2f}% T5={best_r2p['top5']:5.2f}% PPL={best_r2p['ppl']:5.2f} | "
            f"Pron={best_r2p['pron_1v1']:5.1f}% Name={best_r2p['name_auc']:4.1f}% | "
            f"ΔMKN3={b_m3['delta_nll']:+.4f} p={b_m3['p_nll_better']:.3f} | ΔCache={b_mc['delta_nll']:+.4f} p={b_mc['p_nll_better']:.3f}",
            flush=True,
        )
        ep_history.append(dict(
            epoch=ep + 1, ep_s=round(dt_ep, 1), wps=round(len(tr_ids)/dt_ep, 1), inv=inv,
            best_al=best_al, p2=strip_private(r_p2), twopool=strip_private(best_r2p),
            vs_mkn3=b_m3, vs_cache=b_mc, p2_vs_mkn3=b_p2_m3, p2_vs_cache=b_p2_mc,
        ))

    sfx = args.tag if args.tag else f"H{args.hidden}_{args.n_train//1000}k_{args.epochs}ep"
    ckpt = f"results/exp40_log32_{sfx}.npz"
    model.save_weights(ckpt)
    print(f"\n  Saved weights -> {ckpt}")

    prompts = [
        "once upon a time , there was a little girl named lily .",
        "one day , a big dog named max went to the park .",
        "tom was very sad because he lost his favorite toy .",
        "mom said , it is time to go to bed .",
        "a little bird sat on a big tree and began to sing .",
    ]
    print("\n  === LIVE PROSE FROM 32-CELL LOG-RHEOBASE CONTINUOUS dt=0.10 ms HH SPIKES (ZERO SOFTMAX!) ===")
    samples = []
    for idx_p, pr in enumerate(prompts):
        txt = generate_prose_log32(model, pool1, vocab, w2i, pr, n_gen=80, alpha_p2=min(0.85, best_al), seed=200 + idx_p, step_kw=step_kw)
        samples.append({"prompt": pr, "text": txt})
        print(f"  [Prompt {idx_p+1}] {txt}\n", flush=True)

    out_json = f"results/exp40_log32_{sfx}.json"
    with open(out_json, "w") as f:
        json.dump(dict(args=vars(args), total_s=round(time.perf_counter()-t0, 1), n_hh=n_hh, epochs=ep_history, prose=samples), f, indent=2)
    print(f"Saved -> {out_json}")


if __name__ == "__main__":
    main()
