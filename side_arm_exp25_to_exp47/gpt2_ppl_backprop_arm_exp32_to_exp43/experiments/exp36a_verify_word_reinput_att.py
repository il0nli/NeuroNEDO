"""Exp 36a (Fast 40s Verification — Isolated, Annotated, Reversible):
Learned Content+Salience Word-Reinput Attention (Zero Softmax, 100% Dale >= 0, Local Echo Usefulness)
inside Area 2 on Locked Fair 80k -> Val (10k, 64 stories).

Mechanism ("what each cell knows"):
  - Story Buffer (last M = 48 words of current story, cleared at <eos>): each slot m holds word w_m
    and its Area 2 L4_2 feature vector e_m = Ep[w_m] - Em[w_m].
  - Pass 1 (initial L2/3_2 state h1 from recent lags + fading traces):
      * Query cells compute q_att = (Wq_p - Wq_m) @ h1 (64-dim).
      * Each earlier story slot m computes match + learned word salience:
          score_m = [q_att . e_m + sal[w_m]]_+ * exp(-m / 24)
      * Local PV k-WTA (top-k = 3 words, linear divisive normalization — ZERO softmax!) chooses the
        specific previous words in the story to RE-INPUT into L2/3_2: u_att = sum_m a_m * e_m.
  - Pass 2 (re-inputted word enters L2/3_2 through GENTLE plastic synapses W_att_p, W_att_m >= 0,
    lr_att = 0.005 to avoid Stage-82 first-step shock!):
      * h2 = clip(0.5 + a_h + (W_att_p - W_att_m) @ u_att, 0, 1) -> drives L5_2 Pool 2!
  - Local Learning of Attention (ZERO backprop!):
      * Returning Phase-2 target echo dh at L2/3_2 passes back through ZERO-START reciprocal synapses
        (BW_att_p, BW_att_m >= 0) to yield echo vector g_att at the re-input buffer.
      * Each earlier slot m computes its own local usefulness: use_m = g_att . e_m.
      * Query synapses Wq and per-word salience sal[w_m] shift gently toward slots with above-average
        usefulness (use_m - mean_use)!

Controls (Fair Val 10k, Locked Test 20k NEVER touched):
  - A0: Area 2 WITHOUT Word-Reinput Attention (baseline)
  - A1: Area 2 + FIXED/UNLEARNED Recency Lookback Control (iso-parameter control!)
  - A2: Area 2 + LEARNED Content+Salience Word-Reinput Attention (top-3 words re-inputted!)
  - Also prints real Val story traces showing WHICH earlier words the model chose to re-input before
    pronouns ("she"/"he"/"her"/"his") and character names!
"""
import time
import numpy as np
from hh_cortex_lm.benchmark import (
    load_fair_splits,
    ModifiedKneserNeyLM,
    evaluate_predictions,
    paired_story_bootstrap,
)
from experiments.exp32b_verify_ei_echo_hh_fi import fi_readout


def run_arm(mode: str, tr_ids, va_ids, va_sid, vocab, w2i, eos_id, p1_a1, r_m3):
    """mode in ('none', 'fixed_ctrl', 'learned_att')."""
    t0 = time.perf_counter()
    V, D, H = 256, 64, 256
    N_LAG, N_TR, M_BUF = 4, 4, 48
    ALPHAS = np.array([0.50, 0.22, 0.08, 0.025], dtype=np.float32)
    DU = (N_LAG + N_TR) * D
    DEC_M = np.exp(-np.arange(M_BUF, dtype=np.float32) / 28.0)

    rng = np.random.default_rng(32)
    Ep = rng.uniform(0.0, 0.12, (V, D)).astype(np.float32)
    Em = rng.uniform(0.0, 0.12, (V, D)).astype(np.float32)
    Ep[:2] = 0.0; Em[:2] = 0.0

    sc_w = np.float32(1.0 / np.sqrt(DU))
    Wp = rng.uniform(0.0, 1.5 * sc_w, (H, DU)).astype(np.float32)
    Wm = rng.uniform(0.0, 1.5 * sc_w, (H, DU)).astype(np.float32)
    BWp = np.zeros_like(Wp); BWm = np.zeros_like(Wm)

    Qp = np.zeros((V, H), np.float32); Qm = np.zeros((V, H), np.float32)
    BQp = np.zeros_like(Qp); BQm = np.zeros_like(Qm)
    cp = np.zeros(H, np.float32); cm = np.zeros(H, np.float32)
    bp = np.full(V, 0.35, np.float32); bm = np.zeros(V, np.float32)

    # Word-Reinput Attention synapses (strictly Dale >= 0, ZERO-START reciprocal feedback!)
    use_att = (mode != "none")
    Wap = np.zeros((H, D), np.float32); Wam = np.zeros((H, D), np.float32)
    BWap = np.zeros((H, D), np.float32); BWam = np.zeros((H, D), np.float32)
    Wqp = rng.uniform(0.0, 0.05, (D, H)).astype(np.float32)
    Wqm = rng.uniform(0.0, 0.05, (D, H)).astype(np.float32)
    sal = np.full(V, 0.15, np.float32); sal[:2] = 0.0

    vE = np.full_like(Ep, 1e-4); vW = np.full_like(Wp, 1e-4); vQ = np.full_like(Qp, 1e-4)
    vc = np.full_like(cp, 1e-4); vb = np.full_like(bp, 1e-4)
    vWa = np.full_like(Wap, 1e-3)   # higher initial stiffness floor cures Stage-82 first-step shock!
    vWq = np.full_like(Wqp, 1e-3)
    rec_f = np.float32(1.0 - 1.0 / 50000.0)

    # Learned Story-Return Drive + Story-Entity Association
    ret_rate = np.full(V, 0.01, np.float32); rho_base = np.full(V, 1.0 / V, np.float32)
    w_ret_p2 = np.full(V, 0.25, np.float32); p_st_assoc = np.zeros((V, V), np.float32)

    lr = np.float32(0.025)
    lr_att = np.float32(0.006)   # Stage-82 gentle retrieval rate!
    lr_q_att = np.float32(0.008)
    echo_sc = np.float32(0.35)
    eps_pv = np.float32(0.002)
    K_TOP = 3

    def run_pass(ids: np.ndarray, do_learn: bool):
        nonlocal Ep, Em, Wp, Wm, BWp, BWm, Qp, Qm, BQp, BQm, cp, cm, bp, bm
        nonlocal Wap, Wam, BWap, BWam, Wqp, Wqm, sal
        nonlocal vE, vW, vQ, vc, vb, vWa, vWq, ret_rate, rho_base, w_ret_p2, p_st_assoc

        T = len(ids)
        p2_base_arr = np.zeros((T, V), dtype=np.float64)
        p2_st_arr   = np.zeros((T, V), dtype=np.float64)
        ctx = np.full(N_LAG, -1, np.int32)
        tr_p = np.zeros((N_TR, D), np.float32); tr_m = np.zeros((N_TR, D), np.float32)
        q_st = np.zeros(V, np.float32); hab = np.ones(V, np.float32)
        u_net = np.zeros(DU, np.float32)

        # Story word buffer (last M_BUF = 48 words of current story, cleared at <eos>!)
        buf_w = np.full(M_BUF, -1, np.int32)
        buf_n = 0

        if not do_learn:
            W_st_exc = np.maximum(0.0, p_st_assoc - 1.15 * rho_base[None, :])
            W_net_ev = Wp - Wm; Q_net_ev = Qp - Qm; Wa_net_ev = Wap - Wam; Wq_net_ev = Wqp - Wqm
            c_net_ev = cp - cm; b_net_ev = bp - bm; E_net_ev = Ep - Em

        att_examples = []

        for t in range(1, T):
            w1 = int(ids[t - 1]); w0 = int(ids[t])
            if w1 == eos_id:
                ctx[:] = -1; tr_p[:] = 0.0; tr_m[:] = 0.0; q_st[:] = 0.0
                buf_w[:] = -1; buf_n = 0
            else:
                ctx[1:] = ctx[:-1]; ctx[0] = w1
                if w1 > 1:
                    ep_w, em_w = Ep[w1], Em[w1]
                    for ti in range(N_TR):
                        al = ALPHAS[ti]
                        tr_p[ti] = (1.0 - al) * tr_p[ti] + al * ep_w
                        tr_m[ti] = (1.0 - al) * tr_m[ti] + al * em_w
                    q_st = np.minimum(1.0, 0.985 * q_st)
                    q_st[w1] = min(1.0, q_st[w1] + 0.80 * (hab[w1] ** 1.3))
                    hab = np.minimum(1.0, hab + 0.005 * (1.0 - hab))
                    hab[w1] = max(0.05, hab[w1] * 0.45)
                    # Push w1 into story buffer (slot 0 = newest)
                    buf_w[1:] = buf_w[:-1]
                    buf_w[0] = w1
                    buf_n = min(M_BUF, buf_n + 1)

            E_cur = (Ep - Em) if do_learn else E_net_ev
            u_net[:] = 0.0
            for k in range(N_LAG):
                wk = int(ctx[k])
                if wk > 1: u_net[k * D : (k + 1) * D] = E_cur[wk]
            u_net[N_LAG * D :] = (tr_p - tr_m).reshape(-1)

            # Pass 1: initial L2/3_2 state from lags + fading traces
            if do_learn:
                a_h = (Wp - Wm) @ u_net + (cp - cm)
            else:
                a_h = W_net_ev @ u_net + c_net_ev
            h1 = np.clip(0.5 + a_h, 0.0, 1.0)

            # Word-Reinput Attention: look back past lag-4 (slots 4..buf_n-1) and pick top-3 earlier words!
            u_att = np.zeros(D, np.float32)
            a_att = None; sl_ids = None; sl_E = None; sc_raw = None
            if use_att and buf_n > 4:
                sl_ids = buf_w[4:buf_n]
                sl_E = E_cur[sl_ids]  # [L, D]
                L = len(sl_ids)
                dec = DEC_M[4:buf_n]
                if mode == "fixed_ctrl":
                    # Fixed unlearned recency lookback (iso-parameter control!)
                    w_m = dec / max(float(dec.sum()), 1e-6)
                    u_att = w_m @ sl_E
                else:
                    # Learned Content + Salience PV k-WTA (ZERO softmax!)
                    q_att = ((Wqp - Wqm) @ h1) if do_learn else (Wq_net_ev @ h1)
                    sc_raw = np.maximum(0.0, sl_E @ q_att + sal[sl_ids]) * dec
                    k_use = min(K_TOP, L)
                    top_idx = np.argpartition(-sc_raw, k_use - 1)[:k_use]
                    a_att = np.zeros(L, np.float32)
                    tv = sc_raw[top_idx]
                    s_tv = float(tv.sum())
                    if s_tv > 1e-6:
                        a_att[top_idx] = tv / s_tv
                    else:
                        a_att[top_idx] = 1.0 / k_use
                    u_att = a_att @ sl_E
                    if not do_learn and len(att_examples) < 12 and vocab[w0] in ("she", "he", "her", "his"):
                        order = top_idx[np.argsort(-a_att[top_idx])]
                        picked = [(vocab[int(sl_ids[idx])], int(idx) + 4, round(float(a_att[idx]), 2)) for idx in order]
                        att_examples.append((vocab[w1], vocab[w0], picked))

            # Pass 2: re-inputted word features enter L2/3_2 through gentle retrieval synapses!
            if use_att:
                a_h_tot = a_h + (((Wap - Wam) @ u_att) if do_learn else (Wa_net_ev @ u_att))
            else:
                a_h_tot = a_h
            h = np.clip(0.5 + a_h_tot, 0.0, 1.0)

            z_base = ((Qp - Qm) @ h + (bp - bm)) if do_learn else (Q_net_ev @ h + b_net_ev)
            st_lift = np.maximum(0.0, np.log(np.maximum(ret_rate, 1e-5) / (rho_base + 1e-4))) * q_st
            st_lift[:2] = 0.0
            z_st = z_base + w_ret_p2 * st_lift
            if not do_learn and q_st.sum() > 0.1:
                z_st = z_st + 0.45 * ((q_st @ W_st_exc) / max(1.0, float(q_st.sum())))

            r2_st, p2_st = fi_readout(z_st, "relu2", eps=eps_pv)
            if not do_learn:
                _, p2_b = fi_readout(z_base, "relu2", eps=eps_pv)
                p2_base_arr[t] = p2_b; p2_st_arr[t] = p2_st
                continue

            # === PHASE 2 (ONSET TARGET y = w0 — LOCAL TWO-PHASE ECHO!) ===
            if w0 > 0:
                rho_base += 0.001 * ((np.arange(V) == w0) - rho_base)
                err = -p2_st.astype(np.float32) * (r2_st > 0.0).astype(np.float32)
                err[w0] = np.float32(1.0 - p2_st[w0])
                err[0] = 0.0

                nz_st = np.nonzero(q_st > 0.05)[0]
                if len(nz_st) > 0:
                    qs = q_st[nz_st]
                    s_hit = (nz_st == w0).astype(np.float32)
                    ret_rate[nz_st] = np.clip(ret_rate[nz_st] + 0.015 * qs * (s_hit - qs * ret_rate[nz_st]), 1e-5, 0.8)
                    w_ret_p2[nz_st] = np.clip(w_ret_p2[nz_st] + 0.015 * err[nz_st] * st_lift[nz_st], 0.0, 1.5)
                    ae = 0.006 * np.minimum(1.0, qs)
                    p_st_assoc[nz_st] *= (1.0 - ae)[:, None]
                    p_st_assoc[nz_st, w0] += ae

                p2_act = (p2_st * (r2_st > 0.0)).astype(np.float32)
                a_p1 = p2_act @ BQp - p2_act @ BQm
                a_p2 = BQp[w0] - BQm[w0]
                h_p1 = np.clip(0.5 + a_h_tot + echo_sc * a_p1, 0.0, 1.0)
                h_p2 = np.clip(0.5 + a_h_tot + echo_sc * a_p2, 0.0, 1.0)
                dh = (h_p2 - h_p1) / echo_sc

                # Update Q+/Q- and zero-start BQ+/BQ-
                gQ = np.outer(err, h); vQ = vQ * rec_f + gQ * gQ; dQ = lr * gQ / (np.sqrt(vQ) + 1e-5)
                Qp += np.maximum(0.0, dQ); Qm += np.maximum(0.0, -dQ); mn = np.minimum(Qp, Qm); Qp -= mn; Qm -= mn
                BQp += np.maximum(0.0, dQ); BQm += np.maximum(0.0, -dQ); bmn = np.minimum(BQp, BQm); BQp -= bmn; BQm -= bmn

                vb = vb * rec_f + err * err; db = lr * err / (np.sqrt(vb) + 1e-5)
                bp += np.maximum(0.0, db); bm += np.maximum(0.0, -db); bmn = np.minimum(bp, bm); bp -= bmn; bm -= bmn

                # Local echo back to retrieval buffer & L4_2
                gu = dh @ (BWp - BWm)
                if use_att and buf_n > 4:
                    g_att = dh @ (BWap - BWam)  # [D] echo through ZERO-START BWap, BWam!
                    # Gentle retrieval synapse update (lr_att = 0.006 -> ZERO Stage-82 shock!)
                    gWa = np.outer(dh, u_att); vWa = vWa * rec_f + gWa * gWa
                    dWa = lr_att * gWa / (np.sqrt(vWa) + 1e-3)
                    Wap += np.maximum(0.0, dWa); Wam += np.maximum(0.0, -dWa); mn = np.minimum(Wap, Wam); Wap -= mn; Wam -= mn
                    BWap += np.maximum(0.0, dWa); BWam += np.maximum(0.0, -dWa); bmn = np.minimum(BWap, BWam); BWap -= bmn; BWam -= bmn

                    # Local usefulness of each earlier story word slot: use_m = g_att . e_m!
                    if mode == "learned_att":
                        use_m = sl_E @ g_att  # [L]
                        adv = use_m - float(use_m.mean())
                        # Shift per-word salience sal[w_m] toward useful words (e.g. names/nouns!)
                        for idx_m in range(len(sl_ids)):
                            wm_id = int(sl_ids[idx_m])
                            if wm_id > 1:
                                sal[wm_id] = float(np.clip(sal[wm_id] + 0.004 * adv[idx_m], 0.0, 2.0))
                        # Shift query synapses Wq toward useful slots' feature vectors!
                        q_tgt = (adv * (a_att > 0.0)) @ sl_E  # [D]
                        gWq = np.outer(q_tgt, h1); vWq = vWq * rec_f + gWq * gWq
                        dWq = lr_q_att * gWq / (np.sqrt(vWq) + 1e-3)
                        Wqp += np.maximum(0.0, dWq); Wqm += np.maximum(0.0, -dWq); mn = np.minimum(Wqp, Wqm); Wqp -= mn; Wqm -= mn

                # Update W+/W- and zero-start BW+/BW-
                gW = np.outer(dh, u_net); vW = vW * rec_f + gW * gW; dW = lr * gW / (np.sqrt(vW) + 1e-5)
                Wp += np.maximum(0.0, dW); Wm += np.maximum(0.0, -dW); mn = np.minimum(Wp, Wm); Wp -= mn; Wm -= mn
                BWp += np.maximum(0.0, dW); BWm += np.maximum(0.0, -dW); bmn = np.minimum(BWp, BWm); BWp -= bmn; BWm -= bmn

                vc = vc * rec_f + dh * dh; dc = lr * dh / (np.sqrt(vc) + 1e-5)
                cp += np.maximum(0.0, dc); cm += np.maximum(0.0, -dc); cmn = np.minimum(cp, cm); cp -= cmn; cm -= cmn

                for k in range(N_LAG):
                    wk = int(ctx[k])
                    if wk > 1:
                        ge = gu[k * D : (k + 1) * D]; vE[wk] = vE[wk] * rec_f + ge * ge
                        de = lr * ge / (np.sqrt(vE[wk]) + 1e-5)
                        Ep[wk] += np.maximum(0.0, de); Em[wk] += np.maximum(0.0, -de); mn = np.minimum(Ep[wk], Em[wk]); Ep[wk] -= mn; Em[wk] -= mn

        return p2_base_arr, p2_st_arr, att_examples

    run_pass(tr_ids, do_learn=True)
    p2_b, p2_st, exs = run_pass(va_ids, do_learn=False)
    r_p1b = evaluate_predictions(p2_st, va_ids, va_sid, vocab, w2i)
    r_2p  = evaluate_predictions(0.50 * p1_a1 + 0.50 * p2_st, va_ids, va_sid, vocab, w2i)
    r_2pb = evaluate_predictions(0.55 * p1_a1 + 0.45 * p2_b,  va_ids, va_sid, vocab, w2i)
    b3 = paired_story_bootstrap(r_2p, r_m3)
    print(
        f"  [{mode:12s}] ({time.perf_counter()-t0:4.1f}s) | P1b: PPL={r_p1b['ppl']:5.2f} Pron={r_p1b['pron_1v1']:5.1f}% Name={r_p1b['name_auc']:4.1f}% | "
        f"2Pool(noSt)={r_2pb['ppl']:5.2f} | 2Pool+St: T1={r_2p['top1']:5.2f}% T5={r_2p['top5']:5.2f}% PPL={r_2p['ppl']:5.2f} Pron={r_2p['pron_1v1']:5.1f}% Name={r_2p['name_auc']:4.1f}% | ΔMKN3={b3['delta_nll']:+.4f} p={b3['p_nll_better']:.3f}"
    )
    if mode == "learned_att":
        top_sal = np.argsort(-sal)[:15]
        low_sal = np.argsort(sal[2:])[:10] + 2
        print("    Highest learned salience words:", [(vocab[i], round(float(sal[i]), 2)) for i in top_sal])
        print("    Lowest  learned salience words:", [(vocab[i], round(float(sal[i]), 2)) for i in low_sal])
        print("    Sample Val pronoun re-input picks (prev_w -> target_pronoun : [(word, lag, wt), ...]):")
        for pw, tw, pk in exs[:8]:
            print(f"      '{pw}' -> '{tw}': {pk}")
    return r_p1b, r_2p


def main():
    sp = load_fair_splits(80000, 10000, 20000, vocab_size=256)
    tr_ids, va_ids = sp["train_ids"], sp["val_ids"]
    va_sid, vocab, w2i, eos_id = sp["val_story_ids"], sp["vocab"], sp["w2i"], sp["eos_id"]

    mkn3 = ModifiedKneserNeyLM(256, eos_id, order=3); mkn3.fit(tr_ids)
    r_m3 = evaluate_predictions(mkn3.score_split(va_ids, False), va_ids, va_sid, vocab, w2i)

    # Load cached real Area 1 Diverse-L5 HH Pool 1 probs on Val (10k)!
    z_a1 = np.load("results/exp33_area1_cache_80k_10k.npz")
    from hh_cortex_lm.benchmark import rate_scores_to_linear_probs
    p1_hh = rate_scores_to_linear_probs(z_a1["rs_p1_val"].astype(np.float32), eps=0.015)

    print("=" * 155)
    print("EXP 36a: LEARNED CONTENT+SALIENCE WORD-REINPUT ATTENTION (ZERO SOFTMAX, DALE >=0, LOCAL ECHO USEFULNESS) — FAIR VAL (10k)")
    print("=" * 155)
    r_p1_0, r_2p_0 = run_arm("none",        tr_ids, va_ids, va_sid, vocab, w2i, eos_id, p1_hh, r_m3)
    r_p1_f, r_2p_f = run_arm("fixed_ctrl",  tr_ids, va_ids, va_sid, vocab, w2i, eos_id, p1_hh, r_m3)
    r_p1_a, r_2p_a = run_arm("learned_att", tr_ids, va_ids, va_sid, vocab, w2i, eos_id, p1_hh, r_m3)

    b_p1_vs_0 = paired_story_bootstrap(r_p1_a, r_p1_0)
    b_p1_vs_f = paired_story_bootstrap(r_p1_a, r_p1_f)
    b_2p_vs_0 = paired_story_bootstrap(r_2p_a, r_2p_0)
    b_2p_vs_f = paired_story_bootstrap(r_2p_a, r_2p_f)
    print("\n  === PAIRED STORY BOOTSTRAP (Learned Word-Reinput Attention vs None & vs Fixed-Lookback Control) ===")
    print(f"    Pool 2 alone vs None : ΔNLL={b_p1_vs_0['delta_nll']:+.4f} {b_p1_vs_0['ci95_nll']} p={b_p1_vs_0['p_nll_better']:.3f}")
    print(f"    Pool 2 alone vs Fixed: ΔNLL={b_p1_vs_f['delta_nll']:+.4f} {b_p1_vs_f['ci95_nll']} p={b_p1_vs_f['p_nll_better']:.3f}")
    print(f"    Two-Pool     vs None : ΔNLL={b_2p_vs_0['delta_nll']:+.4f} {b_2p_vs_0['ci95_nll']} p={b_2p_vs_0['p_nll_better']:.3f}")
    print(f"    Two-Pool     vs Fixed: ΔNLL={b_2p_vs_f['delta_nll']:+.4f} {b_2p_vs_f['ci95_nll']} p={b_2p_vs_f['p_nll_better']:.3f}")


if __name__ == "__main__":
    main()
