"""Exp 32a (Fast Theory Verification — Isolated Transfer from Parallel Arm Stages 79-80):
100% Dale-Constrained (W >= 0), Zero-Softmax, Two-Phase Local Echo Area 2 + Two-Pool Linear Readout
+ Learned Story-Return Drive on Locked Fair Split (Train 80k -> Val 10k, V = 256).

ANNOTATION: New isolated, reversible file transferring principles from ~/nedo-neuro-audit (Stages 79-80)
into hh-cortex-lm's strict biological invariants BEFORE building the full dt=0.10 ms Metal HH kernel:
  1. Strict Dale's Law: ALL excitatory synapses (E >= 0, W >= 0, Q >= 0, BQ >= 0, BW >= 0) are non-negative.
  2. ZERO Softmax: Pool probabilities use pure divisive PV linear normalization p = (r + eps) / sum(r + eps).
  3. Local Two-Phase Echo (GeneRec / Apical Contrast):
       - Phase 1 (Pre-onset): L4_2 multi-timescale traces -> L2/3_2 sparse PV k-WTA -> L5_2 Pool 2 prediction p2.
         Reciprocal apical drive a_pred = BQ^T @ p2 >= 0 (purely non-negative spikes!).
       - Phase 2 (Onset target y): Target word burst S_obs[y] = 1 echoes back via BQ[y] >= 0 -> a_teach = BQ[y].
         Local L2/3_2 apical contrast = h_teach - h_pred (no signed error transported over axons!).
       - Feedback synapses BQ, BW start at ZERO and receive the exact same local updates as Q, W (no copying!).
  4. Slow Plasticity Recovery (VLEAK): per-synapse stiffness v decays gently (1 - 1/tau_rec) so learning stays alive.
  5. Two Separately Normalized Pools + Learned Story-Return Drive onto Pool 2 (Stage 80 anatomical fix):
       - Pool 1 (Area 1 lexical/conjunctive) & Pool 2 (Area 2 echo + story-return) normalize independently
         and combine linearly at readout (ZERO softmax!).
       - Learned story-return drive learns per-word/cluster recurrence lift over baseline locally (Stage 80 / mini_model).

NO edits to existing files; Locked Test (20k) untouched.
"""
import time
import numpy as np
from hh_cortex_lm.benchmark import (
    load_fair_splits,
    ModifiedKneserNeyLM,
    evaluate_predictions,
    rate_scores_to_linear_probs,
    paired_story_bootstrap,
)
from experiments.exp31a_verify_emergent_semantics import probe_emergent_semantics


def sparse_pv_kwta(drive: np.ndarray, k: int, homeo_bias: np.ndarray) -> np.ndarray:
    """Divisive/subtractive PV k-WTA yielding sparse non-negative firing rates (>= 0, sum ~ 1)."""
    z = drive + homeo_bias
    idx = np.argpartition(-z, k)[:k]
    thr = float(z[idx].min()) - 0.05 * max(float(z[idx].max() - z[idx].min()), 1e-4)
    h = np.zeros_like(drive)
    v = np.maximum(0.0, z[idx] - max(thr, 0.0))
    s = float(v.sum())
    if s > 1e-8:
        h[idx] = v / s
    else:
        h[idx] = 1.0 / k
    return h


def main():
    t0 = time.perf_counter()
    sp = load_fair_splits(80000, 10000, 20000, vocab_size=256)
    tr_ids, va_ids = sp["train_ids"], sp["val_ids"]
    va_sid, vocab, w2i, eos_id = sp["val_story_ids"], sp["vocab"], sp["w2i"], sp["eos_id"]

    mkn2 = ModifiedKneserNeyLM(256, eos_id, order=2); mkn2.fit(tr_ids)
    mkn3 = ModifiedKneserNeyLM(256, eos_id, order=3); mkn3.fit(tr_ids)
    r_m2 = evaluate_predictions(mkn2.score_split(va_ids, False), va_ids, va_sid, vocab, w2i)
    r_m3 = evaluate_predictions(mkn3.score_split(va_ids, False), va_ids, va_sid, vocab, w2i)
    r_mc = evaluate_predictions(mkn3.score_split(va_ids, True),  va_ids, va_sid, vocab, w2i)
    print(f"  MKN-2        : T1={r_m2['top1']:5.2f}% T5={r_m2['top5']:5.2f}% PPL={r_m2['ppl']:5.2f} | Pron={r_m2['pron_1v1']:5.1f}% Name={r_m2['name_auc']:4.1f}%")
    print(f"  MKN-3        : T1={r_m3['top1']:5.2f}% T5={r_m3['top5']:5.2f}% PPL={r_m3['ppl']:5.2f} | Pron={r_m3['pron_1v1']:5.1f}% Name={r_m3['name_auc']:4.1f}%")
    print(f"  MKN-3 + Cache: T1={r_mc['top1']:5.2f}% T5={r_mc['top5']:5.2f}% PPL={r_mc['ppl']:5.2f} | Pron={r_mc['pron_1v1']:5.1f}% Name={r_mc['name_auc']:4.1f}%")
    print("  Tiny-GPT2 ref: T1=26.06% T5=52.16% PPL=28.53 | Pron= 89.6% Name=54.5%\n")

    V = 256
    D = 64          # L4_2 non-negative word features (>= 0)
    H = 256         # L2/3_2 hidden pyramidal cells (sparse k-WTA = 32 active = 12.5%!)
    K_ACT = 32
    N_LAG = 4       # last 4 words directly
    ALPHAS = np.array([0.50, 0.20, 0.08, 0.025], dtype=np.float32)  # 4 fading trace speeds (half-lives ~1, 3, 8, 27 words)
    N_TR = len(ALPHAS)
    DU = (N_LAG + N_TR) * D  # 8 * 64 = 512

    rng = np.random.default_rng(32)
    # Strictly non-negative excitatory weights (Dale's Law >= 0!)
    E = rng.uniform(0.02, 0.12, size=(V, D)).astype(np.float32)
    E /= np.maximum(E.sum(axis=1, keepdims=True), 1e-6)
    E[:2] = 0.0
    W = rng.uniform(0.01, 0.06, size=(H, DU)).astype(np.float32)
    BW = np.zeros_like(W)              # zero-start reciprocal feedback (no weight copying!)
    Q = np.zeros((V, H), dtype=np.float32)
    BQ = np.zeros((V, H), dtype=np.float32)  # zero-start reciprocal feedback (no weight copying!)
    b_out = np.full(V, 1.0 / V, dtype=np.float32)  # tonic unigram baseline (>= 0)

    # Per-synapse adaptive stiffness + slow plasticity recovery (VLEAK = 50,000 words)
    vE = np.full_like(E, 1e-4)
    vW = np.full_like(W, 1e-4)
    vQ = np.full_like(Q, 1e-4)
    rec_f = np.float32(1.0 - 1.0 / 50000.0)
    r_hom = np.full(H, 1.0 / H, dtype=np.float32)

    # Area 1 Law-1 tables (to build Pool 1 cleanly in the same single causal pass)
    c_uni = np.zeros(V, dtype=np.float64); c_bi = np.zeros((V, V), dtype=np.float64); N_bi = np.zeros(V, dtype=np.float64)
    c_sk2 = np.zeros((V, V), dtype=np.float64); N_sk2 = np.zeros(V, dtype=np.float64)
    c_tri = {}; N_tri = {}; c_4g = {}; N_4g = {}

    # Learned Story-Return Drive (strictly local, >= 0!):
    # Tracks story trace q_st[v] (decay 0.985, cleared at <eos>), baseline freq rho[v],
    # and learned recurrence propensity ret_w[v] (updated locally: ret_w[v] += lr * q_st[v] * (S_obs[v] - q_st[v]*ret_w[v]))
    # Plus direct story-entity association M_st[v_story, v_next] >= 0 (baseline-subtracted excess, for lily->she/her!)
    ret_rate = np.full(V, 0.01, dtype=np.float32)
    rho_base = np.full(V, 1.0 / V, dtype=np.float32)
    w_ret_pool2 = np.full(V, 0.08, dtype=np.float32)  # per-cell story-return synapse onto Pool 2 (>= 0)
    p_st_assoc = np.zeros((V, V), dtype=np.float32)

    lr_q = np.float32(0.055)
    lr_w = np.float32(0.025)
    lr_e = np.float32(0.020)
    echo_gain = np.float32(1.20)
    eps_pv = np.float32(0.008)

    def run_pass(ids: np.ndarray, do_learn: bool):
        nonlocal E, W, BW, Q, BQ, b_out, vE, vW, vQ, r_hom, ret_rate, rho_base, w_ret_pool2, p_st_assoc
        T = len(ids)
        p_pool1 = np.zeros((T, V), dtype=np.float64)
        p_pool2_base = np.zeros((T, V), dtype=np.float64)
        p_pool2_st = np.zeros((T, V), dtype=np.float64)
        p_pool2_shuf = np.zeros((T, V), dtype=np.float64)

        rng_sh = np.random.default_rng(777)
        perm_h = rng_sh.permutation(H)
        Q_shuf = Q[:, perm_h] if not do_learn else None

        ctx = np.full(N_LAG, -1, dtype=np.int32)
        traces = np.zeros((N_TR, D), dtype=np.float32)
        q_st = np.zeros(V, dtype=np.float32)
        hab = np.ones(V, dtype=np.float32)
        u_buf = np.zeros(DU, dtype=np.float32)

        # Precompute Area 1 frozen views for Eval
        if not do_learn:
            p_u = c_uni / max(1.0, c_uni.sum())
            W_bi = c_bi / (2.5 + N_bi[:, None])
            W_sk2 = c_sk2 / (4.0 + N_sk2[:, None])
            W_st_exc = np.maximum(0.0, p_st_assoc - 1.15 * rho_base[None, :])

        # Collect Val hidden spike activity per word for semantic probe
        h_word_sum = np.zeros((V, H), dtype=np.float64)
        h_word_cnt = np.zeros(V, dtype=np.float64)

        for t in range(1, T):
            w1 = int(ids[t - 1])
            w0 = int(ids[t])
            if w1 == eos_id:
                ctx[:] = -1
                traces[:] = 0.0
                q_st[:] = 0.0
            else:
                # Shift context buffer & update fading L4_2 traces causally using w1
                ctx[1:] = ctx[:-1]
                ctx[0] = w1
                if w1 > 1:
                    ew = E[w1]
                    for ti in range(N_TR):
                        traces[ti] = (1.0 - ALPHAS[ti]) * traces[ti] + ALPHAS[ti] * ew
                    q_st = np.minimum(1.0, 0.985 * q_st)
                    q_st[w1] = min(1.0, q_st[w1] + 0.80 * (hab[w1] ** 1.3))
                    hab = np.minimum(1.0, hab + 0.005 * (1.0 - hab))
                    hab[w1] = max(0.05, hab[w1] * 0.45)

            # Assemble L4_2 non-negative input u >= 0
            u_buf[:] = 0.0
            for k in range(N_LAG):
                wk = int(ctx[k])
                if wk > 1:
                    u_buf[k * D : (k + 1) * D] = E[wk]
            u_buf[N_LAG * D :] = traces.reshape(-1)

            # === PHASE 1 (PRE-ONSET PREDICTION) ===
            # L2/3_2 sparse PV k-WTA (purely non-negative!)
            basal_drv = W @ u_buf
            hom_b = np.clip((1.0 / H - r_hom) * 4.0, -0.15, 0.15)
            h_pred = sparse_pv_kwta(basal_drv, K_ACT, hom_b)

            if not do_learn and w1 > 1:
                h_word_sum[w1] += h_pred
                h_word_cnt[w1] += 1.0

            # L5_2 Pool 2 firing rates (purely non-negative, ZERO softmax!)
            r2_base = b_out + Q @ h_pred
            r2_base[0] = 0.0

            # Learned Story-Return Drive + Story-Entity Excess onto Pool 2 (strictly >= 0!)
            # Lift = max(0, ret_rate[v] / (rho_base[v] + 1e-4) - 1.2) * q_st[v]
            st_lift = np.maximum(0.0, np.log(np.maximum(ret_rate, 1e-5) / (rho_base + 1e-4))) * q_st
            st_lift[:2] = 0.0
            r2_st = r2_base + w_ret_pool2 * st_lift
            if not do_learn:
                if q_st.sum() > 0.1:
                    r2_st = r2_st + 0.25 * ((q_st @ W_st_exc) / max(1.0, float(q_st.sum())))
            r2_st[0] = 0.0

            # Divisive PV linear normalization (ZERO softmax!)
            p2 = (r2_st + eps_pv) / (float(r2_st.sum()) + eps_pv * (V - 1))
            p2[0] = 0.0

            if not do_learn:
                p2_b = (r2_base + eps_pv) / (float(r2_base.sum()) + eps_pv * (V - 1)); p2_b[0] = 0.0
                r2_sh = b_out + Q_shuf @ h_pred; r2_sh[0] = 0.0
                p2_sh = (r2_sh + eps_pv) / (float(r2_sh.sum()) + eps_pv * (V - 1)); p2_sh[0] = 0.0
                p_pool2_base[t] = p2_b
                p_pool2_st[t] = p2
                p_pool2_shuf[t] = p2_sh

                # Pool 1 (Area 1 Law-1 linear readout)
                w2 = int(ids[t - 2]) if (t >= 2 and w1 != eos_id) else -1
                w3 = int(ids[t - 3]) if (t >= 3 and w1 != eos_id and w2 != eos_id) else -1
                d1 = W_bi[w1].copy() + 0.03 * p_u
                if w2 >= 0:
                    d1 += 0.14 * W_sk2[w2]
                    if (w2, w1) in c_tri:
                        n2 = N_tri[(w2, w1)]; di = n2 / (4.0 + n2)
                        d1 = (1.0 - 0.65 * di) * d1 + 1.45 * (c_tri[(w2, w1)] / (3.5 + n2))
                if w3 >= 0 and (w3, w2, w1) in c_4g:
                    n3 = N_4g[(w3, w2, w1)]
                    d1 += 0.90 * (c_4g[(w3, w2, w1)] / (4.5 + n3))
                d1[0] = 0.0
                p_pool1[t] = (d1 + 1e-4) / (float(d1.sum()) + 1e-4 * (V - 1))
                continue

            # === PHASE 2 (ONSET TARGET y = w0 — STRICTLY LOCAL TWO-PHASE ECHO!) ===
            if w0 > 0:
                # 1. Update Area 1 Law-1 tables
                w2 = int(ids[t - 2]) if (t >= 2 and w1 != eos_id) else -1
                w3 = int(ids[t - 3]) if (t >= 3 and w1 != eos_id and w2 != eos_id) else -1
                c_uni[w0] += 1.0; c_bi[w1, w0] += 1.0; N_bi[w1] += 1.0
                if w2 >= 0:
                    c_sk2[w2, w0] += 1.0; N_sk2[w2] += 1.0
                    k2 = (w2, w1)
                    if k2 not in c_tri: c_tri[k2] = np.zeros(V); N_tri[k2] = 0.0
                    c_tri[k2][w0] += 1.0; N_tri[k2] += 1.0
                if w3 >= 0:
                    k3 = (w3, w2, w1)
                    if k3 not in c_4g: c_4g[k3] = np.zeros(V); N_4g[k3] = 0.0
                    c_4g[k3][w0] += 1.0; N_4g[k3] += 1.0

                # 2. Local baseline & learned story-return updates
                rho_base += 0.001 * ((np.arange(V) == w0) - rho_base)
                b_out = np.maximum(1e-5, b_out + 0.002 * ((np.arange(V) == w0) - p2))
                nz_st = np.nonzero(q_st > 0.05)[0]
                if len(nz_st) > 0:
                    qs = q_st[nz_st]
                    s_hit = (nz_st == w0).astype(np.float32)
                    # Local recurrence-rate estimate per word (learns names/nouns recur, "the"/"was" don't!)
                    ret_rate[nz_st] = np.clip(ret_rate[nz_st] + 0.015 * qs * (s_hit - qs * ret_rate[nz_st]), 1e-5, 0.8)
                    # Local story-return synapse onto Pool 2 (cell's own error * its own story-return input!)
                    err_st = s_hit - p2[nz_st]
                    w_ret_pool2[nz_st] = np.clip(w_ret_pool2[nz_st] + 0.012 * err_st * st_lift[nz_st], 0.0, 0.35)
                    # Local story-entity association (for lily -> she/her)
                    ae = 0.006 * np.minimum(1.0, qs)
                    p_st_assoc[nz_st] *= (1.0 - ae)[:, None]
                    p_st_assoc[nz_st, w0] += ae

                # 3. Local Two-Phase Apical Echo onto L2/3_2 (ALL SPIKES & SYNAPSES >= 0!)
                # Phase-1 apical echo from predicted L5_2 spikes: a_pred = p2 @ BQ >= 0
                # Phase-2 apical echo from target burst y:        a_teach = BQ[w0] >= 0
                a_pred  = p2 @ BQ
                a_teach = BQ[w0]
                # Contrastive two-phase firing of L2/3_2 cells (GeneRec / Larkum apical modulation!)
                h_p1 = sparse_pv_kwta(basal_drv + echo_gain * a_pred,  K_ACT, hom_b)
                h_p2 = sparse_pv_kwta(basal_drv + echo_gain * a_teach, K_ACT, hom_b)
                dh = h_p2 - h_p1  # strictly local to each L2/3_2 cell (Phase 2 minus Phase 1 firing!)

                # 4. Update Q and BQ (zero-start, EXACT SAME local update, strictly Dale >= 0, VLEAK recovery!)
                err = -p2
                err[w0] += 1.0
                err[0] = 0.0
                act_h = np.nonzero(h_pred > 1e-5)[0]
                if len(act_h) > 0:
                    gQ = np.outer(err, h_pred[act_h])
                    vQ[:, act_h] = vQ[:, act_h] * rec_f + gQ * gQ
                    dQ = lr_q * gQ / (np.sqrt(vQ[:, act_h]) + 1e-4)
                    Q[:, act_h]  = np.clip(Q[:, act_h]  + dQ, 0.0, 2.5)
                    BQ[:, act_h] = np.clip(BQ[:, act_h] + dQ, 0.0, 2.5)

                # 5. Update W and BW (zero-start BW, EXACT SAME local update, Dale >= 0!)
                act_dh = np.nonzero(np.abs(dh) > 1e-6)[0]
                act_u  = np.nonzero(u_buf > 1e-5)[0]
                if len(act_dh) > 0 and len(act_u) > 0:
                    # Echo back onto L4_2 feature cells BEFORE updating BW (strictly local non-negative BW!)
                    gu = dh[act_dh] @ BW[act_dh]
                    gW = np.outer(dh[act_dh], u_buf[act_u])
                    vW[np.ix_(act_dh, act_u)] = vW[np.ix_(act_dh, act_u)] * rec_f + gW * gW
                    dW = lr_w * gW / (np.sqrt(vW[np.ix_(act_dh, act_u)]) + 1e-4)
                    W[np.ix_(act_dh, act_u)]  = np.clip(W[np.ix_(act_dh, act_u)]  + dW, 0.0, 0.8)
                    BW[np.ix_(act_dh, act_u)] = np.clip(BW[np.ix_(act_dh, act_u)] + dW, 0.0, 0.8)

                    # 6. Update L4_2 word features E >= 0 (strictly local: active word + its trace echo!)
                    for k in range(N_LAG):
                        wk = int(ctx[k])
                        if wk > 1:
                            gE = gu[k * D : (k + 1) * D]
                            vE[wk] = vE[wk] * rec_f + gE * gE
                            E[wk] = np.maximum(0.0, E[wk] + lr_e * gE / (np.sqrt(vE[wk]) + 1e-4))
                            sE = float(E[wk].sum())
                            if sE > 1e-6: E[wk] /= sE

                r_hom += 0.002 * (h_pred - r_hom)

        return p_pool1, p_pool2_base, p_pool2_st, p_pool2_shuf, h_word_sum / np.maximum(h_word_cnt[:, None], 1.0)

    print("  Training Dale-Constrained (>=0), Zero-Softmax Two-Phase Echo Area 2 (single causal pass, 80k)...")
    run_pass(tr_ids, do_learn=True)
    print(f"  Trained in {time.perf_counter() - t0:.1f}s! Evaluating on Fair Val (10k, 64 stories)...")

    # Check exact symmetry of Q vs BQ (zero weight copying!)
    max_q_diff = float(np.max(np.abs(Q - BQ)))
    print(f"  Zero-copy symmetry check max|Q - BQ| = {max_q_diff:.8f} | min(Q)={Q.min():.4f}, min(W)={W.min():.4f}, min(E)={E.min():.4f}")

    p1, p2_base, p2_st, p2_shuf, H_val = run_pass(va_ids, do_learn=False)

    # Probe emergent semantics in E (outcome-shaped L4_2 word features!) & H_val (L2/3_2 hidden cells!)
    E_c = np.maximum(0.0, E - 0.80 * E[2:].mean(axis=0, keepdims=True))
    probe_emergent_semantics(E_c, vocab, w2i, "Outcome-Shaped Dale (>=0) Area 2 L4_2 Features E (D=64)")
    probe_emergent_semantics(H_val, vocab, w2i, "Outcome-Shaped Dale (>=0) Area 2 L2/3_2 Hidden Activity on Val (H=256)")

    print("\n  === TWO-POOL DALE (>=0) ZERO-SOFTMAX ECHO RESULTS ON FAIR VAL (10k, ZERO HIPPOCAMPUS!) ===")
    r_p0 = evaluate_predictions(p1, va_ids, va_sid, vocab, w2i)
    print(f"  [P0: Area 1 Pool ONLY               ] T1={r_p0['top1']:5.2f}% T5={r_p0['top5']:5.2f}% PPL={r_p0['ppl']:5.2f} | Pron={r_p0['pron_1v1']:5.1f}% Name={r_p0['name_auc']:4.1f}% | ANCHOR")
    for tag, probs in [
        ("P1: Area 2 Echo Pool ONLY (no story)", p2_base),
        ("P1b: Area 2 Echo Pool (+ story ret)",  p2_st),
        ("P2: Two-Pool Linear (0.55 P1+0.45 P2)", 0.55 * p1 + 0.45 * p2_base),
        ("P3: Two-Pool (+Story-Ret on P2, 0.50)", 0.50 * p1 + 0.50 * p2_st),
        ("P3b: Two-Pool (+Story-Ret, 0.40/0.60)", 0.40 * p1 + 0.60 * p2_st),
        ("P4: Shuffled Area 2 Control (0.55/45)", 0.55 * p1 + 0.45 * p2_shuf),
    ]:
        r = evaluate_predictions(probs, va_ids, va_sid, vocab, w2i)
        b0 = paired_story_bootstrap(r, r_p0)
        b3 = paired_story_bootstrap(r, r_m3)
        print(
            f"  [{tag:38s}] T1={r['top1']:5.2f}% T5={r['top5']:5.2f}% PPL={r['ppl']:5.2f} | "
            f"Pron={r['pron_1v1']:5.1f}% Name={r['name_auc']:4.1f}% | "
            f"ΔP0={b0['delta_nll']:+.4f} {b0['ci95_nll']} p={b0['p_nll_better']:.3f} | "
            f"ΔMKN3={b3['delta_nll']:+.4f} {b3['ci95_nll']} p={b3['p_nll_better']:.3f}"
        )


if __name__ == "__main__":
    main()
