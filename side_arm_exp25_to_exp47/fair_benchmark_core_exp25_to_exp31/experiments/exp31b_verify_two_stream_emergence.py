"""Exp 31b (5-second Verification): Dual-Timescale Emergent Area 2 (Local Syntactic L4_2 + Story-Topic/Gender L2/3_2)!

Follow-up to Exp 31a's discovery:
  - Exp 31a proved local predictive+context co-activation in L4_2 spontaneously discovered POS & semantic classes
    ('girl'->'boy' 0.99, 'dog'->'cat' 0.98, 'big'->'small' 0.99, 'happy'->'excited'/'sad' 0.87/0.76, AUC=75.3%!)
    and dropped PPL from 31.50 -> 30.33 (beating MKN-3 31.12 at p=1.000, ZERO hippocampus!).
  - It also revealed WHY local-only L4_2 merged 'lily' & 'timmy' (0.79) and 'girl' & 'boy' (0.99): at 1-2 word
    timescale they are syntactically interchangeable!
  - At the STORY timescale (Area 1 L2/3_1 persistent story context -> Area 2 L2/3_2!), 'lily'/'girl' co-occur with
    'she'/'her' while 'timmy'/'boy' co-occur with 'he'/'his'/'him', and 'park'/'swing'/'dog' co-occur in outdoor stories!

This 5-second test verifies that giving Area 2 BOTH natural cortical timescales along the Area 1 -> Area 2 axon pathway:
  - Fast L4_2 (K=64): receives Area 1 L5_1 prediction + local (w_{t-1}, w_t) -> spontaneous syntactic/paradigmatic clusters!
  - Slow L2/3_2 (K=64): receives Area 1 L2/3_1 persistent story-context trace -> spontaneous gender & story-topic clusters!
ZERO hardcoded categories, ZERO labels, ZERO hippocampus, ZERO backprop, strictly causal!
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


def main():
    t0 = time.perf_counter()
    sp = load_fair_splits(80000, 10000, 20000, vocab_size=256)
    tr_ids, va_ids = sp["train_ids"], sp["val_ids"]
    va_sid, vocab, w2i, eos_id = sp["val_story_ids"], sp["vocab"], sp["w2i"], sp["eos_id"]

    mkn3 = ModifiedKneserNeyLM(256, eos_id, order=3); mkn3.fit(tr_ids)
    r_m3 = evaluate_predictions(mkn3.score_split(va_ids, False), va_ids, va_sid, vocab, w2i)
    r_mc = evaluate_predictions(mkn3.score_split(va_ids, True),  va_ids, va_sid, vocab, w2i)
    print(f"  MKN-3        : T1={r_m3['top1']:5.2f}% T5={r_m3['top5']:5.2f}% PPL={r_m3['ppl']:5.2f} | Pron={r_m3['pron_1v1']:5.1f}% Name={r_m3['name_auc']:4.1f}%")
    print(f"  MKN-3 + Cache: T1={r_mc['top1']:5.2f}% T5={r_mc['top5']:5.2f}% PPL={r_mc['ppl']:5.2f} | Pron={r_mc['pron_1v1']:5.1f}% Name={r_mc['name_auc']:4.1f}%")

    V = 256
    K_syn = 64  # Area 2 L4_2 fast syntactic/paradigmatic bottleneck
    K_top = 64  # Area 2 L2/3_2 slow story-topic & gender-coherence bottleneck
    rng = np.random.default_rng(31)

    def sparse_proj(n_in, n_out, k_out=6):
        P = np.zeros((n_in, n_out), dtype=np.float64)
        for i in range(2, n_in):
            P[i, rng.choice(n_out, size=k_out, replace=False)] = 1.0 / k_out
        return P

    # Fixed sparse corticocortical axon projections (Area 1 -> Area 2, Dale's Law >= 0)
    P_pred   = sparse_proj(V, K_syn, 6)
    P_left1  = sparse_proj(V, K_syn, 6)
    P_left2  = sparse_proj(V, K_syn, 6)
    P_right1 = sparse_proj(V, K_syn, 6)
    # Slow story-context projection from Area 1 L2/3_1 (256 persistent story words) -> Area 2 L2/3_2 (K_top)
    P_story  = sparse_proj(V, K_top, 6)

    # Area 1 Law-1 weights
    c_uni = np.zeros(V); c_bi = np.zeros((V, V)); N_bi = np.zeros(V)
    c_sk2 = np.zeros((V, V)); N_sk2 = np.zeros(V)
    c_tri = {}; N_tri = {}; c_4g = {}; N_4g = {}

    # Area 2 Stream A (L4_2 fast syntactic bottleneck)
    W_syn = np.zeros((V, K_syn)); N_syn = np.zeros(V); r_syn = np.full(K_syn, 1.0 / K_syn)
    # Area 2 Stream B (L2/3_2 slow story-topic/gender bottleneck — driven ONLY by Area 1 L2/3_1 story trace!)
    W_top = np.zeros((V, K_top)); N_top = np.zeros(V); r_top = np.full(K_top, 1.0 / K_top)

    # Area 2 L5_2 downstream weights (strictly local 1/(c0+N) & baseline-subtracted excess!)
    W_s2w  = np.zeros((K_syn, V)); N_s2w  = np.zeros(K_syn)
    W_s2w2 = np.zeros((K_syn, V)); N_s2w2 = np.zeros(K_syn)
    W_ss2w = {}; N_ss2w = {}
    p_top2w = np.zeros((K_top, V)); N_top2w = np.zeros(K_top)
    # Also direct Area 1 L2/3_1 story-entity -> Area 2 L5_2 baseline-subtracted excess (lily -> she/her, dog -> bark!)
    p_ent2w = np.zeros((V, V))
    rho_w   = np.full(V, 1.0 / V)

    def sp_code(w_id, W_m, top_k=6):
        if w_id <= 1: return np.zeros(W_m.shape[1])
        v = W_m[w_id]
        if v.max() <= 1e-9: return np.zeros(W_m.shape[1])
        z = np.zeros(W_m.shape[1])
        idx = np.argpartition(-v, top_k)[:top_k]
        s = v[idx].sum()
        if s > 1e-9: z[idx] = v[idx] / s
        return z

    # Online strictly causal single pass over Train (80k)
    l23_1_story = np.zeros(V)        # Area 1 L2/3_1 persistent I_CAN story-entity trace (cleared at <eos>)
    l23_2_topic = np.zeros(K_top)    # Area 2 L2/3_2 persistent I_CAN story-topic/gender trace (cleared at <eos>)
    s_prev1 = np.zeros(K_syn); s_prev2 = np.zeros(K_syn)
    hab = np.ones(V)

    for t in range(1, len(tr_ids)):
        w0 = int(tr_ids[t]); w1 = int(tr_ids[t - 1])
        w2 = int(tr_ids[t - 2]) if (t >= 2 and w1 != eos_id) else -1
        w3 = int(tr_ids[t - 3]) if (t >= 3 and w1 != eos_id and w2 != eos_id) else -1
        if w1 == eos_id:
            l23_1_story[:] = 0.0; l23_2_topic[:] = 0.0; s_prev1[:] = 0.0; s_prev2[:] = 0.0

        # 1) Area 1 causal prediction BEFORE w0 arrives
        y1 = c_bi[w1] / (3.0 + N_bi[w1]) + 0.03 * (c_uni / max(1.0, c_uni.sum()))
        if w2 >= 0 and (w2, w1) in c_tri: y1 = y1 + 1.2 * (c_tri[(w2, w1)] / (3.0 + N_tri[(w2, w1)]))
        ys = y1.sum()
        if ys > 1e-9: y1 /= ys

        # 2) Area 2 L5_2 causal prediction learning (after 4k warmup)
        if w0 > 1:
            rho_w += 0.001 * ((np.arange(V) == w0) - rho_w)
            if t >= 4000:
                nz1 = np.nonzero(s_prev1 > 0.02)[0]
                if len(nz1) > 0:
                    x1 = s_prev1[nz1]; N_s2w[nz1] += x1; e1 = x1 / (4.0 + N_s2w[nz1])
                    W_s2w[nz1] *= (1.0 - e1)[:, None]; W_s2w[nz1, w0] += e1
                nz2 = np.nonzero(s_prev2 > 0.02)[0]
                if len(nz2) > 0:
                    x2 = s_prev2[nz2]; N_s2w2[nz2] += x2; e2 = x2 / (5.0 + N_s2w2[nz2])
                    W_s2w2[nz2] *= (1.0 - e2)[:, None]; W_s2w2[nz2, w0] += e2
                if len(nz1) > 0 and len(nz2) > 0:
                    t1 = nz1[np.argsort(-s_prev1[nz1])[:2]]; t2 = nz2[np.argsort(-s_prev2[nz2])[:2]]
                    for a2 in t2:
                        for a1 in t1:
                            ck = (int(a2), int(a1))
                            if ck not in W_ss2w: W_ss2w[ck] = np.zeros(V); N_ss2w[ck] = 0.0
                            N_ss2w[ck] += 1.0; ec = 1.0 / (4.0 + N_ss2w[ck])
                            W_ss2w[ck] *= (1.0 - ec); W_ss2w[ck][w0] += ec
                # Area 2 L2/3_2 slow topic/gender cluster -> word (baseline-subtracted excess!)
                nzt = np.nonzero(l23_2_topic > 0.05)[0]
                if len(nzt) > 0:
                    xt = np.minimum(1.0, l23_2_topic[nzt])
                    N_top2w[nzt] += xt
                    at = xt / (12.0 + N_top2w[nzt])
                    p_top2w[nzt] *= (1.0 - at)[:, None]; p_top2w[nzt, w0] += at
                # Area 1 L2/3_1 story-entity -> word (baseline-subtracted excess!)
                nze = np.nonzero(l23_1_story > 0.10)[0]
                if len(nze) > 0:
                    ae = 0.006 * np.minimum(1.0, l23_1_story[nze])
                    p_ent2w[nze] *= (1.0 - ae)[:, None]; p_ent2w[nze, w0] += ae

        # 3) Area 2 UNSUPERVISED Dual-Timescale Bottleneck Learning (ZERO labels!)
        if w0 > 1:
            # Stream A (L4_2 fast syntactic): predictive co-activation + left + right context
            drv_s = 1.4 * (y1 @ P_pred) + 1.0 * P_left1[w1] + (0.4 * P_left2[w2] if w2 > 1 else 0.0)
            win_s = np.argpartition(-(drv_s / np.maximum(r_syn, 0.015)), 6)[:6]
            z_s = np.zeros(K_syn); z_s[win_s] = 1.0 / 6.0
            r_syn += 0.002 * (z_s - r_syn)
            N_syn[w0] += 1.0; W_syn[w0] += (1.0 / (5.0 + N_syn[w0])) * (z_s - W_syn[w0])
            if w1 > 1:
                win_r = np.argpartition(-(P_right1[w0] / np.maximum(r_syn, 0.015)), 6)[:6]
                z_r = np.zeros(K_syn); z_r[win_r] = 1.0 / 6.0
                W_syn[w1] += (0.65 / (5.0 + N_syn[w1])) * (z_r - W_syn[w1])

            # Stream B (L2/3_2 slow story-topic/gender): driven by Area 1 L2/3_1 persistent story context!
            # Only fires when story has accumulated salient context (l23_1_story.sum() > 0.2)!
            if l23_1_story.sum() > 0.2:
                # Emphasize salient (less ubiquitous) story cues already naturally filtered by input_hab!
                drv_t = l23_1_story @ P_story
                win_t = np.argpartition(-(drv_t / np.maximum(r_top, 0.015)), 6)[:6]
                z_t = np.zeros(K_top); z_t[win_t] = 1.0 / 6.0
                r_top += 0.002 * (z_t - r_top)
                N_top[w0] += 1.0; W_top[w0] += (1.0 / (5.0 + N_top[w0])) * (z_t - W_top[w0])

        # 4) Update Area 1 Law-1 synapses
        if w0 > 0:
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

        # 5) Causal state updates
        hab = np.minimum(1.0, hab + 0.005 * (1.0 - hab))
        if w0 == eos_id:
            l23_1_story[:] = 0.0; l23_2_topic[:] = 0.0; s_prev1[:] = 0.0; s_prev2[:] = 0.0
        else:
            if w0 > 1:
                # L2/3_1 persistent story-entity I_CAN (salient unhabituated words latch!)
                l23_1_story = np.minimum(1.2, 0.975 * l23_1_story + 0.75 * (hab[w0] ** 1.5) * (np.arange(V) == w0))
                # L2/3_2 persistent story-topic/gender I_CAN
                c_top = sp_code(w0, W_top, top_k=6)
                l23_2_topic = np.minimum(1.2, 0.975 * l23_2_topic + 0.70 * hab[w0] * c_top)
                hab[w0] *= 0.45
            s_prev2 = s_prev1.copy()
            s_prev1 = sp_code(w0, W_syn, top_k=6)

    # Probe BOTH emergent streams!
    H_syn = np.maximum(0.0, W_syn - 0.85 * W_syn[2:].mean(axis=0, keepdims=True))
    H_top = np.maximum(0.0, W_top - 0.85 * W_top[2:].mean(axis=0, keepdims=True))
    probe_emergent_semantics(H_syn, vocab, w2i, "Stream A: Area 2 L4_2 Fast Syntactic/Paradigmatic (K=64)")
    probe_emergent_semantics(H_top, vocab, w2i, "Stream B: Area 2 L2/3_2 Slow Story-Topic/Gender (K=64)")

    # Evaluate on Fair Val (10k) — ZERO hippocampus!
    p_u = c_uni / c_uni.sum()
    W_bi = c_bi / (2.5 + N_bi[:, None]); W_sk2 = c_sk2 / (4.0 + N_sk2[:, None])
    W_top_exc = np.maximum(0.0, p_top2w - 1.15 * rho_w[None, :])
    W_ent_exc = np.maximum(0.0, p_ent2w - 1.15 * rho_w[None, :])

    T = len(va_ids)
    s_a1 = np.zeros((T, V)); s_syn = np.zeros((T, V)); s_top = np.zeros((T, V)); s_ent = np.zeros((T, V)); s_rec = np.zeros((T, V))
    l1_v = np.zeros(V); l2_v = np.zeros(K_top); sp1 = np.zeros(K_syn); sp2 = np.zeros(K_syn); hv = np.ones(V)

    for t in range(1, T):
        w1 = int(va_ids[t - 1])
        w2 = int(va_ids[t - 2]) if (t >= 2 and w1 != eos_id) else -1
        w3 = int(va_ids[t - 3]) if (t >= 3 and w1 != eos_id and w2 != eos_id) else -1
        if w1 == eos_id:
            l1_v[:] = 0.0; l2_v[:] = 0.0; sp1[:] = 0.0; sp2[:] = 0.0

        d1 = W_bi[w1].copy() + 0.03 * p_u
        if w2 >= 0:
            d1 += 0.14 * W_sk2[w2]
            if (w2, w1) in c_tri:
                n2 = N_tri[(w2, w1)]; di = n2 / (4.0 + n2)
                d1 = (1.0 - 0.65 * di) * d1 + 1.45 * (c_tri[(w2, w1)] / (3.5 + n2))
        if w3 >= 0 and (w3, w2, w1) in c_4g:
            n3 = N_4g[(w3, w2, w1)]
            d1 += 0.90 * (c_4g[(w3, w2, w1)] / (4.5 + n3))
        s_a1[t] = d1

        # Area 2 Stream A (syntactic concepts + concept-pair trigrams)
        ds = 0.14 * (sp1 @ W_s2w + 0.30 * (sp2 @ W_s2w2))
        nz1 = np.nonzero(sp1 > 0.02)[0]; nz2 = np.nonzero(sp2 > 0.02)[0]
        if len(nz1) > 0 and len(nz2) > 0:
            t1 = nz1[np.argsort(-sp1[nz1])[:2]]; t2 = nz2[np.argsort(-sp2[nz2])[:2]]
            acc = np.zeros(V); cnt_c = 0
            for a2 in t2:
                for a1 in t1:
                    if (int(a2), int(a1)) in W_ss2w: acc += W_ss2w[(int(a2), int(a1))]; cnt_c += 1
            if cnt_c > 0: ds += 0.28 * (acc / cnt_c)
        s_syn[t] = ds
        s_top[t] = (l2_v @ W_top_exc) / max(1.0, l2_v.sum())
        s_ent[t] = (l1_v @ W_ent_exc) / max(1.0, l1_v.sum())
        s_rec[t] = l1_v / max(1.0, l1_v.sum())  # PV-normalized L2/3_1 story-entity recurrence

        w0 = int(va_ids[t])
        hv = np.minimum(1.0, hv + 0.005 * (1.0 - hv))
        if w0 == eos_id:
            l1_v[:] = 0.0; l2_v[:] = 0.0; sp1[:] = 0.0; sp2[:] = 0.0
        else:
            if w0 > 1:
                l1_v = np.minimum(1.2, 0.975 * l1_v + 0.75 * (hv[w0] ** 1.5) * (np.arange(V) == w0))
                l2_v = np.minimum(1.2, 0.975 * l2_v + 0.70 * hv[w0] * sp_code(w0, W_top, top_k=6))
                hv[w0] *= 0.45
            sp2 = sp1.copy(); sp1 = sp_code(w0, W_syn, top_k=6)

    print(f"\n  === DUAL-TIMESCALE DOUBLE TRIPLE-LAYER VAL (10k) PAYOFF (ZERO HIPPOCAMPUS, {time.perf_counter()-t0:.1f}s) ===")
    r_a1 = evaluate_predictions(rate_scores_to_linear_probs(s_a1, eps=1e-4), va_ids, va_sid, vocab, w2i)
    print(f"  [Area 1 ONLY (Single Triple-Layer)    ] T1={r_a1['top1']:5.2f}% T5={r_a1['top5']:5.2f}% PPL={r_a1['ppl']:5.2f} | Pron={r_a1['pron_1v1']:5.1f}% Name={r_a1['name_auc']:4.1f}% | ΔMKN3={paired_story_bootstrap(r_a1, r_m3)['delta_nll']:+.4f}")
    for nm, sc in [
        ("+ Area 2 Stream A (Syntactic L4_2)",     s_a1 + s_syn),
        ("+ Area 2 Stream B (Story-Topic L2/3_2)", s_a1 + s_syn + 0.50 * s_top),
        ("+ Area 2 L2/3_1->L5_2 Story Assoc",      s_a1 + s_syn + 0.40 * s_top + 0.60 * s_ent),
        ("FULL Double Triple-Layer (+ Recur)",     s_a1 + s_syn + 0.40 * s_top + 0.60 * s_ent + 0.14 * s_rec),
    ]:
        r = evaluate_predictions(rate_scores_to_linear_probs(sc, eps=1e-4), va_ids, va_sid, vocab, w2i)
        b1 = paired_story_bootstrap(r, r_a1)
        b3 = paired_story_bootstrap(r, r_m3)
        print(f"  [{nm:38s}] T1={r['top1']:5.2f}% T5={r['top5']:5.2f}% PPL={r['ppl']:5.2f} | Pron={r['pron_1v1']:5.1f}% Name={r['name_auc']:4.1f}% | ΔA1={b1['delta_nll']:+.4f} {b1['ci95_nll']} p={b1['p_nll_better']:.3f} | ΔMKN3={b3['delta_nll']:+.4f} {b3['ci95_nll']} p={b3['p_nll_better']:.3f}")


if __name__ == "__main__":
    main()
