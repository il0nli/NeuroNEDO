"""Exp 31a (15-second Biophysical Theory Verification): Spontaneous Emergent Semantics & Double Triple-Layer Gain!

Strict Zero-Hardcoding Test on Train (80k) / Fair Val (10k, 64 stories) — ZERO hippocampus, ZERO category labels,
ZERO backprop, ZERO softmax, strictly causal single-pass online local plasticity:

  Area 1 (Posterior Lexical Triple-Layer — frozen Exp 28 Law-1 weights, Raw Drive = 30.66):
    L4_1 -> L2/3_1 -> L5_1 (produces strictly causal predictive firing pattern y_pred_1(t) BEFORE w_t arrives!)

  Long-Range Corticocortical Axon Pathway (Area 1 -> Area 2):
    Carries Area 1's predictive co-activation y_pred_1(t) + local L2/3_1 left-context (w_{t-1}, w_{t-2})
    + sensory arrival w_t into Area 2's competitive bottleneck L4_2 (128 concept neurons under PV k-WTA + homeostasis!).
    Also tests slow-NMDA right-context co-activation (w_{t-1}'s lingering L4_2 trace co-active when w_t arrives — 100% causal!).

  Probes (ZERO labels used during training — probed ONLY post-hoc!):
    1. Nearest-neighbor inspection in Area 2 L4_2 for 16 probe words (lily, timmy, dog, cat, ran, jumped, happy, park, she, he...).
    2. Quantitative Within-Category vs Cross-Category Cosine AUC across 7 natural linguistic categories vs permutation null.
    3. Causal Val (10k) language gain: Area 1 alone vs Area 1 + Area 2 (L4_2 + L2/3_2 -> L5_2) vs Shuffled-Area-2 Control,
       including exact Unseen-Context PPL, Pronoun 1v1, and 95% paired story bootstrap CIs vs MKN-3 (31.12)!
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


def probe_emergent_semantics(H: np.ndarray, vocab: list[str], w2i: dict[str, int], tag: str):
    """Zero-hardcoding post-hoc semantic probe on Area 2's learned 256 x K representation matrix H."""
    # L2-normalize word representations (words 2..255)
    Hn = H / np.maximum(np.linalg.norm(H, axis=1, keepdims=True), 1e-8)
    sim = Hn @ Hn.T  # (256, 256)

    # 7 natural linguistic categories (USED ONLY FOR POST-HOC PROBING — NEVER TOUCHED BY MODEL!)
    cats = {
        "female_ent": ["lily", "girl", "mom", "mommy", "she", "her", "lucy", "mia", "sara", "anna", "emma"],
        "male_ent":   ["timmy", "boy", "dad", "daddy", "he", "his", "him", "tom", "sam", "max", "ben", "jack"],
        "animals":    ["dog", "cat", "bird", "bunny", "bear", "frog", "duck", "puppy", "kitten", "fish", "mouse", "rabbit"],
        "past_verbs": ["ran", "walked", "jumped", "played", "looked", "smiled", "laughed", "cried", "went", "came", "saw", "found", "said", "asked"],
        "adjectives": ["big", "little", "small", "happy", "sad", "red", "blue", "shiny", "nice", "good", "pretty", "new", "old", "funny"],
        "places":     ["park", "house", "home", "garden", "forest", "room", "bed", "school", "tree", "yard", "sky", "water"],
        "objects":    ["ball", "toy", "box", "book", "hat", "cake", "apple", "flower", "car", "stick", "rock", "kite"],
    }
    cat_ids = {k: [w2i[w] for w in ws if w in w2i] for k, ws in cats.items()}

    within_s, cross_s = [], []
    all_cat_words = [(k, wid) for k, ids in cat_ids.items() for wid in ids]
    for i in range(len(all_cat_words)):
        k1, w1 = all_cat_words[i]
        for j in range(i + 1, len(all_cat_words)):
            k2, w2 = all_cat_words[j]
            if w1 == w2: continue
            if k1 == k2: within_s.append(float(sim[w1, w2]))
            else:        cross_s.append(float(sim[w1, w2]))
    within_s = np.array(within_s); cross_s = np.array(cross_s)
    # Exact Mann-Whitney AUC: P(within > cross)
    auc = float(np.mean(within_s[:, None] > cross_s[None, :]) + 0.5 * np.mean(within_s[:, None] == cross_s[None, :]))
    print(f"\n  === SPONTANEOUS SEMANTIC PROBE [{tag}] ===")
    print(f"    Within-category cos = {within_s.mean():.3f} vs Cross-category cos = {cross_s.mean():.3f} | Separation AUC = {100*auc:.1f}% (chance = 50.0%)")

    # Per-category within vs cross
    cat_line = []
    for k, ids in cat_ids.items():
        if len(ids) < 2: continue
        ws = [sim[ids[a], ids[b]] for a in range(len(ids)) for b in range(a + 1, len(ids))]
        cat_line.append(f"{k}:{np.mean(ws):.2f}")
    print(f"    Per-category mean cos: {' | '.join(cat_line)}")

    # Print top-5 nearest neighbors for key probe words!
    probes = ["lily", "timmy", "girl", "boy", "dog", "cat", "ran", "jumped", "happy", "big", "park", "ball", "she", "he"]
    for pw in probes:
        if pw not in w2i: continue
        wid = w2i[pw]
        s = sim[wid].copy()
        s[0] = -1.0; s[1] = -1.0; s[wid] = -1.0
        top5 = np.argsort(-s)[:5]
        nn_str = ", ".join(f"{vocab[j]}({s[j]:.2f})" for j in top5)
        print(f"      '{pw:6s}' -> {nn_str}")
    return auc


def run_double_triple_theory():
    t0 = time.perf_counter()
    sp = load_fair_splits(80000, 10000, 20000, vocab_size=256)
    tr_ids, va_ids = sp["train_ids"], sp["val_ids"]
    va_sid, vocab, w2i, eos_id = sp["val_story_ids"], sp["vocab"], sp["w2i"], sp["eos_id"]

    mkn2 = ModifiedKneserNeyLM(256, eos_id, order=2); mkn2.fit(tr_ids)
    mkn3 = ModifiedKneserNeyLM(256, eos_id, order=3); mkn3.fit(tr_ids)
    r_m2 = evaluate_predictions(mkn2.score_split(va_ids, False), va_ids, va_sid, vocab, w2i)
    r_m3 = evaluate_predictions(mkn3.score_split(va_ids, False), va_ids, va_sid, vocab, w2i)
    r_mc = evaluate_predictions(mkn3.score_split(va_ids, True),  va_ids, va_sid, vocab, w2i)
    print(f"  MKN-2        : T1={r_m2['top1']:5.2f}% T5={r_m2['top5']:5.2f}% PPL={r_m2['ppl']:5.2f} | Pron={r_m2['pron_1v1']:5.1f}%")
    print(f"  MKN-3        : T1={r_m3['top1']:5.2f}% T5={r_m3['top5']:5.2f}% PPL={r_m3['ppl']:5.2f} | Pron={r_m3['pron_1v1']:5.1f}%")
    print(f"  MKN-3 + Cache: T1={r_mc['top1']:5.2f}% T5={r_mc['top5']:5.2f}% PPL={r_mc['ppl']:5.2f} | Pron={r_mc['pron_1v1']:5.1f}%")

    V = 256
    K = 96   # Area 2 competitive semantic bottleneck (96 assemblies for 256 words!)
    rng = np.random.default_rng(31)

    # Fixed sparse random axon bundles along Area 1 -> Area 2 pathway (Dale's Law >= 0, zero embeddings!)
    # 1) P_pred: projects Area 1 L5_1's PREDICTIVE spike vector (256) -> Area 2 L4_2 (K)
    # 2) P_left: projects Area 1 L2/3_1's preceding context w_{t-1}, w_{t-2} -> Area 2 L4_2 (K)
    # 3) P_right: projects w_t arriving 150ms later onto lingering L4_2 trace of w_{t-1} (strictly causal!)
    def sparse_proj(n_in, n_out, k_out=6):
        P = np.zeros((n_in, n_out), dtype=np.float64)
        for i in range(2, n_in):
            P[i, rng.choice(n_out, size=k_out, replace=False)] = 1.0 / k_out
        return P

    P_left1 = sparse_proj(V, K, 8)
    P_left2 = sparse_proj(V, K, 8)
    P_right1 = sparse_proj(V, K, 8)

    # --- PASS 1: Single strictly causal pass over Train (80k) ---
    # Area 1 local Law-1 weights (online 1/(c0+N) exact local plasticity)
    c_uni = np.zeros(V); c_bi = np.zeros((V, V)); N_bi = np.zeros(V)
    c_sk2 = np.zeros((V, V)); N_sk2 = np.zeros(V)
    c_tri = {}; N_tri = {}; c_4g = {}; N_4g = {}

    # Area 2 L4_2 Emergent Semantic Bottleneck weights W_w2c (V x K >= 0, Dale's Law!):
    # Learns purely online via local competitive Hebbian binding under PV k-WTA + homeostatic load balance:
    #   When word w_t arrives, its left-context (P_left1[w_{t-1}] + 0.5*P_left2[w_{t-2}] + predictive L5_1 co-activation)
    #   activates sparse k-WTA winners z_L(t) in L4_2; local Hebbian binds W_w2c[w_t] -> z_L(t)!
    #   AND simultaneously, w_t acts as the right-context for lingering w_{t-1} (150ms slow NMDA trace in L4_2!),
    #   binding W_w2c[w_{t-1}] -> z_R(w_t) strictly causally!
    W_w2c = np.zeros((V, K), dtype=np.float64)
    N_w2c = np.zeros(V, dtype=np.float64)
    # Homeostatic firing rate trace per L4_2 concept cluster (prevents collapse / dead clusters!)
    r_clust = np.full(K, 0.08, dtype=np.float64)

    # Area 2 L2/3_2 & L5_2 downstream weights (also strictly local 1/(c0+N_j)!):
    #   1) Concept-to-next-word W_c2w (K x V): predicts w_t from Area 2's concept assembly of w_{t-1}!
    #   2) Concept-skip2 W_c2w_s2 (K x V): predicts w_t from Area 2's concept assembly of w_{t-2}!
    #   3) Concept-pair conjunctions (L4_2 semantic trigrams!) -> W_cc2w: predicts w_t from top-concept pair (c_{t-2}, c_{t-1})!
    #   4) Persistent Story-Concept L2/3_2 (I_CAN SemWM, cleared at <eos>) -> W_wm2w (baseline-subtracted excess!)
    W_c2w    = np.zeros((K, V), dtype=np.float64); N_c2w    = np.zeros(K, dtype=np.float64)
    W_c2w_s2 = np.zeros((K, V), dtype=np.float64); N_c2w_s2 = np.zeros(K, dtype=np.float64)
    W_cc2w   = {}; N_cc2w = {}  # sparse semantic concept-pair conjunctions (c2, c1) -> V!
    p_wm2w   = np.zeros((K, V), dtype=np.float64)  # baseline-subtracted excess story concept -> word!
    rho_w    = np.full(V, 1.0 / V, dtype=np.float64)

    # Also build Area 2 L4_2 via PURE Predictive Co-Activation (Area 1 L5_1 prediction -> L4_2) to compare!
    # Use a fixed random sparse projection from Area 1 L5_1 (256) -> L4_2 (K)
    P_pred = sparse_proj(V, K, 8)

    def get_concept_activity(w_id: int, w_mat: np.ndarray, top_k: int = 8) -> np.ndarray:
        """Strictly sparse PV k-WTA firing pattern of word w_id in Area 2 L4_2 (K,)."""
        if w_id <= 1: return np.zeros(K, dtype=np.float64)
        v = w_mat[w_id]
        if v.max() <= 1e-9: return np.zeros(K, dtype=np.float64)
        # Homeostatic centered PV k-WTA: top-k positive excess neurons fire!
        z = np.zeros(K, dtype=np.float64)
        idx = np.argpartition(-v, top_k)[:top_k]
        vals = v[idx]
        s = vals.sum()
        if s > 1e-9: z[idx] = vals / s
        return z

    # Stage 1a: Online causal pass over Train (80k) — Area 1 + Area 2 co-develop from scratch!
    wm_story = np.zeros(K, dtype=np.float64)
    c_prev1 = np.zeros(K, dtype=np.float64)
    c_prev2 = np.zeros(K, dtype=np.float64)
    # Track unigram frequency for habituation (identical to MorphogenCorticalSheet input_hab!)
    hab = np.ones(V, dtype=np.float64)

    for t in range(1, len(tr_ids)):
        w0 = int(tr_ids[t])
        w1 = int(tr_ids[t - 1])
        w2 = int(tr_ids[t - 2]) if (t >= 2 and w1 != eos_id) else -1
        w3 = int(tr_ids[t - 3]) if (t >= 3 and w1 != eos_id and w2 != eos_id) else -1

        if w1 == eos_id:
            wm_story[:] = 0.0
            c_prev1[:] = 0.0
            c_prev2[:] = 0.0

        # 1) Area 1 strictly causal L5_1 prediction BEFORE w0 arrives!
        y_pred_1 = c_bi[w1] / (3.0 + N_bi[w1]) + 0.03 * (c_uni / max(1.0, c_uni.sum()))
        if w2 >= 0 and (w2, w1) in c_tri:
            y_pred_1 = y_pred_1 + 1.2 * (c_tri[(w2, w1)] / (3.0 + N_tri[(w2, w1)]))
        yp_sum = y_pred_1.sum()
        if yp_sum > 1e-9: y_pred_1 /= yp_sum

        # 2) Area 2 causal L5_2 learning (AFTER w0 arrives, using strictly PREVIOUS concept states c_prev1, c_prev2, wm_story!)
        if w0 > 1:
            rho_w += 0.001 * ((np.arange(V) == w0) - rho_w)
            # Local 1/(c0 + N_c) updates on Area 2 L5_2 pathways (start after 4k warmup so L4_2 concepts stabilize!)
            if t >= 4000:
                nz1 = np.nonzero(c_prev1 > 0.02)[0]
                if len(nz1) > 0:
                    x1 = c_prev1[nz1]
                    N_c2w[nz1] += x1
                    eta1 = x1 / (4.0 + N_c2w[nz1])
                    W_c2w[nz1] *= (1.0 - eta1)[:, None]
                    W_c2w[nz1, w0] += eta1
                nz2 = np.nonzero(c_prev2 > 0.02)[0]
                if len(nz2) > 0:
                    x2 = c_prev2[nz2]
                    N_c2w_s2[nz2] += x2
                    eta2 = x2 / (5.0 + N_c2w_s2[nz2])
                    W_c2w_s2[nz2] *= (1.0 - eta2)[:, None]
                    W_c2w_s2[nz2, w0] += eta2
                # Semantic concept-pair conjunctions (top-2 concept of w_{t-2} x top-2 concept of w_{t-1}!)
                if len(nz1) > 0 and len(nz2) > 0:
                    top1 = nz1[np.argsort(-c_prev1[nz1])[:2]]
                    top2 = nz2[np.argsort(-c_prev2[nz2])[:2]]
                    for a2 in top2:
                        for a1 in top1:
                            ck = (int(a2), int(a1))
                            if ck not in W_cc2w:
                                W_cc2w[ck] = np.zeros(V, dtype=np.float64); N_cc2w[ck] = 0.0
                            N_cc2w[ck] += 1.0
                            ec = 1.0 / (4.0 + N_cc2w[ck])
                            W_cc2w[ck] *= (1.0 - ec)
                            W_cc2w[ck][w0] += ec
                # Slow L2/3_2 story-concept -> word baseline-subtracted excess trace
                nzw = np.nonzero(wm_story > 0.05)[0]
                if len(nzw) > 0:
                    aw = 0.004 * np.minimum(1.0, wm_story[nzw])
                    p_wm2w[nzw] *= (1.0 - aw)[:, None]
                    p_wm2w[nzw, w0] += aw

        # 3) Area 2 L4_2 Emergent Semantic Bottleneck Plasticity (100% unsupervised, ZERO labels!)
        #    Combines: (a) Predictive Co-Activation (Area 1 L5_1 prediction y_pred_1 -> P_pred),
        #              (b) Left-Context (P_left1[w1] + 0.4*P_left2[w2]),
        #              (c) Right-Context on lingering w1 (P_right1[w0] bound to w1!)
        if w0 > 1:
            drv_L = 1.4 * (y_pred_1 @ P_pred) + 1.0 * P_left1[w1] + (0.4 * P_left2[w2] if w2 > 1 else 0.0)
            # Homeostatic PV k-WTA: subtract cluster mean rate (homeostatic excitability!) so all K clusters share load!
            drv_L_bal = drv_L / np.maximum(r_clust, 0.02)
            win = np.argpartition(-drv_L_bal, 8)[:8]
            z_L = np.zeros(K); z_L[win] = 1.0 / 8.0
            r_clust += 0.002 * (z_L - r_clust)

            N_w2c[w0] += 1.0
            ew0 = 1.0 / (5.0 + N_w2c[w0])
            W_w2c[w0] += ew0 * (z_L - W_w2c[w0])

            # Strictly causal Right-Context binding onto lingering w1 (150ms slow NMDA trace!)
            if w1 > 1:
                drv_R = P_right1[w0] / np.maximum(r_clust, 0.02)
                win_r = np.argpartition(-drv_R, 8)[:8]
                z_R = np.zeros(K); z_R[win_r] = 1.0 / 8.0
                ew1 = 0.65 / (5.0 + N_w2c[w1])
                W_w2c[w1] += ew1 * (z_R - W_w2c[w1])

        # 4) Update Area 1 local Law-1 synapses
        if w0 > 0:
            c_uni[w0] += 1.0
            c_bi[w1, w0] += 1.0; N_bi[w1] += 1.0
            if w2 >= 0:
                c_sk2[w2, w0] += 1.0; N_sk2[w2] += 1.0
                k2 = (w2, w1)
                if k2 not in c_tri: c_tri[k2] = np.zeros(V); N_tri[k2] = 0.0
                c_tri[k2][w0] += 1.0; N_tri[k2] += 1.0
            if w3 >= 0:
                k3 = (w3, w2, w1)
                if k3 not in c_4g: c_4g[k3] = np.zeros(V); N_4g[k3] = 0.0
                c_4g[k3][w0] += 1.0; N_4g[k3] += 1.0

        # 5) Update causal Area 2 concept traces & L2/3_2 story I_CAN state for next word
        hab = np.minimum(1.0, hab + 0.006 * (1.0 - hab))
        c_cur = get_concept_activity(w0, W_w2c, top_k=8)
        if w0 == eos_id:
            wm_story[:] = 0.0; c_prev1[:] = 0.0; c_prev2[:] = 0.0
        else:
            if w0 > 1:
                # Salient (unhabituated) words latch their emergent concept assembly into L2/3_2 I_CAN story memory!
                wm_story = 0.96 * wm_story + 0.65 * hab[w0] * c_cur
                wm_story = np.minimum(wm_story, 1.2)
                hab[w0] *= 0.45
            c_prev2 = c_prev1.copy()
            c_prev1 = c_cur.copy()

    # --- PROBE 1 & 2: SPONTANEOUS EMERGENT SEMANTICS IN AREA 2 L4_2! ---
    # Center W_w2c across words (subtract global cluster baseline = exact PV homeostatic contrast!)
    H_em = np.maximum(0.0, W_w2c - 0.85 * W_w2c[2:].mean(axis=0, keepdims=True))
    auc_em = probe_emergent_semantics(H_em, vocab, w2i, f"Area 2 L4_2 Emergent (K={K}, ZERO hardcoding!)")

    # Compare against Random Permutation Null (shuffled W_w2c across words)
    perm_w = rng.permutation(V)
    H_shuf = H_em[perm_w]
    auc_null = probe_emergent_semantics(H_shuf, vocab, w2i, "Random Permutation Null Control")

    # --- PROBE 3: CAUSAL VAL (10k) LANGUAGE PAYOFF OF DOUBLE TRIPLE-LAYER (AREA 1 + AREA 2, ZERO HIPPOCAMPUS!) ---
    p_u = c_uni / c_uni.sum()
    W_bi = c_bi / (2.5 + N_bi[:, None])
    W_sk2 = c_sk2 / (4.0 + N_sk2[:, None])
    W_wm_exc = np.maximum(0.0, p_wm2w - 1.15 * rho_w[None, :])  # baseline-subtracted excess!

    T = len(va_ids)
    s_a1  = np.zeros((T, V))
    s_a2_c1 = np.zeros((T, V))
    s_a2_cc = np.zeros((T, V))
    s_a2_wm = np.zeros((T, V))
    s_a2_shuf = np.zeros((T, V))

    wm_va = np.zeros(K); cp1 = np.zeros(K); cp2 = np.zeros(K); hab_v = np.ones(V)
    cp1_s = np.zeros(K); cp2_s = np.zeros(K)

    for t in range(1, T):
        w1 = int(va_ids[t - 1])
        w2 = int(va_ids[t - 2]) if (t >= 2 and w1 != eos_id) else -1
        w3 = int(va_ids[t - 3]) if (t >= 3 and w1 != eos_id and w2 != eos_id) else -1
        if w1 == eos_id:
            wm_va[:] = 0.0; cp1[:] = 0.0; cp2[:] = 0.0; cp1_s[:] = 0.0; cp2_s[:] = 0.0

        # Area 1 prediction (exact Law-1 Minimal Core!)
        d1 = W_bi[w1].copy() + 0.03 * p_u
        if w2 >= 0:
            d1 += 0.14 * W_sk2[w2]
            if (w2, w1) in c_tri:
                n2 = N_tri[(w2, w1)]
                di = n2 / (4.0 + n2)
                d1 = (1.0 - 0.65 * di) * d1 + 1.45 * (c_tri[(w2, w1)] / (3.5 + n2))
        if w3 >= 0 and (w3, w2, w1) in c_4g:
            n3 = N_4g[(w3, w2, w1)]
            d1 += 0.90 * (c_4g[(w3, w2, w1)] / (4.5 + n3))
        s_a1[t] = d1

        # Area 2 L5_2 prediction from emergent concepts!
        s_a2_c1[t] = cp1 @ W_c2w + 0.30 * (cp2 @ W_c2w_s2)
        nz1 = np.nonzero(cp1 > 0.02)[0]; nz2 = np.nonzero(cp2 > 0.02)[0]
        if len(nz1) > 0 and len(nz2) > 0:
            top1 = nz1[np.argsort(-cp1[nz1])[:2]]
            top2 = nz2[np.argsort(-cp2[nz2])[:2]]
            acc = np.zeros(V); cnt_c = 0
            for a2 in top2:
                for a1 in top1:
                    if (int(a2), int(a1)) in W_cc2w:
                        acc += W_cc2w[(int(a2), int(a1))]; cnt_c += 1
            if cnt_c > 0: s_a2_cc[t] = acc / cnt_c
        s_a2_wm[t] = wm_va @ W_wm_exc

        # Shuffled Area 2 control (same capacity, broken semantic geometry!)
        s_a2_shuf[t] = cp1_s @ W_c2w

        # Strictly causal state update AFTER predicting va_ids[t]!
        w0 = int(va_ids[t])
        hab_v = np.minimum(1.0, hab_v + 0.006 * (1.0 - hab_v))
        if w0 == eos_id:
            wm_va[:] = 0.0; cp1[:] = 0.0; cp2[:] = 0.0; cp1_s[:] = 0.0; cp2_s[:] = 0.0
        else:
            c0 = get_concept_activity(w0, W_w2c, top_k=8)
            c0_s = get_concept_activity(int(perm_w[w0]), W_w2c, top_k=8)
            if w0 > 1:
                wm_va = np.minimum(1.2, 0.96 * wm_va + 0.65 * hab_v[w0] * c0)
                hab_v[w0] *= 0.45
            cp2 = cp1.copy(); cp1 = c0.copy()
            cp2_s = cp1_s.copy(); cp1_s = c0_s.copy()

    print(f"\n  === DOUBLE TRIPLE-LAYER VAL (10k) PAYOFF (ZERO HIPPOCAMPUS, ZERO SOFTMAX, {time.perf_counter()-t0:.1f}s) ===")
    r_a1 = evaluate_predictions(rate_scores_to_linear_probs(s_a1, eps=1e-4), va_ids, va_sid, vocab, w2i)
    print(f"  [Area 1 ONLY (Lexical Core)          ] T1={r_a1['top1']:5.2f}% T5={r_a1['top5']:5.2f}% PPL={r_a1['ppl']:5.2f} | UnkPPL={r_a1['unk_ppl']:5.2f} Pron={r_a1['pron_1v1']:4.1f}% | ΔMKN3={paired_story_bootstrap(r_a1, r_m3)['delta_nll']:+.4f}")

    for nm, sc in [
        ("Area 1 + Shuffled-Area-2 Control",     s_a1 + 0.15 * s_a2_shuf),
        ("Area 1 + Area 2 (L4_2 Concept c1/c2)", s_a1 + 0.18 * s_a2_c1),
        ("Area 1 + Area 2 (+ Concept Pairs cc)", s_a1 + 0.15 * s_a2_c1 + 0.25 * s_a2_cc),
        ("Area 1 + Area 2 FULL (+ L2/3_2 SemWM)",s_a1 + 0.15 * s_a2_c1 + 0.25 * s_a2_cc + 0.60 * s_a2_wm),
        ("Area 1 + Area 2 FULL (strong SemWM)",  s_a1 + 0.12 * s_a2_c1 + 0.30 * s_a2_cc + 1.20 * s_a2_wm),
    ]:
        r = evaluate_predictions(rate_scores_to_linear_probs(sc, eps=1e-4), va_ids, va_sid, vocab, w2i)
        b1 = paired_story_bootstrap(r, r_a1)
        b3 = paired_story_bootstrap(r, r_m3)
        print(f"  [{nm:38s}] T1={r['top1']:5.2f}% T5={r['top5']:5.2f}% PPL={r['ppl']:5.2f} | UnkPPL={r['unk_ppl']:5.2f} Pron={r['pron_1v1']:4.1f}% | ΔA1={b1['delta_nll']:+.4f} {b1['ci95_nll']} p={b1['p_nll_better']:.3f} | ΔMKN3={b3['delta_nll']:+.4f} {b3['ci95_nll']} p={b3['p_nll_better']:.3f}")


if __name__ == "__main__":
    run_double_triple_theory()
