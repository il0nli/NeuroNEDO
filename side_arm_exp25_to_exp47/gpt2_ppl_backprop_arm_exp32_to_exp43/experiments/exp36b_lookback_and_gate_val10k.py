"""Exp 36b (Fast Theory Verification — Isolated, Annotated, Reversible):
Closing the Pronoun & Long-Range Gap on Fair 80k -> Val (10k, 64 stories) BEFORE Metal HH Port.

Tests four strictly biological, ZERO-softmax, 100% Dale (W >= 0), ZERO-backprop, ZERO-weight-copying upgrades:
  - A0: Baseline Area 2 (Exp 36a 'none') + Local Per-Word Pool Gate g_v (SPEC_stage80_integrate.md)
  - A1: A0 + Fading-Trace L4_2 Echo (all lags update E) + Story-Entity State q_st -> L2/3_2 (conjunctive
        [active story entity x current syntax -> gendered pronoun] cells!)
  - A2: A1 + FIXED Time-Cell Lookback Control (iso-parameter unlearned recency over log-delay past h_m)
  - A3: A1 + LEARNED Time-Cell Lookback (Stage 82 faithfully Dale-ized, ZERO softmax: quadratic bump
        [1 - ((k - mu)/sg)^2]_+ with PV linear norm over delays [1,2,3,4,6,8,12,16,24,32,48,64], gentle lr=0.005)
  - A4: A1 + LEARNED Habituation-Gated Salient-Word Re-Input Attention (hh-beauty Word-Eater fixed:
        local synaptic depression hab[w] & baseline rate rho_base[w] gate buffer entry -> ZERO hardcoded
        stopwords; top-3 PV k-WTA re-inputs (e_m, h_m) into L2/3_2; ALL-slot local usefulness trains Wq & sal!)

Locked Test (20k) is NEVER touched here.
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
from experiments.exp32b_verify_ei_echo_hh_fi import fi_readout


def run_arm(
    mode: str,
    tr_ids: np.ndarray,
    va_ids: np.ndarray,
    va_sid: np.ndarray,
    vocab: list[str],
    w2i: dict[str, int],
    eos_id: int,
    p1_hh_val: np.ndarray,
    r_m3: dict,
):
    """mode in ('A0_none', 'A1_qst_trecho', 'A2_fixed_tc', 'A3_learned_tc', 'A4_salient_reinput')."""
    t0 = time.perf_counter()
    V, D, H = 256, 64, 256
    N_LAG = 4
    ALPHAS = np.array([0.50, 0.22, 0.08, 0.025], dtype=np.float32)
    N_TR = len(ALPHAS)
    DU = (N_LAG + N_TR) * D

    use_trecho_qst = (mode != "A0_none")
    use_tc = mode in ("A2_fixed_tc", "A3_learned_tc")
    use_sal = (mode == "A4_salient_reinput")

    # Log-spaced cortical/hippocampal Time-Cell delays (Stage 82)
    DELAYS = np.array([1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64], dtype=np.int32)
    NDL = len(DELAYS)
    RING_L = 72
    K_IDX = np.arange(NDL, dtype=np.float32)

    # Salient-word re-input buffer (24 novel/non-habituated story words)
    M_SAL = 24
    K_TOP = 3

    # Precompute fading-trace echo weights for past 32 words (local eligibility trace per lag!)
    K_HIST = 32
    TW = np.zeros((K_HIST, N_TR), dtype=np.float32)
    for ti in range(N_TR):
        al = ALPHAS[ti]
        for k in range(K_HIST):
            TW[k, ti] = al * ((1.0 - al) ** k)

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

    # Story-entity state q_st -> L2/3_2 synapses (Dale >= 0, gentle zero-start!)
    Wsp = np.zeros((H, V), np.float32); Wsm = np.zeros((H, V), np.float32)
    vWs = np.full_like(Wsp, 1e-3)

    # Time-Cell Lookback synapses (Dale >= 0, zero-start reciprocal feedback!)
    Wrp = np.zeros((H, H), np.float32); Wrm = np.zeros((H, H), np.float32)
    BWrp = np.zeros((H, H), np.float32); BWrm = np.zeros((H, H), np.float32)
    vWr = np.full_like(Wrp, 1e-3)
    # Selector cells (INDEX mu, BREADTH sg) — strictly Dale E/I pairs!
    amu_p = np.zeros(H, np.float32); amu_m = np.zeros(H, np.float32)
    asg_p = np.zeros(H, np.float32); asg_m = np.zeros(H, np.float32)
    bmu = np.float32(-0.4)   # starts near delay index ~4 (~6 words)
    bsg = np.float32(0.0)    # starts moderate breadth ~2.2

    # Salient-Word Re-Input Attention synapses (Dale >= 0, zero-start feedback!)
    Waep = np.zeros((H, D), np.float32); Waem = np.zeros((H, D), np.float32)
    BWaep = np.zeros((H, D), np.float32); BWaem = np.zeros((H, D), np.float32)
    vWae = np.full_like(Waep, 1e-3)
    Wahp = np.zeros((H, H), np.float32); Wahm = np.zeros((H, H), np.float32)
    BWahp = np.zeros((H, H), np.float32); BWahm = np.zeros((H, H), np.float32)
    vWah = np.full_like(Wahp, 1e-3)
    Wqp = rng.uniform(0.0, 0.04, (D, H)).astype(np.float32)
    Wqm = rng.uniform(0.0, 0.04, (D, H)).astype(np.float32)
    vWq = np.full_like(Wqp, 1e-3)
    sal = np.full(V, 0.25, np.float32); sal[:2] = 0.0

    # Stiffness + slow plasticity recovery (VLEAK = 50k)
    vE = np.full_like(Ep, 1e-4); vW = np.full_like(Wp, 1e-4); vQ = np.full_like(Qp, 1e-4)
    vc = np.full_like(cp, 1e-4); vb = np.full_like(bp, 1e-4)
    rec_f = np.float32(1.0 - 1.0 / 50000.0)

    # Learned Story-Return Drive + Story-Entity Association
    ret_rate = np.full(V, 0.01, np.float32); rho_base = np.full(V, 1.0 / V, np.float32)
    w_ret_p2 = np.full(V, 0.25, np.float32); p_st_assoc = np.zeros((V, V), np.float32)

    # Local Per-Word Pool Gate g_v (SPEC_stage80_integrate.md: one local synapse per output cell v!)
    # Trained strictly locally during training using fast online Area 1 proxy p1_online; frozen at Val!
    g_pool = np.full(V, 0.50, dtype=np.float32)
    c_uni_tr = np.ones(V, np.float32)
    c_bi_tr = np.zeros((V, V), np.float32); N_bi_tr = np.zeros(V, np.float32)
    c_tri_tr = {}

    lr = np.float32(0.025)
    lr_qs = np.float32(0.012)
    lr_ret = np.float32(0.005)   # Stage-82 gentle retrieval rate!
    lr_sel = np.float32(0.04)
    lr_q_att = np.float32(0.010)
    echo_sc = np.float32(0.35)
    eps_pv = np.float32(0.002)

    def run_pass(ids: np.ndarray, do_learn: bool):
        nonlocal Ep, Em, Wp, Wm, BWp, BWm, Qp, Qm, BQp, BQm, cp, cm, bp, bm
        nonlocal Wsp, Wsm, vWs, Wrp, Wrm, BWrp, BWrm, vWr, amu_p, amu_m, asg_p, asg_m, bmu, bsg
        nonlocal Waep, Waem, BWaep, BWaem, vWae, Wahp, Wahm, BWahp, BWahm, vWah, Wqp, Wqm, vWq, sal
        nonlocal vE, vW, vQ, vc, vb, ret_rate, rho_base, w_ret_p2, p_st_assoc, g_pool

        T = len(ids)
        p2_base_arr = np.zeros((T, V), dtype=np.float64)
        p2_st_arr = np.zeros((T, V), dtype=np.float64)

        hist = np.full(K_HIST, -1, np.int32)
        tr_p = np.zeros((N_TR, D), np.float32); tr_m = np.zeros((N_TR, D), np.float32)
        q_st = np.zeros(V, np.float32); hab = np.ones(V, np.float32)
        u_net = np.zeros(DU, np.float32)

        # Time-cell ring buffer of past h
        ring_h = np.zeros((RING_L, H), np.float32)
        rpos = 0; npos = 0
        tc_mu_sum = 0.0; tc_sg_sum = 0.0; tc_cnt = 0

        # Salient-word buffer (only non-habituated novel words!)
        sal_w = np.full(M_SAL, -1, np.int32)
        sal_t = np.zeros(M_SAL, np.int32)
        sal_h = np.zeros((M_SAL, H), np.float32)
        sal_n = 0
        att_examples = []
        sal_admitted = 0; sal_total = 0

        if not do_learn:
            W_st_exc = np.maximum(0.0, p_st_assoc - 1.15 * rho_base[None, :])
            W_net_ev = Wp - Wm; Q_net_ev = Qp - Qm; Ws_net_ev = Wsp - Wsm
            Wr_net_ev = Wrp - Wrm; Wae_net_ev = Waep - Waem; Wah_net_ev = Wahp - Wahm
            Wq_net_ev = Wqp - Wqm
            c_net_ev = cp - cm; b_net_ev = bp - bm; E_net_ev = Ep - Em
            amu_ev = amu_p - amu_m; asg_ev = asg_p - asg_m

        prev_h = np.zeros(H, np.float32)
        prev_w = -1

        for t in range(1, T):
            w1 = int(ids[t - 1]); w0 = int(ids[t])
            if w1 == eos_id:
                hist[:] = -1; tr_p[:] = 0.0; tr_m[:] = 0.0; q_st[:] = 0.0
                rpos = 0; npos = 0; sal_w[:] = -1; sal_n = 0
                prev_h[:] = 0.0; prev_w = -1
            else:
                # Commit previous word's hidden state into salient buffer if novel/unhabituated!
                if use_sal and prev_w > 1:
                    sal_total += 1
                    # Local novelty gate: own synaptic depression * inverse baseline rate (ZERO stopwords!)
                    nov = float(hab[prev_w]) / (1.0 + 55.0 * float(rho_base[prev_w]))
                    if nov > 0.28:
                        sal_admitted += 1
                        sal_w[1:] = sal_w[:-1]; sal_w[0] = prev_w
                        sal_t[1:] = sal_t[:-1]; sal_t[0] = t - 1
                        sal_h[1:] = sal_h[:-1]; sal_h[0] = prev_h
                        sal_n = min(M_SAL, sal_n + 1)

                hist[1:] = hist[:-1]; hist[0] = w1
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

            E_cur = (Ep - Em) if do_learn else E_net_ev
            u_net[:] = 0.0
            for k in range(N_LAG):
                wk = int(hist[k])
                if wk > 1: u_net[k * D : (k + 1) * D] = E_cur[wk]
            u_net[N_LAG * D :] = (tr_p - tr_m).reshape(-1)

            # Pass 1: base L2/3_2 drive from lags + fading traces (+ q_st story-entity state!)
            if do_learn:
                a_h = (Wp - Wm) @ u_net + (cp - cm)
                if use_trecho_qst:
                    nz_q = np.nonzero(q_st > 0.05)[0]
                    if len(nz_q) > 0:
                        a_h = a_h + ((Wsp[:, nz_q] - Wsm[:, nz_q]) @ q_st[nz_q])
            else:
                a_h = W_net_ev @ u_net + c_net_ev
                if use_trecho_qst:
                    nz_q = np.nonzero(q_st > 0.05)[0]
                    if len(nz_q) > 0:
                        a_h = a_h + (Ws_net_ev[:, nz_q] @ q_st[nz_q])
            h1 = np.clip(0.5 + a_h, 0.0, 1.0)

            # Pass 2: Lookback / Salient-Word Re-Input into L2/3_2 (ZERO SOFTMAX!)
            rr_tc = None; wk_tc = None; nav_tc = 0; mu_tc = 0.0; sg_tc = 2.0; s1_tc = 0.5; s2_tc = 0.5
            u_ae = None; u_ah = None; sl_ids = None; sl_E = None; sl_H = None; sl_dec = None; a_att = None

            if use_tc and npos > 0:
                nav_tc = int(np.searchsorted(DELAYS, npos, side="right"))
                if nav_tc > 0:
                    if mode == "A2_fixed_tc":
                        mu_tc = 4.0; sg_tc = 2.5
                    else:
                        a1 = float(bmu + ((amu_p - amu_m) if do_learn else amu_ev) @ h1)
                        a2 = float(bsg + ((asg_p - asg_m) if do_learn else asg_ev) @ h1)
                        # Bounded piecewise-linear selector firing rates (ZERO exp / ZERO softmax!)
                        s1_tc = float(np.clip(0.5 + 0.25 * a1, 0.02, 0.98))
                        s2_tc = float(np.clip(0.5 + 0.25 * a2, 0.02, 0.98))
                        mu_tc = (NDL - 1) * s1_tc
                        sg_tc = 0.8 + 3.2 * s2_tc
                    # Quadratic local bump receptive field + PV linear normalization (ZERO softmax!)
                    dist = (K_IDX[:nav_tc] - mu_tc) / sg_tc
                    raw_w = np.maximum(0.0, 1.0 - dist * dist) + 0.02
                    wk_tc = raw_w / float(raw_w.sum())
                    idxs = (rpos - DELAYS[:nav_tc]) % RING_L
                    rr_tc = wk_tc @ ring_h[idxs]
                    a_h_tot = a_h + (((Wrp - Wrm) @ rr_tc) if do_learn else (Wr_net_ev @ rr_tc))
                    if not do_learn:
                        tc_mu_sum += mu_tc; tc_sg_sum += sg_tc; tc_cnt += 1
                else:
                    a_h_tot = a_h
            elif use_sal and sal_n > 0:
                # Filter to salient words at least 3 tokens ago (past immediate bigram/trigram)
                ages = t - sal_t[:sal_n]
                valid = ages >= 3
                if np.any(valid):
                    vidx = np.nonzero(valid)[0]
                    sl_ids = sal_w[vidx]
                    sl_E = E_cur[sl_ids]      # [L, D]
                    sl_H = sal_h[vidx]        # [L, H]
                    sl_dec = np.exp(-ages[vidx].astype(np.float32) / 64.0)
                    q_att = ((Wqp - Wqm) @ h1) if do_learn else (Wq_net_ev @ h1)
                    sc_raw = np.maximum(0.0, sl_E @ q_att + sal[sl_ids]) * sl_dec
                    L = len(sl_ids)
                    k_use = min(K_TOP, L)
                    top_i = np.argpartition(-sc_raw, k_use - 1)[:k_use]
                    a_att = np.zeros(L, np.float32)
                    tv = sc_raw[top_i]
                    s_tv = float(tv.sum())
                    if s_tv > 1e-6:
                        a_att[top_i] = tv / s_tv
                    else:
                        a_att[top_i] = 1.0 / k_use
                    u_ae = a_att @ sl_E
                    u_ah = a_att @ sl_H
                    if do_learn:
                        a_h_tot = a_h + (Waep - Waem) @ u_ae + (Wahp - Wahm) @ u_ah
                    else:
                        a_h_tot = a_h + Wae_net_ev @ u_ae + Wah_net_ev @ u_ah
                        if len(att_examples) < 10 and vocab[w0] in ("she", "he", "her", "his"):
                            order = top_i[np.argsort(-a_att[top_i])]
                            picked = [(vocab[int(sl_ids[j])], int(ages[vidx[j]]), round(float(a_att[j]), 2)) for j in order]
                            att_examples.append((vocab[w1], vocab[w0], picked))
                else:
                    a_h_tot = a_h
            else:
                a_h_tot = a_h

            h = np.clip(0.5 + a_h_tot, 0.0, 1.0)
            if use_tc:
                ring_h[rpos % RING_L] = h
                rpos += 1; npos += 1
            prev_h = h; prev_w = w1

            # Pool 2 readout (quadratic noisy HH f-I, ZERO softmax!)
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
                # 1. Local Per-Word Pool Gate g_pool[w0] update (only cell w0 compares its Pool 1 vs Pool 2!)
                # Online fast Area 1 proxy p1_y (unigram + bigram + trigram Law-1)
                p1_u = float(c_uni_tr[w0] / c_uni_tr.sum())
                p1_y = p1_u
                if w1 >= 0 and N_bi_tr[w1] > 0:
                    p1_bi = float((c_bi_tr[w1, w0] + 2.5 * p1_u) / (N_bi_tr[w1] + 2.5))
                    p1_y = p1_bi
                    w2 = int(hist[1])
                    if w2 >= 0:
                        k2 = (w2, w1)
                        d3 = c_tri_tr.get(k2)
                        if d3 is not None:
                            n3 = d3.get(-1, 0.0)
                            c3 = d3.get(w0, 0.0)
                            p1_y = float((c3 + 1.5 * p1_bi) / (n3 + 1.5))
                if t > 5000:
                    p2_y = float(p2_st[w0])
                    g_pool[w0] = float(np.clip(g_pool[w0] + 0.03 * (p2_y - p1_y) / (p2_y + p1_y + 1e-6), 0.08, 0.92))
                c_uni_tr[w0] += 1.0
                if w1 >= 0:
                    c_bi_tr[w1, w0] += 1.0; N_bi_tr[w1] += 1.0
                    w2 = int(hist[1])
                    if w2 >= 0:
                        k2 = (w2, w1)
                        d3 = c_tri_tr.get(k2)
                        if d3 is None:
                            c_tri_tr[k2] = {-1: 1.0, w0: 1.0}
                        else:
                            d3[-1] += 1.0; d3[w0] = d3.get(w0, 0.0) + 1.0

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

                # Update q_st -> L2/3_2 synapses
                if use_trecho_qst and len(nz_st) > 0:
                    gWs = np.outer(dh, q_st[nz_st])
                    vWs[:, nz_st] = vWs[:, nz_st] * rec_f + gWs * gWs
                    dWs = lr_qs * gWs / (np.sqrt(vWs[:, nz_st]) + 1e-3)
                    Wsp[:, nz_st] += np.maximum(0.0, dWs); Wsm[:, nz_st] += np.maximum(0.0, -dWs)
                    mn = np.minimum(Wsp[:, nz_st], Wsm[:, nz_st]); Wsp[:, nz_st] -= mn; Wsm[:, nz_st] -= mn

                # Update Time-Cell Lookback (gentle lr_ret = 0.005, local delay usefulness!)
                if use_tc and rr_tc is not None:
                    gr = dh @ (BWrp - BWrm)   # echo through ZERO-START BWrp, BWrm!
                    gWr = np.outer(dh, rr_tc); vWr = vWr * rec_f + gWr * gWr
                    dWr = lr_ret * gWr / (np.sqrt(vWr) + 1e-3)
                    Wrp += np.maximum(0.0, dWr); Wrm += np.maximum(0.0, -dWr); mn = np.minimum(Wrp, Wrm); Wrp -= mn; Wrm -= mn
                    BWrp += np.maximum(0.0, dWr); BWrm += np.maximum(0.0, -dWr); bmn = np.minimum(BWrp, BWrm); BWrp -= bmn; BWrm -= bmn
                    if mode == "A3_learned_tc":
                        idxs_u = (rpos - 1 - DELAYS[:nav_tc]) % RING_L
                        u_k = ring_h[idxs_u] @ gr   # [nav_tc] usefulness of each delay!
                        u_bar = float(wk_tc @ u_k)
                        adv = u_k - u_bar
                        # Local shift of INDEX mu and BREADTH sg toward useful delays!
                        k_arr = K_IDX[:nav_tc]
                        dm = float(np.sum(wk_tc * adv * (k_arr - mu_tc)) / (sg_tc * sg_tc))
                        ds = float(np.sum(wk_tc * adv * ((k_arr - mu_tc) ** 2 - sg_tc * sg_tc * 0.35)) / (sg_tc ** 3))
                        g1 = float(np.clip(lr_sel * dm * (NDL - 1) * 0.25, -0.05, 0.05))
                        g2 = float(np.clip(lr_sel * ds * 3.2 * 0.25, -0.05, 0.05))
                        d_amu = g1 * h1; d_asg = g2 * h1
                        amu_p += np.maximum(0.0, d_amu); amu_m += np.maximum(0.0, -d_amu); mn = np.minimum(amu_p, amu_m); amu_p -= mn; amu_m -= mn
                        asg_p += np.maximum(0.0, d_asg); asg_m += np.maximum(0.0, -d_asg); mn = np.minimum(asg_p, asg_m); asg_p -= mn; asg_m -= mn
                        bmu = np.float32(np.clip(bmu + g1, -2.0, 2.0))
                        bsg = np.float32(np.clip(bsg + g2, -2.0, 2.0))

                # Update Salient-Word Re-Input Attention (ALL-slot usefulness, gentle lr_ret = 0.005!)
                if use_sal and u_ae is not None:
                    g_ae = dh @ (BWaep - BWaem)
                    g_ah = dh @ (BWahp - BWahm)
                    gWae = np.outer(dh, u_ae); vWae = vWae * rec_f + gWae * gWae
                    dWae = lr_ret * gWae / (np.sqrt(vWae) + 1e-3)
                    Waep += np.maximum(0.0, dWae); Waem += np.maximum(0.0, -dWae); mn = np.minimum(Waep, Waem); Waep -= mn; Waem -= mn
                    BWaep += np.maximum(0.0, dWae); BWaem += np.maximum(0.0, -dWae); bmn = np.minimum(BWaep, BWaem); BWaep -= bmn; BWaem -= bmn

                    gWah = np.outer(dh, u_ah); vWah = vWah * rec_f + gWah * gWah
                    dWah = lr_ret * gWah / (np.sqrt(vWah) + 1e-3)
                    Wahp += np.maximum(0.0, dWah); Wahm += np.maximum(0.0, -dWah); mn = np.minimum(Wahp, Wahm); Wahp -= mn; Wahm -= mn
                    BWahp += np.maximum(0.0, dWah); BWahm += np.maximum(0.0, -dWah); bmn = np.minimum(BWahp, BWahm); BWahp -= bmn; BWahm -= bmn

                    # Local usefulness across ALL salient slots in buffer (fixes Exp 36a top-k dead-zone bug!)
                    use_m = (sl_E @ g_ae) + (sl_H @ g_ah)
                    adv = (use_m - float(use_m.mean())) * sl_dec
                    np.add.at(sal, sl_ids, 0.015 * adv)
                    sal[:] = np.clip(sal, 0.0, 2.5); sal[:2] = 0.0
                    q_tgt = adv @ sl_E
                    gWq = np.outer(q_tgt, h1); vWq = vWq * rec_f + gWq * gWq
                    dWq = lr_q_att * gWq / (np.sqrt(vWq) + 1e-3)
                    Wqp += np.maximum(0.0, dWq); Wqm += np.maximum(0.0, -dWq); mn = np.minimum(Wqp, Wqm); Wqp -= mn; Wqm -= mn

                # Local echo to L4_2 and W update
                gu = dh @ (BWp - BWm)
                gW = np.outer(dh, u_net); vW = vW * rec_f + gW * gW; dW = lr * gW / (np.sqrt(vW) + 1e-5)
                Wp += np.maximum(0.0, dW); Wm += np.maximum(0.0, -dW); mn = np.minimum(Wp, Wm); Wp -= mn; Wm -= mn
                BWp += np.maximum(0.0, dW); BWm += np.maximum(0.0, -dW); bmn = np.minimum(BWp, BWm); BWp -= bmn; BWm -= bmn

                vc = vc * rec_f + dh * dh; dc = lr * dh / (np.sqrt(vc) + 1e-5)
                cp += np.maximum(0.0, dc); cm += np.maximum(0.0, -dc); cmn = np.minimum(cp, cm); cp -= cmn; cm -= cmn

                if not use_trecho_qst:
                    for k in range(N_LAG):
                        wk = int(hist[k])
                        if wk > 1:
                            ge = gu[k * D : (k + 1) * D]; vE[wk] = vE[wk] * rec_f + ge * ge
                            de = lr * ge / (np.sqrt(vE[wk]) + 1e-5)
                            Ep[wk] += np.maximum(0.0, de); Em[wk] += np.maximum(0.0, -de); mn = np.minimum(Ep[wk], Em[wk]); Ep[wk] -= mn; Em[wk] -= mn
                else:
                    # Fading-trace echo back to ALL recent words (Stage 79/80!)
                    gu_tr = gu[N_LAG * D :].reshape(N_TR, D)
                    valid_k = np.nonzero(hist > 1)[0]
                    if len(valid_k) > 0:
                        ge_all = TW[valid_k] @ gu_tr  # [len(valid_k), D]
                        for idx_k, k in enumerate(valid_k):
                            wk = int(hist[k])
                            ge = ge_all[idx_k] + (gu[k * D : (k + 1) * D] if k < N_LAG else 0.0)
                            vE[wk] = vE[wk] * rec_f + ge * ge
                            de = lr * ge / (np.sqrt(vE[wk]) + 1e-5)
                            Ep[wk] += np.maximum(0.0, de); Em[wk] += np.maximum(0.0, -de); mn = np.minimum(Ep[wk], Em[wk]); Ep[wk] -= mn; Em[wk] -= mn

        info = {
            "tc_mu": tc_mu_sum / max(1, tc_cnt),
            "tc_sg": tc_sg_sum / max(1, tc_cnt),
            "sal_pct": 100.0 * sal_admitted / max(1, sal_total),
            "att_examples": att_examples,
        }
        return p2_base_arr, p2_st_arr, info

    run_pass(tr_ids, do_learn=True)
    p2_b, p2_st, info = run_pass(va_ids, do_learn=False)

    # 1. Pool 2 alone
    r_p1b = evaluate_predictions(p2_st, va_ids, va_sid, vocab, w2i)
    # 2. Fixed 0.50/0.50 Two-Pool
    p_fix = 0.50 * p1_hh_val + 0.50 * p2_st
    r_fix = evaluate_predictions(p_fix, va_ids, va_sid, vocab, w2i)
    # 3. Local Per-Word Learned Gate g_pool (PV linear normalized!)
    p_g = (1.0 - g_pool[None, :]) * p1_hh_val + g_pool[None, :] * p2_st
    p_g[:, 0] = 0.0
    p_g = p_g / np.maximum(p_g.sum(axis=1, keepdims=True), 1e-12)
    r_gate = evaluate_predictions(p_g, va_ids, va_sid, vocab, w2i)

    b_fix = paired_story_bootstrap(r_fix, r_m3)
    b_gate = paired_story_bootstrap(r_gate, r_m3)
    print(
        f"  [{mode:18s}] ({time.perf_counter()-t0:4.1f}s) | P1b: PPL={r_p1b['ppl']:5.2f} Pron={r_p1b['pron_1v1']:5.1f}% Name={r_p1b['name_auc']:4.1f}% | "
        f"Fix50: PPL={r_fix['ppl']:5.2f} Pron={r_fix['pron_1v1']:5.1f}% | "
        f"Gate_gv: T1={r_gate['top1']:5.2f}% T5={r_gate['top5']:5.2f}% PPL={r_gate['ppl']:5.2f} Pron={r_gate['pron_1v1']:5.1f}% Name={r_gate['name_auc']:4.1f}% | "
        f"ΔMKN3={b_gate['delta_nll']:+.4f} p={b_gate['p_nll_better']:.3f}"
    )
    if mode == "A0_none":
        g_hi = [(vocab[i], round(float(g_pool[i]), 2)) for i in np.argsort(-g_pool)[:12]]
        g_lo = [(vocab[i], round(float(g_pool[i]), 2)) for i in np.argsort(g_pool[2:])[:10] + 2]
        print("    Learned g_v (highest -> trusts Pool 2):", g_hi)
        print("    Learned g_v (lowest  -> trusts Pool 1):", g_lo)
    if mode == "A3_learned_tc":
        print(f"    Learned Time-Cell selector on Val: mean_idx={info['tc_mu']:.2f} (~lag {DELAYS[min(NDL-1, int(round(info['tc_mu'])))]}), mean_sg={info['tc_sg']:.2f}")
    if mode == "A4_salient_reinput":
        print(f"    Novelty-gated buffer admission: {info['sal_pct']:.1f}% of words admitted (auto-skips function words!)")
        top_sal = np.argsort(-sal)[:12]
        print("    Highest learned salience:", [(vocab[i], round(float(sal[i]), 2)) for i in top_sal])
        print("    Sample Val pronoun re-input picks (prev_w -> target_pronoun : [(word, age, wt), ...]):")
        for pw, tw, pk in info["att_examples"][:8]:
            print(f"      '{pw}' -> '{tw}': {pk}")
    return r_p1b, r_fix, r_gate


def main():
    sp = load_fair_splits(80000, 10000, 20000, vocab_size=256)
    tr_ids, va_ids = sp["train_ids"], sp["val_ids"]
    va_sid, vocab, w2i, eos_id = sp["val_story_ids"], sp["vocab"], sp["w2i"], sp["eos_id"]

    mkn3 = ModifiedKneserNeyLM(256, eos_id, order=3); mkn3.fit(tr_ids)
    r_m3 = evaluate_predictions(mkn3.score_split(va_ids, False), va_ids, va_sid, vocab, w2i)

    z_a1 = np.load("results/exp33_area1_cache_80k_10k.npz")
    p1_hh = rate_scores_to_linear_probs(z_a1["rs_p1_val"].astype(np.float32), eps=0.015)

    print("=" * 165)
    print("EXP 36b: LOCAL PER-WORD GATE + STORY-ENTITY q_st->L2/3_2 + LEARNED TIME-CELL vs SALIENT-WORD RE-INPUT ATTENTION — FAIR VAL (10k)")
    print("=" * 165)

    res = {}
    for mode in ("A0_none", "A1_qst_trecho", "A2_fixed_tc", "A3_learned_tc", "A4_salient_reinput"):
        res[mode] = run_arm(mode, tr_ids, va_ids, va_sid, vocab, w2i, eos_id, p1_hh, r_m3)

    print("\n  === PAIRED STORY BOOTSTRAP COMPARISONS (Fair Val 10k, 64 stories) ===")
    pairs = [
        ("A0 Gate_gv vs A0 Fix50 (Per-Word Gate alone)", res["A0_none"][2], res["A0_none"][1]),
        ("A1 vs A0 (q_st->L2/3_2 + Fading-Trace Echo)",  res["A1_qst_trecho"][2], res["A0_none"][2]),
        ("A3 Learned TC vs A1 (No Lookback)",            res["A3_learned_tc"][2], res["A1_qst_trecho"][2]),
        ("A3 Learned TC vs A2 (Fixed TC Control)",       res["A3_learned_tc"][2], res["A2_fixed_tc"][2]),
        ("A4 Salient Re-Input vs A1 (No Lookback)",      res["A4_salient_reinput"][2], res["A1_qst_trecho"][2]),
        ("A4 Salient Re-Input vs A2 (Fixed TC Control)", res["A4_salient_reinput"][2], res["A2_fixed_tc"][2]),
        ("A4 Pool 2 alone vs A1 Pool 2 alone",           res["A4_salient_reinput"][0], res["A1_qst_trecho"][0]),
        ("A3 Pool 2 alone vs A1 Pool 2 alone",           res["A3_learned_tc"][0], res["A1_qst_trecho"][0]),
    ]
    for label, ra, rb in pairs:
        b = paired_story_bootstrap(ra, rb)
        print(f"    {label:48s}: ΔNLL={b['delta_nll']:+.4f} {b['ci95_nll']} p={b['p_nll_better']:.3f} | ΔT1={b['delta_top1_pp']:+.2f}pp")


if __name__ == "__main__":
    main()
