"""Exp 32b (Fast 30s Verification — Isolated Transfer from Parallel Arm Stages 79-80):
100% Dale-Constrained E/I-Balanced (all W+, W-, Q+, Q-, BQ+, BQ- >= 0), ZERO-Softmax (HH f-I),
Two-Phase Local Echo Area 2 + Two-Pool Linear Readout + Learned Story-Return Drive on Fair Val (10k).

ANNOTATION: New isolated, reversible file diagnosing Exp 32a's single-sign (E-only) collapse (P1 = 88.94)
and testing true cortical E/I balance (direct E+ >= 0 minus disynaptic I- >= 0, van Vreeswijk & Sompolinsky
1996) + realistic HH f-I readout (ZERO softmax!) + zero-start reciprocal feedback (no weight copying!).
NO edits to existing files; Locked Test (20k) untouched.
"""
import time
import numpy as np
from hh_cortex_lm.benchmark import (
    load_fair_splits,
    ModifiedKneserNeyLM,
    evaluate_predictions,
    paired_story_bootstrap,
)
from experiments.exp31a_verify_emergent_semantics import probe_emergent_semantics


def fi_readout(net_i: np.ndarray, mode: str, eps: float = 0.002) -> tuple[np.ndarray, np.ndarray]:
    """Biophysical HH f-I firing rate (ZERO softmax!) -> divisive PV linear normalization."""
    if mode == "relu":
        r = np.maximum(0.0, net_i)
    elif mode == "relu2":
        # Supralinear power-law f-I of noisy cortical pyramidal cells (Miller & Troyer 2002: r ~ [I]_+^2)
        z = np.maximum(0.0, net_i)
        r = z * z
    elif mode == "noisy_hh":
        # Smooth noisy-membrane HH f-I (subthreshold tail + linear above threshold, ZERO softmax!)
        # r(I) = log(1 + exp(I))^2 / Z -> smooth, strictly positive, non-saturating thresholded f-I
        z = np.clip(net_i, -12.0, 20.0)
        sp = np.log1p(np.exp(z))
        r = sp * sp
    else:
        raise ValueError(mode)
    r[0] = 0.0
    p = (r + eps) / (float(r.sum()) + eps * (len(r) - 1))
    p[0] = 0.0
    return r, p


def run_experiment(fi_mode: str, tr_ids, va_ids, va_sid, vocab, w2i, eos_id, r_m3):
    t0 = time.perf_counter()
    V = 256
    D = 64
    H = 256
    N_LAG = 4
    ALPHAS = np.array([0.50, 0.22, 0.08, 0.025], dtype=np.float32)
    N_TR = len(ALPHAS)
    DU = (N_LAG + N_TR) * D  # 512

    rng = np.random.default_rng(32)
    # 100% Dale-constrained E/I pairs: EVERY synapse strictly >= 0!
    # Net drive = (Wp - Wm) @ u, where Wp >= 0 is direct E->E and Wm >= 0 is disynaptic E->I->E!
    Ep = rng.uniform(0.0, 0.12, size=(V, D)).astype(np.float32)
    Em = rng.uniform(0.0, 0.12, size=(V, D)).astype(np.float32)
    Ep[:2] = 0.0; Em[:2] = 0.0

    sc_w = np.float32(1.0 / np.sqrt(DU))
    Wp = rng.uniform(0.0, 1.5 * sc_w, size=(H, DU)).astype(np.float32)
    Wm = rng.uniform(0.0, 1.5 * sc_w, size=(H, DU)).astype(np.float32)
    BWp = np.zeros_like(Wp); BWm = np.zeros_like(Wm)  # zero-start reciprocal feedback!

    Qp = np.zeros((V, H), dtype=np.float32); Qm = np.zeros((V, H), dtype=np.float32)
    BQp = np.zeros((V, H), dtype=np.float32); BQm = np.zeros((V, H), dtype=np.float32)
    cp = np.zeros(H, dtype=np.float32); cm = np.zeros(H, dtype=np.float32)
    bp = np.full(V, 0.35, dtype=np.float32); bm = np.zeros(V, dtype=np.float32)

    # Shared per-synapse stiffness + slow plasticity recovery (VLEAK = 50,000 words)
    # CRITICAL: One shared stiffness v per E/I pair prevents tiny negative gradients from taking full lr steps!
    vE = np.full_like(Ep, 1e-4)
    vW = np.full_like(Wp, 1e-4)
    vQ = np.full_like(Qp, 1e-4)
    vc = np.full_like(cp, 1e-4)
    vb = np.full_like(bp, 1e-4)
    rec_f = np.float32(1.0 - 1.0 / 50000.0)

    # Area 1 Law-1 tables
    c_uni = np.zeros(V); c_bi = np.zeros((V, V)); N_bi = np.zeros(V)
    c_sk2 = np.zeros((V, V)); N_sk2 = np.zeros(V)
    c_tri = {}; N_tri = {}; c_4g = {}; N_4g = {}

    # Learned Story-Return Drive + Story-Entity Association (strictly >= 0!)
    ret_rate = np.full(V, 0.01, dtype=np.float32)
    rho_base = np.full(V, 1.0 / V, dtype=np.float32)
    w_ret_p2 = np.full(V, 0.25, dtype=np.float32)
    p_st_assoc = np.zeros((V, V), dtype=np.float32)

    # Step sizes (local adaptive Adagrad + VLEAK)
    lr = np.float32(0.025)
    echo_sc = np.float32(0.35)
    eps_pv = np.float32(0.002)

    def run_pass(ids: np.ndarray, do_learn: bool):
        nonlocal Ep, Em, Wp, Wm, BWp, BWm, Qp, Qm, BQp, BQm, cp, cm, bp, bm
        nonlocal vE, vW, vQ, vc, vb
        nonlocal ret_rate, rho_base, w_ret_p2, p_st_assoc
        T = len(ids)
        p1_arr = np.zeros((T, V), dtype=np.float64)
        p2_base_arr = np.zeros((T, V), dtype=np.float64)
        p2_st_arr = np.zeros((T, V), dtype=np.float64)
        p2_shuf_arr = np.zeros((T, V), dtype=np.float64)

        rng_sh = np.random.default_rng(777)
        perm_h = rng_sh.permutation(H)
        Q_sh = (Qp - Qm)[:, perm_h] if not do_learn else None

        ctx = np.full(N_LAG, -1, dtype=np.int32)
        tr_p = np.zeros((N_TR, D), dtype=np.float32)
        tr_m = np.zeros((N_TR, D), dtype=np.float32)
        q_st = np.zeros(V, dtype=np.float32)
        hab = np.ones(V, dtype=np.float32)
        u_net = np.zeros(DU, dtype=np.float32)

        if not do_learn:
            p_u = c_uni / max(1.0, c_uni.sum())
            W_bi = c_bi / (2.5 + N_bi[:, None])
            W_sk2 = c_sk2 / (4.0 + N_sk2[:, None])
            W_st_exc = np.maximum(0.0, p_st_assoc - 1.15 * rho_base[None, :])
            W_net_ev = Wp - Wm
            Q_net_ev = Qp - Qm
            c_net_ev = cp - cm
            b_net_ev = bp - bm

        h_sum = np.zeros((V, H), dtype=np.float64)
        h_cnt = np.zeros(V, dtype=np.float64)

        for t in range(1, T):
            w1 = int(ids[t - 1]); w0 = int(ids[t])
            if w1 == eos_id:
                ctx[:] = -1; tr_p[:] = 0.0; tr_m[:] = 0.0; q_st[:] = 0.0
            else:
                ctx[1:] = ctx[:-1]; ctx[0] = w1
                if w1 > 1:
                    ep_w = Ep[w1]; em_w = Em[w1]
                    for ti in range(N_TR):
                        al = ALPHAS[ti]
                        tr_p[ti] = (1.0 - al) * tr_p[ti] + al * ep_w
                        tr_m[ti] = (1.0 - al) * tr_m[ti] + al * em_w
                    q_st = np.minimum(1.0, 0.985 * q_st)
                    q_st[w1] = min(1.0, q_st[w1] + 0.80 * (hab[w1] ** 1.3))
                    hab = np.minimum(1.0, hab + 0.005 * (1.0 - hab))
                    hab[w1] = max(0.05, hab[w1] * 0.45)

            # L4_2 net E - I feature drive
            u_net[:] = 0.0
            for k in range(N_LAG):
                wk = int(ctx[k])
                if wk > 1:
                    u_net[k * D : (k + 1) * D] = Ep[wk] - Em[wk]
            u_net[N_LAG * D :] = (tr_p - tr_m).reshape(-1)

            # === PHASE 1: L2/3_2 bounded pyramidal firing rate h in [0, 1] (ReLU-1 / saturating HH f-I!) ===
            if do_learn:
                a_h = (Wp - Wm) @ u_net + (cp - cm)
                # Bounded non-negative pyramidal rate h in [0, 1] (biological saturation: f(a) = clip(a, 0, 1)!)
                #Wait: shift by +0.5 so ~50% cells sit in active dynamic range [0, 1] without dead-ReLU collapse!
                h = np.clip(0.5 + a_h, 0.0, 1.0)
                z_base = (Qp - Qm) @ h + (bp - bm)
            else:
                a_h = W_net_ev @ u_net + c_net_ev
                h = np.clip(0.5 + a_h, 0.0, 1.0)
                if w1 > 1:
                    h_sum[w1] += h; h_cnt[w1] += 1.0
                z_base = Q_net_ev @ h + b_net_ev

            # Learned story-return lift (strictly >= 0!) projected onto Pool 2 L5_2
            st_lift = np.maximum(0.0, np.log(np.maximum(ret_rate, 1e-5) / (rho_base + 1e-4))) * q_st
            st_lift[:2] = 0.0
            z_st = z_base + w_ret_p2 * st_lift
            if not do_learn and q_st.sum() > 0.1:
                z_st = z_st + 0.45 * ((q_st @ W_st_exc) / max(1.0, float(q_st.sum())))

            r2_st, p2_st = fi_readout(z_st, fi_mode, eps=eps_pv)

            if not do_learn:
                _, p2_b = fi_readout(z_base, fi_mode, eps=eps_pv)
                _, p2_sh = fi_readout(Q_sh @ h + b_net_ev, fi_mode, eps=eps_pv)
                p2_base_arr[t] = p2_b; p2_st_arr[t] = p2_st; p2_shuf_arr[t] = p2_sh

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
                p1_arr[t] = (d1 + 1e-4) / (float(d1.sum()) + 1e-4 * (V - 1))
                continue

            # === PHASE 2 (ONSET TARGET y = w0 — LOCAL TWO-PHASE ECHO, 100% DALE >= 0!) ===
            if w0 > 0:
                # Area 1 Law-1 tables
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

                rho_base += 0.001 * ((np.arange(V) == w0) - rho_base)

                # Local Pool-2 cell error (purely local: S_obs[v] - p2[v]!)
                # Silent non-target cells (r2_st == 0) have ZERO false firing -> ZERO depression!
                err = -p2_st.astype(np.float32) * (r2_st > 0.0).astype(np.float32)
                err[w0] = np.float32(1.0 - p2_st[w0])
                err[0] = 0.0

                # Story-return local updates
                nz_st = np.nonzero(q_st > 0.05)[0]
                if len(nz_st) > 0:
                    qs = q_st[nz_st]
                    s_hit = (nz_st == w0).astype(np.float32)
                    ret_rate[nz_st] = np.clip(ret_rate[nz_st] + 0.015 * qs * (s_hit - qs * ret_rate[nz_st]), 1e-5, 0.8)
                    w_ret_p2[nz_st] = np.clip(w_ret_p2[nz_st] + 0.015 * err[nz_st] * st_lift[nz_st], 0.0, 1.5)
                    ae = 0.006 * np.minimum(1.0, qs)
                    p_st_assoc[nz_st] *= (1.0 - ae)[:, None]
                    p_st_assoc[nz_st, w0] += ae

                # Two-Phase Apical Echo onto L2/3_2 through ZERO-START Dale-constrained BQp, BQm >= 0!
                # Phase 1 apical drive from predicted Pool-2 spikes p2_st (only active cells!):
                p2_act = (p2_st * (r2_st > 0.0)).astype(np.float32)
                a_p1 = p2_act @ BQp - p2_act @ BQm
                # Phase 2 apical drive from target burst S_obs[w0] = 1:
                a_p2 = BQp[w0] - BQm[w0]
                # Contrastive two-phase L2/3_2 firing (strictly local to each L2/3_2 neuron!)
                h_p1 = np.clip(0.5 + a_h + echo_sc * a_p1, 0.0, 1.0)
                h_p2 = np.clip(0.5 + a_h + echo_sc * a_p2, 0.0, 1.0)
                dh = (h_p2 - h_p1) / echo_sc

                # Update Q+/Q- and zero-start BQ+/BQ- (shared stiffness vQ, strictly >= 0, identical local updates!)
                gQ = np.outer(err, h)
                vQ = vQ * rec_f + gQ * gQ
                dQ = lr * gQ / (np.sqrt(vQ) + 1e-5)
                dQp = np.maximum(0.0, dQ); dQm = np.maximum(0.0, -dQ)
                Qp += dQp; BQp += dQp
                Qm += dQm; BQm += dQm
                m_min = np.minimum(Qp, Qm)
                Qp -= m_min; Qm -= m_min; BQp -= m_min; BQm -= m_min

                # Update b+/b-
                vb = vb * rec_f + err * err
                db = lr * err / (np.sqrt(vb) + 1e-5)
                bp += np.maximum(0.0, db); bm += np.maximum(0.0, -db)
                bm_min = np.minimum(bp, bm); bp -= bm_min; bm -= bm_min

                # Echo back to L4_2 via zero-start Dale-constrained BWp, BWm >= 0
                gu = dh @ (BWp - BWm)

                # Update W+/W- and BW+/BW- (shared stiffness vW, strictly >= 0, identical local updates!)
                gW = np.outer(dh, u_net)
                vW = vW * rec_f + gW * gW
                dW = lr * gW / (np.sqrt(vW) + 1e-5)
                dWp = np.maximum(0.0, dW); dWm = np.maximum(0.0, -dW)
                Wp += dWp; BWp += dWp
                Wm += dWm; BWm += dWm
                w_min = np.minimum(Wp, Wm)
                Wp -= w_min; Wm -= w_min; BWp -= w_min; BWm -= w_min

                vc = vc * rec_f + dh * dh
                dc = lr * dh / (np.sqrt(vc) + 1e-5)
                cp += np.maximum(0.0, dc); cm += np.maximum(0.0, -dc)
                c_min = np.minimum(cp, cm); cp -= c_min; cm -= c_min

                # Update L4_2 word features Ep, Em >= 0
                for k in range(N_LAG):
                    wk = int(ctx[k])
                    if wk > 1:
                        ge = gu[k * D : (k + 1) * D]
                        vE[wk] = vE[wk] * rec_f + ge * ge
                        de = lr * ge / (np.sqrt(vE[wk]) + 1e-5)
                        Ep[wk] += np.maximum(0.0, de); Em[wk] += np.maximum(0.0, -de)
                        e_min = np.minimum(Ep[wk], Em[wk]); Ep[wk] -= e_min; Em[wk] -= e_min

        return p1_arr, p2_base_arr, p2_st_arr, p2_shuf_arr, h_sum / np.maximum(h_cnt[:, None], 1.0)

    run_pass(tr_ids, do_learn=True)
    p1, p2_b, p2_st, p2_sh, H_val = run_pass(va_ids, do_learn=False)
    print(f"\n=== f-I MODE: {fi_mode} ({time.perf_counter()-t0:.1f}s) | max|Qp-BQp|={float(np.max(np.abs(Qp-BQp))):.1e} min(W,Q,E)={min(Wp.min(),Wm.min(),Qp.min(),Qm.min(),Ep.min(),Em.min()):.4f} ===")
    r_p0 = evaluate_predictions(p1, va_ids, va_sid, vocab, w2i)
    for tag, pr in [
        ("P0: Area 1 Pool ONLY",                   p1),
        ("P1: Area 2 Echo ONLY (no story)",        p2_b),
        ("P1b: Area 2 Echo (+ story ret)",         p2_st),
        ("P2: Two-Pool (0.55 P1 + 0.45 P2_base)",  0.55 * p1 + 0.45 * p2_b),
        ("P3: Two-Pool (0.50 P1 + 0.50 P2_story)", 0.50 * p1 + 0.50 * p2_st),
        ("P3b: Two-Pool (0.40 P1 + 0.60 P2_story)",0.40 * p1 + 0.60 * p2_st),
        ("P4: Shuffled Area 2 Control (0.55/45)",  0.55 * p1 + 0.45 * p2_sh),
    ]:
        r = evaluate_predictions(pr, va_ids, va_sid, vocab, w2i)
        b0 = paired_story_bootstrap(r, r_p0) if tag != "P0: Area 1 Pool ONLY" else None
        b3 = paired_story_bootstrap(r, r_m3)
        s0 = f"ΔP0={b0['delta_nll']:+.4f} {b0['ci95_nll']} p={b0['p_nll_better']:.3f}" if b0 else "ANCHOR"
        print(f"  [{tag:40s}] T1={r['top1']:5.2f}% T5={r['top5']:5.2f}% PPL={r['ppl']:5.2f} | Pron={r['pron_1v1']:5.1f}% Name={r['name_auc']:4.1f}% | {s0} | ΔMKN3={b3['delta_nll']:+.4f} p={b3['p_nll_better']:.3f}")
    if fi_mode == "noisy_hh":
        probe_emergent_semantics(Ep - Em, vocab, w2i, "Dale E/I Outcome-Shaped L4_2 Features (Ep - Em)")
        probe_emergent_semantics(H_val, vocab, w2i, "Dale E/I Outcome-Shaped L2/3_2 Hidden Activity on Val")


def main():
    sp = load_fair_splits(80000, 10000, 20000, vocab_size=256)
    tr_ids, va_ids = sp["train_ids"], sp["val_ids"]
    va_sid, vocab, w2i, eos_id = sp["val_story_ids"], sp["vocab"], sp["w2i"], sp["eos_id"]
    mkn3 = ModifiedKneserNeyLM(256, eos_id, order=3); mkn3.fit(tr_ids)
    r_m3 = evaluate_predictions(mkn3.score_split(va_ids, False), va_ids, va_sid, vocab, w2i)
    r_mc = evaluate_predictions(mkn3.score_split(va_ids, True),  va_ids, va_sid, vocab, w2i)
    print(f"  MKN-3        : T1={r_m3['top1']:5.2f}% T5={r_m3['top5']:5.2f}% PPL={r_m3['ppl']:5.2f} | Pron={r_m3['pron_1v1']:5.1f}% Name={r_m3['name_auc']:4.1f}%")
    print(f"  MKN-3 + Cache: T1={r_mc['top1']:5.2f}% T5={r_mc['top5']:5.2f}% PPL={r_mc['ppl']:5.2f} | Pron={r_mc['pron_1v1']:5.1f}% Name={r_mc['name_auc']:4.1f}%")
    print("  Tiny-GPT2 ref: T1=26.06% T5=52.16% PPL=28.53 | Pron= 89.6% Name=54.5%")
    for mode in ("relu2", "noisy_hh"):
        run_experiment(mode, tr_ids, va_ids, va_sid, vocab, w2i, eos_id, r_m3)


if __name__ == "__main__":
    main()
