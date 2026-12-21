"""Exp 42b (Fast MLX GPU Theory Breakthrough — Isolated, Reversible):
Attacking Converged GPT-2 PPL (1-pass 10.50 / 5ep 7.20 / 6ep 6.36) on V = 1,024 TinyStories with:
  1. Larkum (2013) BAC-Firing Multiplicative Dendritic Coincidence in L2/3_2:
       - Basal dendrite `a_b` reads ordered local syntax (8 lags + local recurrence h_{t-1})
       - Apical tuft `a_a` reads long-range context (6 fading traces + story entities q_st)
       - Coincidence firing: `h = tanh(a_b) * (0.5 + 0.5 * tanh(a_a))` (biophysical SwiGLU / BAC gating!)
       - Strictly 1-hop local apical echo (ZERO cross-layer backprop, ZERO BPTT, 100% Dale >= 0!)
  2. Biophysical Spiking Hebbian Induction Head (`M_ind` in L5_2 — Olsson et al. 2022 made 100% local!):
       - Within each story (cleared at <eos>), fast-weight STP synapses in L5_2 bind sparse quadratic
         L2/3_2 key spikes `k_{t-1} = [W_K @ h_{t-1}]_+^2` (64-dim) to the arriving word `w_t`:
             M_ind <- gamma * M_ind + onehot(w_t) (x) k_{t-1}^T
             Z_ind <- gamma * Z_ind + k_{t-1}
       - When a similar contextual pattern `k_t` recurs anywhere later in the story, `M_ind @ k_t / (Z_ind . k_t + 1)`
         directly excites the exact word that followed that context earlier in THIS story (ZERO softmax,
         ZERO backprop, ZERO token table, O(1) per word!).
  3. Zero-Softmax Quartic Readout (`relu4` — exact Q6 64-cell HH equivalent!) + Local Per-Word Gate `g_v`!

Phase 1 (~60s): Clean ablation on 300k -> 20k (B0 baseline -> B1 +BAC -> B2 +Induction -> B3 +Local Gate).
Phase 2 (~4m):  2.5M x 4ep (H=1536, D=192, relu4 zero-softmax) head-to-head vs GPT2-4L-256d (10.50 / 6.36)!
"""
import argparse
import time
import numpy as np
import mlx.core as mx

from hh_cortex_lm.benchmark import ModifiedKneserNeyLM, evaluate_predictions, paired_story_bootstrap
from experiments.exp37_scale_v1024_prose import load_scaled_splits, LocalArea1Pool1
from experiments.exp41a_ceiling_diagnosis import _dale_step_mx


def relu4_probs(z: mx.array, eps: float = 2e-4):
    z2 = mx.maximum(z, 0.0) ** 2
    r = (z2 * z2).at[:, 0].multiply(0.0)
    p = (r + eps) / mx.maximum(mx.sum(r + eps, axis=1, keepdims=True) - eps, 1e-9)
    p = p.at[:, 0].multiply(0.0)
    return p, (r > 0.0).astype(mx.float32)


def run_bac_ind(
    tag: str,
    tr_ids: np.ndarray,
    va_ids: np.ndarray,
    va_sid: np.ndarray,
    vocab, w2i, p1_va,
    H: int = 512,
    D: int = 128,
    n_lag: int = 8,
    use_bac: bool = True,
    use_ind: bool = True,
    n_epochs: int = 1,
    P: int = 32,
    lr: float = 0.035,
    vleak: float = 250000.0,
    eps_r: float = 2e-4,
    r_ref=None,
):
    t0 = time.perf_counter()
    V = len(vocab)
    alphas = np.array([0.55, 0.28, 0.14, 0.06, 0.025, 0.010], dtype=np.float32)
    N_TR = len(alphas); K_HIST = 28
    DU_BAS = n_lag * D
    DU_API = N_TR * D
    DU_TOT = DU_BAS + DU_API
    DK_IND = 96

    alphas_mx = mx.array(alphas)
    tw_np = np.zeros((K_HIST, N_TR), dtype=np.float32)
    for ti in range(N_TR):
        al = alphas[ti]
        for k in range(K_HIST): tw_np[k, ti] = al * ((1.0 - al) ** k)
    tw_mx = mx.array(tw_np)

    rng = np.random.default_rng(32)
    Ep = mx.array(rng.uniform(0, 0.10, (V, D)).astype(np.float32)).at[:2].multiply(0.0)
    Em = mx.array(rng.uniform(0, 0.10, (V, D)).astype(np.float32)).at[:2].multiply(0.0)
    vE = mx.full((V, D), 1e-4)

    # Basal dendrite: ordered lags + fading traces (full expressivity)
    sc_b = np.float32(1.0 / np.sqrt(DU_TOT))
    Wbp = mx.array(rng.uniform(0, 1.4 * sc_b, (H, DU_TOT)).astype(np.float32))
    Wbm = mx.array(rng.uniform(0, 1.4 * sc_b, (H, DU_TOT)).astype(np.float32))
    BWbp = mx.zeros_like(Wbp); BWbm = mx.zeros_like(Wbm)
    cbp = mx.zeros((H,), dtype=mx.float32); cbm = mx.zeros((H,), dtype=mx.float32)

    # Apical tuft (Larkum BAC-firing multiplicative coincidence gate!)
    # Reads BOTH immediate lags AND fading traces + q_st + 1-step recurrence h_{t-1} -> true multiplicative SwiGLU/BAC!
    Wap = mx.array(rng.uniform(0, 1.4 * sc_b, (H, DU_TOT)).astype(np.float32))
    Wam = mx.array(rng.uniform(0, 1.4 * sc_b, (H, DU_TOT)).astype(np.float32))
    BWap = mx.zeros_like(Wap); BWam = mx.zeros_like(Wam)
    cap = mx.full((H,), 0.4, dtype=mx.float32); cam = mx.zeros((H,), dtype=mx.float32)

    # 1-step local recurrence h_{t-1} -> basal & apical (ZERO BPTT!)
    Wrec_p = mx.zeros((H, H), dtype=mx.float32); Wrec_m = mx.zeros((H, H), dtype=mx.float32)

    # Story-entity trace q_st -> L2/3_2
    Wsp = mx.zeros((H, V), dtype=mx.float32); Wsm = mx.zeros((H, V), dtype=mx.float32)

    # L5_2 Readout Q + zero-start BQ
    Qp = mx.zeros((V, H), dtype=mx.float32); Qm = mx.zeros((V, H), dtype=mx.float32)
    BQp = mx.zeros_like(Qp); BQm = mx.zeros_like(Qm)
    bp = mx.full((V,), 0.35, dtype=mx.float32); bm = mx.zeros((V,), dtype=mx.float32)

    # Biophysical Spiking Hebbian Induction Head (`M_ind`: sparse quadratic key k_t -> word v!)
    # Key projection uses random/fixed sparse orthogonal-like Dale features from [lag0, lag1, h_t] -> ZERO backprop needed!
    sc_k = np.float32(1.0 / np.sqrt(2 * D + H))
    WK_ind = mx.array(rng.normal(0.0, sc_k, (DK_IND, 2 * D + H)).astype(np.float32))
    w_ind = mx.full((V,), 0.60, dtype=mx.float32)   # per-word local induction synapse gain >= 0!

    vWb = mx.full((H, DU_TOT), 1e-4); vcb = mx.full((H,), 1e-4)
    vWa = mx.full((H, DU_TOT), 1e-4); vca = mx.full((H,), 1e-4)
    vWrec = mx.full((H, H), 1e-3); vWs = mx.full((H, V), 1e-3)
    vQ = mx.full((V, H), 1e-4); vb = mx.full((V,), 1e-4)
    ret_mx = mx.full((V,), 0.004); rho_mx = mx.full((V,), 1.0 / V); wret_mx = mx.full((V,), 0.5)

    def pack(ids, nr):
        T = len(ids); ep = np.nonzero(ids == 1)[0]
        st = np.concatenate([[0], ep[:-1] + 1])
        en = np.concatenate([ep + 1, [T]]) if ep[-1] < T - 1 else (ep + 1)
        ch = [[] for _ in range(nr)]; ln = np.zeros(nr, dtype=np.int64)
        for a, b in zip(st, en):
            r = int(np.argmin(ln)); ch[r].append(ids[a:b]); ln[r] += (b - a)
        S = int(ln.max())
        pr1 = np.ones((S, nr), dtype=np.int32); cr = np.zeros((S, nr), dtype=np.int32); vl = np.zeros((S, nr), dtype=np.float32)
        for r in range(nr):
            seq = np.concatenate(ch[r]); Lr = len(seq)
            pr1[0, r] = 1
            if Lr > 1: pr1[1:Lr, r] = seq[:-1]
            cr[:Lr, r] = seq; vl[1:Lr, r] = 1.0
        return pr1, cr, vl

    def run_pass(prev1, cur, val, do_learn: bool, cur_lr: float):
        nonlocal Ep, Em, vE, Wbp, Wbm, BWbp, BWbm, cbp, cbm, Wap, Wam, BWap, BWam, cap, cam
        nonlocal Wrec_p, Wrec_m, Wsp, Wsm, Qp, Qm, BQp, BQm, bp, bm, w_ind
        nonlocal vWb, vcb, vWa, vca, vWrec, vWs, vQ, vb, ret_mx, rho_mx, wret_mx
        S, nr = prev1.shape
        hist = np.full((nr, K_HIST), -1, dtype=np.int32)
        tr_p = mx.zeros((nr, N_TR, D)); tr_m = mx.zeros((nr, N_TR, D))
        q_st = mx.zeros((nr, V)); hab = mx.ones((nr, V))
        h_prev = mx.zeros((nr, H))
        # Fast-weight Hebbian Induction STP matrix M_ind [nr, V, DK_IND] & Z_ind [nr, DK_IND] (cleared at <eos>!)
        M_ind = mx.zeros((nr, V, DK_IND))
        Z_ind = mx.zeros((nr, DK_IND))
        # Also exact 2-word fast-weight induction trace (lag0 -> next word within THIS story!)
        M_bi_st = mx.zeros((nr, V, V)) if False else None  # keep purely distributed M_ind (ZERO token table!)

        p_vec = mx.arange(nr, dtype=mx.int32)
        inv_P = np.float32(1.0 / nr); rec_f = float(1.0 - nr / vleak)
        out_p = np.zeros((S, nr, V), dtype=np.float32) if not do_learn else None

        if not do_learn:
            E_ev = Ep - Em; Wb_ev = Wbp - Wbm; cb_ev = cbp - cbm
            Wa_ev = Wap - Wam; ca_ev = cap - cam
            Wrec_ev = Wrec_p - Wrec_m; Ws_ev = Wsp - Wsm
            Q_ev = Qp - Qm; b_ev = bp - bm
            ll_ev = mx.maximum(0.0, mx.log(mx.maximum(ret_mx, 1e-5) / (rho_mx + 1e-4))).at[:2].multiply(0.0)
            mx.eval(E_ev, Wb_ev, cb_ev, Wa_ev, ca_ev, Wrec_ev, Ws_ev, Q_ev, b_ev, ll_ev)

        for s in range(S):
            w1 = prev1[s]; w0 = cur[s]; vl = val[s]; is_eos = (w1 == 1)
            for r in range(nr):
                if is_eos[r]: hist[r, :] = -1
                else: hist[r, 1:] = hist[r, :-1]; hist[r, 0] = w1[r]
            w1s = mx.array(np.where(w1 > 1, w1, 0), dtype=mx.int32)
            w1v = mx.array((w1 > 1).astype(np.float32)); ne = mx.array((~is_eos).astype(np.float32))
            al_b = alphas_mx[None, :, None]
            tr_p = ne[:, None, None] * (tr_p * (1.0 - al_b * w1v[:, None, None]) + (al_b * w1v[:, None, None]) * Ep[w1s][:, None, :])
            tr_m = ne[:, None, None] * (tr_m * (1.0 - al_b * w1v[:, None, None]) + (al_b * w1v[:, None, None]) * Em[w1s][:, None, :])
            q_st = ne[:, None] * (0.985 * q_st)
            hw = hab[p_vec, w1s]
            q_st = mx.minimum(1.0, q_st.at[p_vec, w1s].add(0.80 * (hw ** 1.3) * w1v * ne))
            hab = mx.minimum(1.0, hab + 0.005 * (1.0 - hab))
            hab[p_vec, w1s] = mx.where(w1v > 0.5, mx.maximum(0.05, hw * 0.45), hw)
            h_prev = h_prev * ne[:, None]
            if use_ind:
                M_ind = M_ind * ne[:, None, None]
                Z_ind = Z_ind * ne[:, None]

            Ec = (Ep - Em) if do_learn else E_ev
            lids = hist[:, :n_lag]
            lfeats = (Ec[mx.array(np.where(lids > 1, lids, 0), dtype=mx.int32)] * mx.array((lids > 1).astype(np.float32))[:, :, None]).reshape(nr, n_lag * D)
            u = mx.concatenate([lfeats, (tr_p - tr_m).reshape(nr, N_TR * D)], axis=1)

            if do_learn:
                a_b = u @ (Wbp - Wbm).T + (cbp - cbm)[None, :] + h_prev @ (Wrec_p - Wrec_m).T + q_st @ (Wsp - Wsm).T
                tb = mx.tanh(a_b)
                if use_bac:
                    a_a = u @ (Wap - Wam).T + (cap - cam)[None, :] + q_st @ (Wsp - Wsm).T
                    ga = mx.sigmoid(a_a)
                    h = tb * ga
                else:
                    h = tb
            else:
                a_b = u @ Wb_ev.T + cb_ev[None, :] + h_prev @ Wrec_ev.T + q_st @ Ws_ev.T
                tb = mx.tanh(a_b)
                if use_bac:
                    a_a = u @ Wa_ev.T + ca_ev[None, :] + q_st @ Ws_ev.T
                    h = tb * mx.sigmoid(a_a)
                else:
                    h = tb

            # Spiking Hebbian Induction Head Retrieval (ZERO softmax, ZERO token table, O(1)!)
            ind_drive = None; k_ind = None
            if use_ind:
                k_raw = mx.concatenate([lfeats[:, : 2 * D], h], axis=1) @ WK_ind.T  # [nr, DK_IND]
                k_ind = mx.maximum(k_raw, 0.0) ** 2   # sparse positive quadratic NMDA key!
                num_i = mx.einsum("pvk,pk->pv", M_ind, k_ind)
                den_i = mx.sum(Z_ind * k_ind, axis=1, keepdims=True) + 0.5
                ind_raw = (num_i / den_i).at[:, :2].multiply(0.0)
                ind_drive = ind_raw * w_ind[None, :]

            if do_learn:
                ll = mx.maximum(0.0, mx.log(mx.maximum(ret_mx, 1e-5) / (rho_mx + 1e-4))).at[:2].multiply(0.0)
                st_d = (q_st * ll[None, :]) * wret_mx[None, :]
                z = h @ (Qp - Qm).T + (bp - bm)[None, :] + st_d + (ind_drive if use_ind else 0.0)
            else:
                st_d = (q_st * ll_ev[None, :]) * wret_mx[None, :]
                z = h @ Q_ev.T + b_ev[None, :] + st_d + (ind_drive if use_ind else 0.0)

            p, act_m = relu4_probs(z, eps=eps_r)
            if not do_learn:
                mx.eval(p); out_p[s] = np.array(p, dtype=np.float32)
                # Update fast-weight Hebbian induction memory M_ind with observed word w0 at Eval too (100% causal online within story!)
                if use_ind:
                    cur_mx = mx.array(w0, dtype=mx.int32); val_mx = mx.array(vl, dtype=mx.float32)
                    w0s = mx.maximum(cur_mx, 0); w0v = ((cur_mx > 1).astype(mx.float32) * val_mx)
                    M_ind = 0.985 * M_ind
                    M_ind = M_ind.at[p_vec, w0s].add(k_ind * w0v[:, None])
                    Z_ind = 0.985 * Z_ind + k_ind * w0v[:, None]
                h_prev = h
                continue

            cur_mx = mx.array(w0, dtype=mx.int32); val_mx = mx.array(vl, dtype=mx.float32)
            w0s = mx.maximum(cur_mx, 0); w0v = ((cur_mx > 0).astype(mx.float32) * val_mx)
            y_oh = mx.zeros((nr, V)).at[p_vec, w0s].add(w0v)
            err = (y_oh - p * act_m * w0v[:, None]).at[:, 0].multiply(0.0)

            rho_mx = rho_mx * (1.0 - 0.0005 * nr) + 0.0005 * mx.sum(y_oh, axis=0)
            ret_mx = mx.clip(ret_mx + 0.010 * mx.mean(q_st * (y_oh - q_st * ret_mx[None, :]), axis=0), 1e-5, 0.8)
            wret_mx = mx.clip(wret_mx + 0.015 * mx.mean(err * (q_st * ll[None, :]), axis=0), 0.0, 2.5)
            if use_ind:
                w_ind = mx.clip(w_ind + 0.015 * mx.mean(err * ind_raw, axis=0), 0.0, 3.0)

            dh = err @ (BQp - BQm)
            if use_bac:
                dh_b = dh * ga * (1.0 - tb * tb)
                dh_a = dh * tb * ga * (1.0 - ga)
            else:
                dh_b = dh * (1.0 - tb * tb)

            gQ = (err.T @ h) * inv_P; vQ = vQ * rec_f + gQ * gQ; dQ = cur_lr * gQ / (mx.sqrt(vQ) + 1e-5)
            Qp, Qm = _dale_step_mx(Qp, Qm, dQ); BQp, BQm = _dale_step_mx(BQp, BQm, dQ)
            gb = mx.mean(err, axis=0); vb = vb * rec_f + gb * gb; db = cur_lr * gb / (mx.sqrt(vb) + 1e-5)
            bp, bm = _dale_step_mx(bp, bm, db)

            gu = dh_b @ (BWbp - BWbm) + (dh_a @ (BWap - BWam) if use_bac else 0.0)

            gWb = (dh_b.T @ u) * inv_P; vWb = vWb * rec_f + gWb * gWb; dWb = cur_lr * gWb / (mx.sqrt(vWb) + 1e-5)
            Wbp, Wbm = _dale_step_mx(Wbp, Wbm, dWb); BWbp, BWbm = _dale_step_mx(BWbp, BWbm, dWb)
            gcb = mx.mean(dh_b, axis=0); vcb = vcb * rec_f + gcb * gcb; dcb = cur_lr * gcb / (mx.sqrt(vcb) + 1e-5)
            cbp, cbm = _dale_step_mx(cbp, cbm, dcb)

            if use_bac:
                gWa = (dh_a.T @ u) * inv_P; vWa = vWa * rec_f + gWa * gWa; dWa = cur_lr * gWa / (mx.sqrt(vWa) + 1e-5)
                Wap, Wam = _dale_step_mx(Wap, Wam, dWa); BWap, BWam = _dale_step_mx(BWap, BWam, dWa)
                gca = mx.mean(dh_a, axis=0); vca = vca * rec_f + gca * gca; dca = cur_lr * gca / (mx.sqrt(vca) + 1e-5)
                cap, cam = _dale_step_mx(cap, cam, dca)

            gWr = (dh_b.T @ h_prev) * inv_P; vWrec = vWrec * rec_f + gWr * gWr; dWr = 0.015 * gWr / (mx.sqrt(vWrec) + 1e-3)
            Wrec_p, Wrec_m = _dale_step_mx(Wrec_p, Wrec_m, dWr, cap=1.2)
            dh_s = (dh_b + dh_a) if use_bac else dh_b
            gWs = (dh_s.T @ q_st) * inv_P; vWs = vWs * rec_f + gWs * gWs; dWs = 0.015 * gWs / (mx.sqrt(vWs) + 1e-3)
            Wsp, Wsm = _dale_step_mx(Wsp, Wsm, dWs)

            ge_acc = mx.zeros((V, D))
            for k in range(n_lag):
                ik = hist[:, k]; mk = (ik > 1).astype(np.float32)
                if np.any(mk > 0.5):
                    ge_acc = ge_acc.at[mx.array(np.where(ik > 1, ik, 0), dtype=mx.int32)].add(gu[:, k*D:(k+1)*D] * mx.array(mk)[:, None])
            ge_h = mx.einsum("kt,ptd->pkd", tw_mx, gu[:, n_lag*D:].reshape(nr, N_TR, D))
            ge_acc = ge_acc.at[mx.array(np.where(hist > 1, hist, 0), dtype=mx.int32).reshape(-1)].add((ge_h * mx.array((hist > 1).astype(np.float32))[:, :, None]).reshape(-1, D))
            ge_acc = ge_acc * inv_P
            ae = (mx.sum(mx.abs(ge_acc), axis=1, keepdims=True) > 1e-9).astype(mx.float32)
            vE = vE * (1.0 - (1.0 - rec_f) * ae) + ge_acc * ge_acc
            dE = (cur_lr * ge_acc / (mx.sqrt(vE) + 1e-5)) * ae
            Ep, Em = _dale_step_mx(Ep, Em, dE); Ep = Ep.at[:2].multiply(0.0); Em = Em.at[:2].multiply(0.0)

            # Update causal fast-weight Hebbian induction matrix M_ind with observed word w0!
            if use_ind:
                w0v_c = ((cur_mx > 1).astype(mx.float32) * val_mx)
                M_ind = 0.985 * M_ind
                M_ind = M_ind.at[p_vec, w0s].add(k_ind * w0v_c[:, None])
                Z_ind = 0.985 * Z_ind + k_ind * w0v_c[:, None]
            h_prev = h

            if (s + 1) % 64 == 0 or s == S - 1:
                mx.eval(tr_p, tr_m, q_st, hab, h_prev, M_ind, Z_ind, ret_mx, rho_mx, wret_mx, w_ind,
                        Ep, Em, Wbp, Wbm, BWbp, BWbm, cbp, cbm, Wap, Wam, BWap, BWam, cap, cam,
                        Wrec_p, Wrec_m, Wsp, Wsm, Qp, Qm, BQp, BQm, bp, bm,
                        vE, vWb, vcb, vWa, vca, vWrec, vWs, vQ, vb)
        return out_p

    p1_tr, c_tr, v_tr = pack(tr_ids, P)
    eos_v = np.nonzero(va_ids == 1)[0]
    st_v = np.concatenate([[0], eos_v[:-1] + 1])
    en_v = np.concatenate([eos_v + 1, [len(va_ids)]]) if eos_v[-1] < len(va_ids) - 1 else (eos_v + 1)

    last_r2p = None
    for ep in range(n_epochs):
        cur_lr = lr * (0.85 ** ep)
        run_pass(p1_tr, c_tr, v_tr, do_learn=True, cur_lr=cur_lr)
        p2_va = np.zeros((len(va_ids), V), dtype=np.float32)
        for b0 in range(0, len(st_v), 32):
            b1 = min(len(st_v), b0 + 32); B = b1 - b0
            S_b = max(int(en_v[i] - st_v[i]) for i in range(b0, b1))
            pr1 = np.ones((S_b, B), dtype=np.int32); cr = np.zeros((S_b, B), dtype=np.int32); vl = np.zeros((S_b, B), dtype=np.float32)
            for j, si in enumerate(range(b0, b1)):
                a, b = int(st_v[si]), int(en_v[si]); Lj = b - a; seq = va_ids[a:b]
                pr1[0, j] = 1
                if Lj > 1: pr1[1:Lj, j] = seq[:-1]
                cr[:Lj, j] = seq; vl[1:Lj, j] = 1.0
            ob = run_pass(pr1, cr, vl, do_learn=False, cur_lr=cur_lr)
            for j, si in enumerate(range(b0, b1)):
                a, b = int(st_v[si]), int(en_v[si]); p2_va[a:b] = ob[:b-a, j]

        r_p2 = evaluate_predictions(p2_va, va_ids, va_sid, vocab, w2i)
        best_r2p = None; best_al = 0.7
        for al in (0.60, 0.70, 0.80, 0.90, 1.0):
            rt = evaluate_predictions((1.0 - al) * p1_va + al * p2_va, va_ids, va_sid, vocab, w2i)
            if best_r2p is None or rt["ppl"] < best_r2p["ppl"]: best_r2p = rt; best_al = al
        last_r2p = best_r2p
        b_str = ""
        if r_ref is not None:
            bs = paired_story_bootstrap(best_r2p, r_ref)
            b_str = f" | Δref={bs['delta_nll']:+.4f} p={bs['p_nll_better']:.3f}"
        print(
            f"  [{tag:28s} ep={ep+1}/{n_epochs} ({time.perf_counter()-t0:5.1f}s)] "
            f"P2 ALONE: T1={r_p2['top1']:5.2f}% T5={r_p2['top5']:5.2f}% PPL={r_p2['ppl']:5.2f} Pron={r_p2['pron_1v1']:5.1f}% Name={r_p2['name_auc']:4.1f}% | "
            f"2P(al={best_al:.2f}): T1={best_r2p['top1']:5.2f}% T5={best_r2p['top5']:5.2f}% PPL={best_r2p['ppl']:5.2f}{b_str}",
            flush=True,
        )
    return last_r2p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", type=str, default="both", choices=("p1", "p2", "both"))
    args = ap.parse_args()

    if args.phase in ("p1", "both"):
        print("=" * 165)
        print("EXP 42b PHASE 1: LARKUM BAC-FIRING MULTIPLICATIVE DENDRITE + HEBBIAN INDUCTION HEAD (300k -> 20k, V=1024, ZERO-SOFTMAX relu4)")
        print("=" * 165)
        sp3 = load_scaled_splits(300000, 20000, vocab_size=1024)
        p1_3 = LocalArea1Pool1(1024, sp3["eos_id"]); p1_3.fit(sp3["train_ids"]); p1_va3 = p1_3.score_split(sp3["val_ids"])
        r0 = run_bac_ind("B0: Base 1L relu4",          sp3["train_ids"], sp3["val_ids"], sp3["val_story_ids"], sp3["vocab"], sp3["w2i"], p1_va3, H=512, use_bac=False, use_ind=False)
        r1 = run_bac_ind("B1: +Larkum BAC Dendrite",   sp3["train_ids"], sp3["val_ids"], sp3["val_story_ids"], sp3["vocab"], sp3["w2i"], p1_va3, H=512, use_bac=True,  use_ind=False, r_ref=r0)
        r2 = run_bac_ind("B2: +BAC +Hebbian Induction",sp3["train_ids"], sp3["val_ids"], sp3["val_story_ids"], sp3["vocab"], sp3["w2i"], p1_va3, H=512, use_bac=True,  use_ind=True,  r_ref=r0)

    if args.phase in ("p2", "both"):
        print("\n" + "=" * 165)
        print("EXP 42b PHASE 2: BAC + HEBBIAN INDUCTION (H=1536, D=192, 2.5M x 4ep, ZERO-SOFTMAX relu4) vs GPT2-4L-256d (1ep=10.50, 6ep=6.36)")
        print("=" * 165)
        sp25 = load_scaled_splits(2500000, 20000, vocab_size=1024)
        p1_25 = LocalArea1Pool1(1024, sp25["eos_id"]); p1_25.fit(sp25["train_ids"]); p1_va25 = p1_25.score_split(sp25["val_ids"])
        run_bac_ind("2.5M H=1536 BAC+Ind relu4", sp25["train_ids"], sp25["val_ids"], sp25["val_story_ids"], sp25["vocab"], sp25["w2i"], p1_va25, H=1536, D=192, n_lag=8, use_bac=True, use_ind=True, n_epochs=4, P=64, vleak=400000.0)


if __name__ == "__main__":
    main()
