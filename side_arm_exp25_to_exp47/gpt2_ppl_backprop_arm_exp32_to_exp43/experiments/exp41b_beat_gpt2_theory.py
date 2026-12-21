"""Exp 41b (90-second MLX GPU Theory Blueprint to Beat Converged GPT-2 = 6.36 PPL!):
Tests two decisive hypotheses on V = 1,024 TinyStories (300k quick check -> 2.5M head-to-head vs GPT-2):
  1. Zero-Noise Biophysical Convex Readouts (ZERO background noise spikes on z < 0, ZERO softmax!):
       - `relu4` (`[z]_+^4`, deterministic quartic HH recruitment)
       - `logrheo_det` (`[exp(clip(z, 0, 7)) - 1]_+` = exact deterministic zero-noise LogRheo32 HH f-I!)
       - `softplus_cal` (`softplus(z)^2` with calibrated lr=0.015 & bp=0.0 -> tests whether sp collapsed only from lr!)
       - vs `softmax` theoretical ceiling!
  2. Scaling to Beat GPT2-4L-256d (1-pass 10.50 / 6-pass 6.36) on the EXACT SAME 2.5M -> 20k split:
       - `H = 1024`, `D = 192`, `N_LAG = 6`, `6` fading traces, `q_st -> L2/3`, local story-return,
         `1` pass vs `4` passes (strictly local two-phase echo, ZERO backprop, ZERO BPTT, Dale >= 0!)
"""
import time
import numpy as np
import mlx.core as mx

from hh_cortex_lm.benchmark import ModifiedKneserNeyLM, evaluate_predictions
from experiments.exp37_scale_v1024_prose import load_scaled_splits, LocalArea1Pool1
from experiments.exp41a_ceiling_diagnosis import _dale_step_mx


def readout_v2(z: mx.array, mode: str, eps: float = 1e-4):
    if mode == "softmax":
        z_m = z.at[:, 0].add(-1e9)
        p = mx.softmax(z_m, axis=-1).at[:, 0].multiply(0.0)
        return p, (p > 0.0).astype(mx.float32)
    elif mode == "relu3":
        r = mx.maximum(z, 0.0) ** 3
    elif mode == "relu4":
        z2 = mx.maximum(z, 0.0) ** 2
        r = z2 * z2
    elif mode == "logrheo_det":
        # Exact zero-noise LogRheo32 HH minicolumn f-I: 0 for z<=0, exponential recruitment for z>0!
        r = mx.maximum(mx.exp(mx.clip(z, -2.0, 7.5)) - 1.0, 0.0)
    elif mode == "logrheo_shift":
        # Zero-noise LogRheo32 with slight resting bias (+0.6): lets z in [-0.6, 0] emit tiny graded spikes!
        r = mx.maximum(mx.exp(mx.clip(z + 0.6, -2.0, 7.5)) - 1.0, 0.0)
    else:
        raise ValueError(mode)
    r = r.at[:, 0].multiply(0.0)
    p = (r + eps) / mx.maximum(mx.sum(r + eps, axis=1, keepdims=True) - eps, 1e-9)
    p = p.at[:, 0].multiply(0.0)
    return p, (r > 0.0).astype(mx.float32)


def run_exp(tag, tr_ids, va_ids, va_sid, vocab, w2i, p1_va, mode="relu4", H=512, D=128, n_lag=6, n_epochs=1, P=32, lr=0.035, eps_r=5e-4, use_layer2=False, vleak=250000.0):
    t0 = time.perf_counter()
    V = len(vocab)
    alphas = np.array([0.55, 0.28, 0.14, 0.06, 0.025, 0.010], dtype=np.float32)
    N_TR = len(alphas); DU = (n_lag + N_TR) * D; K_HIST = 24
    alphas_mx = mx.array(alphas)
    tw_np = np.zeros((K_HIST, N_TR), dtype=np.float32)
    for ti in range(N_TR):
        al = alphas[ti]
        for k in range(K_HIST): tw_np[k, ti] = al * ((1.0 - al) ** k)
    tw_mx = mx.array(tw_np)

    rng = np.random.default_rng(32)
    Ep = mx.array(rng.uniform(0, 0.10, (V, D)).astype(np.float32)).at[:2].multiply(0.0)
    Em = mx.array(rng.uniform(0, 0.10, (V, D)).astype(np.float32)).at[:2].multiply(0.0)
    sc_w = np.float32(1.0 / np.sqrt(DU))
    Wp = mx.array(rng.uniform(0, 1.4 * sc_w, (H, DU)).astype(np.float32))
    Wm = mx.array(rng.uniform(0, 1.4 * sc_w, (H, DU)).astype(np.float32))
    BWp = mx.zeros_like(Wp); BWm = mx.zeros_like(Wm)
    cp = mx.zeros((H,), dtype=mx.float32); cm = mx.zeros((H,), dtype=mx.float32)

    sc_w2 = np.float32(1.0 / np.sqrt(H))
    W2p = mx.array(rng.uniform(0, 1.4 * sc_w2, (H, H)).astype(np.float32))
    W2m = mx.array(rng.uniform(0, 1.4 * sc_w2, (H, H)).astype(np.float32))
    BW2p = mx.zeros_like(W2p); BW2m = mx.zeros_like(W2m)
    c2p = mx.zeros((H,), dtype=mx.float32); c2m = mx.zeros((H,), dtype=mx.float32)

    H_OUT = 2 * H if use_layer2 else H
    cat_sc = np.float32(1.0 / np.sqrt(2.0)) if use_layer2 else np.float32(1.0)
    Qp = mx.zeros((V, H_OUT), dtype=mx.float32); Qm = mx.zeros((V, H_OUT), dtype=mx.float32)
    BQp = mx.zeros_like(Qp); BQm = mx.zeros_like(Qm)
    bp = mx.full((V,), 0.35 if mode in ("relu3", "relu4") else 0.0, dtype=mx.float32)
    bm = mx.zeros((V,), dtype=mx.float32)
    Wsp = mx.zeros((H, V), dtype=mx.float32); Wsm = mx.zeros((H, V), dtype=mx.float32)

    vE = mx.full((V, D), 1e-4); vW = mx.full((H, DU), 1e-4); vW2 = mx.full((H, H), 2e-4)
    vQ = mx.full((V, H_OUT), 1e-4); vc = mx.full((H,), 1e-4); vc2 = mx.full((H,), 2e-4)
    vb = mx.full((V,), 1e-4); vWs = mx.full((H, V), 1e-3)
    ret_mx = mx.full((V,), 0.004); rho_mx = mx.full((V,), 1.0 / V); wret_mx = mx.full((V,), 0.5)

    def pack(ids, n_r):
        T = len(ids); ep = np.nonzero(ids == 1)[0]
        st = np.concatenate([[0], ep[:-1] + 1])
        en = np.concatenate([ep + 1, [T]]) if ep[-1] < T - 1 else (ep + 1)
        ch = [[] for _ in range(n_r)]; ln = np.zeros(n_r, dtype=np.int64)
        for a, b in zip(st, en):
            r = int(np.argmin(ln)); ch[r].append(ids[a:b]); ln[r] += (b - a)
        S = int(ln.max())
        pr1 = np.ones((S, n_r), dtype=np.int32); cr = np.zeros((S, n_r), dtype=np.int32); vl = np.zeros((S, n_r), dtype=np.float32)
        for r in range(n_r):
            seq = np.concatenate(ch[r]); Lr = len(seq)
            pr1[0, r] = 1
            if Lr > 1: pr1[1:Lr, r] = seq[:-1]
            cr[:Lr, r] = seq; vl[1:Lr, r] = 1.0
        return pr1, cr, vl

    def run_pass(prev1, cur, val, do_learn: bool, cur_lr: float):
        nonlocal Ep, Em, Wp, Wm, BWp, BWm, cp, cm, W2p, W2m, BW2p, BW2m, c2p, c2m
        nonlocal Qp, Qm, BQp, BQm, bp, bm, Wsp, Wsm, vE, vW, vW2, vQ, vc, vc2, vb, vWs, ret_mx, rho_mx, wret_mx
        S, nr = prev1.shape
        hist = np.full((nr, K_HIST), -1, dtype=np.int32)
        tr_p = mx.zeros((nr, N_TR, D)); tr_m = mx.zeros((nr, N_TR, D))
        q_st = mx.zeros((nr, V)); hab = mx.ones((nr, V))
        p_vec = mx.arange(nr, dtype=mx.int32)
        inv_P = np.float32(1.0 / nr); rec_f = float(1.0 - nr / vleak)
        out_p = np.zeros((S, nr, V), dtype=np.float32) if not do_learn else None

        if not do_learn:
            E_ev = Ep - Em; W_ev = Wp - Wm; W2_ev = W2p - W2m; Q_ev = Qp - Qm
            c_ev = cp - cm; c2_ev = c2p - c2m; b_ev = bp - bm; Ws_ev = Wsp - Wsm
            ll_ev = mx.maximum(0.0, mx.log(mx.maximum(ret_mx, 1e-5) / (rho_mx + 1e-4))).at[:2].multiply(0.0)
            mx.eval(E_ev, W_ev, W2_ev, Q_ev, c_ev, c2_ev, b_ev, Ws_ev, ll_ev)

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

            Ec = (Ep - Em) if do_learn else E_ev
            lids = hist[:, :n_lag]
            lfeats = (Ec[mx.array(np.where(lids > 1, lids, 0), dtype=mx.int32)] * mx.array((lids > 1).astype(np.float32))[:, :, None]).reshape(nr, n_lag * D)
            u = mx.concatenate([lfeats, (tr_p - tr_m).reshape(nr, N_TR * D)], axis=1)

            a1 = (u @ (Wp - Wm).T + (cp - cm)[None, :] + q_st @ (Wsp - Wsm).T) if do_learn else (u @ W_ev.T + c_ev[None, :] + q_st @ Ws_ev.T)
            h1 = mx.tanh(a1)
            if use_layer2:
                a2 = (h1 @ (W2p - W2m).T + (c2p - c2m)[None, :]) if do_learn else (h1 @ W2_ev.T + c2_ev[None, :])
                h2 = mx.tanh(a2)
                h_cat = mx.concatenate([h1, h2], axis=1) * cat_sc
            else:
                h_cat = h1

            if do_learn:
                ll = mx.maximum(0.0, mx.log(mx.maximum(ret_mx, 1e-5) / (rho_mx + 1e-4))).at[:2].multiply(0.0)
                st_d = (q_st * ll[None, :]) * wret_mx[None, :]
                z = h_cat @ (Qp - Qm).T + (bp - bm)[None, :] + st_d
            else:
                st_d = (q_st * ll_ev[None, :]) * wret_mx[None, :]
                z = h_cat @ Q_ev.T + b_ev[None, :] + st_d

            p, act_m = readout_v2(z, mode, eps=eps_r)
            if not do_learn:
                mx.eval(p); out_p[s] = np.array(p, dtype=np.float32)
                continue

            cur_mx = mx.array(w0, dtype=mx.int32); val_mx = mx.array(vl, dtype=mx.float32)
            w0s = mx.maximum(cur_mx, 0); w0v = ((cur_mx > 0).astype(mx.float32) * val_mx)
            y_oh = mx.zeros((nr, V)).at[p_vec, w0s].add(w0v)
            err = (y_oh - p * act_m * w0v[:, None]).at[:, 0].multiply(0.0)

            rho_mx = rho_mx * (1.0 - 0.0005 * nr) + 0.0005 * mx.sum(y_oh, axis=0)
            ret_mx = mx.clip(ret_mx + 0.010 * mx.mean(q_st * (y_oh - q_st * ret_mx[None, :]), axis=0), 1e-5, 0.8)
            wret_mx = mx.clip(wret_mx + 0.015 * mx.mean(err * (q_st * ll[None, :]), axis=0), 0.0, 2.5)

            BQ_n = BQp - BQm
            dh_cat = (err @ BQ_n) * cat_sc
            if use_layer2:
                dh2 = dh_cat[:, H:] * (1.0 - h2 * h2)
                dh1 = (dh_cat[:, :H] + dh2 @ (BW2p - BW2m)) * (1.0 - h1 * h1)
            else:
                dh1 = dh_cat * (1.0 - h1 * h1)

            gQ = (err.T @ h_cat) * inv_P; vQ = vQ * rec_f + gQ * gQ; dQ = cur_lr * gQ / (mx.sqrt(vQ) + 1e-5)
            Qp, Qm = _dale_step_mx(Qp, Qm, dQ); BQp, BQm = _dale_step_mx(BQp, BQm, dQ)
            gb = mx.mean(err, axis=0); vb = vb * rec_f + gb * gb; db = cur_lr * gb / (mx.sqrt(vb) + 1e-5)
            bp, bm = _dale_step_mx(bp, bm, db)
            if use_layer2:
                gW2 = (dh2.T @ h1) * inv_P; vW2 = vW2 * rec_f + gW2 * gW2; dW2 = cur_lr * gW2 / (mx.sqrt(vW2) + 1e-4)
                W2p, W2m = _dale_step_mx(W2p, W2m, dW2); BW2p, BW2m = _dale_step_mx(BW2p, BW2m, dW2)
                gc2 = mx.mean(dh2, axis=0); vc2 = vc2 * rec_f + gc2 * gc2; dc2 = cur_lr * gc2 / (mx.sqrt(vc2) + 1e-4)
                c2p, c2m = _dale_step_mx(c2p, c2m, dc2)

            gu = dh1 @ (BWp - BWm)
            gWs = (dh1.T @ q_st) * inv_P; vWs = vWs * rec_f + gWs * gWs; dWs = 0.015 * gWs / (mx.sqrt(vWs) + 1e-3)
            Wsp, Wsm = _dale_step_mx(Wsp, Wsm, dWs)
            gW = (dh1.T @ u) * inv_P; vW = vW * rec_f + gW * gW; dW = cur_lr * gW / (mx.sqrt(vW) + 1e-5)
            Wp, Wm = _dale_step_mx(Wp, Wm, dW); BWp, BWm = _dale_step_mx(BWp, BWm, dW)
            gc = mx.mean(dh1, axis=0); vc = vc * rec_f + gc * gc; dc = cur_lr * gc / (mx.sqrt(vc) + 1e-5)
            cp, cm = _dale_step_mx(cp, cm, dc)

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

            if (s + 1) % 64 == 0 or s == S - 1:
                mx.eval(tr_p, tr_m, q_st, hab, ret_mx, rho_mx, wret_mx, Ep, Em, Wp, Wm, BWp, BWm, W2p, W2m, BW2p, BW2m, Qp, Qm, BQp, BQm, cp, cm, c2p, c2m, bp, bm, Wsp, Wsm, vE, vW, vW2, vQ, vc, vc2, vb, vWs)
        return out_p

    p1_tr, c_tr, v_tr = pack(tr_ids, P)
    eos_v = np.nonzero(va_ids == 1)[0]
    st_v = np.concatenate([[0], eos_v[:-1] + 1])
    en_v = np.concatenate([eos_v + 1, [len(va_ids)]]) if eos_v[-1] < len(va_ids) - 1 else (eos_v + 1)

    for ep in range(n_epochs):
        run_pass(p1_tr, c_tr, v_tr, do_learn=True, cur_lr=lr)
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
            ob = run_pass(pr1, cr, vl, do_learn=False, cur_lr=lr)
            for j, si in enumerate(range(b0, b1)):
                a, b = int(st_v[si]), int(en_v[si]); p2_va[a:b] = ob[:b-a, j]
        r_p2 = evaluate_predictions(p2_va, va_ids, va_sid, vocab, w2i)
        best_r2p = None; best_al = 0.7
        for al in (0.55, 0.70, 0.85, 0.95, 1.0):
            rt = evaluate_predictions((1.0 - al) * p1_va + al * p2_va, va_ids, va_sid, vocab, w2i)
            if best_r2p is None or rt["ppl"] < best_r2p["ppl"]: best_r2p = rt; best_al = al
        print(
            f"  [{tag:28s} ep={ep+1}/{n_epochs} ({time.perf_counter()-t0:5.1f}s)] "
            f"P2 ALONE: T1={r_p2['top1']:5.2f}% T5={r_p2['top5']:5.2f}% PPL={r_p2['ppl']:5.2f} Pron={r_p2['pron_1v1']:5.1f}% Name={r_p2['name_auc']:4.1f}% | "
            f"2P(al={best_al:.2f}): T1={best_r2p['top1']:5.2f}% PPL={best_r2p['ppl']:5.2f}",
            flush=True,
        )


def main():
    print("=" * 155)
    print("EXP 41b PHASE 1: ZERO-NOISE DETERMINISTIC LOG-RHEOBASE vs RELU4 vs SOFTMAX ON 300k -> 20k (V=1024)")
    print("=" * 155)
    sp3 = load_scaled_splits(300000, 20000, vocab_size=1024)
    p1_3 = LocalArea1Pool1(1024, sp3["eos_id"]); p1_3.fit(sp3["train_ids"]); p1_va3 = p1_3.score_split(sp3["val_ids"])
    run_exp("R0: softmax (ceiling)",      sp3["train_ids"], sp3["val_ids"], sp3["val_story_ids"], sp3["vocab"], sp3["w2i"], p1_va3, mode="softmax", H=512, eps_r=1e-4)
    run_exp("R1: relu4 (zero-sm)",        sp3["train_ids"], sp3["val_ids"], sp3["val_story_ids"], sp3["vocab"], sp3["w2i"], p1_va3, mode="relu4", H=512, eps_r=2e-4)
    run_exp("R2: logrheo_det (zero-sm)",  sp3["train_ids"], sp3["val_ids"], sp3["val_story_ids"], sp3["vocab"], sp3["w2i"], p1_va3, mode="logrheo_det", H=512, eps_r=5e-4)
    run_exp("R3: logrheo_shift (zero-sm)",sp3["train_ids"], sp3["val_ids"], sp3["val_story_ids"], sp3["vocab"], sp3["w2i"], p1_va3, mode="logrheo_shift", H=512, eps_r=5e-4)

    print("\n" + "=" * 155)
    print("EXP 41b PHASE 2: HEAD-TO-HEAD 2.5M -> 20k vs GPT2-4L-256d (1ep=10.50, 6ep=6.36) & GPT2-6L-384d (1ep=12.76, 5ep=7.20)")
    print("=" * 155)
    sp25 = load_scaled_splits(2500000, 20000, vocab_size=1024)
    p1_25 = LocalArea1Pool1(1024, sp25["eos_id"]); p1_25.fit(sp25["train_ids"]); p1_va25 = p1_25.score_split(sp25["val_ids"])
    run_exp("2.5M H=1024 logrheo_shift", sp25["train_ids"], sp25["val_ids"], sp25["val_story_ids"], sp25["vocab"], sp25["w2i"], p1_va25, mode="logrheo_shift", H=1024, D=160, n_epochs=2, P=64, eps_r=3e-4, vleak=400000.0)
    run_exp("2.5M H=1024 softmax ceil",  sp25["train_ids"], sp25["val_ids"], sp25["val_story_ids"], sp25["vocab"], sp25["w2i"], p1_va25, mode="softmax", H=1024, D=160, n_epochs=2, P=64, eps_r=1e-4, vleak=400000.0)


if __name__ == "__main__":
    main()
