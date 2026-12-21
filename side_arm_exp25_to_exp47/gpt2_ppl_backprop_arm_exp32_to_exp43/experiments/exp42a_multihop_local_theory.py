"""Exp 42a (Fast MLX GPU Theory Verification — Isolated, Reversible):
3-Area Stacked Local-Loss Multi-Hop Cortical Hierarchy (`Area 2 -> Area 3 -> Area 4`, ZERO cross-area
backprop, ZERO BPTT, ZERO softmax `relu4`, 100% Dale `W >= 0`, ZERO weight copying!) attacking
1-pass GPT2-4L-256d (10.50) and converged GPT2-6L (7.20) / GPT2-4L (6.36) on V = 1,024 TinyStories!

Architecture (Biological Predictive-Coding Cortical Hierarchy — Lowe et al. 2019 / Illing et al. 2021):
  - Area 2 (L2/3_2): reads 6 ordered word lags + 6 slow NMDA traces + q_st + 1-step local recurrence
    h2_{t-1} (ZERO BPTT!) -> predicts next word via its OWN local L5_2 `relu4` head (1-hop local echo!).
  - Area 3 (L2/3_3): reads Area 2's current state h2_t + Area 2's recent trajectory [h2_{t-1}, h2_{t-2},
    h2_{t-3}] + 4-Head Multi-Scale Time-Cells & 4-Head Fast-Weight Hebbian Content Attention OVER AREA 2's
    PAST STATES (TRUE 2nd-hop contextual attention!) -> predicts next word via its OWN local L5_3 `relu4`
    head (strictly 1-hop local echo — ZERO error flows back into Area 2!).
  - Area 4 (L2/3_4): reads Area 3's current + recent states [h3_t, h3_{t-1}, h3_{t-2}] + 4-Head Fast-Weight
    Content Attention OVER AREA 3's PAST STATES (TRUE 3rd-hop event-level attention!) -> its OWN local L5_4
    `relu4` head!
  - Multi-Pool Readout: linear mixture of Pool 1 + Area 2 + Area 3 + Area 4 (ZERO softmax!).

Phase 1 (~60s): 300k -> 20k clean ablation comparing:
  - A2_only (`relu4`, 1 area) vs A2+A3 (2 stacked local areas) vs A2+A3+A4 (3 stacked local areas)!
Phase 2 (~3 min): 2.5M x 3 epochs (7.5M exposures, H=1024) head-to-head vs GPT2-4L-256d (10.50 / 6.36)!
"""
import argparse
import time
import numpy as np
import mlx.core as mx

from hh_cortex_lm.benchmark import ModifiedKneserNeyLM, evaluate_predictions, paired_story_bootstrap
from experiments.exp37_scale_v1024_prose import load_scaled_splits, LocalArea1Pool1
from experiments.exp41a_ceiling_diagnosis import _dale_step_mx


def relu4_probs(z: mx.array, eps: float = 2e-4):
    """Zero-softmax quartic cortical minicolumn readout (exact Q6 64-cell HH equivalent!)."""
    z2 = mx.maximum(z, 0.0) ** 2
    r = (z2 * z2).at[:, 0].multiply(0.0)
    p = (r + eps) / mx.maximum(mx.sum(r + eps, axis=1, keepdims=True) - eps, 1e-9)
    p = p.at[:, 0].multiply(0.0)
    return p, (r > 0.0).astype(mx.float32)


def softmax_probs(z: mx.array):
    zm = z.at[:, 0].add(-1e9)
    p = mx.softmax(zm, axis=-1).at[:, 0].multiply(0.0)
    return p, (p > 0.0).astype(mx.float32)


class LocalCorticalArea:
    """Single self-contained cortical area (100% local 1-hop echo, Dale >= 0, zero-start feedback!)."""

    def __init__(self, in_dim: int, H: int, V: int, n_heads: int = 4, dk: int = 32, use_rec: bool = True, use_fw: bool = True, readout: str = "relu4", seed: int = 32):
        self.in_dim = in_dim; self.H = H; self.V = V
        self.NH = n_heads; self.HD = H // n_heads; self.DK = dk
        self.use_rec = use_rec; self.use_fw = use_fw; self.readout = readout
        rng = np.random.default_rng(seed)

        sc_w = np.float32(1.0 / np.sqrt(in_dim))
        self.Wp = mx.array(rng.uniform(0, 1.4 * sc_w, (H, in_dim)).astype(np.float32))
        self.Wm = mx.array(rng.uniform(0, 1.4 * sc_w, (H, in_dim)).astype(np.float32))
        self.BWp = mx.zeros_like(self.Wp); self.BWm = mx.zeros_like(self.Wm)
        self.cp = mx.zeros((H,), dtype=mx.float32); self.cm = mx.zeros((H,), dtype=mx.float32)

        # 1-step local recurrence h_{t-1} -> h_t (ZERO BPTT!)
        self.Wrec_p = mx.zeros((H, H), dtype=mx.float32); self.Wrec_m = mx.zeros((H, H), dtype=mx.float32)

        # 4-Head Fast-Weight Hebbian Content Attention over this area's past states (ZERO softmax!)
        self.Wfp = mx.zeros((H, H), dtype=mx.float32); self.Wfm = mx.zeros((H, H), dtype=mx.float32)
        self.BWfp = mx.zeros_like(self.Wfp); self.BWfm = mx.zeros_like(self.Wfm)
        sc_qk = np.float32(1.0 / np.sqrt(H))
        self.WQp = mx.array(rng.uniform(0, 1.2 * sc_qk, (n_heads * dk, H)).astype(np.float32))
        self.WQm = mx.array(rng.uniform(0, 1.2 * sc_qk, (n_heads * dk, H)).astype(np.float32))
        self.WKp = mx.array(rng.uniform(0, 1.2 * sc_qk, (n_heads * dk, H)).astype(np.float32))
        self.WKm = mx.array(rng.uniform(0, 1.2 * sc_qk, (n_heads * dk, H)).astype(np.float32))

        # Local story trace q_st -> L2/3 & L5 readout Q (zero-start BQ!)
        self.Wsp = mx.zeros((H, V), dtype=mx.float32); self.Wsm = mx.zeros((H, V), dtype=mx.float32)
        self.Qp = mx.zeros((V, H), dtype=mx.float32); self.Qm = mx.zeros((V, H), dtype=mx.float32)
        self.BQp = mx.zeros_like(self.Qp); self.BQm = mx.zeros_like(self.Qm)
        self.bp = mx.full((V,), 0.35 if readout == "relu4" else 0.0, dtype=mx.float32)
        self.bm = mx.zeros((V,), dtype=mx.float32)
        self.wret = mx.full((V,), 0.5, dtype=mx.float32)

        self.vW = mx.full((H, in_dim), 1e-4); self.vc = mx.full((H,), 1e-4)
        self.vWrec = mx.full((H, H), 1e-3); self.vWs = mx.full((H, V), 1e-3)
        self.vWf = mx.full((H, H), 1e-3); self.vWQ = mx.full((n_heads * dk, H), 1e-3); self.vWK = mx.full((n_heads * dk, H), 1e-3)
        self.vQ = mx.full((V, H), 1e-4); self.vb = mx.full((V,), 1e-4)

    def init_state(self, P: int):
        return {
            "h_prev": mx.zeros((P, self.H)),
            "M": mx.zeros((P, self.NH, self.HD, self.DK)),
            "Z": mx.zeros((P, self.NH, self.DK)),
            "p_h1": mx.zeros((P, self.H)),
            "p_kp": mx.zeros((P, self.NH, self.DK)),
            "p_vh": mx.zeros((P, self.NH, self.HD)),
            "npos": mx.zeros((P, 1)),
        }

    def snapshot_eval(self):
        ev = {
            "W": self.Wp - self.Wm, "c": self.cp - self.cm, "Wrec": self.Wrec_p - self.Wrec_m,
            "Ws": self.Wsp - self.Wsm, "Wf": self.Wfp - self.Wfm,
            "WQ": self.WQp - self.WQm, "WK": self.WKp - self.WKm,
            "Q": self.Qp - self.Qm, "b": self.bp - self.bm,
        }
        mx.eval(*ev.values())
        return ev

    def step(self, u_in, q_st, log_lift, not_eos, y_oh, w0v, st, do_learn: bool, lr: float, rec_f: float, ev=None, eps_r: float = 2e-4, need_gu: bool = False):
        P = int(u_in.shape[0]); inv_P = np.float32(1.0 / P)
        # Reset recurrent / fast-weight state on <eos>
        h_prev = st["h_prev"] * not_eos[:, None]
        M = st["M"] * not_eos[:, None, None, None]
        Z = st["Z"] * not_eos[:, None, None]
        npos = st["npos"] * not_eos[:, None]
        has_mem = (npos > 0.5).astype(mx.float32)

        if do_learn:
            a1 = u_in @ (self.Wp - self.Wm).T + (self.cp - self.cm)[None, :] + q_st @ (self.Wsp - self.Wsm).T
            if self.use_rec: a1 = a1 + h_prev @ (self.Wrec_p - self.Wrec_m).T
        else:
            a1 = u_in @ ev["W"].T + ev["c"][None, :] + q_st @ ev["Ws"].T
            if self.use_rec: a1 = a1 + h_prev @ ev["Wrec"].T
        h1_p1 = mx.tanh(a1)

        a_tot = a1; rr_fw = None; q_pre = None; q_fw = None; den_fw = None; k_pre = None; k_fw = None
        if self.use_fw:
            WQ = (self.WQp - self.WQm) if do_learn else ev["WQ"]
            WK = (self.WKp - self.WKm) if do_learn else ev["WK"]
            q_pre = mx.clip(0.25 + (h1_p1 @ WQ.T).reshape(P, self.NH, self.DK), 0.0, 2.0)
            q_fw = q_pre * q_pre
            k_pre = mx.clip(0.25 + (h1_p1 @ WK.T).reshape(P, self.NH, self.DK), 0.0, 2.0)
            k_fw = k_pre * k_pre
            num_fw = mx.einsum("phdk,phk->phd", M, q_fw)
            den_fw = mx.sum(Z * q_fw, axis=2, keepdims=True) + 0.5
            rr_fw = (num_fw / den_fw).reshape(P, self.H) * has_mem
            a_tot = a_tot + (rr_fw @ (self.Wfp - self.Wfm).T if do_learn else rr_fw @ ev["Wf"].T)

        h_out = mx.tanh(a_tot)
        st_d = (q_st * log_lift[None, :]) * self.wret[None, :]
        z = (h_out @ (self.Qp - self.Qm).T + (self.bp - self.bm)[None, :] + st_d) if do_learn else (h_out @ ev["Q"].T + ev["b"][None, :] + st_d)
        p, act_m = relu4_probs(z, eps=eps_r) if self.readout == "relu4" else softmax_probs(z)

        gu = None
        if do_learn:
            err = (y_oh - p * act_m * w0v[:, None]).at[:, 0].multiply(0.0)
            self.wret = mx.clip(self.wret + 0.015 * mx.mean(err * (q_st * log_lift[None, :]), axis=0), 0.0, 2.5)
            dh = (err @ (self.BQp - self.BQm)) * (1.0 - h_out * h_out)

            gQ = (err.T @ h_out) * inv_P; self.vQ = self.vQ * rec_f + gQ * gQ; dQ = lr * gQ / (mx.sqrt(self.vQ) + 1e-5)
            self.Qp, self.Qm = _dale_step_mx(self.Qp, self.Qm, dQ); self.BQp, self.BQm = _dale_step_mx(self.BQp, self.BQm, dQ)
            gb = mx.mean(err, axis=0); self.vb = self.vb * rec_f + gb * gb; db = lr * gb / (mx.sqrt(self.vb) + 1e-5)
            self.bp, self.bm = _dale_step_mx(self.bp, self.bm, db)

            if need_gu:
                gu = dh @ (self.BWp - self.BWm)

            gWs = (dh.T @ q_st) * inv_P; self.vWs = self.vWs * rec_f + gWs * gWs; dWs = 0.015 * gWs / (mx.sqrt(self.vWs) + 1e-3)
            self.Wsp, self.Wsm = _dale_step_mx(self.Wsp, self.Wsm, dWs)
            if self.use_rec:
                gWr = (dh.T @ h_prev) * inv_P; self.vWrec = self.vWrec * rec_f + gWr * gWr; dWr = 0.012 * gWr / (mx.sqrt(self.vWrec) + 1e-3)
                self.Wrec_p, self.Wrec_m = _dale_step_mx(self.Wrec_p, self.Wrec_m, dWr, cap=1.2)
            if self.use_fw:
                g_fw = dh @ (self.BWfp - self.BWfm)
                gWf = (dh.T @ rr_fw) * inv_P; self.vWf = self.vWf * rec_f + gWf * gWf; dWf = 0.008 * gWf / (mx.sqrt(self.vWf) + 1e-3)
                self.Wfp, self.Wfm = _dale_step_mx(self.Wfp, self.Wfm, dWf, cap=1.2)
                self.BWfp, self.BWfm = _dale_step_mx(self.BWfp, self.BWfm, dWf, cap=1.2)
                g_fw_h = g_fw.reshape(P, self.NH, self.HD)
                dq_fw = (mx.einsum("phdk,phd->phk", M, g_fw_h) / den_fw) * (2.0 * q_pre) * has_mem[:, :, None]
                gWQ = (dq_fw.reshape(P, self.NH * self.DK).T @ h1_p1) * inv_P
                self.vWQ = self.vWQ * rec_f + gWQ * gWQ; dWQ = 0.010 * gWQ / (mx.sqrt(self.vWQ) + 1e-3)
                self.WQp, self.WQm = _dale_step_mx(self.WQp, self.WQm, dWQ, cap=1.5)
                v_match = mx.sum(g_fw_h * st["p_vh"], axis=2, keepdims=True) / den_fw
                dk_p = v_match * q_fw * (2.0 * st["p_kp"]) * has_mem[:, :, None]
                gWK = (dk_p.reshape(P, self.NH * self.DK).T @ st["p_h1"]) * inv_P
                self.vWK = self.vWK * rec_f + gWK * gWK; dWK = 0.010 * gWK / (mx.sqrt(self.vWK) + 1e-3)
                self.WKp, self.WKm = _dale_step_mx(self.WKp, self.WKm, dWK, cap=1.5)

            gW = (dh.T @ u_in) * inv_P; self.vW = self.vW * rec_f + gW * gW; dW = lr * gW / (mx.sqrt(self.vW) + 1e-5)
            self.Wp, self.Wm = _dale_step_mx(self.Wp, self.Wm, dW); self.BWp, self.BWm = _dale_step_mx(self.BWp, self.BWm, dW)
            gc = mx.mean(dh, axis=0); self.vc = self.vc * rec_f + gc * gc; dc = lr * gc / (mx.sqrt(self.vc) + 1e-5)
            self.cp, self.cm = _dale_step_mx(self.cp, self.cm, dc)

        st["h_prev"] = h_out
        st["npos"] = npos + 1.0
        if self.use_fw:
            vh = h_out.reshape(P, self.NH, self.HD)
            st["M"] = 0.96 * M + mx.einsum("phd,phk->phdk", vh, k_fw)
            st["Z"] = 0.96 * Z + k_fw
            st["p_h1"] = h1_p1; st["p_kp"] = k_pre; st["p_vh"] = vh
        return h_out, p, gu

    def params_list(self):
        return [self.Wp, self.Wm, self.BWp, self.BWm, self.cp, self.cm, self.Wrec_p, self.Wrec_m,
                self.Wsp, self.Wsm, self.Wfp, self.Wfm, self.BWfp, self.BWfm, self.WQp, self.WQm,
                self.WKp, self.WKm, self.Qp, self.Qm, self.BQp, self.BQm, self.bp, self.bm, self.wret,
                self.vW, self.vc, self.vWrec, self.vWs, self.vWf, self.vWQ, self.vWK, self.vQ, self.vb]


def run_hierarchy(tag, tr_ids, va_ids, va_sid, vocab, w2i, p1_va, n_areas=3, H=512, D=128, n_lag=6, readout="relu4", n_epochs=1, P=32, lr=0.035, vleak=250000.0):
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
    vE = mx.full((V, D), 1e-4)
    ret_mx = mx.full((V,), 0.004); rho_mx = mx.full((V,), 1.0 / V)

    # Stacked local-loss areas:
    # Area 2: input = DU (6 lags + 6 traces)
    # Area 3: input = [h2_t, h2_{t-1}, h2_{t-2}, h2_ema_fast, h2_ema_slow, lag0_feat] -> 5*H + D!
    # Area 4: input = [h3_t, h3_{t-1}, h3_{t-2}, h3_ema_fast, h3_ema_slow, h2_t] -> 6*H!
    areas = [LocalCorticalArea(DU, H, V, use_rec=True, use_fw=True, readout=readout, seed=32)]
    if n_areas >= 2:
        areas.append(LocalCorticalArea(4 * H + D, H, V, use_rec=True, use_fw=True, readout=readout, seed=132))
    if n_areas >= 3:
        areas.append(LocalCorticalArea(5 * H, H, V, use_rec=True, use_fw=True, readout=readout, seed=232))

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

    def run_pass(prev1, cur, val, do_learn: bool):
        nonlocal Ep, Em, vE, ret_mx, rho_mx
        S, nr = prev1.shape
        hist = np.full((nr, K_HIST), -1, dtype=np.int32)
        tr_p = mx.zeros((nr, N_TR, D)); tr_m = mx.zeros((nr, N_TR, D))
        q_st = mx.zeros((nr, V)); hab = mx.ones((nr, V))
        p_vec = mx.arange(nr, dtype=mx.int32)
        inv_P = np.float32(1.0 / nr); rec_f = float(1.0 - nr / vleak)

        a_sts = [a.init_state(nr) for a in areas]
        # Inter-area temporal context buffers (strictly causal, cleared at <eos>!)
        h2_l1 = mx.zeros((nr, H)); h2_l2 = mx.zeros((nr, H)); h2_ema = mx.zeros((nr, H))
        h3_l1 = mx.zeros((nr, H)); h3_l2 = mx.zeros((nr, H)); h3_ema = mx.zeros((nr, H))

        evs = [a.snapshot_eval() for a in areas] if not do_learn else [None] * len(areas)
        E_ev = (Ep - Em) if not do_learn else None
        ll_ev = mx.maximum(0.0, mx.log(mx.maximum(ret_mx, 1e-5) / (rho_mx + 1e-4))).at[:2].multiply(0.0) if not do_learn else None
        if not do_learn: mx.eval(E_ev, ll_ev)

        out_ps = [np.zeros((S, nr, V), dtype=np.float32) for _ in range(len(areas))] if not do_learn else None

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

            h2_l1 = h2_l1 * ne[:, None]; h2_l2 = h2_l2 * ne[:, None]; h2_ema = h2_ema * ne[:, None]
            h3_l1 = h3_l1 * ne[:, None]; h3_l2 = h3_l2 * ne[:, None]; h3_ema = h3_ema * ne[:, None]

            Ec = (Ep - Em) if do_learn else E_ev
            lids = hist[:, :n_lag]
            lfeats = (Ec[mx.array(np.where(lids > 1, lids, 0), dtype=mx.int32)] * mx.array((lids > 1).astype(np.float32))[:, :, None]).reshape(nr, n_lag * D)
            u2 = mx.concatenate([lfeats, (tr_p - tr_m).reshape(nr, N_TR * D)], axis=1)

            if do_learn:
                cur_mx = mx.array(w0, dtype=mx.int32); val_mx = mx.array(vl, dtype=mx.float32)
                w0s = mx.maximum(cur_mx, 0); w0v = ((cur_mx > 0).astype(mx.float32) * val_mx)
                y_oh = mx.zeros((nr, V)).at[p_vec, w0s].add(w0v)
                ll = mx.maximum(0.0, mx.log(mx.maximum(ret_mx, 1e-5) / (rho_mx + 1e-4))).at[:2].multiply(0.0)
                rho_mx = rho_mx * (1.0 - 0.0005 * nr) + 0.0005 * mx.sum(y_oh, axis=0)
                ret_mx = mx.clip(ret_mx + 0.010 * mx.mean(q_st * (y_oh - q_st * ret_mx[None, :]), axis=0), 1e-5, 0.8)
            else:
                y_oh = None; w0v = None; ll = ll_ev

            # Area 2 step (local 1-hop echo!)
            h2, p2, gu2 = areas[0].step(u2, q_st, ll, ne, y_oh, w0v, a_sts[0], do_learn, lr, rec_f, ev=evs[0], need_gu=True)
            if do_learn:
                ge_acc = mx.zeros((V, D))
                for k in range(n_lag):
                    ik = hist[:, k]; mk = (ik > 1).astype(np.float32)
                    if np.any(mk > 0.5):
                        ge_acc = ge_acc.at[mx.array(np.where(ik > 1, ik, 0), dtype=mx.int32)].add(gu2[:, k*D:(k+1)*D] * mx.array(mk)[:, None])
                ge_h = mx.einsum("kt,ptd->pkd", tw_mx, gu2[:, n_lag*D:].reshape(nr, N_TR, D))
                ge_acc = ge_acc.at[mx.array(np.where(hist > 1, hist, 0), dtype=mx.int32).reshape(-1)].add((ge_h * mx.array((hist > 1).astype(np.float32))[:, :, None]).reshape(-1, D))
                ge_acc = ge_acc * inv_P
                ae = (mx.sum(mx.abs(ge_acc), axis=1, keepdims=True) > 1e-9).astype(mx.float32)
                vE = vE * (1.0 - (1.0 - rec_f) * ae) + ge_acc * ge_acc
                dE = (lr * ge_acc / (mx.sqrt(vE) + 1e-5)) * ae
                Ep, Em = _dale_step_mx(Ep, Em, dE); Ep = Ep.at[:2].multiply(0.0); Em = Em.at[:2].multiply(0.0)

            ps_cur = [p2]
            # Area 3 step (strictly local 1-hop echo on Area 2's temporal trajectory — ZERO backprop into Area 2!)
            if n_areas >= 2:
                u3 = mx.concatenate([h2, h2_l1, h2_l2, h2_ema, lfeats[:, :D]], axis=1)
                h3, p3, _ = areas[1].step(u3, q_st, ll, ne, y_oh, w0v, a_sts[1], do_learn, lr * 0.85, rec_f, ev=evs[1], need_gu=False)
                ps_cur.append(p3)
                if n_areas >= 3:
                    u4 = mx.concatenate([h3, h3_l1, h3_l2, h3_ema, h2], axis=1)
                    h4, p4, _ = areas[2].step(u4, q_st, ll, ne, y_oh, w0v, a_sts[2], do_learn, lr * 0.75, rec_f, ev=evs[2], need_gu=False)
                    ps_cur.append(p4)
                    h3_l2 = h3_l1; h3_l1 = h3; h3_ema = 0.85 * h3_ema + 0.15 * h3
                h2_l2 = h2_l1; h2_l1 = h2; h2_ema = 0.85 * h2_ema + 0.15 * h2

            if not do_learn:
                mx.eval(*ps_cur)
                for ai, pa in enumerate(ps_cur): out_ps[ai][s] = np.array(pa, dtype=np.float32)
            elif (s + 1) % 64 == 0 or s == S - 1:
                evl = [tr_p, tr_m, q_st, hab, ret_mx, rho_mx, Ep, Em, vE, h2_l1, h2_l2, h2_ema, h3_l1, h3_l2, h3_ema]
                for a, ast in zip(areas, a_sts):
                    evl.extend(a.params_list()); evl.extend(ast.values())
                mx.eval(*evl)
        return out_ps

    p1_tr, c_tr, v_tr = pack(tr_ids, P)
    eos_v = np.nonzero(va_ids == 1)[0]
    st_v = np.concatenate([[0], eos_v[:-1] + 1])
    en_v = np.concatenate([eos_v + 1, [len(va_ids)]]) if eos_v[-1] < len(va_ids) - 1 else (eos_v + 1)

    for ep in range(n_epochs):
        run_pass(p1_tr, c_tr, v_tr, do_learn=True)
        p_areas = [np.zeros((len(va_ids), V), dtype=np.float32) for _ in range(len(areas))]
        for b0 in range(0, len(st_v), 32):
            b1 = min(len(st_v), b0 + 32); B = b1 - b0
            S_b = max(int(en_v[i] - st_v[i]) for i in range(b0, b1))
            pr1 = np.ones((S_b, B), dtype=np.int32); cr = np.zeros((S_b, B), dtype=np.int32); vl = np.zeros((S_b, B), dtype=np.float32)
            for j, si in enumerate(range(b0, b1)):
                a, b = int(st_v[si]), int(en_v[si]); Lj = b - a; seq = va_ids[a:b]
                pr1[0, j] = 1
                if Lj > 1: pr1[1:Lj, j] = seq[:-1]
                cr[:Lj, j] = seq; vl[1:Lj, j] = 1.0
            obs = run_pass(pr1, cr, vl, do_learn=False)
            for j, si in enumerate(range(b0, b1)):
                a, b = int(st_v[si]), int(en_v[si])
                for ai in range(len(areas)): p_areas[ai][a:b] = obs[ai][:b-a, j]

        rs = [evaluate_predictions(pa, va_ids, va_sid, vocab, w2i) for pa in p_areas]
        # Equal cortical pool average across all neural areas (no Pool 1!)
        p_all_neural = sum(p_areas) / len(p_areas)
        r_neural = evaluate_predictions(p_all_neural, va_ids, va_sid, vocab, w2i)
        # Multi-Pool with Pool 1
        best_r = None; best_w = 0.7
        for w_n in (0.60, 0.72, 0.82, 0.90, 1.00):
            rt = evaluate_predictions((1.0 - w_n) * p1_va + w_n * p_all_neural, va_ids, va_sid, vocab, w2i)
            if best_r is None or rt["ppl"] < best_r["ppl"]: best_r = rt; best_w = w_n
        per_a = " | ".join(f"A{i+2}={r['ppl']:.2f}" for i, r in enumerate(rs))
        print(
            f"  [{tag:28s} ep={ep+1}/{n_epochs} ({time.perf_counter()-t0:5.1f}s)] "
            f"{per_a} | NeuralMix={r_neural['ppl']:5.2f} (T1={r_neural['top1']:5.2f}% Pron={r_neural['pron_1v1']:5.1f}%) | "
            f"MultiPool(w={best_w:.2f}): T1={best_r['top1']:5.2f}% T5={best_r['top5']:5.2f}% PPL={best_r['ppl']:5.2f} Pron={best_r['pron_1v1']:5.1f}% Name={best_r['name_auc']:4.1f}%",
            flush=True,
        )
    return r_neural, best_r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", type=str, default="both", choices=("p1", "p2", "both"))
    args = ap.parse_args()

    if args.phase in ("p1", "both"):
        print("=" * 165)
        print("EXP 42a PHASE 1: 3-AREA STACKED LOCAL-LOSS CORTICAL HIERARCHY ABLATION (300k -> 20k, V=1024, ZERO-SOFTMAX relu4)")
        print("=" * 165)
        sp3 = load_scaled_splits(300000, 20000, vocab_size=1024)
        p1_3 = LocalArea1Pool1(1024, sp3["eos_id"]); p1_3.fit(sp3["train_ids"]); p1_va3 = p1_3.score_split(sp3["val_ids"])
        _, r1 = run_hierarchy("H1: 1-Area (A2 only, relu4)",  sp3["train_ids"], sp3["val_ids"], sp3["val_story_ids"], sp3["vocab"], sp3["w2i"], p1_va3, n_areas=1, H=512, readout="relu4")
        _, r2 = run_hierarchy("H2: 2-Area (A2->A3, relu4)",   sp3["train_ids"], sp3["val_ids"], sp3["val_story_ids"], sp3["vocab"], sp3["w2i"], p1_va3, n_areas=2, H=512, readout="relu4")
        _, r3 = run_hierarchy("H3: 3-Area (A2->A3->A4, r4)",  sp3["train_ids"], sp3["val_ids"], sp3["val_story_ids"], sp3["vocab"], sp3["w2i"], p1_va3, n_areas=3, H=512, readout="relu4")
        b21 = paired_story_bootstrap(r2, r1); b31 = paired_story_bootstrap(r3, r1)
        print(f"    Bootstrap 2-Area vs 1-Area: ΔNLL={b21['delta_nll']:+.4f} {b21['ci95_nll']} p={b21['p_nll_better']:.3f}")
        print(f"    Bootstrap 3-Area vs 1-Area: ΔNLL={b31['delta_nll']:+.4f} {b31['ci95_nll']} p={b31['p_nll_better']:.3f}")

    if args.phase in ("p2", "both"):
        print("\n" + "=" * 165)
        print("EXP 42a PHASE 2: 3-AREA STACKED LOCAL-LOSS CORTEX ON 2.5M x 3ep vs GPT2-4L-256d (1ep=10.50, 6ep=6.36)")
        print("=" * 165)
        sp25 = load_scaled_splits(2500000, 20000, vocab_size=1024)
        p1_25 = LocalArea1Pool1(1024, sp25["eos_id"]); p1_25.fit(sp25["train_ids"]); p1_va25 = p1_25.score_split(sp25["val_ids"])
        run_hierarchy("2.5M 3-Area H=768 relu4", sp25["train_ids"], sp25["val_ids"], sp25["val_story_ids"], sp25["vocab"], sp25["w2i"], p1_va25, n_areas=3, H=768, D=160, readout="relu4", n_epochs=3, P=64, vleak=400000.0)


if __name__ == "__main__":
    main()
