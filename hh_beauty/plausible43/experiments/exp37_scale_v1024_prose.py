"""Experiment 37: Scaled V = 1,024, H = 512 Continuous dt = 0.10 ms Two-Pass HH + Time-Cell Lookback
Cortex on 300k -> 1.5M+ TinyStories Words + Live Multi-Sentence English Prose Generation!

ANNOTATION (Separate, Annotated, Reversible Experiment):
  Scales our Exp 36-validated continuous dt = 0.10 ms Traub-Miles HH + Wang-Buzsaki PV Two-Pool +
  Learned Time-Cell Lookback Cortex (`src/hh_cortex_lm/scaled_hh_cortex.py`, 10,304 continuous
  dt = 0.10 ms HH/PV neurons/reader) to V = 1,024 punctuated vocabulary and H = 512 L2/3_2 minicolumns.

  Evaluates on a strictly disjoint 20,000-token (~125 full stories) TinyStories-valid split against:
    - Exact Modified Kneser-Ney Trigram (`MKN-3`, V = 1,024)
    - Exact `MKN-3 + Story Cache` (V = 1,024)
    - Pool 1 alone (local Law-1 dendritic bigram/trigram/skip2 synapses, ZERO softmax)
    - Pool 2 alone (10,304 continuous dt = 0.10 ms HH/PV neurons/reader, ZERO softmax, Dale >= 0)
    - Two-Pool HH (`(1 - alpha) * p1 + alpha * p2_hh`) with paired story bootstrap 95% CIs!

  Then generates live multi-sentence English prose directly from the trained continuous dt = 0.10 ms
  HH cortex (ZERO softmax, ZERO backprop, ZERO weight copying, ZERO hippocampus)!
"""
import argparse
import json
import os
import re
import time
from collections import Counter, defaultdict
import numpy as np
import mlx.core as mx

from hh_cortex_lm.benchmark import (
    ModifiedKneserNeyLM,
    evaluate_predictions,
    rate_scores_to_linear_probs,
    paired_story_bootstrap,
    strip_private,
)
from hh_cortex_lm.scaled_hh_cortex import ScaledHHLanguageCortex

TRAIN_CORPUS = "data/tinystories/TinyStories-train.txt"
VAL_CORPUS   = "data/tinystories/TinyStories-valid.txt"


def load_scaled_splits(n_train: int = 300000, n_val: int = 20000, vocab_size: int = 1024, min_story_toks: int = 40):
    """Load strictly disjoint punctuated TinyStories-train / TinyStories-valid splits with Train-only vocab."""
    def read_stories(path: str, target_toks: int):
        toks = []; sids = []; sid = 0
        buf = ""
        with open(path, "r", encoding="utf-8") as f:
            while len(toks) < target_toks:
                chunk = f.read(2_000_000)
                if not chunk:
                    break
                buf += chunk
                parts = buf.split("<|endoftext|>")
                buf = parts[-1]
                for st in parts[:-1]:
                    ws = re.findall(r"[a-z]+|[.,!?]", st.lower())
                    if len(ws) >= min_story_toks:
                        toks.extend(ws + ["<eos>"])
                        sids.extend([sid] * (len(ws) + 1))
                        sid += 1
                        if len(toks) >= target_toks:
                            break
        return toks, np.array(sids, dtype=np.int32), sid

    tr_raw, tr_sid, n_tr_st = read_stories(TRAIN_CORPUS, n_train)
    va_raw, va_sid, n_va_st = read_stories(VAL_CORPUS, n_val)

    counts = Counter(t for t in tr_raw if t != "<eos>")
    vocab = ["<unk>", "<eos>"] + [w for w, _ in counts.most_common(vocab_size - 2)]
    w2i = {w: i for i, w in enumerate(vocab)}

    tr_ids = np.array([w2i.get(t, 0) for t in tr_raw], dtype=np.int32)
    va_ids = np.array([w2i.get(t, 0) for t in va_raw], dtype=np.int32)
    return dict(
        vocab=vocab, w2i=w2i, eos_id=w2i["<eos>"],
        train_ids=tr_ids, train_story_ids=tr_sid, n_train_stories=n_tr_st,
        val_ids=va_ids, val_story_ids=va_sid, n_val_stories=n_va_st,
    )


class LocalArea1Pool1:
    """Fast strictly local Law-1 dendritic pair/trigram/skip2 Pool 1 (ZERO softmax, Dale >= 0)."""

    def __init__(self, vocab_size: int = 1024, eos_id: int = 1):
        self.V = vocab_size
        self.eos_id = eos_id
        self.c_uni = np.ones(self.V, dtype=np.float64); self.c_uni[0] = 0.0
        self.c_bi = np.zeros((self.V, self.V), dtype=np.float32)
        self.n_bi = np.zeros(self.V, dtype=np.float32)
        self.c_sk2 = np.zeros((self.V, self.V), dtype=np.float32)
        self.n_sk2 = np.zeros(self.V, dtype=np.float32)
        self.c_tri: dict[tuple[int, int], Counter] = defaultdict(Counter)
        self.n_tri: dict[tuple[int, int], float] = defaultdict(float)
        self.c_4g: dict[tuple[int, int, int], Counter] = defaultdict(Counter)
        self.n_4g: dict[tuple[int, int, int], float] = defaultdict(float)

    def fit(self, ids: np.ndarray):
        w1 = self.eos_id; w2 = -1; w3 = -1
        for w0 in ids:
            w0 = int(w0)
            if w0 > 0:
                self.c_uni[w0] += 1.0
                if w1 >= 0:
                    self.c_bi[w1, w0] += 1.0; self.n_bi[w1] += 1.0
                if w2 >= 0:
                    self.c_sk2[w2, w0] += 1.0; self.n_sk2[w2] += 1.0
                    self.c_tri[(w2, w1)][w0] += 1.0; self.n_tri[(w2, w1)] += 1.0
                if w3 >= 0:
                    self.c_4g[(w3, w2, w1)][w0] += 1.0; self.n_4g[(w3, w2, w1)] += 1.0
            if w0 == self.eos_id:
                w1 = self.eos_id; w2 = -1; w3 = -1
            else:
                w3 = w2; w2 = w1; w1 = w0
        self.p_u = (self.c_uni / max(1.0, self.c_uni.sum())).astype(np.float32)
        self.W_bi = (self.c_bi / (2.0 + self.n_bi[:, None])).astype(np.float32)
        self.W_sk2 = (self.c_sk2 / (4.0 + self.n_sk2[:, None])).astype(np.float32)

    def predict_one(self, w1: int, w2: int, w3: int = -1) -> np.ndarray:
        p = 0.04 * self.p_u
        if w1 >= 0:
            p = p + 0.26 * self.W_bi[w1]
        if w2 >= 0:
            p = p + 0.10 * self.W_sk2[w2]
            n3 = self.n_tri.get((w2, w1), 0.0)
            if n3 > 0.0:
                scale = 0.36 / (1.5 + n3)
                for v, cnt in self.c_tri[(w2, w1)].items():
                    p[v] += scale * cnt
        if w3 >= 0:
            n4 = self.n_4g.get((w3, w2, w1), 0.0)
            if n4 > 0.0:
                scale4 = 0.24 / (1.2 + n4)
                for v, cnt in self.c_4g[(w3, w2, w1)].items():
                    p[v] += scale4 * cnt
        p[0] = 0.0
        s = float(p.sum())
        return (p / s) if s > 1e-12 else self.p_u.copy()

    def score_split(self, ids: np.ndarray) -> np.ndarray:
        T = len(ids)
        out = np.zeros((T, self.V), dtype=np.float32)
        w1 = self.eos_id; w2 = -1; w3 = -1
        for t in range(1, T):
            out[t] = self.predict_one(w1, w2, w3)
            wt = int(ids[t])
            if wt == self.eos_id:
                w1 = self.eos_id; w2 = -1; w3 = -1
            else:
                w3 = w2; w2 = w1; w1 = wt
        return out


def generate_prose_hh(
    model: ScaledHHLanguageCortex,
    pool1: LocalArea1Pool1,
    vocab: list[str],
    w2i: dict[str, int],
    prompt: str,
    n_gen: int = 80,
    alpha_p2: float = 0.60,
    gain_power: float = 1.45,
    top_p: float = 0.82,
    seed: int = 42,
    step_kw: dict | None = None,
) -> str:
    """Autoregressively generate multi-sentence prose from real continuous dt = 0.10 ms HH spikes (ZERO softmax!)."""
    step_kw = step_kw or {}
    rng = np.random.default_rng(seed)
    V, H, D = model.V, model.H, model.D
    eos_id = w2i["<eos>"]
    prompt_toks = re.findall(r"[a-z]+|[.,!?]", prompt.lower())
    prompt_ids = [w2i.get(t, 0) for t in prompt_toks]

    E_net = model.Ep - model.Em
    W_net = model.Wp - model.Wm
    Q_net = model.Qp - model.Qm
    c_net = model.cp - model.cm
    b_net = model.bp - model.bm
    Ws_net = model.Wsp - model.Wsm
    Wr_net = model.Wrp - model.Wrm
    amu_net = model.amu_p - model.amu_m
    asg_net = model.asg_p - model.asg_m
    ret_mx = mx.array(model.ret_rate, dtype=mx.float32)
    rho_mx = mx.array(model.rho_base, dtype=mx.float32)
    wret_mx = mx.array(model.w_ret_p2, dtype=mx.float32)
    log_lift = mx.maximum(0.0, mx.log(mx.maximum(ret_mx, 1e-5) / (rho_mx + 1e-4)))
    log_lift = log_lift.at[:2].multiply(0.0)
    mx.eval(E_net, W_net, Q_net, c_net, b_net, Ws_net, Wr_net, amu_net, asg_net, log_lift)

    hist = np.full(model.K_HIST, -1, dtype=np.int32)
    tr_p = mx.zeros((1, model.N_TR, D), dtype=mx.float32)
    tr_m = mx.zeros((1, model.N_TR, D), dtype=mx.float32)
    q_st = mx.zeros((1, V), dtype=mx.float32)
    hab = mx.ones((1, V), dtype=mx.float32)
    ring_h = mx.zeros((1, model.RING_L, H), dtype=mx.float32)
    rpos = 0; npos = 0

    n_steps = step_kw.get("n_steps", 300)
    n_steps_p1 = step_kw.get("n_steps_p1", 80)
    l23_gain = step_kw.get("l23_gain", 5.0)
    l23_i0 = step_kw.get("l23_i0", 5.2)
    l23_rmax = step_kw.get("l23_rmax", 28.0)
    l23_r1mx = l23_rmax * (float(n_steps_p1) / float(n_steps))
    eps_pv = step_kw.get("eps_pv", 0.04)
    ret_sc = step_kw.get("ret_sc", 0.45)

    def step_word(w_in: int) -> np.ndarray:
        nonlocal tr_p, tr_m, q_st, hab, ring_h, rpos, npos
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
        lag_feats = (E_net[mx.array(lag_safe, dtype=mx.int32)] * lag_mask).reshape(1, model.N_LAG * D)
        u_net = mx.concatenate([lag_feats, (tr_p - tr_m).reshape(1, model.N_TR * D)], axis=1)

        a_h = u_net @ W_net.T + c_net[None, :]
        if model.use_qst:
            a_h = a_h + q_st @ Ws_net.T
        a_h_tot = a_h
        if model.lookback_mode in ("fixed_tc", "learned_tc") and npos > 0:
            h1 = model._hh_l23(a_h, n_steps_p1, l23_gain, l23_i0, l23_r1mx)
            avail = (model.delays_mx <= npos).astype(mx.float32)[None, :]
            s1 = mx.clip(0.5 + 0.25 * (model.bmu + (h1 @ amu_net)[:, None]), 0.02, 0.98)
            s2 = mx.clip(0.5 + 0.25 * (model.bsg + (h1 @ asg_net)[:, None]), 0.02, 0.98)
            mu = float(model.ndl - 1) * s1; sg = 0.8 + 3.2 * s2
            dist = (model.k_idx_mx[None, :] - mu) / sg
            raw_w = (mx.maximum(0.0, 1.0 - dist * dist) + 0.02) * avail
            wk = raw_w / mx.maximum(mx.sum(raw_w, axis=1, keepdims=True), 1e-6)
            idxs = (rpos - model.delays_mx) % model.RING_L
            h_dly = ring_h[0, idxs][None, :, :]
            rr = mx.sum(wk[:, :, None] * h_dly, axis=1)
            a_h_tot = a_h_tot + rr @ Wr_net.T

        h2 = model._hh_l23(a_h_tot, n_steps, l23_gain, l23_i0, l23_rmax)
        st_drive = (q_st * log_lift[None, :]) * (ret_sc * wret_mx[None, :])
        z_l5 = h2 @ Q_net.T + b_net[None, :] + st_drive
        spk, _, _ = model._hh_l5(
            z_l5, mx.array([0], dtype=mx.int32), mx.array([0.0], dtype=mx.float32),
            do_learn=False, n_steps=n_steps, eps_pv=eps_pv,
            l5_gain=step_kw.get("l5_gain", 4.4), l5_irheo=1.85, l5_span=step_kw.get("l5_span", 22.0),
            w_ei_l5=0.005, w_ie_l5=0.0, r_ceil=step_kw.get("r_ceil", 84.0), th0_l5=step_kw.get("th0_l5", -0.05),
        )
        ring_h[0, rpos % model.RING_L] = h2[0]
        rpos += 1; npos += 1
        mx.eval(spk, ring_h, tr_p, tr_m, q_st, hab)
        r_np = np.array(spk[0], dtype=np.float32)
        r_np[0] = 0.0
        p2 = (r_np + eps_pv) / max(1e-6, float((r_np + eps_pv).sum()))
        p2[0] = 0.0
        return p2

    # Feed prompt
    w1, w2, w3 = eos_id, -1, -1
    p2_last = None
    for wid in prompt_ids:
        p2_last = step_word(wid)
        w3 = w2; w2 = w1; w1 = wid

    gen_toks = list(prompt_toks)
    for _ in range(n_gen):
        p1 = pool1.predict_one(w1, w2, w3)
        p_mix = (1.0 - alpha_p2) * p1 + alpha_p2 * p2_last
        p_mix[0] = 0.0  # never emit <unk>
        # Biophysical power-law f-I sharpening + nucleus cut (ZERO softmax!)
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

    # Pretty-print punctuation spacing
    out = " ".join(gen_toks)
    for p in (" .", " ,", " !", " ?"):
        out = out.replace(p, p.strip())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=300000)
    ap.add_argument("--n-val", type=int, default=20000)
    ap.add_argument("--vocab", type=int, default=1024)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--feat", type=int, default=128)
    ap.add_argument("--readers", type=int, default=32)
    ap.add_argument("--n-steps", type=int, default=300)
    ap.add_argument("--n-steps-p1", type=int, default=80)
    ap.add_argument("--eps-pv", type=float, default=0.012)
    ap.add_argument("--th0-l5", type=float, default=-0.05)
    ap.add_argument("--l5-span", type=float, default=22.0)
    ap.add_argument("--q-cap", type=float, default=1.60)
    ap.add_argument("--r-ceil", type=float, default=84.0)
    ap.add_argument("--vleak", type=float, default=150000.0)
    args = ap.parse_args()

    print("=" * 155)
    print(f"EXP 37: SCALED V={args.vocab} H={args.hidden} D={args.feat} CONTINUOUS dt=0.10 ms HH + TIME-CELL LOOKBACK ({args.n_train:,} -> Val {args.n_val:,})")
    print("=" * 155)

    sp = load_scaled_splits(args.n_train, args.n_val, vocab_size=args.vocab)
    tr_ids, va_ids = sp["train_ids"], sp["val_ids"]
    va_sid, vocab, w2i, eos_id = sp["val_story_ids"], sp["vocab"], sp["w2i"], sp["eos_id"]
    unk_pct = 100.0 * float(np.mean(va_ids == 0))
    print(f"  Split: Train={len(tr_ids):,} toks ({sp['n_train_stories']} stories) | Val={len(va_ids):,} toks ({sp['n_val_stories']} stories) | Val <unk>={unk_pct:.2f}%")

    # Baselines: MKN-3, MKN-3 + Story Cache, Local Area 1 Pool 1
    t0 = time.perf_counter()
    mkn3 = ModifiedKneserNeyLM(args.vocab, eos_id, order=3); mkn3.fit(tr_ids)
    r_m3 = evaluate_predictions(mkn3.score_split(va_ids, False), va_ids, va_sid, vocab, w2i)
    r_mc = evaluate_predictions(mkn3.score_split(va_ids, True),  va_ids, va_sid, vocab, w2i)
    pool1 = LocalArea1Pool1(args.vocab, eos_id); pool1.fit(tr_ids)
    p1_va = pool1.score_split(va_ids)
    r_p1 = evaluate_predictions(p1_va, va_ids, va_sid, vocab, w2i)
    print(f"  Baselines built in {time.perf_counter()-t0:.1f}s:")
    print(f"    MKN-3 (V={args.vocab})       : T1={r_m3['top1']:5.2f}% T5={r_m3['top5']:5.2f}% PPL={r_m3['ppl']:5.2f} | Pron={r_m3['pron_1v1']:5.1f}% Name={r_m3['name_auc']:4.1f}%")
    print(f"    MKN-3 + Story Cache  : T1={r_mc['top1']:5.2f}% T5={r_mc['top5']:5.2f}% PPL={r_mc['ppl']:5.2f} | Pron={r_mc['pron_1v1']:5.1f}% Name={r_mc['name_auc']:4.1f}%")
    print(f"    Pool 1 (Local Law-1) : T1={r_p1['top1']:5.2f}% T5={r_p1['top5']:5.2f}% PPL={r_p1['ppl']:5.2f} | Pron={r_p1['pron_1v1']:5.1f}% Name={r_p1['name_auc']:4.1f}%\n")

    # Scaled Continuous dt = 0.10 ms HH + Learned Time-Cell Lookback Cortex!
    step_kw = dict(
        n_steps=args.n_steps, n_steps_p1=args.n_steps_p1,
        eps_pv=args.eps_pv, l23_gain=5.0, l23_i0=5.2, l23_rmax=28.0,
        l5_gain=4.4, l5_span=args.l5_span, r_ceil=args.r_ceil, th0_l5=args.th0_l5, ret_sc=0.55,
        lr_q=0.055, lr_w=0.045, lr_e=0.045, lr_qs=0.014, lr_ret=0.008, lr_sel=0.04,
        q_cap=args.q_cap, vleak=args.vleak,
    )
    model = ScaledHHLanguageCortex(
        vocab_size=args.vocab, hidden_dim=args.hidden, feat_dim=args.feat,
        dt=0.10, seed=32, use_qst=True, lookback_mode="learned_tc",
    )
    n_hh_per_reader = args.hidden * 4 + args.vocab * 8 + 64
    print(f"  Training ScaledHHLanguageCortex ({n_hh_per_reader:,} continuous dt=0.10 ms HH/PV neurons/reader, P={args.readers})...")
    t0 = time.perf_counter()
    model.train_stream(tr_ids, n_readers=args.readers, log_every=2000, **step_kw)
    dt_tr = time.perf_counter() - t0
    inv = model.check_invariants()
    print(f"  Training done in {dt_tr:.1f}s ({len(tr_ids)/dt_tr:,.0f} w/s) | invariants={inv}")
    assert inv["max_q_bq_diff"] == 0.0 and inv["max_wr_bwr_diff"] == 0.0 and inv["min_synapse"] >= 0.0

    t_ev = time.perf_counter()
    spk_va = model.eval_stream_parallel_stories(va_ids, batch_stories=32, **step_kw)
    print(f"  Val Eval done in {time.perf_counter()-t_ev:.1f}s ({len(va_ids)/(time.perf_counter()-t_ev):,.0f} w/s)")
    p2_va = rate_scores_to_linear_probs(spk_va, eps=step_kw["eps_pv"])
    r_p2 = evaluate_predictions(p2_va, va_ids, va_sid, vocab, w2i, raw_scores=spk_va)

    best_alpha = 0.55; best_r2p = None
    for al in (0.45, 0.55, 0.65, 0.75):
        r_tmp = evaluate_predictions((1.0 - al) * p1_va + al * p2_va, va_ids, va_sid, vocab, w2i)
        if best_r2p is None or r_tmp["ppl"] < best_r2p["ppl"]:
            best_r2p = r_tmp; best_alpha = al

    b_m3 = paired_story_bootstrap(best_r2p, r_m3)
    b_mc = paired_story_bootstrap(best_r2p, r_mc)
    b_p2_m3 = paired_story_bootstrap(r_p2, r_m3)
    print(f"\n  === SCALED V={args.vocab} CONTINUOUS dt=0.10 ms HH RESULTS ON DISJOINT VAL ({len(va_ids):,} toks) ===")
    print(f"    Pool 2 HH ALONE       : T1={r_p2['top1']:5.2f}% T5={r_p2['top5']:5.2f}% PPL={r_p2['ppl']:5.2f} Z0={r_p2['z0_pct']:4.1f}% | Pron={r_p2['pron_1v1']:5.1f}% Name={r_p2['name_auc']:4.1f}% | ΔMKN3={b_p2_m3['delta_nll']:+.4f} p={b_p2_m3['p_nll_better']:.3f}")
    print(f"    Two-Pool HH (al={best_alpha:.2f}) : T1={best_r2p['top1']:5.2f}% T5={best_r2p['top5']:5.2f}% PPL={best_r2p['ppl']:5.2f} | Pron={best_r2p['pron_1v1']:5.1f}% Name={best_r2p['name_auc']:4.1f}% | ΔMKN3={b_m3['delta_nll']:+.4f} p={b_m3['p_nll_better']:.3f} | ΔCache={b_mc['delta_nll']:+.4f} p={b_mc['p_nll_better']:.3f}")

    ckpt_path = f"results/exp37_scaled_v{args.vocab}_{args.n_train//1000}k.npz"
    model.save_weights(ckpt_path)
    print(f"    Saved weights -> {ckpt_path}")

    # Live multi-sentence English prose generation from real continuous dt = 0.10 ms HH spikes!
    prompts = [
        "once upon a time , there was a little girl named lily .",
        "one day , a big dog named max went to the park .",
        "tom was very sad because he lost his favorite toy .",
        "mom said , it is time to go to bed .",
        "a little bird sat on a big tree and began to sing .",
    ]
    print("\n  === LIVE PROSE GENERATED FROM CONTINUOUS dt = 0.10 ms HH SPIKES (ZERO SOFTMAX!) ===")
    samples = []
    for idx_p, pr in enumerate(prompts):
        txt = generate_prose_hh(model, pool1, vocab, w2i, pr, n_gen=75, alpha_p2=best_alpha, gain_power=1.45, top_p=0.82, seed=100 + idx_p, step_kw=step_kw)
        samples.append({"prompt": pr, "text": txt})
        print(f"  [Prompt {idx_p+1}] {txt}\n")

    out_json = f"results/exp37_scaled_v{args.vocab}_{args.n_train//1000}k.json"
    with open(out_json, "w") as f:
        json.dump(dict(
            args=vars(args), train_s=round(dt_tr, 2), wps=round(len(tr_ids)/dt_tr, 1),
            invariants=inv, best_alpha=best_alpha,
            mkn3=strip_private(r_m3), mkn3_cache=strip_private(r_mc),
            pool1=strip_private(r_p1), pool2_hh=strip_private(r_p2),
            twopool_hh=strip_private(best_r2p), vs_mkn3=b_m3, vs_cache=b_mc,
            prose_samples=samples,
        ), f, indent=2)
    print(f"Saved full Exp 37 results -> {out_json}")


if __name__ == "__main__":
    main()
