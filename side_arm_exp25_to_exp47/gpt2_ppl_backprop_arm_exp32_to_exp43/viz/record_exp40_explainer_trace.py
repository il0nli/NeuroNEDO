"""Record 100% real Before-Training vs After-Training live writing + per-word continuous dt=0.10 ms
HH spike, 4-Head Time-Cell Lookback, and story-memory (`q_st`) traces from our frozen Exp 40
69,632-neuron LogRheo32HHCortex (`results/exp40_log32_q6_H1024_2500k_2ep.npz`) for Astra's
interactive explanatory artifact (`viz/hh_cortex_v1024_explainer.html`).
"""
import json
import re
import time
import numpy as np
import mlx.core as mx

from hh_cortex_lm.logrheo32_hh_cortex import LogRheo32HHCortex
from experiments.exp37_scale_v1024_prose import load_scaled_splits, LocalArea1Pool1

CKPT_PATH = "results/exp40_log32_q6_H1024_2500k_2ep.npz"
OUT_TRACE = "viz/exp40_explainer_trace.json"


def load_weights_into(model: LogRheo32HHCortex, path: str):
    z = np.load(path)
    for k in (
        "Ep", "Em", "Wp", "Wm", "BWp", "BWm", "Qp", "Qm", "BQp", "BQm",
        "cp", "cm", "bp", "bm", "Wsp", "Wsm", "Wrp", "Wrm", "BWrp", "BWrm",
        "Wfp", "Wfm", "BWfp", "BWfm", "WQp", "WQm", "WKp", "WKm",
        "amu_p", "amu_m", "asg_p", "asg_m", "bmu", "bsg",
    ):
        if k in z:
            setattr(model, k, mx.array(z[k], dtype=mx.float32))
    for k in ("ret_rate", "rho_base", "w_ret_p2"):
        if k in z:
            setattr(model, k, z[k].astype(np.float32))


def generate_traced_story(
    model: LogRheo32HHCortex,
    pool1: LocalArea1Pool1 | None,
    vocab: list[str],
    w2i: dict[str, int],
    prompt: str,
    n_gen: int = 65,
    alpha_p2: float = 0.65,
    gain_power: float = 1.35,
    top_p: float = 0.82,
    seed: int = 42,
    use_ior: bool = True,
):
    """Run real continuous dt=0.10 ms HH spikes and record complete per-token neural telemetry."""
    rng = np.random.default_rng(seed)
    V, H, D = model.V, model.H, model.D
    eos_id = w2i["<eos>"]
    prompt_toks = re.findall(r"[a-z]+|[.,!?]", prompt.lower())
    prompt_ids = [w2i.get(t, 0) for t in prompt_toks]

    E_ev = model.Ep - model.Em
    W_ev = model.Wp - model.Wm
    Q_ev = model.Qp - model.Qm
    c_ev = model.cp - model.cm
    b_ev = model.bp - model.bm
    Ws_ev = model.Wsp - model.Wsm
    Wr_ev = model.Wrp - model.Wrm
    Wf_ev = model.Wfp - model.Wfm
    WQ_ev = model.WQp - model.WQm
    WK_ev = model.WKp - model.WKm
    amu_ev = model.amu_p - model.amu_m
    asg_ev = model.asg_p - model.asg_m
    ret_mx = mx.array(model.ret_rate, dtype=mx.float32)
    rho_mx = mx.array(model.rho_base, dtype=mx.float32)
    wret_mx = mx.array(model.w_ret_p2, dtype=mx.float32)
    log_lift = mx.maximum(0.0, mx.log(mx.maximum(ret_mx, 1e-5) / (rho_mx + 1e-4))).at[:2].multiply(0.0)
    mx.eval(E_ev, W_ev, Q_ev, c_ev, b_ev, Ws_ev, Wr_ev, Wf_ev, WQ_ev, WK_ev, amu_ev, asg_ev, log_lift)

    hist = np.full(model.K_HIST, -1, dtype=np.int32)
    tr_p = mx.zeros((1, model.N_TR, D), dtype=mx.float32)
    tr_m = mx.zeros((1, model.N_TR, D), dtype=mx.float32)
    q_st = mx.zeros((1, V), dtype=mx.float32)
    hab = mx.ones((1, V), dtype=mx.float32)
    ring_h = mx.zeros((1, model.RING_L, H), dtype=mx.float32)
    M_fast = mx.zeros((1, model.N_HEADS, model.HD, model.DK), dtype=mx.float32)
    Z_fast = mx.zeros((1, model.N_HEADS, model.DK), dtype=mx.float32)
    rpos = 0; npos = 0; step_idx = 0

    n_steps = 300; n_steps_p1 = 80
    l23_gain = 5.0; l23_i0 = 5.2; l23_rmax = 28.0
    l23_r1mx = l23_rmax * (float(n_steps_p1) / float(n_steps))
    eps_pv = 0.04; ret_sc = 0.65; fw_gamma = 0.96
    delays = list(model.DELAYS)
    recent_content_ior = np.zeros(V, dtype=np.float32)  # biophysical short-term self-adaptation / IOR!

    def step_word(w_in: int):
        nonlocal tr_p, tr_m, q_st, hab, ring_h, M_fast, Z_fast, rpos, npos, step_idx, recent_content_ior
        step_idx += 1
        hist[1:] = hist[:-1]; hist[0] = w_in
        recent_content_ior *= 0.60
        if w_in > 1:
            recent_content_ior[w_in] = 1.0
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
        lag_feats = (E_ev[mx.array(lag_safe, dtype=mx.int32)] * lag_mask).reshape(1, model.N_LAG * D)
        u_net = mx.concatenate([lag_feats, (tr_p - tr_m).reshape(1, model.N_TR * D)], axis=1)

        a_h = u_net @ W_ev.T + c_ev[None, :] + q_st @ Ws_ev.T
        h1_p1 = model._hh_l23(a_h, n_steps_p1, l23_gain, l23_i0, l23_r1mx)
        a_h_tot = a_h

        tc_heads = []
        if npos > 0:
            avail = (model.delays_mx <= npos).astype(mx.float32)[None, None, :]
            s1 = mx.clip(0.5 + 0.25 * (model.bmu[None, :] + h1_p1 @ amu_ev.T), 0.02, 0.98)
            s2 = mx.clip(0.5 + 0.25 * (model.bsg[None, :] + h1_p1 @ asg_ev.T), 0.02, 0.98)
            mu_h = float(model.ndl - 1) * s1[:, :, None]
            sg_h = (0.8 + 3.2 * s2)[:, :, None]
            dist = (model.k_idx_mx[None, None, :] - mu_h) / sg_h
            raw_w = (mx.maximum(0.0, 1.0 - dist * dist) + 0.02) * avail
            wk_h = raw_w / mx.maximum(mx.sum(raw_w, axis=2, keepdims=True), 1e-6)
            idxs = (rpos - model.delays_mx) % model.RING_L
            h_dly_h = ring_h[0, idxs].reshape(1, model.ndl, model.N_HEADS, model.HD)
            rr_tc = mx.einsum("phk,pkhd->phd", wk_h, h_dly_h).reshape(1, H)
            a_h_tot = a_h_tot + rr_tc @ Wr_ev.T
            mx.eval(wk_h)
            wk_np = np.array(wk_h[0], dtype=np.float32)  # [4, 12]
            for hi in range(model.N_HEADS):
                # Weighted mean delay + peak delay for this head
                mean_d = float(np.sum(wk_np[hi] * np.array(delays, dtype=np.float32)))
                peak_i = int(np.argmax(wk_np[hi]))
                tc_heads.append({"mean_lag": round(mean_d, 1), "peak_lag": int(delays[peak_i]), "w": [round(float(x), 3) for x in wk_np[hi]]})

        k_pre = mx.clip(0.25 + (h1_p1 @ WK_ev.T).reshape(1, model.N_HEADS, model.DK), 0.0, 2.0)
        k_fw = k_pre * k_pre
        if model.use_fastweight and npos > 0:
            q_pre = mx.clip(0.25 + (h1_p1 @ WQ_ev.T).reshape(1, model.N_HEADS, model.DK), 0.0, 2.0)
            q_fw = q_pre * q_pre
            num_fw = mx.einsum("phdk,phk->phd", M_fast, q_fw)
            den_fw = mx.sum(Z_fast * q_fw, axis=2, keepdims=True) + 0.5
            rr_fw = (num_fw / den_fw).reshape(1, H)
            a_h_tot = a_h_tot + rr_fw @ Wf_ev.T

        h2 = model._hh_l23(a_h_tot, n_steps, l23_gain, l23_i0, l23_rmax)
        # Apply biophysical short-term adaptation / IOR to story-return drive so just-spoken word doesn't self-loop!
        if use_ior:
            ior_mask = mx.array(np.clip(1.0 - recent_content_ior, 0.0, 1.0), dtype=mx.float32)[None, :]
            st_drive = (q_st * ior_mask * log_lift[None, :]) * (ret_sc * wret_mx[None, :])
        else:
            st_drive = (q_st * log_lift[None, :]) * (ret_sc * wret_mx[None, :])

        z_l5 = h2 @ Q_ev.T + b_ev[None, :] + st_drive
        spk, _, _ = model._hh_l5(
            z_l5, mx.array([0], dtype=mx.int32), mx.array([0.0], dtype=mx.float32),
            do_learn=False, step_seed=step_idx + 99999, n_steps=n_steps, eps_pv=eps_pv,
            l5_gain=4.5, l5_irheo=1.85, th_scale=20.0, beta_log=0.45,
            r_ceil=420.0, th0_l5=0.20, sigma_ou=0.0, k_shunt=0.50, g_sh_max=0.14,
        )
        ring_h[0, rpos % model.RING_L] = h2[0]
        rpos += 1; npos += 1
        if model.use_fastweight:
            v_cur_h = h2.reshape(1, model.N_HEADS, model.HD)
            M_fast = fw_gamma * M_fast + mx.einsum("phd,phk->phdk", v_cur_h, k_fw)
            Z_fast = fw_gamma * Z_fast + k_fw

        mx.eval(spk, h2, q_st, ring_h, M_fast, Z_fast, tr_p, tr_m, hab)
        r_np = np.array(spk[0], dtype=np.float32); r_np[0] = 0.0
        h2_np = np.array(h2[0], dtype=np.float32)
        q_np = np.array(q_st[0], dtype=np.float32); q_np[:2] = 0.0
        p2 = (r_np + eps_pv) / max(1e-6, float((r_np + eps_pv).sum()))
        p2[0] = 0.0

        top_q = np.argsort(-q_np)[:5]
        story_mem = [[vocab[int(i)], round(float(q_np[i]), 2)] for i in top_q if q_np[i] > 0.08]
        telemetry = {
            "l23_mean_rate": round(float(h2_np.mean()), 3),
            "l23_active_pct": round(100.0 * float((h2_np > 0.05).mean()), 1),
            "l5_total_spikes": int(round(float(r_np.sum()))),
            "l5_active_words": int((r_np > 0.0).sum()),
            "tc_heads": tc_heads,
            "story_mem": story_mem,
        }
        return p2, r_np, telemetry

    w1, w2, w3 = eos_id, -1, -1
    p2_last = None; r_last = None; tel_last = None
    trace_steps = []
    for wid in prompt_ids:
        p2_last, r_last, tel_last = step_word(wid)
        trace_steps.append({"tok": vocab[wid], "is_prompt": True, "tel": tel_last})
        w3 = w2; w2 = w1; w1 = wid

    gen_toks = list(prompt_toks)
    for _ in range(n_gen):
        if pool1 is not None:
            p1 = pool1.predict_one(w1, w2, w3)
        else:
            p1 = np.full(V, 1.0 / (V - 1), dtype=np.float32); p1[0] = 0.0
        p_mix = (1.0 - alpha_p2) * p1 + alpha_p2 * p2_last
        p_mix[0] = 0.0
        # Gentle biophysical refractory suppression on exact duplicate word w1 (no "bird bird"!)
        if use_ior and w1 > 1 and vocab[w1] not in (".", ",", "!", "?"):
            p_mix[w1] *= 0.12

        p_sh = np.power(np.maximum(p_mix, 0.0), gain_power)
        order = np.argsort(-p_sh)
        ps = p_sh[order]; ps /= max(1e-12, float(ps.sum()))
        csum = np.cumsum(ps)
        cut = int(np.searchsorted(csum, top_p)) + 1
        cand = order[:max(2, cut)]
        probs = ps[:max(2, cut)]; probs /= probs.sum()
        nxt = int(rng.choice(cand, p=probs))

        top5 = []
        for idx_t in order[:5]:
            ii = int(idx_t)
            top5.append({
                "w": vocab[ii],
                "p_mix": round(float(p_mix[ii]), 4),
                "p1": round(float(p1[ii]), 4),
                "p2": round(float(p2_last[ii]), 4),
                "spk": int(round(float(r_last[ii]))),
            })

        tok_str = "<eos>" if nxt == eos_id else vocab[nxt]
        trace_steps.append({
            "tok": tok_str,
            "is_prompt": False,
            "chosen_spk": int(round(float(r_last[nxt]))),
            "chosen_p": round(float(p_mix[nxt]), 4),
            "top5": top5,
            "tel": tel_last,
        })
        gen_toks.append(tok_str)
        if nxt == eos_id:
            break
        p2_last, r_last, tel_last = step_word(nxt)
        w3 = w2; w2 = w1; w1 = nxt

    pretty = " ".join(t for t in gen_toks if t != "<eos>")
    for p in (" .", " ,", " !", " ?"):
        pretty = pretty.replace(p, p.strip())
    return pretty, trace_steps


def main():
    t0 = time.perf_counter()
    sp = load_scaled_splits(2500000, 20000, vocab_size=1024)
    vocab, w2i, eos_id = sp["vocab"], sp["w2i"], sp["eos_id"]

    pool1 = LocalArea1Pool1(1024, eos_id)
    pool1.fit(sp["train_ids"])

    prompts = [
        ("Lily & the Park", "once upon a time , there was a little girl named lily ."),
        ("Max the Big Dog", "one day , a big dog named max went to the park ."),
        ("Tom's Lost Toy",  "tom was very sad because he lost his favorite toy ."),
        ("Bedtime Story",   "mom said , it is time to go to bed ."),
        ("The Singing Bird","a little bird sat on a big tree and began to sing ."),
    ]

    # 1. BEFORE TRAINING (freshly initialized random Dale synapses, untrained HH cortex!)
    m_before = LogRheo32HHCortex(vocab_size=1024, hidden_dim=1024, feat_dim=160, n_lag=6, n_heads=4, key_dim=32, use_fastweight=True, dt=0.10, seed=32)
    before_stories = []
    for i, (title, pr) in enumerate(prompts):
        txt, tr = generate_traced_story(m_before, None, vocab, w2i, pr, n_gen=45, alpha_p2=0.65, seed=300 + i, use_ior=False)
        before_stories.append({"title": title, "prompt": pr, "text": txt, "steps": tr})
        print(f"  [BEFORE {i+1}] {txt[:160]}...")

    # 2. AFTER TRAINING (frozen Exp 40 69,632-neuron HH cortex trained on 2.5M x 2ep!)
    m_after = LogRheo32HHCortex(vocab_size=1024, hidden_dim=1024, feat_dim=160, n_lag=6, n_heads=4, key_dim=32, use_fastweight=True, dt=0.10, seed=32)
    load_weights_into(m_after, CKPT_PATH)
    after_stories = []
    for i, (title, pr) in enumerate(prompts):
        txt, tr = generate_traced_story(m_after, pool1, vocab, w2i, pr, n_gen=75, alpha_p2=0.65, gain_power=1.35, top_p=0.82, seed=300 + i, use_ior=True)
        after_stories.append({"title": title, "prompt": pr, "text": txt, "steps": tr})
        print(f"  [AFTER  {i+1}] {txt}\n")

    # 3. Real Q6 64-cell HH f-I curve data points (from probe_l5_fi_curve.py)
    fi_curve = {
        "z":      [-0.5, 0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0],
        "hh_spk": [ 0.0, 0.0,  1.0, 2.0, 5.0, 13.0, 29.0, 53.0, 87.0, 198.0, 355.0],
        "z4_ref": [ 0.0, 0.0, 0.004, 0.06, 1.0, 5.06, 16.0, 39.06, 81.0, 256.0, 625.0],
    }

    # 4. Exact verified benchmark progression table (zero fake numbers!)
    benchmarks = {
        "v1024_2500k_val20k": [
            {"name": "Untrained HH Cortex (Before)", "ppl": 1023.0, "t1": 0.10, "t5": 0.50, "pron": 50.0, "name_auc": 50.0, "kind": "hh_before"},
            {"name": "MKN-3 Trigram",               "ppl": 14.88,  "t1": 38.75, "t5": 66.72, "pron": 62.1, "name_auc": 80.7, "kind": "baseline"},
            {"name": "MKN-3 + Story Cache",         "ppl": 14.00,  "t1": 39.49, "t5": 67.76, "pron": 71.1, "name_auc": 93.3, "kind": "baseline"},
            {"name": "Exp 37 HH (8-cell, 1ep)",     "ppl": 13.12,  "t1": 44.36, "t5": 72.02, "pron": 89.4, "name_auc": 92.9, "kind": "hh"},
            {"name": "Exp 40 Pool 2 HH ALONE (ep2)","ppl": 12.83,  "t1": 43.83, "t5": 71.72, "pron": 93.2, "name_auc": 98.3, "kind": "hh_p2"},
            {"name": "GPT2-6L-384d (11.5M, 1ep)",   "ppl": 12.76,  "t1": 42.56, "t5": 69.38, "pron": 93.2, "name_auc": 93.9, "kind": "gpt2"},
            {"name": "Exp 40 Two-Pool HH (ep1)",    "ppl": 11.88,  "t1": 45.29, "t5": 73.12, "pron": 92.3, "name_auc": 95.6, "kind": "hh"},
            {"name": "Exp 40 Two-Pool HH (ep2)",    "ppl": 11.25,  "t1": 46.25, "t5": 74.18, "pron": 92.9, "name_auc": 98.1, "kind": "hh_best"},
            {"name": "GPT2-4L-256d (3.7M, 1ep)",    "ppl": 10.50,  "t1": 45.44, "t5": 72.78, "pron": 92.9, "name_auc": 95.3, "kind": "gpt2"},
            {"name": "GPT2-6L-384d (11.5M, 5ep)",   "ppl": 7.20,   "t1": 51.59, "t5": 79.01, "pron": 94.2, "name_auc": 98.3, "kind": "gpt2_conv"},
            {"name": "GPT2-4L-256d (3.7M, 6ep)",    "ppl": 6.36,   "t1": 54.01, "t5": 81.21, "pron": 95.7, "name_auc": 99.2, "kind": "gpt2_conv"},
        ],
        "v256_locked_test20k": {
            "mkn3_ppl": 28.33, "cache_ppl": 26.18, "gpt2_ppl": 25.40,
            "hh_p1_ppl": 26.21, "hh_p1_t1": 28.70, "gpt2_t1": 27.19, "hh_p1_name": 78.5, "gpt2_name": 44.3,
        },
        "v256_val10k_exp36_p1": {
            "mkn3_ppl": 31.12, "cache_ppl": 28.59, "gpt2_ppl": 28.53,
            "hh_p1_ppl": 27.49, "hh_p1_t1": 29.29, "gpt2_t1": 26.06,
        },
    }

    payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model_spec": {
            "name": "NeuroNEDO / hh-cortex-lm (Exp 40 Q6 Cortical Language Model)",
            "vocab_size": 1024,
            "hidden_dim": 1024,
            "feat_dim": 160,
            "n_lag": 6,
            "n_fading_traces": 6,
            "n_timecell_heads": 4,
            "timecell_delays": list(m_after.DELAYS),
            "n_fastweight_heads": 4,
            "fastweight_key_dim": 32,
            "l23_hh_neurons_per_reader": 4096,
            "l5_hh_neurons_per_reader": 65536,
            "total_hh_neurons_per_reader": 69632,
            "concurrent_readers_train": 32,
            "total_concurrent_hh_neurons": 69632 * 32,
            "dt_ms": 0.10,
            "pass1_ms": 8.0,
            "pass2_ms": 30.0,
            "train_tokens": 2500077,
            "train_epochs": 2,
            "invariants": {"max_q_bq_diff": 0.0, "max_wr_bwr_diff": 0.0, "max_wf_bwf_diff": 0.0, "min_synapse": 0.0},
        },
        "fi_curve": fi_curve,
        "benchmarks": benchmarks,
        "before_training": before_stories,
        "after_training": after_stories,
    }
    with open(OUT_TRACE, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved complete explainer trace ({time.perf_counter()-t0:.1f}s) -> {OUT_TRACE}")


if __name__ == "__main__":
    main()
