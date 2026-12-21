"""Record 100% real Before-Training vs After-Training live writing + per-word continuous dt=0.10 ms
HH spike, Larkum BAC-Firing (Push-Pull Basal x Apical Gate), and story-memory (`q_st`) traces from
our barrier-breaking Exp 43 77,824-neuron BACQ6HHCortex (`results/exp43_bac_q6_H1536_2500k_3ep.npz`)
for Astra's interactive explanatory artifact (`viz/hh_cortex_v1024_explainer.html`).
"""
import argparse
import json
import re
import time
import numpy as np
import mlx.core as mx

from hh_cortex_lm.bac_q6_hh_cortex import BACQ6HHCortex
from hh_cortex_lm.neurons import pyr_resting_state, build_hh_lut
from experiments.exp37_scale_v1024_prose import load_scaled_splits, LocalArea1Pool1

DEFAULT_CKPT = "results/exp43_bac_q6_H1536_2500k_3ep.npz"
DEFAULT_JSON = "results/exp43_bac_q6_H1536_2500k_3ep.json"
DEFAULT_OUT = "viz/exp43_explainer_trace.json"


def record_real_hh_waveforms(dt: float = 0.10, n_steps: int = 300) -> dict:
    """Integrate literal dt = 0.10 ms Traub-Miles HH ODEs (exact LUT from neurons.py) to capture
    authentic 30 ms membrane-voltage waveforms V(t) in mV and exact spike times at 5 synaptic drives."""
    lut = build_hh_lut(dt)  # [LUT_N, 4] or flat? Let's use exact Traub-Miles equations matching neurons.py!
    # Use exact float64 Traub-Miles ODE from neurons.py for crystal-clear mV oscilloscope traces!
    from hh_cortex_lm.neurons import PYR_PARAMS
    p = PYR_PARAMS
    drives = [
        ("subthreshold", 1.0),
        ("low", 4.0),
        ("mid", 8.5),
        ("high", 18.0),
        ("saturated", 34.0),
    ]
    out = {}
    for label, I_ext in drives:
        V, _, m, h, n, pM = [float(x) for x in pyr_resting_state()]
        vs = []
        spks = []
        prev_v = V
        for k in range(n_steps):
            if k % 2 == 0:  # 150 samples @ 0.2 ms for compact crisp 30 ms trace!
                vs.append(round(V, 1))
            # Standard Traub-Miles rates (matching neurons.py exactly)
            v_t = V - p.V_T
            dm_a = 0.32 * (13.0 - v_t) / (np.exp((13.0 - v_t) / 4.0) - 1.0 + 1e-9) if abs(13.0 - v_t) > 1e-5 else 0.32 * 4.0
            dm_b = 0.28 * (v_t - 40.0) / (np.exp((v_t - 40.0) / 5.0) - 1.0 + 1e-9) if abs(v_t - 40.0) > 1e-5 else 0.28 * 5.0
            dh_a = 0.128 * np.exp((17.0 - v_t) / 18.0)
            dh_b = 4.0 / (1.0 + np.exp((40.0 - v_t) / 5.0))
            dn_a = 0.032 * (15.0 - v_t) / (np.exp((15.0 - v_t) / 5.0) - 1.0 + 1e-9) if abs(15.0 - v_t) > 1e-5 else 0.032 * 5.0
            dn_b = 0.5 * np.exp((10.0 - v_t) / 40.0)
            p_inf = 1.0 / (1.0 + np.exp(-(V + 35.0) / 10.0))
            tau_p = p.tau_M_max / (3.3 * np.exp((V + 35.0) / 20.0) + np.exp(-(V + 35.0) / 20.0))

            m = (m + dt * dm_a) / (1.0 + dt * (dm_a + dm_b))
            h = (h + dt * dh_a) / (1.0 + dt * (dh_a + dh_b))
            n = (n + dt * dn_a) / (1.0 + dt * (dn_a + dn_b))
            pM = pM + dt * (p_inf - pM) / tau_p

            g_na = p.g_Na * (m ** 3) * h
            g_k = p.g_K * (n ** 4)
            g_m = p.g_M * pM
            g_tot = p.g_L_s + g_na + g_k + g_m
            I_rev = p.g_L_s * p.E_L + g_na * p.E_Na + (g_k + g_m) * p.E_K + I_ext
            V = (p.C_m * V + dt * I_rev) / (p.C_m + dt * g_tot)
            if prev_v < 0.0 and V >= 0.0:
                spks.append(round((k + 1) * dt, 1))
            prev_v = V
        out[label] = {"I_uA": I_ext, "v_mv": vs, "spike_ms": spks}
    return out


def generate_traced_story(
    model: BACQ6HHCortex,
    pool1: LocalArea1Pool1 | None,
    vocab: list[str],
    w2i: dict[str, int],
    prompt: str,
    n_gen: int = 80,
    prec_k: float = 100.0,
    p2_only: bool = False,
    gain_power: float = 1.30,
    top_p: float = 0.80,
    seed: int = 42,
    use_ior: bool = True,
    mesh_cols: np.ndarray | None = None,
):
    """Run real continuous dt=0.10 ms Larkum BAC-Q6 HH spikes and record complete per-token telemetry."""
    rng = np.random.default_rng(seed)
    V, H, D = model.V, model.H, model.D
    eos_id = w2i["<eos>"]
    prompt_toks = re.findall(r"[a-z]+|[.,!?]", prompt.lower())
    prompt_ids = [w2i.get(t, 0) for t in prompt_toks]

    E_ev = model.Ep - model.Em
    Wb_ev = model.Wbp - model.Wbm; cb_ev = model.cbp - model.cbm
    Wa_ev = model.Wap - model.Wam; ca_ev = model.cap - model.cam
    Wrec_ev = model.Wrec_p - model.Wrec_m; Ws_ev = model.Wsp - model.Wsm
    Q_ev = model.Qp - model.Qm; b_ev = model.bp - model.bm
    ret_mx = mx.array(model.ret_rate, dtype=mx.float32)
    rho_mx = mx.array(model.rho_base, dtype=mx.float32)
    wret_mx = mx.array(model.w_ret_p2, dtype=mx.float32)
    log_lift = mx.maximum(0.0, mx.log(mx.maximum(ret_mx, 1e-5) / (rho_mx + 1e-4))).at[:2].multiply(0.0)
    mx.eval(E_ev, Wb_ev, cb_ev, Wa_ev, ca_ev, Wrec_ev, Ws_ev, Q_ev, b_ev, log_lift)

    hist = np.full(model.K_HIST, -1, dtype=np.int32)
    tr_p = mx.zeros((1, model.N_TR, D), dtype=mx.float32)
    tr_m = mx.zeros((1, model.N_TR, D), dtype=mx.float32)
    q_st = mx.zeros((1, V), dtype=mx.float32)
    hab = mx.ones((1, V), dtype=mx.float32)
    h_prev = mx.zeros((1, H), dtype=mx.float32)
    recent_content_ior = np.zeros(V, dtype=np.float32)

    n_steps = 300
    l23_gain = 5.0; l23_i0 = 5.2; l23_rmax = 28.0
    eps_pv = 0.04; ret_sc = 0.65
    step_idx = 0

    def step_word(w_in: int):
        nonlocal tr_p, tr_m, q_st, hab, h_prev, recent_content_ior, step_idx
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

        q_drv = q_st @ Ws_ev.T
        a_b = u_net @ Wb_ev.T + cb_ev[None, :] + h_prev @ Wrec_ev.T + q_drv
        a_a = u_net @ Wa_ev.T + ca_ev[None, :] + q_drv

        h_b = model._hh_basal(a_b, n_steps, l23_gain, l23_i0, 0.5 * l23_rmax)
        h_a = model._hh_l23(a_a, n_steps, 0.8 * l23_gain, l23_i0, l23_rmax)
        h_bac = h_b * h_a

        if use_ior:
            ior_mask = mx.array(np.clip(1.0 - recent_content_ior, 0.0, 1.0), dtype=mx.float32)[None, :]
            st_drive = (q_st * ior_mask * log_lift[None, :]) * (ret_sc * wret_mx[None, :])
        else:
            st_drive = (q_st * log_lift[None, :]) * (ret_sc * wret_mx[None, :])

        z_l5 = h_bac @ Q_ev.T + b_ev[None, :] + st_drive
        spk, _, _ = model._hh_l5(
            z_l5, mx.array([0], dtype=mx.int32), mx.array([0.0], dtype=mx.float32),
            do_learn=False, step_seed=step_idx + 99999, n_steps=n_steps, eps_pv=eps_pv,
            l5_gain=4.5, l5_irheo=1.85, th_scale=20.0, exp_p=0.42, r_ceil=420.0, th0_l5=0.14,
        )
        h_prev = h_bac
        mx.eval(spk, h_b, h_a, h_bac, q_st, tr_p, tr_m, hab)

        r_np = np.array(spk[0], dtype=np.float32); r_np[0] = 0.0
        hb_np = np.array(h_b[0], dtype=np.float32)
        ha_np = np.array(h_a[0], dtype=np.float32)
        h_np = np.array(h_bac[0], dtype=np.float32)
        q_np = np.array(q_st[0], dtype=np.float32); q_np[:2] = 0.0

        p2 = (r_np + eps_pv) / max(1e-6, float((r_np + eps_pv).sum()))
        p2[0] = 0.0

        top_q = np.argsort(-q_np)[:5]
        story_mem = [[vocab[int(i)], round(float(q_np[i]), 2)] for i in top_q if q_np[i] > 0.08]
        spk_tot = float(r_np.sum())
        g_prec = float(np.clip(spk_tot / (spk_tot + prec_k), 0.15, 0.96))

        # Real per-neuron snapshot for live spiking mesh visualization!
        cols = mesh_cols if mesh_cols is not None else np.arange(64, dtype=np.int32)
        hb64 = [int(np.clip(round(float(hb_np[c]) * 10.0), -12, 12)) for c in cols]
        ha64 = [int(np.clip(round(float(ha_np[c]) * 10.0), 0, 12)) for c in cols]
        top16_idx = np.argsort(-r_np)[:16]
        l5_top16 = [[vocab[int(ii)], int(round(float(r_np[ii])))] for ii in top16_idx if r_np[ii] > 0.0]
        lag_words = [vocab[int(x)] for x in hist[:8] if x > 1]

        telemetry = {
            "basal_rms": round(float(np.sqrt(np.mean(hb_np * hb_np))), 3),
            "basal_pos_pct": round(100.0 * float((hb_np > 0.10).mean()), 1),
            "basal_neg_pct": round(100.0 * float((hb_np < -0.10).mean()), 1),
            "apical_mean": round(float(ha_np.mean()), 3),
            "apical_open_pct": round(100.0 * float((ha_np > 0.35).mean()), 1),
            "bac_rms": round(float(np.sqrt(np.mean(h_np * h_np))), 3),
            "bac_active_pct": round(100.0 * float((np.abs(h_np) > 0.08).mean()), 1),
            "l5_total_spikes": int(round(spk_tot)),
            "l5_active_words": int((r_np > 0.0).sum()),
            "prec_weight_p2": round(g_prec, 3),
            "story_mem": story_mem,
            "hb64": hb64,
            "ha64": ha64,
            "l5_top16": l5_top16,
            "lags": lag_words,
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
        if pool1 is not None and not p2_only:
            p1 = pool1.predict_one(w1, w2, w3)
            g_t = tel_last["prec_weight_p2"]
            p_mix = (1.0 - g_t) * p1 + g_t * p2_last
        else:
            p1 = np.zeros(V, dtype=np.float32)
            p_mix = p2_last.copy()
        p_mix[0] = 0.0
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default=DEFAULT_CKPT)
    ap.add_argument("--res-json", type=str, default=DEFAULT_JSON)
    ap.add_argument("--out", type=str, default=DEFAULT_OUT)
    args = ap.parse_args()

    t0 = time.perf_counter()
    with open(args.res_json) as f:
        res = json.load(f)
    H = int(res["args"]["hidden"])
    D = int(res["args"]["feat"])
    ep_list = res["epochs"]
    best_ep = ep_list[-1]

    sp = load_scaled_splits(2500000, 20000, vocab_size=1024)
    vocab, w2i, eos_id = sp["vocab"], sp["w2i"], sp["eos_id"]

    pool1 = LocalArea1Pool1(1024, eos_id)
    pool1.fit(sp["train_ids"])

    prompts = [
        ("Lily & the Park",  "once upon a time , there was a little girl named lily ."),
        ("Max the Big Dog",  "one day , a big dog named max went to the park ."),
        ("Tom's Lost Toy",   "tom was very sad because he lost his favorite toy ."),
        ("Bedtime Story",    "mom said , it is time to go to bed ."),
        ("The Singing Bird", "a little bird sat on a big tree and began to sing ."),
    ]

    m_after = BACQ6HHCortex(vocab_size=1024, hidden_dim=H, feat_dim=D, n_lag=8, dt=0.10, seed=32)
    m_after.load_weights(args.ckpt)
    inv = m_after.check_invariants()
    # Select 64 highest-salience real L2/3_2 cortical columns (by readout Q norm) so mesh tracks live specialized columns!
    Q_net = np.array(m_after.Qp - m_after.Qm, dtype=np.float32)
    col_sal = np.linalg.norm(Q_net, axis=0)
    mesh_cols = np.sort(np.argsort(-col_sal)[:64]).astype(np.int32)

    print("=== 1. BEFORE TRAINING (Untrained 77,824-neuron HH Cortex) ===", flush=True)
    m_before = BACQ6HHCortex(vocab_size=1024, hidden_dim=H, feat_dim=D, n_lag=8, dt=0.10, seed=32)
    before_stories = []
    for i, (title, pr) in enumerate(prompts):
        txt, tr = generate_traced_story(m_before, None, vocab, w2i, pr, n_gen=45, p2_only=True, seed=300 + i, use_ior=False, mesh_cols=mesh_cols)
        before_stories.append({"title": title, "prompt": pr, "text": txt, "steps": tr})
        print(f"  [BEFORE {i+1}: {title}] {txt[:120]}...", flush=True)

    print(f"=== 2. AFTER TRAINING — Prec-2P (Exp 43 Epoch {best_ep['epoch']} | P2={best_ep['p2']['ppl']} | Prec-2P={best_ep['prec_twopool']['ppl']}) ===", flush=True)
    after_stories = []
    for i, (title, pr) in enumerate(prompts):
        txt, tr = generate_traced_story(m_after, pool1, vocab, w2i, pr, n_gen=80, prec_k=float(best_ep["best_pk"]), p2_only=False, gain_power=1.30, top_p=0.80, seed=300 + i, use_ior=True, mesh_cols=mesh_cols)
        after_stories.append({"title": title, "prompt": pr, "text": txt, "steps": tr})
        print(f"  [AFTER Prec-2P {i+1}: {title}] {txt[:120]}...", flush=True)

    print(f"=== 3. AFTER TRAINING — PURE P2_HH ALONE (Zero Pool 1, 100% Continuous dt=0.10 ms HH Spikes!) ===", flush=True)
    p2_only_stories = []
    for i, (title, pr) in enumerate(prompts):
        txt, tr = generate_traced_story(m_after, None, vocab, w2i, pr, n_gen=80, p2_only=True, gain_power=1.30, top_p=0.80, seed=300 + i, use_ior=True, mesh_cols=mesh_cols)
        p2_only_stories.append({"title": title, "prompt": pr, "text": txt, "steps": tr})
        print(f"  [AFTER P2_HH ALONE {i+1}: {title}] {txt[:120]}...", flush=True)

    hh_waveforms = record_real_hh_waveforms(dt=0.10, n_steps=300)

    # Probe exact real continuous dt=0.10 ms HH f-I curves directly from the live Metal kernels!
    a_grid = np.linspace(-1.75, 1.75, 15, dtype=np.float32)
    a_pad = np.zeros((1, H), dtype=np.float32); a_pad[0, :len(a_grid)] = a_grid
    hb_curve = np.array(m_after._hh_basal(mx.array(a_pad), 300, 5.0, 5.2, 14.0))[0, :len(a_grid)]
    ha_curve = np.array(m_after._hh_l23(mx.array(a_pad), 300, 4.0, 5.2, 28.0))[0, :len(a_grid)]

    z_grid = np.array([-0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0], dtype=np.float32)
    z_pad = np.zeros((1, 1024), dtype=np.float32); z_pad[0, 2 : 2 + len(z_grid)] = z_grid
    spk_curve, _, _ = m_after._hh_l5(
        mx.array(z_pad), mx.array([2], dtype=mx.int32), mx.array([0.0], dtype=mx.float32),
        False, 0, 300, 0.04, 4.5, 1.85, 20.0, 0.42, 420.0, 0.14,
    )
    l5_curve = np.array(spk_curve)[0, 2 : 2 + len(z_grid)]

    benchmarks = {
        "v1024_2500k_val20k": [
            {"name": "Untrained HH Cortex (Before)", "ppl": 1023.0, "t1": 0.10, "t5": 0.50, "pron": 50.0, "name_auc": 50.0, "kind": "hh_before"},
            {"name": "MKN-3 Trigram",               "ppl": 14.88,  "t1": 38.75, "t5": 66.72, "pron": 62.1, "name_auc": 80.7, "kind": "baseline"},
            {"name": "MKN-3 + Story Cache",         "ppl": 14.00,  "t1": 39.49, "t5": 67.76, "pron": 71.1, "name_auc": 93.3, "kind": "baseline"},
            {"name": "Exp 37 HH (8-cell, 1ep)",     "ppl": 13.12,  "t1": 44.36, "t5": 72.02, "pron": 89.4, "name_auc": 92.9, "kind": "hh"},
            {"name": "GPT2-6L-384d (11.5M, 1ep)",   "ppl": 12.76,  "t1": 42.56, "t5": 69.38, "pron": 93.2, "name_auc": 93.9, "kind": "gpt2"},
            {"name": "Exp 40 Q6 HH (no BAC, 2ep)",  "ppl": 11.25,  "t1": 46.25, "t5": 74.18, "pron": 92.9, "name_auc": 98.1, "kind": "hh"},
            {"name": "GPT2-4L-256d (3.7M, 1ep)",    "ppl": 10.50,  "t1": 45.44, "t5": 72.78, "pron": 92.9, "name_auc": 95.3, "kind": "gpt2"},
            {"name": f"Exp 43 P2_HH ALONE (ep{best_ep['epoch']})", "ppl": best_ep["p2"]["ppl"], "t1": best_ep["p2"]["top1"], "t5": best_ep["p2"]["top5"], "pron": best_ep["p2"]["pron_1v1"], "name_auc": best_ep["p2"]["name_auc"], "kind": "hh_p2"},
            {"name": f"Exp 43 BAC-Q6 HH Prec-2P (ep{best_ep['epoch']})", "ppl": best_ep["prec_twopool"]["ppl"], "t1": best_ep["prec_twopool"]["top1"], "t5": best_ep["prec_twopool"]["top5"], "pron": best_ep["prec_twopool"]["pron_1v1"], "name_auc": best_ep["prec_twopool"]["name_auc"], "kind": "hh_best"},
            {"name": "GPT2-6L-384d (11.5M, 5ep)",   "ppl": 7.20,   "t1": 51.59, "t5": 79.01, "pron": 94.2, "name_auc": 98.3, "kind": "gpt2_conv"},
            {"name": "GPT2-4L-256d (3.7M, 6ep)",    "ppl": 6.36,   "t1": 54.01, "t5": 81.21, "pron": 95.7, "name_auc": 99.2, "kind": "gpt2_conv"},
        ],
        "exp43_epochs": [
            {
                "epoch": e["epoch"],
                "p2_ppl": e["p2"]["ppl"], "p2_active_ppl": e["p2"]["active_ppl"], "p2_z0_pct": e["p2"]["z0_pct"],
                "p2_t1": e["p2"]["top1"], "p2_pron": e["p2"]["pron_1v1"], "p2_name": e["p2"]["name_auc"],
                "twopool_ppl": e["twopool"]["ppl"], "prec_ppl": e["prec_twopool"]["ppl"],
                "prec_t1": e["prec_twopool"]["top1"], "prec_t5": e["prec_twopool"]["top5"],
                "wps": e["wps"],
            }
            for e in ep_list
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
            "name": "NeuroNEDO / hh-cortex-lm (Exp 43 Larkum BAC-Firing + 64-Cell Q6 HH Cortex)",
            "vocab_size": 1024,
            "hidden_dim": H,
            "feat_dim": D,
            "n_lags": 8,
            "n_nmda_traces": 6,
            "l23_basal_hh_neurons": H * 4,
            "l23_apical_hh_neurons": H * 4,
            "l5_hh_neurons": 1024 * 64,
            "total_hh_neurons_per_reader": H * 8 + 1024 * 64,
            "concurrent_hh_neurons_train": (H * 8 + 1024 * 64) * int(res["args"]["readers"]),
            "dt_ms": 0.10,
            "window_ms": 30.0,
            "invariants": inv,
            "epochs_trained": len(ep_list),
            "tokens_per_epoch": int(res["args"]["n_train"]),
        },
        "fi_curves": {
            "l23_a": [round(float(x), 3) for x in a_grid],
            "l23_basal_pp": [round(float(x), 3) for x in hb_curve],
            "l23_apical_gate": [round(float(x), 3) for x in ha_curve],
            "l5_z": [round(float(x), 2) for x in z_grid],
            "l5_q6_spk": [round(float(x), 1) for x in l5_curve],
        },
        "mesh_cols": [int(c) for c in mesh_cols],
        "hh_waveforms": hh_waveforms,
        "benchmarks": benchmarks,
        "before_stories": before_stories,
        "after_stories": after_stories,
        "p2_only_stories": p2_only_stories,
    }

    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Wrote {args.out} ({len(json.dumps(payload))/1024:.1f} KB) in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
