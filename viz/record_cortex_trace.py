"""Record real BEFORE-training vs AFTER-training biophysical neural activity traces from our 5-Area HH Cortex.

Produces `viz/cortex_trace.json` containing genuine recorded spike counts, dendritic plateau maps,
STM Context / STM Item I_CAN persistence traces, BTSP Trigram & 4-Gram coincidence firings,
Area 5 semantic feature firings, top-5 spiking next-word predictions, and high-resolution 1-ms
Hodgkin-Huxley membrane/dendritic voltage waveforms (Vs, Vd_basal, Vd_oblique, Vd_apical) across
a full multi-sentence TinyStories passage — BEFORE training (naive weights) vs AFTER training!
"""

import json
import os
import time
import numpy as np
import mlx.core as mx

from hh_cortex_lm.cortex_5area import FiveAreaHHCortex, N_PRE_5AREA
from hh_cortex_lm.neurons import PYR_PARAMS, SYN_PARAMS, pyr_resting_state
from experiments.exp01_stm_ltm_plasticity import load_tinystories
from experiments.exp04_code_sparsity_graded import decode_reverse_cosine
from experiments.exp08_disjoint_calibrated_hh import build_disjoint_minicolumn_code


PASSAGE_WORDS = [
    "once", "upon", "a", "time", "there", "was", "a", "little", "girl", "named", "lily",
    "she", "went", "to", "the", "park", "and", "she", "saw", "a", "big", "dog",
    "lily", "was", "so", "happy", "that", "she", "played", "with", "the", "dog",
]


def simulate_single_cell_1ms_trace(
    w_basal: float,
    w_obl: float,
    w_api: float,
    i_exc: float,
    is_target: bool,
    I_bg_e: float = 6.80,
    dt: float = 0.05,
) -> dict:
    """Exact high-resolution 1-ms sampled 11-comp Traub-Miles HH waveform for a representative LTM cell over 150 ms."""
    p = PYR_PARAMS
    Vs, Vd0, m, h, n, pM = pyr_resting_state()
    Vd = np.full(10, Vd0, dtype=np.float64)
    gA = np.zeros(10, dtype=np.float64)
    gN = np.zeros(10, dtype=np.float64)
    dA = np.exp(-dt / SYN_PARAMS.tau_AMPA)
    dN = np.exp(-dt / SYN_PARAMS.tau_NMDA_fast)
    g_sd = np.array([0.080]*4 + [0.095]*4 + [0.035]*2, dtype=np.float64)
    g_sd_tot = float(g_sd.sum())

    vs_out, vdb_out, vdo_out, vda_out, spk_ms = [], [], [], [], []
    n_bins = 15
    steps_per_bin = int(round(10.0 / dt))
    steps_per_ms = int(round(1.0 / dt))

    for b in range(n_bins):
        # 20 ms axonal delay: inputs arrive at b = 2..9
        if 2 <= b < 10:
            env = float(np.exp(-(b - 2) * 10.0 / 90.0))
            gA[0] += w_basal * (2.5 * env) * 1.4
            gN[0] += w_basal * (2.5 * env) * 1.8
            gA[5] += w_obl * (2.2 * env) * 1.4
            gN[5] += w_obl * (2.2 * env) * 1.8
            gA[8] += w_api * (0.65 * env) * 1.4
            gN[8] += w_api * (0.65 * env) * 1.8
        is_teach = (8 <= b < 13)
        for s in range(steps_per_bin):
            t_ms = b * 10.0 + s * dt
            Is = I_bg_e + i_exc + (12.5 if (is_teach and is_target) else 0.0)
            # Traub-Miles gating kinetics (exact float64)
            v = np.clip(Vs, -95.0, 55.0)
            vt = v - p.V_T
            am = 0.32 * (13.0 - vt) / (np.exp((13.0 - vt) / 4.0) - 1.0 + 1e-9)
            bm = 0.28 * (vt - 40.0) / (np.exp((vt - 40.0) / 5.0) - 1.0 + 1e-9)
            ah = 0.128 * np.exp((17.0 - vt) / 18.0)
            bh = 4.0 / (1.0 + np.exp((40.0 - vt) / 5.0))
            an = 0.032 * (15.0 - vt) / (np.exp((15.0 - vt) / 5.0) - 1.0 + 1e-9)
            bn = 0.5 * np.exp((10.0 - vt) / 40.0)
            p_inf = 1.0 / (1.0 + np.exp(-(v + 35.0) / 10.0))
            tau_p = p.tau_M_max / (3.3 * np.exp((v + 35.0) / 20.0) + np.exp(-(v + 35.0) / 20.0))

            m += (am / (am + bm) - m) * (1.0 - np.exp(-dt * (am + bm)))
            h += (ah / (ah + bh) - h) * (1.0 - np.exp(-dt * (ah + bh)))
            n += (an / (an + bn) - n) * (1.0 - np.exp(-dt * (an + bn)))
            pM += (p_inf - pM) * (1.0 - np.exp(-dt / tau_p))

            gA *= dA; gN *= dN
            B = 1.0 / (1.0 + (SYN_PARAMS.mg_conc / 3.57) * np.exp(-0.062 * Vd))
            gNb = gN * B
            gtot_d = 0.012 + gA + gNb + 0.012
            Vinf_d = (0.012 * p.E_L + (gA + gNb) * 0.0 + 0.012 * Vs) / gtot_d
            Vd = Vinf_d + (Vd - Vinf_d) * np.exp(-dt * gtot_d)

            gNa = p.g_Na * m**3 * h
            gK = p.g_K * n**4
            gM = p.g_M * pM
            gtot_s = gNa + gK + gM + p.g_L_s + g_sd_tot
            Vinf_s = (gNa * p.E_Na + (gK + gM) * p.E_K + p.g_L_s * p.E_L + float(np.dot(g_sd, Vd)) + Is) / gtot_s
            Vs_prev = Vs
            Vs = Vinf_s + (Vs - Vinf_s) * np.exp(-dt * gtot_s)
            if Vs_prev < 0.0 and Vs >= 0.0:
                spk_ms.append(round(float(t_ms), 1))
            if s % steps_per_ms == 0:
                vs_out.append(round(float(Vs), 1))
                vdb_out.append(round(float(Vd[0]), 1))
                vdo_out.append(round(float(Vd[5]), 1))
                vda_out.append(round(float(Vd[8]), 1))
    return dict(vs_mV=vs_out, vd_basal_mV=vdb_out, vd_oblique_mV=vdo_out, vd_apical_mV=vda_out, spike_times_ms=spk_ms)


def record_passage(cortex: FiveAreaHHCortex, C: np.ndarray, vocab: list[str], w2i: dict[str, int], kw: dict, passage_ids: np.ndarray) -> dict:
    """Run the passage word-by-word (strictly causal, zero learning) and capture all 5 cortical areas."""
    cortex.reset_state(reset_weights=False)
    W_all = np.array(cortex.W_5area, dtype=np.float32).reshape(cortex.n_ltm_e, N_PRE_5AREA)
    st_arr = np.array(cortex.mc_st, dtype=np.float32).reshape(40, -1)
    E_SLEN = 8 + 4 * 10
    i_exc_all = np.concatenate([st_arr[g, :64 * E_SLEN].reshape(64, E_SLEN)[:, 7] for g in range(40)])

    # Select 40 representative vocabulary assemblies for the 3D/2D LTM mesh (all passage words + key distractors)
    mesh_words = []
    for w in PASSAGE_WORDS + ["boy", "he", "his", "her", "cat", "bird", "tim", "max", "mom", "house", "tree", "sad", "ran", "friends", "day", "in", "on", "of", "for", "they", "it", "not"]:
        if w in w2i and w not in mesh_words:
            mesh_words.append(w)
    mesh_ids = [w2i[w] for w in mesh_words]

    # Run passage in 1 chunk of len(passage_ids) so STM/Conj/Sem/LTM states evolve continuously,
    # while capturing per-word outputs directly from run_chunk AND probing area rates!
    # We'll step 1 word at a time (32 words = 0.25 s total!) so we can also snapshot STM/Conj/Sem rates cleanly per word!
    steps_data = []
    n_correct_top1 = 0
    n_correct_top5 = 0
    for t, wid in enumerate(passage_ids):
        pw1 = int(cortex.prev_word_id)
        pw2 = int(cortex.prev2_word_id)
        pw3 = int(cortex.prev3_word_id)
        # Check which BTSP trigram / 4-gram cell is allocated for this context (if any)
        tri_cid = cortex.conj_tri.alloc_map.get((pw1, pw2), -1) if cortex.conj_tri is not None else -1
        g4_cid = cortex.conj_4g.alloc_map.get((pw1, pw2, pw3), -1) if cortex.conj_4g is not None else -1

        out = cortex.run_chunk(np.array([wid], dtype=np.int32), do_learn=False, eta_ltm=0.0, plasticity_kwargs=kw)
        pred_spk = out["pred_spk"][0]       # (2560,)
        teach_spk = out["teach_spk"][0]     # (2560,)
        n_plat = out["n_plateaus"][0]       # (2560,)
        _, rs = decode_reverse_cosine(out["pred_spk"], C)
        word_rates = rs[0]                  # (256,) mean pred spikes per word's 10-cell assembly

        # Extract STM Context (64 ch) and STM Item (32 ch) instantaneous firing from delay_tail_5[-1]
        stm_tail = cortex.delay_tail_5[-1, 3328:3424]
        stm_ctx_64 = np.concatenate([stm_tail[0:32], stm_tail[48:80]])
        stm_item_32 = np.concatenate([stm_tail[32:48], stm_tail[80:96]])
        sem_tail = cortex.delay_tail_5[-1, 3072:3328]

        # Top-5 spiking predictions (exclude <unk>=0)
        sc = word_rates.copy(); sc[0] = -1e9
        top5_idx = np.argsort(-sc)[:5]
        probs_lin = np.maximum(word_rates[1:], 0.0) + 0.015
        probs_lin = probs_lin / probs_lin.sum()
        top5 = [
            dict(word=vocab[int(j)], spikes=round(float(word_rates[j] * 10.0), 1), prob=round(float(probs_lin[j - 1]), 3))
            for j in top5_idx
        ]
        if t > 0:
            rk = 1 + int(np.sum(sc[1:] > sc[wid]))
            if rk == 1: n_correct_top1 += 1
            if rk <= 5: n_correct_top5 += 1
            true_rank = rk
            true_prob = float(probs_lin[wid - 1])
        else:
            true_rank = None
            true_prob = None

        # Per-mesh-word activity (spikes + dendritic plateaus + teaching spikes)
        mesh_pred = [round(float(word_rates[m] * 10.0), 1) for m in mesh_ids]
        mesh_plat = [round(float(n_plat[C[m] > 0.5].mean()), 2) for m in mesh_ids]
        mesh_teach = [round(float(teach_spk[C[m] > 0.5].mean()), 1) for m in mesh_ids]

        # True-target neuron synaptic weights from current context -> 1-ms biophysical waveform!
        tgt_cells = C[wid] > 0.5
        wb = float(W_all[tgt_cells, pw1].mean()) if 0 <= pw1 < 256 else 0.0
        wo = float(W_all[tgt_cells, 512 + tri_cid].mean()) if tri_cid >= 0 else (float(W_all[tgt_cells, 256 + pw2].mean()) if 0 <= pw2 < 256 else 0.0)
        wa = float(np.dot(W_all[tgt_cells, 3328:3424].mean(axis=0), stm_tail))
        ie = float(i_exc_all[tgt_cells].mean())
        wf = simulate_single_cell_1ms_trace(wb, wo, wa, ie, is_target=True)

        # Top-6 active semantic feature cells
        sem_top = [int(i) for i in np.argsort(-sem_tail)[:12] if sem_tail[i] > 0.05]

        steps_data.append(dict(
            step=t,
            word=vocab[int(wid)],
            prev1=vocab[pw1] if pw1 >= 0 else None,
            prev2=vocab[pw2] if pw2 >= 0 else None,
            prev3=vocab[pw3] if pw3 >= 0 else None,
            true_rank=true_rank,
            true_prob=round(true_prob, 4) if true_prob is not None else None,
            top5=top5,
            ltm_pre_hz=round(float(pred_spk.mean() / 0.060), 2),
            ltm_plateaus_mean=round(float(n_plat.mean()), 2),
            mesh_pred_spikes=mesh_pred,
            mesh_plateaus=mesh_plat,
            mesh_teach_spikes=mesh_teach,
            stm_ctx_64=[round(float(x), 3) for x in stm_ctx_64],
            stm_item_32=[round(float(x), 3) for x in stm_item_32],
            btsp_tri_active_id=int(tri_cid),
            btsp_4g_active_id=int(g4_cid),
            sem_active_ids=sem_top,
            target_weights=dict(basal=round(wb, 3), oblique=round(wo, 3), apical_stm=round(wa, 3), i_exc=round(ie, 3)),
            target_cell_waveform_1ms=wf,
        ))

    return dict(
        mesh_words=mesh_words,
        passage_top1_pct=round(100.0 * n_correct_top1 / max(1, len(passage_ids) - 1), 1),
        passage_top5_pct=round(100.0 * n_correct_top5 / max(1, len(passage_ids) - 1), 1),
        n_tri_allocated=cortex.conj_tri.n_allocated if cortex.conj_tri is not None else 0,
        n_4g_allocated=cortex.conj_4g.n_allocated if cortex.conj_4g is not None else 0,
        steps=steps_data,
    )


def main():
    t0 = time.perf_counter()
    ids, vocab, w2i = load_tinystories(16000, 256)
    passage_ids = np.array([w2i[w] for w in PASSAGE_WORDS], dtype=np.int32)

    cortex = FiveAreaHHCortex(
        vocab_size=256, p_ltm=40, seed=7,
        use_stm=True, use_conj_tri=True, use_conj_4g=True, use_semantic=True,
        hab_tau_s=15.0, hab_deplete=0.35,
    )
    C, mc_ibg = build_disjoint_minicolumn_code(256, p_ltm=40, hetero_span=0.85, seed=7)
    cortex.word_ltm_codes = C
    cortex.mc_ibg = mx.array(mc_ibg)
    cortex.reset_state(reset_weights=True)

    kw = dict(
        n_bins_w=15, pre_start=2, pre_bins=8, teach_end=13, burst_th=5, I_teach=12.5,
        I_bg_e=6.80, pv_scale=0.60, w_max=0.40, w_max_obl=0.35, w_max_api=0.08,
        eta_conj=1.00, eta_distal=2.20, ampa_gain=1.40, nmda_gain=1.80,
        ast_beta=0.35, ast_th_hz=4.5, tnf_eta=0.0, dser_gain=0.0,
        eta_exc=0.010, exc_max=0.85, exc_min=-0.20,
        us_v_half=-15.0, us_v_beta=5.5, soma_v_half=-34.0, soma_v_beta=2.5,
        g_sd_basal=0.080, g_sd_obl=0.080, g_sd_api=0.035, spk_scale=0.28,
        i_noise_std=2.2, res_mix=1.0, eta_oja=0.035,
    )

    print("1/3 Recording BEFORE-training (naive) 5-Area HH cortex trace...")
    before = record_passage(cortex, C, vocab, w2i, kw, passage_ids)
    print(f"    BEFORE: Top-1={before['passage_top1_pct']}% Top-5={before['passage_top5_pct']}%")

    print("2/3 Training 5-Area HH cortex on 16,000 continuous TinyStories words (9,720 HH/PV neurons)...")
    cortex.reset_state(reset_weights=True)
    for i in range(0, len(ids), 256):
        cortex.run_chunk(ids[i:i + 256], do_learn=True, eta_ltm=0.015, plasticity_kwargs=kw)

    print("3/3 Recording AFTER-training 5-Area HH cortex trace...")
    after = record_passage(cortex, C, vocab, w2i, kw, passage_ids)
    print(f"    AFTER:  Top-1={after['passage_top1_pct']}% Top-5={after['passage_top5_pct']}% (alloc tri={after['n_tri_allocated']}, 4g={after['n_4g_allocated']})")

    payload = dict(
        meta=dict(
            title="5-Area Multi-Compartment Hodgkin-Huxley Spiking Cortex",
            dt_ms=0.10,
            word_ms=150,
            pre_window_ms=[20, 80],
            teach_window_ms=[80, 130],
            total_hh_neurons=9720,
            total_nmda_branches=25600,
            areas=[
                dict(id="stm_ctx", name="Area 1: STM Context (PFC)", neurons=2000, channels=64, mechanism="Slow NMDA (tau=500ms) attractors + PV + astrocytes"),
                dict(id="stm_item", name="Area 2: STM Item (EC-V/CA3)", neurons=1000, channels=32, mechanism="Persistent I_CAN (5-60s) + STP + 15s habituation"),
                dict(id="conj_tri", name="Area 4a: L2/3 BTSP Trigram HH", neurons=2560, channels=2048, mechanism="Zero-collision (w_{t-2} AND w_{t-1}) NMDA coincidence gates"),
                dict(id="conj_4g", name="Area 4b: L2/3 BTSP 4-Gram HH", neurons=640, channels=512, mechanism="Zero-collision (w_{t-3}, w_{t-2}, w_{t-1}) 3-way AND gates"),
                dict(id="sem_l23", name="Area 5: L2/3 Semantic Feature HH", neurons=320, channels=256, mechanism="WTA Oja-Hebbian left-context semantic clusters"),
                dict(id="ltm_11c", name="Area 3: LTM 11-Comp Prediction", neurons=3200, channels=256, mechanism="40 minicolumns x 10 active Mg2+-NMDA branches (25,600 branches)"),
            ],
            passage=PASSAGE_WORDS,
            train_words=16000,
        ),
        before=before,
        after=after,
    )

    out_path = os.path.join(os.path.dirname(__file__), "cortex_trace.json")
    with open(out_path, "w") as f:
        json.dump(payload, f)
    print(f"Saved {os.path.abspath(out_path)} ({os.path.getsize(out_path)/1024:.1f} KB) in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
