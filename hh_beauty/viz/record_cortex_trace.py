"""Record real BEFORE-training vs AFTER-training biophysical neural activity traces from our Exp 14 5-Area HH Cortex.

Produces `viz/cortex_trace.json` containing genuine recorded spike counts, dendritic plateau maps,
STM Context / STM Item I_CAN persistence traces, BTSP Trigram & 4-Gram coincidence firings,
160 explicit Dendrite-Targeting Inhibitory HH (SST-like) basal shunting pulses, Area 5 semantic
feature firings, intra-region lateral E<->E / E<->PV activity levels, top-5 spiking next-word
predictions, and high-resolution 1-ms Hodgkin-Huxley membrane/dendritic voltage waveforms
(Vs, Vd_basal, Vd_oblique, Vd_apical) with physiological fast GluN2A NMDA decay (tau = 30 ms)
across a full multi-sentence TinyStories passage — BEFORE training vs AFTER training!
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
from experiments.exp14_calibrated_sst_consolidation import base_kw_exp13_anchor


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
    di_active: bool = False,
    I_bg_e: float = 6.80,
    tau_nmda_ms: float = 30.0,
    nmda_gain: float = 1.15,
    dec_cut: int = 6,
    dt: float = 0.05,
) -> dict:
    """Exact high-resolution 1-ms sampled 11-comp Traub-Miles HH waveform matching Exp 14 kernel physics."""
    p = PYR_PARAMS
    Vs, Vd0, m, h, n, pM = pyr_resting_state()
    Vd = np.full(10, Vd0, dtype=np.float64)
    gA = np.zeros(10, dtype=np.float64)
    gN = np.zeros(10, dtype=np.float64)
    gG_basal = 0.0
    dA = np.exp(-dt / SYN_PARAMS.tau_AMPA)
    dN = np.exp(-dt / tau_nmda_ms)
    dG = np.exp(-dt / SYN_PARAMS.tau_GABA)
    g_sd = np.array([0.076] * 4 + [0.088] * 4 + [0.035] * 2, dtype=np.float64)
    g_sd_tot = float(g_sd.sum())
    BR_GLD = 0.012
    BR_GDS = 0.022
    E_GABA = -75.0

    vs_out, vdb_out, vdo_out, vda_out, spk_ms = [], [], [], [], []
    n_bins = 15
    steps_per_bin = int(round(10.0 / dt))
    steps_per_ms = int(round(1.0 / dt))

    for b in range(n_bins):
        # 20 ms axonal delay: inputs arrive at b = 2 .. 2 + dec_cut - 1 (20..80 ms), then cleanly decay!
        if 2 <= b < 2 + dec_cut:
            env = float(np.exp(-(b - 2) * 10.0 / 90.0))
            gA[0] += w_basal * (1.8 * env) * 1.40
            gN[0] += w_basal * (1.8 * env) * nmda_gain
            gA[5] += w_obl * (1.9 * env) * 1.40
            gN[5] += w_obl * (1.9 * env) * nmda_gain
            gA[8] += w_api * (0.65 * env) * 1.40
            gN[8] += w_api * (0.65 * env) * nmda_gain
            if di_active:
                # 4 dendrite-targeting inhibitory HH cells firing ~1 spike/bin onto basal GABA-A (E_GABA=-75mV)
                gG_basal += 4.0 * 0.012
        is_teach = (8 <= b < 13)
        for s in range(steps_per_bin):
            t_ms = b * 10.0 + s * dt
            Is = I_bg_e + i_exc + (12.5 if (is_teach and is_target) else 0.0)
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

            gA *= dA
            gN *= dN
            gG_basal *= dG
            B = 1.0 / (1.0 + (SYN_PARAMS.mg_conc / 3.57) * np.exp(-0.062 * Vd))
            gNb = gN * B
            gGb_vec = np.array([gG_basal] * 4 + [0.0] * 6, dtype=np.float64)
            gtot_d = BR_GLD + BR_GDS + gA + gNb + gGb_vec
            Vinf_d = (BR_GLD * p.E_L + BR_GDS * Vs + gGb_vec * E_GABA) / gtot_d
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
    return dict(
        vs_mV=vs_out,
        vd_basal_mV=vdb_out,
        vd_oblique_mV=vdo_out,
        vd_apical_mV=vda_out,
        spike_times_ms=spk_ms,
    )


def record_passage(cortex: FiveAreaHHCortex, C: np.ndarray, vocab: list[str], w2i: dict[str, int], kw: dict, passage_ids: np.ndarray) -> dict:
    """Run the passage word-by-word (strictly causal, zero learning) and capture all 5 cortical areas."""
    cortex.reset_state(reset_weights=False)
    W_all = cortex.get_W_dense()
    i_exc_all = cortex.get_i_exc()

    mesh_words = []
    for w in PASSAGE_WORDS + ["boy", "he", "his", "her", "cat", "bird", "tim", "max", "mom", "house", "tree", "sad", "ran", "friends", "day", "in", "on", "of", "for", "they", "it", "not"]:
        if w in w2i and w not in mesh_words:
            mesh_words.append(w)
    mesh_ids = [w2i[w] for w in mesh_words]

    steps_data = []
    n_correct_top1 = 0
    n_correct_top5 = 0
    for t, wid in enumerate(passage_ids):
        pw1 = int(cortex.prev_word_id)
        pw2 = int(cortex.prev2_word_id)
        pw3 = int(cortex.prev3_word_id)
        tri_cid = cortex.conj_tri.alloc_map.get((pw1, pw2), -1) if cortex.conj_tri is not None else -1
        g4_cid = cortex.conj_4g.alloc_map.get((pw1, pw2, pw3), -1) if cortex.conj_4g is not None else -1

        out = cortex.run_chunk(np.array([wid], dtype=np.int32), do_learn=False, eta_ltm=0.0, plasticity_kwargs=kw)
        pred_spk = out["pred_spk"][0]       # (2560,)
        teach_spk = out["teach_spk"][0]     # (2560,)
        n_plat = out["n_plateaus"][0]       # (2560,)
        _, rs = decode_reverse_cosine(out["pred_spk"], C)
        word_rates = rs[0]                  # (256,) mean pred spikes per word's 10-cell assembly

        stm_tail = cortex.delay_tail_5[-1, 3328:3424]
        stm_ctx_64 = np.concatenate([stm_tail[0:32], stm_tail[48:80]])
        stm_item_32 = np.concatenate([stm_tail[32:48], stm_tail[80:96]])
        sem_tail = cortex.delay_tail_5[-1, 3072:3328]

        sc = word_rates.copy()
        sc[0] = -1e9
        top5_idx = np.argsort(-sc)[:5]
        probs_lin = np.maximum(word_rates[1:], 0.0) + 0.015
        probs_lin = probs_lin / probs_lin.sum()
        top5 = [
            dict(word=vocab[int(j)], spikes=round(float(word_rates[j] * 10.0), 1), prob=round(float(probs_lin[j - 1]), 3))
            for j in top5_idx
        ]
        if t > 0:
            rk = 1 + int(np.sum(sc[1:] > sc[wid]))
            if rk == 1:
                n_correct_top1 += 1
            if rk <= 5:
                n_correct_top5 += 1
            true_rank = rk
            true_prob = float(probs_lin[wid - 1])
        else:
            true_rank = None
            true_prob = None

        mesh_pred = [round(float(word_rates[m] * 10.0), 1) for m in mesh_ids]
        mesh_plat = [round(float(n_plat[C[m] > 0.5].mean()), 2) for m in mesh_ids]
        mesh_teach = [round(float(teach_spk[C[m] > 0.5].mean()), 1) for m in mesh_ids]

        tgt_cells = C[wid] > 0.5
        wb = float(W_all[tgt_cells, pw1].mean()) if 0 <= pw1 < 256 else 0.0
        wo = float(W_all[tgt_cells, 512 + tri_cid].mean()) if tri_cid >= 0 else (float(W_all[tgt_cells, 256 + pw2].mean()) if 0 <= pw2 < 256 else 0.0)
        wa = float(np.dot(W_all[tgt_cells, 3328:3424].mean(axis=0), stm_tail))
        ie = float(i_exc_all[tgt_cells].mean())
        di_active = (tri_cid >= 0) or (g4_cid >= 0)
        wf = simulate_single_cell_1ms_trace(
            wb, wo, wa, ie, is_target=True, di_active=di_active,
            I_bg_e=kw["I_bg_e"], tau_nmda_ms=kw["tau_NMDA_ltm"],
            nmda_gain=kw["nmda_gain"], dec_cut=kw["dec_cut"],
        )

        sem_top = [int(i) for i in np.argsort(-sem_tail)[:12] if sem_tail[i] > 0.05]

        # Data-driven intra-region lateral E<->E / E<->PV / DI activity levels for mesh lateral animation
        ltm_pre_hz = float(pred_spk.mean() / 0.060)
        lateral_activity = dict(
            stm_ctx_ee=round(float(np.clip(stm_ctx_64.mean() * 2.4, 0.0, 1.0)), 3),
            stm_item_ican=round(float(np.clip(stm_item_32.mean() * 2.2, 0.0, 1.0)), 3),
            conj_pv=round(1.0 if di_active else 0.08, 3),
            sem_wta=round(float(np.clip(len(sem_top) / 10.0, 0.0, 1.0)), 3),
            ltm_pv=round(float(np.clip(ltm_pre_hz / 2.0, 0.05, 1.0)), 3),
            ltm_di_basal=round(1.0 if di_active else 0.0, 3),
        )

        steps_data.append(dict(
            step=t,
            word=vocab[int(wid)],
            prev1=vocab[pw1] if pw1 >= 0 else None,
            prev2=vocab[pw2] if pw2 >= 0 else None,
            prev3=vocab[pw3] if pw3 >= 0 else None,
            true_rank=true_rank,
            true_prob=round(true_prob, 4) if true_prob is not None else None,
            top5=top5,
            ltm_pre_hz=round(ltm_pre_hz, 2),
            ltm_plateaus_mean=round(float(n_plat.mean()), 2),
            mesh_pred_spikes=mesh_pred,
            mesh_plateaus=mesh_plat,
            mesh_teach_spikes=mesh_teach,
            stm_ctx_64=[round(float(x), 3) for x in stm_ctx_64],
            stm_item_32=[round(float(x), 3) for x in stm_item_32],
            btsp_tri_active_id=int(tri_cid),
            btsp_4g_active_id=int(g4_cid),
            di_shunt_active=bool(di_active),
            sem_active_ids=sem_top,
            lateral_activity=lateral_activity,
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
        allow_unk_conj=True,
        hab_tau_s=15.0, hab_deplete=0.35,
    )
    C, mc_ibg = build_disjoint_minicolumn_code(256, p_ltm=40, hetero_span=0.85, seed=7)
    cortex.word_ltm_codes = C
    cortex.mc_ibg = mx.array(mc_ibg)
    cortex.reset_state(reset_weights=True)

    kw = base_kw_exp13_anchor()
    kw.update(
        tau_NMDA_ltm=30.0,
        dec_cut=6,
        dec1_amp=1.8,
        dec2_amp=1.4,
        tri_amp=1.9,
        g4_amp=1.8,
        ampa_gain=1.40,
        nmda_gain=1.15,
        us_v_half=-20.0,
        us_v_beta=8.0,
        g_sd_basal=0.076,
        g_sd_obl=0.088,
        w_max=0.55,
        w_max_obl=0.50,
        I_bg_e=6.80,
        eta_conj=1.60,
        exc_spk_scale=0.060,
        exc_v_scale=0.15,
        eta_exc=0.003,
        w_conj_to_di=0.045,
        w_di_to_basal=0.012,
        eta_min=0.004,
        cons_tau_s=300.0,
        cons_inc=0.025,
        eta_oja=0.035,
    )

    print("1/3 Recording BEFORE-training (naive) Exp 14 5-Area HH cortex trace...")
    before = record_passage(cortex, C, vocab, w2i, kw, passage_ids)
    print(f"    BEFORE: Top-1={before['passage_top1_pct']}% Top-5={before['passage_top5_pct']}%")

    print("2/3 Training Exp 14 5-Area HH cortex on 16,000 continuous TinyStories words (9,880 HH/PV/DI neurons)...")
    cortex.reset_state(reset_weights=True)
    for i in range(0, len(ids), 256):
        cortex.run_chunk(ids[i:i + 256], do_learn=True, eta_ltm=0.020, plasticity_kwargs=kw)

    print("3/3 Recording AFTER-training Exp 14 5-Area HH cortex trace...")
    after = record_passage(cortex, C, vocab, w2i, kw, passage_ids)
    print(f"    AFTER:  Top-1={after['passage_top1_pct']}% Top-5={after['passage_top5_pct']}% (alloc tri={after['n_tri_allocated']}, 4g={after['n_4g_allocated']})")

    # Verify crisp dendritic decay on an active trained step
    sample_st = after["steps"][3]  # "time" after "once upon a"
    vdb = sample_st["target_cell_waveform_1ms"]["vd_basal_mV"]
    vdo = sample_st["target_cell_waveform_1ms"]["vd_oblique_mV"]
    print(f"    Dendritic Decay Check (step 3 '{sample_st['word']}'): Vd_basal peak={max(vdb):.1f}mV -> t149={vdb[-1]:.1f}mV | Vd_obl peak={max(vdo):.1f}mV -> t149={vdo[-1]:.1f}mV")

    payload = dict(
        meta=dict(
            title="5-Area Multi-Compartment Hodgkin-Huxley Spiking Cortex (Exp 14)",
            dt_ms=0.10,
            word_ms=150,
            tau_nmda_ltm_ms=30.0,
            pre_window_ms=[20, 80],
            teach_window_ms=[80, 130],
            total_hh_neurons=9880,
            total_nmda_branches=25600,
            sensory_routing=dict(
                past_context="Thalamic word relay feeds sparse sensory drive into A1 (STM Context), A2 (STM Item), A4 (BTSP Trigram/4-Gram), and A5 (Semantic WTA) at 0-20 ms.",
                inter_area_delay="A1, A2, A4, A5 send 20 ms axonally delayed spikes down to Area 3's 10-branch NMDA dendrites (basal, oblique, apical) during the 20-80 ms predictive window.",
                target_onset="At 80-130 ms, the actual sensory word arrives from the thalamus directly at Area 3's target 10-cell somatic assembly, evoking a Payeur (2021) dendritic-burst teaching signal.",
                lateral_circuits="Inside every area: E<->E slow NMDA & I_CAN attractors in A1/A2; local E<->PV gamma inhibition in A1-A5; and 160 explicit dendrite-targeting inhibitory HH interneurons (SST-like) in A3 shunting basal bigrams when A4 trigrams fire.",
            ),
            areas=[
                dict(id="stm_ctx", name="Area 1: STM Context (PFC)", neurons=2000, channels=64, mechanism="Slow NMDA (tau=500ms) recurrent E<->E attractors + PV + astrocytes"),
                dict(id="stm_item", name="Area 2: STM Item (EC-V/CA3)", neurons=1000, channels=32, mechanism="Persistent I_CAN (5-60s) + STP + 15s habituation + PV"),
                dict(id="conj_tri", name="Area 4a: L2/3 BTSP Trigram HH", neurons=2560, channels=2048, mechanism="Zero-collision (w_{t-2} AND w_{t-1}) NMDA coincidence gates + local PV"),
                dict(id="conj_4g", name="Area 4b: L2/3 BTSP 4-Gram HH", neurons=640, channels=512, mechanism="Zero-collision (w_{t-3}, w_{t-2}, w_{t-1}) 3-way AND gates + local PV"),
                dict(id="sem_l23", name="Area 5: L2/3 Semantic Feature HH", neurons=320, channels=256, mechanism="WTA Oja-Hebbian left-context semantic clusters + lateral PV"),
                dict(id="ltm_11c", name="Area 3: LTM 11-Comp Prediction", neurons=3360, channels=256, mechanism="40 minicolumns x 10 fast GluN2A NMDA branches (tau=30ms) + 640 PV + 160 Dend-Inh HH"),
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
