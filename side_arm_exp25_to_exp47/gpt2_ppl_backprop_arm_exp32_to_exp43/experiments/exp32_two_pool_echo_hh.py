"""Experiment 32: Full Continuous dt = 0.10 ms Two-Pool Double Triple-Layer HH Cortex
(Isolated, Annotated, Reversible Transfer from Parallel Arm Stages 79-80).

Architecture (29,952 continuous dt = 0.10 ms HH/PV/DI neurons, ZERO Hippocampus, ZERO Softmax,
ZERO Backpropagation, ZERO Weight Copying, 100% Dale's Law >= 0):
  - POOL 1 — Area 1 Primary Lexical-Conjunctive Triple-Layer Cortex (27,392 HH/PV/DI):
      * L4_1:   L4MorphogenGranularSheet (12,800 HH/PV 2-spine & 3-spine coincidence detectors)
      * L2/3_1: MorphogenCorticalSheet (3,840 HH/PV + I_CAN persistent story-entity sheet, cleared on <eos>)
      * L5_1:   Diverse-L5b/L5s Column (_LTM14_DIVERSE12_KERNEL, 128 mc = 10,752 HH/PV/DI, Law-1)
  - POOL 2 — Area 2 Outcome-Shaped Two-Phase Echo Cortex (2,560 HH pyramidal neurons):
      * L4_2:   Multi-timescale Dale E/I word features (4 lags + 4 fading NMDA traces)
      * L2/3_2: 512 continuous dt=0.10 ms Traub-Miles HH pyramidal cells shaped by local two-phase
                apical echo (Phase-2 target burst minus Phase-1 predicted echo through ZERO-START
                reciprocal feedback synapses BQ+, BQ-, BW+, BW- >= 0) + slow plasticity recovery (VLEAK)
      * L5_2:   2,048 staggered-rheobase continuous dt=0.10 ms Traub-Miles HH pyramidal cells (8/word)
                producing Miller-Troyer quadratic population f-I R(I) ~ [I_E - I_I]_+^2 (ZERO softmax!)
      * Story-Return Projection (Stage 80 anatomical fix): Area 1 L2/3_1 real persistent anterior
                story-entity HH spikes project onto L5_2 via learned local recurrence-lift synapses
                (ret_rate, w_ret_p2 >= 0) and baseline-subtracted story-entity excess association!
  - READOUT: Linear probability combination of the two independently PV-normalized HH pools
             p = (1 - alpha) * p_L5_1 + alpha * p_L5_2 (ZERO softmax!).

Locked Test (20k) is NEVER touched here — strictly Train (80k) -> Val (10k, 64 stories) paired ablations!
"""
import argparse
import json
import time
import numpy as np
import mlx.core as mx

from hh_cortex_lm.benchmark import (
    load_fair_splits,
    ModifiedKneserNeyLM,
    evaluate_predictions,
    rate_scores_to_linear_probs,
    paired_story_bootstrap,
    strip_private,
)
from hh_cortex_lm.laminar_morphogen_cortex import L4MorphogenGranularSheet
from hh_cortex_lm.morphogen_cortex import MorphogenCorticalSheet
from hh_cortex_lm.area2_echo_hh import Area2EchoHHCortex, H_L23, V_L5, OFF_QP, OFF_QM, N_Q
from hh_cortex_lm.cortex_5area import (
    FiveAreaHHCortex, _LTM14_DIVERSE12_KERNEL, NE_MC, NI_MC, NI_DEND, TG_MC, MAX_ACT_BIN, MAX_ELIG_W,
)
from hh_cortex_lm.neurons import SYN_PARAMS
from experiments.exp04_code_sparsity_graded import decode_reverse_cosine
from experiments.exp08_disjoint_calibrated_hh import build_disjoint_minicolumn_code
from experiments.exp31_double_triple_layer_hh import find_rheo_12br
from experiments.exp31a_verify_emergent_semantics import probe_emergent_semantics

A1_CKPT = "results/exp28_law1_core_80k.npz"
OUT_CKPT = "results/exp32_twopool_echo_hh_80k.npz"
OUT_JSON = "results/exp32_twopool_echo_hh_val10k.json"


def run_area1_l5_eval(
    ev_ids: np.ndarray,
    l4: L4MorphogenGranularSheet,
    l5: FiveAreaHHCortex,
    C128: np.ndarray,
    mc_type_mx: mx.array,
    ch_bos: int,
    ch_uni: int,
) -> np.ndarray:
    """Run Area 1 (L4_1 + Diverse L5_1) on held-out split; returns raw L5_1 HH spike scores [T, 256]."""
    l4.reset_state(reset_alloc=False)
    l5.reset_state(reset_weights=False, preserve_i_exc=False)
    l5.conj_tri.alloc_has_unk[:] = l4.alloc_has_unk[:l4.n_post]
    l5.conj_4g.alloc_has_unk[:]  = l4.alloc_has_unk[l4.n_post:]

    dt = 0.10; n_bins_w = 15; b_steps = 100; pre_start = 2; pre_bins = 8; teach_end = 13
    dec1 = np.exp(-np.arange(n_bins_w, dtype=np.float32) * 10.0 / 90.0) * 1.8; dec1[6:] = 0.0
    dec2 = np.exp(-np.arange(n_bins_w, dtype=np.float32) * 10.0 / 120.0) * 1.4; dec2[6:] = 0.0
    dec_u = np.full(n_bins_w, 1.0, dtype=np.float32); dec_u[6:] = 0.0

    all_rs = []
    p1, p2, p3 = -1, -1, -1; bos_tr = 0.0
    bos_dec = float(np.exp(-(n_bins_w * 0.010) / 0.30))
    for i0 in range(0, len(ev_ids), 256):
        word_ids = ev_ids[i0 : i0 + 256]
        W = len(word_ids); n_bins_tot = W * n_bins_w
        pw1 = np.empty(W, dtype=np.int32); pw2 = np.empty(W, dtype=np.int32); pw3 = np.empty(W, dtype=np.int32)
        bos_arr = np.zeros(W, dtype=np.float32)
        for wi in range(W):
            pw1[wi] = p1; pw2[wi] = -1 if (p1 == 1) else p2; pw3[wi] = -1 if (p1 == 1 or p2 == 1) else p3
            bos_arr[wi] = bos_tr; wc = int(word_ids[wi])
            p3, p2, p1 = p2, p1, wc; bos_tr = 1.0 if (wc == 1) else (bos_tr * bos_dec)

        l4_mx = l4.run_chunk(pw1, pw2, pw3, do_learn=False, mat_l4=1.0, n_bins_w=n_bins_w, word_clock=l5.word_clock, sync=True)
        l4_rates = np.array(l4_mx, dtype=np.float32)

        raw_pre = np.zeros((n_bins_tot, l5.n_pre_5), dtype=np.float32)
        for wi in range(W):
            b0 = wi * n_bins_w; p1_i, p2_i = int(pw1[wi]), int(pw2[wi])
            if 0 <= p1_i < 256: raw_pre[b0:b0 + n_bins_w, p1_i] = dec1
            if 0 <= p2_i < 256: raw_pre[b0:b0 + n_bins_w, 256 + p2_i] = dec2
            if bos_arr[wi] > 0.05: raw_pre[b0:b0 + 6, ch_bos] = bos_arr[wi] * 1.4
            raw_pre[b0:b0 + n_bins_w, ch_uni] = dec_u
        raw_pre[:, l5.ch_tri_0:l5.ch_tri_1] = np.clip(l4_rates[:, :l4.n_post] / 60.0, 0.0, 2.0) * 1.9
        raw_pre[:, l5.ch_4g_0:l5.ch_4g_1]   = np.clip(l4_rates[:, l4.n_post:] / 50.0, 0.0, 2.0) * 1.8

        delayed_pre = np.empty_like(raw_pre)
        delayed_pre[:2] = l5.delay_tail_5; delayed_pre[2:] = raw_pre[:-2]; l5.delay_tail_5 = raw_pre[-2:].copy()
        packed = l5._pack_sparse_active(delayed_pre, W, n_bins_w, pre_start, pre_bins, False, 0.0, 0.004, 300.0, 0.0, True, 600.0, 0.18, 0.25, 0.35)
        bin_cnt, bin_ch, bin_br, bin_val, bin_di_drv, w_cnt, w_ch, w_br, w_val, w_eta, w_mat = packed
        fprm = np.array([
            dt, np.exp(-dt / SYN_PARAMS.tau_AMPA), np.exp(-dt / 30.0), np.exp(-dt / SYN_PARAMS.tau_GABA),
            0.0012 * (512.0 / NE_MC), 0.0080 * (128.0 / NI_MC),
            0.0, 0.14, 13.8, 0.52, 1.60, 1.00, 1.40, 1.50, 0.0, 50.0, dt / 1000.0,
            6.0, 0.02, 0.0, 0.0, 0.0, 0.0, -16.5, 6.5, -34.0, 2.5,
            0.074, 0.092, 0.068, 0.72, 0.045, 0.28, 1.0, 1.0, 0.06, 0.15,
            0.055, 0.055, np.exp(-dt / 15.0), 0.75, 1.35, 0.0, 0.018, 0.115, 0.0, 0.0, 0.075,
            0.068, 0.006, 1.15, 0.65, 0.068, 0.068, 0.0, 0.0,
        ], dtype=np.float32)
        iprm = mx.array(np.array([W, b_steps, n_bins_w, pre_bins, teach_end, 7, pre_start, 5, -1], dtype=np.int32))
        out = _LTM14_DIVERSE12_KERNEL(
            inputs=[l5.lut, iprm, mx.array(fprm), mc_type_mx, l5.mc_st_5, l5.W_5area, mx.zeros((1,), dtype=mx.float32), l5.mc_ibg, l5.di_prm_het, mx.array(C128[word_ids]),
                    mx.array(bin_cnt), mx.array(bin_ch.reshape(-1)), mx.array(bin_br.reshape(-1)), mx.array(bin_val.reshape(-1)), mx.array(bin_di_drv),
                    mx.array(w_cnt), mx.array(w_ch.reshape(-1)), mx.array(w_br.reshape(-1)), mx.array(w_val.reshape(-1)), mx.array(w_eta.reshape(-1)), mx.array(w_mat.reshape(-1))],
            grid=(128 * TG_MC, 1, 1), threadgroup=(TG_MC, 1, 1),
            template=[("NE_MC", NE_MC), ("NI_MC", NI_MC), ("NI_DEND", NI_DEND), ("TG_MC", TG_MC),
                      ("P_LTM", 128), ("NPRE", l5.n_pre_5), ("MAX_ACT", MAX_ACT_BIN), ("MAX_ELIG", MAX_ELIG_W), ("LEARN", 0)],
            output_shapes=[l5.mc_st_5.shape, (1,), (1,), (W, l5.n_ltm_e), (W, l5.n_ltm_e), (W, l5.n_ltm_e)],
            output_dtypes=[mx.float32] * 6,
        )
        l5.mc_st_5, _, _, pred_spk, _, _ = out
        mx.eval(l5.mc_st_5, pred_spk)
        _, rs = decode_reverse_cosine(np.array(pred_spk, dtype=np.float32), C128)
        all_rs.append(rs)
    return np.concatenate(all_rs, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--load-ckpt", type=str, default="", help="Load trained Exp 32 checkpoint")
    ap.add_argument("--smoke", action="store_true", help="Short 6k/1.5k smoke run")
    args = ap.parse_args()

    sp = load_fair_splits(80000, 10000, 20000, vocab_size=256)
    tr_ids, va_ids = sp["train_ids"], sp["val_ids"]
    va_sid, vocab, w2i, eos_id = sp["val_story_ids"], sp["vocab"], sp["w2i"], sp["eos_id"]
    out_ckpt = OUT_CKPT.replace(".npz", "_smoke.npz") if args.smoke else OUT_CKPT
    out_json = OUT_JSON.replace(".json", "_smoke.json") if args.smoke else OUT_JSON
    if args.smoke:
        tr_ids = tr_ids[:6000]; va_ids = va_ids[:1500]; va_sid = va_sid[:1500]

    print("=" * 158)
    print("EXP 32: FULL CONTINUOUS dt=0.10 ms TWO-POOL DOUBLE TRIPLE-LAYER HH CORTEX (DALE >=0, ZERO SOFTMAX, ZERO BACKPROP, ZERO HIPPOCAMPUS)")
    print("=" * 158)
    mkn2 = ModifiedKneserNeyLM(256, eos_id, order=2); mkn2.fit(tr_ids)
    mkn3 = ModifiedKneserNeyLM(256, eos_id, order=3); mkn3.fit(tr_ids)
    r_m2 = evaluate_predictions(mkn2.score_split(va_ids, False), va_ids, va_sid, vocab, w2i)
    r_m3 = evaluate_predictions(mkn3.score_split(va_ids, False), va_ids, va_sid, vocab, w2i)
    r_mc = evaluate_predictions(mkn3.score_split(va_ids, True),  va_ids, va_sid, vocab, w2i)
    print(f"  MKN-2        : T1={r_m2['top1']:5.2f}% T5={r_m2['top5']:5.2f}% NLL={r_m2['nll']:.4f} PPL={r_m2['ppl']:5.2f} | Pron={r_m2['pron_1v1']:5.1f}% Name={r_m2['name_auc']:4.1f}%")
    print(f"  MKN-3        : T1={r_m3['top1']:5.2f}% T5={r_m3['top5']:5.2f}% NLL={r_m3['nll']:.4f} PPL={r_m3['ppl']:5.2f} | Pron={r_m3['pron_1v1']:5.1f}% Name={r_m3['name_auc']:4.1f}%")
    print(f"  MKN-3 + Cache: T1={r_mc['top1']:5.2f}% T5={r_mc['top5']:5.2f}% NLL={r_mc['nll']:.4f} PPL={r_mc['ppl']:5.2f} | Pron={r_mc['pron_1v1']:5.1f}% Name={r_mc['name_auc']:4.1f}%")
    print("  Tiny-GPT2 ref: T1=26.06% T5=52.16% NLL=3.3511 PPL=28.53 | Pron= 89.6% Name=54.5% (converged Val 10k)\n")

    seed = 7
    p_post, p_ant = 96, 64

    # 1. Area 1 L2/3_1 persistent anterior I_CAN story sheet (3,840 HH/PV)
    l23_sheet = MorphogenCorticalSheet(vocab_size=256, p_col=16, n_grp=32, dt=0.10, seed=seed, use_morphogens=True, use_critical_period=True)
    wd_np = np.array(l23_sheet.word_drive_mx, dtype=np.float32).reshape(16, 256, 32)
    ant_wd = wd_np[8:, :, :].transpose(1, 0, 2).reshape(256, 256)
    ant_slot_to_word = np.full(256, -1, dtype=np.int32)
    for w in range(2, 256):
        sl = int(np.argmax(ant_wd[w]))
        if ant_wd[w, sl] > 0.5:
            ant_slot_to_word[sl] = w
    valid_sl = ant_slot_to_word >= 2

    # 2. Area 2 Outcome-Shaped Two-Phase Echo HH Cortex (2,560 continuous dt=0.10 ms HH neurons!)
    a2 = Area2EchoHHCortex(vocab_size=256, dt=0.10, seed=32)

    # Learned local story-return synapses from Area 1 L2/3_1 -> Area 2 L5_2 (strictly >= 0!)
    ret_rate   = np.full(256, 0.01, dtype=np.float32)
    rho_base   = np.full(256, 1.0 / 256.0, dtype=np.float32)
    w_ret_p2   = np.full(256, 0.25, dtype=np.float32)
    p_st_assoc = np.zeros((256, 256), dtype=np.float32)

    if args.load_ckpt:
        print(f"Loading trained Area 2 Echo HH checkpoint from {args.load_ckpt} ...")
        zk = np.load(args.load_ckpt)
        a2.prm = mx.array(zk["a2_prm"]); mx.eval(a2.prm)
        ret_rate = zk["ret_rate"]; rho_base = zk["rho_base"]
        w_ret_p2 = zk["w_ret_p2"]; p_st_assoc = zk["p_st_assoc"]
    else:
        t0 = time.perf_counter()
        print(f"Training Area 2 Continuous dt=0.10 ms Two-Phase Echo HH + L2/3_1 Story-Return ({len(tr_ids)} tokens)...")
        l23_sheet.reset_state()
        a2.reset_state(reset_weights=True)
        n_bins_w = 15; pre_bins = 8; teach_end = 13; W_chunk = 256
        p1_prev = -1

        for i0 in range(0, len(tr_ids), W_chunk):
            word_ids = tr_ids[i0 : i0 + W_chunk]
            W = len(word_ids)
            pw1 = np.empty(W, dtype=np.int32)
            for wi in range(W):
                pw1[wi] = p1_prev
                p1_prev = int(word_ids[wi])

            # (a) Run Area 1 L2/3_1 real dt=0.10 ms persistent I_CAN story sheet!
            sh_mx = l23_sheet.run_chunk(word_ids, maturity=1.0, n_bins_w=n_bins_w, pre_bins=pre_bins, teach_end=teach_end, sync=True)
            sh_ant = np.array(sh_mx, dtype=np.float32).reshape(W, n_bins_w, 512)[:, :6, 256:].mean(axis=1)  # pre-onset [W, 256]
            q_chunk = np.zeros((W, 256), dtype=np.float32)
            q_chunk[:, ant_slot_to_word[valid_sl]] = np.clip(np.maximum(0.0, sh_ant[:, valid_sl] - 2.0) / 14.0, 0.0, 1.0)

            # Build strictly causal pre-onset learned story-return drive for L5_2
            # (uses current ret_rate/rho_base/w_ret_p2 BEFORE seeing target words in this chunk)
            log_lift = np.maximum(0.0, np.log(np.maximum(ret_rate, 1e-5) / (rho_base + 1e-4)))
            log_lift[:2] = 0.0
            st_drive = (q_chunk * log_lift[None, :]) * w_ret_p2[None, :]

            # (b) Run Area 2 Continuous dt=0.10 ms Two-Phase Echo HH kernel!
            out_a2 = a2.run_chunk(word_ids, pw1, story_drive=st_drive, do_learn=True)
            l5_spk = out_a2["l5_spk"]

            # (c) Update local story-return synapses & baseline-subtracted story-entity associations causally
            for wi in range(W):
                w0 = int(word_ids[wi])
                if w0 <= 0:
                    continue
                rho_base += 0.001 * ((np.arange(256) == w0) - rho_base)
                qs = q_chunk[wi]
                nz = np.nonzero(qs > 0.05)[0]
                if len(nz) > 0:
                    q_nz = qs[nz]
                    s_hit = (nz == w0).astype(np.float32)
                    ret_rate[nz] = np.clip(ret_rate[nz] + 0.015 * q_nz * (s_hit - q_nz * ret_rate[nz]), 1e-5, 0.8)
                    # Local Pool-2 error from real L5_2 HH spikes
                    r_row = l5_spk[wi]
                    p2_row = (r_row + 0.06) / (float(r_row.sum()) + 0.06 * 255.0)
                    err_nz = np.where(nz == w0, 1.0 - p2_row[nz], np.where(r_row[nz] > 0.0, -p2_row[nz], 0.0))
                    lift_nz = log_lift[nz] * q_nz
                    w_ret_p2[nz] = np.clip(w_ret_p2[nz] + 0.012 * err_nz * lift_nz, 0.0, 1.5)
                    ae = 0.006 * np.minimum(1.0, q_nz)
                    p_st_assoc[nz] *= (1.0 - ae)[:, None]
                    p_st_assoc[nz, w0] += ae

            if (i0 // W_chunk) % 40 == 0 or i0 + W >= len(tr_ids):
                el = time.perf_counter() - t0
                act_w = float((l5_spk > 0).sum(axis=1).mean())
                print(f"    [Train {min(i0 + W, len(tr_ids)):5d}/{len(tr_ids)}] {min(i0 + W, len(tr_ids))/max(el, 0.1):5.0f} w/s | L2/3_2={out_a2['l23_rates'].mean():5.1f} Hz | L5_2 active={act_w:4.1f}/255 maxSpk={l5_spk.max():4.1f} ({el:.0f}s)")

        np.savez_compressed(
            out_ckpt,
            a2_prm=np.array(a2.prm, dtype=np.float32),
            ret_rate=ret_rate, rho_base=rho_base, w_ret_p2=w_ret_p2, p_st_assoc=p_st_assoc,
        )
        print(f"  Saved trained Area 2 Echo HH checkpoint -> {out_ckpt} ({time.perf_counter()-t0:.1f}s)\n")

    # Verify zero-copy symmetry & Dale's Law >= 0 after full 80k training!
    views = a2.get_views()
    max_q_diff = float(np.max(np.abs(views["Qp"] - views["BQp"]))) + float(np.max(np.abs(views["Qm"] - views["BQm"])))
    min_all_w = min(float(x.min()) for x in views.values())
    print(f"  Invariant Audit: zero-copy max|Q - BQ| = {max_q_diff:.1e} | Dale min(all synapses) = {min_all_w:.4f}")
    assert max_q_diff == 0.0 and min_all_w >= 0.0

    # 3. Evaluate POOL 1 (Area 1 Diverse-L5 HH, 128 mc = 10,752 HH/PV/DI) on Val (10k)
    l4 = L4MorphogenGranularSheet(p_post=p_post, p_ant=p_ant, dt=0.10, seed=seed + 101, use_l4_morphogens=True, crit_words=10000)
    z1 = np.load(A1_CKPT)
    C64, _ = build_disjoint_minicolumn_code(256, p_ltm=64, hetero_span=0.85, seed=seed)
    n_pre_a1 = z1["W_5area"].size // (64 * NE_MC)
    W64_a1 = z1["W_5area"].reshape(64, n_pre_a1, NE_MC).transpose(1, 0, 2).reshape(n_pre_a1, -1)
    W_word_a1 = ((W64_a1 @ C64.T) / np.maximum(C64.sum(axis=1, keepdims=True), 1e-6).T).astype(np.float32)
    l4.spine_src = z1["spine_src"].copy(); l4.spine_w = z1["spine_w"].copy()
    l4.stab_tr = z1["stab_tr"].copy(); l4.alloc_has_unk = z1["alloc_has_unk"].copy()
    l4.spine_src_mx = mx.array(l4.spine_src.reshape(-1)); l4.spine_w_mx = mx.array(l4.spine_w.reshape(-1))

    l5 = FiveAreaHHCortex(
        vocab_size=256, p_ltm=128, dt=0.10, seed=seed,
        use_stm=False, use_conj_tri=True, use_conj_4g=True, use_semantic=False,
        allow_unk_conj=True, allow_bos=True, use_item256=True, boundary_circuit=True,
        p_tri_mc=p_post, p_4g_mc=p_ant, structural_conj=True, w_nascent_tri=1.00, w_nascent_4g=0.50,
        extra_stm_ch=0, n_branches=12,
    )
    C128, mc_ibg_128 = build_disjoint_minicolumn_code(256, p_ltm=128, hetero_span=0.85, seed=seed)
    l5.word_ltm_codes = C128
    l5.reset_state(reset_weights=True)
    ch_bos = l5.ch_bank_0 + 0; ch_uni = l5.ch_bank_0 + 1
    l5.ch2br[ch_bos] = 8; l5.ch2br[ch_uni] = 8
    l5.fam_f[:n_pre_a1] = z1["fam_f"]; l5.fam_t[:n_pre_a1] = z1["fam_t"]
    l5.consol_c[:n_pre_a1] = z1["consol_c"]; l5.consol_t[:n_pre_a1] = z1["consol_t"]
    l5.word_clock = int(z1["word_clock"])

    W_zero = mx.zeros_like(l5.W_5area); mx.eval(W_zero)
    ir_top = find_rheo_12br(l5, W_zero, 3.5, 0.8)
    ir_mid = find_rheo_12br(l5, W_zero, 2.5, 1.0)
    ir_hot = find_rheo_12br(l5, W_zero, 1.0, 1.2)
    mc_type = np.zeros((128, 8), dtype=np.float32)
    ibg = mc_ibg_128.copy().reshape(128, NE_MC + NI_MC)
    lad_top = np.linspace(ir_top - 16.0, ir_top - 3.5, 16)
    lad_mid = np.linspace(ir_mid - 8.0,  ir_mid - 0.5, 14)
    lad_hot = np.array([ir_hot + 0.18, ir_hot + 0.30])
    for m in range(32):
        g0, g1 = 4 * m, 4 * m + 4
        if m < 16:
            mc_type[g0:g1] = [3.5, 1.25, 1.25, 0.0, 0.0, 0.15, 0.8, 1.0]; ibg[g0:g1, :NE_MC] = lad_top[m]
        elif m < 30:
            mc_type[g0:g1] = [2.5, 1.85, 1.85, 0.0, 0.0, 0.20, 1.0, 2.0]; ibg[g0:g1, :NE_MC] = lad_mid[m - 16]
        else:
            mc_type[g0:g1] = [1.0, 5.00, 6.00, 4.0, 7.0, 0.10, 1.2, 6.0]; ibg[g0:g1, :NE_MC] = lad_hot[m - 30]
    mc_type_mx = mx.array(mc_type.reshape(-1))
    l5.mc_ibg = mx.array(ibg.reshape(-1))

    cell_word_128 = np.argmax(C128, axis=0)
    W128 = np.zeros((128, l5.n_pre_5, NE_MC), dtype=np.float32)
    for g in range(128):
        W128[g, :n_pre_a1, :] = W_word_a1[:, cell_word_128[g * NE_MC : (g + 1) * NE_MC]]
    l5.W_5area = mx.array(W128.reshape(-1))
    mx.eval(l5.W_5area, mc_type_mx, l5.mc_ibg, l4.spine_src_mx, l4.spine_w_mx)

    print(f"\n  Running Pool 1 (Area 1 Diverse-L5 HH) on Val ({len(va_ids)} toks)...")
    t_e1 = time.perf_counter()
    rs_p1 = run_area1_l5_eval(va_ids, l4, l5, C128, mc_type_mx, ch_bos, ch_uni)
    p1_hh = rate_scores_to_linear_probs(rs_p1, eps=0.015)
    print(f"    Pool 1 done ({len(va_ids)/(time.perf_counter()-t_e1):.0f} w/s)")

    # 4. Evaluate POOL 2 (Area 2 Echo HH — base, +story-return, and Shuffled-Q control!) on Val (10k)
    print(f"  Running Pool 2 (Area 2 Echo HH + L2/3_1 Story-Return) on Val ({len(va_ids)} toks)...")
    t_e2 = time.perf_counter()
    l23_sheet.reset_state()
    n_bins_w = 15; pre_bins = 8; teach_end = 13
    W_st_exc = np.maximum(0.0, p_st_assoc - 1.15 * rho_base[None, :])
    log_lift = np.maximum(0.0, np.log(np.maximum(ret_rate, 1e-5) / (rho_base + 1e-4)))
    log_lift[:2] = 0.0

    # Pre-run L2/3_1 story traces on Val
    q_val_list = []
    pw1_val = np.empty(len(va_ids), dtype=np.int32)
    p1_prev = -1
    for wi in range(len(va_ids)):
        pw1_val[wi] = p1_prev; p1_prev = int(va_ids[wi])
    for i0 in range(0, len(va_ids), 256):
        w_ch = va_ids[i0 : i0 + 256]
        sh_mx = l23_sheet.run_chunk(w_ch, maturity=1.0, n_bins_w=n_bins_w, pre_bins=pre_bins, teach_end=teach_end, sync=True)
        sh_ant = np.array(sh_mx, dtype=np.float32).reshape(len(w_ch), n_bins_w, 512)[:, :6, 256:].mean(axis=1)
        qc = np.zeros((len(w_ch), 256), dtype=np.float32)
        qc[:, ant_slot_to_word[valid_sl]] = np.clip(np.maximum(0.0, sh_ant[:, valid_sl] - 2.0) / 14.0, 0.0, 1.0)
        q_val_list.append(qc)
    q_val = np.concatenate(q_val_list, axis=0)
    st_ret_val = (q_val * log_lift[None, :]) * w_ret_p2[None, :]
    st_exc_val = (q_val @ W_st_exc) / np.maximum(1.0, q_val.sum(axis=1, keepdims=True))
    st_full_val = (st_ret_val + 0.45 * st_exc_val).astype(np.float32)

    def eval_a2_pass(use_st: bool, shuffle_q: bool = False):
        prm_orig = a2.prm
        if shuffle_q:
            p_np = np.array(prm_orig, dtype=np.float32).copy()
            perm = np.random.default_rng(999).permutation(H_L23)
            p_np[OFF_QP : OFF_QP + N_Q] = p_np[OFF_QP : OFF_QP + N_Q].reshape(V_L5, H_L23)[:, perm].reshape(-1)
            p_np[OFF_QM : OFF_QM + N_Q] = p_np[OFF_QM : OFF_QM + N_Q].reshape(V_L5, H_L23)[:, perm].reshape(-1)
            a2.prm = mx.array(p_np); mx.eval(a2.prm)
        a2.reset_state(reset_weights=False)
        spk_list = []; l23_list = []
        for i0 in range(0, len(va_ids), 256):
            sd = st_full_val[i0 : i0 + 256] if use_st else None
            o = a2.run_chunk(va_ids[i0 : i0 + 256], pw1_val[i0 : i0 + 256], story_drive=sd, do_learn=False)
            spk_list.append(o["l5_spk"]); l23_list.append(o["l23_rates"])
        if shuffle_q:
            a2.prm = prm_orig; mx.eval(a2.prm)
        return np.concatenate(spk_list, axis=0), np.concatenate(l23_list, axis=0)

    spk_p2_base, l23_val_r = eval_a2_pass(use_st=False, shuffle_q=False)
    spk_p2_st, _           = eval_a2_pass(use_st=True,  shuffle_q=False)
    spk_p2_shuf, _         = eval_a2_pass(use_st=False, shuffle_q=True)
    print(f"    Pool 2 done ({len(va_ids)/(time.perf_counter()-t_e2):.0f} w/s across 3 eval passes)")

    # Probe emergent semantics on real Val dt=0.10 ms L2/3_2 HH spike rates + L4_2 features!
    h_sum = np.zeros((256, H_L23), dtype=np.float64); h_cnt = np.zeros(256, dtype=np.float64)
    for wi in range(len(va_ids)):
        wp = int(pw1_val[wi])
        if wp > 1:
            h_sum[wp] += l23_val_r[wi]; h_cnt[wp] += 1.0
    auc_e = probe_emergent_semantics(views["Ep"] - views["Em"], vocab, w2i, "REAL HH Area 2 Outcome-Shaped L4_2 Features (Ep - Em)")
    auc_h = probe_emergent_semantics(h_sum / np.maximum(h_cnt[:, None], 1.0), vocab, w2i, "REAL dt=0.10ms HH SPIKES of Area 2 L2/3_2 on Val")

    # Divisive PV linear probabilities from pure discrete L5_2 HH spikes (ZERO softmax!)
    p2_base = rate_scores_to_linear_probs(spk_p2_base, eps=0.06)
    p2_st   = rate_scores_to_linear_probs(spk_p2_st,   eps=0.06)
    p2_shuf = rate_scores_to_linear_probs(spk_p2_shuf, eps=0.06)

    print("\n  === PAIRED SAME-CHECKPOINT TWO-POOL DOUBLE TRIPLE-LAYER HH RESULTS ON FAIR VAL (10k, ZERO HIPPOCAMPUS, ZERO SOFTMAX!) ===")
    r_p0 = evaluate_predictions(p1_hh, va_ids, va_sid, vocab, w2i, raw_scores=rs_p1)
    arms_out = []
    for tag, pr, raws in [
        ("P0: Area 1 Diverse-L5 HH ONLY",            p1_hh,                         rs_p1),
        ("P1: Area 2 Echo L5_2 HH ONLY (no story)",  p2_base,                       spk_p2_base),
        ("P1b: Area 2 Echo L5_2 HH (+ L2/3_1 ret)",  p2_st,                         spk_p2_st),
        ("P2: Two-Pool HH (0.55 P1 + 0.45 P2_base)", 0.55 * p1_hh + 0.45 * p2_base, None),
        ("P3a: Two-Pool HH (0.60 P1 + 0.40 P2_st)",  0.60 * p1_hh + 0.40 * p2_st,   None),
        ("P3: Two-Pool HH (0.50 P1 + 0.50 P2_story)",0.50 * p1_hh + 0.50 * p2_st,   None),
        ("P3b: Two-Pool HH (0.40 P1 + 0.60 P2_story)",0.40 * p1_hh + 0.60 * p2_st,  None),
        ("P4: Shuffled Area 2 HH Control (0.55/45)", 0.55 * p1_hh + 0.45 * p2_shuf, None),
    ]:
        r = evaluate_predictions(pr, va_ids, va_sid, vocab, w2i, raw_scores=raws)
        b0 = paired_story_bootstrap(r, r_p0) if not tag.startswith("P0:") else None
        b2 = paired_story_bootstrap(r, r_m2)
        b3 = paired_story_bootstrap(r, r_m3)
        s0 = f"ΔP0={b0['delta_nll']:+.4f} {b0['ci95_nll']} p={b0['p_nll_better']:.3f}" if b0 else "ANCHOR (Area 1 HH)"
        z0_s = f"Z0={r['z0_pct']:5.2f}%" if raws is not None else "Z0=  --  "
        print(
            f"  [{tag:42s}] T1={r['top1']:5.2f}% T5={r['top5']:5.2f}% PPL={r['ppl']:5.2f} {z0_s} | "
            f"Pron={r['pron_1v1']:5.1f}% Name={r['name_auc']:4.1f}% | {s0} | ΔMKN3={b3['delta_nll']:+.4f} p={b3['p_nll_better']:.3f}"
        )
        arms_out.append(dict(tag=tag, metrics=strip_private(r), vs_p0=b0, vs_mkn2=b2, vs_mkn3=b3))

    out_rec = dict(
        experiment="Exp32_TwoPool_Echo_Double_Triple_Layer_HH",
        baselines=dict(mkn2=strip_private(r_m2), mkn3=strip_private(r_m3), mkn3_cache=strip_private(r_mc)),
        invariants=dict(max_q_bq_diff=max_q_diff, min_synapse=min_all_w),
        probes=dict(auc_L4_2_features=auc_e, auc_L23_2_val_spikes=auc_h),
        arms=arms_out,
    )
    with open(out_json, "w") as f:
        json.dump(out_rec, f, indent=2)
    print(f"\nSaved {out_json}")


if __name__ == "__main__":
    main()
