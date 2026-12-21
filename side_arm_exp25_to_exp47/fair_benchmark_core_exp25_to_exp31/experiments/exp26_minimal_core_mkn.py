"""Experiment 26: Locked Fair Modified Kneser-Ney Benchmark & Silent-Target (Z0%) Rescue on Minimal HH Core.

Protocol (strictly following grant-grade evaluation discipline):
  1. Uses `src/hh_cortex_lm/benchmark.py` story-aligned, train-only-vocab splits:
       Train (80,058 toks, 492 stories) / Val (10,077 toks, 64 stories, 7,140 scored) / Locked Test (UNTOUCHED!).
  2. Minimal HH Core ONLY (ZERO FEF, ZERO Striatal Gate, ZERO ATL/SemHub, ZERO CA3-CA1):
       - L4 Structural Spines (96 Tri + 64 4G = 12,800 HH/PV)
       - L2/3 Morphogen Story-Entity I_CAN Sheet (3,840 HH/PV)
       - L5-Post 10-Branch Multi-Compartment Predictive Cortex (5,376 HH/PV/DI)
       Total = 22,016 continuous dt = 0.10 ms HH/PV/DI neurons, ZERO softmax, ZERO backprop.
  3. Trains ONCE on Train (80k) and saves checkpoint `results/exp26_minimal_core_80k.npz` (or reloads if `--load-ckpt`).
  4. Screens pure biophysical silent-target (Z0%) rescues on Val (10k) without retraining (~15-20s per screen!),
     measuring exact Zero-Softmax LinPPL, Active PPL, Silent NLL, Z0%, Pron1v1, and 95% paired story-level
     bootstrap CIs directly against MKN-2 (35.30), MKN-3 (31.12), and MKN-3 + Story Cache (28.59)!

Usage:
  PYTHONPATH=.:src .venv/bin/python -u experiments/exp26_minimal_core_mkn.py
  PYTHONPATH=.:src .venv/bin/python -u experiments/exp26_minimal_core_mkn.py --load-ckpt
"""

import argparse
import json
import os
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
from hh_cortex_lm.morphogen_cortex import MorphogenCorticalSheet
from hh_cortex_lm.laminar_morphogen_cortex import L4MorphogenGranularSheet
from hh_cortex_lm.cortex_5area import (
    FiveAreaHHCortex,
    _LTM11_SPARSE_KERNEL,
    NE_MC, NI_MC, NI_DEND, TG_MC, MAX_ACT_BIN, MAX_ELIG_W,
)
from hh_cortex_lm.neurons import SYN_PARAMS
from experiments.exp04_code_sparsity_graded import decode_reverse_cosine
from experiments.exp08_disjoint_calibrated_hh import build_disjoint_minicolumn_code
from experiments.exp14_calibrated_sst_consolidation import base_kw_exp13_anchor

CKPT_PATH = "results/exp26_minimal_core_80k.npz"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--load-ckpt", action="store_true", help="Skip 80k training and reload saved checkpoint for instant Val screening")
    args = ap.parse_args()

    sp = load_fair_splits(80000, 10000, 20000, vocab_size=256)
    tr_ids, va_ids = sp["train_ids"], sp["val_ids"]
    va_sid, vocab, w2i, eos_id = sp["val_story_ids"], sp["vocab"], sp["w2i"], sp["eos_id"]

    print("=" * 144)
    print("EXP 26: LOCKED FAIR MKN BENCHMARK & SILENT-TARGET (Z0%) RESCUE ON MINIMAL HH CORE (22,016 HH/PV/DI)")
    print("=" * 144)
    print(f"  Train: {len(tr_ids):,} toks ({sp['n_train_stories']} stories) | Val: {len(va_ids):,} toks ({sp['n_val_stories']} stories) | Test: LOCKED ({len(sp['test_ids']):,} toks)")

    # Exact Modified Kneser-Ney Baselines on Val (10k, 7,140 scored tokens, 64 stories)
    mkn2 = ModifiedKneserNeyLM(256, eos_id, order=2); mkn2.fit(tr_ids)
    mkn3 = ModifiedKneserNeyLM(256, eos_id, order=3); mkn3.fit(tr_ids)
    r_m2 = evaluate_predictions(mkn2.score_split(va_ids, False), va_ids, va_sid, vocab, w2i)
    r_m3 = evaluate_predictions(mkn3.score_split(va_ids, False), va_ids, va_sid, vocab, w2i)
    r_mc = evaluate_predictions(mkn3.score_split(va_ids, True),  va_ids, va_sid, vocab, w2i)
    print(f"  MKN-2        : T1={r_m2['top1']:5.2f}% T5={r_m2['top5']:5.2f}% NLL={r_m2['nll']:.4f} PPL={r_m2['ppl']:5.2f} | Pron={r_m2['pron_1v1']:5.1f}%")
    print(f"  MKN-3        : T1={r_m3['top1']:5.2f}% T5={r_m3['top5']:5.2f}% NLL={r_m3['nll']:.4f} PPL={r_m3['ppl']:5.2f} | Pron={r_m3['pron_1v1']:5.1f}%")
    print(f"  MKN-3 + Cache: T1={r_mc['top1']:5.2f}% T5={r_mc['top5']:5.2f}% NLL={r_mc['nll']:.4f} PPL={r_mc['ppl']:5.2f} | Pron={r_mc['pron_1v1']:5.1f}%\n")

    # Minimal Clean HH Core (ZERO FEF, ZERO Striatal Gate, ZERO ATL/SemHub, ZERO CA3-CA1)
    seed = 7
    p_post, p_ant = 96, 64
    l4 = L4MorphogenGranularSheet(p_post=p_post, p_ant=p_ant, dt=0.10, seed=seed + 101, use_l4_morphogens=True, crit_words=10000)
    l23_sheet = MorphogenCorticalSheet(vocab_size=256, p_col=16, n_grp=32, dt=0.10, seed=seed, use_morphogens=True, use_critical_period=True)
    l5 = FiveAreaHHCortex(
        vocab_size=256, p_ltm=64, dt=0.10, seed=seed,
        use_stm=False, use_conj_tri=True, use_conj_4g=True, use_semantic=False,
        allow_unk_conj=True, allow_bos=True, use_item256=True, boundary_circuit=True,
        p_tri_mc=p_post, p_4g_mc=p_ant, structural_conj=True, w_nascent_tri=1.00, w_nascent_4g=0.50,
        extra_stm_ch=256, n_branches=10,  # Pure 512 sheet channels + 1 BOS!
    )
    C, mc_ibg = build_disjoint_minicolumn_code(256, p_ltm=64, hetero_span=0.85, seed=seed)
    l5.word_ltm_codes = C
    l5.mc_ibg = mx.array(mc_ibg)
    l5.reset_state(reset_weights=True)

    ch0 = l5.ch_bank_0
    ch_bos = ch0 + 512
    l5.ch2br[ch0 : ch0 + 256] = 8
    l5.ch2br[ch0 + 256 : ch0 + 512] = 9
    l5.ch2br[ch_bos] = 8

    kw = base_kw_exp13_anchor()
    kw.update(
        tau_NMDA_ltm=30.0, dec_cut=6, dec1_amp=1.8, dec2_amp=1.4, tri_amp=1.9, g4_amp=1.8,
        ampa_gain=1.40, nmda_gain=1.50, us_v_half=-16.5, us_v_beta=6.5,
        g_sd_basal=0.074, g_sd_obl=0.092, g_sd_api=0.060, g_sd_9=0.078,
        w_max=0.52, w_max_obl=0.68, w_max_api=0.28,
        I_bg_e=6.80, I_teach=13.8, burst_th=7,
        eta_skip2=0.75, eta_tri=1.60, eta_4g=1.35, eta_distal=2.80,
        exc_spk_scale=0.060, exc_v_scale=0.15, eta_exc=0.005, exc_max=2.5, exc_min=-1.5,
        w_conj_to_di=0.055, w_di_to_basal=0.032, tau_GABA_basal=15.0,
        di_fam_gated=True, di_het=True, unk_rel=0.25,
        tri_rule_mode=2, alpha_tri_hebb=0.115,
        ampa_weak_boost=0.80, ampa_weak_K=0.022, nmda_weak_boost=1.60,
        w_prune=0.0015,
        eta_min=0.004, cons_tau_s=300.0, cons_inc=0.025,
    )

    def run_chunk_core(word_ids: np.ndarray, do_learn: bool, words_seen: int, kw_ov: dict | None = None):
        k = kw if kw_ov is None else {**kw, **kw_ov}
        word_ids = np.asarray(word_ids, dtype=np.int32)
        W = len(word_ids)
        dt = 0.10; n_bins_w = 15; b_steps = 100; pre_start = 2; pre_bins = 8; teach_end = 13
        n_bins_tot = W * n_bins_w
        mat_l4 = float(np.clip(words_seen / 10000.0, 0.0, 1.0))
        mat_l23 = float(np.clip((words_seen - 2500.0) / 19500.0, 0.0, 1.0))

        pw1 = np.empty(W, dtype=np.int32)
        pw2 = np.empty(W, dtype=np.int32)
        pw3 = np.empty(W, dtype=np.int32)
        bos_arr = np.zeros(W, dtype=np.float32)
        p1, p2, p3 = l5.prev_word_id, l5.prev2_word_id, l5.prev3_word_id
        bos_tr = l5.bos_trace
        bos_dec = float(np.exp(-(n_bins_w * 0.010) / 0.30))
        for wi in range(W):
            pw1[wi] = p1
            pw2[wi] = -1 if (p1 == 1) else p2
            pw3[wi] = -1 if (p1 == 1 or p2 == 1) else p3
            bos_arr[wi] = bos_tr
            wc = int(word_ids[wi])
            p3, p2, p1 = p2, p1, wc
            bos_tr = 1.0 if (wc == 1) else (bos_tr * bos_dec)
        l5.prev_word_id, l5.prev2_word_id, l5.prev3_word_id = p1, p2, p3
        l5.bos_trace = bos_tr

        # Concurrent L4 + L2/3 Sheet
        l4_mx = l4.run_chunk(pw1, pw2, pw3, do_learn=do_learn, mat_l4=mat_l4, n_bins_w=n_bins_w, word_clock=l5.word_clock, sync=False)
        sh_mx = l23_sheet.run_chunk(word_ids, maturity=mat_l23, n_bins_w=n_bins_w, pre_bins=pre_bins, teach_end=teach_end, sync=False)
        mx.eval(l4.st, l4_mx, l23_sheet.st, sh_mx)
        l4_rates = np.array(l4_mx, dtype=np.float32)
        sh_flat = np.array(sh_mx, dtype=np.float32).reshape(n_bins_tot, 512)

        l5.conj_tri.alloc_has_unk[:] = l4.alloc_has_unk[:l4.n_post]
        l5.conj_4g.alloc_has_unk[:]  = l4.alloc_has_unk[l4.n_post:]
        recycled_chs = []
        if l4.last_recycled_post: recycled_chs.extend(l5.ch_tri_0 + cid for cid in l4.last_recycled_post)
        if l4.last_recycled_ant:  recycled_chs.extend(l5.ch_4g_0 + cid for cid in l4.last_recycled_ant)

        raw_pre = np.zeros((n_bins_tot, l5.n_pre_5), dtype=np.float32)
        dec1 = np.exp(-np.arange(n_bins_w, dtype=np.float32) * 10.0 / 90.0) * k["dec1_amp"]; dec1[6:] = 0.0
        dec2 = np.exp(-np.arange(n_bins_w, dtype=np.float32) * 10.0 / 120.0) * k["dec2_amp"]; dec2[6:] = 0.0
        for wi in range(W):
            b0 = wi * n_bins_w
            p1_i, p2_i = int(pw1[wi]), int(pw2[wi])
            if 0 <= p1_i < 256: raw_pre[b0:b0 + n_bins_w, p1_i] = dec1
            if 0 <= p2_i < 256: raw_pre[b0:b0 + n_bins_w, 256 + p2_i] = dec2
            if bos_arr[wi] > 0.05: raw_pre[b0:b0 + 6, ch_bos] = bos_arr[wi] * 1.2

        raw_pre[:, l5.ch_tri_0:l5.ch_tri_1] = np.clip(l4_rates[:, :l4.n_post] / 60.0, 0.0, 2.0) * k["tri_amp"]
        raw_pre[:, l5.ch_4g_0:l5.ch_4g_1]   = np.clip(l4_rates[:, l4.n_post:] / 50.0, 0.0, 2.0) * k["g4_amp"]
        raw_pre[:, ch0:ch0 + 256] = np.clip(np.maximum(0.0, sh_flat[:, :256] - 2.0) / 35.0, 0.0, 1.3)
        raw_pre[:, ch0 + 256:ch0 + 512] = np.clip(np.maximum(0.0, sh_flat[:, 256:] - 2.0) / 12.0, 0.0, 1.3)

        delayed_pre = np.empty_like(raw_pre)
        delayed_pre[:2] = l5.delay_tail_5
        delayed_pre[2:] = raw_pre[:-2]
        l5.delay_tail_5 = raw_pre[-2:].copy()

        eta_now = 0.020 * (1.35 - 0.35 * mat_l23)
        packed = l5._pack_sparse_active(
            delayed_pre, W, n_bins_w, pre_start, pre_bins, do_learn=do_learn,
            eta_max=eta_now, eta_min=k["eta_min"], cons_tau_s=k["cons_tau_s"], cons_inc=k["cons_inc"],
            di_fam_gated=True, fam_tau_s=600.0, fam_inc=0.18, unk_rel=0.25, di_4g_scale=0.35,
        )
        bin_cnt, bin_ch, bin_br, bin_val, bin_di_drv, w_cnt, w_ch, w_br, w_val, w_eta, w_mat = packed
        targets = C[word_ids]
        fprm = np.array([
            dt, np.exp(-dt / SYN_PARAMS.tau_AMPA), np.exp(-dt / k["tau_NMDA_ltm"]), np.exp(-dt / SYN_PARAMS.tau_GABA),
            0.0012 * (512.0 / NE_MC) * k["pv_scale"], 0.0080 * (128.0 / NI_MC) * k["pv_scale"],
            k["I_bg_e"], 0.14, k["I_teach"], k["w_max"], k["eta_tri"], k["eta_distal"],
            k["ampa_gain"], k["nmda_gain"], k["ast_beta"], k["ast_th_hz"], dt / 1000.0,
            6.0, 0.02, 0.0, k["eta_exc"], k["exc_max"], k["exc_min"],
            k["us_v_half"], k["us_v_beta"], k["soma_v_half"], k["soma_v_beta"],
            k["g_sd_basal"], k["g_sd_obl"], k["g_sd_api"], k["w_max_obl"], k["w_max_api"],
            k["spk_scale"], k["i_noise_std"], 1.0, k["exc_spk_scale"], k["exc_v_scale"],
            k["w_conj_to_di"], k["w_di_to_basal"], np.exp(-dt / k["tau_GABA_basal"]),
            k["eta_skip2"], k["eta_4g"], k["ampa_weak_boost"], k["ampa_weak_K"], k["alpha_tri_hebb"],
            k["nmda_weak_boost"], k["w_prune"], 0.05,
            k["g_sd_9"], 0.006, 1.15, 0.65,
        ], dtype=np.float32)
        iprm = mx.array(np.array([W, b_steps, n_bins_w, pre_bins, teach_end, int(k["burst_th"]), pre_start, 2, -1], dtype=np.int32))
        w_out_shape = l5.W_5area.shape if do_learn else (1,)
        p9_dummy = mx.zeros((1,), dtype=mx.float32)
        out = _LTM11_SPARSE_KERNEL(
            inputs=[
                l5.lut, iprm, mx.array(fprm), l5.mc_st_5, l5.W_5area, p9_dummy, l5.mc_ibg, l5.di_prm_het, mx.array(targets),
                mx.array(bin_cnt), mx.array(bin_ch.reshape(-1)), mx.array(bin_br.reshape(-1)), mx.array(bin_val.reshape(-1)), mx.array(bin_di_drv),
                mx.array(w_cnt), mx.array(w_ch.reshape(-1)), mx.array(w_br.reshape(-1)), mx.array(w_val.reshape(-1)), mx.array(w_eta.reshape(-1)), mx.array(w_mat.reshape(-1)),
            ],
            grid=(l5.p_ltm * TG_MC, 1, 1), threadgroup=(TG_MC, 1, 1),
            template=[("NE_MC", NE_MC), ("NI_MC", NI_MC), ("NI_DEND", NI_DEND), ("TG_MC", TG_MC),
                      ("P_LTM", l5.p_ltm), ("NPRE", l5.n_pre_5), ("MAX_ACT", MAX_ACT_BIN), ("MAX_ELIG", MAX_ELIG_W), ("LEARN", 1 if do_learn else 0)],
            output_shapes=[l5.mc_st_5.shape, w_out_shape, (1,), (W, l5.n_ltm_e), (W, l5.n_ltm_e), (W, l5.n_ltm_e)],
            output_dtypes=[mx.float32] * 6,
        )
        l5.mc_st_5, W_new, _, pred_spk, teach_spk, _ = out
        if do_learn:
            if recycled_chs:
                m_np = np.ones((1, l5.n_pre_5, 1), dtype=np.float32)
                m_np[0, recycled_chs, 0] = 0.0
                W_new = (W_new.reshape(l5.p_ltm, l5.n_pre_5, NE_MC) * mx.array(m_np)).reshape(-1)
            l5.W_5area = W_new
        mx.eval(l5.mc_st_5, l5.W_5area, pred_spk, teach_spk)
        return np.array(pred_spk, dtype=np.float32), np.array(teach_spk, dtype=np.float32)

    chunk_size = 256
    if args.load_ckpt and os.path.exists(CKPT_PATH):
        print(f"  Reloading trained 80k Minimal Core checkpoint from {CKPT_PATH}...")
        z = np.load(CKPT_PATH)
        l5.W_5area = mx.array(z["W_5area"])
        l5.mc_st_5 = mx.array(z["mc_st_5"])
        l5.fam_f = z["fam_f"].copy(); l5.fam_t = z["fam_t"].copy()
        l5.consol_c = z["consol_c"].copy(); l5.consol_t = z["consol_t"].copy()
        l5.word_clock = int(z["word_clock"])
        l4.spine_src = z["spine_src"].copy(); l4.spine_w = z["spine_w"].copy()
        l4.stab_tr = z["stab_tr"].copy(); l4.alloc_has_unk = z["alloc_has_unk"].copy()
        l4.spine_src_mx = mx.array(l4.spine_src.reshape(-1))
        l4.spine_w_mx = mx.array(l4.spine_w.reshape(-1))
        mx.eval(l5.W_5area, l5.mc_st_5, l4.spine_src_mx, l4.spine_w_mx)
    else:
        print("  Training Minimal HH Core ONCE on Train (80,058 tokens, 492 stories)...")
        t0 = time.perf_counter()
        t_b = t_p = t_f = t_n = 0
        for i in range(0, len(tr_ids), chunk_size):
            ch = tr_ids[i:i + chunk_size]
            _, ts = run_chunk_core(ch, do_learn=True, words_seen=i)
            tg = C[ch] > 0.5
            t_b += int(((ts >= kw["burst_th"]) & tg).sum()); t_p += int(tg.sum())
            t_f += int(((ts >= kw["burst_th"]) & (~tg)).sum()); t_n += int((~tg).sum())
            if (i + len(ch)) % 16384 == 0:
                el = time.perf_counter() - t0
                print(f"    ... {i+len(ch):,}/{len(tr_ids):,} words ({(i+len(ch))/el:.1f} w/s) | L4={l4.n_allocated_post}/{l4.n_allocated_ant} | Ovfl={l5.overflow_bins}/{l5.overflow_elig}")
        t_tr = time.perf_counter() - t0
        print(
            f"  Training done: {len(tr_ids):,} words in {t_tr:.1f}s ({len(tr_ids)/t_tr:.1f} w/s) | "
            f"Burst={100*t_b/max(1,t_p):.2f}%/FP={100*t_f/max(1,t_n):.5f}% | "
            f"L4={l4.n_allocated_post}/{l4.n_allocated_ant} | Ovfl={l5.overflow_bins}/{l5.overflow_elig} maxAct={l5.max_act_seen}"
        )
        os.makedirs("results", exist_ok=True)
        np.savez(
            CKPT_PATH,
            W_5area=np.array(l5.W_5area, dtype=np.float32),
            mc_st_5=np.array(l5.mc_st_5, dtype=np.float32),
            fam_f=l5.fam_f, fam_t=l5.fam_t, consol_c=l5.consol_c, consol_t=l5.consol_t,
            word_clock=np.int32(l5.word_clock),
            spine_src=l4.spine_src, spine_w=l4.spine_w, stab_tr=l4.stab_tr, alloc_has_unk=l4.alloc_has_unk,
        )
        print(f"  Saved checkpoint -> {CKPT_PATH}")

    # Snapshot exact frozen trained mc_st_5 (containing learned i_exc!) & inspect i_exc distribution!
    trained_mc_st = np.array(l5.mc_st_5, dtype=np.float32).copy()
    E_SLEN = 12 + 3 * l5.n_branches
    MC_SLEN = NE_MC * E_SLEN + (NI_MC + NI_DEND) * 4 + 1
    i_exc_vals = np.array([trained_mc_st[g * MC_SLEN + i * E_SLEN + 7] for g in range(l5.p_ltm) for i in range(NE_MC)], dtype=np.float32)
    print(f"\n  Learned i_exc distribution across 4,096 L5 E cells: min={i_exc_vals.min():+.3f}, mean={i_exc_vals.mean():+.3f}, p90={np.percentile(i_exc_vals,90):+.3f}, max={i_exc_vals.max():+.3f} nA")

    # Screen pure biophysical silent-target rescues on Val (10,077 tokens, 7,140 scored, 64 full stories)
    print("\n  --- Fast Inference-Time Biophysical Silent-Target (Z0%) Screening on Fair Val (10k, 64 stories) ---")
    def eval_screen(tag: str, preserve_i_exc: bool = True, i_exc_scale: float = 1.0, i_exc_shift: float = 0.0, kw_ov: dict | None = None, eps_lin: float = 0.015):
        # Restore exact trained mc_st_5 before reset so every screen is 100% order-invariant!
        st_use = trained_mc_st.copy()
        if preserve_i_exc and (i_exc_scale != 1.0 or i_exc_shift != 0.0):
            for g in range(l5.p_ltm):
                mc_off = g * MC_SLEN
                for i in range(NE_MC):
                    o = mc_off + i * E_SLEN + 7
                    st_use[o] = st_use[o] * i_exc_scale + i_exc_shift
        l5.mc_st_5 = mx.array(st_use)
        mx.eval(l5.mc_st_5)
        l4.reset_state(reset_alloc=False)
        l23_sheet.reset_state()
        l5.reset_state(reset_weights=False, preserve_i_exc=preserve_i_exc)

        t_ev = time.perf_counter()
        all_rs = []
        for i in range(0, len(va_ids), chunk_size):
            ps, _ = run_chunk_core(va_ids[i:i + chunk_size], do_learn=False, words_seen=len(tr_ids), kw_ov=kw_ov)
            _, rs = decode_reverse_cosine(ps, C)
            all_rs.append(rs)
        ev_s = time.perf_counter() - t_ev
        rs_all = np.concatenate(all_rs, axis=0)
        probs = rate_scores_to_linear_probs(rs_all, eps=eps_lin)
        res = evaluate_predictions(probs, va_ids, va_sid, vocab, w2i, raw_scores=rs_all)
        b_m2 = paired_story_bootstrap(res, r_m2)
        b_m3 = paired_story_bootstrap(res, r_m3)
        print(
            f"  [{tag:36s}] T1={res['top1']:5.2f}% T5={res['top5']:5.2f}% PPL={res['ppl']:5.2f} (NLL={res['nll']:.4f}) | "
            f"Z0={res['z0_pct']:5.2f}% ActPPL={res['active_ppl']:5.2f} SilNLL={res['silent_nll']:.2f} | "
            f"ΔMKN2={b_m2['delta_nll']:+.4f} {b_m2['ci95_nll']} | ΔMKN3={b_m3['delta_nll']:+.4f} {b_m3['ci95_nll']} | Pron={res['pron_1v1']:4.1f}% ({len(va_ids)/ev_s:.0f}w/s)"
        )
        return dict(tag=tag, metrics=strip_private(res), vs_mkn2=b_m2, vs_mkn3=b_m3), res

    screens = [
        ("S0: Legacy Bug (i_exc WIPED=0)",       False, 1.0, 0.0, None, 0.015),
        ("S1: Bug Fixed (i_exc PRESERVED)",      True,  1.0, 0.0, None, 0.015),
        ("S2: +Subth Lift (Ibg=7.45, OU=0.30)",  True,  1.0, 0.0, dict(I_bg_e=7.45, i_noise_std=0.30), 0.015),
        ("S3: +Spont Cortical (Ibg=7.80,OU=.50)",True,  1.0, 0.0, dict(I_bg_e=7.80, i_noise_std=0.50), 0.015),
        ("S4: +WeakNMDA(2.6)+SoftPV(.78)+OU.35", True,  1.0, 0.0, dict(I_bg_e=7.55, i_noise_std=0.35, pv_scale=0.78, ampa_weak_boost=1.50, nmda_weak_boost=2.60), 0.015),
        ("S5: +i_exc 2.0x + Ibg=7.70 + PV.75",   True,  2.0, 0.0, dict(I_bg_e=7.70, i_noise_std=0.40, pv_scale=0.75, ampa_weak_boost=1.40, nmda_weak_boost=2.40), 0.015),
        ("S6: +i_exc 2.5x + Ibg=7.95 + OU.55",   True,  2.5, 0.0, dict(I_bg_e=7.95, i_noise_std=0.55, pv_scale=0.72, ampa_weak_boost=1.50, nmda_weak_boost=2.50), 0.015),
    ]
    results_list = []
    raw_res_map = {}
    for tag, pi, isc, ish, kov, eps in screens:
        rec, r_full = eval_screen(tag, preserve_i_exc=pi, i_exc_scale=isc, i_exc_shift=ish, kw_ov=kov, eps_lin=eps)
        results_list.append(rec)
        raw_res_map[tag] = r_full

    # Direct paired bootstrap: S1 (i_exc preserved) vs S0 (i_exc wiped)
    b_fix = paired_story_bootstrap(raw_res_map["S1: Bug Fixed (i_exc PRESERVED)"], raw_res_map["S0: Legacy Bug (i_exc WIPED=0)"])
    print(f"\n  Paired Bootstrap (S1 i_exc PRESERVED vs S0 WIPED): ΔNLL={b_fix['delta_nll']:+.4f} CI95={b_fix['ci95_nll']} p_better={b_fix['p_nll_better']:.4f} | ΔT1={b_fix['delta_top1_pp']:+.2f}pp")

    out = dict(
        experiment="Exp26_Minimal_Core_Fair_MKN_Val10k",
        baselines=dict(mkn2=strip_private(r_m2), mkn3=strip_private(r_m3), mkn3_cache=strip_private(r_mc)),
        i_exc_fix_bootstrap=b_fix,
        screens=results_list,
    )
    os.makedirs("results", exist_ok=True)
    with open("results/step2_exp26_minimal_core_val10k.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved results/step2_exp26_minimal_core_val10k.json")


if __name__ == "__main__":
    main()
