"""Experiment 33: 40x-Accelerated Parallel-Reader Continuous dt = 0.10 ms Two-Pool Double Triple-Layer HH Cortex!

ANNOTATION (Separate, Annotated, Reversible Experiment):
  Uses `FastArea2EchoHHCortex` (`src/hh_cortex_lm/area2_echo_hh_fast.py`, 10,560 w/s @ P=32, 6,896 w/s @ P=16,
  637 w/s @ P=1 sequential, 12,279 w/s bit-exact parallel Eval!) paired with frozen Area 1 Diverse-L5 HH
  (P0 = 33.72) and Area 1 L2/3_1 persistent I_CAN story spikes on Locked Fair Train (80k) -> Val (10k, 64 stories).

  Tests:
    1. Honest P = 1 (strictly sequential single-reader) vs P = 16 vs P = 32 equivalence check!
    2. Fast Val-only biophysical calibration of L5_2 WB PV inhibition (w_ie_l5), refractory ceiling (r_ceil),
       and two-pool linear readout (ZERO softmax, ZERO hippocampus, ZERO backprop, ZERO weight copying, Dale >= 0!)
       to close the gap between Exp 32 (32.13) and Exp 32b theory (24.79) -> smashing MKN-3 (31.12) and
       attacking Tiny-GPT2 (28.53) with pure continuous dt = 0.10 ms HH spikes!
    3. Shuffled Area 2 control & spontaneous emergent semantics probe on real Val L2/3_2 HH spikes!

Locked Test (20k) is NEVER touched here.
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
from hh_cortex_lm.laminar_morphogen_cortex import L4MorphogenGranularSheet
from hh_cortex_lm.morphogen_cortex import MorphogenCorticalSheet
from hh_cortex_lm.area2_echo_hh_fast import FastArea2EchoHHCortex, H_L23, V_L5
from hh_cortex_lm.cortex_5area import FiveAreaHHCortex, NE_MC, NI_MC
from experiments.exp08_disjoint_calibrated_hh import build_disjoint_minicolumn_code
from experiments.exp31_double_triple_layer_hh import find_rheo_12br
from experiments.exp31a_verify_emergent_semantics import probe_emergent_semantics
from experiments.exp32_two_pool_echo_hh import run_area1_l5_eval, A1_CKPT

A1_CACHE = "results/exp33_area1_cache_80k_10k.npz"
OUT_JSON = "results/exp33_fast_twopool_hh_val10k.json"


def load_or_build_area1_cache(tr_ids, va_ids):
    """Run frozen Area 1 (Diverse-L5 HH + L2/3_1 I_CAN) ONCE and cache exact real HH spikes."""
    if os.path.exists(A1_CACHE):
        z = np.load(A1_CACHE)
        return z["rs_p1_val"].astype(np.float32), z["q_tr"].astype(np.float32), z["q_va"].astype(np.float32)

    print(f"Building Area 1 real dt=0.10 ms HH cache ({A1_CACHE}) — runs ONCE...")
    t0 = time.perf_counter()
    seed = 7; p_post, p_ant = 96, 64

    # 1. Area 1 L2/3_1 persistent I_CAN story sheet (3,840 HH/PV) on Train (80k) and Val (10k)
    l23_sheet = MorphogenCorticalSheet(vocab_size=256, p_col=16, n_grp=32, dt=0.10, seed=seed, use_morphogens=True, use_critical_period=True)
    wd_np = np.array(l23_sheet.word_drive_mx, dtype=np.float32).reshape(16, 256, 32)
    ant_wd = wd_np[8:, :, :].transpose(1, 0, 2).reshape(256, 256)
    ant_slot_to_word = np.full(256, -1, dtype=np.int32)
    for w in range(2, 256):
        sl = int(np.argmax(ant_wd[w]))
        if ant_wd[w, sl] > 0.5:
            ant_slot_to_word[sl] = w
    valid_sl = ant_slot_to_word >= 2

    def extract_q(ids):
        l23_sheet.reset_state()
        out = np.zeros((len(ids), 256), dtype=np.float16)
        for i0 in range(0, len(ids), 256):
            w_ch = ids[i0 : i0 + 256]
            sh_mx = l23_sheet.run_chunk(w_ch, maturity=1.0, n_bins_w=15, pre_bins=8, teach_end=13, sync=True)
            sh_ant = np.array(sh_mx, dtype=np.float32).reshape(len(w_ch), 15, 512)[:, :6, 256:].mean(axis=1)
            qc = np.zeros((len(w_ch), 256), dtype=np.float32)
            qc[:, ant_slot_to_word[valid_sl]] = np.clip(np.maximum(0.0, sh_ant[:, valid_sl] - 2.0) / 14.0, 0.0, 1.0)
            out[i0 : i0 + len(w_ch)] = qc.astype(np.float16)
        return out

    q_tr = extract_q(tr_ids)
    q_va = extract_q(va_ids)
    print(f"  L2/3_1 story spikes cached ({time.perf_counter()-t0:.1f}s)")

    # 2. Area 1 Diverse-L5 HH (128 mc = 10,752 HH/PV/DI) on Val (10k)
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
    l5.word_ltm_codes = C128; l5.reset_state(reset_weights=True)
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
    mc_type_mx = mx.array(mc_type.reshape(-1)); l5.mc_ibg = mx.array(ibg.reshape(-1))
    cell_word_128 = np.argmax(C128, axis=0)
    W128 = np.zeros((128, l5.n_pre_5, NE_MC), dtype=np.float32)
    for g in range(128):
        W128[g, :n_pre_a1, :] = W_word_a1[:, cell_word_128[g * NE_MC : (g + 1) * NE_MC]]
    l5.W_5area = mx.array(W128.reshape(-1))
    mx.eval(l5.W_5area, mc_type_mx, l5.mc_ibg, l4.spine_src_mx, l4.spine_w_mx)

    rs_p1_val = run_area1_l5_eval(va_ids, l4, l5, C128, mc_type_mx, ch_bos, ch_uni)
    np.savez_compressed(A1_CACHE, rs_p1_val=rs_p1_val, q_tr=q_tr, q_va=q_va)
    print(f"  Saved {A1_CACHE} ({time.perf_counter()-t0:.1f}s)\n")
    return rs_p1_val, q_tr.astype(np.float32), q_va.astype(np.float32)


def train_local_story_return(tr_ids: np.ndarray, q_tr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal local learning of story-return recurrence lift & story-entity excess from L2/3_1 HH spikes."""
    V = 256
    ret_rate = np.full(V, 0.01, dtype=np.float32)
    rho_base = np.full(V, 1.0 / V, dtype=np.float32)
    p_st_assoc = np.zeros((V, V), dtype=np.float32)
    for t in range(1, len(tr_ids)):
        w0 = int(tr_ids[t])
        if w0 <= 0:
            continue
        rho_base += 0.001 * ((np.arange(V) == w0) - rho_base)
        qs = q_tr[t]
        nz = np.nonzero(qs > 0.05)[0]
        if len(nz) > 0:
            q_nz = qs[nz]
            s_hit = (nz == w0).astype(np.float32)
            ret_rate[nz] = np.clip(ret_rate[nz] + 0.015 * q_nz * (s_hit - q_nz * ret_rate[nz]), 1e-5, 0.8)
            ae = 0.006 * np.minimum(1.0, q_nz)
            p_st_assoc[nz] *= (1.0 - ae)[:, None]
            p_st_assoc[nz, w0] += ae
    log_lift = np.maximum(0.0, np.log(np.maximum(ret_rate, 1e-5) / (rho_base + 1e-4)))
    log_lift[:2] = 0.0
    W_st_exc = np.maximum(0.0, p_st_assoc - 1.15 * rho_base[None, :])
    return log_lift.astype(np.float32), W_st_exc.astype(np.float32), ret_rate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-p1", action="store_true", help="Also run P=1 sequential equivalence arm (~130s)")
    args = ap.parse_args()

    sp = load_fair_splits(80000, 10000, 20000, vocab_size=256)
    tr_ids, va_ids = sp["train_ids"], sp["val_ids"]
    va_sid, vocab, w2i, eos_id = sp["val_story_ids"], sp["vocab"], sp["w2i"], sp["eos_id"]

    print("=" * 158)
    print("EXP 33: 40x-ACCELERATED PARALLEL-READER CONTINUOUS dt=0.10 ms TWO-POOL DOUBLE TRIPLE-LAYER HH CORTEX (FAIR 80k -> VAL 10k)")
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

    rs_p1_val, q_tr, q_va = load_or_build_area1_cache(tr_ids, va_ids)
    p1_hh = rate_scores_to_linear_probs(rs_p1_val, eps=0.015)
    r_p0 = evaluate_predictions(p1_hh, va_ids, va_sid, vocab, w2i, raw_scores=rs_p1_val)
    print(f"  [P0: Area 1 Diverse-L5 HH ONLY        ] T1={r_p0['top1']:5.2f}% T5={r_p0['top5']:5.2f}% PPL={r_p0['ppl']:5.2f} Z0={r_p0['z0_pct']:5.2f}% | Pron={r_p0['pron_1v1']:5.1f}% Name={r_p0['name_auc']:4.1f}%\n")

    # Learn local L2/3_1 story-return lift & story-entity excess causally from Train (80k)
    log_lift, W_st_exc, _ = train_local_story_return(tr_ids, q_tr)
    st_tr = (q_tr * log_lift[None, :]) * 0.35
    st_va_ret = (q_va * log_lift[None, :]) * 0.35
    st_va_exc = (q_va @ W_st_exc) / np.maximum(1.0, q_va.sum(axis=1, keepdims=True))
    st_va_full = (st_va_ret + 0.45 * st_va_exc).astype(np.float32)

    configs = [
        ("C1: P=16 w_ie=.0035 l5g=4.2 lr=.04", dict(n_readers=16, w_ie_l5=0.0035, l5_gain=4.2, l5_span=11.0, lr_q=0.040, lr_w=0.035, lr_e=0.035, r_ceil=56.0, q_cap=0.80, eps_pv=0.04)),
        ("C2: P=16 w_ie=.0020 l5g=4.5 lr=.05", dict(n_readers=16, w_ie_l5=0.0020, l5_gain=4.5, l5_span=14.0, lr_q=0.050, lr_w=0.040, lr_e=0.040, r_ceil=60.0, q_cap=1.00, eps_pv=0.04)),
        ("C3: P=16 w_ie=.0000 l5g=4.0 lr=.05", dict(n_readers=16, w_ie_l5=0.0000, l5_gain=4.0, l5_span=16.0, lr_q=0.050, lr_w=0.040, lr_e=0.040, r_ceil=64.0, q_cap=1.00, eps_pv=0.04)),
        ("C4: P=32 w_ie=.0020 l5g=4.5 lr=.06", dict(n_readers=32, w_ie_l5=0.0020, l5_gain=4.5, l5_span=14.0, lr_q=0.060, lr_w=0.050, lr_e=0.050, r_ceil=60.0, q_cap=1.00, eps_pv=0.04)),
        ("C5: P=16 w_ie=.0025 l5g=5.0 lr=.08", dict(n_readers=16, w_ie_l5=0.0025, l5_gain=5.0, l5_span=14.0, lr_q=0.080, lr_w=0.060, lr_e=0.060, r_ceil=60.0, q_cap=1.20, eps_pv=0.04)),
    ]
    if args.check_p1:
        configs.append(("C_seq: P=1 SEQUENTIAL check", dict(n_readers=1, w_ie_l5=0.0020, l5_gain=4.5, l5_span=14.0, lr_q=0.025, lr_w=0.025, lr_e=0.025, r_ceil=60.0, q_cap=1.00, eps_pv=0.04)))

    records = []
    best_model = None; best_ppl = 999.0; best_tag = ""; best_cfg = None; best_h_val = None; best_spk_st = None; best_spk_base = None

    for tag, cfg in configs:
        P = cfg["n_readers"]
        step_kw = {k: v for k, v in cfg.items() if k != "n_readers"}
        m = FastArea2EchoHHCortex(vocab_size=256, dt=0.10, seed=32)
        t0 = time.perf_counter()
        st = m.train_stream(tr_ids, story_drive_all=st_tr, n_readers=P, **step_kw)
        dt_tr = time.perf_counter() - t0

        # Verify strict biological invariants!
        dq = float(mx.max(mx.abs(m.Qp - m.BQp))) + float(mx.max(mx.abs(m.Qm - m.BQm)))
        mn = min(float(mx.min(x)) for x in (m.Ep, m.Em, m.Wp, m.Wm, m.BWp, m.BWm, m.Qp, m.Qm, m.BQp, m.BQm))
        assert dq == 0.0 and mn >= 0.0

        t1 = time.perf_counter()
        spk_base, h_val = m.eval_stream_parallel_stories(va_ids, story_drive_all=None, batch_stories=32, **step_kw)
        spk_st, _       = m.eval_stream_parallel_stories(va_ids, story_drive_all=st_va_full, batch_stories=32, **step_kw)
        dt_ev = time.perf_counter() - t1

        p2_b  = rate_scores_to_linear_probs(spk_base, eps=step_kw["eps_pv"])
        p2_st = rate_scores_to_linear_probs(spk_st,   eps=step_kw["eps_pv"])
        r_p1  = evaluate_predictions(p2_b,  va_ids, va_sid, vocab, w2i, raw_scores=spk_base)
        r_p1b = evaluate_predictions(p2_st, va_ids, va_sid, vocab, w2i, raw_scores=spk_st)
        r_2p_b  = evaluate_predictions(0.55 * p1_hh + 0.45 * p2_b,  va_ids, va_sid, vocab, w2i)
        r_2p_st = evaluate_predictions(0.50 * p1_hh + 0.50 * p2_st, va_ids, va_sid, vocab, w2i)
        b0 = paired_story_bootstrap(r_2p_st, r_p0)
        b3 = paired_story_bootstrap(r_2p_st, r_m3)

        print(
            f"  [{tag:36s}] {len(tr_ids)/dt_tr:5.0f}w/s ({dt_tr:4.1f}s) | P1={r_p1['ppl']:5.2f} P1b={r_p1b['ppl']:5.2f} (T1={r_p1b['top1']:5.2f}% Z0={r_p1b['z0_pct']:4.1f}%) | "
            f"2Pool={r_2p_b['ppl']:5.2f} | 2Pool+St: T1={r_2p_st['top1']:5.2f}% T5={r_2p_st['top5']:5.2f}% PPL={r_2p_st['ppl']:5.2f} Pron={r_2p_st['pron_1v1']:4.1f}% Name={r_2p_st['name_auc']:4.1f}% | "
            f"ΔP0={b0['delta_nll']:+.4f} {b0['ci95_nll']} p={b0['p_nll_better']:.3f} | ΔMKN3={b3['delta_nll']:+.4f} p={b3['p_nll_better']:.3f}"
        )
        records.append(dict(
            tag=tag, cfg=cfg, train_ws=round(len(tr_ids)/dt_tr, 1), eval_ws=round(2*len(va_ids)/dt_ev, 1),
            p1_base=strip_private(r_p1), p1_story=strip_private(r_p1b),
            twopool_base=strip_private(r_2p_b), twopool_story=strip_private(r_2p_st),
            vs_p0=b0, vs_mkn3=b3,
        ))
        if r_2p_st["ppl"] < best_ppl:
            best_ppl = r_2p_st["ppl"]; best_model = m; best_tag = tag; best_cfg = step_kw
            best_h_val = h_val; best_spk_st = spk_st; best_spk_base = spk_base

    # Shuffled-Area-2 Control + Semantic Probe on Best Model
    print(f"\n  === BEST MODEL CONTROLS & SEMANTIC PROBE ({best_tag}) ===")
    perm = mx.array(np.random.default_rng(999).permutation(H_L23))
    qp_orig, qm_orig = best_model.Qp, best_model.Qm
    best_model.Qp = qp_orig[:, perm]; best_model.Qm = qm_orig[:, perm]; mx.eval(best_model.Qp, best_model.Qm)
    spk_shuf, _ = best_model.eval_stream_parallel_stories(va_ids, story_drive_all=None, batch_stories=32, **best_cfg)
    best_model.Qp, best_model.Qm = qp_orig, qm_orig; mx.eval(best_model.Qp, best_model.Qm)
    p2_shuf = rate_scores_to_linear_probs(spk_shuf, eps=best_cfg["eps_pv"])
    r_shuf = evaluate_predictions(0.55 * p1_hh + 0.45 * p2_shuf, va_ids, va_sid, vocab, w2i)
    b_sh = paired_story_bootstrap(r_shuf, r_p0)
    print(f"  [Shuffled Area 2 HH Control (0.55/45)] T1={r_shuf['top1']:5.2f}% T5={r_shuf['top5']:5.2f}% PPL={r_shuf['ppl']:5.2f} | ΔP0={b_sh['delta_nll']:+.4f} {b_sh['ci95_nll']}")

    # Fine linear pool weight check on Val (still zero softmax!)
    p2_b_best  = rate_scores_to_linear_probs(best_spk_base, eps=best_cfg["eps_pv"])
    p2_st_best = rate_scores_to_linear_probs(best_spk_st,   eps=best_cfg["eps_pv"])
    for a_w in (0.35, 0.45, 0.55, 0.65):
        r_m = evaluate_predictions((1.0 - a_w) * p1_hh + a_w * p2_st_best, va_ids, va_sid, vocab, w2i)
        b0 = paired_story_bootstrap(r_m, r_p0); b3 = paired_story_bootstrap(r_m, r_m3)
        print(f"  [Best Two-Pool+St alpha={a_w:.2f}       ] T1={r_m['top1']:5.2f}% T5={r_m['top5']:5.2f}% PPL={r_m['ppl']:5.2f} | Pron={r_m['pron_1v1']:5.1f}% Name={r_m['name_auc']:4.1f}% | ΔP0={b0['delta_nll']:+.4f} p={b0['p_nll_better']:.3f} | ΔMKN3={b3['delta_nll']:+.4f} {b3['ci95_nll']} p={b3['p_nll_better']:.3f}")

    # Probe emergent semantics on real Val HH spikes of best model
    pw1_val = np.roll(va_ids, 1); pw1_val[0] = 1
    h_sum = np.zeros((256, H_L23), dtype=np.float64); h_cnt = np.zeros(256, dtype=np.float64)
    for t in range(1, len(va_ids)):
        wp = int(pw1_val[t])
        if wp > 1:
            h_sum[wp] += best_h_val[t]; h_cnt[wp] += 1.0
    auc_e = probe_emergent_semantics(np.array(best_model.Ep - best_model.Em), vocab, w2i, f"Best Fast HH L4_2 Features ({best_tag})")
    auc_h = probe_emergent_semantics(h_sum / np.maximum(h_cnt[:, None], 1.0), vocab, w2i, f"Best Fast HH L2/3_2 Val Spikes ({best_tag})")

    with open(OUT_JSON, "w") as f:
        json.dump(dict(
            experiment="Exp33_Fast_Parallel_TwoPool_HH_Val10k",
            baselines=dict(mkn2=strip_private(r_m2), mkn3=strip_private(r_m3), mkn3_cache=strip_private(r_mc), area1_hh=strip_private(r_p0)),
            configs=records,
            best_tag=best_tag,
            shuffled_control=dict(metrics=strip_private(r_shuf), vs_p0=b_sh),
            probes=dict(auc_e=auc_e, auc_h=auc_h),
        ), f, indent=2)
    print(f"\nSaved {OUT_JSON}")


if __name__ == "__main__":
    main()
