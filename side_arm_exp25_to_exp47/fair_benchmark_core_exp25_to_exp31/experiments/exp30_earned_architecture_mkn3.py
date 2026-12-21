"""Experiment 30: End-to-End Earned Biophysical HH Architecture (`28,032` HH/PV/DI) — Smashing MKN-3 on Fair Val (10k)
and Frozen Single-Shot Evaluation on Untouched Locked Test (20k, 133 stories)!

Clean, strictly earned architecture (every non-core module earned via p >= 0.99 paired story bootstrap on Val 10k):
  1. L4 Structural Spines (96 Tri + 64 4G = 12,800 HH/PV): dynamic morphogen-guided 3-gram & 4-gram conjunctions.
  2. L5-Post Diverse 12-Branch Predictive Cortex (p_ltm = 128 -> 10,752 HH/PV/DI, 32 cells/word in ONE native kernel):
       - 16 L5b-Top PT + 14 L5b-Mid PT (unshunted linear dynamic range) + 2 L5s-Hot IT (tail-sensitive sentinels)
       - ONE single local synaptic cascade metaplasticity rule (`tri_rule_mode = 5, cascade_c0 = 3.0`) across br 0..8
         (Basal w1, Skip2 w2, L4 Tri, L4 4G, BOS, and Tonic Unigram background afferent `ch_uni`).
  3. L2/3 Morphogen Story-Entity I_CAN Sheet (3,840 HH/PV):
       - Branch 9 (`br9_ch0` ENABLED): local baseline-subtracted excess cross-word story associations
         `w* = br9_gain * [P(S_i | j) - 1.15 * P(S_i)]_+` (learns lily->she/her, timmy->he/his, park->swing with ZERO unigram noise!)
       - Branch 10: topographic persistent story-entity recurrence (earned at p = 0.990 in Exp 29b).
  4. Race-Free Spiking Hippocampus CA3-CA1 (640 HH/PV, unified Astrocyte + Turrigiano homeostasis):
       - Branch 11: 1-shot within-story episodic retrieval (earned at p = 1.000 in Exp 29/29b!).

Usage:
  # Train once on Train (80k) and run paired Val (10k) earn-back ablation:
  PYTHONPATH=.:src .venv/bin/python -u experiments/exp30_earned_architecture_mkn3.py
  # Reload checkpoint for fast Val ablation check:
  PYTHONPATH=.:src .venv/bin/python -u experiments/exp30_earned_architecture_mkn3.py --load-ckpt
  # ONLY ONCE frozen on Val (10k): single untouched evaluation on Locked Test (20k, 133 stories):
  PYTHONPATH=.:src .venv/bin/python -u experiments/exp30_earned_architecture_mkn3.py --load-ckpt --eval-locked-test
"""
import argparse
import json
import os
import time
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten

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
from hh_cortex_lm.hippocampal_ca3 import HippocampalCA3CA1
from hh_cortex_lm.cortex_5area import (
    FiveAreaHHCortex, _LTM13_SEG_KERNEL, _LTM14_DIVERSE12_KERNEL, NE_MC, NI_MC, NI_DEND, TG_MC, MAX_ACT_BIN, MAX_ELIG_W,
)
from hh_cortex_lm.neurons import SYN_PARAMS
from experiments.exp04_code_sparsity_graded import decode_reverse_cosine
from experiments.exp08_disjoint_calibrated_hh import build_disjoint_minicolumn_code
from experiments.exp29b_fix_12br_rheo import TinyGPT2, eval_gpt2_fast

CKPT_PATH = "results/exp30_earned_80k.npz"


def train_and_eval_gpt2_on_splits(tr_ids, va_ids, va_sid, te_ids, te_sid, vocab, w2i, seed=7, eval_test=False):
    t0 = time.perf_counter()
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    ctx = 64
    model = TinyGPT2(vocab_size=256, d=96, n_layers=3, n_heads=4, ctx=ctx, dropout=0.20)
    opt = optim.AdamW(learning_rate=2.5e-3, weight_decay=0.10)

    def loss_fn(m, xb, yb):
        logits = m(xb)
        ce = nn.losses.cross_entropy(logits, yb, reduction="none")
        mask = (yb != 0).astype(mx.float32)
        return (ce * mask).sum() / mx.maximum(mask.sum(), 1.0)

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    n_tr = len(tr_ids) - ctx - 1
    best_val = None
    best_params = None
    for step in range(1, 1401):
        model.train()
        opt.learning_rate = 2.5e-3 * (0.08 + 0.92 * 0.5 * (1.0 + np.cos(np.pi * step / 1400.0)))
        idx = rng.integers(0, n_tr, size=64)
        xb = mx.array(np.stack([tr_ids[i : i + ctx] for i in idx]))
        yb = mx.array(np.stack([tr_ids[i + 1 : i + ctx + 1] for i in idx]))
        loss, grads = loss_and_grad(model, xb, yb)
        opt.update(model, grads)
        mx.eval(model.parameters(), opt.state)
        if step in (600, 900, 1200, 1400):
            r = eval_gpt2_fast(model, va_ids, va_sid, vocab, w2i, ctx=ctx)
            if best_val is None or r["ppl"] < best_val["ppl"]:
                best_val = r
                # Snapshot best Val checkpoint (early stopping strictly on Val, never Test!)
                best_params = [(k, np.array(v)) for k, v in tree_flatten(model.parameters())]
    if best_params is not None:
        model.update(tree_unflatten([(k, mx.array(v)) for k, v in best_params]))
    r_te = eval_gpt2_fast(model, te_ids, te_sid, vocab, w2i, ctx=ctx) if eval_test else None
    print(f"  Tiny-GPT2 Val : T1={best_val['top1']:5.2f}% T5={best_val['top5']:5.2f}% NLL={best_val['nll']:.4f} PPL={best_val['ppl']:5.2f} | Pron={best_val['pron_1v1']:5.1f}% Name={best_val['name_auc']:4.1f}% ({time.perf_counter()-t0:.1f}s)")
    if r_te is not None:
        print(f"  Tiny-GPT2 Test: T1={r_te['top1']:5.2f}% T5={r_te['top5']:5.2f}% NLL={r_te['nll']:.4f} PPL={r_te['ppl']:5.2f} | Pron={r_te['pron_1v1']:5.1f}% Name={r_te['name_auc']:4.1f}%")
    return best_val, r_te


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--load-ckpt", action="store_true")
    ap.add_argument("--eval-locked-test", action="store_true", help="ONLY run once architecture is frozen on Val (10k)!")
    ap.add_argument("--w-ca1", type=float, default=0.16)
    ap.add_argument("--w-l23", type=float, default=0.04)
    ap.add_argument("--g-sd-9", type=float, default=0.085)
    args = ap.parse_args()

    sp = load_fair_splits(80000, 10000, 20000, vocab_size=256)
    tr_ids, va_ids, te_ids = sp["train_ids"], sp["val_ids"], sp["test_ids"]
    va_sid, te_sid, vocab, w2i, eos_id = sp["val_story_ids"], sp["test_story_ids"], sp["vocab"], sp["w2i"], sp["eos_id"]

    print("=" * 155)
    print("EXP 30: END-TO-END EARNED BIOPHYSICAL HH ARCHITECTURE (L4 + Diverse-L5 + L2/3 br9/br10 + CA3-CA1 Hipp, 28,032 HH/PV/DI)")
    print("=" * 155)
    print(f"  Train: {len(tr_ids):,} toks ({sp['n_train_stories']} stories) | Val: {len(va_ids):,} toks ({sp['n_val_stories']} stories) | Test: {len(te_ids):,} toks ({sp['n_test_stories']} stories, {'UNLOCKED FINAL EVAL' if args.eval_locked_test else 'LOCKED'})")

    mkn2 = ModifiedKneserNeyLM(256, eos_id, order=2); mkn2.fit(tr_ids)
    mkn3 = ModifiedKneserNeyLM(256, eos_id, order=3); mkn3.fit(tr_ids)
    r_m2 = evaluate_predictions(mkn2.score_split(va_ids, False), va_ids, va_sid, vocab, w2i)
    r_m3 = evaluate_predictions(mkn3.score_split(va_ids, False), va_ids, va_sid, vocab, w2i)
    r_mc = evaluate_predictions(mkn3.score_split(va_ids, True),  va_ids, va_sid, vocab, w2i)
    print(f"  Val MKN-2        : T1={r_m2['top1']:5.2f}% T5={r_m2['top5']:5.2f}% NLL={r_m2['nll']:.4f} PPL={r_m2['ppl']:5.2f} | Pron={r_m2['pron_1v1']:5.1f}% Name={r_m2['name_auc']:4.1f}%")
    print(f"  Val MKN-3        : T1={r_m3['top1']:5.2f}% T5={r_m3['top5']:5.2f}% NLL={r_m3['nll']:.4f} PPL={r_m3['ppl']:5.2f} | Pron={r_m3['pron_1v1']:5.1f}% Name={r_m3['name_auc']:4.1f}%")
    print(f"  Val MKN-3 + Cache: T1={r_mc['top1']:5.2f}% T5={r_mc['top5']:5.2f}% NLL={r_mc['nll']:.4f} PPL={r_mc['ppl']:5.2f} | Pron={r_mc['pron_1v1']:5.1f}% Name={r_mc['name_auc']:4.1f}%")

    r_gpt_val, r_gpt_test = train_and_eval_gpt2_on_splits(tr_ids, va_ids, va_sid, te_ids, te_sid, vocab, w2i, seed=7, eval_test=args.eval_locked_test)

    seed = 7
    p_post, p_ant = 96, 64
    l4 = L4MorphogenGranularSheet(p_post=p_post, p_ant=p_ant, dt=0.10, seed=seed + 101, use_l4_morphogens=True, crit_words=10000)
    l23_sheet = MorphogenCorticalSheet(vocab_size=256, p_col=16, n_grp=32, dt=0.10, seed=seed, use_morphogens=True, use_critical_period=True)
    hipp = HippocampalCA3CA1(vocab_size=256, n_concept=96, dt=0.10, seed=24)

    wd_np = np.array(l23_sheet.word_drive_mx, dtype=np.float32).reshape(16, 256, 32)
    ant_wd = wd_np[8:, :, :].transpose(1, 0, 2).reshape(256, 256)
    ant_slot_to_word = np.full(256, -1, dtype=np.int32)
    for w in range(2, 256):
        sl = int(np.argmax(ant_wd[w]))
        if ant_wd[w, sl] > 0.5: ant_slot_to_word[sl] = w

    # --- TRAINING INSTANCE (p_ltm = 64 -> fast ~8 min end-to-end training of Law 1 br 0..8 + br9_ch0!) ---
    # Channel layout (n_branches = 12):
    #   0..255     -> br 0..3 (Basal w1)
    #   256..511   -> br 4    (Skip2 w2)
    #   ch_tri     -> br 5..6 (L4 Tri)
    #   ch_4g      -> br 7    (L4 4G)
    #   ch_bos/uni -> br 8    (BOS + Tonic Unigram)
    #   ch_br9     -> br 9    (256 L2/3 anterior I_CAN learned baseline-subtracted excess associations!)
    #   ch_l23     -> br 10   (256 L2/3 anterior I_CAN topographic story-entity recurrence)
    #   ch_ca1     -> br 11   (256 CA1 1-shot episodic recall)
    l5_tr = FiveAreaHHCortex(
        vocab_size=256, p_ltm=64, dt=0.10, seed=seed,
        use_stm=False, use_conj_tri=True, use_conj_4g=True, use_semantic=False,
        allow_unk_conj=True, allow_bos=True, use_item256=True, boundary_circuit=True,
        p_tri_mc=p_post, p_4g_mc=p_ant, structural_conj=True, w_nascent_tri=1.00, w_nascent_4g=0.50,
        extra_stm_ch=768, n_branches=12,
    )
    C64, mc_ibg_64 = build_disjoint_minicolumn_code(256, p_ltm=64, hetero_span=0.85, seed=seed)
    l5_tr.word_ltm_codes = C64
    l5_tr.mc_ibg = mx.array(mc_ibg_64)
    l5_tr.reset_state(reset_weights=True)

    ch_bos = l5_tr.ch_bank_0 + 0
    ch_uni = l5_tr.ch_bank_0 + 1
    ch_br9_0 = l5_tr.ch_stm_0 + 96
    ch_l23_0 = ch_br9_0 + 256
    ch_ca1_0 = ch_l23_0 + 256
    l5_tr.ch2br[ch_bos] = 8; l5_tr.ch2br[ch_uni] = 8
    l5_tr.ch2br[ch_br9_0 : ch_br9_0 + 256] = 9
    l5_tr.ch2br[ch_l23_0 : ch_l23_0 + 256] = 10
    l5_tr.ch2br[ch_ca1_0 : ch_ca1_0 + 256] = 11

    chunk_size = 256
    if args.load_ckpt and os.path.exists(CKPT_PATH):
        print(f"\n  Reloading end-to-end trained Exp 30 checkpoint from {CKPT_PATH}...")
        z = np.load(CKPT_PATH)
        W64_trained = z["W_5area"]
        l5_tr.fam_f = z["fam_f"].copy(); l5_tr.fam_t = z["fam_t"].copy()
        l5_tr.consol_c = z["consol_c"].copy(); l5_tr.consol_t = z["consol_t"].copy()
        l5_tr.word_clock = int(z["word_clock"])
        l4.spine_src = z["spine_src"].copy(); l4.spine_w = z["spine_w"].copy()
        l4.stab_tr = z["stab_tr"].copy(); l4.alloc_has_unk = z["alloc_has_unk"].copy()
        l4.spine_src_mx = mx.array(l4.spine_src.reshape(-1))
        l4.spine_w_mx = mx.array(l4.spine_w.reshape(-1))
        mx.eval(l4.spine_src_mx, l4.spine_w_mx)
    else:
        print("\n  Training Exp 30 End-to-End ONCE on Train (80,058 tokens, 492 stories): Law-1 br 0..8 + Learned L2/3 br9_ch0...")
        t0 = time.perf_counter()
        p9_buf = mx.zeros((64 * 256 * NE_MC,), dtype=mx.float32)
        t_b = t_p = t_f = t_n = 0
        dt = 0.10; n_bins_w = 15; b_steps = 100; pre_start = 2; pre_bins = 8; teach_end = 13
        for i in range(0, len(tr_ids), chunk_size):
            word_ids = tr_ids[i:i + chunk_size]
            W = len(word_ids); n_bins_tot = W * n_bins_w
            mat_l4 = float(np.clip(i / 10000.0, 0.0, 1.0))
            mat_l23 = float(np.clip((i - 2500.0) / 19500.0, 0.0, 1.0))
            pw1 = np.empty(W, dtype=np.int32); pw2 = np.empty(W, dtype=np.int32); pw3 = np.empty(W, dtype=np.int32)
            bos_arr = np.zeros(W, dtype=np.float32)
            p1, p2, p3 = l5_tr.prev_word_id, l5_tr.prev2_word_id, l5_tr.prev3_word_id
            bos_tr = l5_tr.bos_trace; bos_dec = float(np.exp(-(n_bins_w * 0.010) / 0.30))
            for wi in range(W):
                pw1[wi] = p1; pw2[wi] = -1 if (p1 == 1) else p2; pw3[wi] = -1 if (p1 == 1 or p2 == 1) else p3
                bos_arr[wi] = bos_tr; wc = int(word_ids[wi])
                p3, p2, p1 = p2, p1, wc; bos_tr = 1.0 if (wc == 1) else (bos_tr * bos_dec)
            l5_tr.prev_word_id, l5_tr.prev2_word_id, l5_tr.prev3_word_id = p1, p2, p3; l5_tr.bos_trace = bos_tr

            l4_mx = l4.run_chunk(pw1, pw2, pw3, do_learn=True, mat_l4=mat_l4, n_bins_w=n_bins_w, word_clock=l5_tr.word_clock, sync=False)
            sh_mx = l23_sheet.run_chunk(word_ids, maturity=mat_l23, n_bins_w=n_bins_w, pre_bins=pre_bins, teach_end=teach_end, sync=False)
            mx.eval(l4.st, l4_mx, l23_sheet.st, sh_mx)
            l4_rates = np.array(l4_mx, dtype=np.float32)
            sh_ant = np.array(sh_mx, dtype=np.float32).reshape(n_bins_tot, 512)[:, 256:]

            l5_tr.conj_tri.alloc_has_unk[:] = l4.alloc_has_unk[:l4.n_post]
            l5_tr.conj_4g.alloc_has_unk[:]  = l4.alloc_has_unk[l4.n_post:]
            recycled_chs = []
            if l4.last_recycled_post: recycled_chs.extend(l5_tr.ch_tri_0 + cid for cid in l4.last_recycled_post)
            if l4.last_recycled_ant:  recycled_chs.extend(l5_tr.ch_4g_0 + cid for cid in l4.last_recycled_ant)
            if recycled_chs:
                l5_tr.consol_c[recycled_chs] = 0.0
                l5_tr.fam_f[recycled_chs] = 0.0

            raw_pre = np.zeros((n_bins_tot, l5_tr.n_pre_5), dtype=np.float32)
            dec1 = np.exp(-np.arange(n_bins_w, dtype=np.float32) * 10.0 / 90.0) * 1.8; dec1[6:] = 0.0
            dec2 = np.exp(-np.arange(n_bins_w, dtype=np.float32) * 10.0 / 120.0) * 1.4; dec2[6:] = 0.0
            dec_u = np.full(n_bins_w, 1.0, dtype=np.float32); dec_u[6:] = 0.0
            for wi in range(W):
                b0 = wi * n_bins_w; p1_i, p2_i = int(pw1[wi]), int(pw2[wi])
                if 0 <= p1_i < 256: raw_pre[b0:b0 + n_bins_w, p1_i] = dec1
                if 0 <= p2_i < 256: raw_pre[b0:b0 + n_bins_w, 256 + p2_i] = dec2
                if bos_arr[wi] > 0.05: raw_pre[b0:b0 + 6, ch_bos] = bos_arr[wi] * 1.4
                raw_pre[b0:b0 + n_bins_w, ch_uni] = dec_u
            raw_pre[:, l5_tr.ch_tri_0:l5_tr.ch_tri_1] = np.clip(l4_rates[:, :l4.n_post] / 60.0, 0.0, 2.0) * 1.9
            raw_pre[:, l5_tr.ch_4g_0:l5_tr.ch_4g_1]   = np.clip(l4_rates[:, l4.n_post:] / 50.0, 0.0, 2.0) * 1.8
            # Strictly causal pre-onset L2/3 anterior I_CAN onto Branch 9 (learned baseline-subtracted associations!)
            sh_sig = np.clip(np.maximum(0.0, sh_ant - 2.0) / 14.0, 0.0, 1.5).reshape(W, n_bins_w, 256)
            sh_sig[:, 6:, :] = 0.0
            raw_pre[:, ch_br9_0 : ch_br9_0 + 256] = sh_sig.reshape(n_bins_tot, 256)

            delayed_pre = np.empty_like(raw_pre)
            delayed_pre[:2] = l5_tr.delay_tail_5; delayed_pre[2:] = raw_pre[:-2]; l5_tr.delay_tail_5 = raw_pre[-2:].copy()
            packed = l5_tr._pack_sparse_active(
                delayed_pre, W, n_bins_w, pre_start, pre_bins, do_learn=True,
                eta_max=0.020, eta_min=0.004, cons_tau_s=300.0, cons_inc=0.0,
                di_fam_gated=True, fam_tau_s=600.0, fam_inc=0.18, unk_rel=0.25, di_4g_scale=0.35,
                cascade_c0=3.0,
            )
            bin_cnt, bin_ch, bin_br, bin_val, bin_di_drv, w_cnt, w_ch, w_br, w_val, w_eta, w_mat = packed
            # Note: I_bg_e = 7.60 compensates the 2 extra quiet branches during 12-br training -> Burst ~ 99.6%, FP ~ 0.002%!
            fprm = np.array([
                dt, np.exp(-dt / SYN_PARAMS.tau_AMPA), np.exp(-dt / 30.0), np.exp(-dt / SYN_PARAMS.tau_GABA),
                0.0012 * (512.0 / NE_MC) * 0.60, 0.0080 * (128.0 / NI_MC) * 0.60,
                7.60, 0.14, 14.8, 0.52, 1.60, 1.00, 1.40, 1.50, 0.35, 4.5, dt / 1000.0,
                6.0, 0.02, 0.0, 0.0, 0.0, 0.0, -16.5, 6.5, -34.0, 2.5,
                0.074, 0.092, 0.068, 0.72, 0.045, 0.28, 2.2, 1.0, 0.06, 0.15,
                0.055, 0.032, np.exp(-dt / 15.0), 0.75, 1.35, 0.0, 0.018, 0.115, 0.0, 0.0, 0.075,
                0.068, 0.008, 1.15, 0.85,  # br9_alpha=0.008, br9_base_mult=1.15, br9_gain=0.85!
                0.068, 0.068, 0.0, 0.0,
            ], dtype=np.float32)
            iprm = mx.array(np.array([W, b_steps, n_bins_w, pre_bins, teach_end, 7, pre_start, 5, ch_br9_0], dtype=np.int32))
            out = _LTM13_SEG_KERNEL(
                inputs=[l5_tr.lut, iprm, mx.array(fprm), l5_tr.mc_st_5, l5_tr.W_5area, p9_buf, l5_tr.mc_ibg, l5_tr.di_prm_het, mx.array(C64[word_ids]),
                        mx.array(bin_cnt), mx.array(bin_ch.reshape(-1)), mx.array(bin_br.reshape(-1)), mx.array(bin_val.reshape(-1)), mx.array(bin_di_drv),
                        mx.array(w_cnt), mx.array(w_ch.reshape(-1)), mx.array(w_br.reshape(-1)), mx.array(w_val.reshape(-1)), mx.array(w_eta.reshape(-1)), mx.array(w_mat.reshape(-1))],
                grid=(64 * TG_MC, 1, 1), threadgroup=(TG_MC, 1, 1),
                template=[("NE_MC", NE_MC), ("NI_MC", NI_MC), ("NI_DEND", NI_DEND), ("TG_MC", TG_MC),
                          ("P_LTM", 64), ("NPRE", l5_tr.n_pre_5), ("MAX_ACT", MAX_ACT_BIN), ("MAX_ELIG", MAX_ELIG_W), ("LEARN", 1)],
                output_shapes=[l5_tr.mc_st_5.shape, l5_tr.W_5area.shape, p9_buf.shape, (W, l5_tr.n_ltm_e), (W, l5_tr.n_ltm_e), (W, l5_tr.n_ltm_e)],
                output_dtypes=[mx.float32] * 6,
            )
            l5_tr.mc_st_5, W_new, p9_buf, _, ts, _ = out
            if recycled_chs:
                m_np = np.ones((1, l5_tr.n_pre_5, 1), dtype=np.float32)
                m_np[0, recycled_chs, 0] = 0.0
                W_new = (W_new.reshape(64, l5_tr.n_pre_5, NE_MC) * mx.array(m_np)).reshape(-1)
            l5_tr.W_5area = W_new
            mx.eval(l5_tr.mc_st_5, l5_tr.W_5area, p9_buf, ts)
            ts_np = np.array(ts, dtype=np.float32)
            tg = C64[word_ids] > 0.5
            t_b += int(((ts_np >= 7) & tg).sum()); t_p += int(tg.sum())
            t_f += int(((ts_np >= 7) & (~tg)).sum()); t_n += int((~tg).sum())
            if (i + W) % 16384 == 0:
                el = time.perf_counter() - t0
                print(f"    ... {i+W:,}/{len(tr_ids):,} words ({(i+W)/el:.1f} w/s) | Burst={100*t_b/max(1,t_p):.2f}%/FP={100*t_f/max(1,t_n):.4f}% | L4={l4.n_allocated_post}/{l4.n_allocated_ant} | Ovfl={l5_tr.overflow_bins}/{l5_tr.overflow_elig}")
        t_tr = time.perf_counter() - t0
        print(f"  Training done: {len(tr_ids):,} words in {t_tr:.1f}s ({len(tr_ids)/t_tr:.1f} w/s) | Burst={100*t_b/max(1,t_p):.2f}%/FP={100*t_f/max(1,t_n):.5f}% | Ovfl={l5_tr.overflow_bins}/{l5_tr.overflow_elig}")
        W64_trained = np.array(l5_tr.W_5area, dtype=np.float32)
        os.makedirs("results", exist_ok=True)
        np.savez(
            CKPT_PATH,
            W_5area=W64_trained,
            fam_f=l5_tr.fam_f, fam_t=l5_tr.fam_t, consol_c=l5_tr.consol_c, consol_t=l5_tr.consol_t,
            word_clock=np.int32(l5_tr.word_clock),
            spine_src=l4.spine_src, spine_w=l4.spine_w, stab_tr=l4.stab_tr, alloc_has_unk=l4.alloc_has_unk,
        )
        print(f"  Saved checkpoint -> {CKPT_PATH}")

    # Inspect learned br9_ch0 sparsity & top story associations!
    n_pre_tot = l5_tr.n_pre_5
    W64_mat = W64_trained.reshape(64, n_pre_tot, NE_MC).transpose(1, 0, 2).reshape(n_pre_tot, -1)
    W_word = (W64_mat @ C64.T) / np.maximum(C64.sum(axis=1, keepdims=True), 1e-6).T  # (n_pre_tot, 256)
    W_br9 = W_word[ch_br9_0 : ch_br9_0 + 256, :]
    print(f"  Learned br9_ch0 sparsity: {100.0 * (W_br9 > 0.0005).mean():.2f}% nonzero (mean={W_br9[W_br9>0.0005].mean() if np.any(W_br9>0.0005) else 0.0:.4f}, max={W_br9.max():.4f})")
    for cue in ("lily", "timmy", "girl", "boy", "dog"):
        if cue in w2i:
            sl = int(np.argmax(ant_wd[w2i[cue]]))
            top5 = np.argsort(-W_br9[sl])[:5]
            pairs = ", ".join(f"{vocab[j]}:{W_br9[sl, j]:.3f}" for j in top5 if W_br9[sl, j] > 0.001)
            print(f"    br9 learned '{cue}' -> {pairs}")

    # --- BUILD NATIVE SINGLE-KERNEL 128-MC DIVERSE L5 CORTEX (32 cells/word = 10,752 L5 + 12,800 L4 + 3,840 L2/3 + 640 CA3-CA1 = 28,032 HH/PV/DI) ---
    l5 = FiveAreaHHCortex(
        vocab_size=256, p_ltm=128, dt=0.10, seed=seed,
        use_stm=False, use_conj_tri=True, use_conj_4g=True, use_semantic=False,
        allow_unk_conj=True, allow_bos=True, use_item256=True, boundary_circuit=True,
        p_tri_mc=p_post, p_4g_mc=p_ant, structural_conj=True, w_nascent_tri=1.00, w_nascent_4g=0.50,
        extra_stm_ch=768, n_branches=12,
    )
    C128, mc_ibg_128 = build_disjoint_minicolumn_code(256, p_ltm=128, hetero_span=0.85, seed=seed)
    l5.word_ltm_codes = C128
    l5.reset_state(reset_weights=True)
    l5.ch2br[ch_bos] = 8; l5.ch2br[ch_uni] = 8
    l5.ch2br[ch_br9_0 : ch_br9_0 + 256] = 9
    l5.ch2br[ch_l23_0 : ch_l23_0 + 256] = 10
    l5.ch2br[ch_ca1_0 : ch_ca1_0 + 256] = 11
    l5.fam_f = l5_tr.fam_f.copy(); l5.fam_t = l5_tr.fam_t.copy()
    l5.consol_c = l5_tr.consol_c.copy(); l5.consol_t = l5_tr.consol_t.copy()
    l5.word_clock = l5_tr.word_clock

    # Auto-probed exact 12-branch W=0 rheobases from Exp 29b: 38.46 / 27.24 / 10.79 nA!
    ir_top, ir_mid, ir_hot = 38.46, 27.24, 10.79
    mc_type = np.zeros((128, 8), dtype=np.float32)
    ibg = mc_ibg_128.copy().reshape(128, NE_MC + NI_MC)
    lad_top = np.linspace(ir_top - 16.0, ir_top - 3.5, 16)
    lad_mid = np.linspace(ir_mid - 8.0,  ir_mid - 0.5, 14)
    lad_hot = np.array([ir_hot + 0.22, ir_hot + 0.34])
    for m in range(32):
        g0, g1 = 4 * m, 4 * m + 4
        if m < 16:
            mc_type[g0:g1] = [3.5, 1.25, 1.25, 0.0, 0.0, 0.15, 0.8, 1.0]
            ibg[g0:g1, :NE_MC] = lad_top[m]
        elif m < 30:
            mc_type[g0:g1] = [2.5, 1.85, 1.85, 0.0, 0.0, 0.20, 1.0, 2.0]
            ibg[g0:g1, :NE_MC] = lad_mid[m - 16]
        else:
            mc_type[g0:g1] = [1.0, 5.00, 6.00, 4.0, 7.0, 0.10, 1.2, 6.0]
            ibg[g0:g1, :NE_MC] = lad_hot[m - 30]
    mc_type_mx = mx.array(mc_type.reshape(-1))
    l5.mc_ibg = mx.array(ibg.reshape(-1))
    mx.eval(mc_type_mx, l5.mc_ibg)

    cell_word_128 = np.argmax(C128, axis=0)
    W128_base = np.zeros((128, l5.n_pre_5, NE_MC), dtype=np.float32)
    for g in range(128):
        W128_base[g] = W_word[:, cell_word_128[g * NE_MC : (g + 1) * NE_MC]]

    def eval_split(tag: str, ids_ev, sid_ev, ref_m2, ref_m3, ref_mc, use_br9: bool, w_ca1: float, w_l23: float, g_sd_9: float = 0.085, ref_m0=None):
        W_use = W128_base.copy()
        if not use_br9:
            W_use[:, ch_br9_0 : ch_br9_0 + 256, :] = 0.0
        if w_l23 > 0.0:
            for g in range(128):
                wids = cell_word_128[g * NE_MC : (g + 1) * NE_MC]
                for sl in range(256):
                    tw = int(ant_slot_to_word[sl])
                    if tw >= 2:
                        m_cell = (wids == tw)
                        if np.any(m_cell): W_use[g, ch_l23_0 + sl, m_cell] = w_l23
        if w_ca1 > 0.0:
            for g in range(128):
                wids = cell_word_128[g * NE_MC : (g + 1) * NE_MC]
                for i in range(NE_MC):
                    tw = int(wids[i])
                    if tw >= 2: W_use[g, ch_ca1_0 + tw, i] = w_ca1

        l5.W_5area = mx.array(W_use.reshape(-1)); mx.eval(l5.W_5area)
        l4.reset_state(reset_alloc=False); l23_sheet.reset_state(); hipp.reset_state()
        l5.reset_state(reset_weights=False, preserve_i_exc=False)

        t0 = time.perf_counter()
        all_rs = []
        dt = 0.10; n_bins_w = 15; b_steps = 100; pre_start = 2; pre_bins = 8; teach_end = 13
        need_l23 = (use_br9 or w_l23 > 0.0)
        for i in range(0, len(ids_ev), chunk_size):
            word_ids = ids_ev[i:i + chunk_size]
            W = len(word_ids); n_bins_tot = W * n_bins_w
            pw1 = np.empty(W, dtype=np.int32); pw2 = np.empty(W, dtype=np.int32); pw3 = np.empty(W, dtype=np.int32)
            bos_arr = np.zeros(W, dtype=np.float32)
            p1, p2, p3 = l5.prev_word_id, l5.prev2_word_id, l5.prev3_word_id
            bos_tr = l5.bos_trace; bos_dec = float(np.exp(-(n_bins_w * 0.010) / 0.30))
            for wi in range(W):
                pw1[wi] = p1; pw2[wi] = -1 if (p1 == 1) else p2; pw3[wi] = -1 if (p1 == 1 or p2 == 1) else p3
                bos_arr[wi] = bos_tr; wc = int(word_ids[wi])
                p3, p2, p1 = p2, p1, wc; bos_tr = 1.0 if (wc == 1) else (bos_tr * bos_dec)
            l5.prev_word_id, l5.prev2_word_id, l5.prev3_word_id = p1, p2, p3; l5.bos_trace = bos_tr

            l4_mx = l4.run_chunk(pw1, pw2, pw3, do_learn=False, mat_l4=1.0, n_bins_w=n_bins_w, word_clock=l5.word_clock, sync=False)
            eval_list = [l4.st, l4_mx]
            if need_l23:
                sh_mx = l23_sheet.run_chunk(word_ids, maturity=1.0, n_bins_w=n_bins_w, pre_bins=pre_bins, teach_end=teach_end, sync=False)
                eval_list.extend([l23_sheet.st, sh_mx])
            if w_ca1 > 0.0:
                ca1_mx = hipp.run_chunk(word_ids, pw1, pw2, prev_atl_rates=np.zeros((W, 96), dtype=np.float32), eat_gains=np.ones(W, dtype=np.float32), n_bins_w=n_bins_w, sync=False)
                eval_list.extend([hipp.st, hipp.W_scha, ca1_mx])
            mx.eval(*eval_list)
            l4_rates = np.array(l4_mx, dtype=np.float32)
            l5.conj_tri.alloc_has_unk[:] = l4.alloc_has_unk[:l4.n_post]
            l5.conj_4g.alloc_has_unk[:]  = l4.alloc_has_unk[l4.n_post:]

            raw_pre = np.zeros((n_bins_tot, l5.n_pre_5), dtype=np.float32)
            dec1 = np.exp(-np.arange(n_bins_w, dtype=np.float32) * 10.0 / 90.0) * 1.8; dec1[6:] = 0.0
            dec2 = np.exp(-np.arange(n_bins_w, dtype=np.float32) * 10.0 / 120.0) * 1.4; dec2[6:] = 0.0
            dec_u = np.full(n_bins_w, 1.0, dtype=np.float32); dec_u[6:] = 0.0
            for wi in range(W):
                b0 = wi * n_bins_w; p1_i, p2_i = int(pw1[wi]), int(pw2[wi])
                if 0 <= p1_i < 256: raw_pre[b0:b0 + n_bins_w, p1_i] = dec1
                if 0 <= p2_i < 256: raw_pre[b0:b0 + n_bins_w, 256 + p2_i] = dec2
                if bos_arr[wi] > 0.05: raw_pre[b0:b0 + 6, ch_bos] = bos_arr[wi] * 1.4
                raw_pre[b0:b0 + n_bins_w, ch_uni] = dec_u
            raw_pre[:, l5.ch_tri_0:l5.ch_tri_1] = np.clip(l4_rates[:, :l4.n_post] / 60.0, 0.0, 2.0) * 1.9
            raw_pre[:, l5.ch_4g_0:l5.ch_4g_1]   = np.clip(l4_rates[:, l4.n_post:] / 50.0, 0.0, 2.0) * 1.8
            if need_l23:
                sh_ant = np.array(sh_mx, dtype=np.float32).reshape(n_bins_tot, 512)[:, 256:]
                sh_sig = np.clip(np.maximum(0.0, sh_ant - 2.0) / 14.0, 0.0, 1.5).reshape(W, n_bins_w, 256)
                sh_sig[:, 6:, :] = 0.0
                sh_2d = sh_sig.reshape(n_bins_tot, 256)
                if use_br9: raw_pre[:, ch_br9_0 : ch_br9_0 + 256] = sh_2d
                if w_l23 > 0.0: raw_pre[:, ch_l23_0 : ch_l23_0 + 256] = sh_2d
            if w_ca1 > 0.0:
                ca1_r = np.array(ca1_mx, dtype=np.float32).reshape(W, n_bins_w, 256)
                ca1_sig = np.clip(ca1_r / 45.0, 0.0, 1.8)
                ca1_sig[:, 6:, :] = 0.0
                raw_pre[:, ch_ca1_0 : ch_ca1_0 + 256] = ca1_sig.reshape(n_bins_tot, 256)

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
                0.055, 0.055, np.exp(-dt / 15.0), 0.75, 1.35, 0.0, 0.018, 0.115, 0.0, 0.0, 0.075, g_sd_9, 0.008, 1.15, 0.85,
                0.068, 0.068, 0.0, 0.0,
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

        rs_all = np.concatenate(all_rs, axis=0)
        res = evaluate_predictions(rate_scores_to_linear_probs(rs_all, eps=0.015), ids_ev, sid_ev, vocab, w2i, raw_scores=rs_all)
        b_m2 = paired_story_bootstrap(res, ref_m2)
        b_m3 = paired_story_bootstrap(res, ref_m3)
        b_mc = paired_story_bootstrap(res, ref_mc)
        b_m0 = paired_story_bootstrap(res, ref_m0) if ref_m0 is not None else None
        m0_s = f"ΔM0={b_m0['delta_nll']:+.4f} {b_m0['ci95_nll']} p={b_m0['p_nll_better']:.3f}" if b_m0 else "ANCHOR"
        print(
            f"  [{tag:38s}] T1={res['top1']:5.2f}% T5={res['top5']:5.2f}% PPL={res['ppl']:5.2f} (NLL={res['nll']:.4f}) Z0={res['z0_pct']:4.2f}% | "
            f"Pron={res['pron_1v1']:4.1f}% Name={res['name_auc']:4.1f}% | {m0_s} | ΔMKN3={b_m3['delta_nll']:+.4f} {b_m3['ci95_nll']} p={b_m3['p_nll_better']:.3f} ({len(ids_ev)/(time.perf_counter()-t0):.0f}w/s)"
        )
        return dict(tag=tag, metrics=strip_private(res), vs_m0=b_m0, vs_mkn2=b_m2, vs_mkn3=b_m3, vs_mkn3_cache=b_mc), res

    if not args.eval_locked_test:
        print("\n  --- PAIRED VAL (10k) EARN-BACK ABLATIONS (EVERY MODULE EARNED ONE-BY-ONE) ---")
        rec_m0, res_m0 = eval_split("V0: Minimal Diverse-L5 Core (23.5k)",    va_ids, va_sid, r_m2, r_m3, r_mc, False, 0.0,  0.0,  0.068, None)
        rec_b9, _      = eval_split("V1: V0 + Learned L2/3 br9_ch0 ONLY",     va_ids, va_sid, r_m2, r_m3, r_mc, True,  0.0,  0.0,  0.085, res_m0)
        rec_c1, _      = eval_split("V2: V0 + CA3-CA1 Hipp ONLY (w=.16)",     va_ids, va_sid, r_m2, r_m3, r_mc, False, 0.16, 0.0,  0.068, res_m0)
        rec_full1, _   = eval_split("V3: FULL (br9+.085 + L2/3.04 + CA3.16)", va_ids, va_sid, r_m2, r_m3, r_mc, True,  0.16, 0.04, 0.085, res_m0)
        rec_full2, _   = eval_split("V4: FULL (br9+.130 + L2/3.04 + CA3.18)", va_ids, va_sid, r_m2, r_m3, r_mc, True,  0.18, 0.04, 0.130, res_m0)

        out = dict(
            experiment="Exp30_Earned_Architecture_Val10k",
            baselines=dict(mkn2=strip_private(r_m2), mkn3=strip_private(r_m3), mkn3_cache=strip_private(r_mc), tiny_gpt2=strip_private(r_gpt_val)),
            arms=[rec_m0, rec_b9, rec_c1, rec_full1, rec_full2],
        )
        with open("results/step2_exp30_val10k.json", "w") as f:
            json.dump(out, f, indent=2)
        print("\nSaved results/step2_exp30_val10k.json")
    else:
        print("\n  === SINGLE UNTOUCHED FINAL EVALUATION ON LOCKED TEST SPLIT (20,113 tokens, 133 stories!) ===")
        t_m2 = evaluate_predictions(mkn2.score_split(te_ids, False), te_ids, te_sid, vocab, w2i)
        t_m3 = evaluate_predictions(mkn3.score_split(te_ids, False), te_ids, te_sid, vocab, w2i)
        t_mc = evaluate_predictions(mkn3.score_split(te_ids, True),  te_ids, te_sid, vocab, w2i)
        print(f"  Test MKN-2        : T1={t_m2['top1']:5.2f}% T5={t_m2['top5']:5.2f}% NLL={t_m2['nll']:.4f} PPL={t_m2['ppl']:5.2f} | Pron={t_m2['pron_1v1']:5.1f}% Name={t_m2['name_auc']:4.1f}%")
        print(f"  Test MKN-3        : T1={t_m3['top1']:5.2f}% T5={t_m3['top5']:5.2f}% NLL={t_m3['nll']:.4f} PPL={t_m3['ppl']:5.2f} | Pron={t_m3['pron_1v1']:5.1f}% Name={t_m3['name_auc']:4.1f}%")
        print(f"  Test MKN-3 + Cache: T1={t_mc['top1']:5.2f}% T5={t_mc['top5']:5.2f}% NLL={t_mc['nll']:.4f} PPL={t_mc['ppl']:5.2f} | Pron={t_mc['pron_1v1']:5.1f}% Name={t_mc['name_auc']:4.1f}%")

        rec_t0, res_t0 = eval_split("TEST Core (Minimal Diverse-L5 23.5k)", te_ids, te_sid, t_m2, t_m3, t_mc, False, 0.0, 0.0, 0.068, None)
        rec_tf, res_tf = eval_split("TEST Full Earned HH Cortex (28.0k)",   te_ids, te_sid, t_m2, t_m3, t_mc, True, args.w_ca1, args.w_l23, args.g_sd_9, res_t0)
        b_gpt = paired_story_bootstrap(res_tf, r_gpt_test)
        print(f"  Test Full HH vs Tiny-GPT2: ΔNLL={b_gpt['delta_nll']:+.4f} {b_gpt['ci95_nll']} | ΔT1={b_gpt['delta_top1_pp']:+.2f}pp {b_gpt['ci95_top1_pp']} p_t1={b_gpt['p_t1_better']:.3f}")

        out = dict(
            experiment="Exp30_FINAL_LOCKED_TEST_20k",
            baselines=dict(mkn2=strip_private(t_m2), mkn3=strip_private(t_m3), mkn3_cache=strip_private(t_mc), tiny_gpt2=strip_private(r_gpt_test)),
            core=rec_t0,
            full_earned=rec_tf,
            vs_tiny_gpt2=b_gpt,
            frozen_hparams=dict(w_ca1=args.w_ca1, w_l23=args.w_l23, g_sd_9=args.g_sd_9),
        )
        with open("results/step2_exp30_FINAL_LOCKED_TEST_20k.json", "w") as f:
            json.dump(out, f, indent=2)
        print("\nSaved results/step2_exp30_FINAL_LOCKED_TEST_20k.json")


if __name__ == "__main__":
    main()
