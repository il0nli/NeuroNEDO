"""Experiment 29: Fair Tiny-GPT2 Baseline + Native Single-Kernel Diverse-L5 Core (`_LTM14_DIVERSE12_KERNEL`)
+ Strict One-by-One Paired Module Earn-Back (Hippocampus CA3-CA1 + L2/3 Story-Entity I_CAN) on Val (10k)!

Every arm uses the EXACT same locked fair story-aligned Val split (10,077 toks, 7,140 scored, 64 stories)
and reports paired story-level 95% bootstrap CIs (2,000 resamples) against:
  - M0 (Native Single-Kernel 23,552-neuron Diverse-L5 Minimal HH Core)
  - MKN-2 (35.30), MKN-3 (31.12), MKN-3 + Story Cache (28.59), and Tiny-GPT2 (3L d=96 4H ctx=64)!

Zero softmax in HH dynamics or readout, continuous dt = 0.10 ms HH/PV/DI ODEs, Dale's Law W >= 0, strictly causal!
"""
import json
import os
import time
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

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
    FiveAreaHHCortex, _LTM14_DIVERSE12_KERNEL, NE_MC, NI_MC, NI_DEND, TG_MC, MAX_ACT_BIN, MAX_ELIG_W,
)
from hh_cortex_lm.neurons import SYN_PARAMS
from experiments.exp04_code_sparsity_graded import decode_reverse_cosine
from experiments.exp08_disjoint_calibrated_hh import build_disjoint_minicolumn_code

CKPT_PATH = "results/exp28_law1_core_80k.npz"


class TinyGPT2(nn.Module):
    """Exact 3L d=96 4H ctx=64 causal Transformer reference trained strictly on Train (80k)."""
    def __init__(self, vocab_size=256, d=96, n_layers=3, n_heads=4, ctx=64):
        super().__init__()
        self.ctx = ctx
        self.tok = nn.Embedding(vocab_size, d)
        self.pos = nn.Embedding(ctx, d)
        self.blocks = [nn.TransformerEncoderLayer(d, n_heads, mlp_dims=4 * d, dropout=0.20, norm_first=True) for _ in range(n_layers)]
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab_size, bias=False)

    def __call__(self, x):
        B, T = x.shape
        h = self.tok(x) + self.pos(mx.arange(T)[None, :])
        mask = nn.MultiHeadAttention.create_additive_causal_mask(T)
        for blk in self.blocks:
            h = blk(h, mask=mask)
        return self.head(self.ln(h))


def train_and_eval_tiny_gpt2(tr_ids, va_ids, va_sid, vocab, w2i, seed=7):
    t0 = time.perf_counter()
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    ctx = 64
    model = TinyGPT2(vocab_size=256, d=96, n_layers=3, n_heads=4, ctx=ctx)
    opt = optim.AdamW(learning_rate=2e-3, weight_decay=0.10)

    def loss_fn(m, xb, yb):
        logits = m(xb)
        # Mask out <unk> targets (y == 0) identically to fair benchmark!
        ce = nn.losses.cross_entropy(logits, yb, reduction="none")
        mask = (yb != 0).astype(mx.float32)
        return (ce * mask).sum() / mx.maximum(mask.sum(), 1.0)

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    n_tr = len(tr_ids) - ctx - 1
    model.train()
    for step in range(220):
        opt.learning_rate = 2e-3 * 0.5 * (1.0 + np.cos(np.pi * step / 220.0))
        idx = rng.integers(0, n_tr, size=64)
        xb = mx.array(np.stack([tr_ids[i : i + ctx] for i in idx]))
        yb = mx.array(np.stack([tr_ids[i + 1 : i + ctx + 1] for i in idx]))
        loss, grads = loss_and_grad(model, xb, yb)
        opt.update(model, grads)
        mx.eval(model.parameters(), opt.state)

    model.eval()
    # Strictly causal story-respecting evaluation on Val (10k)
    eos_id = w2i["<eos>"]
    T = len(va_ids)
    probs = np.zeros((T, 256), dtype=np.float64)
    # Build per-story segments so context NEVER crosses <eos>!
    starts = [0] + [i + 1 for i in range(T - 1) if va_ids[i] == eos_id]
    ends = [i + 1 for i in range(T - 1) if va_ids[i] == eos_id] + [T]
    for s0, s1 in zip(starts, ends):
        seg = va_ids[s0:s1]
        if len(seg) < 2: continue
        for pos in range(1, len(seg)):
            c0 = max(0, pos - ctx)
            x_in = mx.array(seg[c0:pos][None, :])
            lg = np.array(model(x_in)[0, -1], dtype=np.float64)
            lg[0] = -1e9
            lg -= lg.max()
            p = np.exp(lg); p[0] = 0.0; p /= p.sum()
            probs[s0 + pos] = p
    res = evaluate_predictions(probs, va_ids, va_sid, vocab, w2i)
    print(f"  Tiny-GPT2    : T1={res['top1']:5.2f}% T5={res['top5']:5.2f}% NLL={res['nll']:.4f} PPL={res['ppl']:5.2f} | Pron={res['pron_1v1']:5.1f}% NameAUC={res['name_auc']:4.1f}% ({time.perf_counter()-t0:.1f}s)")
    return res, model


def build_diverse_l5_config(p_ltm: int, mc_ibg_base: np.ndarray):
    """Build exact physiological L5b-Top / L5b-Mid / L5s-Hot per-minicolumn parameters (Exp 28j winner!).

    At p_ltm = 128 (32 blocks of 4 mc = 32 cells/word):
      - Blocks  0..15 (16 cells/word): L5b-Top PT (gsd=3.5x, Ir=33.1, [-16..-3.5], ag=1.25/1.25, PV=0.15, OU=0.8, br8=1.0)
      - Blocks 16..29 (14 cells/word): L5b-Mid PT (gsd=2.5x, Ir=23.1, [ -8..-0.5], ag=1.85/1.85, PV=0.20, OU=1.0, br8=2.0)
      - Blocks 30..31 ( 2 cells/word): L5s-Hot IT (gsd=1.0x, Ir= 9.4, [-1.5..+0.3],ag=5.00/6.00, Wk=4/7, PV=0.10, OU=1.2, br8=6.0)
    """
    n_blk = p_ltm // 4
    assert n_blk == 32
    mc_type = np.zeros((p_ltm, 8), dtype=np.float32)
    ibg = mc_ibg_base.copy().reshape(p_ltm, NE_MC + NI_MC)

    lad_top = np.linspace(33.1 - 16.0, 33.1 - 3.5, 16)
    lad_mid = np.linspace(23.1 - 8.0,  23.1 - 0.5, 14)
    lad_hot = np.array([9.4 + 0.18, 9.4 + 0.30])  # exact top 2 sentinel rungs from Exp 28j!

    I_mean = 0.0  # put exact per-mc I_bg directly into ibg so I_bg_e = 0.0!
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
    return mx.array(mc_type.reshape(-1)), mx.array(ibg.reshape(-1)), I_mean


def main():
    sp = load_fair_splits(80000, 10000, 20000, vocab_size=256)
    tr_ids, va_ids = sp["train_ids"], sp["val_ids"]
    va_sid, vocab, w2i, eos_id = sp["val_story_ids"], sp["vocab"], sp["w2i"], sp["eos_id"]

    print("=" * 155)
    print("EXP 29: FAIR TINY-GPT2 + NATIVE SINGLE-KERNEL DIVERSE-L5 CORE + ONE-BY-ONE MODULE EARN-BACK (Val 10k, 64 stories)")
    print("=" * 155)
    mkn2 = ModifiedKneserNeyLM(256, eos_id, order=2); mkn2.fit(tr_ids)
    mkn3 = ModifiedKneserNeyLM(256, eos_id, order=3); mkn3.fit(tr_ids)
    r_m2 = evaluate_predictions(mkn2.score_split(va_ids, False), va_ids, va_sid, vocab, w2i)
    r_m3 = evaluate_predictions(mkn3.score_split(va_ids, False), va_ids, va_sid, vocab, w2i)
    r_mc = evaluate_predictions(mkn3.score_split(va_ids, True),  va_ids, va_sid, vocab, w2i)
    print(f"  MKN-2        : T1={r_m2['top1']:5.2f}% T5={r_m2['top5']:5.2f}% NLL={r_m2['nll']:.4f} PPL={r_m2['ppl']:5.2f} | Pron={r_m2['pron_1v1']:5.1f}% NameAUC={r_m2['name_auc']:4.1f}%")
    print(f"  MKN-3        : T1={r_m3['top1']:5.2f}% T5={r_m3['top5']:5.2f}% NLL={r_m3['nll']:.4f} PPL={r_m3['ppl']:5.2f} | Pron={r_m3['pron_1v1']:5.1f}% NameAUC={r_m3['name_auc']:4.1f}%")
    print(f"  MKN-3 + Cache: T1={r_mc['top1']:5.2f}% T5={r_mc['top5']:5.2f}% NLL={r_mc['nll']:.4f} PPL={r_mc['ppl']:5.2f} | Pron={r_mc['pron_1v1']:5.1f}% NameAUC={r_mc['name_auc']:4.1f}%")
    r_gpt, _ = train_and_eval_tiny_gpt2(tr_ids, va_ids, va_sid, vocab, w2i, seed=7)
    print("")

    # Build Native Single-Kernel 12-Branch Diverse L5 Core (p_ltm = 128 -> 32 real HH cells/word = 10,752 L5 + 12,800 L4!)
    seed = 7
    p_post, p_ant = 96, 64
    l4 = L4MorphogenGranularSheet(p_post=p_post, p_ant=p_ant, dt=0.10, seed=seed + 101, use_l4_morphogens=True, crit_words=10000)
    l23_sheet = MorphogenCorticalSheet(vocab_size=256, p_col=16, n_grp=32, dt=0.10, seed=seed, use_morphogens=True, use_critical_period=True)
    hipp = HippocampalCA3CA1(vocab_size=256, n_concept=96, dt=0.10, seed=24)

    # Extract exact zero-collision anterior slot -> word mapping from MorphogenCorticalSheet!
    wd_np = np.array(l23_sheet.word_drive_mx, dtype=np.float32).reshape(16, 256, 32)
    ant_wd = wd_np[8:, :, :].transpose(1, 0, 2).reshape(256, 256)  # (word, ant_slot)
    ant_slot_to_word = np.full(256, -1, dtype=np.int32)
    for w in range(2, 256):
        sl = int(np.argmax(ant_wd[w]))
        if ant_wd[w, sl] > 0.5:
            ant_slot_to_word[sl] = w

    # Extra channels: 256 (L2/3 anterior recurrence on br 10) + 256 (CA1 episodic recall on br 11)!
    l5 = FiveAreaHHCortex(
        vocab_size=256, p_ltm=128, dt=0.10, seed=seed,
        use_stm=False, use_conj_tri=True, use_conj_4g=True, use_semantic=False,
        allow_unk_conj=True, allow_bos=True, use_item256=True, boundary_circuit=True,
        p_tri_mc=p_post, p_4g_mc=p_ant, structural_conj=True, w_nascent_tri=1.00, w_nascent_4g=0.50,
        extra_stm_ch=512, n_branches=12,
    )
    C128, mc_ibg_128 = build_disjoint_minicolumn_code(256, p_ltm=128, hetero_span=0.85, seed=seed)
    l5.word_ltm_codes = C128
    mc_type_mx, mc_ibg_div, I_mean_div = build_diverse_l5_config(128, mc_ibg_128)
    l5.mc_ibg = mc_ibg_div
    l5.reset_state(reset_weights=True)

    # Exact channel mapping on 12 segregated dendritic branches:
    ch_bos = l5.ch_bank_0 + 0
    ch_uni = l5.ch_bank_0 + 1
    ch_l23_0 = l5.ch_stm_0 + 96          # 256 L2/3 anterior story-entity channels -> Branch 10!
    ch_ca1_0 = ch_l23_0 + 256            # 256 CA1 1-shot episodic recall channels -> Branch 11!
    l5.ch2br[ch_bos] = 8
    l5.ch2br[ch_uni] = 8
    l5.ch2br[ch_l23_0 : ch_l23_0 + 256] = 10
    l5.ch2br[ch_ca1_0 : ch_ca1_0 + 256] = 11

    # Load frozen Law-1 Minimal Core weights from Exp 28 (`p_ltm=64`) and map by exact word identity into `p_ltm=128`!
    C64, _ = build_disjoint_minicolumn_code(256, p_ltm=64, hetero_span=0.85, seed=seed)
    z = np.load(CKPT_PATH)
    n_pre_old = z["W_5area"].size // (64 * NE_MC)
    W64 = z["W_5area"].reshape(64, n_pre_old, NE_MC).transpose(1, 0, 2).reshape(n_pre_old, -1)
    W_word_old = (W64 @ C64.T) / np.maximum(C64.sum(axis=1, keepdims=True), 1e-6).T  # (n_pre_old, 256)

    # Map word weights onto every cell of C128 cleanly (exact identity across all 32 cells/word!)
    cell_word_128 = np.argmax(C128, axis=0)  # (8192,)
    W128_base = np.zeros((128, l5.n_pre_5, NE_MC), dtype=np.float32)
    for g in range(128):
        wids = cell_word_128[g * NE_MC : (g + 1) * NE_MC]
        W128_base[g, :n_pre_old, :] = W_word_old[:, wids]

    # Load frozen L4 spines, familiarity & consolidation from Exp 28
    l5.fam_f[:n_pre_old] = z["fam_f"]; l5.fam_t[:n_pre_old] = z["fam_t"]
    l5.consol_c[:n_pre_old] = z["consol_c"]; l5.consol_t[:n_pre_old] = z["consol_t"]
    l5.word_clock = int(z["word_clock"])
    l4.spine_src = z["spine_src"].copy(); l4.spine_w = z["spine_w"].copy()
    l4.stab_tr = z["stab_tr"].copy(); l4.alloc_has_unk = z["alloc_has_unk"].copy()
    l4.spine_src_mx = mx.array(l4.spine_src.reshape(-1))
    l4.spine_w_mx = mx.array(l4.spine_w.reshape(-1))
    mx.eval(l4.spine_src_mx, l4.spine_w_mx)

    # Compute train unigram frequencies so we can exclude top-15 ubiquitous stopwords from L2/3 topographic recurrence?
    # NO — MorphogenCorticalSheet ALREADY uses biological input habituation (`input_hab`) to suppress frequent function words!
    # We keep 100% uniform topographic return projection W_l23[slot, cell] = w_l23 * 1[word(cell) == ant_slot_to_word[slot]]!

    def eval_arm(tag: str, w_ca1: float = 0.0, w_l23: float = 0.0, g_sd_10: float = 0.068, g_sd_11: float = 0.068, ref_m0=None):
        W_use = W128_base.copy()
        if w_l23 > 0.0:
            for g in range(128):
                wids = cell_word_128[g * NE_MC : (g + 1) * NE_MC]
                for sl in range(256):
                    tw = int(ant_slot_to_word[sl])
                    if tw >= 2:
                        m_cell = (wids == tw)
                        if np.any(m_cell):
                            W_use[g, ch_l23_0 + sl, m_cell] = w_l23
        if w_ca1 > 0.0:
            for g in range(128):
                wids = cell_word_128[g * NE_MC : (g + 1) * NE_MC]
                for i in range(NE_MC):
                    tw = int(wids[i])
                    if tw >= 2:
                        W_use[g, ch_ca1_0 + tw, i] = w_ca1

        l5.W_5area = mx.array(W_use.reshape(-1))
        mx.eval(l5.W_5area)
        l4.reset_state(reset_alloc=False)
        l23_sheet.reset_state()
        hipp.reset_state()
        l5.reset_state(reset_weights=False, preserve_i_exc=False)

        t0 = time.perf_counter()
        all_rs = []
        dt = 0.10; n_bins_w = 15; b_steps = 100; pre_start = 2; pre_bins = 8; teach_end = 13
        for i in range(0, len(va_ids), 256):
            word_ids = va_ids[i:i + 256]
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
            if w_l23 > 0.0:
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

            if w_l23 > 0.0:
                sh_ant = np.array(sh_mx, dtype=np.float32).reshape(n_bins_tot, 512)[:, 256:]
                # Normalize anterior I_CAN activity cleanly (only bins 0..5 before sensory onset, strictly causal!)
                sh_sig = np.clip(np.maximum(0.0, sh_ant - 2.0) / 14.0, 0.0, 1.5).reshape(W, n_bins_w, 256)
                sh_sig[:, 6:, :] = 0.0
                raw_pre[:, ch_l23_0 : ch_l23_0 + 256] = sh_sig.reshape(n_bins_tot, 256)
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
                I_mean_div, 0.14, 13.8, 0.52, 1.60, 1.00,
                1.40, 1.50, 0.0, 50.0, dt / 1000.0,
                6.0, 0.02, 0.0, 0.0, 0.0, 0.0, -16.5, 6.5, -34.0, 2.5,
                0.074, 0.092, 0.068, 0.72, 0.045,
                0.28, 1.0, 1.0, 0.06, 0.15,
                0.055, 0.055, np.exp(-dt / 15.0),
                0.75, 1.35, 0.0, 0.018, 0.115,
                0.0, 0.0, 0.075, 0.068, 0.006, 1.15, 0.65,
                g_sd_10, g_sd_11, 0.0, 0.0,
            ], dtype=np.float32)
            iprm = mx.array(np.array([W, b_steps, n_bins_w, pre_bins, teach_end, 7, pre_start, 5, -1], dtype=np.int32))
            out = _LTM14_DIVERSE12_KERNEL(
                inputs=[
                    l5.lut, iprm, mx.array(fprm), mc_type_mx, l5.mc_st_5, l5.W_5area, mx.zeros((1,), dtype=mx.float32), l5.mc_ibg, l5.di_prm_het, mx.array(C128[word_ids]),
                    mx.array(bin_cnt), mx.array(bin_ch.reshape(-1)), mx.array(bin_br.reshape(-1)), mx.array(bin_val.reshape(-1)), mx.array(bin_di_drv),
                    mx.array(w_cnt), mx.array(w_ch.reshape(-1)), mx.array(w_br.reshape(-1)), mx.array(w_val.reshape(-1)), mx.array(w_eta.reshape(-1)), mx.array(w_mat.reshape(-1)),
                ],
                grid=(l5.p_ltm * TG_MC, 1, 1), threadgroup=(TG_MC, 1, 1),
                template=[("NE_MC", NE_MC), ("NI_MC", NI_MC), ("NI_DEND", NI_DEND), ("TG_MC", TG_MC),
                          ("P_LTM", l5.p_ltm), ("NPRE", l5.n_pre_5), ("MAX_ACT", MAX_ACT_BIN), ("MAX_ELIG", MAX_ELIG_W), ("LEARN", 0)],
                output_shapes=[l5.mc_st_5.shape, (1,), (1,), (W, l5.n_ltm_e), (W, l5.n_ltm_e), (W, l5.n_ltm_e)],
                output_dtypes=[mx.float32] * 6,
            )
            l5.mc_st_5, _, _, pred_spk, _, _ = out
            mx.eval(l5.mc_st_5, pred_spk)
            _, rs = decode_reverse_cosine(np.array(pred_spk, dtype=np.float32), C128)
            all_rs.append(rs)

        rs_all = np.concatenate(all_rs, axis=0)
        res = evaluate_predictions(rate_scores_to_linear_probs(rs_all, eps=0.015), va_ids, va_sid, vocab, w2i, raw_scores=rs_all)
        b_m2 = paired_story_bootstrap(res, r_m2)
        b_m3 = paired_story_bootstrap(res, r_m3)
        b_m0 = paired_story_bootstrap(res, ref_m0) if ref_m0 is not None else None
        ev_s = time.perf_counter() - t0
        m0_str = f"ΔM0={b_m0['delta_nll']:+.4f} {b_m0['ci95_nll']} p={b_m0['p_nll_better']:.3f}" if b_m0 else "ANCHOR"
        print(
            f"  [{tag:36s}] T1={res['top1']:5.2f}% T5={res['top5']:5.2f}% PPL={res['ppl']:5.2f} (NLL={res['nll']:.4f}) Z0={res['z0_pct']:4.2f}% | "
            f"Pron={res['pron_1v1']:4.1f}% Name={res['name_auc']:4.1f}% | {m0_str} | ΔMKN3={b_m3['delta_nll']:+.4f} ({len(va_ids)/ev_s:.0f}w/s)"
        )
        return dict(tag=tag, metrics=strip_private(res), vs_m0=b_m0, vs_mkn2=b_m2, vs_mkn3=b_m3), res

    print("  --- NATIVE SINGLE-KERNEL DIVERSE-L5 CORE & ONE-BY-ONE MODULE EARN-BACK ON FAIR VAL (10k) ---")
    rec_m0, res_m0 = eval_arm("M0: Native Diverse-L5 Core (23.5k)", w_ca1=0.0,  w_l23=0.0,  ref_m0=None)
    rec_m1a, _     = eval_arm("M1a: M0 + CA3-CA1 Hipp (w=.05)",     w_ca1=0.05, w_l23=0.0,  ref_m0=res_m0)
    rec_m1b, _     = eval_arm("M1b: M0 + CA3-CA1 Hipp (w=.12)",     w_ca1=0.12, w_l23=0.0,  ref_m0=res_m0)
    rec_m2a, _     = eval_arm("M2a: M0 + L2/3 I_CAN Recur (w=.025)",w_ca1=0.0,  w_l23=0.025,ref_m0=res_m0)
    rec_m2b, _     = eval_arm("M2b: M0 + L2/3 I_CAN Recur (w=.06)", w_ca1=0.0,  w_l23=0.060,ref_m0=res_m0)
    rec_m3,  _     = eval_arm("M3:  M0 + CA3(.12) + L2/3(.04)",     w_ca1=0.12, w_l23=0.040,ref_m0=res_m0)

    out = dict(
        experiment="Exp29_Native_Core_And_Module_Earnback_Val10k",
        baselines=dict(mkn2=strip_private(r_m2), mkn3=strip_private(r_m3), mkn3_cache=strip_private(r_mc), tiny_gpt2=strip_private(r_gpt)),
        arms=[rec_m0, rec_m1a, rec_m1b, rec_m2a, rec_m2b, rec_m3],
    )
    with open("results/step2_exp29_earnback_val10k.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved results/step2_exp29_earnback_val10k.json")


if __name__ == "__main__":
    main()
