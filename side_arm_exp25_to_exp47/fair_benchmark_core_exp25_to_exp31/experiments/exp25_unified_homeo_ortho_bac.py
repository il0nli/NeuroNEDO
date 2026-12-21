"""Experiment 25: Unified Cortical Homeostasis + Calibrated Larkum BAC Ca2+ (V_half=-50mV)
+ Restored Segregated Apical Gain + 256-HH Orthographic Sensory Cortex (16k & 80k).

Tests BOTH arms cleanly on the exact same 256-word output targets:
  - Arm 25A (--ortho 0, Strict Same-Input 256-Vocab):
      Unified Astrocyte/Excitability/Conserved-Scaling homeostasis across ALL areas,
      calibrated pre-window Larkum Ca2+ BAC-firing (V_half=-50 mV, g_ca_bac=0.032, strictly 0 in is_teach),
      restored segregated apical coupling (g_sd_9=0.056, g_sd_10=0.052, g_sd_11=0.042),
      eat_threshold=0.38 so recurring protagonists (lily/timmy) cleanly latch I_CAN!
  - Arm 25B (--ortho 1, Enriched Orthographic Sensory Condition — GPT-6.3 Upgrade #1):
      Adds 256 E + 64 PV OrthographicSensoryHHArea (subword morphology + OOV entity identity in pure
      dt=0.10 ms HH/PV + Astrocyte spikes, ZERO learned embeddings, ZERO labels) wired into L5 basal
      branches 0..3 and Hippocampal CA3, reporting Known-Context vs <unk>-Context breakdown transparently!

Usage:
  PYTHONPATH=.:src .venv/bin/python -u experiments/exp25_unified_homeo_ortho_bac.py --scale 16k --ortho 0
  PYTHONPATH=.:src .venv/bin/python -u experiments/exp25_unified_homeo_ortho_bac.py --scale 16k --ortho 1
  PYTHONPATH=.:src .venv/bin/python -u experiments/exp25_unified_homeo_ortho_bac.py --scale 80k --ortho 0
  PYTHONPATH=.:src .venv/bin/python -u experiments/exp25_unified_homeo_ortho_bac.py --scale 80k --ortho 1
"""

import argparse
import json
import os
import re
import time
from collections import Counter
import numpy as np
import mlx.core as mx

from hh_cortex_lm.morphogen_cortex import MorphogenCorticalSheet
from hh_cortex_lm.hierarchical_atl import HierarchicalATL96, NE_H
from hh_cortex_lm.laminar_morphogen_cortex import (
    L4MorphogenGranularSheet,
    LaminarDevelopmentalClock,
)
from hh_cortex_lm.active_word_eater import ActiveWordEater
from hh_cortex_lm.hippocampal_ca3 import HippocampalCA3CA1
from hh_cortex_lm.orthographic_hh import OrthographicSensoryHHArea, NE_OR
from hh_cortex_lm.cortex_5area import (
    FiveAreaHHCortex,
    _LTM13_SEG_KERNEL,
    NE_MC, NI_MC, NI_DEND, TG_MC, MAX_ACT_BIN, MAX_ELIG_W,
)
from hh_cortex_lm.neurons import SYN_PARAMS
from experiments.exp01_stm_ltm_plasticity import COMMON_NAMES, CORPUS_PATH
from experiments.exp04_code_sparsity_graded import decode_reverse_cosine
from experiments.exp08_disjoint_calibrated_hh import build_disjoint_minicolumn_code
from experiments.exp10_thermometer_stm_16k import compute_exact_ceilings
from experiments.exp11_4area_conjunctive_hh import compute_trigram_ceiling
from experiments.exp14_calibrated_sst_consolidation import base_kw_exp13_anchor


def load_tinystories_with_raw(max_tokens: int, vocab_size: int = 256):
    """Exact same local TinyStories loader as exp01, ALSO returning aligned raw word strings for Orthographic HH."""
    with open(CORPUS_PATH, "r", encoding="utf-8") as f:
        raw = f.read(600_000)
    stories = [s.strip() for s in raw.split("<|endoftext|>") if s.strip()]
    toks: list[str] = []
    for st in stories:
        words = re.findall(r"[a-z]+", st.lower())
        if len(words) < 40:
            continue
        toks.extend(words)
        toks.append("<eos>")
        if len(toks) >= max_tokens:
            break
    toks = toks[:max_tokens]
    counts = Counter(t for t in toks if t != "<eos>")
    vocab = ["<unk>", "<eos>"] + [w for w, _ in counts.most_common(vocab_size - 2)]
    w2i = {w: i for i, w in enumerate(vocab)}
    ids = np.array([w2i.get(t, 0) for t in toks], dtype=np.int32)
    return ids, toks, vocab, w2i


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", choices=("16k", "80k"), default="16k")
    ap.add_argument("--ortho", type=int, choices=(0, 1), default=0)
    ap.add_argument("--g-ca-bac", type=float, default=0.032)
    ap.add_argument("--ortho-gain", type=float, default=1.05)
    args = ap.parse_args()

    is_80k = (args.scale == "80k")
    use_ortho = bool(args.ortho)
    n_train, n_eval = (80000, 2500) if is_80k else (16000, 2500)
    p_post, p_ant = (96, 64) if is_80k else (64, 48)
    crit_l4, crit_l23_s, crit_l23_e = (10000, 2500, 22000) if is_80k else (4000, 1000, 8000)
    n_total = 3840 + 360 + 40 + 640 + (320 if use_ortho else 0) + 5376 + (p_post + p_ant) * 80

    arm_tag = "25B-OrthoEnriched" if use_ortho else "25A-Strict256"
    print("=" * 144)
    print(f"EXP 25 ({args.scale.upper()} | {arm_tag}): UNIFIED HOMEOSTASIS + CALIBRATED BAC Ca2+ (Vh=-50mV) + ORTHO={use_ortho} ({n_total:,} HH/PV/DI)")
    print("=" * 144)

    ids, raw_toks, vocab, w2i = load_tinystories_with_raw(max_tokens=n_train + n_eval, vocab_size=256)
    train_ids, eval_ids = ids[:n_train], ids[n_train:]
    train_raw, eval_raw = raw_toks[:n_train], raw_toks[n_train:]
    ceil = compute_exact_ceilings(train_ids, eval_ids, len(vocab), w2i["<eos>"])
    ceil.update(compute_trigram_ceiling(train_ids, eval_ids, len(vocab), w2i["<eos>"]))
    print(
        f"  Corpus: {n_train:,} train + {n_eval:,} eval | "
        f"Bigram: T1={ceil['bigram_top1_pct']}% PPL={ceil['bigram_ppl']} | "
        f"Trigram: T1={ceil['trigram_top1_pct']}% PPL={ceil['trigram_ppl']} | "
        f"g_ca_bac={args.g_ca_bac} ortho={use_ortho}\n"
    )

    seed = 7
    l4 = L4MorphogenGranularSheet(p_post=p_post, p_ant=p_ant, dt=0.10, seed=seed + 101, use_l4_morphogens=True, crit_words=crit_l4)
    l23_sheet = MorphogenCorticalSheet(vocab_size=256, p_col=16, n_grp=32, dt=0.10, seed=seed, use_morphogens=True, use_critical_period=True)
    hatl = HierarchicalATL96(vocab_size=256, n_ant_ch=256, dt=0.10, seed=seed + 12)
    eater = ActiveWordEater(vocab_size=256, n_concept=NE_H, dt=0.10, seed=seed + 21)
    hipp = HippocampalCA3CA1(vocab_size=256, n_concept=NE_H, dt=0.10, seed=seed + 24)
    ortho = OrthographicSensoryHHArea(dt=0.10) if use_ortho else None
    dev_clock = LaminarDevelopmentalClock(staggered=True, crit_l4=crit_l4, crit_l23_start=crit_l23_s, crit_l23_end=crit_l23_e)

    # Extra channels: 1056 (Exp 24) + 256 (Orthographic sensory basal channels when use_ortho=True!) = 1312
    extra_ch = 1312 if use_ortho else 1056
    l5_cortex = FiveAreaHHCortex(
        vocab_size=256, p_ltm=64, dt=0.10, seed=seed,
        use_stm=False, use_conj_tri=True, use_conj_4g=True, use_semantic=False,
        allow_unk_conj=True, allow_bos=True, use_item256=True, boundary_circuit=True,
        p_tri_mc=p_post, p_4g_mc=p_ant, structural_conj=True, w_nascent_tri=1.00, w_nascent_4g=0.50,
        extra_stm_ch=extra_ch, n_branches=12,
    )
    C, mc_ibg = build_disjoint_minicolumn_code(256, p_ltm=64, hetero_span=0.85, seed=seed)
    l5_cortex.word_ltm_codes = C
    l5_cortex.mc_ibg = mx.array(mc_ibg)
    l5_cortex.reset_state(reset_weights=True)

    ch0 = l5_cortex.ch_bank_0
    ch_bos   = ch0 + 512
    ch_wm_0,  ch_wm_1  = ch0 + 513, ch0 + 513 + NE_H
    ch_pr_0,  ch_pr_1  = ch_wm_1,   ch_wm_1 + NE_H
    ch_at_0,  ch_at_1  = ch_pr_1,   ch_pr_1 + NE_H
    ch_sc_0,  ch_sc_1  = ch_at_1,   ch_at_1 + 256
    ch_ca1_0, ch_ca1_1 = ch_sc_1,   ch_sc_1 + 256
    ch_or_0,  ch_or_1  = ch_ca1_1,  ch_ca1_1 + (NE_OR if use_ortho else 0)

    l5_cortex.ch2br[ch0 : ch0 + 256] = 8
    l5_cortex.ch2br[ch_bos] = 8
    l5_cortex.ch2br[ch0 + 256 : ch0 + 512] = 9              # Br 9  : L2/3 Ant Persistent Lexical WM
    l5_cortex.ch2br[ch_wm_0 : ch_at_1] = 10                 # Br 10 : Semantic Hub (SemWM + ATL-Pred + ATL(w_{t-1}))
    l5_cortex.ch2br[ch_sc_0 : ch_ca1_1] = 11                # Br 11 : Lateral Attention (FEF+IOR) + Hippocampal CA1
    if use_ortho:
        # Wire 256 Orthographic Sensory HH cells evenly across Basal Branches 0..3 (64/branch, matching lexical basal!)
        l5_cortex.ch2br[ch_or_0 : ch_or_1] = np.arange(NE_OR, dtype=np.int32) // 64

    # Topographic Hippocampal CA1 -> L5 Branch 11 reinstatement (Marr 1971)
    W_t = np.array(l5_cortex.W_5area, dtype=np.float32).reshape(l5_cortex.p_ltm, l5_cortex.n_pre_5, NE_MC)
    for w_i in range(2, 256):
        mc_mask = C[w_i].reshape(l5_cortex.p_ltm, NE_MC) > 0.5
        W_t[:, ch_ca1_0 + w_i, :] = np.where(mc_mask, 0.065, W_t[:, ch_ca1_0 + w_i, :])
    l5_cortex.W_5area = mx.array(W_t.reshape(-1))
    mx.eval(l5_cortex.W_5area)

    kw = base_kw_exp13_anchor()
    kw.update(
        tau_NMDA_ltm=30.0, dec_cut=6, dec1_amp=1.8, dec2_amp=1.4, tri_amp=1.9, g4_amp=1.8,
        ampa_gain=1.40, nmda_gain=1.50, us_v_half=-16.5, us_v_beta=6.5,
        g_sd_basal=0.074, g_sd_obl=0.092, g_sd_api=0.056,
        # Restored segregated apical couplings so protagonists (Br 9) & Semantic Hub (Br 10) strongly drive Pron1v1!
        g_sd_9=0.056, g_sd_10=0.052, g_sd_11=0.040,
        w_max=0.52, w_max_obl=0.68, w_max_api=0.28,
        I_bg_e=6.80, I_teach=13.8, burst_th=7,
        eta_skip2=0.75, eta_tri=1.60, eta_4g=1.35, eta_distal=3.40,
        exc_spk_scale=0.060, exc_v_scale=0.15, eta_exc=0.003,
        w_conj_to_di=0.055, w_di_to_basal=0.032, tau_GABA_basal=15.0,
        di_fam_gated=True, di_het=True, unk_rel=0.25,
        tri_rule_mode=2, alpha_tri_hebb=0.115,
        ampa_weak_boost=0.80, ampa_weak_K=0.022, nmda_weak_boost=1.60,
        w_prune=0.0015, w_prune_api=0.00030,
        g_ca_bac=args.g_ca_bac,
        eta_min=0.004, cons_tau_s=300.0, cons_inc=0.025,
    )

    last_pred_q = np.zeros(NE_H, dtype=np.float32)
    last_atl_v  = np.zeros(NE_H, dtype=np.float32)
    last_raw_w  = "<eos>"

    def reset_online_state():
        nonlocal last_pred_q, last_atl_v, last_raw_w
        l4.reset_state(reset_alloc=False)
        l23_sheet.reset_state()
        hatl.reset_state(reset_weights=False)
        eater.reset_state(reset_weights=False)
        hipp.reset_state()
        if ortho is not None:
            ortho.reset_state()
        l5_cortex.reset_state(reset_weights=False)
        last_pred_q = np.zeros(NE_H, dtype=np.float32)
        last_atl_v  = np.zeros(NE_H, dtype=np.float32)
        last_raw_w  = "<eos>"

    def run_chunk_exp25(
        word_ids: np.ndarray,
        raw_words: list[str],
        do_learn: bool,
        words_seen: int,
        sacc_gain: float = 0.55,
        g_sem_hub: float = 1.0,
        ca1_gain: float = 1.10,
        ortho_gain: float = args.ortho_gain,
        g_ca_bac_ev: float | None = None,
        random_saccades: bool = False,
    ):
        nonlocal last_pred_q, last_atl_v, last_raw_w
        word_ids = np.asarray(word_ids, dtype=np.int32)
        W = len(word_ids)
        dt = 0.10; n_bins_w = 15; b_steps = 100; pre_start = 2; pre_bins = 8; teach_end = 13
        n_bins_tot = W * n_bins_w
        ds = dev_clock.state(words_seen)

        pw1_arr = np.empty(W, dtype=np.int32)
        pw2_arr = np.empty(W, dtype=np.int32)
        pw3_arr = np.empty(W, dtype=np.int32)
        bos_arr = np.zeros(W, dtype=np.float32)
        prev_raw_list: list[str] = []
        p1, p2, p3 = l5_cortex.prev_word_id, l5_cortex.prev2_word_id, l5_cortex.prev3_word_id
        bos_tr = l5_cortex.bos_trace
        bos_dec = float(np.exp(-(n_bins_w * 0.010) / 0.30))
        prw = last_raw_w
        for wi in range(W):
            pw1_arr[wi] = p1
            pw2_arr[wi] = -1 if (p1 == 1) else p2
            pw3_arr[wi] = -1 if (p1 == 1 or p2 == 1) else p3
            bos_arr[wi] = bos_tr
            prev_raw_list.append(prw)
            wc = int(word_ids[wi])
            p3, p2, p1 = p2, p1, wc
            bos_tr = 1.0 if (wc == 1) else (bos_tr * bos_dec)
            prw = raw_words[wi]
        l5_cortex.prev_word_id, l5_cortex.prev2_word_id, l5_cortex.prev3_word_id = p1, p2, p3
        l5_cortex.bos_trace = bos_tr
        last_raw_w = prw

        W_sens_pre = np.array(hatl.W_sens, dtype=np.float32).reshape(256, NE_H)
        striatal_gains = eater.compute_eat_gains(word_ids, use_striatal_gate=True)
        l4_nov = l4.compute_l4_novelty_gate(word_ids, pw1_arr, pw2_arr)
        # Slightly gentler floor (0.90..1.18) so recurring protagonists (lily/timmy) reliably cross I_CAN & eat_threshold=0.38!
        eat_gains = np.clip(striatal_gains * (0.90 + 0.28 * l4_nov), 0.05, 1.15).astype(np.float32)

        prev_atl_ca3 = np.zeros((W, NE_H), dtype=np.float32)
        for wi in range(W):
            if pw1_arr[wi] > 1:
                prev_atl_ca3[wi] = W_sens_pre[pw1_arr[wi]] * 6.0

        # CONCURRENT Metal Dispatch: L4 + L2/3 Sheet + Hippocampus CA3-CA1 + (optional) Orthographic HH!
        l4_mx = l4.run_chunk(pw1_arr, pw2_arr, pw3_arr, do_learn=do_learn, mat_l4=ds["mat_l4"], n_bins_w=n_bins_w, word_clock=l5_cortex.word_clock, sync=False)
        sh_mx = l23_sheet.run_chunk(word_ids, maturity=ds["mat_l23"], n_bins_w=n_bins_w, pre_bins=pre_bins, teach_end=teach_end, sync=False, ext_word_gain=eat_gains)
        ca1_mx = hipp.run_chunk(word_ids, pw1_arr, pw2_arr, prev_atl_ca3, eat_gains, n_bins_w=n_bins_w, sync=False)
        if ortho is not None:
            or_mx = ortho.run_chunk(prev_raw_list, n_bins_w=n_bins_w, sync=False)
            mx.eval(l4.st, l4_mx, l23_sheet.st, sh_mx, hipp.st, hipp.W_scha, ca1_mx, or_mx)
            or_rates = np.array(or_mx, dtype=np.float32)
        else:
            mx.eval(l4.st, l4_mx, l23_sheet.st, sh_mx, hipp.st, hipp.W_scha, ca1_mx)
            or_rates = None

        l4_rates = np.array(l4_mx, dtype=np.float32)
        sh_flat = np.array(sh_mx, dtype=np.float32).reshape(n_bins_tot, 512)
        ca1_rates = np.array(ca1_mx, dtype=np.float32)

        l5_cortex.conj_tri.alloc_has_unk[:] = l4.alloc_has_unk[:l4.n_post]
        l5_cortex.conj_4g.alloc_has_unk[:] = l4.alloc_has_unk[l4.n_post:]
        recycled_chs = []
        if l4.last_recycled_post: recycled_chs.extend(l5_cortex.ch_tri_0 + cid for cid in l4.last_recycled_post)
        if l4.last_recycled_ant:  recycled_chs.extend(l5_cortex.ch_4g_0 + cid for cid in l4.last_recycled_ant)

        ant_pre = np.clip(np.maximum(0.0, sh_flat.reshape(W, n_bins_w, 512)[:, 2:8, 256:].mean(axis=1) - 2.0) / 12.0, 0.0, 1.3)
        atl_r, wm_r, pred_r = hatl.run_chunk(
            word_ids, pw1_arr, pw2_arr, ant_pre, eat_gains,
            do_learn=do_learn, n_bins_w=n_bins_w, pre_bins=pre_bins, teach_end=teach_end,
            eta_sens=ds["eta_sens_l23"], eta_pred=ds["eta_pred_l5"],
        )

        pred_mean = pred_r.reshape(W, n_bins_w, NE_H)[:, 2:8, :].mean(axis=1)
        atl_post  = atl_r.reshape(W, n_bins_w, NE_H)[:, 8:13, :].mean(axis=1)
        pred_q_causal = np.empty((W, NE_H), dtype=np.float32)
        prev_atl_br10 = np.empty((W, NE_H), dtype=np.float32)
        for wi in range(W):
            if wi == 0:
                pred_q_causal[0] = last_pred_q; prev_atl_br10[0] = last_atl_v
            elif word_ids[wi - 1] == 1:
                pred_q_causal[wi] = 0.0; prev_atl_br10[wi] = 0.0
            else:
                pred_q_causal[wi] = 0.60 * pred_mean[wi - 1] + 0.40 * atl_post[wi - 1]
                prev_atl_br10[wi] = atl_post[wi - 1]
        if word_ids[-1] == 1:
            last_pred_q = np.zeros(NE_H, dtype=np.float32); last_atl_v = np.zeros(NE_H, dtype=np.float32)
        else:
            last_pred_q = (0.60 * pred_mean[-1] + 0.40 * atl_post[-1]).astype(np.float32)
            last_atl_v  = atl_post[-1].astype(np.float32)

        sacc_w, sacc_v = eater.run_saccade_chunk(
            word_ids, eat_gains, pred_q_causal, W_sens_pre,
            eat_threshold=0.38, random_saccades=random_saccades, recency_weight=0.22,
        )

        raw_pre = np.zeros((n_bins_tot, l5_cortex.n_pre_5), dtype=np.float32)
        dec1 = np.exp(-np.arange(n_bins_w, dtype=np.float32) * 10.0 / 90.0) * kw["dec1_amp"]; dec1[6:] = 0.0
        dec2 = np.exp(-np.arange(n_bins_w, dtype=np.float32) * 10.0 / 120.0) * kw["dec2_amp"]; dec2[6:] = 0.0
        dec_sc = np.exp(-np.arange(n_bins_w, dtype=np.float32) * 10.0 / 80.0); dec_sc[6:] = 0.0
        for wi in range(W):
            b0 = wi * n_bins_w
            p1_i, p2_i = int(pw1_arr[wi]), int(pw2_arr[wi])
            if 0 <= p1_i < 256: raw_pre[b0:b0 + n_bins_w, p1_i] = dec1
            if 0 <= p2_i < 256: raw_pre[b0:b0 + n_bins_w, 256 + p2_i] = dec2
            if bos_arr[wi] > 0.05: raw_pre[b0:b0 + 6, ch_bos] = bos_arr[wi] * 1.2
            if g_sem_hub > 0.0 and prev_atl_br10[wi].max() > 2.0:
                av = np.clip(np.maximum(0.0, prev_atl_br10[wi] - 2.0) / 35.0, 0.0, 1.3) * 0.55 * g_sem_hub
                raw_pre[b0:b0 + 6, ch_at_0:ch_at_1] = dec_sc[:6, None] * av[None, :]
            if sacc_gain > 0.0:
                for j in range(2):
                    sw = int(sacc_w[wi, j]); sv = float(sacc_v[wi, j])
                    if sw > 1 and sv > 0.05:
                        raw_pre[b0:b0 + 6, ch_sc_0 + sw] += dec_sc[:6] * sv * sacc_gain
                        if g_sem_hub > 0.0:
                            h_u = W_sens_pre[sw]
                            if h_u.max() > 0.02:
                                raw_pre[b0:b0 + 6, ch_wm_0:ch_wm_1] += (dec_sc[:6, None] * (h_u[None, :] / 0.16) * sv * 0.25 * sacc_gain * g_sem_hub)

        raw_pre[:, l5_cortex.ch_tri_0:l5_cortex.ch_tri_1] = np.clip(l4_rates[:, :l4.n_post] / 60.0, 0.0, 2.0) * kw["tri_amp"]
        raw_pre[:, l5_cortex.ch_4g_0:l5_cortex.ch_4g_1]   = np.clip(l4_rates[:, l4.n_post:] / 50.0, 0.0, 2.0) * kw["g4_amp"]
        raw_pre[:, ch0:ch0 + 256] = np.clip(np.maximum(0.0, sh_flat[:, :256] - 2.0) / 35.0, 0.0, 1.3)
        raw_pre[:, ch0 + 256:ch0 + 512] = np.clip(np.maximum(0.0, sh_flat[:, 256:] - 2.0) / 12.0, 0.0, 1.3)
        if g_sem_hub > 0.0:
            raw_pre[:, ch_wm_0:ch_wm_1] = np.clip(raw_pre[:, ch_wm_0:ch_wm_1] + np.clip(np.maximum(0.0, wm_r - 2.0) / 22.0, 0.0, 1.4) * 0.65 * g_sem_hub, 0.0, 1.5)
            raw_pre[:, ch_pr_0:ch_pr_1] = np.clip(np.maximum(0.0, pred_r - 2.0) / 22.0, 0.0, 1.4) * 0.35 * g_sem_hub
        if ca1_gain > 0.0:
            ca1_3 = (np.clip(ca1_rates / 55.0, 0.0, 1.8) * ca1_gain).reshape(W, n_bins_w, 256)
            ca1_3[:, 6:, :] = 0.0
            raw_pre[:, ch_ca1_0:ch_ca1_1] = ca1_3.reshape(n_bins_tot, 256)
        if use_ortho and or_rates is not None and ortho_gain > 0.0:
            # Stronger gain when pw1 == 0 (<unk> rescue!), gentle morphological support on known words!
            or_3 = (np.clip(or_rates / 65.0, 0.0, 1.6) * ortho_gain).reshape(W, n_bins_w, NE_OR)
            or_3[:, 6:, :] = 0.0
            for wi in range(W):
                if pw1_arr[wi] != 0:
                    or_3[wi] *= 0.35  # light morphological generalization on known words; 1.0x full rescue on <unk>!
            raw_pre[:, ch_or_0:ch_or_1] = or_3.reshape(n_bins_tot, NE_OR)

        delayed_pre = np.empty_like(raw_pre)
        delayed_pre[:2] = l5_cortex.delay_tail_5
        delayed_pre[2:] = raw_pre[:-2]
        l5_cortex.delay_tail_5 = raw_pre[-2:].copy()

        eta_now = 0.020 * (1.35 - 0.35 * ds["mat_l23"]) * ds["l5_basal_mult"]
        eta_dist_eff = kw["eta_distal"] * ds["l5_apical_mult"] / max(0.5, ds["l5_basal_mult"])
        packed = l5_cortex._pack_sparse_active(
            delayed_pre, W, n_bins_w, pre_start, pre_bins, do_learn=do_learn,
            eta_max=eta_now, eta_min=kw["eta_min"], cons_tau_s=kw["cons_tau_s"], cons_inc=kw["cons_inc"],
            di_fam_gated=True, fam_tau_s=600.0, fam_inc=0.18, unk_rel=0.25, di_4g_scale=0.35,
        )
        bin_cnt, bin_ch, bin_br, bin_val, bin_di_drv, w_cnt, w_ch, w_br, w_val, w_eta, w_mat = packed
        targets = C[word_ids]
        bac_use = kw["g_ca_bac"] if g_ca_bac_ev is None else float(g_ca_bac_ev)
        fprm = np.array([
            dt, np.exp(-dt / SYN_PARAMS.tau_AMPA), np.exp(-dt / kw["tau_NMDA_ltm"]), np.exp(-dt / SYN_PARAMS.tau_GABA),
            0.0012 * (512.0 / NE_MC) * kw["pv_scale"], 0.0080 * (128.0 / NI_MC) * kw["pv_scale"],
            kw["I_bg_e"], 0.14, kw["I_teach"], kw["w_max"], kw["eta_tri"], eta_dist_eff,
            kw["ampa_gain"], kw["nmda_gain"], kw["ast_beta"], kw["ast_th_hz"], dt / 1000.0,
            6.0, 0.02, 0.0, kw["eta_exc"], kw["exc_max"], kw["exc_min"],
            kw["us_v_half"], kw["us_v_beta"], kw["soma_v_half"], kw["soma_v_beta"],
            kw["g_sd_basal"], kw["g_sd_obl"], kw["g_sd_api"], kw["w_max_obl"], kw["w_max_api"],
            kw["spk_scale"], kw["i_noise_std"], 1.0, kw["exc_spk_scale"], kw["exc_v_scale"],
            kw["w_conj_to_di"], kw["w_di_to_basal"], np.exp(-dt / kw["tau_GABA_basal"]),
            kw["eta_skip2"], kw["eta_4g"], kw["ampa_weak_boost"], kw["ampa_weak_K"], kw["alpha_tri_hebb"],
            kw["nmda_weak_boost"], kw["w_prune"], 0.05,
            kw["g_sd_9"], 0.006, 1.15, 0.65,
            kw["g_sd_10"], kw["g_sd_11"], kw["w_prune_api"], bac_use,
        ], dtype=np.float32)
        iprm = mx.array(np.array([W, b_steps, n_bins_w, pre_bins, teach_end, int(kw["burst_th"]), pre_start, 2, -1], dtype=np.int32))
        w_out_shape = l5_cortex.W_5area.shape if do_learn else (1,)
        p9_dummy = mx.zeros((1,), dtype=mx.float32)
        out = _LTM13_SEG_KERNEL(
            inputs=[
                l5_cortex.lut, iprm, mx.array(fprm), l5_cortex.mc_st_5, l5_cortex.W_5area, p9_dummy,
                l5_cortex.mc_ibg, l5_cortex.di_prm_het, mx.array(targets),
                mx.array(bin_cnt), mx.array(bin_ch.reshape(-1)), mx.array(bin_br.reshape(-1)), mx.array(bin_val.reshape(-1)), mx.array(bin_di_drv),
                mx.array(w_cnt), mx.array(w_ch.reshape(-1)), mx.array(w_br.reshape(-1)), mx.array(w_val.reshape(-1)), mx.array(w_eta.reshape(-1)), mx.array(w_mat.reshape(-1)),
            ],
            grid=(l5_cortex.p_ltm * TG_MC, 1, 1), threadgroup=(TG_MC, 1, 1),
            template=[("NE_MC", NE_MC), ("NI_MC", NI_MC), ("NI_DEND", NI_DEND), ("TG_MC", TG_MC),
                      ("P_LTM", l5_cortex.p_ltm), ("NPRE", l5_cortex.n_pre_5), ("MAX_ACT", MAX_ACT_BIN), ("MAX_ELIG", MAX_ELIG_W), ("LEARN", 1 if do_learn else 0)],
            output_shapes=[l5_cortex.mc_st_5.shape, w_out_shape, (1,), (W, l5_cortex.n_ltm_e), (W, l5_cortex.n_ltm_e), (W, l5_cortex.n_ltm_e)],
            output_dtypes=[mx.float32] * 6,
        )
        l5_cortex.mc_st_5, W_new, _, pred_spk, teach_spk, _ = out
        if do_learn:
            if recycled_chs:
                m_np = np.ones((1, l5_cortex.n_pre_5, 1), dtype=np.float32)
                m_np[0, recycled_chs, 0] = 0.0
                W_new = (W_new.reshape(l5_cortex.p_ltm, l5_cortex.n_pre_5, NE_MC) * mx.array(m_np)).reshape(-1)
            l5_cortex.W_5area = W_new
        mx.eval(l5_cortex.mc_st_5, l5_cortex.W_5area, pred_spk, teach_spk)
        ps_np = np.array(pred_spk, dtype=np.float32)
        ts_np = np.array(teach_spk, dtype=np.float32)

        if do_learn:
            _, rs = decode_reverse_cosine(ps_np, C)
            eater.update_three_factor_plasticity(word_ids, eat_gains, rs, sacc_w, sacc_v, pred_q_causal, W_sens_pre, eat_threshold=0.38)
            p_a, p_b, p_w = [], [], []
            for wi in range(W):
                obs = int(word_ids[wi])
                if obs <= 1 or eat_gains[wi] < 0.25: continue
                sc = rs[wi].copy(); sc[0] = -1e9; sc[1] = -1e9
                pred_w = int(np.argmax(sc))
                if pred_w > 1 and pred_w != obs and sc[pred_w] > 0.15:
                    p_a.append(pred_w); p_b.append(obs); p_w.append(float(eat_gains[wi]))
            if p_a:
                hatl.run_ripple_replay(np.array(p_a, dtype=np.int32), np.array(p_b, dtype=np.int32), np.array(p_w, dtype=np.float32), eta_rip=ds["eta_rip_l23"])
        return ps_np, ts_np

    # 1. Online Developmental Training
    t0 = time.perf_counter()
    chunk_size = 256
    t_b = t_p = t_f = t_n = 0
    for i in range(0, len(train_ids), chunk_size):
        chunk = train_ids[i:i + chunk_size]
        raw_c = train_raw[i:i + chunk_size]
        _, ts = run_chunk_exp25(chunk, raw_c, do_learn=True, words_seen=i)
        tg = C[chunk] > 0.5
        t_b += int(((ts >= kw["burst_th"]) & tg).sum()); t_p += int(tg.sum())
        t_f += int(((ts >= kw["burst_th"]) & (~tg)).sum()); t_n += int((~tg).sum())
        if (i + len(chunk)) % (20480 if is_80k else 4096) == 0:
            el = time.perf_counter() - t0
            print(f"    ... {i+len(chunk):,}/{n_train:,} words ({(i+len(chunk))/el:.1f} w/s) | L4={l4.n_allocated_post}/{l4.n_allocated_ant} | Ovfl={l5_cortex.overflow_bins}/{l5_cortex.overflow_elig} maxAct={l5_cortex.max_act_seen}")

    t_tr = time.perf_counter() - t0
    wps = len(train_ids) / t_tr
    b_pct = 100.0 * t_b / max(1, t_p)
    fp_pct = 100.0 * t_f / max(1, t_n)
    W_np = np.array(l5_cortex.W_5area, dtype=np.float32).reshape(l5_cortex.p_ltm, l5_cortex.n_pre_5, NE_MC)
    l5_pruned = 100.0 * float((W_np == 0.0).mean())
    print(
        f"  Training done: {len(train_ids):,} words in {t_tr:.1f}s ({wps:.1f} w/s) | "
        f"Burst={b_pct:.2f}%/FP={fp_pct:.5f}% | L4={l4.n_allocated_post}/{l4.n_allocated_ant} | "
        f"L5 Pruned={l5_pruned:.1f}% | Ovfl={l5_cortex.overflow_bins}/{l5_cortex.overflow_elig} maxAct={l5_cortex.max_act_seen}"
    )

    # 2. 100% Order-Invariant Evaluation + Known-vs-<unk> Context Breakdown!
    eos_id = w2i["<eos>"]
    amap = l4.post_alloc_map
    ext_names = list(dict.fromkeys(list(COMMON_NAMES) + ["timmy", "tim", "tom", "sam", "max", "ben", "lily", "mia", "lucy", "anna", "emma"]))
    name_ids = [w2i[w] for w in ext_names if w in w2i]
    wc_frozen = l5_cortex.word_clock

    def eval_arm(tag: str, sacc_gain: float = 0.55, g_sem_hub: float = 1.0, ca1_gain: float = 1.10, ortho_gain: float = args.ortho_gain, g_ca_bac_ev: float | None = None, rand_sacc: bool = False) -> dict:
        reset_online_state()
        assert l5_cortex.word_clock == wc_frozen
        t_ev = time.perf_counter()
        all_rate = []
        for i in range(0, len(eval_ids), chunk_size):
            ps, _ = run_chunk_exp25(
                eval_ids[i:i + chunk_size], eval_raw[i:i + chunk_size], do_learn=False, words_seen=n_train,
                sacc_gain=sacc_gain, g_sem_hub=g_sem_hub, ca1_gain=ca1_gain, ortho_gain=ortho_gain,
                g_ca_bac_ev=g_ca_bac_ev, random_saccades=rand_sacc,
            )
            _, rs = decode_reverse_cosine(ps, C)
            all_rate.append(rs)
        ev_wps = len(eval_ids) / (time.perf_counter() - t_ev)
        rs_all = np.concatenate(all_rate, axis=0)

        t1_l, t5_l, nll_l, kt_nll = [], [], [], []
        kn_t1, kn_nll, unk_t1, unk_nll = [], [], [], []
        pron_pair_l, pron_pair_m, pron_pair_f, pron_cued_l, pron_uncued_l, name_l = [], [], [], [], [], []
        w_he, w_she = w2i.get("he", -1), w2i.get("she", -1)
        w_his, w_him, w_her = w2i.get("his", -1), w2i.get("him", -1), w2i.get("her", -1)
        m_cues = {w2i[w] for w in ("timmy", "boy") if w in w2i}
        f_cues = {w2i[w] for w in ("lily", "girl") if w in w2i}
        seen_story = set(); last_nm = {}
        for t in range(1, len(eval_ids)):
            wid = int(eval_ids[t])
            if wid == eos_id: last_nm.clear(); seen_story.clear(); continue
            if wid == 0: continue
            sc = rs_all[t].copy(); sc[0] = -1e9
            better = int(np.sum(sc[1:] > sc[wid]))
            tied = int(np.sum(sc[1:] == sc[wid])) - 1
            rk = 1.0 + better + 0.5 * max(0, tied)
            hit1 = 1.0 if rk <= 1.0 else 0.0
            t1_l.append(hit1); t5_l.append(1.0 if rk <= 5.0 else 0.0)
            rs_v = np.maximum(rs_all[t, 1:], 0.0) + 0.015
            nll = -float(np.log(rs_v[wid - 1] / rs_v.sum()))
            nll_l.append(nll)
            p1, p2 = int(eval_ids[t - 1]), (int(eval_ids[t - 2]) if t >= 2 else -1)
            if p1 > 1 and p2 > 1 and ((p1, p2) in amap): kt_nll.append(nll)
            if p1 == 0 or p2 == 0:
                unk_t1.append(hit1); unk_nll.append(nll)
            else:
                kn_t1.append(hit1); kn_nll.append(nll)
            tgt_sc = cmp_sc = None; is_male_p = None
            if wid == w_he and w_she >= 0: tgt_sc, cmp_sc, is_male_p = float(sc[w_he]), float(sc[w_she]), True
            elif wid == w_she and w_he >= 0: tgt_sc, cmp_sc, is_male_p = float(sc[w_she]), float(sc[w_he]), False
            elif wid == w_his and w_her >= 0: tgt_sc, cmp_sc, is_male_p = float(sc[w_his]), float(sc[w_her]), True
            elif wid == w_him and w_her >= 0: tgt_sc, cmp_sc, is_male_p = float(sc[w_him]), float(sc[w_her]), True
            elif wid == w_her and w_his >= 0:
                nxt_w = vocab[int(eval_ids[t + 1])] if t + 1 < len(eval_ids) else "<eos>"
                is_obj = nxt_w in ("<eos>", "and", "to", "in", "on", "with", "that", "was", "so", "for", "at", "up", "away", "out", "down")
                cmp_id = w_him if (is_obj and w_him >= 0) else w_his
                tgt_sc, cmp_sc, is_male_p = float(sc[w_her]), float(sc[cmp_id]), False
            if tgt_sc is not None:
                ok = 1.0 if tgt_sc > cmp_sc else (0.5 if tgt_sc == cmp_sc else 0.0)
                pron_pair_l.append(ok)
                if is_male_p: pron_pair_m.append(ok)
                else: pron_pair_f.append(ok)
                has_m = bool(seen_story & m_cues); has_f = bool(seen_story & f_cues)
                if has_m ^ has_f: pron_cued_l.append(ok)
                else: pron_uncued_l.append(ok)
            seen_story.add(wid)
            if wid in name_ids:
                if wid in last_nm and (t - last_nm[wid]) >= 10:
                    oth = [j for j in name_ids if j != wid]
                    name_l.append(float((np.sum(sc[wid] > sc[oth]) + 0.5 * np.sum(sc[wid] == sc[oth])) / len(oth)))
                last_nm[wid] = t

        f_rare = [n for n in ("mia", "anna", "lucy") if n in w2i][:2]
        m_rare = [n for n in ("sam", "jack", "tom", "max") if n in w2i][:2]
        frames = [
            ("once upon a time there was a little {role} named {nm} went to the park and", ("she", "he")),
            ("once upon a time there was a little {role} named {nm} was so happy that",    ("she", "he")),
            ("one day {nm} went to the park and played with",                              ("her", "his")),
            ("one day {nm} saw a big dog and",                                             ("she", "he")),
            ("{nm} was very happy and",                                                    ("she", "he")),
            ("{nm} played with",                                                           ("her", "his")),
        ]
        rx_l, rx_m = [], []
        for tmpl, (fp, mp) in frames:
            for nm_i in range(min(len(f_rare), len(m_rare))):
                for nm, role, tgt_w, opp_w in [(f_rare[nm_i], "girl", fp, mp), (m_rare[nm_i], "boy", mp, fp)]:
                    ws_p = tmpl.format(role=role, nm=nm).split() + [tgt_w]
                    toks = [w2i.get(w, 0) for w in ws_p]
                    reset_online_state()
                    ps_r, _ = run_chunk_exp25(
                        np.array([eos_id] + toks, dtype=np.int32), ["<eos>"] + ws_p, do_learn=False, words_seen=n_train,
                        sacc_gain=sacc_gain, g_sem_hub=g_sem_hub, ca1_gain=ca1_gain, ortho_gain=ortho_gain,
                        g_ca_bac_ev=g_ca_bac_ev, random_saccades=rand_sacc,
                    )
                    _, rs_r = decode_reverse_cosine(ps_r, C)
                    s_t = float(rs_r[-1, w2i[tgt_w]]); s_o = float(rs_r[-1, w2i[opp_w]])
                    rx_l.append(1.0 if s_t > s_o else (0.5 if s_t == s_o else 0.0))
                    rx_m.append(s_t - s_o)

        res = dict(
            tag=tag, top1=round(100.0 * float(np.mean(t1_l)), 2), top5=round(100.0 * float(np.mean(t5_l)), 2),
            lin_ppl=round(float(np.exp(np.mean(nll_l))), 2),
            kt_ppl=round(float(np.exp(np.mean(kt_nll))) if kt_nll else 0.0, 2),
            known_ctx_t1=round(100.0 * float(np.mean(kn_t1)) if kn_t1 else 0.0, 2),
            known_ctx_ppl=round(float(np.exp(np.mean(kn_nll))) if kn_nll else 0.0, 2),
            unk_ctx_t1=round(100.0 * float(np.mean(unk_t1)) if unk_t1 else 0.0, 2),
            unk_ctx_ppl=round(float(np.exp(np.mean(unk_nll))) if unk_nll else 0.0, 2),
            pron_1v1=round(100.0 * float(np.mean(pron_pair_l)), 1),
            pron_bal=round(50.0 * (float(np.mean(pron_pair_m)) + float(np.mean(pron_pair_f))), 1),
            pron_cued=round(100.0 * float(np.mean(pron_cued_l)), 1),
            pron_uncued=round(100.0 * float(np.mean(pron_uncued_l)), 1),
            rare_xfer=round(100.0 * float(np.mean(rx_l)), 1),
            rare_margin=round(float(np.mean(rx_m)), 3),
            name_auc=round(100.0 * float(np.mean(name_l)) if name_l else 0.0, 1),
            eval_wps=round(ev_wps, 1),
        )
        print(
            f"  [{tag:28s}] T1={res['top1']:5.2f}% T5={res['top5']:5.2f}% LinPPL={res['lin_ppl']:5.2f} KT={res['kt_ppl']:5.2f} | "
            f"Kn={res['known_ctx_t1']:5.2f}%/{res['known_ctx_ppl']:5.2f} Unk={res['unk_ctx_t1']:5.2f}%/{res['unk_ctx_ppl']:5.2f} | "
            f"Pron={res['pron_1v1']:5.1f}% (Cu={res['pron_cued']:4.1f}% Un={res['pron_uncued']:4.1f}%) | Rare={res['rare_xfer']:5.1f}% | Nm={res['name_auc']:4.1f}%"
        )
        return res

    print(f"\n  --- End-to-End {args.scale.upper()}/2.5k Evaluation & Causal Ablations ({arm_tag}) ---")
    evals = {}
    evals["full"]       = eval_arm(f"{arm_tag}-Full")
    evals["no_bac"]     = eval_arm("Silence Calibrated BAC Ca2+", g_ca_bac_ev=0.0)
    evals["no_ca1"]     = eval_arm("Silence Hippocampal CA1", ca1_gain=0.0)
    evals["no_sem_hub"] = eval_arm("Silence Br10 SemHub", g_sem_hub=0.0)
    if use_ortho:
        evals["no_ortho"] = eval_arm("Silence 256-HH OrthoSensory", ortho_gain=0.0)

    out = dict(
        experiment=f"Exp25_{arm_tag}_{args.scale}",
        n_neurons=n_total, use_ortho=use_ortho, g_ca_bac=args.g_ca_bac,
        ceilings=ceil,
        train_wps=round(wps, 1), burst_pct=round(b_pct, 2), fp_pct=round(fp_pct, 5),
        l4_post_mat=l4.n_allocated_post, l4_ant_mat=l4.n_allocated_ant, l5_pruned_pct=round(l5_pruned, 1),
        ovfl_bins=l5_cortex.overflow_bins, ovfl_words=l5_cortex.overflow_elig, max_act=l5_cortex.max_act_seen,
        evals=evals,
    )
    os.makedirs("results", exist_ok=True)
    path = f"results/step2_exp25_{arm_tag.lower()}_{args.scale}.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
