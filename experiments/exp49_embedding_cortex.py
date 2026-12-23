"""Experiment 49: the Exp 24 cortex with codes in place of word identity (pre-registered in docs/EVIDENCE.md).

Every position t carries a key k_t and a code a_t (256 non-negative values) instead of a word ID:
  key  0 = <unk>, 1 = <eos>, > 1 = a real word (identity mode: its ID; embedding mode: its most active code channel)
  code identity mode: one-hot word ID (must reproduce Exp 24 bit for bit, check I1)
       embedding mode: channel 0 = <unk>, 1 = <eos>, 2..255 = the feature layer's response to the word's GloVe pools
Each area reads codes ("the word is x" -> a_t[x], "the row for this word" -> sum_f a_t[f] row[f], a per-word
update -> a per-channel update scaled by a_t[f]); L4's new-detector creation and the FEF buffer use keys.

Usage:
  PYTHONPATH=.:src python -u experiments/exp49_embedding_cortex.py --mode identity --scale 16k
  PYTHONPATH=.:src python -u experiments/exp49_embedding_cortex.py --mode glove --scale 16k
"""

import argparse
import json
import os
import time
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
from hh_cortex_lm.cortex_5area import (
    FiveAreaHHCortex,
    _LTM13_SEG_KERNEL,
    NE_MC, NI_MC, NI_DEND, TG_MC,
)
import hh_cortex_lm.cortex_5area as c5
from hh_cortex_lm.neurons import SYN_PARAMS
from hh_cortex_lm.checkpoint import save_modules

N_OUT_CELLS = 50 * 64   # L5 minicolumns 0-49 x 64 cells: the embedding-mode output pools (embedding_codec.py)
from experiments.exp01_stm_ltm_plasticity import load_tinystories, COMMON_NAMES
from experiments.exp04_code_sparsity_graded import decode_reverse_cosine
from experiments.exp08_disjoint_calibrated_hh import build_disjoint_minicolumn_code
from experiments.exp10_thermometer_stm_16k import compute_exact_ceilings
from experiments.exp11_4area_conjunctive_hh import compute_trigram_ceiling
from experiments.exp14_calibrated_sst_consolidation import base_kw_exp13_anchor
from experiments.exp18_unified_morphogen_spines import PROBE_PASSAGE


def onehot_codes(ids: np.ndarray, n: int = 256) -> np.ndarray:
    ids = np.asarray(ids)
    out = np.zeros((len(ids), n), dtype=np.float32)
    ok = ids >= 0
    out[np.nonzero(ok)[0], ids[ok]] = 1.0
    return out


def rel_code(c: np.ndarray) -> np.ndarray:
    """L4's spines read each code relative to its most active channel (revision R1 in docs/EVIDENCE.md): a detector
    keyed on a word's most active channel gets the full drive, as with a one-hot code (for which this is the identity)."""
    peak = c.max(axis=1, keepdims=True)
    return np.where(peak > 0, c / np.where(peak > 0, peak, 1.0), 0.0).astype(np.float32)


class IdentityCodec:
    """a_t = one-hot word ID, output = Exp 24's disjoint word code C (check I1: must reproduce Exp 24 exactly)."""

    def __init__(self, C: np.ndarray):
        self.C = C

    def reset_state(self):
        pass

    def encode(self, word_ids, do_learn: bool):
        ids = np.asarray(word_ids, dtype=np.int32)
        return ids, onehot_codes(ids)

    def targets(self, word_ids):
        return self.C[word_ids]

    def scores(self, ps_np):
        return decode_reverse_cosine(ps_np, self.C)[1]

    def embedding_scores(self, ps_all, eval_ids) -> dict:
        return {}

    def key_name(self, key: int, vocab) -> str:
        return vocab[key]

    def reward_signals(self, ps_np, word_ids, keys):
        return self.scores(ps_np), None

    def replay_pairs(self, ps_np, rs, word_ids, keys, c_cur, eat_gains):
        p_a, p_b, p_w = [], [], []
        for wi in range(len(word_ids)):
            obs = int(word_ids[wi])
            if obs <= 1 or eat_gains[wi] < 0.25:
                continue
            sc = rs[wi].copy(); sc[0] = -1e9; sc[1] = -1e9
            pred_w = int(np.argmax(sc))
            if pred_w > 1 and pred_w != obs and sc[pred_w] > 0.15:
                p_a.append(pred_w); p_b.append(obs); p_w.append(float(eat_gains[wi]))
        if not p_a:
            return None
        return onehot_codes(p_a), onehot_codes(p_b), np.array(p_w, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", choices=("16k", "80k"), default="16k")
    ap.add_argument("--g-ca-bac", type=float, default=0.006)
    ap.add_argument("--ca1-init", type=float, default=0.065)
    ap.add_argument("--ca1-gain", type=float, default=1.10)
    ap.add_argument("--save-weights", metavar="PATH", help="write the trained state to this .npz right after training")
    ap.add_argument("--mode", choices=("identity", "glove"), default="glove")
    ap.add_argument("--n-train", type=int, help="shorten training (validation runs)")
    ap.add_argument("--n-eval", type=int, help="shorten evaluation (validation runs)")
    ap.add_argument("--out", help="results JSON path")
    ap.add_argument("--save-ps", metavar="PATH",
                    help="write the full arm's L5 output-pool spike counts on the evaluation split, and on a calibration "
                         "pass over the last 2,000 training words (no learning), to this .npz (Exp 49 readouts M and A)")
    args = ap.parse_args()

    if args.mode == "glove":
        # Codes spread each word over ~14 channels, so more presynaptic channels are active per L5 bin than with word
        # IDs. Larger buffers (fits the 32 KB local memory) so no input is dropped; identity mode keeps Exp 24's sizes.
        c5.MAX_ACT_BIN, c5.MAX_ELIG_W = 512, 512

    is_80k = (args.scale == "80k")
    n_train, n_eval = (80000, 2500) if is_80k else (16000, 2500)
    p_post, p_ant = (96, 64) if is_80k else (64, 48)
    crit_l4, crit_l23_s, crit_l23_e = (10000, 2500, 22000) if is_80k else (4000, 1000, 8000)
    n_total = 3840 + 360 + 40 + 640 + 5376 + (p_post + p_ant) * 80

    print("=" * 144)
    print(f"EXP 49 [{args.mode}] ({args.scale.upper()}): LATERAL ATTENTION + SEGREGATED 12-BR APICAL + BAC Ca2+ + CA3-CA1 HIPPOCAMPUS ({n_total:,} HH/PV/DI)")
    print("=" * 144)

    ids, vocab, w2i = load_tinystories(max_tokens=n_train + n_eval, vocab_size=256)
    train_ids, eval_ids = ids[:n_train], ids[n_train:]
    # Validation runs: same corpus, vocabulary and split, truncated (ceilings below then use the truncated split)
    train_ids, eval_ids = train_ids[:args.n_train or n_train], eval_ids[:args.n_eval or n_eval]
    n_train, n_eval = len(train_ids), len(eval_ids)
    ceil = compute_exact_ceilings(train_ids, eval_ids, len(vocab), w2i["<eos>"])
    ceil.update(compute_trigram_ceiling(train_ids, eval_ids, len(vocab), w2i["<eos>"]))
    print(
        f"  Corpus: {n_train:,} train + {n_eval:,} eval | "
        f"Bigram: T1={ceil['bigram_top1_pct']}% PPL={ceil['bigram_ppl']} | "
        f"Trigram: T1={ceil['trigram_top1_pct']}% PPL={ceil['trigram_ppl']} | "
        f"g_ca_bac={args.g_ca_bac} ca1_init={args.ca1_init}\n"
    )

    seed = 7
    l4 = L4MorphogenGranularSheet(p_post=p_post, p_ant=p_ant, dt=0.10, seed=seed + 101, use_l4_morphogens=True, crit_words=crit_l4)
    l23_sheet = MorphogenCorticalSheet(vocab_size=256, p_col=16, n_grp=32, dt=0.10, seed=seed, use_morphogens=True, use_critical_period=True)
    hatl = HierarchicalATL96(vocab_size=256, n_ant_ch=256, dt=0.10, seed=seed + 12)
    eater = ActiveWordEater(vocab_size=256, n_concept=NE_H, dt=0.10, seed=seed + 21)
    hipp = HippocampalCA3CA1(vocab_size=256, n_concept=NE_H, dt=0.10, seed=seed + 24)
    dev_clock = LaminarDevelopmentalClock(staggered=True, crit_l4=crit_l4, crit_l23_start=crit_l23_s, crit_l23_end=crit_l23_e)

    # Extra channels beyond legacy 256+96:
    #   256 (L2/3 Ant) + 96 (SemWM) + 96 (ATL-Pred) + 96 (ATL(w_{t-1}) immediate class) + 256 (FEF) + 256 (CA1 Episodic)
    #   Total bank = 512 (L2/3 sheet) + 1 (BOS) + 288 (SemHub) + 512 (FEF+CA1) = 1313 -> extra_stm_ch = 1056!
    l5_cortex = FiveAreaHHCortex(
        vocab_size=256, p_ltm=64, dt=0.10, seed=seed,
        use_stm=False, use_conj_tri=True, use_conj_4g=True, use_semantic=False,
        allow_unk_conj=True, allow_bos=True, use_item256=True, boundary_circuit=True,
        p_tri_mc=p_post, p_4g_mc=p_ant, structural_conj=True, w_nascent_tri=1.00, w_nascent_4g=0.50,
        extra_stm_ch=1056, n_branches=12,
    )
    C, mc_ibg = build_disjoint_minicolumn_code(256, p_ltm=64, hetero_span=0.85, seed=seed)
    if args.mode == "identity":
        codec = IdentityCodec(C)
    else:
        # No lexicon: the word code's per-cell excitability ladder (which tied each minicolumn's level to the word code's
        # layout) is replaced by its small per-cell noise alone, so every GloVe-dimension pool is equally excitable.
        from hh_cortex_lm.embedding_codec import GloveCodec
        codec = GloveCodec(vocab, train_ids, seed=seed + 49, scale=args.scale)
        mc_ibg = codec.flat_background(mc_ibg, l5_cortex.p_ltm, NE_MC, NI_MC)
        C = None
    l5_cortex.word_ltm_codes = C if C is not None else np.zeros((256, l5_cortex.n_ltm_e), dtype=np.float32)
    l5_cortex.mc_ibg = mx.array(mc_ibg)
    l5_cortex.reset_state(reset_weights=True)

    # Physically Segregated 12-Branch Apical Wiring (ZERO cross-interference between Lexical, Semantic & Episodic!):
    ch0 = l5_cortex.ch_bank_0
    ch_bos   = ch0 + 512
    ch_wm_0,  ch_wm_1  = ch0 + 513, ch0 + 513 + NE_H        # L2/3 SemWM-96          -> Branch 10
    ch_pr_0,  ch_pr_1  = ch_wm_1,   ch_wm_1 + NE_H          # L5-Ant ATL-Pred-96     -> Branch 10
    ch_at_0,  ch_at_1  = ch_pr_1,   ch_pr_1 + NE_H          # L2/3 ATL(w_{t-1})      -> Branch 10
    ch_sc_0,  ch_sc_1  = ch_at_1,   ch_at_1 + 256           # Lateral FEF Saccades   -> Branch 11
    ch_ca1_0, ch_ca1_1 = ch_sc_1,   ch_sc_1 + 256           # Hippocampal CA1        -> Branch 11

    l5_cortex.ch2br[ch0 : ch0 + 256] = 8                    # L2/3 Post/Mid associative -> Branch 8
    l5_cortex.ch2br[ch_bos] = 8
    l5_cortex.ch2br[ch0 + 256 : ch0 + 512] = 9              # L2/3 Ant Persistent Lex   -> Branch 9 (SEGREGATED!)
    l5_cortex.ch2br[ch_wm_0 : ch_at_1] = 10                 # Semantic Hub (288 ch)     -> Branch 10 (SEGREGATED!)
    l5_cortex.ch2br[ch_sc_0 : ch_ca1_1] = 11                # FEF + CA1 Episodic (512)  -> Branch 11 (SEGREGATED!)

    # Initialize canonical topographic Hippocampal CA1 -> L5 Branch 11 reinstatement (Marr 1971: CA1[w] -> L5 assembly C[w]!)
    if args.ca1_init > 0.0 and args.mode == "identity":   # a word prior: off in embedding mode
        W_t = np.array(l5_cortex.W_5area, dtype=np.float32).reshape(l5_cortex.p_ltm, l5_cortex.n_pre_5, NE_MC)
        for w_i in range(2, 256):
            mc_mask = C[w_i].reshape(l5_cortex.p_ltm, NE_MC) > 0.5
            W_t[:, ch_ca1_0 + w_i, :] = np.where(mc_mask, args.ca1_init, W_t[:, ch_ca1_0 + w_i, :])
        l5_cortex.W_5area = mx.array(W_t.reshape(-1))
        mx.eval(l5_cortex.W_5area)

    kw = base_kw_exp13_anchor()
    kw.update(
        tau_NMDA_ltm=30.0, dec_cut=6, dec1_amp=1.8, dec2_amp=1.4, tri_amp=1.9, g4_amp=1.8,
        ampa_gain=1.40, nmda_gain=1.50, us_v_half=-16.5, us_v_beta=6.5,
        g_sd_basal=0.074, g_sd_obl=0.092, g_sd_api=0.056,
        g_sd_9=0.036, g_sd_10=0.036, g_sd_11=0.032,  # Segregated apical axial couplings!
        w_max=0.52, w_max_obl=0.68, w_max_api=0.28,
        I_bg_e=6.80, I_teach=13.8, burst_th=7,
        eta_skip2=0.75, eta_tri=1.60, eta_4g=1.35, eta_distal=3.20,
        exc_spk_scale=0.060, exc_v_scale=0.15, eta_exc=0.003,
        w_conj_to_di=0.055, w_di_to_basal=0.032, tau_GABA_basal=15.0,
        di_fam_gated=True, di_het=True, unk_rel=0.25,
        tri_rule_mode=2, alpha_tri_hebb=0.115,
        ampa_weak_boost=0.80, ampa_weak_K=0.022, nmda_weak_boost=1.60,
        w_prune=0.0015, w_prune_api=0.00030,  # Apical microglia threshold keeps sparse semantic/episodic synapses alive!
        g_ca_bac=args.g_ca_bac,
        eta_min=0.004, cons_tau_s=300.0, cons_inc=0.025,
    )

    # Strictly causal previous-trial semantic states carried across chunk boundaries (t <= 0 ms!)
    last_pred_q = np.zeros(NE_H, dtype=np.float32)
    last_atl_v  = np.zeros(NE_H, dtype=np.float32)
    hist_codes = np.zeros((3, 256), dtype=np.float32)   # codes of w_{t-1}, w_{t-2}, w_{t-3}, carried like L5's prev IDs

    def reset_online_state():
        nonlocal last_pred_q, last_atl_v, hist_codes
        hist_codes = np.zeros((3, 256), dtype=np.float32)
        codec.reset_state()
        l4.reset_state(reset_alloc=False)
        l23_sheet.reset_state()
        hatl.reset_state(reset_weights=False)
        eater.reset_state(reset_weights=False)
        hipp.reset_state()
        l5_cortex.reset_state(reset_weights=False)
        last_pred_q = np.zeros(NE_H, dtype=np.float32)
        last_atl_v  = np.zeros(NE_H, dtype=np.float32)

    def run_chunk_exp24(
        word_ids: np.ndarray,
        do_learn: bool,
        words_seen: int,
        l4_to_l23_on: bool = True,
        sacc_gain: float = 0.55,
        g_sem_hub: float = 1.0,
        g_l5_fb: float = 0.35,
        ca1_gain: float = 1.10,
        g_ca_bac_eval: float | None = None,
        random_saccades: bool = False,
        return_sacc: bool = False,
    ):
        nonlocal last_pred_q, last_atl_v, hist_codes
        word_ids = np.asarray(word_ids, dtype=np.int32)
        W = len(word_ids)
        # Keys (flags + discrete keys) and codes replace word IDs from here on; word_ids is used only for the teaching target.
        keys, c_cur = codec.encode(word_ids, do_learn=do_learn)
        dt = 0.10; n_bins_w = 15; b_steps = 100; pre_start = 2; pre_bins = 8; teach_end = 13
        n_bins_tot = W * n_bins_w
        ds = dev_clock.state(words_seen)

        pw1_arr = np.empty(W, dtype=np.int32)
        pw2_arr = np.empty(W, dtype=np.int32)
        pw3_arr = np.empty(W, dtype=np.int32)
        bos_arr = np.zeros(W, dtype=np.float32)
        p1, p2, p3 = l5_cortex.prev_word_id, l5_cortex.prev2_word_id, l5_cortex.prev3_word_id
        bos_tr = l5_cortex.bos_trace
        bos_dec = float(np.exp(-(n_bins_w * 0.010) / 0.30))
        c_p1 = np.zeros((W, 256), dtype=np.float32)
        c_p2 = np.zeros((W, 256), dtype=np.float32)
        c_p3 = np.zeros((W, 256), dtype=np.float32)
        h1, h2, h3 = hist_codes
        for wi in range(W):
            pw1_arr[wi] = p1
            pw2_arr[wi] = -1 if (p1 == 1) else p2
            pw3_arr[wi] = -1 if (p1 == 1 or p2 == 1) else p3
            c_p1[wi] = h1
            if p1 != 1: c_p2[wi] = h2
            if p1 != 1 and p2 != 1: c_p3[wi] = h3
            bos_arr[wi] = bos_tr
            wc = int(keys[wi])
            p3, p2, p1 = p2, p1, wc
            h3, h2, h1 = h2, h1, c_cur[wi]
            bos_tr = 1.0 if (wc == 1) else (bos_tr * bos_dec)
        hist_codes = np.stack([h1, h2, h3]).astype(np.float32)
        l5_cortex.prev_word_id, l5_cortex.prev2_word_id, l5_cortex.prev3_word_id = p1, p2, p3
        l5_cortex.bos_trace = bos_tr

        # Snapshot pre-chunk W_sens BEFORE learning (eliminates intra-chunk lookahead, GPT-6.3 Bug 2.2!)
        W_sens_pre = np.array(hatl.W_sens, dtype=np.float32).reshape(256, NE_H)

        # 1. Lateral Thalamic/Striatal Input Gate x L4->L2/3 Structural Novelty (ONLY gates L2/3 & CA3-CA1, never L4/L5 syntax!)
        striatal_gains = eater.compute_eat_gains(keys, use_striatal_gate=True, codes=c_cur)
        l4_nov = l4.compute_l4_novelty_gate(keys, pw1_arr, pw2_arr)
        eat_gains = np.clip(striatal_gains * (0.86 + 0.28 * l4_nov), 0.05, 1.15).astype(np.float32) if l4_to_l23_on else striatal_gains

        # Strictly causal previous-word semantic cue for Hippocampal CA3 (uses W_sens_pre[pw1] = strictly before word w!)
        prev_atl_ca3 = np.zeros((W, NE_H), dtype=np.float32)
        for wi in range(W):
            if pw1_arr[wi] > 1:
                prev_atl_ca3[wi] = (c_p1[wi] @ W_sens_pre) * 6.0

        # 2. CONCURRENT Metal Dispatch: L4 Granular Sheet + L2/3 Morphogen Sheet + Hippocampal CA3-CA1!
        l4_mx = l4.run_chunk(
            pw1_arr, pw2_arr, pw3_arr, do_learn=do_learn,
            mat_l4=ds["mat_l4"], n_bins_w=n_bins_w, word_clock=l5_cortex.word_clock, sync=False,
            codes=(rel_code(c_p1), rel_code(c_p2), rel_code(c_p3)),
        )
        sh_mx = l23_sheet.run_chunk(
            keys, maturity=ds["mat_l23"], n_bins_w=n_bins_w,
            pre_bins=pre_bins, teach_end=teach_end, sync=False, ext_word_gain=eat_gains, codes=c_cur,
        )
        ca1_mx = hipp.run_chunk(
            keys, pw1_arr, pw2_arr, prev_atl_ca3, eat_gains, n_bins_w=n_bins_w, sync=False,
            codes=(c_cur, c_p1, c_p2),
        )
        mx.eval(l4.st, l4_mx, l23_sheet.st, sh_mx, hipp.st, hipp.W_scha, ca1_mx)
        l4_rates = np.array(l4_mx, dtype=np.float32)
        sh_flat = np.array(sh_mx, dtype=np.float32).reshape(n_bins_tot, 512)
        ca1_rates = np.array(ca1_mx, dtype=np.float32)

        l5_cortex.conj_tri.alloc_has_unk[:] = l4.alloc_has_unk[:l4.n_post]
        l5_cortex.conj_4g.alloc_has_unk[:] = l4.alloc_has_unk[l4.n_post:]
        recycled_chs = []
        if l4.last_recycled_post:
            recycled_chs.extend(l5_cortex.ch_tri_0 + cid for cid in l4.last_recycled_post)
        if l4.last_recycled_ant:
            recycled_chs.extend(l5_cortex.ch_4g_0 + cid for cid in l4.last_recycled_ant)

        # 3. Fused L2/3 Paradigmatic ATL-96 + SemWM-96 & L5-Ant ATL-Pred-96 (reduced 0.40x lexical shortcut!)
        ant_pre = np.clip(np.maximum(0.0, sh_flat.reshape(W, n_bins_w, 512)[:, 2:8, 256:].mean(axis=1) - 2.0) / 12.0, 0.0, 1.3)
        atl_r, wm_r, pred_r = hatl.run_chunk(
            keys, pw1_arr, pw2_arr, ant_pre, eat_gains,
            do_learn=do_learn, n_bins_w=n_bins_w, pre_bins=pre_bins, teach_end=teach_end,
            eta_sens=ds["eta_sens_l23"], eta_pred=ds["eta_pred_l5"], codes=(c_cur, c_p1, c_p2),
        )

        # 4. Strictly Causal Continuous-Time FEF/Pulvinar + Potassium IOR Saccades (uses PRECEDING trial query t <= 0 ms!)
        #    Note: pred_q_cur[wi] is built strictly from preceding trial's ATL-Pred & ATL-96 (zero within-trial time travel!)
        pred_mean = pred_r.reshape(W, n_bins_w, NE_H)[:, 2:8, :].mean(axis=1)
        atl_post  = atl_r.reshape(W, n_bins_w, NE_H)[:, 8:13, :].mean(axis=1)
        pred_q_causal = np.empty((W, NE_H), dtype=np.float32)
        prev_atl_br10 = np.empty((W, NE_H), dtype=np.float32)
        for wi in range(W):
            if wi == 0:
                pred_q_causal[0] = last_pred_q
                prev_atl_br10[0] = last_atl_v
            else:
                if keys[wi - 1] == 1:
                    pred_q_causal[wi] = 0.0
                    prev_atl_br10[wi] = 0.0
                else:
                    pred_q_causal[wi] = 0.60 * pred_mean[wi - 1] + 0.40 * atl_post[wi - 1]
                    prev_atl_br10[wi] = atl_post[wi - 1]
        if keys[-1] == 1:
            last_pred_q = np.zeros(NE_H, dtype=np.float32)
            last_atl_v  = np.zeros(NE_H, dtype=np.float32)
        else:
            last_pred_q = (0.60 * pred_mean[-1] + 0.40 * atl_post[-1]).astype(np.float32)
            last_atl_v  = atl_post[-1].astype(np.float32)

        sacc_w, sacc_v = eater.run_saccade_chunk(
            keys, eat_gains, pred_q_causal, W_sens_pre,
            eat_threshold=0.45, random_saccades=random_saccades, recency_weight=0.22, codes=c_cur, keys=keys,
        )
        sacc_c = eater.last_sacc_codes   # (W, 2, 256) codes of the re-foveated words

        # 5. Assemble delayed presynaptic stream -> Segregated 12-Branch L5-Post!
        raw_pre = np.zeros((n_bins_tot, l5_cortex.n_pre_5), dtype=np.float32)
        dec1 = np.exp(-np.arange(n_bins_w, dtype=np.float32) * 10.0 / 90.0) * kw["dec1_amp"]; dec1[6:] = 0.0
        dec2 = np.exp(-np.arange(n_bins_w, dtype=np.float32) * 10.0 / 120.0) * kw["dec2_amp"]; dec2[6:] = 0.0
        dec_sc = np.exp(-np.arange(n_bins_w, dtype=np.float32) * 10.0 / 80.0); dec_sc[6:] = 0.0
        for wi in range(W):
            b0 = wi * n_bins_w
            p1_i, p2_i = int(pw1_arr[wi]), int(pw2_arr[wi])
            if 0 <= p1_i < 256: raw_pre[b0:b0 + n_bins_w, 0:256] = dec1[:, None] * c_p1[wi][None, :]
            if 0 <= p2_i < 256: raw_pre[b0:b0 + n_bins_w, 256:512] = dec2[:, None] * c_p2[wi][None, :]
            if bos_arr[wi] > 0.05: raw_pre[b0:b0 + 6, ch_bos] = bos_arr[wi] * 1.2
            # Branch 10: immediate emergent ATL(w_{t-1}) paradigmatic class!
            if g_sem_hub > 0.0 and prev_atl_br10[wi].max() > 2.0:
                av = np.clip(np.maximum(0.0, prev_atl_br10[wi] - 2.0) / 35.0, 0.0, 1.3) * 0.55 * g_sem_hub
                raw_pre[b0:b0 + 6, ch_at_0:ch_at_1] = dec_sc[:6, None] * av[None, :]
            # Branch 11: FEF covert regressive saccades (strictly causal t <= 30 ms -> delayed 20..80 ms!)
            if sacc_gain > 0.0:
                for j in range(2):
                    sw = int(sacc_w[wi, j]); sv = float(sacc_v[wi, j])
                    if sw > 1 and sv > 0.05:
                        raw_pre[b0:b0 + 6, ch_sc_0:ch_sc_1] += (dec_sc[:6] * sv * sacc_gain)[:, None] * sacc_c[wi, j][None, :]
                        if g_sem_hub > 0.0:
                            h_u = sacc_c[wi, j] @ W_sens_pre
                            if h_u.max() > 0.02:
                                raw_pre[b0:b0 + 6, ch_wm_0:ch_wm_1] += (dec_sc[:6, None] * (h_u[None, :] / 0.16) * sv * 0.25 * sacc_gain * g_sem_hub)

        raw_pre[:, l5_cortex.ch_tri_0:l5_cortex.ch_tri_1] = np.clip(l4_rates[:, :l4.n_post] / 60.0, 0.0, 2.0) * kw["tri_amp"]
        raw_pre[:, l5_cortex.ch_4g_0:l5_cortex.ch_4g_1]   = np.clip(l4_rates[:, l4.n_post:] / 50.0, 0.0, 2.0) * kw["g4_amp"]
        raw_pre[:, ch0:ch0 + 256] = np.clip(np.maximum(0.0, sh_flat[:, :256] - 2.0) / 35.0, 0.0, 1.3)
        raw_pre[:, ch0 + 256:ch0 + 512] = np.clip(np.maximum(0.0, sh_flat[:, 256:] - 2.0) / 12.0, 0.0, 1.3)
        if g_sem_hub > 0.0:
            raw_pre[:, ch_wm_0:ch_wm_1] = np.clip(raw_pre[:, ch_wm_0:ch_wm_1] + np.clip(np.maximum(0.0, wm_r - 2.0) / 22.0, 0.0, 1.4) * 0.65 * g_sem_hub, 0.0, 1.5)
        if g_l5_fb > 0.0 and g_sem_hub > 0.0:
            raw_pre[:, ch_pr_0:ch_pr_1] = np.clip(np.maximum(0.0, pred_r - 2.0) / 22.0, 0.0, 1.4) * g_l5_fb * g_sem_hub
        # Branch 11: Real-time Hippocampal CA1 One-Shot Episodic Retrieval spikes!
        if ca1_gain > 0.0:
            ca1_norm = np.clip(ca1_rates / 55.0, 0.0, 1.8) * ca1_gain
            # Mask CA1 to pre-onset retrieval window only (bins 0..5 -> delayed 2..7!)
            ca1_3 = ca1_norm.reshape(W, n_bins_w, 256)
            ca1_3[:, 6:, :] = 0.0
            raw_pre[:, ch_ca1_0:ch_ca1_1] = ca1_3.reshape(n_bins_tot, 256)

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
        targets = codec.targets(word_ids)
        bac_use = kw["g_ca_bac"] if g_ca_bac_eval is None else float(g_ca_bac_eval)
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
                      ("P_LTM", l5_cortex.p_ltm), ("NPRE", l5_cortex.n_pre_5), ("MAX_ACT", c5.MAX_ACT_BIN), ("MAX_ELIG", c5.MAX_ELIG_W), ("LEARN", 1 if do_learn else 0)],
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
            rs, p_true = codec.reward_signals(ps_np, word_ids, keys)
            eater.update_three_factor_plasticity(keys, eat_gains, rs, sacc_w, sacc_v, pred_q_causal, W_sens_pre, eat_threshold=0.45,
                                                 codes=c_cur, keys=keys, p_true_ext=p_true)
            # Sharp-wave ripple replay: bind the predicted item to the observed one when they differ
            pairs = codec.replay_pairs(ps_np, rs, word_ids, keys, c_cur, eat_gains)
            if pairs is not None:
                code_a, code_b, p_w = pairs
                flags = np.full(len(p_w), 2, dtype=np.int32)
                hatl.run_ripple_replay(flags, flags.copy(), p_w, eta_rip=ds["eta_rip_l23"], codes=(code_a, code_b))

        if return_sacc:
            return ps_np, eat_gains, sacc_w, sacc_v, ca1_rates
        return ps_np, ts_np

    # 1. Online Developmental Training
    t0 = time.perf_counter()
    chunk_size = 256
    t_b = t_p = t_f = t_n = 0
    for i in range(0, len(train_ids), chunk_size):
        chunk = train_ids[i:i + chunk_size]
        _, ts = run_chunk_exp24(chunk, do_learn=True, words_seen=i, ca1_gain=args.ca1_gain)
        tg = codec.targets(chunk) > 0.5
        t_b += int(((ts >= kw["burst_th"]) & tg).sum()); t_p += int(tg.sum())
        t_f += int(((ts >= kw["burst_th"]) & (~tg)).sum()); t_n += int((~tg).sum())
        if (i + len(chunk)) % (20480 if is_80k else 2048) == 0:
            el = time.perf_counter() - t0
            print(f"    ... {i+len(chunk):,}/{n_train:,} words ({(i+len(chunk))/el:.1f} w/s) | L4={l4.n_allocated_post}/{l4.n_allocated_ant} | Ovfl={l5_cortex.overflow_bins}/{l5_cortex.overflow_elig} maxAct={l5_cortex.max_act_seen}")

    t_tr = time.perf_counter() - t0
    if args.save_weights:
        skipped = save_modules(
            args.save_weights,
            dict(l4=l4, l23_sheet=l23_sheet, hatl=hatl, eater=eater, hipp=hipp, l5=l5_cortex),
            vocab=np.array(vocab), word_codes=C, words_trained=len(train_ids),
            branch10_channels=[ch_wm_0, ch_at_1], branch11_channels=[ch_sc_0, ch_ca1_1],
        )
        print(f"  Saved trained state to {args.save_weights} (not saved: {skipped or 'nothing'})")
    wps = len(train_ids) / t_tr
    b_pct = 100.0 * t_b / max(1, t_p)
    fp_pct = 100.0 * t_f / max(1, t_n)
    W_np = np.array(l5_cortex.W_5area, dtype=np.float32).reshape(l5_cortex.p_ltm, l5_cortex.n_pre_5, NE_MC)
    l5_pruned = 100.0 * float((W_np == 0.0).mean())
    br10_surv = 100.0 * float((W_np[:, ch_wm_0:ch_at_1, :] > 0.0).mean())
    br11_surv = 100.0 * float((W_np[:, ch_sc_0:ch_ca1_1, :] > 0.0).mean())
    print(
        f"  Training done: {len(train_ids):,} words in {t_tr:.1f}s ({wps:.1f} w/s) | "
        f"Burst={b_pct:.2f}%/FP={fp_pct:.5f}% | L4={l4.n_allocated_post}Post/{l4.n_allocated_ant}Ant | "
        f"L5 Pruned={l5_pruned:.1f}% (Br10 Sem survive={br10_surv:.1f}%, Br11 Attn/CA1 survive={br11_surv:.1f}%) | "
        f"Ovfl={l5_cortex.overflow_bins}/{l5_cortex.overflow_elig} maxAct={l5_cortex.max_act_seen}"
    )

    # Test 1: Homeostatic Striatal & Pulvinar Stability Check
    ent_ws = [w for w in ["lily", "mia", "girl", "timmy", "boy", "dog", "cat", "park", "store"] if w in w2i]
    fun_ws = [w for w in ["the", "a", "and", "to", "was", "upon", "time", "there", "once"] if w in w2i]
    if args.mode == "identity":
        ent_g = [float(0.55 * np.clip(0.55 + eater.g_d1[w2i[w]] - eater.g_d2[w2i[w]], 0.05, 1.25) + 0.45 * eater.pe_bar[w2i[w]]) for w in ent_ws]
        fun_g = [float(0.55 * np.clip(0.55 + eater.g_d1[w2i[w]] - eater.g_d2[w2i[w]], 0.05, 1.25) + 0.45 * eater.pe_bar[w2i[w]]) for w in fun_ws]
    else:   # the same gate read through each word's code (feature-layer response, probed without learning)
        def gate(ws):
            _, cw = codec.probe_codes(np.array([w2i[w] for w in ws], dtype=np.int32))
            return [float(0.55 * np.clip(0.55 + c @ eater.g_d1 - c @ eater.g_d2, 0.05, 1.25) + 0.45 * (c @ eater.pe_bar)) for c in cw]
        ent_g, fun_g = gate(ent_ws), gate(fun_ws)
    wp_norm = float(np.linalg.norm(eater.W_pulv, axis=1).max())
    print(f"\n  --- Test 1: Homeostatic Striatal + Pulvinar Stability (Zero Word Labels!) ---")
    print(f"    Gate Drive: Entities={np.mean(ent_g):.3f} vs Function={np.mean(fun_g):.3f} (Δ={np.mean(ent_g)-np.mean(fun_g):+.3f}) | max ||W_pulv row||_2={wp_norm:.3f} (cap=0.850)")

    # Test 2: Live FEF+IOR & Hippocampal CA1 Retrieval Trace on Lily/Park/Dog
    print("\n  --- Test 2: Live Lateral FEF+IOR & Hippocampal CA1 Trace ---")
    reset_online_state()
    _ = run_chunk_exp24(np.append(eval_ids[:256], w2i["<eos>"]), do_learn=False, words_seen=n_train, ca1_gain=args.ca1_gain)
    p_ids = np.array([w2i[w] for w in PROBE_PASSAGE if w in w2i], dtype=np.int32)
    ps_p, eg_p, sw_p, sv_p, ca1_p = run_chunk_exp24(p_ids, do_learn=False, words_seen=n_train, ca1_gain=args.ca1_gain, return_sacc=True)
    rs_p = codec.scores(ps_p)
    ca1_pre = ca1_p.reshape(len(p_ids), 15, 256)[:, :6, :].mean(axis=1)
    sacc_trace = []
    once_time_cnt = 0; tot_looks = 0
    for t, wid in enumerate(p_ids):
        eaten = "EAT" if eg_p[t] >= 0.45 else "   "
        looks = [f"{codec.key_name(int(sw_p[t,j]), vocab)}({sv_p[t,j]:.2f})" for j in range(2) if sw_p[t, j] > 1]
        for j in range(2):
            if sw_p[t, j] > 1:
                tot_looks += 1
                if codec.key_name(int(sw_p[t, j]), vocab) in ("once", "time"): once_time_cnt += 1
        c_top = int(np.argmax(ca1_pre[t]))
        c_str = f"{vocab[c_top]}({ca1_pre[t, c_top]:.0f}Hz)" if ca1_pre[t, c_top] > 5.0 else "-"
        sc = rs_p[t].copy(); sc[0] = -1e9
        top3 = [vocab[int(j)] for j in np.argsort(-sc)[:3]]
        rk = (1 + int(np.sum(sc[1:] > sc[wid]))) if t > 0 else None
        sacc_trace.append(dict(step=t, word=vocab[wid], eat_gain=round(float(eg_p[t]), 2), eaten=bool(eg_p[t] >= 0.45), looked_back=looks, ca1=c_str, rank=rk, top3=top3))
        if t in (0, 7, 8, 10, 11, 15, 17, 21, 22, 27, 29, 31):
            print(f"    {t:2d} {vocab[wid]:7s} [{eaten} g={eg_p[t]:.2f}] FEF={str(looks):26s} CA1={c_str:14s} | rk={str(rk):>3s} top3={top3}")
    print(f"    Fixation hygiene: 'once'/'time' = {once_time_cnt}/{max(1, tot_looks)} ({100.0*once_time_cnt/max(1,tot_looks):.1f}%, Exp 23b was 66.7%!)")

    # Test 3: 100% Order-Invariant Benchmark & Complete Causal Ablations!
    print(f"\n  --- Test 3: 100% Order-Invariant {args.scale.upper()}/2.5k Benchmark & Causal Ablations ---")
    eos_id = w2i["<eos>"]
    amap = l4.post_alloc_map
    ext_names = list(dict.fromkeys(list(COMMON_NAMES) + ["timmy", "tim", "tom", "sam", "max", "ben", "lily", "mia", "lucy", "anna", "emma"]))
    name_ids = [w2i[w] for w in ext_names if w in w2i]
    wc_frozen = l5_cortex.word_clock

    def eval_arm(tag: str, sacc_gain: float = 0.55, g_sem_hub: float = 1.0, g_l5_fb: float = 0.35, ca1_gain: float = args.ca1_gain, g_ca_bac_ev: float | None = None, rand_sacc: bool = False, embed_score: bool = False) -> dict:
        reset_online_state()
        assert l5_cortex.word_clock == wc_frozen, f"word_clock drifted: {l5_cortex.word_clock} vs {wc_frozen}"
        t_ev = time.perf_counter()
        all_rate, all_ps = [], []
        for i in range(0, len(eval_ids), chunk_size):
            ps, _ = run_chunk_exp24(
                eval_ids[i:i + chunk_size], do_learn=False, words_seen=n_train,
                sacc_gain=sacc_gain, g_sem_hub=g_sem_hub, g_l5_fb=g_l5_fb,
                ca1_gain=ca1_gain, g_ca_bac_eval=g_ca_bac_ev, random_saccades=rand_sacc,
            )
            rs = codec.scores(ps)
            all_rate.append(rs); all_ps.append(ps)
        ev_wps = len(eval_ids) / (time.perf_counter() - t_ev)
        rs_all = np.concatenate(all_rate, axis=0)

        t1_l, t5_l, nll_l, kt_nll = [], [], [], []
        pron_pair_l, pron_pair_m, pron_pair_f, pron_cued_l, pron_uncued_l, name_l = [], [], [], [], [], []
        w_he, w_she = w2i.get("he", -1), w2i.get("she", -1)
        w_his, w_him, w_her = w2i.get("his", -1), w2i.get("him", -1), w2i.get("her", -1)
        m_cues = {w2i[w] for w in ("timmy", "boy") if w in w2i}
        f_cues = {w2i[w] for w in ("lily", "girl") if w in w2i}
        seen_story = set(); last_nm = {}
        zero_tgt = 0
        for t in range(1, len(eval_ids)):
            wid = int(eval_ids[t])
            if wid == eos_id: last_nm.clear(); seen_story.clear(); continue
            if wid == 0: continue
            sc = rs_all[t].copy(); sc[0] = -1e9
            if sc[wid] <= 0.0: zero_tgt += 1
            better = int(np.sum(sc[1:] > sc[wid]))
            tied = int(np.sum(sc[1:] == sc[wid])) - 1
            rk = 1.0 + better + 0.5 * max(0, tied)
            t1_l.append(1.0 if rk <= 1.0 else 0.0); t5_l.append(1.0 if rk <= 5.0 else 0.0)
            rs_v = np.maximum(rs_all[t, 1:], 0.0) + 0.015
            nll = -float(np.log(rs_v[wid - 1] / rs_v.sum()))
            nll_l.append(nll)
            p1, p2 = int(eval_ids[t - 1]), (int(eval_ids[t - 2]) if t >= 2 else -1)
            if p1 > 1 and p2 > 1 and ((p1, p2) in amap): kt_nll.append(nll)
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
                    toks = [w2i.get(w, 0) for w in tmpl.format(role=role, nm=nm).split()] + [w2i[tgt_w]]
                    reset_online_state()
                    ps_r, _ = run_chunk_exp24(
                        np.array([eos_id] + toks, dtype=np.int32), do_learn=False, words_seen=n_train,
                        sacc_gain=sacc_gain, g_sem_hub=g_sem_hub, g_l5_fb=g_l5_fb,
                        ca1_gain=ca1_gain, g_ca_bac_eval=g_ca_bac_ev, random_saccades=rand_sacc,
                    )
                    rs_r = codec.scores(ps_r)
                    s_t = float(rs_r[-1, w2i[tgt_w]]); s_o = float(rs_r[-1, w2i[opp_w]])
                    rx_l.append(1.0 if s_t > s_o else (0.5 if s_t == s_o else 0.0))
                    rx_m.append(s_t - s_o)

        res = dict(
            tag=tag, top1=round(100.0 * float(np.mean(t1_l)), 2), top5=round(100.0 * float(np.mean(t5_l)), 2),
            lin_ppl=round(float(np.exp(np.mean(nll_l))), 2),
            kt_ppl=round(float(np.exp(np.mean(kt_nll))) if kt_nll else 0.0, 2),
            zero_tgt_pct=round(100.0 * zero_tgt / max(1, len(t1_l)), 1),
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
            f"  [{tag:30s}] T1={res['top1']:5.2f}% T5={res['top5']:5.2f}% LinPPL={res['lin_ppl']:5.2f} KT={res['kt_ppl']:5.2f} Z0={res['zero_tgt_pct']:4.1f}% | "
            f"Pron={res['pron_1v1']:5.1f}% Bal={res['pron_bal']:5.1f}% (Cu={res['pron_cued']:4.1f}% Un={res['pron_uncued']:4.1f}%) | "
            f"Rare={res['rare_xfer']:5.1f}% ({res['rare_margin']:+.3f}) | Nm={res['name_auc']:4.1f}% | {ev_wps:.0f}w/s"
        )
        if embed_score:
            ps_cat = np.concatenate(all_ps, axis=0)
            res.update(codec.embedding_scores(ps_cat, eval_ids))
            saved_ps["eval"] = ps_cat[:, :N_OUT_CELLS].astype(np.float32)
        return res

    saved_ps = {}

    evals = {}
    evals["full"]            = eval_arm("Full (Seg12+BAC+CA3CA1+FEF)", embed_score=True)
    evals["no_ca1"]          = eval_arm("Silence Hippocampal CA1 Only", ca1_gain=0.0)
    evals["no_fef"]          = eval_arm("Silence FEF Saccades Only", sacc_gain=0.0)
    evals["random_fef"]      = eval_arm("Random-Saccade Control", rand_sacc=True)
    evals["no_sem_hub"]      = eval_arm("Silence Br10 SemHub (ATL/WM)", g_sem_hub=0.0)
    evals["no_bac"]          = eval_arm("Silence Pre-Window BAC Ca2+", g_ca_bac_ev=0.0)
    evals["full_order_chk"]  = eval_arm("Order-Invariance Re-Check Full")
    dt1 = abs(evals["full"]["top1"] - evals["full_order_chk"]["top1"])
    dppl = abs(evals["full"]["lin_ppl"] - evals["full_order_chk"]["lin_ppl"])
    print(f"  ✓ Order-Invariance Check: |ΔT1|={dt1:.2f}pp, |ΔLinPPL|={dppl:.2f} (word_clock frozen={wc_frozen})")
    assert dt1 <= 0.30 and dppl <= 0.30, f"Order invariance drift too large: dT1={dt1}, dPPL={dppl}"

    if args.save_ps:
        # Calibration pass for the Exp 49 readouts (docs/EVIDENCE.md): the full arm's settings, no learning, over the
        # last 2,000 training words. Run after every evaluation arm, so it cannot change any result above.
        reset_online_state()
        calib_ids = np.asarray(train_ids[-2000:])
        cal = []
        for i in range(0, len(calib_ids), chunk_size):
            ps, _ = run_chunk_exp24(calib_ids[i:i + chunk_size], do_learn=False, words_seen=n_train, ca1_gain=args.ca1_gain)
            cal.append(ps[:, :N_OUT_CELLS].astype(np.float32))
        np.savez_compressed(args.save_ps, eval_ps=saved_ps["eval"], eval_ids=np.asarray(eval_ids),
                            calib_ps=np.concatenate(cal, axis=0), calib_ids=calib_ids)
        print(f"  Saved L5 output-pool spikes to {args.save_ps}")

    out = dict(
        experiment=f"Exp49_Embedding_Cortex_{args.mode}_{args.scale}",
        mode=args.mode, n_train=n_train, n_eval=n_eval,
        n_neurons=n_total,
        ceilings=ceil,
        train_wps=round(wps, 1), burst_pct=round(b_pct, 2), fp_pct=round(fp_pct, 5),
        l4_post_mat=l4.n_allocated_post, l4_ant_mat=l4.n_allocated_ant,
        l5_pruned_pct=round(l5_pruned, 1), br10_surv_pct=round(br10_surv, 1), br11_surv_pct=round(br11_surv, 1),
        ovfl_bins=l5_cortex.overflow_bins, ovfl_words=l5_cortex.overflow_elig, max_act=l5_cortex.max_act_seen,
        max_elig=l5_cortex.max_elig_seen, buf_act=c5.MAX_ACT_BIN, buf_elig=c5.MAX_ELIG_W,
        striatal_entities=round(float(np.mean(ent_g)), 3), striatal_function=round(float(np.mean(fun_g)), 3),
        w_pulv_max_row_norm=round(wp_norm, 3),
        once_time_fix_pct=round(100.0 * once_time_cnt / max(1, tot_looks), 1),
        sacc_trace=sacc_trace,
        evals=evals,
    )
    os.makedirs("results", exist_ok=True)
    path = args.out or f"results/exp49_{args.mode}_{args.scale}.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
