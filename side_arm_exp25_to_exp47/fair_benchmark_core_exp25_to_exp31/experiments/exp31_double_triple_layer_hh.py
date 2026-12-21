"""Experiment 31: Full Continuous dt = 0.10 ms Double Triple-Layer HH Cortex + Spontaneous Emergent Semantics!

Architecture (ZERO Hippocampus, ZERO Hardcoded Semantic Categories, ZERO Softmax, ZERO Backprop):
    Input -> Area 1 [L4_1 (12,800 HH/PV) -> L2/3_1 (3,840 HH/PV I_CAN) -> L5_1 Predictive Core]
          -> 20 ms Long-Range Corticocortical Axon Pathway
          -> Area 2 [L4_2 Stream A Fast Syntactic/Paradigmatic (128 E + 32 PV)
                     -> L2/3_2 Stream B Slow Story-Topic/Gender Encoder + Persistent I_CAN (128 E + 32 PV)
                     -> L2/3_2 Abstract Semantic Concept-Pair Spines (768 E + 192 PV)]
          -> Reciprocal Top-Down onto Branches 9, 10, 11 of Unified Diverse-L5b/L5s Column (10,752 HH/PV/DI)

Training Protocol (Strictly Causal Single Pass over Train 80,058 tokens, 492 stories):
  - Stage 1 (Mature Area 1): Frozen Law-1 Area 1 (exp28_law1_core_80k.npz) provides real dt=0.10 ms
    L4_1 + L2/3_1 spikes and causal L5_1 predictive drive across the 20 ms axon pathway.
  - Stage 2a (Words 0..4,000): Unsupervised Area 2 self-organization (L4_2 Stream A + L2/3_2 Stream B)
    purely from real Area 1 spikes + local PV k-WTA + homeostatic load balancing + local cascade Hebbian rule.
  - Stage 2b (Words 4,000..80,058): Joint Area 2 maturation (L4_2 + L2/3_2 + dynamic L2/3_2 concept-pair
    spines) + local top-down plasticity onto L5 Branches 9 (baseline-subtracted story excess), 10 (Law-1
    emergent syntactic concepts), and 11 (Law-1 emergent semantic concept-pair conjunctions)!

Evaluation on Fair Val (10,077 tokens, 7,140 scored, 64 stories) — Locked Test (20k) untouched until frozen:
  1. Spontaneous Emergent Semantics Probes (BOTH raw learned weights AND real dt=0.10 ms HH spike rates!):
     Top-5 nearest neighbors + Within-vs-Cross Category Cosine Separation AUC vs Permutation Null!
  2. Paired Same-Checkpoint Ablations (95% story-level paired bootstrap CIs vs Area 1, Shuffled Control, MKN-2, MKN-3):
     - D0: Area 1 Single Triple-Layer ONLY (br 9, 10, 11 = 0)
     - D1: Area 1 + Shuffled-Area-2 Control (iso-parameter control proving semantic geometry matters!)
     - D2: Area 1 + Area 2 Stream A (L4_2 emergent syntactic concepts + L2/3_2 concept-pair spines)
     - D3: Area 1 + Area 2 Stream A + Stream B (adds L2/3_2 slow story-topic/gender I_CAN!)
     - D4: FULL Double Triple-Layer (Area 1 + Area 2 Stream A & B + L2/3_1 Story Assoc + Recurrence)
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
from hh_cortex_lm.area2_semantic_hh import Area2SemanticHHCortex, NE_A2
from hh_cortex_lm.cortex_5area import (
    FiveAreaHHCortex, _LTM14_DIVERSE12_KERNEL, NE_MC, NI_MC, NI_DEND, TG_MC, MAX_ACT_BIN, MAX_ELIG_W,
)
from hh_cortex_lm.neurons import SYN_PARAMS
from experiments.exp04_code_sparsity_graded import decode_reverse_cosine
from experiments.exp08_disjoint_calibrated_hh import build_disjoint_minicolumn_code
from experiments.exp31a_verify_emergent_semantics import probe_emergent_semantics

A1_CKPT = "results/exp28_law1_core_80k.npz"
OUT_CKPT = "results/exp31_double_triple_80k.npz"
P_CJ_SEM = 12   # 12 * 64 = 768 HH/PV abstract semantic concept-pair spines


def find_rheo_12br(l5: FiveAreaHHCortex, W_zero: mx.array, gsc: float, ou: float) -> float:
    i_est = 11.2 + (gsc - 1.0) * 13.0
    i_grid = np.linspace(i_est - 6.0, i_est + 10.0, NE_MC, dtype=np.float32)
    ibg = np.zeros((l5.p_ltm, NE_MC + NI_MC), dtype=np.float32)
    ibg[0, :NE_MC] = i_grid
    mc_t = np.tile(np.array([gsc, 1.0, 1.0, 0.0, 0.0, 0.0, ou, 1.0], dtype=np.float32), (l5.p_ltm, 1))
    l5.mc_ibg = mx.array(ibg.reshape(-1))
    l5.reset_state(reset_weights=False, preserve_i_exc=False)
    W_s = 12; n_bins_w = 15; b_steps = 100; pre_start = 2; pre_bins = 8; teach_end = 13
    raw_pre = np.zeros((W_s * n_bins_w, l5.n_pre_5), dtype=np.float32)
    packed = l5._pack_sparse_active(raw_pre, W_s, n_bins_w, pre_start, pre_bins, False, 0.0, 0.004, 300.0, 0.0, False, 600.0, 0.18, 0.25, 0.35)
    bin_cnt, bin_ch, bin_br, bin_val, bin_di_drv, w_cnt, w_ch, w_br, w_val, w_eta, w_mat = packed
    dt = 0.10
    fprm = np.array([
        dt, np.exp(-dt / SYN_PARAMS.tau_AMPA), np.exp(-dt / 30.0), np.exp(-dt / SYN_PARAMS.tau_GABA),
        0.0, 0.0, 0.0, 0.14, 13.8, 0.52, 1.60, 1.00, 1.0, 1.0, 0.0, 50.0, dt / 1000.0,
        6.0, 0.02, 0.0, 0.0, 0.0, 0.0, -16.5, 6.5, -34.0, 2.5,
        0.074, 0.092, 0.068, 0.72, 0.045, 0.28, ou, 1.0, 0.06, 0.15,
        0.0, 0.0, np.exp(-dt / 15.0), 0.75, 1.35, 0.0, 0.018, 0.115, 0.0, 0.0, 0.075, 0.068, 0.006, 1.15, 0.65,
        0.068, 0.068, 0.0, 0.0,
    ], dtype=np.float32)
    iprm = mx.array(np.array([W_s, b_steps, n_bins_w, pre_bins, teach_end, 7, pre_start, 5, -1], dtype=np.int32))
    out = _LTM14_DIVERSE12_KERNEL(
        inputs=[l5.lut, iprm, mx.array(fprm), mx.array(mc_t.reshape(-1)), l5.mc_st_5, W_zero, mx.zeros((1,), dtype=mx.float32), l5.mc_ibg, l5.di_prm_het, mx.zeros((W_s, l5.n_ltm_e), dtype=mx.float32),
                mx.array(bin_cnt), mx.array(bin_ch.reshape(-1)), mx.array(bin_br.reshape(-1)), mx.array(bin_val.reshape(-1)), mx.array(bin_di_drv),
                mx.array(w_cnt), mx.array(w_ch.reshape(-1)), mx.array(w_br.reshape(-1)), mx.array(w_val.reshape(-1)), mx.array(w_eta.reshape(-1)), mx.array(w_mat.reshape(-1))],
        grid=(l5.p_ltm * TG_MC, 1, 1), threadgroup=(TG_MC, 1, 1),
        template=[("NE_MC", NE_MC), ("NI_MC", NI_MC), ("NI_DEND", NI_DEND), ("TG_MC", TG_MC),
                  ("P_LTM", l5.p_ltm), ("NPRE", l5.n_pre_5), ("MAX_ACT", MAX_ACT_BIN), ("MAX_ELIG", MAX_ELIG_W), ("LEARN", 0)],
        output_shapes=[l5.mc_st_5.shape, (1,), (1,), (W_s, l5.n_ltm_e), (W_s, l5.n_ltm_e), (W_s, l5.n_ltm_e)],
        output_dtypes=[mx.float32] * 6,
    )
    ps = np.array(out[3], dtype=np.float32)[2:, :NE_MC].mean(axis=0)
    above = np.where(ps > 0.02)[0]
    return float(i_grid[max(0, int(above[0]) - 1)]) if len(above) > 0 else float(i_grid[-1])


def pv_norm_bins(arr: np.ndarray, floor_sum: float, scale: float, cap: float = 1.6) -> np.ndarray:
    """Divisive PV surround normalization across a cortical population per 10 ms bin."""
    s = np.maximum(floor_sum, arr.sum(axis=-1, keepdims=True))
    return np.clip((arr / s) * scale, 0.0, cap).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--load-ckpt", type=str, default="", help="Load trained Exp 31 checkpoint to skip training")
    ap.add_argument("--smoke", action="store_true", help="Tiny truncated run to catch shape errors")
    ap.add_argument("--eval-locked-test", action="store_true", help="ONLY use after freezing architecture on Val 10k!")
    args = ap.parse_args()

    sp = load_fair_splits(80000, 10000, 20000, vocab_size=256)
    tr_ids, va_ids = sp["train_ids"], sp["val_ids"]
    va_sid, vocab, w2i, eos_id = sp["val_story_ids"], sp["vocab"], sp["w2i"], sp["eos_id"]
    out_ckpt = OUT_CKPT
    out_json_path = "results/exp31_double_triple_val10k.json"
    if args.smoke:
        tr_ids = tr_ids[:6000]; va_ids = va_ids[:1500]; va_sid = va_sid[:1500]
        out_ckpt = OUT_CKPT.replace(".npz", "_smoke.npz")
        out_json_path = "results/exp31_double_triple_val10k_smoke.json"

    print("=" * 158)
    print("EXP 31: FULL CONTINUOUS dt=0.10 ms DOUBLE TRIPLE-LAYER HH CORTEX + SPONTANEOUS EMERGENT SEMANTICS (ZERO HIPPOCAMPUS)")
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
    n_cj_sem = P_CJ_SEM * 64  # 768
    extra_stm = 320 + 384 + n_cj_sem  # 1472: br9(256 L2/3_1 + 64 L2/3_2) + br10(64+64 L4_2 + 256 L2/3_1 rec) + br11(768 sem_conj)

    # Area 1 L4_1 + L2/3_1
    l4 = L4MorphogenGranularSheet(p_post=p_post, p_ant=p_ant, dt=0.10, seed=seed + 101, use_l4_morphogens=True, crit_words=10000)
    l23_sheet = MorphogenCorticalSheet(vocab_size=256, p_col=16, n_grp=32, dt=0.10, seed=seed, use_morphogens=True, use_critical_period=True)
    wd_np = np.array(l23_sheet.word_drive_mx, dtype=np.float32).reshape(16, 256, 32)
    ant_wd = wd_np[8:, :, :].transpose(1, 0, 2).reshape(256, 256)
    ant_slot_to_word = np.full(256, -1, dtype=np.int32)
    word_to_ant_slot = np.full(256, -1, dtype=np.int32)
    for w in range(2, 256):
        sl = int(np.argmax(ant_wd[w]))
        if ant_wd[w, sl] > 0.5:
            ant_slot_to_word[sl] = w
            word_to_ant_slot[w] = sl

    # Load frozen Area 1 Law-1 checkpoint (Stage 1)
    C64, _ = build_disjoint_minicolumn_code(256, p_ltm=64, hetero_span=0.85, seed=seed)
    z1 = np.load(A1_CKPT)
    n_pre_a1 = z1["W_5area"].size // (64 * NE_MC)
    W64_a1 = z1["W_5area"].reshape(64, n_pre_a1, NE_MC).transpose(1, 0, 2).reshape(n_pre_a1, -1)
    W_word_a1 = ((W64_a1 @ C64.T) / np.maximum(C64.sum(axis=1, keepdims=True), 1e-6).T).astype(np.float32)  # [n_pre_a1, 256]
    l4.spine_src = z1["spine_src"].copy(); l4.spine_w = z1["spine_w"].copy()
    l4.stab_tr = z1["stab_tr"].copy(); l4.alloc_has_unk = z1["alloc_has_unk"].copy()
    l4.spine_src_mx = mx.array(l4.spine_src.reshape(-1))
    l4.spine_w_mx = mx.array(l4.spine_w.reshape(-1))
    mx.eval(l4.spine_src_mx, l4.spine_w_mx)

    # Area 2 Higher-Order Associative Triple-Layer HH Cortex (ZERO hardcoded semantics!)
    a2 = Area2SemanticHHCortex(vocab_size=256, k_syn=64, k_top=64, p_cj_sem=P_CJ_SEM, dt=0.10, seed=31)

    # Channel layout helper
    def configure_channels(l5_obj: FiveAreaHHCortex):
        ch_bos = l5_obj.ch_bank_0 + 0
        ch_uni = l5_obj.ch_bank_0 + 1
        ch_br9_0 = l5_obj.ch_stm_0 + 96          # 320 ch: [0..255] L2/3_1 story-entity, [256..319] Area 2 L2/3_2 I_CAN topic
        ch_a2_syn_0 = ch_br9_0 + 320             # 384 ch: [0..63] L4_2 cur, [64..127] L4_2 prev, [128..383] L2/3_1 direct rec
        ch_a2_cj_0  = ch_a2_syn_0 + 384          # 768 ch: L2/3_2 semantic concept-pair spines
        l5_obj.ch2br[ch_bos] = 8
        l5_obj.ch2br[ch_uni] = 8
        l5_obj.ch2br[ch_br9_0 : ch_br9_0 + 320] = 9
        l5_obj.ch2br[ch_a2_syn_0 : ch_a2_syn_0 + 384] = 10
        l5_obj.ch2br[ch_a2_cj_0 : ch_a2_cj_0 + n_cj_sem] = 11
        return ch_bos, ch_uni, ch_br9_0, ch_a2_syn_0, ch_a2_cj_0

    # =========================================================================
    # STAGE 2: TRAIN AREA 2 + TOP-DOWN BRANCHES 9, 10, 11 ON TRAIN (80,058 toks)
    # =========================================================================
    if args.load_ckpt:
        print(f"Loading trained Double Triple-Layer checkpoint from {args.load_ckpt} ...")
        zk = np.load(args.load_ckpt)
        a2.W_all = mx.array(zk["a2_W_all"]); a2.N_all = mx.array(zk["a2_N_all"])
        a2.st = mx.array(zk["a2_st"])
        a2.sem_conj.spine_src = zk["a2_cj_src"].copy(); a2.sem_conj.spine_w = zk["a2_cj_w"].copy()
        a2.sem_conj.stab_tr = zk["a2_cj_stab"].copy(); a2.sem_conj.alloc_has_unk = zk["a2_cj_unk"].copy()
        a2.sem_conj.spine_src_mx = mx.array(a2.sem_conj.spine_src.reshape(-1))
        a2.sem_conj.spine_w_mx = mx.array(a2.sem_conj.spine_w.reshape(-1))
        a2.sync_read_weights()
        W_word_a2 = zk["W_word_a2"].astype(np.float32)  # [extra_stm, 256]
        print(f"  Loaded Area 2 ({int((a2.sem_conj.spine_src[:, 0] >= 0).sum())} sem-conj spines) + W_word_a2 {W_word_a2.shape}\n")
    else:
        t_tr0 = time.perf_counter()
        print("Training Stage 2 (Area 2 Emergent Semantics + Top-Down Branches 9, 10, 11) on Train (80,058 tokens)...")
        # Use p_ltm=32 (8 HH cells/word = 2,688 HH/PV/DI) for fast exact local S_obs training of br 9, 10, 11!
        l5_tr = FiveAreaHHCortex(
            vocab_size=256, p_ltm=32, dt=0.10, seed=seed,
            use_stm=False, use_conj_tri=True, use_conj_4g=True, use_semantic=False,
            allow_unk_conj=True, allow_bos=True, use_item256=True, boundary_circuit=True,
            p_tri_mc=p_post, p_4g_mc=p_ant, structural_conj=True, w_nascent_tri=1.00, w_nascent_4g=0.50,
            extra_stm_ch=extra_stm, n_branches=12,
        )
        C32, mc_ibg_32 = build_disjoint_minicolumn_code(256, p_ltm=32, hetero_span=0.85, seed=seed)
        l5_tr.word_ltm_codes = C32
        l5_tr.reset_state(reset_weights=True)
        ch_bos, ch_uni, ch_br9_0, ch_a2_syn_0, ch_a2_cj_0 = configure_channels(l5_tr)
        # Zero initial weights on br 9, 10, 11 so all top-down synapses emerge strictly from scratch!
        W32_init = np.zeros((32, l5_tr.n_pre_5, NE_MC), dtype=np.float32)
        l5_tr.W_5area = mx.array(W32_init.reshape(-1))
        mc_type_tr = mx.array(np.tile(np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.5, 1.0], dtype=np.float32), (32, 1)).reshape(-1))
        ibg_tr = np.full((32, NE_MC + NI_MC), 0.14, dtype=np.float32)
        ibg_tr[:, :NE_MC] = 6.50  # quiet baseline, clean I_teach=13.8 bursts (99.6% exact S_obs!)
        l5_tr.mc_ibg = mx.array(ibg_tr.reshape(-1))
        mx.eval(l5_tr.W_5area, l5_tr.mc_ibg, mc_type_tr)

        l4.reset_state(reset_alloc=False)
        l23_sheet.reset_state()
        a2.reset_state(reset_weights=True)

        dt = 0.10; n_bins_w = 15; b_steps = 100; pre_start = 2; pre_bins = 8; teach_end = 13
        W_chunk = 256
        n_tok = len(tr_ids)

        for i0 in range(0, n_tok, W_chunk):
            word_ids = tr_ids[i0 : i0 + W_chunk]
            W = len(word_ids); n_bins_tot = W * n_bins_w
            pw1 = np.empty(W, dtype=np.int32); pw2 = np.empty(W, dtype=np.int32); pw3 = np.empty(W, dtype=np.int32)
            bos_arr = np.zeros(W, dtype=np.float32)
            p1, p2, p3 = l5_tr.prev_word_id, l5_tr.prev2_word_id, l5_tr.prev3_word_id
            bos_tr = l5_tr.bos_trace; bos_dec = float(np.exp(-(n_bins_w * 0.010) / 0.30))
            for wi in range(W):
                pw1[wi] = p1; pw2[wi] = -1 if (p1 == 1) else p2; pw3[wi] = -1 if (p1 == 1 or p2 == 1) else p3
                bos_arr[wi] = bos_tr; wc = int(word_ids[wi])
                p3, p2, p1 = p2, p1, wc; bos_tr = 1.0 if (wc == 1) else (bos_tr * bos_dec)
            l5_tr.prev_word_id, l5_tr.prev2_word_id, l5_tr.prev3_word_id = p1, p2, p3; l5_tr.bos_trace = bos_tr

            # 1. Run Area 1 (L4_1 + L2/3_1) in parallel on Metal
            l4_mx = l4.run_chunk(pw1, pw2, pw3, do_learn=False, mat_l4=1.0, n_bins_w=n_bins_w, word_clock=l5_tr.word_clock, sync=False)
            sh_mx = l23_sheet.run_chunk(word_ids, maturity=1.0, n_bins_w=n_bins_w, pre_bins=pre_bins, teach_end=teach_end, sync=False)
            mx.eval(l4.st, l4_mx, l23_sheet.st, sh_mx)
            l4_rates = np.array(l4_mx, dtype=np.float32)
            sh_ant = np.array(sh_mx, dtype=np.float32).reshape(W, n_bins_w, 512)[:, :, 256:]  # [W, 15, 256]

            # 2. Compute strictly causal Area 1 L5_1 predictive drive across the 20 ms axon pathway!
            # Uses real L4_1 HH rates + (pw1, pw2, bos, uni) projected through frozen Stage-1 Area 1 Law-1 synapses W_word_a1!
            l4_pre = l4_rates.reshape(W, n_bins_w, -1)[:, :6, :].mean(axis=1)  # [W, 10240]
            a1_drv = np.zeros((W, 256), dtype=np.float32)
            m1 = (pw1 >= 0) & (pw1 < 256)
            if np.any(m1): a1_drv[m1] += 1.40 * W_word_a1[pw1[m1]]
            m2 = (pw2 >= 0) & (pw2 < 256)
            if np.any(m2): a1_drv[m2] += 0.95 * W_word_a1[256 + pw2[m2]]
            a1_drv += W_word_a1[ch_uni][None, :]
            # Dense matmul over L4_1 HH rates
            l4_sig = np.clip(l4_pre / 55.0, 0.0, 2.0) * 1.85
            n_l4 = l4_sig.shape[1]
            assert 512 + n_l4 <= W_word_a1.shape[0], (n_l4, W_word_a1.shape)
            a1_drv += l4_sig @ W_word_a1[512:512 + n_l4]
            a1_drv[:, 0] = 0.0
            a1_pred_p = a1_drv / np.maximum(a1_drv.sum(axis=1, keepdims=True), 1e-6)

            # Area 1 L2/3_1 anterior story-entity HH firing rates mapped to word IDs (strictly pre-onset bins 0..5!)
            sh_pre_slot = np.maximum(0.0, sh_ant[:, :6, :].mean(axis=1) - 2.0) / 14.0  # [W, 256 slots]
            a1_l23_story = np.zeros((W, 256), dtype=np.float32)
            valid_sl = ant_slot_to_word >= 2
            a1_l23_story[:, ant_slot_to_word[valid_sl]] = sh_pre_slot[:, valid_sl]

            # 3. Run Area 2 (L4_2 Stream A + L2/3_2 Stream B + L2/3_2 Semantic Concept-Pair Spines!)
            warm_done = (i0 >= 4000)
            a2_out = a2.run_chunk(
                word_ids, pw1, pw2,
                a1_pred_probs=a1_pred_p,
                a1_l23_story=a1_l23_story,
                do_learn=True,
                learn_sem_conj=warm_done,
                n_bins_w=n_bins_w,
                word_clock=l5_tr.word_clock,
            )

            # 4. Stage 2b (after 4k Area 2 warmup): Train top-down Branches 9, 10, 11 inside continuous dt=0.10 ms L5 HH!
            if warm_done:
                raw_pre = np.zeros((n_bins_tot, l5_tr.n_pre_5), dtype=np.float32)
                # Branch 9 [0..255]: Area 1 L2/3_1 story-entity (PV-normalized per bin!)
                l23_1_sig = np.maximum(0.0, sh_ant - 2.0)
                l23_1_sig[:, 6:, :] = 0.0
                raw_pre[:, ch_br9_0 : ch_br9_0 + 256] = pv_norm_bins(l23_1_sig.reshape(n_bins_tot, 256), floor_sum=20.0, scale=1.4, cap=1.5)

                # Branch 9 [256..319]: Area 2 L2/3_2 persistent I_CAN story-topic/gender (PV-normalized per bin!)
                l23_2_r = a2_out["l23_top_rates"].reshape(W, n_bins_w, NE_A2)
                l23_2_r = np.maximum(0.0, l23_2_r - 2.0)
                l23_2_r[:, 6:, :] = 0.0
                raw_pre[:, ch_br9_0 + 256 : ch_br9_0 + 320] = pv_norm_bins(l23_2_r.reshape(n_bins_tot, NE_A2), floor_sum=18.0, scale=1.4, cap=1.5)

                # Branch 10 [0..63]: Area 2 L4_2 emergent syntactic concepts (w_{t-1})
                l4_2_cur = a2_out["l4_cur_rates"].reshape(W, n_bins_w, NE_A2)
                l4_2_cur[:, 6:, :] = 0.0
                raw_pre[:, ch_a2_syn_0 : ch_a2_syn_0 + 64] = pv_norm_bins(l4_2_cur.reshape(n_bins_tot, NE_A2), floor_sum=25.0, scale=1.35, cap=1.5)

                # Branch 10 [64..127]: Area 2 L4_2 emergent syntactic concepts (w_{t-2})
                l4_2_prv = a2_out["l4_prev_rates"].reshape(W, n_bins_w, NE_A2)
                l4_2_prv[:, 6:, :] = 0.0
                raw_pre[:, ch_a2_syn_0 + 64 : ch_a2_syn_0 + 128] = pv_norm_bins(l4_2_prv.reshape(n_bins_tot, NE_A2), floor_sum=25.0, scale=1.10, cap=1.3)

                # Branch 11 [0..767]: Area 2 L2/3_2 abstract semantic concept-pair spines!
                scj = a2_out["sem_cj_rates"].reshape(W, n_bins_w, n_cj_sem)
                scj[:, 6:, :] = 0.0
                raw_pre[:, ch_a2_cj_0 : ch_a2_cj_0 + n_cj_sem] = np.clip(scj.reshape(n_bins_tot, n_cj_sem) / 55.0, 0.0, 1.8) * 1.45

                delayed_pre = np.empty_like(raw_pre)
                delayed_pre[:2] = l5_tr.delay_tail_5; delayed_pre[2:] = raw_pre[:-2]; l5_tr.delay_tail_5 = raw_pre[-2:].copy()
                packed = l5_tr._pack_sparse_active(
                    delayed_pre, W, n_bins_w, pre_start, pre_bins,
                    do_learn=True, eta_max=0.02, eta_min=0.004, cons_tau_s=300.0, cons_inc=0.0,
                    di_fam_gated=False, fam_tau_s=600.0, fam_inc=0.0, unk_rel=1.0, di_4g_scale=0.35,
                    cascade_c0=4.0,
                )
                bin_cnt, bin_ch, bin_br, bin_val, bin_di_drv, w_cnt, w_ch, w_br, w_val, w_eta, w_mat = packed
                fprm = np.array([
                    dt, np.exp(-dt / SYN_PARAMS.tau_AMPA), np.exp(-dt / 30.0), np.exp(-dt / SYN_PARAMS.tau_GABA),
                    0.0012 * (512.0 / NE_MC) * 0.60, 0.0080 * (128.0 / NI_MC) * 0.60,
                    0.0, 0.14, 13.8, 0.52, 1.60, 1.00, 1.40, 1.50, 0.0, 50.0, dt / 1000.0,
                    6.0, 0.02, 0.0, 0.0, 0.0, 0.0, -16.5, 6.5, -34.0, 2.5,
                    0.074, 0.092, 0.068, 0.72, 0.045, 0.28, 0.5, 1.0, 0.06, 0.15,
                    0.0, 0.0, np.exp(-dt / 15.0), 0.75, 1.35, 0.0, 0.018, 0.115, 0.0, 0.0, 0.075,
                    0.068, 0.022, 1.15, 1.25,   # g_sd_9, br9_alpha=0.022, br9_base_mult=1.15, br9_gain=1.25
                    0.068, 0.068, 0.0, 0.0,
                ], dtype=np.float32)
                iprm = mx.array(np.array([W, b_steps, n_bins_w, pre_bins, teach_end, 5, pre_start, 5, ch_br9_0], dtype=np.int32))
                out_l5 = _LTM14_DIVERSE12_KERNEL(
                    inputs=[l5_tr.lut, iprm, mx.array(fprm), mc_type_tr, l5_tr.mc_st_5, l5_tr.W_5area, l5_tr.p_br9, l5_tr.mc_ibg, l5_tr.di_prm_het, mx.array(C32[word_ids]),
                            mx.array(bin_cnt), mx.array(bin_ch.reshape(-1)), mx.array(bin_br.reshape(-1)), mx.array(bin_val.reshape(-1)), mx.array(bin_di_drv),
                            mx.array(w_cnt), mx.array(w_ch.reshape(-1)), mx.array(w_br.reshape(-1)), mx.array(w_val.reshape(-1)), mx.array(w_eta.reshape(-1)), mx.array(w_mat.reshape(-1))],
                    grid=(32 * TG_MC, 1, 1), threadgroup=(TG_MC, 1, 1),
                    template=[("NE_MC", NE_MC), ("NI_MC", NI_MC), ("NI_DEND", NI_DEND), ("TG_MC", TG_MC),
                              ("P_LTM", 32), ("NPRE", l5_tr.n_pre_5), ("MAX_ACT", MAX_ACT_BIN), ("MAX_ELIG", MAX_ELIG_W), ("LEARN", 1)],
                    output_shapes=[l5_tr.mc_st_5.shape, l5_tr.W_5area.shape, l5_tr.p_br9.shape, (W, l5_tr.n_ltm_e), (W, l5_tr.n_ltm_e), (W, l5_tr.n_ltm_e)],
                    output_dtypes=[mx.float32] * 6,
                )
                l5_tr.mc_st_5, l5_tr.W_5area, l5_tr.p_br9 = out_l5[0], out_l5[1], out_l5[2]
                mx.eval(l5_tr.mc_st_5, l5_tr.W_5area, l5_tr.p_br9)
            else:
                l5_tr.word_clock += W

            if (i0 // W_chunk) % 40 == 0 or i0 + W >= n_tok:
                el = time.perf_counter() - t_tr0
                print(f"    [Train {min(i0 + W, n_tok):5d}/{n_tok}] {(min(i0 + W, n_tok))/max(el, 0.1):5.0f} w/s | sem_conj spines={a2.sem_conj.n_allocated}/{n_cj_sem} | maxAct={l5_tr.max_act_seen} maxElig={l5_tr.max_elig_seen} ({el:.0f}s)")

        # Extract per-word Area 2 top-down weights [extra_stm, 256]
        W32_f = np.array(l5_tr.W_5area, dtype=np.float32).reshape(32, l5_tr.n_pre_5, NE_MC)
        W32_a2 = W32_f[:, ch_br9_0:, :].transpose(1, 0, 2).reshape(extra_stm, -1)
        W_word_a2 = ((W32_a2 @ C32.T) / np.maximum(C32.sum(axis=1, keepdims=True), 1e-6).T).astype(np.float32)

        np.savez_compressed(
            out_ckpt,
            a2_W_all=np.array(a2.W_all, dtype=np.float32),
            a2_N_all=np.array(a2.N_all, dtype=np.float32),
            a2_st=np.array(a2.st, dtype=np.float32),
            a2_cj_src=a2.sem_conj.spine_src,
            a2_cj_w=a2.sem_conj.spine_w,
            a2_cj_stab=a2.sem_conj.stab_tr,
            a2_cj_unk=a2.sem_conj.alloc_has_unk,
            W_word_a2=W_word_a2,
        )
        print(f"  Saved trained Double Triple-Layer checkpoint -> {out_ckpt} ({time.perf_counter()-t_tr0:.1f}s)\n")

    # =========================================================================
    # PROBE 1: SPONTANEOUS EMERGENT SEMANTICS IN AREA 2 (ZERO HARDCODING!)
    # =========================================================================
    W_syn_raw, W_top_raw = a2.get_emergent_matrices()
    H_syn = np.maximum(0.0, W_syn_raw - 0.80 * W_syn_raw[2:].mean(axis=0, keepdims=True))
    H_top = np.maximum(0.0, W_top_raw - 0.80 * W_top_raw[2:].mean(axis=0, keepdims=True))
    auc_syn = probe_emergent_semantics(H_syn, vocab, w2i, "REAL HH Area 2 L4_2 Stream A: Syntactic/Paradigmatic (64 HH + 16 PV)")
    auc_top = probe_emergent_semantics(H_top, vocab, w2i, "REAL HH Area 2 L2/3_2 Stream B: Slow Story-Topic/Gender (64 HH + 16 PV)")

    # =========================================================================
    # EVAL ON FAIR VAL (10k, 64 stories): PAIRED SAME-CHECKPOINT ABLATIONS!
    # =========================================================================
    l5 = FiveAreaHHCortex(
        vocab_size=256, p_ltm=128, dt=0.10, seed=seed,
        use_stm=False, use_conj_tri=True, use_conj_4g=True, use_semantic=False,
        allow_unk_conj=True, allow_bos=True, use_item256=True, boundary_circuit=True,
        p_tri_mc=p_post, p_4g_mc=p_ant, structural_conj=True, w_nascent_tri=1.00, w_nascent_4g=0.50,
        extra_stm_ch=extra_stm, n_branches=12,
    )
    C128, mc_ibg_128 = build_disjoint_minicolumn_code(256, p_ltm=128, hetero_span=0.85, seed=seed)
    l5.word_ltm_codes = C128
    l5.reset_state(reset_weights=True)
    ch_bos, ch_uni, ch_br9_0, ch_a2_syn_0, ch_a2_cj_0 = configure_channels(l5)
    l5.fam_f[:n_pre_a1] = z1["fam_f"]; l5.fam_t[:n_pre_a1] = z1["fam_t"]
    l5.consol_c[:n_pre_a1] = z1["consol_c"]; l5.consol_t[:n_pre_a1] = z1["consol_t"]
    l5.word_clock = int(z1["word_clock"])

    # Auto-probe EXACT 12-branch W=0 rheobases for Diverse-L5b/L5s
    W_zero = mx.zeros_like(l5.W_5area); mx.eval(W_zero)
    ir_top = find_rheo_12br(l5, W_zero, 3.5, 0.8)
    ir_mid = find_rheo_12br(l5, W_zero, 2.5, 1.0)
    ir_hot = find_rheo_12br(l5, W_zero, 1.0, 1.2)
    print(f"\n  Auto-probed 12-branch W=0 rheobases: L5b-Top={ir_top:.2f} | L5b-Mid={ir_mid:.2f} | L5s-Hot={ir_hot:.2f} nA")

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
    W128_base = np.zeros((128, l5.n_pre_5, NE_MC), dtype=np.float32)
    for g in range(128):
        wids = cell_word_128[g * NE_MC : (g + 1) * NE_MC]
        W128_base[g, :n_pre_a1, :] = W_word_a1[:, wids]

    # Pre-run Area 1 L4_1 + L2/3_1 + Area 2 ONCE on Val (10k) so all paired ablations are fast & exact!
    def run_eval_split(split_name: str, ev_ids: np.ndarray, ev_sid: np.ndarray, ref_m2, ref_m3):
        print(f"\n  Running Area 1 (L4_1 + L2/3_1) & Area 2 (L4_2 + L2/3_2) on {split_name} ({len(ev_ids)} toks)...")
        l4.reset_state(reset_alloc=False); l23_sheet.reset_state(); a2.reset_state(reset_weights=False)
        dt = 0.10; n_bins_w = 15; b_steps = 100; pre_start = 2; pre_bins = 8; teach_end = 13
        dec1 = np.exp(-np.arange(n_bins_w, dtype=np.float32) * 10.0 / 90.0) * 1.8; dec1[6:] = 0.0
        dec2 = np.exp(-np.arange(n_bins_w, dtype=np.float32) * 10.0 / 120.0) * 1.4; dec2[6:] = 0.0
        dec_u = np.full(n_bins_w, 1.0, dtype=np.float32); dec_u[6:] = 0.0

        # Also collect real dt=0.10 ms L4_2 HH spike embeddings per word for post-hoc spike-level semantic probe!
        spk_emb_sum = np.zeros((256, NE_A2), dtype=np.float64)
        spk_emb_cnt = np.zeros(256, dtype=np.float64)

        cached_chunks = []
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

            l4_mx = l4.run_chunk(pw1, pw2, pw3, do_learn=False, mat_l4=1.0, n_bins_w=n_bins_w, word_clock=l5.word_clock, sync=False)
            sh_mx = l23_sheet.run_chunk(word_ids, maturity=1.0, n_bins_w=n_bins_w, pre_bins=pre_bins, teach_end=teach_end, sync=False)
            mx.eval(l4.st, l4_mx, l23_sheet.st, sh_mx)
            l4_rates = np.array(l4_mx, dtype=np.float32)
            sh_ant = np.array(sh_mx, dtype=np.float32).reshape(W, n_bins_w, 512)[:, :, 256:]
            a2_out = a2.run_chunk(word_ids, pw1, pw2, do_learn=False, learn_sem_conj=False, n_bins_w=n_bins_w, word_clock=l5.word_clock)

            # Accumulate real L4_2 HH spike vector for pw1
            r_pre_cur = a2_out["l4_cur_rates"].reshape(W, n_bins_w, NE_A2)[:, :6, :].mean(axis=1)
            for wi in range(W):
                w_p = int(pw1[wi])
                if w_p >= 2:
                    spk_emb_sum[w_p] += r_pre_cur[wi]
                    spk_emb_cnt[w_p] += 1.0

            cached_chunks.append((word_ids, pw1, pw2, bos_arr, l4_rates, sh_ant, a2_out))

        # Probe REAL dt=0.10 ms HH SPIKE rates of Area 2 L4_2 on held-out split!
        H_spk = spk_emb_sum / np.maximum(spk_emb_cnt[:, None], 1.0)
        H_spk = np.maximum(0.0, H_spk - 0.70 * H_spk[2:].mean(axis=0, keepdims=True))
        auc_spk = probe_emergent_semantics(H_spk, vocab, w2i, f"REAL dt=0.10ms HH SPIKES of Area 2 L4_2 on {split_name} (Unseen Stories!)")

        rng_shuf = np.random.default_rng(999)
        perm_syn = rng_shuf.permutation(64)
        perm_cj  = rng_shuf.permutation(n_cj_sem)

        def eval_arm(
            tag: str,
            use_a2_syn: bool = False,
            use_a2_cj: bool = False,
            use_a2_top: bool = False,
            use_l23_ent: bool = False,
            w_l23_rec: float = 0.0,
            shuffle_a2: bool = False,
            g_sd_9: float = 0.075,
            g_sd_10: float = 0.075,
            g_sd_11: float = 0.085,
            syn_sc: float = 1.0,
            cj_sc: float = 1.0,
            top_sc: float = 1.0,
            ent_sc: float = 1.0,
            ref_d0=None,
        ):
            W_use = W128_base.copy()
            # Map selected Area 2 / L2/3_1 top-down weights into W_use
            W_a2_loc = np.zeros_like(W_word_a2)
            if use_l23_ent:
                W_a2_loc[0:256] = W_word_a2[0:256] * ent_sc
            if use_a2_top:
                W_a2_loc[256:320] = W_word_a2[256:320] * top_sc
            if use_a2_syn:
                if shuffle_a2:
                    W_a2_loc[320:384] = W_word_a2[320:384][perm_syn] * syn_sc
                    W_a2_loc[384:448] = W_word_a2[384:448][perm_syn] * syn_sc
                else:
                    W_a2_loc[320:384] = W_word_a2[320:384] * syn_sc
                    W_a2_loc[384:448] = W_word_a2[384:448] * syn_sc
            if use_a2_cj:
                if shuffle_a2:
                    W_a2_loc[704 : 704 + n_cj_sem] = W_word_a2[704 : 704 + n_cj_sem][perm_cj] * cj_sc
                else:
                    W_a2_loc[704 : 704 + n_cj_sem] = W_word_a2[704 : 704 + n_cj_sem] * cj_sc

            for g in range(128):
                wids = cell_word_128[g * NE_MC : (g + 1) * NE_MC]
                W_use[g, ch_br9_0:, :] = W_a2_loc[:, wids]
                if w_l23_rec > 0.0:
                    for sl in range(256):
                        tw = int(ant_slot_to_word[sl])
                        if tw >= 2:
                            m_cell = (wids == tw)
                            if np.any(m_cell):
                                W_use[g, ch_a2_syn_0 + 128 + sl, m_cell] = w_l23_rec

            l5.W_5area = mx.array(W_use.reshape(-1)); mx.eval(l5.W_5area)
            l5.reset_state(reset_weights=False, preserve_i_exc=False)
            l5.conj_tri.alloc_has_unk[:] = l4.alloc_has_unk[:l4.n_post]
            l5.conj_4g.alloc_has_unk[:]  = l4.alloc_has_unk[l4.n_post:]

            t0 = time.perf_counter()
            all_rs = []
            for word_ids, pw1, pw2, bos_arr, l4_rates, sh_ant, a2_out in cached_chunks:
                W = len(word_ids); n_bins_tot = W * n_bins_w
                raw_pre = np.zeros((n_bins_tot, l5.n_pre_5), dtype=np.float32)
                for wi in range(W):
                    b0 = wi * n_bins_w; p1_i, p2_i = int(pw1[wi]), int(pw2[wi])
                    if 0 <= p1_i < 256: raw_pre[b0:b0 + n_bins_w, p1_i] = dec1
                    if 0 <= p2_i < 256: raw_pre[b0:b0 + n_bins_w, 256 + p2_i] = dec2
                    if bos_arr[wi] > 0.05: raw_pre[b0:b0 + 6, ch_bos] = bos_arr[wi] * 1.4
                    raw_pre[b0:b0 + n_bins_w, ch_uni] = dec_u
                raw_pre[:, l5.ch_tri_0:l5.ch_tri_1] = np.clip(l4_rates[:, :l4.n_post] / 60.0, 0.0, 2.0) * 1.9
                raw_pre[:, l5.ch_4g_0:l5.ch_4g_1]   = np.clip(l4_rates[:, l4.n_post:] / 50.0, 0.0, 2.0) * 1.8

                if use_l23_ent:
                    s1 = np.maximum(0.0, sh_ant - 2.0); s1[:, 6:, :] = 0.0
                    raw_pre[:, ch_br9_0 : ch_br9_0 + 256] = pv_norm_bins(s1.reshape(n_bins_tot, 256), floor_sum=20.0, scale=1.4, cap=1.5)
                if use_a2_top:
                    s2 = np.maximum(0.0, a2_out["l23_top_rates"].reshape(W, n_bins_w, NE_A2) - 2.0); s2[:, 6:, :] = 0.0
                    raw_pre[:, ch_br9_0 + 256 : ch_br9_0 + 320] = pv_norm_bins(s2.reshape(n_bins_tot, NE_A2), floor_sum=18.0, scale=1.4, cap=1.5)
                if use_a2_syn:
                    c1 = a2_out["l4_cur_rates"].reshape(W, n_bins_w, NE_A2).copy(); c1[:, 6:, :] = 0.0
                    c2 = a2_out["l4_prev_rates"].reshape(W, n_bins_w, NE_A2).copy(); c2[:, 6:, :] = 0.0
                    raw_pre[:, ch_a2_syn_0 : ch_a2_syn_0 + 64] = pv_norm_bins(c1.reshape(n_bins_tot, NE_A2), floor_sum=25.0, scale=1.35, cap=1.5)
                    raw_pre[:, ch_a2_syn_0 + 64 : ch_a2_syn_0 + 128] = pv_norm_bins(c2.reshape(n_bins_tot, NE_A2), floor_sum=25.0, scale=1.10, cap=1.3)
                if w_l23_rec > 0.0:
                    sr = np.clip(np.maximum(0.0, sh_ant - 2.0) / 14.0, 0.0, 1.5); sr[:, 6:, :] = 0.0
                    raw_pre[:, ch_a2_syn_0 + 128 : ch_a2_syn_0 + 384] = sr.reshape(n_bins_tot, 256)
                if use_a2_cj:
                    scj = a2_out["sem_cj_rates"].reshape(W, n_bins_w, n_cj_sem).copy(); scj[:, 6:, :] = 0.0
                    raw_pre[:, ch_a2_cj_0 : ch_a2_cj_0 + n_cj_sem] = np.clip(scj.reshape(n_bins_tot, n_cj_sem) / 55.0, 0.0, 1.8) * 1.45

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
                    g_sd_9, 0.022, 1.15, 1.25,
                    g_sd_10, g_sd_11, 0.0, 0.0,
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
            res = evaluate_predictions(rate_scores_to_linear_probs(rs_all, eps=0.015), ev_ids, ev_sid, vocab, w2i, raw_scores=rs_all)
            b_m2 = paired_story_bootstrap(res, ref_m2)
            b_m3 = paired_story_bootstrap(res, ref_m3)
            b_d0 = paired_story_bootstrap(res, ref_d0) if ref_d0 is not None else None
            d0_str = f"ΔD0={b_d0['delta_nll']:+.4f} {b_d0['ci95_nll']} p={b_d0['p_nll_better']:.3f}" if b_d0 else "ANCHOR (Area 1)"
            print(
                f"  [{tag:42s}] T1={res['top1']:5.2f}% T5={res['top5']:5.2f}% PPL={res['ppl']:5.2f} (NLL={res['nll']:.4f}) Z0={res['z0_pct']:4.2f}% | "
                f"Pron={res['pron_1v1']:4.1f}% Name={res['name_auc']:4.1f}% | {d0_str} | ΔMKN3={b_m3['delta_nll']:+.4f} p={b_m3['p_nll_better']:.3f} ({len(ev_ids)/(time.perf_counter()-t0):.0f}w/s)"
            )
            return dict(tag=tag, metrics=strip_private(res), vs_d0=b_d0, vs_mkn2=b_m2, vs_mkn3=b_m3), res

        print(f"\n  === PAIRED SAME-CHECKPOINT DOUBLE TRIPLE-LAYER ABLATIONS ON {split_name} (ZERO HIPPOCAMPUS!) ===")
        rec_d0, res_d0 = eval_arm("D0: Area 1 Single Triple-Layer ONLY", ref_d0=None)
        rec_d1, _      = eval_arm("D1: + Shuffled Area 2 Control (iso-param)", use_a2_syn=True, use_a2_cj=True, shuffle_a2=True, ref_d0=res_d0)
        rec_d2, _      = eval_arm("D2: + Area 2 Stream A (L4_2 + SemConj)",    use_a2_syn=True, use_a2_cj=True, ref_d0=res_d0)
        rec_d3, _      = eval_arm("D3: + Area 2 Stream A + Stream B (Topic)",    use_a2_syn=True, use_a2_cj=True, use_a2_top=True, ref_d0=res_d0)
        rec_d4, _      = eval_arm("D4: FULL Double Triple (+L2/3_1 Assoc+Rec)",  use_a2_syn=True, use_a2_cj=True, use_a2_top=True, use_l23_ent=True, w_l23_rec=0.055, ref_d0=res_d0)
        return dict(split=split_name, auc_spk=auc_spk, arms=[rec_d0, rec_d1, rec_d2, rec_d3, rec_d4])

    val_report = run_eval_split("Val (10k, 64 stories)", va_ids, va_sid, r_m2, r_m3)
    out_json = dict(
        experiment="Exp31_Double_Triple_Layer_HH_Emergent_Semantics",
        baselines=dict(mkn2=strip_private(r_m2), mkn3=strip_private(r_m3), mkn3_cache=strip_private(r_mc)),
        emergent_probes=dict(auc_L4_2_syn=auc_syn, auc_L23_2_top=auc_top, auc_L4_2_val_spikes=val_report["auc_spk"]),
        rheobase_12br=dict(L5b_Top=round(ir_top, 2), L5b_Mid=round(ir_mid, 2), L5s_Hot=round(ir_hot, 2)),
        val_10k=val_report,
    )
    with open(out_json_path, "w") as f:
        json.dump(out_json, f, indent=2)
    print("\nSaved results/exp31_double_triple_val10k.json")


if __name__ == "__main__":
    main()
