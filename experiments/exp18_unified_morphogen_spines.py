"""Experiment 18: Unified Self-Wiring, Self-Differentiating HH Cortex
(Phase 2 Morphogen-Gradient Sheet + Aim 2 Zero-Dict Physical Spine Creation/Maturation/Microglia Pruning).

Combines:
  1. ONE unified 2,560-neuron Morphogen-Gradient HH Cortical Sheet (16 spatial columns along x in [0, 1],
     zero hand-coded Area 1 STM Context or Area 2 STM Item boxes!) with smooth anterior-posterior
     gradients in tau_NMDA (30 -> 500 ms), g_CAN (0 -> 0.24), w_ee recurrence, and anterior BOS clearance.
  2. Zero-Dict Physical Structural Spine Association Zone (`StructuralConjunctiveHHArea`, 4,096 tri +
     3,072 4-gram HH/PV neurons) driven by a structural critical period (high initial filopodia sprouting
     and microglia pruning of unmatured/stale spines -> stabilized adult mushroom connectome).
  3. Area 3 11-Comp Predictive Cortex (64 minicolumns = 5,376 HH/PV/DI neurons, 40,960 fast 30 ms NMDA
     branches) with familiarity-gated heterogeneous DI and microglia synaptic pruning (w < 0.0015 -> 0).

Simultaneously benchmarks on 16k/2.5k TinyStories AND records real developmental snapshots
(BEFORE organizing at word 0, MID critical period at word 3,200, and AFTER organizing at word 16,000)
into `viz/self_assembly_trace.json` for persistent GPT-6.3 interactive visualization!

Usage:
  PYTHONPATH=.:src .venv/bin/python -u experiments/exp18_unified_morphogen_spines.py
"""

import json
import os
import time
import numpy as np
import mlx.core as mx

from hh_cortex_lm.morphogen_cortex import MorphogenCorticalSheet
from hh_cortex_lm.cortex_5area import (
    FiveAreaHHCortex,
    _LTM11_SPARSE_KERNEL,
    NE_MC, NI_MC, NI_DEND, TG_MC, MAX_ACT_BIN, MAX_ELIG_W,
)
from hh_cortex_lm.neurons import SYN_PARAMS
from experiments.exp01_stm_ltm_plasticity import (
    load_tinystories,
    MALE_PRONOUNS,
    FEMALE_PRONOUNS,
    COMMON_NAMES,
)
from experiments.exp04_code_sparsity_graded import decode_reverse_cosine
from experiments.exp06_20core_scale_and_us import calibrated_softmax_ppl
from experiments.exp08_disjoint_calibrated_hh import build_disjoint_minicolumn_code
from experiments.exp10_thermometer_stm_16k import compute_exact_ceilings
from experiments.exp11_4area_conjunctive_hh import compute_trigram_ceiling
from experiments.exp14_calibrated_sst_consolidation import base_kw_exp13_anchor
from experiments.exp17_morphogen_cortex import lag_autocorr


PROBE_PASSAGE = [
    "once", "upon", "a", "time", "there", "was", "a", "little", "girl", "named", "lily",
    "she", "went", "to", "the", "park", "and", "she", "saw", "a", "big", "dog",
    "lily", "was", "so", "happy", "that", "she", "played", "with", "the", "dog",
]


def main():
    t_start = time.perf_counter()
    n_train, n_eval = 16000, 2500
    print("=" * 154)
    print("EXP 18: UNIFIED SELF-WIRING, SELF-DIFFERENTIATING HH CORTEX (Morphogen Sheet + Zero-Dict Physical Spines + Microglia Pruning)")
    print("=" * 154)

    ids, vocab, w2i = load_tinystories(max_tokens=n_train + n_eval, vocab_size=256)
    train_ids, eval_ids = ids[:n_train], ids[n_train:]
    passage_ids = np.array([w2i[w] for w in PROBE_PASSAGE], dtype=np.int32)
    ceil = compute_exact_ceilings(train_ids, eval_ids, len(vocab), w2i["<eos>"])
    ceil.update(compute_trigram_ceiling(train_ids, eval_ids, len(vocab), w2i["<eos>"]))
    print(
        f"  Corpus: {n_train} train + {n_eval} eval | "
        f"Bigram: T1={ceil['bigram_top1_pct']}% T5={ceil['bigram_top5_pct']}% PPL={ceil['bigram_ppl']} | "
        f"Trigram: T1={ceil['trigram_top1_pct']}% T5={ceil['trigram_top5_pct']}% PPL={ceil['trigram_ppl']}\n"
    )

    # 1. Unified 16-column Developmental Morphogen Sheet (3,840 HH/PV neurons, 16 cols x 32 micro-assemblies = 512 ch, ZERO hand-coded STM!)
    sheet = MorphogenCorticalSheet(
        vocab_size=256, p_col=16, n_grp=32, dt=0.10, seed=7,
        use_morphogens=True, use_critical_period=True,
    )
    # Reverse lookup (col, grp) -> word for diagnostic telemetry only (never used in dynamics!)
    _wd_np = np.array(sheet.word_drive_mx, dtype=np.float32).reshape(16, 256, 32)
    ant_slot_word = {}
    for _w in range(2, 256):
        for _c in range(8, 16):
            _gs = np.where(_wd_np[_c, _w] > 0.5)[0]
            if len(_gs):
                ant_slot_word[(_c, int(_gs[0]))] = vocab[_w]

    # 2. Structural-Spine Association Zone + 64-mc Area 3 Predictive Cortex (use_stm=False! Sheet replaces Areas 1 & 2!)
    cortex = FiveAreaHHCortex(
        vocab_size=256, p_ltm=64, dt=0.10, seed=7,
        use_stm=False,
        use_conj_tri=True, use_conj_4g=True, use_semantic=False,
        allow_unk_conj=True, allow_bos=True,
        use_item256=True, boundary_circuit=True,
        p_tri_mc=64, p_4g_mc=48,
        structural_conj=True, w_nascent_tri=1.00, w_nascent_4g=0.50,
        extra_stm_ch=256,
    )
    C, mc_ibg = build_disjoint_minicolumn_code(256, p_ltm=64, hetero_span=0.85, seed=7)
    cortex.word_ltm_codes = C
    cortex.mc_ibg = mx.array(mc_ibg)
    cortex.reset_state(reset_weights=True)

    # Route the 512 unified morphogen-sheet channels cleanly into Area 3's distal apical branches (8 & 9):
    #   Posterior/Mid cols 0..7 (256 ch)  -> branch 8 (fast sensory + middle NMDA associative reverberation)
    #   Anterior cols 8..15 (256 ch)      -> branch 9 (ZERO-COLLISION selective entity I_CAN working memory, unvetoed!)
    ch0 = cortex.ch_bank_0
    ch_bos = ch0 + 512
    cortex.ch2br[ch0 : ch0 + 256] = 8
    cortex.ch2br[ch0 + 256 : ch0 + 512] = 9
    cortex.ch2br[ch_bos] = 8

    kw = base_kw_exp13_anchor()
    kw.update(
        tau_NMDA_ltm=30.0, dec_cut=6, dec1_amp=1.8, dec2_amp=1.4, tri_amp=1.9, g4_amp=1.8,
        ampa_gain=1.40, nmda_gain=1.50, us_v_half=-16.5, us_v_beta=6.5,
        g_sd_basal=0.074, g_sd_obl=0.092, g_sd_api=0.060, g_sd_9=0.078,
        w_max=0.52, w_max_obl=0.68, w_max_api=0.28,
        I_bg_e=6.80, I_teach=13.8, burst_th=7,
        eta_skip2=0.75, eta_tri=1.60, eta_4g=1.35, eta_distal=2.80,
        br9_alpha=0.006, br9_base_mult=1.15, br9_gain=0.65,
        exc_spk_scale=0.060, exc_v_scale=0.15, eta_exc=0.003,
        w_conj_to_di=0.055, w_di_to_basal=0.032, tau_GABA_basal=15.0,
        di_fam_gated=True, di_het=True, unk_rel=0.25,
        tri_rule_mode=2, alpha_tri_hebb=0.115,
        ampa_weak_boost=0.80, ampa_weak_K=0.022, nmda_weak_boost=1.60,
        w_prune=0.0015,
        conj_tau_nmda_ms=25.0, conj_g_ampa_in=0.040, conj_g_nmda_in=0.20, conj_g_nmda_4g=0.19, conj_I_bg_e=0.10,
        eta_min=0.004, cons_tau_s=300.0, cons_inc=0.025,
    )

    def run_unified_chunk(word_ids: np.ndarray, do_learn: bool, maturity: float, return_sheet: bool = False):
        word_ids = np.asarray(word_ids, dtype=np.int32)
        W = len(word_ids)
        dt = 0.10; n_bins_w = 15; b_steps = 100; pre_start = 2; pre_bins = 8; teach_end = 13
        n_bins_tot = W * n_bins_w

        # Causal boundary-respecting context history
        pw1_arr = np.empty(W, dtype=np.int32)
        pw2_arr = np.empty(W, dtype=np.int32)
        pw3_arr = np.empty(W, dtype=np.int32)
        bos_arr = np.zeros(W, dtype=np.float32)
        p1, p2, p3 = cortex.prev_word_id, cortex.prev2_word_id, cortex.prev3_word_id
        bos_tr = cortex.bos_trace
        bos_dec = float(np.exp(-(n_bins_w * 0.010) / 0.30))
        for wi in range(W):
            pw1_arr[wi] = p1
            pw2_arr[wi] = -1 if (p1 == 1) else p2
            pw3_arr[wi] = -1 if (p1 == 1 or p2 == 1) else p3
            bos_arr[wi] = bos_tr
            wc = int(word_ids[wi])
            p3, p2, p1 = p2, p1, wc
            bos_tr = 1.0 if (wc == 1) else (bos_tr * bos_dec)
        cortex.prev_word_id, cortex.prev2_word_id, cortex.prev3_word_id = p1, p2, p3
        cortex.bos_trace = bos_tr

        # 1. Run Unified Morphogen Sheet (2,560 HH/PV) + Physical Structural-Spine Association (8,960 HH/PV)
        sheet_r = sheet.run_chunk(word_ids, maturity=maturity, n_bins_w=n_bins_w, pre_bins=pre_bins, teach_end=teach_end)
        recycled_chs = []
        tri_mx = cortex.conj_tri.run_chunk(
            pw1_arr, pw2_arr, pw3_arr, do_learn=do_learn,
            I_bg_e=kw["conj_I_bg_e"], g_ampa_in=kw["conj_g_ampa_in"], g_nmda_in=kw["conj_g_nmda_in"],
            tau_nmda_ms=kw["conj_tau_nmda_ms"], n_bins_w=n_bins_w, sync=False, word_clock=cortex.word_clock,
        )
        if cortex.conj_tri.last_recycled_cids:
            recycled_chs.extend(cortex.ch_tri_0 + cid for cid in cortex.conj_tri.last_recycled_cids)
        g4_mx = cortex.conj_4g.run_chunk(
            pw1_arr, pw2_arr, pw3_arr, do_learn=do_learn,
            g_ampa_in=kw["conj_g_ampa_in"], g_nmda_in=kw["conj_g_nmda_4g"],
            tau_nmda_ms=kw["conj_tau_nmda_ms"], n_bins_w=n_bins_w, sync=False, word_clock=cortex.word_clock,
        )
        if cortex.conj_4g.last_recycled_cids:
            recycled_chs.extend(cortex.ch_4g_0 + cid for cid in cortex.conj_4g.last_recycled_cids)
        mx.eval(cortex.conj_tri.st, tri_mx, cortex.conj_4g.st, g4_mx)

        # 2. Assemble delayed presynaptic stream
        raw_pre = np.zeros((n_bins_tot, cortex.n_pre_5), dtype=np.float32)
        dec1 = np.exp(-np.arange(n_bins_w, dtype=np.float32) * 10.0 / 90.0) * kw["dec1_amp"]; dec1[6:] = 0.0
        dec2 = np.exp(-np.arange(n_bins_w, dtype=np.float32) * 10.0 / 120.0) * kw["dec2_amp"]; dec2[6:] = 0.0
        for wi in range(W):
            b0 = wi * n_bins_w
            p1_i, p2_i = int(pw1_arr[wi]), int(pw2_arr[wi])
            if 0 <= p1_i < 256: raw_pre[b0:b0 + n_bins_w, p1_i] = dec1
            if 0 <= p2_i < 256: raw_pre[b0:b0 + n_bins_w, 256 + p2_i] = dec2
            if bos_arr[wi] > 0.05: raw_pre[b0:b0 + 6, ch_bos] = bos_arr[wi] * 1.2

        raw_pre[:, cortex.ch_tri_0:cortex.ch_tri_1] = np.clip(np.array(tri_mx, dtype=np.float32) / 60.0, 0.0, 2.0) * kw["tri_amp"]
        raw_pre[:, cortex.ch_4g_0:cortex.ch_4g_1] = np.clip(np.array(g4_mx, dtype=np.float32) / 50.0, 0.0, 2.0) * kw["g4_amp"]
        # Posterior/Mid (cols 0..7): transient sensory/NMDA rates normalized by /35 Hz;
        # Anterior (cols 8..15): delay-period I_CAN working-memory rates (6-14 Hz) normalized by /12 Hz!
        sh_flat = sheet_r.reshape(n_bins_tot, 512)
        raw_pre[:, ch0:ch0 + 256] = np.clip(np.maximum(0.0, sh_flat[:, :256] - 2.0) / 35.0, 0.0, 1.3)
        raw_pre[:, ch0 + 256:ch0 + 512] = np.clip(np.maximum(0.0, sh_flat[:, 256:] - 2.0) / 12.0, 0.0, 1.3)

        delayed_pre = np.empty_like(raw_pre)
        delayed_pre[:2] = cortex.delay_tail_5
        delayed_pre[2:] = raw_pre[:-2]
        cortex.delay_tail_5 = raw_pre[-2:].copy()

        # Structural critical period: mildly elevated initial apical/structural plasticity, keeping fast 30ms GluN2A clean!
        eta_now = 0.020 * (1.35 - 0.35 * maturity)
        packed = cortex._pack_sparse_active(
            delayed_pre, W, n_bins_w, pre_start, pre_bins, do_learn=do_learn,
            eta_max=eta_now, eta_min=kw["eta_min"], cons_tau_s=kw["cons_tau_s"], cons_inc=kw["cons_inc"],
            di_fam_gated=True, fam_tau_s=600.0, fam_inc=0.18, unk_rel=0.25, di_4g_scale=0.35,
        )
        bin_cnt, bin_ch, bin_br, bin_val, bin_di_drv, w_cnt, w_ch, w_br, w_val, w_eta, w_mat = packed
        targets = C[word_ids]
        fprm = np.array([
            dt, np.exp(-dt / SYN_PARAMS.tau_AMPA), np.exp(-dt / kw["tau_NMDA_ltm"]), np.exp(-dt / SYN_PARAMS.tau_GABA),
            0.0012 * (512.0 / NE_MC) * kw["pv_scale"], 0.0080 * (128.0 / NI_MC) * kw["pv_scale"],
            kw["I_bg_e"], 0.14, kw["I_teach"], kw["w_max"], kw["eta_tri"], kw["eta_distal"],
            kw["ampa_gain"], kw["nmda_gain"], kw["ast_beta"], kw["ast_th_hz"], dt / 1000.0,
            6.0, 0.02, 0.0, kw["eta_exc"], kw["exc_max"], kw["exc_min"],
            kw["us_v_half"], kw["us_v_beta"], kw["soma_v_half"], kw["soma_v_beta"],
            kw["g_sd_basal"], kw["g_sd_obl"], kw["g_sd_api"], kw["w_max_obl"], kw["w_max_api"],
            kw["spk_scale"], kw["i_noise_std"], 1.0, kw["exc_spk_scale"], kw["exc_v_scale"],
            kw["w_conj_to_di"], kw["w_di_to_basal"], np.exp(-dt / kw["tau_GABA_basal"]),
            kw["eta_skip2"], kw["eta_4g"], kw["ampa_weak_boost"], kw["ampa_weak_K"], kw["alpha_tri_hebb"],
            kw["nmda_weak_boost"], kw["w_prune"], 0.05,
            kw["g_sd_9"], kw["br9_alpha"], kw["br9_base_mult"], kw["br9_gain"],
        ], dtype=np.float32)
        br9_ch0 = -1  # Arm 18f-A: competitive local r_use = r_loc on Branch 9 with Bugs A+B+C fixed & 4-grp PM!
        iprm = mx.array(np.array([W, b_steps, n_bins_w, pre_bins, teach_end, int(kw["burst_th"]), pre_start, 2, br9_ch0], dtype=np.int32))
        w_out_shape = cortex.W_5area.shape if do_learn else (1,)
        p9_out_shape = cortex.p_br9.shape if do_learn else (1,)
        out = _LTM11_SPARSE_KERNEL(
            inputs=[
                cortex.lut, iprm, mx.array(fprm), cortex.mc_st_5, cortex.W_5area, cortex.p_br9, cortex.mc_ibg, cortex.di_prm_het, mx.array(targets),
                mx.array(bin_cnt), mx.array(bin_ch.reshape(-1)), mx.array(bin_br.reshape(-1)), mx.array(bin_val.reshape(-1)), mx.array(bin_di_drv),
                mx.array(w_cnt), mx.array(w_ch.reshape(-1)), mx.array(w_br.reshape(-1)), mx.array(w_val.reshape(-1)), mx.array(w_eta.reshape(-1)), mx.array(w_mat.reshape(-1)),
            ],
            grid=(cortex.p_ltm * TG_MC, 1, 1), threadgroup=(TG_MC, 1, 1),
            template=[("NE_MC", NE_MC), ("NI_MC", NI_MC), ("NI_DEND", NI_DEND), ("TG_MC", TG_MC),
                      ("P_LTM", cortex.p_ltm), ("NPRE", cortex.n_pre_5), ("MAX_ACT", MAX_ACT_BIN), ("MAX_ELIG", MAX_ELIG_W), ("LEARN", 1 if do_learn else 0)],
            output_shapes=[cortex.mc_st_5.shape, w_out_shape, p9_out_shape, (W, cortex.n_ltm_e), (W, cortex.n_ltm_e), (W, cortex.n_ltm_e)],
            output_dtypes=[mx.float32] * 6,
        )
        cortex.mc_st_5, W_new, p9_new, pred_spk, teach_spk, _ = out
        if do_learn:
            if recycled_chs:
                m_np = np.ones((1, cortex.n_pre_5, 1), dtype=np.float32)
                m_np[0, recycled_chs, 0] = 0.0
                W_new = (W_new.reshape(cortex.p_ltm, cortex.n_pre_5, NE_MC) * mx.array(m_np)).reshape(-1)
                cortex.fam_f[recycled_chs] = 0.0; cortex.fam_t[recycled_chs] = cortex.word_clock
                cortex.consol_c[recycled_chs] = 0.0; cortex.consol_t[recycled_chs] = cortex.word_clock
            cortex.W_5area = W_new
            cortex.p_br9 = p9_new
        mx.eval(cortex.mc_st_5, cortex.W_5area, cortex.p_br9, pred_spk, teach_spk)
        if return_sheet:
            return np.array(pred_spk, np.float32), np.array(teach_spk, np.float32), sheet_r.reshape(W, n_bins_w, 16, 32).mean(axis=1)
        return np.array(pred_spk, np.float32), np.array(teach_spk, np.float32)

    def capture_developmental_snapshot(stage_id: str, label: str, words_seen: int, maturity: float) -> dict:
        """Freeze weights & record a rich snapshot of self-organization on the 32-word probe passage + 512-word eval slice."""
        # Save ALL live dynamic states (including input_hab!) so snapshots NEVER contaminate training!
        snap_sh = sheet.st
        snap_hab = sheet.input_hab.copy()
        snap_ltm = (cortex.mc_st_5, cortex.conj_tri.st, cortex.conj_4g.st, cortex.delay_tail_5.copy(),
                    cortex.prev_word_id, cortex.prev2_word_id, cortex.prev3_word_id, cortex.bos_trace, cortex.word_clock)

        sheet.reset_state()
        cortex.reset_state(reset_weights=False)
        # 1) Measure spatial timescale gradient across the 16 columns on 512 words
        _, _, sh_512 = run_unified_chunk(eval_ids[:512], do_learn=False, maturity=maturity, return_sheet=True)
        col_ac1 = [round(lag_autocorr(sh_512[:, c, :], 1), 3) for c in range(16)]
        col_ac5 = [round(lag_autocorr(sh_512[:, c, :], 5), 3) for c in range(16)]
        col_hz = [round(float(sh_512[:, c, :].mean()), 2) for c in range(16)]

        # 2) Measure structural connectome & spine metrics
        W_all = cortex.get_W_dense()
        W_sh = W_all[:, ch0:ch0 + 512].reshape(cortex.n_ltm_e, 16, 32)
        col_w_mean = [round(float(W_sh[:, c, :].mean()), 5) for c in range(16)]
        col_w_nz_pct = [round(100.0 * float(np.mean(W_sh[:, c, :] > 1e-6)), 1) for c in range(16)]
        basal_pruned_pct = round(100.0 * float(np.mean(W_all[:, :256] <= 1e-6)), 1)
        all_pruned_pct = round(100.0 * float(np.mean(W_all <= 1e-6)), 1)

        # Sample top-16 strongest morphogen-column->word links for visual mesh edges
        W_word_col = (C @ W_all[:, ch0:ch0 + 512]) / (C.sum(axis=1, keepdims=True) + 1e-6)  # (256, 512)
        probe_wids = list(dict.fromkeys(int(x) for x in passage_ids))
        col_to_word_edges = []
        for c in range(16):
            c_strengths = W_word_col[probe_wids, c * 32:(c + 1) * 32].max(axis=1)
            top_j = np.argsort(-c_strengths)[:3]
            for j in top_j:
                if c_strengths[j] > 0.00008:
                    col_to_word_edges.append(dict(col=c, word=vocab[probe_wids[int(j)]], w=round(float(c_strengths[j]), 4)))

        # Sample 32 representative Area 4 physical spine neurons (showing nascent vs mature vs empty/pruned!)
        tri_w = cortex.conj_tri.spine_w[:, 0]
        tri_src = cortex.conj_tri.spine_src
        g4_w = cortex.conj_4g.spine_w[:, 0]
        g4_src = cortex.conj_4g.spine_src
        sample_tri_spines = []
        idx_pool = np.linspace(0, min(512, len(tri_w) - 1), 32, dtype=int)
        for cid in idx_pool:
            s0, s1 = int(tri_src[cid, 0]), int(tri_src[cid, 1])
            st_lbl = "mature" if tri_w[cid] >= 0.95 else ("nascent" if s0 >= 0 else "empty")
            sample_tri_spines.append(dict(
                id=int(cid), state=st_lbl, weight=round(float(tri_w[cid]), 2),
                motif=f"{vocab[s1]} {vocab[s0]}" if (s0 >= 0 and s1 >= 0) else None,
            ))

        # 3) Warm up realistic reading habituation (512 words) + <eos> boundary, then record the 32-word probe passage!
        sheet.reset_state()
        cortex.reset_state(reset_weights=False)
        _ = run_unified_chunk(np.append(eval_ids[:512], w2i["<eos>"]), do_learn=False, maturity=maturity, return_sheet=False)
        ps_p, _, sh_p = run_unified_chunk(passage_ids, do_learn=False, maturity=maturity, return_sheet=True)
        _, rs_p = decode_reverse_cosine(ps_p, C)
        passage_steps = []
        p_t1 = p_t5 = 0
        for t in range(len(passage_ids)):
            wid = int(passage_ids[t])
            sc = rs_p[t].copy(); sc[0] = -1e9
            top5_i = np.argsort(-sc)[:5]
            probs = np.maximum(rs_p[t, 1:], 0.0) + 0.015
            probs = probs / probs.sum()
            if t > 0:
                rk = 1 + int(np.sum(sc[1:] > sc[wid]))
                if rk == 1: p_t1 += 1
                if rk <= 5: p_t5 += 1
            else:
                rk = None
            active_ant = [
                ant_slot_word[(c, g)]
                for c in range(8, 16)
                for g in range(32)
                if sh_p[t, c, g] > 5.0 and (c, g) in ant_slot_word
            ]
            passage_steps.append(dict(
                step=t, word=vocab[wid], rank=rk,
                col_hz_16=[round(float(x), 1) for x in sh_p[t].mean(axis=1)],
                active_ant_words=active_ant,
                top3=[dict(word=vocab[int(j)], prob=round(float(probs[j - 1]), 3)) for j in top5_i[:3]],
            ))

        # Restore ALL live dynamic states identically
        sheet.st = snap_sh
        sheet.input_hab[:] = snap_hab
        (cortex.mc_st_5, cortex.conj_tri.st, cortex.conj_4g.st, cortex.delay_tail_5,
         cortex.prev_word_id, cortex.prev2_word_id, cortex.prev3_word_id, cortex.bos_trace, cortex.word_clock) = snap_ltm

        return dict(
            id=stage_id,
            label=label,
            words_seen=words_seen,
            maturity=round(maturity, 2),
            passage_top1_pct=round(100.0 * p_t1 / (len(passage_ids) - 1), 1),
            passage_top5_pct=round(100.0 * p_t5 / (len(passage_ids) - 1), 1),
            col_ac_lag1=col_ac1,
            col_ac_lag5=col_ac5,
            col_mean_hz=col_hz,
            col_ltm_w_mean=col_w_mean,
            col_ltm_active_pct=col_w_nz_pct,
            basal_pruned_zero_pct=basal_pruned_pct,
            all_pruned_zero_pct=all_pruned_pct,
            tri_spines=dict(
                created=cortex.conj_tri.n_spines_created,
                matured=cortex.conj_tri.n_spines_matured,
                pruned=cortex.conj_tri.n_spines_pruned,
                active_mature=cortex.conj_tri.n_allocated,
            ),
            g4_spines=dict(
                created=cortex.conj_4g.n_spines_created,
                matured=cortex.conj_4g.n_spines_matured,
                pruned=cortex.conj_4g.n_spines_pruned,
                active_mature=cortex.conj_4g.n_allocated,
            ),
            sample_tri_spines=sample_tri_spines,
            col_to_word_edges=col_to_word_edges,
            passage_steps=passage_steps,
        )

    # Snapshot 0: BEFORE organizing (Word 0 — neonatal undifferentiated sheet!)
    print("  [1/4] Capturing BEFORE-organization snapshot (Word 0 — neonatal sheet)...")
    snap_before = capture_developmental_snapshot("before", "Before Organizing (Word 0 — Neonatal Sheet)", 0, 0.0)
    print(f"        BEFORE: Passage T1={snap_before['passage_top1_pct']}% T5={snap_before['passage_top5_pct']}% | BasalPruned={snap_before['basal_pruned_zero_pct']}% | Spines(Tri/4G)={snap_before['tri_spines']['active_mature']}/{snap_before['g4_spines']['active_mature']}")

    # Train across 16,000 continuous words (with Mid Critical Period snapshot at word 3,072!)
    print("  [2/4] Training Unified Morphogen + Physical-Spine HH Cortex across 16,000 words...")
    t0 = time.perf_counter()
    chunk_size = 256
    crit_words = 4000.0
    snap_mid = None
    burst_tp = burst_fn = burst_fp = burst_tn = 0
    for i in range(0, len(train_ids), chunk_size):
        mat = min(1.0, float(i) / crit_words)
        chunk = train_ids[i:i + chunk_size]
        _, t_spk = run_unified_chunk(chunk, do_learn=True, maturity=mat)
        is_tgt = C[chunk] > 0.5; is_bst = t_spk >= 7
        burst_tp += int(np.sum(is_tgt & is_bst)); burst_fn += int(np.sum(is_tgt & ~is_bst))
        burst_fp += int(np.sum(~is_tgt & is_bst)); burst_tn += int(np.sum(~is_tgt & ~is_bst))
        if snap_mid is None and i + chunk_size >= 3072:
            print("  [3/4] Capturing MID-CRITICAL-PERIOD snapshot (Word 3,072 — peak sprouting & pruning)...")
            snap_mid = capture_developmental_snapshot("mid", "Critical Period (Word 3,072 — Sprouting & Pruning)", i + chunk_size, mat)
            print(f"        MID   : Passage T1={snap_mid['passage_top1_pct']}% T5={snap_mid['passage_top5_pct']}% | BasalPruned={snap_mid['basal_pruned_zero_pct']}% | Spines(Tri/4G)={snap_mid['tri_spines']['active_mature']}/{snap_mid['g4_spines']['active_mature']}")
    train_s = time.perf_counter() - t0

    # Snapshot 2: AFTER organizing (Word 16,000 — mature self-organized cortex!)
    print("  [4/4] Capturing AFTER-organization snapshot (Word 16,000 — mature self-organized cortex) & evaluating on 2.5k...")
    snap_after = capture_developmental_snapshot("after", "After Organizing (Word 16,000 — Self-Organized Cortex)", len(train_ids), 1.0)

    # Full 2,500-word held-out evaluation
    sheet.reset_state()
    cortex.reset_state(reset_weights=False)
    t1 = time.perf_counter()
    all_rate = []
    for i in range(0, len(eval_ids), chunk_size):
        ps, _ = run_unified_chunk(eval_ids[i:i + chunk_size], do_learn=False, maturity=1.0)
        _, rs = decode_reverse_cosine(ps, C)
        all_rate.append(rs)
    eval_s = time.perf_counter() - t1

    rate_scores = np.concatenate(all_rate, axis=0)
    eos_id = w2i["<eos>"]
    male_ids = [w2i[w] for w in MALE_PRONOUNS if w in w2i]
    fem_ids = [w2i[w] for w in FEMALE_PRONOUNS if w in w2i]
    ext_names = list(dict.fromkeys(list(COMMON_NAMES) + ["timmy", "tim", "tom", "sam", "max", "ben", "lily", "mia", "lucy", "anna", "emma"]))
    name_ids = [w2i[w] for w in ext_names if w in w2i]
    tri_map = cortex.conj_tri.alloc_map

    t1_l, t5_l, rr_l, nll_l, kt_t1, kt_nll, pron_l, pron_pair_l, pron_pair_m, pron_pair_f, pron_subj_l, pron_cued_l, pron_uncued_l, name_l, sil_l = [], [], [], [], [], [], [], [], [], [], [], [], [], [], []
    pron_w = pron_lo = pron_tie0 = pron_tiep = 0
    w_he, w_she = w2i.get("he", -1), w2i.get("she", -1)
    w_his, w_him, w_her = w2i.get("his", -1), w2i.get("him", -1), w2i.get("her", -1)
    m_cues = {w2i[w] for w in ("timmy", "boy") if w in w2i}
    f_cues = {w2i[w] for w in ("lily", "girl") if w in w2i}
    seen_story = set()
    last_nm = {}
    for t in range(1, len(eval_ids)):
        wid = int(eval_ids[t])
        if wid == eos_id:
            last_nm.clear(); seen_story.clear(); continue
        if wid == 0: continue
        sc = rate_scores[t].copy(); sc[0] = -1e9
        better = int(np.sum(sc[1:] > sc[wid]))
        tied = int(np.sum(sc[1:] == sc[wid])) - 1
        rk = 1.0 + better + 0.5 * max(0, tied)
        hit1 = 1.0 if rk <= 1.0 else 0.0
        t1_l.append(hit1); t5_l.append(1.0 if rk <= 5.0 else 0.0); rr_l.append(1.0 / rk)
        sil_l.append(1.0 if sc[wid] <= 1e-6 else 0.0)
        rs = np.maximum(rate_scores[t, 1:], 0.0) + 0.015
        nll = -float(np.log(rs[wid - 1] / rs.sum()))
        nll_l.append(nll)
        p1, p2 = int(eval_ids[t - 1]), (int(eval_ids[t - 2]) if t >= 2 else -1)
        if p1 > 1 and p2 > 1 and ((p1, p2) in tri_map):
            kt_t1.append(hit1); kt_nll.append(nll)
        if wid in male_ids and fem_ids:
            pron_l.append(1.0 if sc[male_ids].mean() > sc[fem_ids].mean() else 0.0)
        elif wid in fem_ids and male_ids:
            pron_l.append(1.0 if sc[fem_ids].mean() > sc[male_ids].mean() else 0.0)
        # Exact 1-vs-1 case-matched gender pairs (he<->she, his<->her, him<->her; eval-only object/possessive check for her!)
        tgt_sc = cmp_sc = None; is_male_p = None; is_subj = False
        if wid == w_he and w_she >= 0:
            tgt_sc, cmp_sc, is_male_p, is_subj = float(sc[w_he]), float(sc[w_she]), True, True
        elif wid == w_she and w_he >= 0:
            tgt_sc, cmp_sc, is_male_p, is_subj = float(sc[w_she]), float(sc[w_he]), False, True
        elif wid == w_his and w_her >= 0:
            tgt_sc, cmp_sc, is_male_p = float(sc[w_his]), float(sc[w_her]), True
        elif wid == w_him and w_her >= 0:
            tgt_sc, cmp_sc, is_male_p = float(sc[w_him]), float(sc[w_her]), True
        elif wid == w_her and w_his >= 0:
            nxt_w = vocab[int(eval_ids[t + 1])] if t + 1 < len(eval_ids) else "<eos>"
            is_obj = nxt_w in ("<eos>", "and", "to", "in", "on", "with", "that", "was", "so", "for", "at", "up", "away", "out", "down")
            cmp_id = w_him if (is_obj and w_him >= 0) else w_his
            tgt_sc, cmp_sc, is_male_p = float(sc[w_her]), float(sc[cmp_id]), False
        if tgt_sc is not None:
            if tgt_sc > cmp_sc:
                ok = 1.0; pron_w += 1
            elif tgt_sc < cmp_sc:
                ok = 0.0; pron_lo += 1
            else:
                ok = 0.5
                if tgt_sc <= 1e-6: pron_tie0 += 1
                else: pron_tiep += 1
            pron_pair_l.append(ok)
            if is_male_p: pron_pair_m.append(ok)
            else: pron_pair_f.append(ok)
            if is_subj: pron_subj_l.append(ok)
            has_m = bool(seen_story & m_cues); has_f = bool(seen_story & f_cues)
            if has_m ^ has_f: pron_cued_l.append(ok)
            else: pron_uncued_l.append(ok)
        seen_story.add(wid)
        if wid in name_ids:
            if wid in last_nm and (t - last_nm[wid]) >= 10:
                oth = [j for j in name_ids if j != wid]
                name_l.append(float((np.sum(sc[wid] > sc[oth]) + 0.5 * np.sum(sc[wid] == sc[oth])) / len(oth)))
            last_nm[wid] = t

    sm_ppl, _ = calibrated_softmax_ppl(rate_scores, eval_ids, eos_id, cal_n=250)
    log_ppl, _ = calibrated_softmax_ppl(np.log(np.maximum(rate_scores, 0.0) + 0.015), eval_ids, eos_id, cal_n=250)
    b_sens = 100.0 * burst_tp / max(1, burst_tp + burst_fn)
    b_fp = 100.0 * burst_fp / max(1, burst_fp + burst_tn)
    wps = (len(train_ids) + len(eval_ids)) / (train_s + eval_s)

    summary = dict(
        name="Exp 18: Unified Morphogen Sheet + Zero-Dict Physical Spines + Microglia Pruning",
        n_total_hh_neurons=3840 + 5376 + 64 * 80 + 48 * 80,
        top1_pct=round(100.0 * float(np.mean(t1_l)), 2),
        top5_pct=round(100.0 * float(np.mean(t5_l)), 2),
        mrr=round(float(np.mean(rr_l)), 4),
        linear_spiking_ppl=round(float(np.exp(np.mean(nll_l))), 2),
        diag_softmax_rate_ppl=round(sm_ppl, 2),
        diag_log_rate_ppl=round(log_ppl, 2),
        known_tri_top1_pct=round(100.0 * float(np.mean(kt_t1)), 2) if kt_t1 else None,
        known_tri_ppl=round(float(np.exp(np.mean(kt_nll))), 2) if kt_nll else None,
        pronoun_acc=round(100.0 * float(np.mean(pron_l)), 2) if pron_l else None,
        pronoun_pair_acc=round(100.0 * float(np.mean(pron_pair_l)), 2) if pron_pair_l else None,
        pronoun_balanced_acc=round(50.0 * (float(np.mean(pron_pair_m)) + float(np.mean(pron_pair_f))), 2) if (pron_pair_m and pron_pair_f) else None,
        pronoun_subj_acc=round(100.0 * float(np.mean(pron_subj_l)), 2) if pron_subj_l else None,
        pronoun_pair_male_acc=round(100.0 * float(np.mean(pron_pair_m)), 2) if pron_pair_m else None,
        pronoun_pair_fem_acc=round(100.0 * float(np.mean(pron_pair_f)), 2) if pron_pair_f else None,
        pronoun_cued_acc=round(100.0 * float(np.mean(pron_cued_l)), 2) if pron_cued_l else None,
        pronoun_uncued_acc=round(100.0 * float(np.mean(pron_uncued_l)), 2) if pron_uncued_l else None,
        name_auc=round(100.0 * float(np.mean(name_l)), 2) if name_l else None,
        name_n_events=len(name_l),
        silent_target_pct=round(100.0 * float(np.mean(sil_l)), 2),
        burst_sens_pct=round(b_sens, 3),
        burst_fp_pct=round(b_fp, 5),
        overflow=f"{cortex.overflow_bins}/{cortex.overflow_elig}",
        max_act_seen=cortex.max_act_seen,
        basal_pruned_zero_pct=snap_after["basal_pruned_zero_pct"],
        all_pruned_zero_pct=snap_after["all_pruned_zero_pct"],
        tri_spines=snap_after["tri_spines"],
        g4_spines=snap_after["g4_spines"],
        words_per_sec=round(wps, 1),
    )

    print(
        f"\n  EXP 18 UNIFIED ({summary['n_total_hh_neurons']:,} HH/PV/DI) | T1={summary['top1_pct']:5.2f}% T5={summary['top5_pct']:5.2f}% MRR={summary['mrr']:.4f} "
        f"LinPPL={summary['linear_spiking_ppl']:5.2f} LogRt={summary['diag_log_rate_ppl']:5.2f} | "
        f"Pron={summary['pronoun_acc']:5.1f}% Name={summary['name_auc']:5.1f}% | {summary['words_per_sec']:.0f}w/s"
    )
    print(
        f"    KnownTri({len(kt_t1)}): T1={summary['known_tri_top1_pct']}% PPL={summary['known_tri_ppl']} | "
        f"Burst={b_sens:.2f}%/FP={b_fp:.5f}% | Ovfl={summary['overflow']} maxAct={summary['max_act_seen']}"
    )
    print(
        f"    PrunedZero: all={summary['all_pruned_zero_pct']}% basal={summary['basal_pruned_zero_pct']}% | "
        f"Spines Tri={summary['tri_spines']} | 4G={summary['g4_spines']}"
    )
    print(
        f"    Pronoun Breakdown: Legacy={summary['pronoun_acc']}% | Pair1v1({len(pron_pair_l)})={summary['pronoun_pair_acc']}% "
        f"SexBalanced={summary['pronoun_balanced_acc']}% Subj(he/she,{len(pron_subj_l)})={summary['pronoun_subj_acc']}% "
        f"(M={summary['pronoun_pair_male_acc']}%, F={summary['pronoun_pair_fem_acc']}% | Cued({len(pron_cued_l)})={summary['pronoun_cued_acc']}% Uncued({len(pron_uncued_l)})={summary['pronoun_uncued_acc']}% | W={pron_w} L={pron_lo} T0={pron_tie0} T+={pron_tiep}) | NameN={len(name_l)}"
    )
    W_end = cortex.get_W_dense()
    W_ant_w = (C @ W_end[:, ch0 + 256:ch0 + 512]) / (C.sum(axis=1, keepdims=True) + 1e-6)
    word_to_ant_idx = {w_str: (c - 8) * 32 + g for (c, g), w_str in ant_slot_word.items()}
    print("    Learned Branch-9 (Anterior I_CAN -> Target Word) Weights:")
    for src_w in ["lily", "girl", "mom", "timmy", "boy", "dad"]:
        if src_w in word_to_ant_idx:
            si = word_to_ant_idx[src_w]
            vals_str = "  ".join(f"{tw}:{W_ant_w[w2i[tw], si]:.4f}" for tw in ["she", "her", "he", "his", "him", "the", "and"] if tw in w2i)
            print(f"      {src_w:6s} -> {vals_str}")
    print(
        f"    Emergent AC(lag5) Before Post/Mid/Ant={np.mean(snap_before['col_ac_lag5'][:4]):.3f}/{np.mean(snap_before['col_ac_lag5'][4:8]):.3f}/{np.mean(snap_before['col_ac_lag5'][8:]):.3f} "
        f"-> After={np.mean(snap_after['col_ac_lag5'][:4]):.3f}/{np.mean(snap_after['col_ac_lag5'][4:8]):.3f}/{np.mean(snap_after['col_ac_lag5'][8:]):.3f}"
    )

    os.makedirs("results", exist_ok=True)
    with open("results/step2_exp18_unified_morphogen_spines.json", "w") as f:
        json.dump(dict(ceilings=ceil, summary=summary), f, indent=2)

    # Save developmental self-organization telemetry for persistent GPT-6.3 interactive visualization!
    x_coords = [round(float(x), 3) for x in sheet.x_coords]
    morphogen_profile = [
        dict(
            col=c,
            x=x_coords[c],
            zone="posterior" if c < 4 else ("middle" if c < 8 else "anterior"),
            tau_nmda_adult_ms=round(float(30.0 + 470.0 * (x_coords[c] ** 0.75)), 1),
            g_can_max=round(float(0.36 / (1.0 + np.exp(-28.0 * (x_coords[c] - 0.50)))), 3),
            w_ee_rec=round(float(0.0012 + 0.0155 * np.exp(-((x_coords[c] - 0.36) / 0.15) ** 2)), 4),
            sens_gain=round(float(4.6 if x_coords[c] <= 0.50 else 5.2), 2),
        )
        for c in range(16)
    ]
    viz_payload = dict(
        meta=dict(
            title="Cortical Self-Assembly: Before, During Critical Period, and After Organizing",
            subtitle="Unified Morphogen-Gradient HH Sheet (3,840 HH/PV, 256 Zero-Collision Anterior Micro-Assemblies) + Physical Spine Creation/Maturation/Microglia Pruning + Area 3 Predictive Cortex (18,176 HH/PV/DI Neurons)",
            n_total_hh_neurons=summary["n_total_hh_neurons"],
            n_columns=16,
            train_words=n_train,
            critical_period_words=4000,
            probe_passage=PROBE_PASSAGE,
            morphogen_profile=morphogen_profile,
            benchmark_summary=summary,
            ceilings=ceil,
        ),
        stages=[snap_before, snap_mid, snap_after],
    )
    os.makedirs("viz", exist_ok=True)
    viz_path = "viz/self_assembly_trace.json"
    with open(viz_path, "w") as f:
        json.dump(viz_payload, f)
    print(f"\nSaved {viz_path} ({os.path.getsize(viz_path)/1024:.1f} KB) in {time.perf_counter()-t_start:.1f}s")


if __name__ == "__main__":
    main()
