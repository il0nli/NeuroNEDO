"""Phase 2 — Experiment 17: Developmental Morphogen-Gradient HH Cortical Sheet + Hyperplastic Critical Period.

Tests whether functional cortical specialization (fast sensory/local syntax vs slow integrative
context vs persistent long-lag working memory) self-emerges from ONE unified 2,560-neuron HH/PV
sheet patterned ONLY by smooth anterior-posterior morphogen gradients (tau_NMDA(x), g_CAN(x),
w_ee(x), sens_gain(x)) + a hyperplastic critical period (GluN2B->GluN2A, PV maturation,
2.2x->1.0x eta, microglia synaptic pruning):

  - Arm 17A: Flat Homogeneous Control Sheet (zero morphogens, constant adult plasticity)
  - Arm 17B: Morphogen-Gradient Sheet (smooth gradients, constant adult plasticity)
  - Arm 17C: Full Developmental Morphogen Sheet + Hyperplastic Critical Period + Microglia Pruning

Probes emergent differentiation across Posterior (x in [0, 0.33]), Middle (x in [0.33, 0.67]),
and Anterior (x in [0.67, 1.0]) cortical zones via intrinsic autocorrelation timescales,
learned LTM synaptic weight allocation, and causal zone-lesion NameAUC / Top-1 ablations!

Usage:
  PYTHONPATH=.:src .venv/bin/python -u experiments/exp17_morphogen_cortex.py
"""

import json
import os
import time
import numpy as np
import mlx.core as mx

from hh_cortex_lm.morphogen_cortex import MorphogenCorticalSheet
from hh_cortex_lm.cortex_5area import FiveAreaHHCortex
from experiments.exp01_stm_ltm_plasticity import (
    load_tinystories,
    MALE_PRONOUNS,
    FEMALE_PRONOUNS,
    COMMON_NAMES,
)
from experiments.exp04_code_sparsity_graded import decode_reverse_cosine
from experiments.exp08_disjoint_calibrated_hh import build_disjoint_minicolumn_code
from experiments.exp10_thermometer_stm_16k import compute_exact_ceilings
from experiments.exp14_calibrated_sst_consolidation import base_kw_exp13_anchor


def lag_autocorr(rates_w_c: np.ndarray, lag: int) -> float:
    """Mean lag-k autocorrelation across channels in a cortical zone (word-level rates)."""
    if rates_w_c.shape[0] <= lag + 2:
        return 0.0
    a = rates_w_c[:-lag]
    b = rates_w_c[lag:]
    a = a - a.mean(axis=0, keepdims=True)
    b = b - b.mean(axis=0, keepdims=True)
    denom = np.sqrt((a * a).sum(axis=0) * (b * b).sum(axis=0))
    valid = denom > 1e-6
    if not np.any(valid):
        return 0.0
    return float(np.mean((a[:, valid] * b[:, valid]).sum(axis=0) / denom[valid]))


def run_exp17_arm(
    name: str,
    train_ids: np.ndarray,
    eval_ids: np.ndarray,
    vocab: list[str],
    w2i: dict[str, int],
    use_morphogens: bool,
    use_critical_period: bool,
    w_prune: float = 0.0,
    chunk_size: int = 256,
):
    sheet = MorphogenCorticalSheet(
        vocab_size=len(vocab), p_col=16, n_grp=16, dt=0.10, seed=7,
        use_morphogens=use_morphogens, use_critical_period=use_critical_period,
    )
    # Use Area 3 11-comp LTM ONLY (no hand-coded STM, no hand-coded Area 4 conjunctive, no Area 5!)
    # Feed unified 256-ch Morphogen Sheet directly into Area 3's 256-ch apical/association bank!
    ltm = FiveAreaHHCortex(
        vocab_size=len(vocab), p_ltm=40, dt=0.10, seed=7,
        use_stm=False, use_conj_tri=False, use_conj_4g=False, use_semantic=False,
        use_item256=True, boundary_circuit=False,
    )
    C, mc_ibg = build_disjoint_minicolumn_code(len(vocab), p_ltm=40, hetero_span=0.85, seed=7)
    ltm.word_ltm_codes = C
    ltm.mc_ibg = mx.array(mc_ibg)
    ltm.reset_state(reset_weights=True)

    # Map unified 256-ch sheet across Area 3's oblique/apical branches (Posterior->br5, Mid->br6, Anterior->br9!)
    ch0 = ltm.ch_bank_0
    ltm.ch2br[ch0 : ch0 + 80] = 5       # Posterior cols 0..4 (80 ch)
    ltm.ch2br[ch0 + 80 : ch0 + 176] = 6 # Middle cols 5..10 (96 ch)
    ltm.ch2br[ch0 + 176 : ch0 + 256] = 9 # Anterior cols 11..15 (80 ch)

    base_kw = base_kw_exp13_anchor()
    base_kw.update(
        tau_NMDA_ltm=30.0, dec_cut=6, dec1_amp=1.8, dec2_amp=0.0,
        ampa_gain=1.40, nmda_gain=1.20, us_v_half=-18.0, us_v_beta=7.5,
        g_sd_basal=0.076, g_sd_obl=0.085, g_sd_api=0.065,
        w_max=0.50, w_max_obl=0.35, w_max_api=0.25,
        I_bg_e=6.80, I_teach=13.5, burst_th=6,
        eta_tri=1.50, eta_distal=2.00,
        exc_spk_scale=0.060, exc_v_scale=0.15, eta_exc=0.003,
        ampa_weak_boost=0.60, ampa_weak_K=0.020, nmda_weak_boost=1.00,
        w_prune=w_prune,
        eta_min=0.004, cons_tau_s=300.0, cons_inc=0.025,
    )

    from hh_cortex_lm.cortex_5area import _LTM11_SPARSE_KERNEL, NE_MC, NI_MC, NI_DEND, TG_MC, MAX_ACT_BIN, MAX_ELIG_W
    from hh_cortex_lm.neurons import SYN_PARAMS

    def run_unified_chunk(word_ids: np.ndarray, do_learn: bool, maturity: float, zone_mask: np.ndarray | None = None):
        W = len(word_ids)
        n_bins_w = 15; pre_start = 2; pre_bins = 8; teach_end = 13; dt = 0.10; b_steps = 100
        n_bins_tot = W * n_bins_w

        # 1. Run unified developmental morphogen HH sheet (2,560 HH/PV neurons)
        sheet_r = sheet.run_chunk(word_ids, maturity=maturity, n_bins_w=n_bins_w, pre_bins=pre_bins, teach_end=teach_end)
        sheet_flat = np.clip(np.maximum(0.0, sheet_r.reshape(n_bins_tot, 256) - 2.0) / 40.0, 0.0, 1.5)
        if zone_mask is not None:
            sheet_flat *= zone_mask[None, :]

        # 2. Assemble delayed presynaptic input: previous word (0..255) + unified 256-ch morphogen sheet (ch0..ch0+255)
        raw_pre = np.zeros((n_bins_tot, ltm.n_pre_5), dtype=np.float32)
        dec1 = np.exp(-np.arange(n_bins_w, dtype=np.float32) * 10.0 / 90.0) * 1.8
        dec1[6:] = 0.0
        p1 = ltm.prev_word_id
        for wi in range(W):
            b0 = wi * n_bins_w
            if 0 <= p1 < 256:
                raw_pre[b0:b0 + n_bins_w, p1] = dec1
            p1 = int(word_ids[wi])
        ltm.prev_word_id = p1
        raw_pre[:, ch0:ch0 + 256] = sheet_flat

        delayed_pre = np.empty_like(raw_pre)
        delayed_pre[:2] = ltm.delay_tail_5
        delayed_pre[2:] = raw_pre[:-2]
        ltm.delay_tail_5 = raw_pre[-2:].copy()

        # Critical-period hyperplasticity schedule: eta starts 2.2x elevated and consolidates to 1.0x!
        eta_now = 0.020 * (2.2 - 1.2 * maturity) if use_critical_period else 0.020
        tau_nmda_now = (1.0 - maturity) * 85.0 + maturity * 30.0 if use_critical_period else 30.0
        pv_now = 0.60 * (0.65 + 0.35 * maturity) if use_critical_period else 0.60

        packed = ltm._pack_sparse_active(
            delayed_pre, W, n_bins_w, pre_start, pre_bins, do_learn=do_learn,
            eta_max=eta_now, eta_min=0.004, cons_tau_s=300.0, cons_inc=0.025,
            di_fam_gated=False, fam_tau_s=600.0, fam_inc=0.0, unk_rel=1.0, di_4g_scale=0.0,
        )
        bin_cnt, bin_ch, bin_br, bin_val, bin_di_drv, w_cnt, w_ch, w_br, w_val, w_eta, w_mat = packed
        targets = C[word_ids]
        kw = base_kw
        fprm = np.array([
            dt, np.exp(-dt / SYN_PARAMS.tau_AMPA), np.exp(-dt / tau_nmda_now), np.exp(-dt / SYN_PARAMS.tau_GABA),
            0.0012 * (512.0 / NE_MC) * pv_now, 0.0080 * (128.0 / NI_MC) * pv_now,
            kw["I_bg_e"], 0.14, kw["I_teach"], kw["w_max"], kw["eta_tri"], kw["eta_distal"],
            kw["ampa_gain"], kw["nmda_gain"], kw["ast_beta"], kw["ast_th_hz"], dt / 1000.0,
            6.0, 0.02, 0.0, kw["eta_exc"], kw["exc_max"], kw["exc_min"],
            kw["us_v_half"], kw["us_v_beta"], kw["soma_v_half"], kw["soma_v_beta"],
            kw["g_sd_basal"], kw["g_sd_obl"], kw["g_sd_api"], kw["w_max_obl"], kw["w_max_api"],
            kw["spk_scale"], kw["i_noise_std"], 0.35, kw["exc_spk_scale"], kw["exc_v_scale"],
            0.0, 0.0, np.exp(-dt / SYN_PARAMS.tau_GABA), 0.75, 1.0,
            kw["ampa_weak_boost"], kw["ampa_weak_K"], 0.08, kw["nmda_weak_boost"], kw["w_prune"], 0.05, 0.0, 0.015, 1.12, 1.60,
        ], dtype=np.float32)
        iprm = mx.array(np.array([W, b_steps, n_bins_w, pre_bins, teach_end, int(kw["burst_th"]), pre_start, 0, -1], dtype=np.int32))
        w_out_shape = ltm.W_5area.shape if do_learn else (1,)
        p9_dummy = mx.zeros((1,), dtype=mx.float32)
        out = _LTM11_SPARSE_KERNEL(
            inputs=[
                ltm.lut, iprm, mx.array(fprm), ltm.mc_st_5, ltm.W_5area, p9_dummy, ltm.mc_ibg, ltm.di_prm_uni, mx.array(targets),
                mx.array(bin_cnt), mx.array(bin_ch.reshape(-1)), mx.array(bin_br.reshape(-1)), mx.array(bin_val.reshape(-1)), mx.array(bin_di_drv),
                mx.array(w_cnt), mx.array(w_ch.reshape(-1)), mx.array(w_br.reshape(-1)), mx.array(w_val.reshape(-1)), mx.array(w_eta.reshape(-1)), mx.array(w_mat.reshape(-1)),
            ],
            grid=(ltm.p_ltm * TG_MC, 1, 1), threadgroup=(TG_MC, 1, 1),
            template=[("NE_MC", NE_MC), ("NI_MC", NI_MC), ("NI_DEND", NI_DEND), ("TG_MC", TG_MC),
                      ("P_LTM", ltm.p_ltm), ("NPRE", ltm.n_pre_5), ("MAX_ACT", MAX_ACT_BIN), ("MAX_ELIG", MAX_ELIG_W), ("LEARN", 1 if do_learn else 0)],
            output_shapes=[ltm.mc_st_5.shape, w_out_shape, (1,), (W, ltm.n_ltm_e), (W, ltm.n_ltm_e), (W, ltm.n_ltm_e)],
            output_dtypes=[mx.float32] * 6,
        )
        ltm.mc_st_5, W_new, _, pred_spk, _, _ = out
        if do_learn:
            ltm.W_5area = W_new
        mx.eval(ltm.mc_st_5, ltm.W_5area, pred_spk)
        return np.array(pred_spk, dtype=np.float32), sheet_r.reshape(W, n_bins_w, 256).mean(axis=1)

    # Train (critical period matures smoothly over first 4,000 words -> adult for remaining 8,000 words!)
    t0 = time.perf_counter()
    crit_words = 4000.0
    for i in range(0, len(train_ids), chunk_size):
        mat = min(1.0, float(i) / crit_words) if use_critical_period else 1.0
        run_unified_chunk(train_ids[i:i + chunk_size], do_learn=True, maturity=mat)
    train_s = time.perf_counter() - t0

    # Eval + collect word-level sheet activity for emergent spatial timescale probes!
    def evaluate(zone_mask: np.ndarray | None = None):
        sheet.reset_state()
        ltm.reset_state(reset_weights=False)
        all_r, all_sh = [], []
        for i in range(0, len(eval_ids), chunk_size):
            ps, sh_w = run_unified_chunk(eval_ids[i:i + chunk_size], do_learn=False, maturity=1.0, zone_mask=zone_mask)
            _, rs = decode_reverse_cosine(ps, C)
            all_r.append(rs); all_sh.append(sh_w)
        R = np.concatenate(all_r, axis=0)
        SH = np.concatenate(all_sh, axis=0)
        eos_id = w2i["<eos>"]
        male_ids = [w2i[w] for w in MALE_PRONOUNS if w in w2i]
        fem_ids = [w2i[w] for w in FEMALE_PRONOUNS if w in w2i]
        name_ids = [w2i[w] for w in COMMON_NAMES if w in w2i]
        t1, t5, nll, pron, nm = [], [], [], [], []
        last_nm = {}
        for t in range(1, len(eval_ids)):
            w = int(eval_ids[t])
            if w == eos_id:
                last_nm.clear(); continue
            if w == 0: continue
            sc = R[t].copy(); sc[0] = -1e9
            better = int(np.sum(sc[1:] > sc[w]))
            tied = int(np.sum(sc[1:] == sc[w])) - 1
            rk = 1.0 + better + 0.5 * max(0, tied)
            t1.append(rk <= 1.0); t5.append(rk <= 5.0)
            rs = np.maximum(R[t, 1:], 0.0) + 0.015
            nll.append(-float(np.log(rs[w - 1] / rs.sum())))
            if w in male_ids and fem_ids:
                pron.append(1.0 if sc[male_ids].mean() > sc[fem_ids].mean() else 0.0)
            elif w in fem_ids and male_ids:
                pron.append(1.0 if sc[fem_ids].mean() > sc[male_ids].mean() else 0.0)
            if w in name_ids:
                if w in last_nm and (t - last_nm[w]) >= 10:
                    oth = [j for j in name_ids if j != w]
                    nm.append(float((np.sum(sc[w] > sc[oth]) + 0.5 * np.sum(sc[w] == sc[oth])) / len(oth)))
                last_nm[w] = t
        return dict(
            top1=round(100.0 * float(np.mean(t1)), 2),
            top5=round(100.0 * float(np.mean(t5)), 2),
            lin_ppl=round(float(np.exp(np.mean(nll))), 2),
            pron=round(100.0 * float(np.mean(pron)), 2) if pron else None,
            name_auc=round(100.0 * float(np.mean(nm)), 2) if nm else None,
        ), SH

    t1_e = time.perf_counter()
    ev_full, SH = evaluate(None)
    eval_s = time.perf_counter() - t1_e

    # Causal Lesion Probes: silence Anterior zone (cols 11..15) vs Posterior zone (cols 0..4)!
    m_no_ant = np.ones(256, dtype=np.float32); m_no_ant[176:256] = 0.0
    m_no_post = np.ones(256, dtype=np.float32); m_no_post[0:80] = 0.0
    ev_no_ant, _ = evaluate(m_no_ant)
    ev_no_post, _ = evaluate(m_no_post)

    # Emergent spatial timescale profile across Posterior (0..79), Middle (80..175), Anterior (176..255)
    W_all = ltm.get_W_dense()
    W_sh = W_all[:, ch0:ch0 + 256]
    zones = dict(
        posterior=dict(
            ac_lag1=round(lag_autocorr(SH[:, 0:80], 1), 3),
            ac_lag5=round(lag_autocorr(SH[:, 0:80], 5), 3),
            mean_hz=round(float(SH[:, 0:80].mean()), 2),
            ltm_w_mean=round(float(W_sh[:, 0:80].mean()), 5),
        ),
        middle=dict(
            ac_lag1=round(lag_autocorr(SH[:, 80:176], 1), 3),
            ac_lag5=round(lag_autocorr(SH[:, 80:176], 5), 3),
            mean_hz=round(float(SH[:, 80:176].mean()), 2),
            ltm_w_mean=round(float(W_sh[:, 80:176].mean()), 5),
        ),
        anterior=dict(
            ac_lag1=round(lag_autocorr(SH[:, 176:256], 1), 3),
            ac_lag5=round(lag_autocorr(SH[:, 176:256], 5), 3),
            mean_hz=round(float(SH[:, 176:256].mean()), 2),
            ltm_w_mean=round(float(W_sh[:, 176:256].mean()), 5),
        ),
    )
    pruned_pct = round(100.0 * float(np.mean(W_sh <= 1e-6)), 1)
    wps = round((len(train_ids) + len(eval_ids)) / (train_s + eval_s), 1)
    res = dict(
        name=name,
        full=ev_full,
        lesion_no_anterior=ev_no_ant,
        lesion_no_posterior=ev_no_post,
        zones=zones,
        sheet_pruned_zero_pct=pruned_pct,
        words_per_sec=wps,
    )
    print(
        f"  {name:<44s} | T1={ev_full['top1']:5.2f}% T5={ev_full['top5']:5.2f}% LinPPL={ev_full['lin_ppl']:5.2f} "
        f"Pron={ev_full['pron']:5.1f}% Name={ev_full['name_auc']:5.1f}% | Pruned={pruned_pct:4.1f}% | {wps:.0f}w/s"
    )
    print(
        f"    Emergent Timescales AC(lag1/lag5): Post={zones['posterior']['ac_lag1']:.3f}/{zones['posterior']['ac_lag5']:.3f} | "
        f"Mid={zones['middle']['ac_lag1']:.3f}/{zones['middle']['ac_lag5']:.3f} | "
        f"Ant={zones['anterior']['ac_lag1']:.3f}/{zones['anterior']['ac_lag5']:.3f}"
    )
    print(
        f"    Causal Lesions -> NoAnterior: Name={ev_no_ant['name_auc']:.1f}% (delta={ev_no_ant['name_auc']-ev_full['name_auc']:+.1f}pp) T1={ev_no_ant['top1']:.2f}% | "
        f"NoPosterior: Name={ev_no_post['name_auc']:.1f}% T1={ev_no_post['top1']:.2f}%"
    )
    return res


def main():
    print("=" * 150)
    print("PHASE 2 — EXP 17: Unified Developmental Morphogen-Gradient HH Cortical Sheet (2,560 Sheet + 3,200 LTM = 5,760 HH/PV Neurons)")
    print("=" * 150)
    n_train, n_eval = 12000, 2000
    ids, vocab, w2i = load_tinystories(max_tokens=n_train + n_eval, vocab_size=256)
    tr, ev = ids[:n_train], ids[n_train:]
    ceil = compute_exact_ceilings(tr, ev, len(vocab), w2i["<eos>"])
    print(f"  Corpus: {n_train} train + {n_eval} eval | Bigram+Uni: T1={ceil['bigram_top1_pct']}% T5={ceil['bigram_top5_pct']}% PPL={ceil['bigram_ppl']}\n")

    arms = [
        ("17A: Flat Homogeneous Control Sheet",                False, False, 0.0),
        ("17B: Smooth Morphogen-Gradient Sheet (Adult)",       True,  False, 0.0),
        ("17C: Morphogen + Hyperplastic CritPeriod + Prune",   True,  True,  0.0015),
    ]
    results = [run_exp17_arm(n, tr, ev, vocab, w2i, m, cp, wp) for n, m, cp, wp in arms]
    os.makedirs("results", exist_ok=True)
    with open("results/step2_exp17_morphogen.json", "w") as f:
        json.dump(dict(ceilings=ceil, arms=results), f, indent=2)
    print("\nSaved results/step2_exp17_morphogen.json")


if __name__ == "__main__":
    main()
