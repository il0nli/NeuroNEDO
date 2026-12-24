"""Step 2 Experiment 06: 20-Core (1,280E / 12,800 Active NMDA Branches) Unified HH+PV+Astrocyte Cortex
with Intrinsic Somatic Excitability Plasticity & Local Synaptic-Tagging Normalization.

Directly tests the biologically faithful missing pieces identified from comparing against nedo-neuro-audit:
  1. 20-Core Minicolumn LTM: 1,280 11-comp pyramidal cells (12,800 active NMDA branches) + 320 PV +
     3,000 STM HH/PV = 4,600 coupled HH neurons running across all 20 Apple M5 Pro GPU cores (~92 w/s).
  2. Unified sparse binary code: k = 24 / 1,280 (1.88% cortical sparsity -> 2.5x more capacity & 3x lower shot noise).
  3. Per-neuron intrinsic somatic excitability plasticity (Zhang & Linden 2003: learns unigram baseline locally).
  4. Local synaptic-tagging normalization (1 / sum(e^2), Fonseca et al. 2004) in 10-branch Urbanczik-Senn.
  5. Fixed LTM tripartite astrocytes (adenosine brake + down-regulatory-only TNF-a + D-serine).
  6. Reports BOTH strict zero-softmax Linear Spiking PPL AND diagnostic calibrated Softmax PPL (apples-to-apples
     against nedo-neuro-audit's softmax readout, calibrated on first 250 eval words and scored on remaining 2,250).

3 Arms on 16,000 train + 2,500 eval continuous TinyStories words (<unk> excluded):
  - Arm 1: 20-Core US + Exc + Astro + STM
  - Arm 2: 20-Core bAP-Ca + Exc + Astro + STM
  - Arm 3: 20-Core US + Exc + Astro (No STM control)

Saves results to `results/step2_exp06_20core.json`.
"""

import json
import os
import time
import numpy as np

from hh_cortex_lm.minicolumn_ltm import MultiCoreHHCortex, NE_MC, NI_MC
from hh_cortex_lm.multibranch import N_BRANCH
from experiments.exp01_stm_ltm_plasticity import (
    load_tinystories,
    MALE_PRONOUNS,
    FEMALE_PRONOUNS,
    COMMON_NAMES,
)
from experiments.exp04_code_sparsity_graded import (
    build_unified_code,
    install_unified_code,
    decode_reverse_cosine,
)


def calibrated_softmax_ppl(scores: np.ndarray, eval_ids: np.ndarray, eos_id: int, cal_n: int = 250) -> tuple[float, float]:
    """Fit a single scalar temperature beta on the first cal_n valid eval tokens, then score remaining tokens.
    Diagnostic only (never used inside HH dynamics) for apples-to-apples readout comparison vs softmax models.
    """
    valid_t = [t for t in range(1, len(eval_ids)) if int(eval_ids[t]) not in (0, eos_id)]
    cal_t, test_t = valid_t[:cal_n], valid_t[cal_n:]

    def eval_nll(t_list, beta):
        nlls = []
        for t in t_list:
            wid = int(eval_ids[t])
            logits = beta * scores[t, 1:]
            logits = logits - np.max(logits)
            ex = np.exp(logits)
            p = ex[wid - 1] / np.sum(ex)
            nlls.append(-float(np.log(max(p, 1e-12))))
        return float(np.mean(nlls))

    best_b, best_loss = 1.0, 1e9
    for b in [1.0, 2.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 36.0, 48.0]:
        loss = eval_nll(cal_t, b)
        if loss < best_loss:
            best_loss, best_b = loss, b
    return float(np.exp(eval_nll(test_t, best_b))), best_b


def run_20core_arm(
    name: str,
    plast_mode: str,
    use_stm: bool,
    train_ids: np.ndarray,
    eval_ids: np.ndarray,
    vocab: list[str],
    w2i: dict[str, int],
    eta_ltm: float,
    chunk_size: int = 32,
):
    cortex = MultiCoreHHCortex(
        vocab_size=len(vocab),
        p_ltm=20,  # 20 cortical minicolumns = 1,280E + 320PV (12,800 active NMDA branches!)
        seed=7,
        use_stm=use_stm,
        item_habituation=True,
        hab_tau_s=120.0,
        hab_deplete=0.25,
    )
    # k = 24 / 1,280 = 1.875% cortical sparsity (3x lower shot noise than k=8, 2.5x lower overlap than k=16/512)
    C = build_unified_code(len(vocab), cortex.n_ltm_e, "binary", 24.0 / cortex.n_ltm_e, seed=7)
    install_unified_code(cortex, C, seed=101)
    cortex.reset_state(reset_weights=True)

    kw = dict(
        I_bg_e=2.70,
        w_max=0.18,
        th_d=0.12,
        th_p=0.95,
        gamma_p=1.2,
        gamma_d=0.60,
        eta_distal=0.45,
        ampa_gain=0.70,
        nmda_gain=1.35,
        sk_ca_sat=0.60,
        # Fixed LTM tripartite astrocytes (adenosine brake + down-regulatory TNF-a + D-serine)
        ast_beta=0.45,
        ast_th_hz=2.5,
        ast_tau_ms=1000.0,
        tnf_eta=0.0010,
        tnf_target=2.8,
        tnf_alpha=0.02,
        dser_gain=0.25,
        # Intrinsic somatic excitability plasticity + Urbanczik-Senn parameters
        # At rest vd_mean=-66mV, sigmoid((-66 - (-48))/3.5)=0.0058 < target sparsity 0.0188 -> clean equilibrium!
        eta_exc=0.015,
        exc_max=0.60,
        us_v_half=-48.0,
        us_v_beta=3.5,
    )

    t0 = time.perf_counter()
    for i in range(0, len(train_ids), chunk_size):
        cortex.run_chunk(
            train_ids[i:i + chunk_size], plast_mode=plast_mode, do_learn=True,
            eta_ltm=eta_ltm, eta_vogels_stm=2e-6, plasticity_kwargs=kw,
        )
    train_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    all_cos, all_rate, all_pred, all_plat = [], [], [], []
    for i in range(0, len(eval_ids), chunk_size):
        out = cortex.run_chunk(
            eval_ids[i:i + chunk_size], plast_mode=plast_mode, do_learn=False,
            eta_ltm=0.0, eta_vogels_stm=0.0, plasticity_kwargs=kw,
        )
        cs, rs = decode_reverse_cosine(out["pred_spk"], C)
        all_cos.append(cs); all_rate.append(rs)
        all_pred.append(out["pred_spk"]); all_plat.append(out["n_plateaus"])
    eval_s = time.perf_counter() - t1

    cos_scores = np.concatenate(all_cos, axis=0)
    rate_scores = np.concatenate(all_rate, axis=0)
    pred_spk = np.concatenate(all_pred, axis=0)
    n_plat = np.concatenate(all_plat, axis=0)

    W_all = np.array(cortex.W_ltm11, dtype=np.float32).reshape(cortex.n_ltm_e, N_BRANCH, -1)
    valid = cortex.conn_idx_np >= 0

    male_ids = [w2i[w] for w in MALE_PRONOUNS if w in w2i]
    fem_ids = [w2i[w] for w in FEMALE_PRONOUNS if w in w2i]
    name_ids = [w2i[w] for w in COMMON_NAMES if w in w2i]
    eos_id = w2i["<eos>"]

    top1_hits, top5_hits, rr_list, nll_list = [], [], [], []
    pronoun_hits, name_hits = [], []
    last_name_pos = {}

    for t in range(1, len(eval_ids)):
        wid = int(eval_ids[t])
        if wid == eos_id:
            last_name_pos.clear()
            continue
        if wid == 0:
            continue

        sc = cos_scores[t].copy()
        sc[0] = -1e9
        target_sc = sc[wid]
        better = int(np.sum(sc[1:] > target_sc))
        tied = int(np.sum(sc[1:] == target_sc)) - 1
        rank = 1.0 + better + 0.5 * max(0, tied)
        top1_hits.append(1.0 if rank <= 1.0 else 0.0)
        top5_hits.append(1.0 if rank <= 5.0 else 0.0)
        rr_list.append(1.0 / rank)

        rs = np.maximum(rate_scores[t, 1:], 0.0) + 0.02
        prob = rs[wid - 1] / np.sum(rs)
        nll_list.append(-float(np.log(prob)))

        if wid in male_ids and fem_ids:
            s_m, s_f = float(np.mean(sc[male_ids])), float(np.mean(sc[fem_ids]))
            pronoun_hits.append(1.0 if s_m > s_f else (0.5 if s_m == s_f else 0.0))
        elif wid in fem_ids and male_ids:
            s_m, s_f = float(np.mean(sc[male_ids])), float(np.mean(sc[fem_ids]))
            pronoun_hits.append(1.0 if s_f > s_m else (0.5 if s_f == s_m else 0.0))

        if wid in name_ids:
            if wid in last_name_pos and (t - last_name_pos[wid]) >= 10:
                others = [nid for nid in name_ids if nid != wid]
                if others:
                    s_t, s_o = sc[wid], sc[others]
                    name_hits.append(float((np.sum(s_t > s_o) + 0.5 * np.sum(s_t == s_o)) / len(others)))
            last_name_pos[wid] = t

    sm_ppl, sm_beta = calibrated_softmax_ppl(cos_scores, eval_ids, eos_id, cal_n=250)
    total_words = len(train_ids) + len(eval_ids)
    total_wall = train_s + eval_s
    res = dict(
        name=name,
        plast_mode=plast_mode,
        use_stm=use_stm,
        n_ltm_e=cortex.n_ltm_e,
        n_branches_tot=cortex.n_ltm_e * N_BRANCH,
        n_eval_tokens=len(top1_hits),
        top1_pct=round(100.0 * float(np.mean(top1_hits)), 2),
        top5_pct=round(100.0 * float(np.mean(top5_hits)), 2),
        mrr=round(float(np.mean(rr_list)), 4),
        linear_spiking_ppl=round(float(np.exp(np.mean(nll_list))), 2),
        diag_softmax_ppl=round(sm_ppl, 2),
        diag_softmax_beta=sm_beta,
        pronoun_acc=round(100.0 * float(np.mean(pronoun_hits)), 2) if pronoun_hits else None,
        n_pronouns=len(pronoun_hits),
        name_auc=round(100.0 * float(np.mean(name_hits)), 2) if name_hits else None,
        n_long_names=len(name_hits),
        ltm_pre_hz=round(float(pred_spk.mean() / 0.050), 2),
        plateaus_per_cell=round(float(n_plat.mean()), 3),
        w_pinned_pct=round(100.0 * float(np.mean(W_all[valid] >= 0.95 * kw["w_max"])), 2),
        words_per_sec=round(total_words / total_wall, 1),
        x_real_time=round((total_words * 0.200) / total_wall, 1),
        wall_s=round(total_wall, 2),
    )
    print(
        f"  {name:<28s} | Top1={res['top1_pct']:5.2f}% Top5={res['top5_pct']:5.2f}% MRR={res['mrr']:.4f} "
        f"LinPPL={res['linear_spiking_ppl']:6.2f} SmPPL={res['diag_softmax_ppl']:5.2f}(b={sm_beta:g}) | "
        f"Pron={res['pronoun_acc']:5.1f}% NameAUC={res['name_auc']:5.1f}% | "
        f"Pre={res['ltm_pre_hz']:4.1f}Hz Plat={res['plateaus_per_cell']:.2f} Pin={res['w_pinned_pct']:4.1f}% | {res['words_per_sec']:.0f}w/s"
    )
    return res


def main():
    print("=" * 100)
    print("STEP 2 EXP 06: 20-Core (1,280E / 12,800 NMDA Branches) Unified HH+PV+Astro + Intrinsic Excitability")
    print("=" * 100)

    ids, vocab, w2i = load_tinystories(max_tokens=18500, vocab_size=256)
    train_ids, eval_ids = ids[:16000], ids[16000:]
    unk_pct = 100.0 * float(np.mean(ids == 0))
    print(f"  Corpus: {len(train_ids)} train + {len(eval_ids)} eval tokens | vocab={len(vocab)} | <unk>={unk_pct:.1f}% (excluded)\n")

    arms = [
        ("Arm 1: 20c US+Exc+Ast+STM",   "voltage_pred", True,  0.060),
        ("Arm 2: 20c Ca+Exc+Ast+STM",   "calcium_bap",  True,  0.160),
        ("Arm 3: 20c US+Exc+Ast NoSTM", "voltage_pred", False, 0.060),
    ]

    results = [run_20core_arm(n, pm, stm, train_ids, eval_ids, vocab, w2i, eta) for n, pm, stm, eta in arms]

    out_path = os.path.join(os.path.dirname(__file__), "..", "results", "step2_exp06_20core.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(dict(arms=results), f, indent=2)
    print(f"\nSaved Exp 06 results to {os.path.abspath(out_path)}")


if __name__ == "__main__":
    main()
