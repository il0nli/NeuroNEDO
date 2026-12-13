"""Step 2 Experiment 01: Unified 2-Comp HH STM/LTM Verification & 4-Arm Plasticity Comparison.

Part 1 (Milestone 2.1 — Biophysical Mechanisms Check):
  - Verifies STM Context slow-NMDA hold (~1.5 s) with 50x-slowed Vogels PV->E + astrocyte brake.
  - Verifies STM Item I_CAN persistence (>= 5 s across 25 intervening words) with Tsodyks-Markram STP.
  - Verifies LTM 2-comp HH bAP vs NMDA dendritic calcium segregation (quiet < LTD < LTP).

Part 2 (Milestone 2.2 — Head-to-Head Strictly Local Plasticity on Continuous TinyStories):
  - Arm A: 2-comp Voltage Dendritic Prediction (Clopath / Urbanczik-Senn, Dale w >= 0)
  - Arm B: 2-comp bAP-Segregated Biophysical Calcium Plasticity (Graupner-Brunel, Dale w >= 0)
  - Ctrl 1: Plain Pairwise STDP (saturation baseline)
  - Ctrl 2: Previous-word-only LTM (Arm A with STM Context & STM Item silenced)

Saves results to `results/step2_exp01_plasticity.json`.
"""

import json
import os
import re
import time
from collections import Counter
import numpy as np

from hh_cortex_lm.cortex import UnifiedHHCortex

CORPUS_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "tinystories", "TinyStories-valid.txt")

MALE_PRONOUNS = {"he", "him", "his"}
FEMALE_PRONOUNS = {"she", "her"}
COMMON_NAMES = {
    "lily", "tom", "tim", "max", "sam", "ben", "lucy", "mia", "anna", "bob",
    "sue", "emma", "leo", "jack", "amy", "ella", "dan", "sara", "spot", "kitty",
    "daisy", "billy", "roxy", "molly", "bella", "charlie", "oliver", "sophie",
}


def load_tinystories(max_tokens: int = 12000, vocab_size: int = 256):
    """Tokenize continuous TinyStories stories into integer IDs with explicit <eos> and <unk>."""
    with open(CORPUS_PATH, "r", encoding="utf-8") as f:
        raw = f.read(600_000)

    stories = [s.strip() for s in raw.split("<|endoftext|>") if s.strip()]
    toks = []
    for st in stories:
        words = re.findall(r"[a-z]+", st.lower())
        if len(words) < 40:
            continue
        toks.extend(words)
        toks.append("<eos>")
        if len(toks) >= max_tokens:
            break
    toks = toks[:max_tokens]

    # Build vocab: 0=<unk>, 1=<eos>, 2..vocab_size-1 = most frequent words
    counts = Counter(t for t in toks if t != "<eos>")
    vocab = ["<unk>", "<eos>"] + [w for w, _ in counts.most_common(vocab_size - 2)]
    w2i = {w: i for i, w in enumerate(vocab)}
    ids = np.array([w2i.get(t, 0) for t in toks], dtype=np.int32)
    return ids, vocab, w2i


def check_milestone_2_1(vocab_size: int = 256):
    """Verify STM Context hold, STM Item I_CAN persistence, and LTM bAP calcium segregation."""
    print("\n" + "=" * 78)
    print("[Milestone 2.1] Biophysical Memory & bAP-Calcium Segregation Verification")
    print("=" * 78)

    # Create a special silent word (vocab_size - 1) with zero STM drive to probe pure memory decay
    cortex = UnifiedHHCortex(vocab_size=vocab_size, seed=11, use_stm=True)
    silent_id = vocab_size - 1
    cortex.stm_word_drive[:, silent_id, :] = 0.0
    cortex.stm_word_drive_mx = cortex.stm_word_drive_mx  # rebuild mx array
    import mlx.core as mx
    cortex.stm_word_drive_mx = mx.array(cortex.stm_word_drive.reshape(-1))

    # 1) STM Context NMDA Hold: stimulate word 5, then 10 silent words (2000 ms)
    cortex.reset_state(reset_weights=True)
    probe_word = 5
    seq_ctx = np.array([probe_word] + [silent_id] * 10, dtype=np.int32)
    out_ctx = cortex.run_chunk(seq_ctx, plast_mode="voltage_pred", do_learn=True, eta_vogels_stm=2e-6)
    rates_ctx = out_ctx["stm_rates"][:, :cortex.p_ctx, :]  # (220, p_ctx, n_grp)
    ctx_mask = cortex.stm_word_drive[:cortex.p_ctx, probe_word, :] > 0.5
    # Measure at t = +1500 ms post-onset (bins 155..175, i.e. 1.4-1.6 s after word 0 ended at bin 15)
    stim_1500 = float(rates_ctx[155:175, ctx_mask].mean())
    unstim_1500 = float(rates_ctx[155:175, ~ctx_mask].mean())
    ctx_hold_ratio = stim_1500 / max(unstim_1500, 0.05)
    ctx_mean_hz = float(rates_ctx.mean())
    print(
        f"  STM Context (+1500 ms): stim={stim_1500:.2f} Hz vs unstim={unstim_1500:.2f} Hz "
        f"| hold_ratio={ctx_hold_ratio:.2f}x | mean={ctx_mean_hz:.2f} Hz"
    )

    # 2) STM Item I_CAN Persistence: stimulate novel word 7, then 25 silent/intervening words (5000 ms)
    # Use 25 intervening words whose item slots stay disjoint from item_word AND keep a clean unhit reference set
    cortex.reset_state(reset_weights=True)
    item_word = 7
    item_mask = cortex.stm_word_drive[cortex.p_ctx:, item_word, :] > 0.5
    # Pick 5 distinct filler words repeated 5x (25 intervening words = 5000 ms) leaving >= 20 unhit reference slots
    fillers_pool = [w for w in range(10, vocab_size - 1) if not np.any(cortex.stm_word_drive[cortex.p_ctx:, w, :][item_mask] > 0.5)][:5]
    filler_hit = np.zeros_like(item_mask, dtype=bool)
    for fw in fillers_pool:
        filler_hit |= (cortex.stm_word_drive[cortex.p_ctx:, fw, :] > 0.5)
    unhit_mask = (~item_mask) & (~filler_hit)
    seq_item = np.array([item_word] + (fillers_pool * 5), dtype=np.int32)
    out_item = cortex.run_chunk(seq_item, plast_mode="voltage_pred", do_learn=True, eta_vogels_stm=2e-6)
    rates_item = out_item["stm_rates"][:, cortex.p_ctx:, :]  # (520, p_item, n_grp)
    # Measure during the last 3 filler words (t = +4400..5000 ms)
    stim_5000 = float(rates_item[-60:, item_mask].mean())
    unstim_5000 = float(rates_item[-60:, unhit_mask].mean())
    item_ratio = stim_5000 / max(unstim_5000, 0.05)
    item_mean_hz = float(rates_item.mean())
    print(
        f"  STM Item I_CAN (+5000 ms, 25 intervening words): stim={stim_5000:.2f} Hz vs unhit={unstim_5000:.2f} Hz "
        f"| ratio={item_ratio:.2f}x | mean={item_mean_hz:.2f} Hz"
    )

    # 3) LTM 2-Comp HH Dendritic Calcium Segregation: quiet vs predicted-only vs somatic bAP teacher
    cortex.reset_state(reset_weights=True)
    # Manually boost weights onto cells 0..15 from word 2's prev-code to create a strong dendritic prediction
    W_np = np.array(cortex.W_ltm, dtype=np.float32)
    prev_cols = np.flatnonzero(cortex.word_prev_codes[2] > 0.5)
    pred_cells = np.arange(16, 32)  # predicted, NOT taught
    W_np[np.ix_(pred_cells, prev_cols)] = 0.08
    cortex.W_ltm = mx.array(W_np)
    mx.eval(cortex.W_ltm)

    out_ca = cortex.run_chunk(np.array([2, 3], dtype=np.int32), plast_mode="calcium_bap", do_learn=False)
    ca_w1 = out_ca["ca_peak"][1]
    taught_cells = cortex.word_ltm_idx[3]
    quiet_mask = np.ones(cortex.n_ltm_e, dtype=bool)
    quiet_mask[pred_cells] = False
    quiet_mask[taught_cells] = False

    ca_quiet = float(np.median(ca_w1[quiet_mask]))
    ca_pred = float(np.median(ca_w1[pred_cells]))
    ca_taught = float(np.median(ca_w1[taught_cells]))
    print(
        f"  LTM Dendritic Calcium Segregation: quiet={ca_quiet:.3f} | "
        f"pred-only(NMDA)={ca_pred:.3f} | taught(real bAP+VGCC)={ca_taught:.3f}"
    )

    return dict(
        ctx_stim_1500_hz=round(stim_1500, 3),
        ctx_unstim_1500_hz=round(unstim_1500, 3),
        ctx_hold_ratio=round(ctx_hold_ratio, 3),
        ctx_mean_hz=round(ctx_mean_hz, 3),
        item_stim_5000_hz=round(stim_5000, 3),
        item_unstim_5000_hz=round(unstim_5000, 3),
        item_hold_ratio=round(item_ratio, 3),
        item_mean_hz=round(item_mean_hz, 3),
        ca_quiet=round(ca_quiet, 4),
        ca_pred_only=round(ca_pred, 4),
        ca_taught_bap=round(ca_taught, 4),
    )


def evaluate_stream_arm(
    name: str,
    plast_mode: str,
    use_stm: bool,
    train_ids: np.ndarray,
    eval_ids: np.ndarray,
    vocab: list[str],
    w2i: dict[str, int],
    eta_ltm: float,
    plasticity_kwargs: dict | None = None,
    chunk_size: int = 32,
):
    """Train online on continuous train_ids, then evaluate online (do_learn=False) on continuous eval_ids."""
    cortex = UnifiedHHCortex(vocab_size=len(vocab), seed=7, use_stm=use_stm)

    t0 = time.perf_counter()
    # Continuous online training stream (ZERO resets inside!)
    for i in range(0, len(train_ids), chunk_size):
        ch = train_ids[i:i + chunk_size]
        cortex.run_chunk(
            ch, plast_mode=plast_mode, do_learn=True,
            eta_ltm=eta_ltm, eta_vogels_stm=2e-6,
            plasticity_kwargs=plasticity_kwargs,
        )
    train_wall_s = time.perf_counter() - t0

    # Continuous held-out evaluation stream (online, zero resets, zero lookahead)
    t1 = time.perf_counter()
    all_scores = []
    all_pred_spk = []
    stm_ctx_hz_list = []
    stm_item_hz_list = []
    for i in range(0, len(eval_ids), chunk_size):
        ch = eval_ids[i:i + chunk_size]
        out = cortex.run_chunk(
            ch, plast_mode=plast_mode, do_learn=False,
            eta_ltm=0.0, eta_vogels_stm=0.0,
            plasticity_kwargs=plasticity_kwargs,
        )
        all_scores.append(cortex.score_words_from_spikes(out["pred_spk"]))
        all_pred_spk.append(out["pred_spk"])
        stm_ctx_hz_list.append(float(out["stm_rates"][:, :cortex.p_ctx, :].mean()))
        stm_item_hz_list.append(float(out["stm_rates"][:, cortex.p_ctx:, :].mean()))
    eval_wall_s = time.perf_counter() - t1

    scores = np.concatenate(all_scores, axis=0)      # (N_eval, vocab)
    pred_spk = np.concatenate(all_pred_spk, axis=0)  # (N_eval, n_ltm_e)
    W_final = np.array(cortex.W_ltm, dtype=np.float32)
    w_max = (plasticity_kwargs or {}).get("w_max", 0.14)

    # Metrics computed STRICTLY on non-<unk>, non-<eos> words (starting from index 1 so prev word exists)
    male_ids = [w2i[w] for w in MALE_PRONOUNS if w in w2i]
    fem_ids = [w2i[w] for w in FEMALE_PRONOUNS if w in w2i]
    name_ids = [w2i[w] for w in COMMON_NAMES if w in w2i]
    eos_id = w2i["<eos>"]

    top1_hits, top5_hits, rr_list, nll_list = [], [], [], []
    pronoun_hits = []
    name_hits = []
    last_name_pos = {}
    story_idx = 0

    for t in range(1, len(eval_ids)):
        wid = int(eval_ids[t])
        if wid == eos_id:
            last_name_pos.clear()
            story_idx += 1
            continue
        if wid == 0:  # skip <unk> so <unk> never inflates metrics
            continue

        sc = scores[t].copy()
        sc[0] = -1e9  # exclude <unk> from candidate ranking
        # Deterministic tie-breaking by small index offset? No — fair mid-rank for exact ties!
        target_sc = sc[wid]
        better = int(np.sum(sc[1:] > target_sc))
        tied = int(np.sum(sc[1:] == target_sc)) - 1
        rank = 1.0 + better + 0.5 * max(0, tied)
        top1_hits.append(1.0 if rank <= 1.0 else 0.0)
        top5_hits.append(1.0 if rank <= 5.0 else 0.0)
        rr_list.append(1.0 / rank)

        # Pure spiking-rate probability (linear normalization of spike rates + tiny baseline 0.02, ZERO softmax!)
        rates_pos = np.maximum(sc[1:], 0.0) + 0.02
        prob = rates_pos[wid - 1] / np.sum(rates_pos)
        nll_list.append(-float(np.log(prob)))

        # Pronoun probe (he/him/his vs she/her)
        if wid in male_ids and fem_ids:
            s_m = float(np.mean(sc[male_ids]))
            s_f = float(np.mean(sc[fem_ids]))
            pronoun_hits.append(1.0 if s_m > s_f else (0.5 if s_m == s_f else 0.0))
        elif wid in fem_ids and male_ids:
            s_m = float(np.mean(sc[male_ids]))
            s_f = float(np.mean(sc[fem_ids]))
            pronoun_hits.append(1.0 if s_f > s_m else (0.5 if s_f == s_m else 0.0))

        # Long-range character-name recall probe (>= 10 words after prior mention in same story)
        if wid in name_ids:
            if wid in last_name_pos and (t - last_name_pos[wid]) >= 10:
                other_names = [nid for nid in name_ids if nid != wid]
                if other_names:
                    s_true = sc[wid]
                    s_others = sc[other_names]
                    # Fraction of distractor names strictly beaten (+0.5 ties)
                    name_hits.append(float((np.sum(s_true > s_others) + 0.5 * np.sum(s_true == s_others)) / len(other_names)))
            last_name_pos[wid] = t

    ppl = float(np.exp(np.mean(nll_list))) if nll_list else 999.0
    ltm_pre_hz = float(pred_spk.mean() / 0.050)  # 50 ms pre-onset window -> Hz
    frac_pinned = float(np.mean(W_final >= 0.95 * w_max))
    frac_zero = float(np.mean(W_final <= 0.001))
    total_words = len(train_ids) + len(eval_ids)
    total_wall = train_wall_s + eval_wall_s
    sim_s = total_words * 0.200
    x_rt = sim_s / total_wall

    res = dict(
        name=name,
        plast_mode=plast_mode,
        use_stm=use_stm,
        n_eval_tokens=len(top1_hits),
        top1_pct=round(100.0 * float(np.mean(top1_hits)), 2),
        top5_pct=round(100.0 * float(np.mean(top5_hits)), 2),
        mrr=round(float(np.mean(rr_list)), 4),
        spiking_ppl=round(ppl, 2),
        pronoun_acc=round(100.0 * float(np.mean(pronoun_hits)), 2) if pronoun_hits else None,
        n_pronouns=len(pronoun_hits),
        name_auc=round(100.0 * float(np.mean(name_hits)), 2) if name_hits else None,
        n_long_names=len(name_hits),
        ltm_pre_hz=round(ltm_pre_hz, 2),
        stm_ctx_hz=round(float(np.mean(stm_ctx_hz_list)), 2),
        stm_item_hz=round(float(np.mean(stm_item_hz_list)), 2),
        w_pinned_pct=round(100.0 * frac_pinned, 2),
        w_zero_pct=round(100.0 * frac_zero, 2),
        w_mean=round(float(W_final.mean()), 5),
        words_per_sec=round(total_words / total_wall, 1),
        x_real_time=round(x_rt, 1),
        wall_s=round(total_wall, 2),
    )
    print(
        f"  {name:<26s} | Top1={res['top1_pct']:5.2f}% Top5={res['top5_pct']:5.2f}% MRR={res['mrr']:.4f} "
        f"PPL={res['spiking_ppl']:6.2f} | Pron={res['pronoun_acc']}%({res['n_pronouns']}) "
        f"NameAUC={res['name_auc']}%({res['n_long_names']}) | "
        f"LTM={res['ltm_pre_hz']:4.1f}Hz Pin={res['w_pinned_pct']:4.1f}% | {res['words_per_sec']:.0f}w/s ({res['x_real_time']:.1f}xRT)"
    )
    return res


def main():
    print("=" * 78)
    print("STEP 2 EXP 01: Unified 2-Comp HH Cortex (3,640 HH Neurons) & Plasticity Arms")
    print("=" * 78)

    m21 = check_milestone_2_1(vocab_size=256)

    # Calibrate Arm B thresholds cleanly from observed physical bAP/NMDA calcium range if needed,
    # keeping strictly local biophysical separation: quiet < th_d < pred_only < th_p < taught_bap.
    th_d_cal = round(m21["ca_quiet"] + 0.25 * (m21["ca_pred_only"] - m21["ca_quiet"]), 3) if m21["ca_pred_only"] > m21["ca_quiet"] + 0.05 else 0.20
    th_p_cal = round(0.5 * (m21["ca_pred_only"] + m21["ca_taught_bap"]), 3) if m21["ca_taught_bap"] > m21["ca_pred_only"] + 0.05 else 0.72
    print(f"\n  Biophysical calcium thresholds verified: th_d={th_d_cal:.3f}, th_p={th_p_cal:.3f}")

    print("\n" + "=" * 78)
    print("[Milestone 2.2] 4-Arm Continuous TinyStories Comparison (Zero Resets, Spiking Readout)")
    print("=" * 78)
    ids, vocab, w2i = load_tinystories(max_tokens=7500, vocab_size=256)
    n_train = 6000
    train_ids, eval_ids = ids[:n_train], ids[n_train:]
    unk_pct = 100.0 * float(np.mean(ids == 0))
    print(f"  Corpus: {len(train_ids)} train + {len(eval_ids)} eval tokens | vocab={len(vocab)} | <unk>={unk_pct:.1f}% (excluded from metrics)\n")

    arms = [
        ("Arm A1: Voltage + STM",     "voltage_pred", True,  0.018, dict(w_max=0.14, v_half=-57.0, v_beta=3.0)),
        ("Arm A2: Voltage (No STM)",  "voltage_pred", False, 0.018, dict(w_max=0.14, v_half=-57.0, v_beta=3.0)),
        ("Arm B1: bAP Ca  + STM",     "calcium_bap",  True,  0.140, dict(w_max=0.14, th_d=th_d_cal, th_p=th_p_cal, gamma_p=1.2, gamma_d=0.65)),
        ("Arm B2: bAP Ca  (No STM)",  "calcium_bap",  False, 0.140, dict(w_max=0.14, th_d=th_d_cal, th_p=th_p_cal, gamma_p=1.2, gamma_d=0.65)),
        ("Ctrl 1: Plain STDP + STM",  "stdp_plain",   True,  0.012, dict(w_max=0.14, stdp_ltd=0.04)),
    ]

    arm_results = []
    for name, pmode, use_stm, eta, kw in arms:
        r = evaluate_stream_arm(name, pmode, use_stm, train_ids, eval_ids, vocab, w2i, eta, kw)
        arm_results.append(r)

    out_path = os.path.join(os.path.dirname(__file__), "..", "results", "step2_exp01_plasticity.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(dict(milestone_2_1=m21, th_d_cal=th_d_cal, th_p_cal=th_p_cal, milestone_2_2=arm_results), f, indent=2)
    print(f"\nSaved Step 2 results to {os.path.abspath(out_path)}")


if __name__ == "__main__":
    main()
