"""Step 2 Experiment 04: Unified Symmetric Word Codes — Binary Sparsity Sweep & Graded Codes.

Tests the user's architectural proposal on our verified 10-branch active-NMDA (11-comp HH) cortex:
  - ONE unified fixed random sensory code C[w] in [0, 1]^512 per word (zero learned embeddings),
    feeding STM Context, STM Item I_CAN, LTM prev-word dendrites (via fixed random projection),
    and LTM somatic teaching bursts — and decoded IN REVERSE via centered cosine similarity
    (matching both active and silent/graded units, zero softmax!).
  - Adds overlapping 64-ch basal branch coverage + branch-local SK-channel calcium explaining-away.

6 Pre-Registered Arms on continuous TinyStories (6,000 train + 1,500 eval words, <unk> excluded):
  1. Binary  3%  (k=16/512)   — sparse distributed representation (cortical baseline)
  2. Binary  8%  (k=41/512)   — moderate cortical SDR
  3. Binary 20%  (k=102/512)  — semi-dense binary
  4. Binary 50%  (k=256/512)  — full dense random binary to ALL cells (tests Willshaw 1/p^2 wall!)
  5. Graded  8%  (k=41/512)   — sparse graded continuous intensities in [0.25, 1.0]
  6. Graded Full (all 512)    — heavy-tailed lognormal continuous code across ALL 512 cells!

Saves results to `results/step2_exp04_codes.json`.
"""

import json
import os
import time
import numpy as np
import mlx.core as mx

from hh_cortex_lm.multibranch import MultiBranchHHCortex, N_BRANCH
from experiments.exp01_stm_ltm_plasticity import (
    load_tinystories,
    MALE_PRONOUNS,
    FEMALE_PRONOUNS,
    COMMON_NAMES,
)


def build_unified_code(vocab_size: int, n_cells: int, code_type: str, sparsity: float, seed: int = 7) -> np.ndarray:
    """Build ONE unified fixed random code matrix C of shape (vocab_size, n_cells) in [0, 1]."""
    rng = np.random.default_rng(seed)
    C = np.zeros((vocab_size, n_cells), dtype=np.float32)

    if code_type == "binary":
        k = max(1, int(round(sparsity * n_cells)))
        for w in range(vocab_size):
            idx = rng.choice(n_cells, size=k, replace=False)
            C[w, idx] = 1.0
    elif code_type == "graded_sparse":
        k = max(1, int(round(sparsity * n_cells)))
        for w in range(vocab_size):
            idx = rng.choice(n_cells, size=k, replace=False)
            # Continuous graded tuning across active ensemble (scaled so peak = 1.0)
            vals = rng.uniform(0.25, 1.0, size=k).astype(np.float32)
            C[w, idx] = vals
    elif code_type == "graded_full":
        # Heavy-tailed lognormal continuous sensory code across ALL 512 cells (zero hard zeros!)
        # Peaks near 1.0 on ~5-10% strongly-tuned cells with smooth graded tail across all 512 cells.
        raw = np.exp(rng.normal(-2.1, 1.05, size=(vocab_size, n_cells))).astype(np.float32)
        C = np.clip(raw, 0.0, 1.0)
    else:
        raise ValueError(f"Unknown code_type: {code_type}")
    return C


def install_unified_code(cortex: MultiBranchHHCortex, C: np.ndarray, seed: int = 101):
    """Wire ONE unified sensory code C (vocab, 512) into LTM soma, LTM prev-word dendrites, and STM areas."""
    rng = np.random.default_rng(seed)
    vocab_size, n_ltm = C.shape
    cortex.word_ltm_codes = C.astype(np.float32)

    # Fixed random sparse projection from unified sensory code C (512) -> prev_word dendritic channels (128)
    # Normalize each word's prev-word input vector to a consistent L1 norm (~6.0, matching healthy dendritic drive)
    P_prev = (rng.random((n_ltm, cortex.n_prev_ch)) < 0.08).astype(np.float32)
    prev_raw = C @ P_prev
    # Threshold bottom noise on dense codes so prev_word remains selective, then normalize L1 to 8.0
    prev_centered = np.maximum(0.0, prev_raw - np.percentile(prev_raw, 80, axis=1, keepdims=True))
    l1 = np.sum(prev_centered, axis=1, keepdims=True)
    cortex.word_prev_codes = np.where(l1 > 1e-6, prev_centered * (10.0 / np.maximum(l1, 1e-6)), 0.0).astype(np.float32)

    # Fixed random projection from unified code C (512) -> STM Context (64) & STM Item (32) sub-assemblies
    # Keep total STM input current calibrated (top-4 ctx slots, top-2 item slots from C @ P_stm)
    P_ctx = rng.normal(0.0, 1.0, size=(n_ltm, cortex.p_ctx * cortex.n_grp)).astype(np.float32)
    P_item = rng.normal(0.0, 1.0, size=(n_ltm, cortex.p_item * cortex.n_grp)).astype(np.float32)
    ctx_proj = (C - C.mean(axis=1, keepdims=True)) @ P_ctx
    item_proj = (C - C.mean(axis=1, keepdims=True)) @ P_item

    stm_drv = np.zeros((cortex.p_tot, vocab_size, cortex.n_grp), dtype=np.float32)
    for w in range(vocab_size):
        top_c = np.argpartition(ctx_proj[w], -4)[-4:]
        for s in top_c:
            stm_drv[s // cortex.n_grp, w, s % cortex.n_grp] = 3.6
        top_i = np.argpartition(item_proj[w], -2)[-2:]
        for s in top_i:
            stm_drv[cortex.p_ctx + s // cortex.n_grp, w, s % cortex.n_grp] = 4.2
    cortex.stm_word_drive = stm_drv
    cortex.stm_word_drive_mx = mx.array(stm_drv.reshape(-1))


def decode_reverse_cosine(pred_spk: np.ndarray, C: np.ndarray):
    """Reverse decoder: centered cosine similarity between observed LTM spikes and unified word codes C.

    Zero softmax, zero learned readout weights. Matches BOTH active and silent/graded dimensions.
    Also returns linear non-negative assembly firing rates for spiking PPL.
    """
    # Centered cosine similarity: (W, 512) vs (vocab, 512) -> (W, vocab)
    s_c = pred_spk - pred_spk.mean(axis=1, keepdims=True)
    s_norm = np.linalg.norm(s_c, axis=1, keepdims=True)
    c_c = C - C.mean(axis=1, keepdims=True)
    c_norm = np.linalg.norm(c_c, axis=1, keepdims=True)
    denom = np.maximum(s_norm @ c_norm.T, 1e-8)
    cos_scores = (s_c @ c_c.T) / denom

    # Linear rate-weighted projection for positive spiking PPL (no exponentiation)
    c_l1 = np.maximum(C.sum(axis=1, keepdims=True), 1e-6)
    rate_scores = (pred_spk @ C.T) / c_l1.T
    return cos_scores, rate_scores


def run_code_arm(
    name: str,
    code_type: str,
    sparsity: float,
    train_ids: np.ndarray,
    eval_ids: np.ndarray,
    vocab: list[str],
    w2i: dict[str, int],
    chunk_size: int = 32,
):
    cortex = MultiBranchHHCortex(
        vocab_size=len(vocab),
        seed=7,
        use_stm=True,
        item_habituation=True,
        hab_tau_s=120.0,
        hab_deplete=0.25,
    )
    C = build_unified_code(len(vocab), cortex.n_ltm_e, code_type, sparsity, seed=7)
    install_unified_code(cortex, C, seed=101)
    cortex.reset_state(reset_weights=True)

    # Keep identical biophysical parameters across ALL arms (zero per-arm tuning!)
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
        sk_ca_sat=0.60,  # branch-local SK-channel calcium explaining-away!
    )

    t0 = time.perf_counter()
    for i in range(0, len(train_ids), chunk_size):
        cortex.run_chunk(train_ids[i:i + chunk_size], do_learn=True, eta_ltm=0.16, eta_vogels_stm=2e-6, plasticity_kwargs=kw)
    train_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    all_cos, all_rate, all_pred, all_teach, all_plat = [], [], [], [], []
    for i in range(0, len(eval_ids), chunk_size):
        out = cortex.run_chunk(eval_ids[i:i + chunk_size], do_learn=False, eta_ltm=0.0, eta_vogels_stm=0.0, plasticity_kwargs=kw)
        cs, rs = decode_reverse_cosine(out["pred_spk"], C)
        all_cos.append(cs); all_rate.append(rs)
        all_pred.append(out["pred_spk"]); all_teach.append(out["teach_spk"]); all_plat.append(out["n_plateaus"])
    eval_s = time.perf_counter() - t1

    cos_scores = np.concatenate(all_cos, axis=0)
    rate_scores = np.concatenate(all_rate, axis=0)
    pred_spk = np.concatenate(all_pred, axis=0)
    teach_spk = np.concatenate(all_teach, axis=0)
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

        # Positive rate-normalized spiking PPL (directly comparable to Exp 01-03)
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

    total_words = len(train_ids) + len(eval_ids)
    total_wall = train_s + eval_s
    res = dict(
        name=name,
        code_type=code_type,
        sparsity=sparsity,
        code_mean_l1=round(float(C.sum(axis=1).mean()), 2),
        n_eval_tokens=len(top1_hits),
        top1_pct=round(100.0 * float(np.mean(top1_hits)), 2),
        top5_pct=round(100.0 * float(np.mean(top5_hits)), 2),
        mrr=round(float(np.mean(rr_list)), 4),
        spiking_ppl=round(float(np.exp(np.mean(nll_list))), 2),
        pronoun_acc=round(100.0 * float(np.mean(pronoun_hits)), 2) if pronoun_hits else None,
        n_pronouns=len(pronoun_hits),
        name_auc=round(100.0 * float(np.mean(name_hits)), 2) if name_hits else None,
        n_long_names=len(name_hits),
        ltm_pre_hz=round(float(pred_spk.mean() / 0.050), 2),
        ltm_teach_hz=round(float(teach_spk.mean() / 0.100), 2),
        plateaus_per_cell=round(float(n_plat.mean()), 3),
        w_pinned_pct=round(100.0 * float(np.mean(W_all[valid] >= 0.95 * kw["w_max"])), 2),
        w_mean=round(float(W_all[valid].mean()), 5),
        words_per_sec=round(total_words / total_wall, 1),
        wall_s=round(total_wall, 2),
    )
    print(
        f"  {name:<24s} | Top1={res['top1_pct']:5.2f}% Top5={res['top5_pct']:5.2f}% MRR={res['mrr']:.4f} "
        f"PPL={res['spiking_ppl']:6.2f} | Pron={res['pronoun_acc']:5.1f}% NameAUC={res['name_auc']:5.1f}% | "
        f"Pre={res['ltm_pre_hz']:4.1f}Hz Teach={res['ltm_teach_hz']:4.1f}Hz Plat={res['plateaus_per_cell']:.2f} "
        f"Pin={res['w_pinned_pct']:4.1f}% | {res['words_per_sec']:.0f}w/s"
    )
    return res


def main():
    print("=" * 84)
    print("STEP 2 EXP 04: Unified Symmetric Codes (Binary Sparsity Sweep & Graded Codes, 10-Br HH)")
    print("=" * 84)

    ids, vocab, w2i = load_tinystories(max_tokens=7500, vocab_size=256)
    train_ids, eval_ids = ids[:6000], ids[6000:]
    unk_pct = 100.0 * float(np.mean(ids == 0))
    print(f"  Corpus: {len(train_ids)} train + {len(eval_ids)} eval tokens | vocab={len(vocab)} | <unk>={unk_pct:.1f}% (excluded)\n")

    arms = [
        ("Binary  3% (k=16/512)",   "binary",        0.03),
        ("Binary  8% (k=41/512)",   "binary",        0.08),
        ("Binary 20% (k=102/512)",  "binary",        0.20),
        ("Binary 50% (k=256/512)",  "binary",        0.50),
        ("Graded  8% (k=41/512)",   "graded_sparse", 0.08),
        ("Graded Full (Lognormal)", "graded_full",   1.00),
    ]

    results = []
    for name, ctype, sp in arms:
        results.append(run_code_arm(name, ctype, sp, train_ids, eval_ids, vocab, w2i))

    out_path = os.path.join(os.path.dirname(__file__), "..", "results", "step2_exp04_codes.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(dict(arms=results), f, indent=2)
    print(f"\nSaved Exp 04 results to {os.path.abspath(out_path)}")


if __name__ == "__main__":
    main()
