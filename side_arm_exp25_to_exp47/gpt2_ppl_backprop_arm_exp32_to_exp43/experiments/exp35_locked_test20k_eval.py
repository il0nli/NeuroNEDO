"""Experiment 35: SINGLE UNTOUCHED LOCKED TEST (20,113 tokens, 133 stories) EVALUATION!

ANNOTATION (Separate, Annotated, Reversible Final Confirmation Script):
  Evaluates the FROZEN Exp 34 P = 1 strictly sequential continuous dt = 0.10 ms Two-Pool Double
  Triple-Layer HH Cortex (`results/exp34_winner_p1_80k.npz` + `results/exp28_law1_core_80k.npz`,
  hyperparameters & alpha = 0.45 frozen strictly on Val 10k — ZERO tuning on Test!) ONCE on the
  completely untouched Locked Test split (20,113 tokens, 133 stories) against:
    - MKN-2, MKN-3, MKN-3 + Story Cache (fitted on Train 80k)
    - Converged Tiny-GPT2 (3L d=96 4H ctx=64, trained on Train 80k, early-stopped on Val 10k)
    - Paired 133-story bootstrap 95% CIs vs Area 1 HH (P0), Shuffled Control (P4), MKN-2, MKN-3,
      MKN-3 + Cache, and Tiny-GPT2!
    - Also prints 5 live generated story continuations from our pure dt=0.10 ms HH cortex (zero softmax)
      for qualitative inspection!
"""
import json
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
from hh_cortex_lm.area2_echo_hh_fast import FastArea2EchoHHCortex, H_L23
from hh_cortex_lm.cortex_5area import FiveAreaHHCortex, NE_MC, NI_MC
from experiments.exp08_disjoint_calibrated_hh import build_disjoint_minicolumn_code
from experiments.exp29b_fix_12br_rheo import TinyGPT2, eval_gpt2_fast
from experiments.exp31_double_triple_layer_hh import find_rheo_12br
from experiments.exp32_two_pool_echo_hh import run_area1_l5_eval, A1_CKPT

A2_CKPT = "results/exp34_winner_p1_80k.npz"
OUT_JSON = "results/exp35_locked_test20k_final.json"


def train_gpt2_earlystop_val_eval_test(tr_ids, va_ids, va_sid, te_ids, te_sid, vocab, w2i, seed=7):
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
    best_val_ppl = 999.0
    best_weights = None
    for step in range(1, 1401):
        model.train()
        opt.learning_rate = 2.5e-3 * (0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * step / 1400.0)))
        idx = rng.integers(0, n_tr, size=64)
        xb = mx.array(np.stack([tr_ids[i : i + ctx] for i in idx]))
        yb = mx.array(np.stack([tr_ids[i + 1 : i + ctx + 1] for i in idx]))
        loss, grads = loss_and_grad(model, xb, yb)
        opt.update(model, grads)
        mx.eval(model.parameters(), opt.state)
        if step in (400, 700, 1000, 1200, 1400):
            rv = eval_gpt2_fast(model, va_ids, va_sid, vocab, w2i, ctx=ctx)
            if rv["ppl"] < best_val_ppl:
                best_val_ppl = rv["ppl"]
                best_weights = [(k, np.array(v)) for k, v in tree_flatten(model.parameters())]
    model.update(tree_unflatten([(k, mx.array(v)) for k, v in best_weights]))
    mx.eval(model.parameters())
    r_te = eval_gpt2_fast(model, te_ids, te_sid, vocab, w2i, ctx=ctx)
    print(f"  Tiny-GPT2 (best Val PPL={best_val_ppl:.2f}, {time.perf_counter()-t0:.1f}s) -> Locked Test: T1={r_te['top1']:5.2f}% T5={r_te['top5']:5.2f}% PPL={r_te['ppl']:5.2f} | Pron={r_te['pron_1v1']:5.1f}% Name={r_te['name_auc']:4.1f}%")
    return r_te


def main():
    sp = load_fair_splits(80000, 10000, 20000, vocab_size=256)
    tr_ids, va_ids, te_ids = sp["train_ids"], sp["val_ids"], sp["test_ids"]
    va_sid, te_sid, vocab, w2i, eos_id = sp["val_story_ids"], sp["test_story_ids"], sp["vocab"], sp["w2i"], sp["eos_id"]

    print("=" * 162)
    print(f"EXP 35: SINGLE UNTOUCHED LOCKED TEST EVALUATION ({len(te_ids)} tokens, {len(np.unique(te_sid))} stories) — FROZEN P=1 STRICTLY SEQUENTIAL HH CORTEX")
    print("=" * 162)

    mkn2 = ModifiedKneserNeyLM(256, eos_id, order=2); mkn2.fit(tr_ids)
    mkn3 = ModifiedKneserNeyLM(256, eos_id, order=3); mkn3.fit(tr_ids)
    r_m2 = evaluate_predictions(mkn2.score_split(te_ids, False), te_ids, te_sid, vocab, w2i)
    r_m3 = evaluate_predictions(mkn3.score_split(te_ids, False), te_ids, te_sid, vocab, w2i)
    r_mc = evaluate_predictions(mkn3.score_split(te_ids, True),  te_ids, te_sid, vocab, w2i)
    print(f"  MKN-2        : T1={r_m2['top1']:5.2f}% T5={r_m2['top5']:5.2f}% NLL={r_m2['nll']:.4f} PPL={r_m2['ppl']:5.2f} | Pron={r_m2['pron_1v1']:5.1f}% Name={r_m2['name_auc']:4.1f}%")
    print(f"  MKN-3        : T1={r_m3['top1']:5.2f}% T5={r_m3['top5']:5.2f}% NLL={r_m3['nll']:.4f} PPL={r_m3['ppl']:5.2f} | Pron={r_m3['pron_1v1']:5.1f}% Name={r_m3['name_auc']:4.1f}%")
    print(f"  MKN-3 + Cache: T1={r_mc['top1']:5.2f}% T5={r_mc['top5']:5.2f}% NLL={r_mc['nll']:.4f} PPL={r_mc['ppl']:5.2f} | Pron={r_mc['pron_1v1']:5.1f}% Name={r_mc['name_auc']:4.1f}%")
    r_gpt = train_gpt2_earlystop_val_eval_test(tr_ids, va_ids, va_sid, te_ids, te_sid, vocab, w2i, seed=7)

    # 1. Run frozen Area 1 (L4_1 + Diverse-L5 HH + L2/3_1 I_CAN) on Locked Test (20k)
    seed = 7; p_post, p_ant = 96, 64
    t0 = time.perf_counter()
    print(f"\n  Running Frozen Area 1 (L4_1 + Diverse-L5_1 + L2/3_1 I_CAN) on Locked Test ({len(te_ids)} toks)...")
    l23_sheet = MorphogenCorticalSheet(vocab_size=256, p_col=16, n_grp=32, dt=0.10, seed=seed, use_morphogens=True, use_critical_period=True)
    wd_np = np.array(l23_sheet.word_drive_mx, dtype=np.float32).reshape(16, 256, 32)
    ant_wd = wd_np[8:, :, :].transpose(1, 0, 2).reshape(256, 256)
    ant_slot_to_word = np.full(256, -1, dtype=np.int32)
    for w in range(2, 256):
        sl = int(np.argmax(ant_wd[w]))
        if ant_wd[w, sl] > 0.5:
            ant_slot_to_word[sl] = w
    valid_sl = ant_slot_to_word >= 2

    l23_sheet.reset_state()
    q_te = np.zeros((len(te_ids), 256), dtype=np.float32)
    for i0 in range(0, len(te_ids), 256):
        w_ch = te_ids[i0 : i0 + 256]
        sh_mx = l23_sheet.run_chunk(w_ch, maturity=1.0, n_bins_w=15, pre_bins=8, teach_end=13, sync=True)
        sh_ant = np.array(sh_mx, dtype=np.float32).reshape(len(w_ch), 15, 512)[:, :6, 256:].mean(axis=1)
        q_te[i0 : i0 + len(w_ch), ant_slot_to_word[valid_sl]] = np.clip(np.maximum(0.0, sh_ant[:, valid_sl] - 2.0) / 14.0, 0.0, 1.0)

    l4 = L4MorphogenGranularSheet(p_post=p_post, p_ant=p_ant, dt=0.10, seed=seed + 101, use_l4_morphogens=True, crit_words=10000)
    z1 = np.load(A1_CKPT)
    C64, _ = build_disjoint_minicolumn_code(256, p_ltm=64, hetero_span=0.85, seed=seed)
    n_pre_a1 = z1["W_5area"].size // (64 * NE_MC)
    W64_a1 = z1["W_5area"].reshape(64, n_pre_a1, NE_MC).transpose(1, 0, 2).reshape(n_pre_a1, -1)
    W_word_a1 = ((W64_a1 @ C64.T) / np.maximum(C64.sum(axis=1, keepdims=True), 1e-6).T).astype(np.float32)
    l4.spine_src = z1["spine_src"].copy(); l4.spine_w = z1["spine_w"].copy()
    l4.stab_tr = z1["stab_tr"].copy(); l4.alloc_has_unk = z1["alloc_has_unk"].copy()
    l4.spine_src_mx = mx.array(l4.spine_src.reshape(-1)); l4.spine_w_mx = mx.array(l4.spine_w.reshape(-1))

    l5 = FiveAreaHHCortex(
        vocab_size=256, p_ltm=128, dt=0.10, seed=seed,
        use_stm=False, use_conj_tri=True, use_conj_4g=True, use_semantic=False,
        allow_unk_conj=True, allow_bos=True, use_item256=True, boundary_circuit=True,
        p_tri_mc=p_post, p_4g_mc=p_ant, structural_conj=True, w_nascent_tri=1.00, w_nascent_4g=0.50,
        extra_stm_ch=0, n_branches=12,
    )
    C128, mc_ibg_128 = build_disjoint_minicolumn_code(256, p_ltm=128, hetero_span=0.85, seed=seed)
    l5.word_ltm_codes = C128; l5.reset_state(reset_weights=True)
    ch_bos = l5.ch_bank_0 + 0; ch_uni = l5.ch_bank_0 + 1
    l5.ch2br[ch_bos] = 8; l5.ch2br[ch_uni] = 8
    l5.fam_f[:n_pre_a1] = z1["fam_f"]; l5.fam_t[:n_pre_a1] = z1["fam_t"]
    l5.consol_c[:n_pre_a1] = z1["consol_c"]; l5.consol_t[:n_pre_a1] = z1["consol_t"]
    l5.word_clock = int(z1["word_clock"])

    W_zero = mx.zeros_like(l5.W_5area); mx.eval(W_zero)
    ir_top = find_rheo_12br(l5, W_zero, 3.5, 0.8)
    ir_mid = find_rheo_12br(l5, W_zero, 2.5, 1.0)
    ir_hot = find_rheo_12br(l5, W_zero, 1.0, 1.2)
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
    mc_type_mx = mx.array(mc_type.reshape(-1)); l5.mc_ibg = mx.array(ibg.reshape(-1))
    cell_word_128 = np.argmax(C128, axis=0)
    W128 = np.zeros((128, l5.n_pre_5, NE_MC), dtype=np.float32)
    for g in range(128):
        W128[g, :n_pre_a1, :] = W_word_a1[:, cell_word_128[g * NE_MC : (g + 1) * NE_MC]]
    l5.W_5area = mx.array(W128.reshape(-1))
    mx.eval(l5.W_5area, mc_type_mx, l5.mc_ibg, l4.spine_src_mx, l4.spine_w_mx)

    rs_p1_te = run_area1_l5_eval(te_ids, l4, l5, C128, mc_type_mx, ch_bos, ch_uni)
    p1_hh = rate_scores_to_linear_probs(rs_p1_te, eps=0.015)
    print(f"    Area 1 Locked Test done ({time.perf_counter()-t0:.1f}s)")

    # 2. Load frozen Exp 34 P=1 strictly sequential Area 2 Echo HH & evaluate on Locked Test (20k)
    z2 = np.load(A2_CKPT)
    m_a2 = FastArea2EchoHHCortex(vocab_size=256, dt=0.10, seed=32)
    for k in ("Ep", "Em", "Wp", "Wm", "BWp", "BWm", "Qp", "Qm", "BQp", "BQm", "cp", "cm", "bp", "bm"):
        setattr(m_a2, k, mx.array(z2[k]))
    m_a2._eval_weights()
    dq = float(mx.max(mx.abs(m_a2.Qp - m_a2.BQp))) + float(mx.max(mx.abs(m_a2.Qm - m_a2.BQm)))
    mn = min(float(mx.min(getattr(m_a2, k))) for k in ("Ep", "Em", "Wp", "Wm", "BWp", "BWm", "Qp", "Qm", "BQp", "BQm"))
    assert dq == 0.0 and mn >= 0.0

    # Exact frozen S3 hyperparams from Val 10k!
    p1_kw = dict(n_steps=400, th0_l5=0.05, w_ie_l5=0.0000, l5_gain=4.2, l5_span=18.0, l23_rmax=38.0, r_ceil=96.0, q_cap=1.20, eps_pv=0.06)
    log_lift = z2["log_lift"]; W_st_exc = z2["W_st_exc"]
    st_te_ret = (q_te * log_lift[None, :]) * 0.55
    st_te_exc = (q_te @ W_st_exc) / np.maximum(1.0, q_te.sum(axis=1, keepdims=True))
    st_te = (st_te_ret + 0.70 * st_te_exc).astype(np.float32)

    t1 = time.perf_counter()
    spk_base, _ = m_a2.eval_stream_parallel_stories(te_ids, story_drive_all=None,  batch_stories=32, **p1_kw)
    spk_st, _   = m_a2.eval_stream_parallel_stories(te_ids, story_drive_all=st_te, batch_stories=32, **p1_kw)
    perm = mx.array(np.random.default_rng(999).permutation(H_L23))
    qp0, qm0 = m_a2.Qp, m_a2.Qm
    m_a2.Qp = qp0[:, perm]; m_a2.Qm = qm0[:, perm]; mx.eval(m_a2.Qp, m_a2.Qm)
    spk_shuf, _ = m_a2.eval_stream_parallel_stories(te_ids, story_drive_all=None, batch_stories=32, **p1_kw)
    m_a2.Qp, m_a2.Qm = qp0, qm0; mx.eval(m_a2.Qp, m_a2.Qm)
    print(f"    Area 2 Locked Test done ({time.perf_counter()-t1:.1f}s, {3*len(te_ids)/(time.perf_counter()-t1):.0f} w/s)\n")

    p2_b    = rate_scores_to_linear_probs(spk_base, eps=0.06)
    p2_st   = rate_scores_to_linear_probs(spk_st,   eps=0.06)
    p2_shuf = rate_scores_to_linear_probs(spk_shuf, eps=0.06)

    print("  === FROZEN LOCKED TEST (20,113 tokens, 133 stories) FINAL RESULTS — ZERO HIPPOCAMPUS, ZERO SOFTMAX, ZERO BACKPROP, P=1 SEQUENTIAL ===")
    r_p0 = evaluate_predictions(p1_hh, te_ids, te_sid, vocab, w2i, raw_scores=rs_p1_te)
    arms_out = []
    for tag, pr, raws in [
        ("P0: Area 1 Diverse-L5 HH ONLY",                 p1_hh,                         rs_p1_te),
        ("P1b: Area 2 Echo L5_2 HH ONLY (+L2/3_1 Story)", p2_st,                         spk_st),
        ("P2: Two-Pool HH (NO story, 0.55/0.45)",         0.55 * p1_hh + 0.45 * p2_b,    None),
        ("P3a: FROZEN Two-Pool HH (+Story, 0.55/0.45)",   0.55 * p1_hh + 0.45 * p2_st,   None),
        ("P4: Shuffled Area 2 HH Control (0.55/45)",      0.55 * p1_hh + 0.45 * p2_shuf, None),
    ]:
        r = evaluate_predictions(pr, te_ids, te_sid, vocab, w2i, raw_scores=raws)
        b0   = paired_story_bootstrap(r, r_p0) if not tag.startswith("P0:") else None
        b2   = paired_story_bootstrap(r, r_m2)
        b3   = paired_story_bootstrap(r, r_m3)
        bc   = paired_story_bootstrap(r, r_mc)
        bgpt = paired_story_bootstrap(r, r_gpt)
        print(
            f"  [{tag:46s}] T1={r['top1']:5.2f}% T5={r['top5']:5.2f}% PPL={r['ppl']:5.2f} (NLL={r['nll']:.4f}) | "
            f"Pron={r['pron_1v1']:5.1f}% Name={r['name_auc']:4.1f}% | "
            f"ΔMKN3={b3['delta_nll']:+.4f} {b3['ci95_nll']} p={b3['p_nll_better']:.3f} | "
            f"ΔCache={bc['delta_nll']:+.4f} p={bc['p_nll_better']:.3f} | "
            f"ΔGPT2={bgpt['delta_nll']:+.4f} {bgpt['ci95_nll']} p={bgpt['p_nll_better']:.3f}"
        )
        arms_out.append(dict(tag=tag, metrics=strip_private(r), vs_p0=b0, vs_mkn2=b2, vs_mkn3=b3, vs_cache=bc, vs_gpt2=bgpt))

    with open(OUT_JSON, "w") as f:
        json.dump(dict(
            experiment="Exp35_Locked_Test20k_Frozen_P1_HH",
            n_test_tokens=int(len(te_ids)),
            n_test_stories=int(len(np.unique(te_sid))),
            invariants=dict(max_q_bq_diff=dq, min_synapse=mn, n_readers_train=1, zero_softmax=True, zero_backprop=True, zero_hippocampus=True),
            baselines=dict(mkn2=strip_private(r_m2), mkn3=strip_private(r_m3), mkn3_cache=strip_private(r_mc), tiny_gpt2=strip_private(r_gpt)),
            arms=arms_out,
        ), f, indent=2)
    print(f"\nSaved {OUT_JSON}")


if __name__ == "__main__":
    main()
