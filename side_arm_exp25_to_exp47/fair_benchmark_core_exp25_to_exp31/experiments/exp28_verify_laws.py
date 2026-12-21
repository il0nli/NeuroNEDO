"""15-second exact verification of Law 1 (local 1/(c0+N_j) presynaptic metaplasticity) & Law 2 (exact Metal HH rheobase).

Verifies BEFORE launching 80k HH training:
  1. Exact Metal `_LTM11_SPARSE_KERNEL` rheobase (`I_bg_e` vs spontaneous & evoked spikes at W=0, 0.005, 0.02, 0.10, 0.40).
  2. Exact Val (10k) Zero-Softmax Linear PPL of local `eta_j = 1 / (c0 + N_j)` online Hebbian plasticity
     on Basal w1 + Skip2 + L4 (Tri + 4G) + Tonic Unigram + DI-like familiar-trigram gating vs MKN-2 (35.30) & MKN-3 (31.12)!
"""
import numpy as np
import mlx.core as mx
from hh_cortex_lm.benchmark import (
    load_fair_splits,
    ModifiedKneserNeyLM,
    evaluate_predictions,
    rate_scores_to_linear_probs,
)
from hh_cortex_lm.cortex_5area import (
    FiveAreaHHCortex, _LTM11_SPARSE_KERNEL, NE_MC, NI_MC, NI_DEND, TG_MC, MAX_ACT_BIN, MAX_ELIG_W,
)
from hh_cortex_lm.neurons import SYN_PARAMS
from experiments.exp08_disjoint_calibrated_hh import build_disjoint_minicolumn_code
from experiments.exp14_calibrated_sst_consolidation import base_kw_exp13_anchor


def probe_metal_rheobase():
    print("=== LAW 2: EXACT METAL _LTM11_SPARSE_KERNEL RHEOBASE & f-I CURVE (60ms pre-window) ===")
    l5 = FiveAreaHHCortex(
        vocab_size=256, p_ltm=4, dt=0.10, seed=7,
        use_stm=False, use_conj_tri=False, use_conj_4g=False, use_semantic=False,
        extra_stm_ch=0, n_branches=10,
    )
    # Place 64 distinct test weights w_test on channel 0 -> 64 E cells of minicolumn 0!
    w_grid = np.array([0.0, 0.002, 0.005, 0.010, 0.020, 0.040, 0.080, 0.160, 0.320, 0.520], dtype=np.float32)
    W_arr = np.zeros((l5.p_ltm, l5.n_pre_5, NE_MC), dtype=np.float32)
    for idx, wv in enumerate(w_grid):
        W_arr[0, 0, idx] = wv
    l5.W_5area = mx.array(W_arr.reshape(-1))
    l5.mc_ibg = mx.zeros((l5.p_ltm * (NE_MC + NI_MC),), dtype=mx.float32)

    kw = base_kw_exp13_anchor()
    kw.update(tau_NMDA_ltm=30.0, ampa_gain=1.40, nmda_gain=1.50, g_sd_basal=0.074, g_sd_obl=0.092, g_sd_api=0.068, g_sd_9=0.068, pv_scale=0.0)
    W_len = 8; n_bins_w = 15; b_steps = 100; pre_start = 2; pre_bins = 8; teach_end = 13
    raw_pre = np.zeros((W_len * n_bins_w, l5.n_pre_5), dtype=np.float32)
    dec1 = np.exp(-np.arange(n_bins_w, dtype=np.float32) * 10.0 / 90.0) * 1.8; dec1[6:] = 0.0
    for wi in range(2, W_len):
        raw_pre[wi * n_bins_w + 2 : wi * n_bins_w + 8, 0] = dec1[:6]
    packed = l5._pack_sparse_active(
        raw_pre, W_len, n_bins_w, pre_start, pre_bins, do_learn=False,
        eta_max=0.0, eta_min=0.004, cons_tau_s=300.0, cons_inc=0.025,
        di_fam_gated=False, fam_tau_s=600.0, fam_inc=0.18, unk_rel=0.25, di_4g_scale=0.35,
    )
    bin_cnt, bin_ch, bin_br, bin_val, bin_di_drv, w_cnt, w_ch, w_br, w_val, w_eta, w_mat = packed
    targets = np.zeros((W_len, l5.n_ltm_e), dtype=np.float32)
    p9_dummy = mx.zeros((1,), dtype=mx.float32)
    iprm = mx.array(np.array([W_len, b_steps, n_bins_w, pre_bins, teach_end, 7, pre_start, 4, -1], dtype=np.int32))

    for ou in (0.0, 0.8, 1.8):
        print(f"  -- OU noise = {ou:.1f} nA (PV=0, ampa=1.4, nmda=1.5, no weak boost) --")
        for ibg in (6.8, 7.6, 8.2, 8.6, 9.0, 9.4, 9.8, 10.2):
            l5.reset_state(reset_weights=False, preserve_i_exc=False)
            fprm = np.array([
                0.10, np.exp(-0.10 / SYN_PARAMS.tau_AMPA), np.exp(-0.10 / 30.0), np.exp(-0.10 / SYN_PARAMS.tau_GABA),
                0.0, 0.0, ibg, 0.14, 13.8, 0.52, 1.0, 1.0, 1.40, 1.50, 0.0, 10.0, 0.0001,
                6.0, 0.02, 0.0, 0.0, 0.0, 0.0, -16.5, 6.5, -34.0, 2.5,
                0.074, 0.092, 0.068, 0.72, 0.12, 0.28, ou, 1.0, 0.06, 0.15,
                0.0, 0.0, np.exp(-0.10 / 15.0), 0.75, 1.35, 0.0, 0.022, 0.115, 0.0, 0.0, 0.075, 0.068, 0.006, 1.15, 0.65,
            ], dtype=np.float32)
            out = _LTM11_SPARSE_KERNEL(
                inputs=[
                    l5.lut, iprm, mx.array(fprm), l5.mc_st_5, l5.W_5area, p9_dummy, l5.mc_ibg, l5.di_prm_het, mx.array(targets),
                    mx.array(bin_cnt), mx.array(bin_ch.reshape(-1)), mx.array(bin_br.reshape(-1)), mx.array(bin_val.reshape(-1)), mx.array(bin_di_drv),
                    mx.array(w_cnt), mx.array(w_ch.reshape(-1)), mx.array(w_br.reshape(-1)), mx.array(w_val.reshape(-1)), mx.array(w_eta.reshape(-1)), mx.array(w_mat.reshape(-1)),
                ],
                grid=(l5.p_ltm * TG_MC, 1, 1), threadgroup=(TG_MC, 1, 1),
                template=[("NE_MC", NE_MC), ("NI_MC", NI_MC), ("NI_DEND", NI_DEND), ("TG_MC", TG_MC),
                          ("P_LTM", l5.p_ltm), ("NPRE", l5.n_pre_5), ("MAX_ACT", MAX_ACT_BIN), ("MAX_ELIG", MAX_ELIG_W), ("LEARN", 0)],
                output_shapes=[l5.mc_st_5.shape, (1,), (1,), (W_len, l5.n_ltm_e), (W_len, l5.n_ltm_e), (W_len, l5.n_ltm_e)],
                output_dtypes=[mx.float32] * 6,
            )
            ps = np.array(out[3], dtype=np.float32)[2:, :len(w_grid)].mean(axis=0)
            vals = " ".join(f"{w:.3f}:{s:4.2f}" for w, s in zip(w_grid, ps))
            print(f"    Ibg={ibg:4.1f} | {vals}")


def verify_law1_metaplasticity():
    print("\n=== LAW 1: LOCAL PRESYNAPTIC 1/(c0 + N_j) METAPLASTICITY ON FAIR VAL (10k, 64 stories) ===")
    sp = load_fair_splits(80000, 10000, 20000, vocab_size=256)
    tr_ids, va_ids, va_sid, vocab, w2i, eos_id = sp["train_ids"], sp["val_ids"], sp["val_story_ids"], sp["vocab"], sp["w2i"], sp["eos_id"]

    mkn2 = ModifiedKneserNeyLM(256, eos_id, order=2); mkn2.fit(tr_ids)
    mkn3 = ModifiedKneserNeyLM(256, eos_id, order=3); mkn3.fit(tr_ids)
    r_m2 = evaluate_predictions(mkn2.score_split(va_ids, False), va_ids, va_sid, vocab, w2i)
    r_m3 = evaluate_predictions(mkn3.score_split(va_ids, False), va_ids, va_sid, vocab, w2i)
    print(f"  MKN-2: T1={r_m2['top1']:5.2f}% PPL={r_m2['ppl']:5.2f} | MKN-3: T1={r_m3['top1']:5.2f}% PPL={r_m3['ppl']:5.2f}")

    # Purely online local update: w[j, i] += (1 / (c0 + N[j])) * (S_i - w[j, i]), starting from w = 0!
    # Exact analytical result after 1 pass over tr_ids (100% causal, strictly local to presynaptic channel j!):
    V = 256
    c_uni = np.zeros(V, dtype=np.float64)
    c_bi  = np.zeros((V, V), dtype=np.float64)
    c_sk2 = np.zeros((V, V), dtype=np.float64)
    c_tri = {}
    c_4g  = {}
    N_bi  = np.zeros(V, dtype=np.float64)
    N_sk2 = np.zeros(V, dtype=np.float64)
    N_tri = {}
    N_4g  = {}

    for t in range(1, len(tr_ids)):
        w0 = int(tr_ids[t])
        if w0 == 0: continue
        w1 = int(tr_ids[t - 1])
        w2 = int(tr_ids[t - 2]) if (t >= 2 and w1 != eos_id) else -1
        w3 = int(tr_ids[t - 3]) if (t >= 3 and w1 != eos_id and w2 != eos_id) else -1
        c_uni[w0] += 1.0
        c_bi[w1, w0] += 1.0; N_bi[w1] += 1.0
        if w2 >= 0:
            c_sk2[w2, w0] += 1.0; N_sk2[w2] += 1.0
            k2 = (w2, w1)
            if k2 not in c_tri: c_tri[k2] = np.zeros(V, dtype=np.float64); N_tri[k2] = 0.0
            c_tri[k2][w0] += 1.0; N_tri[k2] += 1.0
        if w3 >= 0:
            k3 = (w3, w2, w1)
            if k3 not in c_4g: c_4g[k3] = np.zeros(V, dtype=np.float64); N_4g[k3] = 0.0
            c_4g[k3][w0] += 1.0; N_4g[k3] += 1.0

    # Local fixed points: w_j = count / (c0 + N_j) (exact online 1/(c0+N_j) Hebbian rule!)
    p_u = c_uni / c_uni.sum()
    W_bi  = c_bi  / (2.0 + N_bi[:, None])
    W_sk2 = c_sk2 / (4.0 + N_sk2[:, None])

    T = len(va_ids)
    s_bi = np.zeros((T, V), dtype=np.float64)
    s_tri = np.zeros((T, V), dtype=np.float64)
    s_4g = np.zeros((T, V), dtype=np.float64)
    s_sk2 = np.zeros((T, V), dtype=np.float64)
    di_tri = np.zeros(T, dtype=np.float64)  # DI familiarity gate = N_tri / (c_tri + N_tri) (strictly local!)
    di_4g  = np.zeros(T, dtype=np.float64)

    for t in range(1, T):
        w1 = int(va_ids[t - 1])
        w2 = int(va_ids[t - 2]) if (t >= 2 and w1 != eos_id) else -1
        w3 = int(va_ids[t - 3]) if (t >= 3 and w1 != eos_id and w2 != eos_id) else -1
        s_bi[t] = W_bi[w1]
        if w2 >= 0:
            s_sk2[t] = W_sk2[w2]
            k2 = (w2, w1)
            if k2 in c_tri:
                n2 = N_tri[k2]
                s_tri[t] = c_tri[k2] / (4.0 + n2)
                di_tri[t] = n2 / (4.0 + n2)
        if w3 >= 0:
            k3 = (w3, w2, w1)
            if k3 in c_4g:
                n3 = N_4g[k3]
                s_4g[t] = c_4g[k3] / (5.0 + n3)
                di_4g[t] = n3 / (5.0 + n3)

    for name, drv in [
        ("Local 1/(c+N): Basal w1 + 0.04*Uni", s_bi + 0.04 * p_u[None, :]),
        ("Local 1/(c+N): w1 + Tri (additive, no DI) + Uni", s_bi + 1.5 * s_tri + 0.04 * p_u[None, :]),
        ("Local 1/(c+N): DI-gated w1 + Tri + 0.04*Uni", (1.0 - 0.72 * di_tri[:, None]) * s_bi + 1.4 * s_tri + 0.04 * p_u[None, :]),
        ("Local 1/(c+N): DI-gated w1 + Tri + 4G + 0.04*Uni", (1.0 - 0.72 * di_tri[:, None]) * s_bi + 1.4 * s_tri + 1.0 * s_4g + 0.04 * p_u[None, :]),
        ("Local 1/(c+N): DI-gated w1 + 0.12*sk2 + Tri + 4G + Uni", (1.0 - 0.72 * di_tri[:, None]) * s_bi + 0.12 * s_sk2 + 1.4 * s_tri + 1.0 * s_4g + 0.03 * p_u[None, :]),
    ]:
        r = evaluate_predictions(rate_scores_to_linear_probs(drv, eps=1e-4), va_ids, va_sid, vocab, w2i)
        print(f"  [{name:54s}] T1={r['top1']:5.2f}% T5={r['top5']:5.2f}% PPL={r['ppl']:5.2f} (NLL={r['nll']:.4f})")


if __name__ == "__main__":
    probe_metal_rheobase()
    verify_law1_metaplasticity()
