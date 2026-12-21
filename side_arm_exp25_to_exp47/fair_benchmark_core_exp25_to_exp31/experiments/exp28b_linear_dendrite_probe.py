"""5-second Metal probe to find the EXACT Non-Shunting Linear Dendritic HH Regime (Spikes / w = constant across 100x range!).

Physics:
  In _LTM11_SPARSE_KERNEL, dendritic Vd = E_exc * g_syn / (0.075 + g_syn).
  When ampa_gain = 1.40, g_syn hits 0.075 at w = 0.03 -> flat shunting saturation from w=0.04..0.52 (compressed 13x -> 2.3x!).
  By keeping g_syn <= 0.06 at w = 0.52 (ampa_gain ~ 0.06..0.18, nmda_gain ~ 0.0..0.15) and raising axial coupling g_sd
  (physiological L5 proximal axial coupling 0.14..0.28 mS/cm^2) right at the exact zero-spontaneous rheobase edge I_rheo,
  dendritic voltage & somatic spike rate become STRICTLY LINEAR in w across [0.002 .. 0.520] with 0.00 spikes at w = 0!
"""
import numpy as np
import mlx.core as mx
from hh_cortex_lm.cortex_5area import (
    FiveAreaHHCortex, _LTM11_SPARSE_KERNEL, NE_MC, NI_MC, NI_DEND, TG_MC, MAX_ACT_BIN, MAX_ELIG_W,
)
from hh_cortex_lm.neurons import SYN_PARAMS

def probe():
    l5 = FiveAreaHHCortex(
        vocab_size=256, p_ltm=4, dt=0.10, seed=7,
        use_stm=False, use_conj_tri=False, use_conj_4g=False, use_semantic=False,
        extra_stm_ch=0, n_branches=10,
    )
    w_grid = np.array([0.0, 0.002, 0.005, 0.010, 0.025, 0.050, 0.100, 0.250, 0.520], dtype=np.float32)
    W_arr = np.zeros((l5.p_ltm, l5.n_pre_5, NE_MC), dtype=np.float32)
    # Replicate each of the 9 w values across 7 cells (63 cells) to get super clean averages across OU noise!
    for idx, wv in enumerate(w_grid):
        W_arr[0, 0, idx * 7 : (idx + 1) * 7] = wv
    l5.W_5area = mx.array(W_arr.reshape(-1))
    l5.mc_ibg = mx.zeros((l5.p_ltm * (NE_MC + NI_MC),), dtype=mx.float32)

    W_len = 12; n_bins_w = 15; b_steps = 100; pre_start = 2; pre_bins = 8; teach_end = 13
    raw_pre = np.zeros((W_len * n_bins_w, l5.n_pre_5), dtype=np.float32)
    dec1 = np.exp(-np.arange(n_bins_w, dtype=np.float32) * 10.0 / 90.0) * 1.8; dec1[6:] = 0.0
    for wi in range(2, W_len):
        raw_pre[wi * n_bins_w + 2 : wi * n_bins_w + 8, 0] = dec1[:6]
    packed = l5._pack_sparse_active(
        raw_pre, W_len, n_bins_w, pre_start, pre_bins, do_learn=False,
        eta_max=0.0, eta_min=0.004, cons_tau_s=300.0, cons_inc=0.0,
        di_fam_gated=False, fam_tau_s=600.0, fam_inc=0.18, unk_rel=0.25, di_4g_scale=0.35,
    )
    bin_cnt, bin_ch, bin_br, bin_val, bin_di_drv, w_cnt, w_ch, w_br, w_val, w_eta, w_mat = packed
    targets = np.zeros((W_len, l5.n_ltm_e), dtype=np.float32)
    p9_dummy = mx.zeros((1,), dtype=mx.float32)
    iprm = mx.array(np.array([W_len, b_steps, n_bins_w, pre_bins, teach_end, 7, pre_start, 5, -1], dtype=np.int32))

    configs = [
        # (name, g_sd_scale, ampa_g, nmda_g, ou, ibg_list)
        ("A: g_sd=2.5x, ampa=0.10, nmda=0.04, OU=0.6", 2.5, 0.10, 0.04, 0.6, [18.0, 19.0, 19.8, 20.4, 21.0]),
        ("B: g_sd=3.5x, ampa=0.08, nmda=0.03, OU=0.8", 3.5, 0.08, 0.03, 0.8, [25.0, 26.5, 27.5, 28.5, 29.5]),
        ("C: g_sd=1.0x, ampa=0.30, nmda=0.05, OU=0.6", 1.0, 0.30, 0.05, 0.6, [9.8, 10.2, 10.5, 10.8, 11.1]),
        ("D: g_sd=1.0x, ampa=0.12, nmda=0.02, OU=0.5", 1.0, 0.12, 0.02, 0.5, [10.0, 10.4, 10.7, 11.0, 11.3]),
    ]
    for nm, gsc, ag, ng, ou, ibgs in configs:
        print(f"\n=== {nm} ===")
        for ibg in ibgs:
            l5.reset_state(reset_weights=False, preserve_i_exc=False)
            fprm = np.array([
                0.10, np.exp(-0.10 / SYN_PARAMS.tau_AMPA), np.exp(-0.10 / 30.0), np.exp(-0.10 / SYN_PARAMS.tau_GABA),
                0.0, 0.0, ibg, 0.14, 13.8, 0.52, 1.0, 1.0, ag, ng, 0.0, 10.0, 0.0001,
                6.0, 0.02, 0.0, 0.0, 0.0, 0.0, -16.5, 6.5, -34.0, 2.5,
                0.074 * gsc, 0.092 * gsc, 0.068 * gsc, 0.72, 0.045, 0.28, ou, 1.0, 0.06, 0.15,
                0.0, 0.0, np.exp(-0.10 / 15.0), 0.75, 1.35, 0.0, 0.022, 0.115, 0.0, 0.0, 0.075, 0.068 * gsc, 0.006, 1.15, 0.65,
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
            ps = np.array(out[3], dtype=np.float32)[2:, :63].reshape(W_len - 2, 9, 7).mean(axis=(0, 2))
            vals = " ".join(f"{w:.3f}:{s:4.2f}" for w, s in zip(w_grid, ps))
            # Check exact linearity ratio: (s(0.52)/s(0.05)) ideally ~ 10.4x!
            lin_rat = ps[8] / max(ps[5], 1e-4)
            print(f"  Ibg={ibg:4.1f} | {vals} | r(.52/.05)={lin_rat:4.1f}x")

if __name__ == "__main__":
    probe()
