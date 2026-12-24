"""Step 1 Pre-Registered Benchmark Suite: HH Solver Parity & Apple Silicon Metal Throughput.

Evaluates all Metal 2-comp HH solver variants against exact float64 RK4 (dt = 0.01 ms):
  - Test A: 16-cell biophysical panel (8 pyramidal 2-comp HH + 8 Wang-Buzsaki PV HH, 1000 ms)
            1-to-1 spike count match, max spike-time error (ms), dendritic RMSE (mV), bAP peak error (mV)
  - Test B: Coupled balanced E/PV population (800E + 200PV, 1000 ms)
            mean E/PV rates, post-pulse hold ratio, zero NaN/Inf
  - Test C: Serial paired Metal wall-clock throughput (x real time) at P=1 (1k), P=5 (5k), P=16 (16k)
            coupled 2-comp HH neurons over 2000 ms (8 words x 250 ms) with online Vogels PV->E STDP.

Saves machine-readable JSON results to `results/step1_hh_benchmarks.json`.
"""

import json
import os
import time
import numpy as np

from hh_cortex_lm.reference_rk4 import (
    simulate_panel_rk4,
    build_epv_circuit,
    simulate_coupled_epv_rk4,
)
from hh_cortex_lm.metal_hh import (
    simulate_panel_metal,
    CoupledHHPopulations,
)


def evaluate_panel_parity(ref, cand) -> dict:
    """Compare candidate panel run against float64 RK4 ground truth."""
    def match_group(ref_spks, cand_spks):
        extra = 0
        missed = 0
        max_dt_ms = 0.0
        mean_dt_list = []
        per_cell = []
        for r, c in zip(ref_spks, cand_spks):
            if len(r) != len(c):
                if len(c) > len(r):
                    extra += len(c) - len(r)
                else:
                    missed += len(r) - len(c)
                # Still report nearest-spike error for diagnostics
                errs = [float(np.min(np.abs(c - t))) if len(c) else 999.0 for t in r]
                cell_max = max(errs) if errs else 0.0
            else:
                errs = np.abs(r - c)
                cell_max = float(np.max(errs)) if len(errs) else 0.0
                if len(errs):
                    mean_dt_list.extend(errs.tolist())
            max_dt_ms = max(max_dt_ms, cell_max)
            per_cell.append((len(r), len(c), round(cell_max, 4)))
        return dict(
            extra=int(extra),
            missed=int(missed),
            max_dt_ms=float(max_dt_ms),
            mean_dt_ms=float(np.mean(mean_dt_list)) if mean_dt_list else 0.0,
            per_cell=per_cell,
        )

    pyr_m = match_group(ref.pyr_spikes, cand.pyr_spikes)
    pv_m = match_group(ref.pv_spikes, cand.pv_spikes)

    vd_rmse = float(np.sqrt(np.mean((ref.pyr_Vd - cand.pyr_Vd) ** 2)))
    vs_rmse = float(np.sqrt(np.mean((ref.pyr_Vs - cand.pyr_Vs) ** 2)))
    # Peak dendritic bAP depolarization error per cell
    bap_err = float(np.max(np.abs(ref.pyr_Vd.max(axis=0) - cand.pyr_Vd.max(axis=0))))

    total_discrepancy = pyr_m["extra"] + pyr_m["missed"] + pv_m["extra"] + pv_m["missed"]
    max_spk_err = max(pyr_m["max_dt_ms"], pv_m["max_dt_ms"])
    passed = (total_discrepancy == 0) and (max_spk_err <= 1.0) and (vd_rmse <= 1.0) and (bap_err <= 1.5)

    return dict(
        passed=bool(passed),
        total_discrepancy=int(total_discrepancy),
        max_spk_err_ms=round(max_spk_err, 4),
        pyr_max_err_ms=round(pyr_m["max_dt_ms"], 4),
        pv_max_err_ms=round(pv_m["max_dt_ms"], 4),
        pyr_mean_err_ms=round(pyr_m["mean_dt_ms"], 4),
        pv_mean_err_ms=round(pv_m["mean_dt_ms"], 4),
        vd_rmse_mv=round(vd_rmse, 4),
        vs_rmse_mv=round(vs_rmse, 4),
        bap_peak_err_mv=round(bap_err, 4),
        pyr_counts=[(a, b) for a, b, _ in pyr_m["per_cell"]],
        pv_counts=[(a, b) for a, b, _ in pv_m["per_cell"]],
    )


def main():
    print("=" * 78)
    print("STEP 1 BENCHMARK: 2-Comp HH Parity vs float64 RK4 (dt=0.01ms) & Metal Speed")
    print("=" * 78)

    # ------------------------------------------------------------------
    # TEST A: 16-Cell Biophysical Panel
    # ------------------------------------------------------------------
    # record_dt = 0.6 ms divides evenly by 0.01, 0.05, 0.10, 0.15, and 0.20 ms
    rec_dt = 0.6
    print("\n[Test A] Running exact float64 RK4 reference (dt = 0.01 ms, 1000 ms)...")
    t0 = time.perf_counter()
    ref_panel = simulate_panel_rk4(duration_ms=1000.0, dt=0.01, record_dt=rec_dt)
    t_ref_panel = time.perf_counter() - t0
    print(f"  RK4 panel done in {t_ref_panel:.2f}s")
    print(f"  Ref Pyr spikes: {[len(s) for s in ref_panel.pyr_spikes]}")
    print(f"  Ref PV  spikes: {[len(s) for s in ref_panel.pv_spikes]}")

    candidates = [
        ("full_mid_lut", 0.025),
        ("full_rl_lut", 0.05),
        ("full_rl_direct", 0.05),
        ("full_mid_lut", 0.05),
        ("full_rl_lut", 0.10),
        ("full_rl_direct", 0.10),
        ("full_mid_lut", 0.10),
        ("full_mid_lut", 0.15),
        ("reduced_rl_lut", 0.10),
        ("reduced_mid_lut", 0.10),
        ("reduced_mid_lut", 0.15),
        ("reduced_mid_lut", 0.20),
    ]

    test_a_results = []
    print("\n  Mode               dt(ms)  Discrep  MaxErr(ms)  PyrErr  PVErr   VdRMSE  bAPErr  Status")
    print("  " + "-" * 86)
    for mode, dt in candidates:
        cand = simulate_panel_metal(mode=mode, duration_ms=1000.0, dt=dt, record_dt=rec_dt)
        res = evaluate_panel_parity(ref_panel, cand)
        res["mode"] = mode
        res["dt_ms"] = dt
        test_a_results.append(res)
        status = "PASS" if res["passed"] else "FAIL"
        print(
            f"  {mode:<18s} {dt:>5.2f}   {res['total_discrepancy']:>4d}     "
            f"{res['max_spk_err_ms']:>8.4f}   {res['pyr_max_err_ms']:>6.3f}  {res['pv_max_err_ms']:>6.3f}  "
            f"{res['vd_rmse_mv']:>6.3f}  {res['bap_peak_err_mv']:>6.3f}  {status}"
        )

    # ------------------------------------------------------------------
    # TEST B: Coupled Balanced E/PV Population Parity (800E + 200PV)
    # ------------------------------------------------------------------
    print("\n[Test B] Coupled 800E + 200PV Population Parity (1000 ms)...")
    circuit = build_epv_circuit(NE=800, NI=200, p_conn=0.08, seed=42)
    t0 = time.perf_counter()
    ref_net = simulate_coupled_epv_rk4(circuit, duration_ms=1000.0, dt=0.01, bin_ms=20.0)
    t_ref_net = time.perf_counter() - t0
    # Post-pulse hold ratio: [300..700 ms] stim vs unstim
    hold_slice = slice(15, 35)
    ref_hold = float(ref_net["rate_stim_hz"][hold_slice].mean() / max(ref_net["rate_unstim_hz"][hold_slice].mean(), 1e-6))
    print(
        f"  RK4 coupled (dt=0.01ms) done in {t_ref_net:.2f}s | "
        f"E={ref_net['mean_E_hz']:.2f} Hz, PV={ref_net['mean_I_hz']:.2f} Hz, "
        f"stim_hold_ratio={ref_hold:.3f}, astro={ref_net['final_astro_hz']:.2f} Hz"
    )

    # Evaluate passing candidates (plus key fast modes for visibility)
    test_b_modes = [
        ("full_rl_lut", 0.05),
        ("full_mid_lut", 0.05),
        ("full_rl_lut", 0.10),
        ("full_mid_lut", 0.10),
        ("full_mid_lut", 0.15),
        ("reduced_rl_lut", 0.10),
        ("reduced_mid_lut", 0.10),
        ("reduced_mid_lut", 0.15),
    ]
    test_b_results = []
    print("\n  Mode               dt(ms)   E_Hz (err%)      PV_Hz (err%)     Hold (err%)   Status")
    print("  " + "-" * 84)
    for mode, dt in test_b_modes:
        gpu = CoupledHHPopulations([circuit], dt=dt)
        r = gpu.run(duration_ms=1000.0, mode=mode, bin_ms=20.0, eta_vogels=0.0)
        e_hz = float(r["mean_E_hz"][0])
        i_hz = float(r["mean_I_hz"][0])
        hold = float(r["rate_stim_hz"][0, hold_slice].mean() / max(r["rate_unstim_hz"][0, hold_slice].mean(), 1e-6))
        e_err = 100.0 * abs(e_hz - ref_net["mean_E_hz"]) / max(ref_net["mean_E_hz"], 1e-6)
        i_err = 100.0 * abs(i_hz - ref_net["mean_I_hz"]) / max(ref_net["mean_I_hz"], 1e-6)
        h_err = 100.0 * abs(hold - ref_hold) / max(ref_hold, 1e-6)
        finite = bool(np.isfinite(e_hz) and np.isfinite(i_hz) and np.isfinite(hold))
        passed = finite and (e_err <= 10.0) and (i_err <= 10.0) and (h_err <= 10.0)
        test_b_results.append(dict(
            mode=mode, dt_ms=dt, e_hz=round(e_hz, 3), i_hz=round(i_hz, 3), hold_ratio=round(hold, 4),
            e_err_pct=round(e_err, 2), i_err_pct=round(i_err, 2), hold_err_pct=round(h_err, 2),
            passed=passed,
        ))
        print(
            f"  {mode:<18s} {dt:>5.2f}   {e_hz:>6.2f} ({e_err:>5.2f}%)  "
            f"{i_hz:>6.2f} ({i_err:>5.2f}%)  {hold:>6.3f} ({h_err:>5.2f}%)  {'PASS' if passed else 'FAIL'}"
        )

    # ------------------------------------------------------------------
    # TEST C: Serial Paired Metal Throughput (with online Vogels STDP)
    # ------------------------------------------------------------------
    print("\n[Test C] End-to-End Metal Throughput (2000 ms sim, online Vogels STDP active, median of 5 warm runs)...")
    speed_modes = [
        ("full_rl_direct", 0.05),
        ("full_rl_lut", 0.05),
        ("full_mid_lut", 0.05),
        ("full_rl_direct", 0.10),
        ("full_rl_lut", 0.10),
        ("full_mid_lut", 0.10),
        ("full_mid_lut", 0.15),
        ("reduced_rl_lut", 0.10),
        ("reduced_mid_lut", 0.15),
    ]
    pop_configs = [
        ("1x1000", 1, 800, 200, 0.08),
        ("5x1000", 5, 800, 200, 0.08),
        ("10x500", 10, 400, 100, 0.14),
        ("20x250", 20, 200, 50, 0.25),
        ("16x1000", 16, 800, 200, 0.08),
    ]
    sim_ms = 2000.0
    test_c_results = []

    header = "  Mode               dt(ms)  " + "  ".join([f"{lbl:>16s}" for lbl, _, _, _, _ in pop_configs])
    print("\n" + header)
    print("  " + "-" * (len(header) - 2))

    circuits_1000 = [build_epv_circuit(NE=800, NI=200, p_conn=0.08, seed=100 + k) for k in range(16)]
    circuits_500 = [build_epv_circuit(NE=400, NI=100, p_conn=0.14, seed=200 + k) for k in range(10)]
    circuits_250 = [build_epv_circuit(NE=200, NI=50, p_conn=0.25, seed=300 + k) for k in range(20)]

    for mode, dt in speed_modes:
        row = dict(mode=mode, dt_ms=dt, speeds_x_rt={}, wall_ms={})
        cols = []
        for lbl, P, ne, ni, _ in pop_configs:
            if ne == 800:
                circs = circuits_1000[:P]
            elif ne == 400:
                circs = circuits_500[:P]
            else:
                circs = circuits_250[:P]
            gpu = CoupledHHPopulations(circs, dt=dt)
            # Warmup launch (compiles Metal pipeline + populates caches)
            gpu.run(duration_ms=200.0, mode=mode, bin_ms=20.0, eta_vogels=1e-5)
            times = []
            for _ in range(5):
                gpu.reset_state()
                t0 = time.perf_counter()
                gpu.run(duration_ms=sim_ms, mode=mode, bin_ms=20.0, eta_vogels=1e-5)
                times.append(time.perf_counter() - t0)
            med_s = float(np.median(times))
            x_rt = (sim_ms * 0.001) / med_s
            row["speeds_x_rt"][lbl] = round(x_rt, 1)
            row["wall_ms"][lbl] = round(med_s * 1000.0, 2)
            cols.append(f"{x_rt:>6.1f}x ({med_s*1000:>5.1f}ms)")
        test_c_results.append(row)
        print(f"  {mode:<18s} {dt:>5.2f}  " + "  ".join(cols))

    out_path = os.path.join(os.path.dirname(__file__), "..", "results", "step1_hh_benchmarks.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    payload = dict(
        test_a_ref_wall_s=round(t_ref_panel, 3),
        test_a=test_a_results,
        test_b_ref=dict(
            wall_s=round(t_ref_net, 3),
            mean_E_hz=round(ref_net["mean_E_hz"], 3),
            mean_I_hz=round(ref_net["mean_I_hz"], 3),
            hold_ratio=round(ref_hold, 4),
            final_astro_hz=round(ref_net["final_astro_hz"], 3),
        ),
        test_b=test_b_results,
        test_c=test_c_results,
    )
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved full benchmark results to {os.path.abspath(out_path)}")


if __name__ == "__main__":
    main()
