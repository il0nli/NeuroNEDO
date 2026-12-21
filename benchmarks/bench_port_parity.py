"""Port parity suite: checks this machine's backend against float64 RK4 and the committed Mac results.

Implements criteria P1-P4 of the "Snapdragon X2 / Adreno OpenCL Port" pre-registration in docs/BENCHMARKS.md.
Parts are independent (`--part p1|p2|p34|speed`): p1, p2 and p34 may run side by side, `speed` must run alone.
Reads results/step1_hh_benchmarks.json (Mac) and never overwrites it.
"""

import argparse
import hashlib
import importlib
import json
import os
import pkgutil
import sys
import time

import numpy as np
import mlx.core as mx

import hh_cortex_lm
from hh_cortex_lm.metal_hh import CoupledHHPopulations, simulate_panel_metal
from hh_cortex_lm.reference_rk4 import build_epv_circuit, simulate_coupled_epv_rk4, simulate_panel_rk4

sys.path.insert(0, os.path.dirname(__file__))
from bench_hh_solvers import evaluate_panel_parity  # noqa: E402

RES = os.path.join(os.path.dirname(__file__), "..", "results")

INT_INPUTS = {
    "iprm", "ptrs", "idx", "words", "pw1", "pw2", "ant_cnt", "ant_ch", "pair_a", "pair_b", "prev1_ids", "prev2_ids",
    "prev3_ids", "cur_ids", "alloc_w", "bin_act_cnt", "bin_act_ch", "bin_act_br", "w_elig_cnt", "w_elig_ch",
    "w_elig_br", "conn_idx", "spine_src", "col_order",
}
INT_OUTPUTS = {"spk_counts"}
_STM = dict(NE=200, NI=50, TG=256, SLEN=3001, PLEN=654)
_MC = dict(NE_MC=64, NI_MC=16, TG_MC=128, P_LTM=64, NPRE=2048)
_CJ = dict(NE_CJ=64, NI_CJ=16, P_CJ=4)
TEMPLATES = {
    "_PANEL_KERNEL": dict(MODE=1),
    "_COUPLED_KERNEL": dict(NE=800, NI=200, TG=1024, NPRM=16, SLEN=8201, PLEN=2604, NBO=50, MODE=1, USE_VOGELS=1),
    "_STM_KERNEL": dict(_STM, NGRP=8, P_TOT=12),
    "_STM_EXP15_KERNEL": dict(_STM, P_CTX=8, P_ITEM=4, NGRP_CTX=8, NGRP_ITEM=8, MAX_NGRP=8, BND_CLEAR=1),
    "_LTM_KERNEL": dict(NE=512, NI=128, NPRE=256, NPREV=128, PLAST=1),
    "_MB_PROBE_KERNEL": {},
    "_LTM11_KERNEL": dict(NE=512, NI=128, NPRE=256, KMAX=64),
    "_LTM11_MC_KERNEL": dict(_MC, KMAX=64, PLAST=1),
    "_LTM11_SPARSE_KERNEL": dict(_MC, NI_DEND=4, MAX_ACT=240, MAX_ELIG=320, LEARN=1),
    "_LTM13_SEG_KERNEL": dict(_MC, NI_DEND=4, MAX_ACT=240, MAX_ELIG=320, LEARN=1),
    "_CONJ_HH_KERNEL": _CJ,
    "_CONJ_BTSP_KERNEL": _CJ,
    "_STRUCT_CONJ_KERNEL": _CJ,
    "_L4_MORPHOGEN_SPINE_KERNEL": dict(NE_CJ=64, NI_CJ=16, P_L4=4),
    "_SEM_HH_KERNEL": dict(NE_SF=64, NI_SF=16, TG_SF=128, P_SF=4),
    "_MORPHOGEN_SHEET_KERNEL": dict(NE=192, NI=48, TG=256, SLEN=2881, PLEN=630, NGRP=32, P_COL=16),
    "_ATL_STEP_KERNEL": dict(NE=64, NI=16, TG=96, MAX_ANT=16),
    "_ATL_RIPPLE_KERNEL": dict(NE=64, NI=16, TG=96),
    "_PFC_SEMWM_KERNEL": dict(NE=64, NI=16, TG=96),
    "_FUSED_HIER_ATL_KERNEL": dict(NE=96, NI=24, TG=384, MAX_ANT=16),
    "_ATL96_RIPPLE_KERNEL": dict(NE=96, NI=24, TG=128),
    "_FEF_WTA_KERNEL": dict(NE=32, NI=8, TG=64),
    "_HIPP_CA3_CA1_KERNEL": dict(TG=640),
}


def _cached(name, fn):
    """Reuse a deterministic RK4 reference; the key covers the solver, parameter and circuit source."""
    src = os.path.dirname(hh_cortex_lm.__file__)
    h = hashlib.sha256()
    for f in (os.path.join(src, "reference_rk4.py"), os.path.join(src, "neurons.py"), __file__):
        with open(f, "rb") as fh:
            h.update(fh.read())
    path = os.path.join(RES, f"cache_{name}_{h.hexdigest()[:12]}.npz")  # results/*.npz is git-ignored
    if not os.path.exists(path):
        np.savez(path, r=np.array([fn()], dtype=object))
    with np.load(path, allow_pickle=True) as z:
        return z["r"][0]


def p1_compile() -> dict:
    """Build every kernel; only possible on the OpenCL backend (MLX compiles lazily on dispatch)."""
    rt = mx.runtime()
    seen, ok, failed = set(), [], {}
    for m in pkgutil.iter_modules(hh_cortex_lm.__path__):
        mod = importlib.import_module("hh_cortex_lm." + m.name)
        for attr, k in vars(mod).items():
            if type(k).__name__ != "_Kernel" or id(k) in seen:
                continue
            seen.add(id(k))
            t = TEMPLATES[attr]
            need = t.get("TG", t.get("TG_MC", t.get("TG_SF", 128)))
            try:
                src = k.cl_source(
                    ["int32" if n in INT_INPUTS else "float32" for n in k.input_names],
                    ["int32" if n in INT_OUTPUTS else "float32" for n in k.output_names],
                    list(t.items()), need,
                )
                wg = rt.max_wg(rt.build(src, k.name, "-cl-std=CL1.2"))
                if wg < need:
                    raise RuntimeError(f"work-group {need} needed, {wg} available")
                ok.append(attr)
            except RuntimeError as e:
                failed[attr] = str(e)
    print(f"[P1] compiled {len(ok)}/{len(seen)} kernels")
    for a, e in failed.items():
        print(f"  FAIL {a}: {e[:1500]}")
    return dict(passed=not failed and len(ok) == 23, compiled=len(ok), total=len(seen), failed=failed)


def p2_panel(mac) -> dict:
    ref = _cached("rk4_panel", lambda: simulate_panel_rk4(duration_ms=1000.0, dt=0.01, record_dt=0.6))
    rows, good = [], True
    for dt in (0.025, 0.05, 0.10):
        r = evaluate_panel_parity(ref, simulate_panel_metal("full_mid_lut", 1000.0, dt, 0.6))
        m = next(x for x in mac["test_a"] if x["mode"] == "full_mid_lut" and x["dt_ms"] == dt)
        mine = [c[1] for c in r["pyr_counts"] + r["pv_counts"]]
        macc = [c[1] for c in m["pyr_counts"] + m["pv_counts"]]
        same = mine == macc
        good &= same and (dt != 0.025 or r["passed"])
        rows.append(dict(dt=dt, counts_equal_mac=same, here=mine, mac=macc, discrepancy=r["total_discrepancy"],
                         max_err_ms=r["max_spk_err_ms"], mac_max_err_ms=m["max_spk_err_ms"],
                         vd_rmse=r["vd_rmse_mv"], mac_vd_rmse=m["vd_rmse_mv"], rk4_gate=r["passed"]))
        print(f"[P2] dt={dt}: counts==Mac {same} | max err {r['max_spk_err_ms']} ms (Mac {m['max_spk_err_ms']}) | "
              f"Vd RMSE {r['vd_rmse_mv']} (Mac {m['vd_rmse_mv']}) | RK4 gate {r['passed']}")
        if not same:
            print("     here", mine, "\n     mac ", macc)
    return dict(passed=bool(good), rows=rows)


def _coupled(circ, dt=0.10):
    g = CoupledHHPopulations([circ], dt=dt)
    r = g.run(duration_ms=1000.0, mode="full_mid_lut", bin_ms=20.0, eta_vogels=0.0)
    s = slice(15, 35)
    hold = float(r["rate_stim_hz"][0, s].mean() / max(r["rate_unstim_hz"][0, s].mean(), 1e-6))
    return (float(r["mean_E_hz"][0]), float(r["mean_I_hz"][0]), hold), np.array(g.st)


def p3_p4_coupled(mac) -> dict:
    circ = build_epv_circuit(NE=800, NI=200, p_conn=0.08, seed=42)
    # GPU first: a dispatch problem should surface before the slow float64 reference runs.
    a, sa = _coupled(circ)
    b, sb = _coupled(circ)
    det = bool(np.array_equal(sa, sb) and a == b)
    print(f"[P4] bit-identical repeat: {det} (max |diff| = {np.abs(sa - sb).max():.3g})", flush=True)
    m = next(x for x in mac["test_b"] if x["mode"] == "full_mid_lut" and x["dt_ms"] == 0.10)
    mc = (m["e_hz"], m["i_hz"], m["hold_ratio"])
    e_mac = [100 * abs(x - y) / y for x, y in zip(a, mc)]
    for n, x, y, u in zip(("E Hz", "PV Hz", "hold"), a, mc, e_mac):
        print(f"[P3] {n:5s} here {x:.3f} | Mac {y:.3f} ({u:.2f}%)", flush=True)
    ref = _cached("rk4_coupled", lambda: simulate_coupled_epv_rk4(circ, duration_ms=1000.0, dt=0.01, bin_ms=20.0))
    s = slice(15, 35)
    rk = (ref["mean_E_hz"], ref["mean_I_hz"], float(ref["rate_stim_hz"][s].mean() / max(ref["rate_unstim_hz"][s].mean(), 1e-6)))
    e_rk = [100 * abs(x - y) / y for x, y in zip(a, rk)]
    print("[P3] error vs RK4 (%):", [round(e, 2) for e in e_rk])
    return dict(p3=dict(passed=bool(max(e_rk) <= 10 and max(e_mac) <= 2), here=a, mac=mc, rk4=rk, err_mac_pct=e_mac, err_rk4_pct=e_rk),
                p4=dict(passed=det))


def speed() -> dict:
    out = {}
    for lbl, P, ne, ni, p in (("1x1000", 1, 800, 200, 0.08), ("16x1000", 16, 800, 200, 0.08), ("20x250", 20, 200, 50, 0.25)):
        g = CoupledHHPopulations([build_epv_circuit(NE=ne, NI=ni, p_conn=p, seed=100 + k) for k in range(P)], dt=0.10)
        g.run(duration_ms=100.0, eta_vogels=1e-5)
        ts = []
        for _ in range(5):
            g.reset_state()
            t0 = time.perf_counter()
            g.run(duration_ms=500.0, eta_vogels=1e-5)
            ts.append(time.perf_counter() - t0)
        out[lbl] = round(0.5 / float(np.median(ts)), 1)
        print(f"[speed] {lbl}: {out[lbl]}x real time")
    return out


def main():
    part = argparse.ArgumentParser()
    part.add_argument("--part", choices=("p1", "p2", "p34", "speed"), required=True)
    part = part.parse_args().part
    with open(os.path.join(RES, "step1_hh_benchmarks.json")) as f:
        mac = json.load(f)
    rt = mx.runtime()
    t0 = time.perf_counter()
    res = {"p1": lambda: dict(p1=p1_compile()), "p2": lambda: dict(p2=p2_panel(mac)),
           "p34": lambda: p3_p4_coupled(mac), "speed": lambda: dict(speed_x_real_time=speed())}[part]()
    print(" | ".join(f"{k.upper()} {'PASS' if v['passed'] else 'FAIL'}" for k, v in res.items() if "passed" in v),
          f"({time.perf_counter() - t0:.0f}s)")
    with open(os.path.join(RES, f"port_adreno_{part}.json"), "w") as f:
        json.dump(dict(device=rt.name, driver=rt.driver, exp=os.environ.get("MLXCL_EXP", "exp"), **res), f, indent=2)


if __name__ == "__main__":
    main()
