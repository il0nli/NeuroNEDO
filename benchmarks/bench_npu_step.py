"""Hexagon NPU feasibility: one HH step function on NPU (ONNX Runtime + QNN), CPU and Adreno.

NPU/CPU need `onnxruntime-qnn onnx numpy` in a separate ARM64 environment:
    <npuenv python> benchmarks/bench_npu_step.py --device npu16|npu32|cpu [--k 10]
Adreno uses the normal project environment:
    .venv/Scripts/python.exe compat/run.py benchmarks/bench_npu_step.py --device gpu
Criteria N1-N3 are in docs/BENCHMARKS.md.
"""

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from hh_cortex_lm.neurons import PYR_PARAMS as P, SYN_PARAMS as Y, pyr_resting_state  # noqa: E402
from hh_cortex_lm.reference_rk4 import make_test_panel_drives  # noqa: E402

N, DT, SHAPE = 4096, 0.10, (1, 4, 32, 32)
STATE = ("Vs", "Vd", "m", "h", "n", "pM")


def drives(on: bool):
    d = make_test_panel_drives()
    z = 1.0 if on else 0.0
    rows = (d["pyr_I_soma_base"] + z * d["pyr_I_soma_pulse"], d["pyr_I_dend_base"], z * d["pyr_g_AMPA_pulse"], z * d["pyr_g_NMDA_pulse"])
    return [np.tile(r, N // 8).astype(np.float32).reshape(SHAPE) for r in rows]


class G:
    """Tiny expression builder over ONNX nodes; mirrors pyr_step_direct in metal_hh.py."""

    def __init__(self):
        self.nodes, self.inits, self.c = [], [], {}

    def const(self, v):
        import onnx
        v = float(v)
        if v not in self.c:
            self.c[v] = f"c{len(self.c)}"
            self.inits.append(onnx.numpy_helper.from_array(np.full((1, 1, 1, 1), v, np.float32), self.c[v]))
        return self.c[v]

    def op(self, kind, *xs, **attrs):
        import onnx
        out = f"t{len(self.nodes)}"
        self.nodes.append(onnx.helper.make_node(kind, [x if isinstance(x, str) else self.const(x) for x in xs], [out], **attrs))
        return out

    def add(self, *xs):
        r = xs[0]
        for x in xs[1:]:
            r = self.op("Add", r, x)
        return r

    def mul(self, *xs):
        r = xs[0]
        for x in xs[1:]:
            r = self.op("Mul", r, x)
        return r

    def sub(self, a, b): return self.op("Sub", a, b)
    def div(self, a, b): return self.op("Div", a, b)
    def exp(self, x): return self.op("Exp", x)
    def lin(self, x, a, b): return self.add(self.mul(x, a), b)  # a*x + b

    def vtrap(self, x, sign):
        """x/(1-exp(-x)) for sign=+1, x/(exp(x)-1) for sign=-1, with the series near 0."""
        small = self.op("Less", self.op("Abs", x), 0.02)
        ser = self.add(self.mul(x, 0.5 * sign), 1.0)
        safe = self.op("Where", small, 1.0, x)
        den = self.sub(1.0, self.exp(self.mul(safe, -1.0))) if sign > 0 else self.sub(self.exp(safe), 1.0)
        return self.op("Where", small, ser, self.div(safe, den))

    def relax(self, x, a, b):
        s = self.add(a, b)
        return self.add(x, self.mul(self.sub(self.div(a, s), x), self.sub(1.0, self.exp(self.mul(s, -DT)))))

    def step(self, st, Is, Id, gA, gN):
        Vs, Vd, m, h, n, pM = st
        vt = P.V_T
        m = self.relax(m, self.mul(self.vtrap(self.lin(Vs, 0.25, -0.25 * (vt + 13)), 1), 1.28),
                       self.mul(self.vtrap(self.lin(Vs, 0.2, -0.2 * (vt + 40)), -1), 1.40))
        h = self.relax(h, self.mul(self.exp(self.lin(Vs, -1 / 18, (vt + 17) / 18)), 0.128),
                       self.mul(self.op("Sigmoid", self.lin(Vs, 0.2, -0.2 * (vt + 40))), 4.0))
        n = self.relax(n, self.mul(self.vtrap(self.lin(Vs, 0.2, -0.2 * (vt + 15)), 1), 0.16),
                       self.mul(self.exp(self.lin(Vs, -0.025, 0.025 * (vt + 10))), 0.5))
        z = self.add(Vs, 35.0)
        rt = self.mul(self.add(self.mul(self.exp(self.mul(z, 0.05)), 3.3), self.exp(self.mul(z, -0.05))), 1 / P.tau_M_max)
        pM = self.add(pM, self.mul(self.sub(self.op("Sigmoid", self.mul(z, 0.1)), pM), self.sub(1.0, self.exp(self.mul(rt, -DT)))))
        gNa, gK, gM = self.mul(m, m, m, h, P.g_Na), self.mul(n, n, n, n, P.g_K), self.mul(pM, P.g_M)
        gt = self.add(gNa, gK, gM, P.g_L_s + P.g_sd)
        num = self.add(self.mul(gNa, P.E_Na), self.mul(self.add(gK, gM), P.E_K), self.mul(Vd, P.g_sd), Is, P.g_L_s * P.E_L)
        vi = self.div(num, gt)
        V1 = self.add(vi, self.mul(self.sub(Vs, vi), self.exp(self.mul(gt, -DT))))
        B = self.div(1.0, self.add(self.mul(self.exp(self.mul(Vd, -0.062)), Y.mg_conc / 3.57), 1.0))
        ge = self.add(gA, self.mul(gN, B))
        gd = self.add(ge, P.g_L_d + P.g_ds)
        vdi = self.div(self.add(self.mul(ge, Y.E_exc), self.mul(self.add(Vs, V1), 0.5 * P.g_ds), Id, P.g_L_d * P.E_L), gd)
        Vd = self.add(vdi, self.mul(self.sub(Vd, vdi), self.exp(self.mul(gd, -DT))))
        up = self.op("And", self.op("Less", Vs, Y.spike_thresh), self.op("GreaterOrEqual", V1, Y.spike_thresh))
        return (V1, Vd, m, h, n, pM), self.op("Where", up, 1.0, 0.0)


def build(k: int) -> bytes:
    import onnx
    from onnx import TensorProto as T, helper as H
    g = G()
    ins = list(STATE) + ["Is", "Id", "gA", "gN"]
    st, spk = tuple(STATE), None
    for _ in range(k):
        st, s = g.step(st, "Is", "Id", "gA", "gN")
        spk = s if spk is None else g.add(spk, s)
    outs = [s + "_o" for s in STATE] + ["spk"]
    for src, o in zip((*st, spk), outs):
        g.nodes.append(H.make_node("Add", [src, g.const(0.0)], [o]))
    vi = lambda x: H.make_tensor_value_info(x, T.FLOAT, SHAPE)  # noqa: E731
    m = H.make_model(H.make_graph(g.nodes, "hh", [vi(x) for x in ins], [vi(x) for x in outs], g.inits),
                     opset_imports=[H.make_opsetid("", 17)])
    m.ir_version = 9
    onnx.checker.check_model(m)
    print(f"graph: {len(g.nodes)} ops for {k} steps")
    return m.SerializeToString()


def run_onnx(device: str, k: int):
    import onnxruntime as ort
    so = ort.SessionOptions()
    if device == "cpu":
        se = lambda: ort.InferenceSession(build(k), so, providers=["CPUExecutionProvider"])  # noqa: E731
    else:
        import onnxruntime_qnn as q
        ort.register_execution_provider_library("qnn", q.get_library_path())
        dev = [d for d in ort.get_ep_devices() if d.device.type == ort.OrtHardwareDeviceType.NPU and "QNN" in d.ep_name.upper()]
        if not dev:
            sys.exit(f"no QNN NPU device; have {[(d.ep_name, d.device.type) for d in ort.get_ep_devices()]}")
        so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        so.add_provider_for_devices(dev[:1], {
            "backend_path": q.get_qnn_htp_path(), "htp_performance_mode": "burst",
            "htp_graph_finalization_optimization_mode": "3", "enable_htp_fp16_precision": "1" if device == "npu16" else "0"})
        se = lambda: ort.InferenceSession(build(k), so)  # noqa: E731
    t0 = time.perf_counter()
    s = se()
    print(f"{device}: session ready in {time.perf_counter() - t0:.1f}s, providers {s.get_providers()}")
    st = [np.full(SHAPE, v, np.float32) for v in pyr_resting_state()]
    on, off = drives(True), drives(False)
    cnt, names, ts = np.zeros(SHAPE), list(STATE) + ["Is", "Id", "gA", "gN"], []
    total = 10000
    for i in range(0, total, k):
        t = time.perf_counter()
        o = s.run(None, dict(zip(names, st + (on if (i % 2500) < 1000 else off))))
        ts.append(time.perf_counter() - t)
        st, cnt = o[:6], cnt + o[6]
    return cnt.reshape(-1, 8), sum(ts), float(np.median(ts)) / k


def run_gpu():
    import mlx.core as mx
    from hh_cortex_lm.metal_hh import _COMMON_HEADER
    src = """
    const uint t = thread_position_in_grid.x;
    float Vs = init[0], Vd = init[1], m = init[2], h = init[3], n = init[4], pM = init[5];
    float c = 0.0f;
    const device float4* lut4 = (const device float4*)lut;
    for (int s = 0; s < 10000; s++) {
        int o = (s % 2500) < 1000 ? 0 : 4 * N;
        float V0 = Vs;
        pyr_step_tpl<MODE>(lut4, Vs, Vd, m, h, n, pM, drv[o + t], drv[o + N + t], drv[o + 2 * N + t], drv[o + 3 * N + t], 0.0f, 0.0f, 0.1f);
        if (V0 < SPK_TH && Vs >= SPK_TH) c += 1.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    cnt[t] = c;
    """
    from hh_cortex_lm.neurons import build_hh_lut
    lut = mx.array(build_hh_lut(DT))
    drv = mx.array(np.concatenate([a.reshape(-1) for on in (True, False) for a in drives(on)]))
    init = mx.array(np.array(pyr_resting_state(), dtype=np.float32))
    for mode, nm in ((4, "same step (full_rl_direct)"), (1, "production step (full_mid_lut)")):
        ker = mx.fast.metal_kernel(name="hh_uncoupled", input_names=["lut", "init", "drv"], output_names=["cnt"], source=src, header=_COMMON_HEADER)
        ts = []
        for _ in range(4):
            t0 = time.perf_counter()
            o = ker(inputs=[lut, init, drv], grid=(N, 1, 1), threadgroup=(128, 1, 1), template=[("MODE", mode), ("N", N)],
                    output_shapes=[(N,)], output_dtypes=[mx.float32])[0]
            c = np.array(o)
            ts.append(time.perf_counter() - t0)
        w = float(np.median(ts[1:]))
        yield nm, c.reshape(-1, 8), w


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", choices=("npu16", "npu32", "cpu", "gpu"), required=True)
    ap.add_argument("--k", type=int, default=10, help="steps unrolled per NPU/CPU call")
    a = ap.parse_args()
    if a.device == "gpu":
        for nm, c, w in run_gpu():
            print(f"gpu {nm}: counts {c[0].astype(int).tolist()} uniform {bool((c == c[0]).all())} | {w:.3f}s for 1000 ms = {N * 1e4 / w / 1e6:.0f} M neuron-steps/s")
    else:
        c, w, per = run_onnx(a.device, a.k)
        print(f"{a.device} k={a.k}: counts {c[0].astype(int).tolist()} uniform {bool((c == c[0]).all())} | {w:.3f}s for 1000 ms = {N * 1e4 / w / 1e6:.0f} M neuron-steps/s ({per * 1e6:.0f} us/step)")
