"""Compile every kernel's CUDA translation to PTX with NVRTC. Needs no GPU, so it checks syntax, not behaviour.

    pip install numpy nvidia-cuda-nvrtc-cu12      (x64 Python; on Windows ARM64 it runs under emulation)
    python benchmarks/check_cuda_compile.py
"""

import importlib
import os
import pkgutil
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [os.path.join(ROOT, "compat"), os.path.join(ROOT, "src"), ROOT, os.path.join(ROOT, "benchmarks")]

import hh_cortex_lm  # noqa: E402
from bench_port_parity import INT_INPUTS, INT_OUTPUTS, TEMPLATES  # noqa: E402
from mlx._cuda import compile_ptx, load_nvrtc  # noqa: E402

rtc, seen, bad = load_nvrtc(), set(), 0
for m in pkgutil.iter_modules(hh_cortex_lm.__path__):
    for attr, k in vars(importlib.import_module("hh_cortex_lm." + m.name)).items():
        if type(k).__name__ != "_Kernel" or id(k) in seen:
            continue
        seen.add(id(k))
        src = k.cl_source(["int32" if n in INT_INPUTS else "float32" for n in k.input_names],
                          ["int32" if n in INT_OUTPUTS else "float32" for n in k.output_names],
                          list(TEMPLATES[attr].items()), dialect="cuda")
        try:
            compile_ptx(rtc, src, k.name, ["--std=c++17", "--gpu-architecture=compute_75"])
        except RuntimeError as e:
            bad += 1
            print(f"FAIL {attr}: {str(e)[:1200]}")
print(f"{len(seen) - bad}/{len(seen)} kernels compile to PTX")
sys.exit(bad > 0)
