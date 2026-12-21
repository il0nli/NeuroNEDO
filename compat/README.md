# Running on Windows ARM64 (Snapdragon X2 / Adreno)

`compat/mlx` stands in for the ten or so `mlx.core` names this repo uses. Kernels are still the Metal strings in
`src/hh_cortex_lm`; `_translate.py` rewrites them to OpenCL C when they are first called, and `_cl.py` runs them through
the GPU driver's own OpenCL. The kernels stay the single source, and Macs keep using real MLX.

```powershell
uv venv --python 3.12 .venv          # must be ARM64 Python
uv pip install --python .venv numpy scipy
# put TinyStories-valid.txt in data/tinystories/
.venv\Scripts\python.exe compat/run.py benchmarks/bench_port_parity.py --part p2
.venv\Scripts\python.exe compat/run.py experiments/exp24_lateral_segregated_cortex.py --scale 16k
```

- **Dispatch splitting.** Windows resets a GPU that is busy for about 2 s, so the five long Exp 24 kernels are cut at
  word boundaries (`_SPLIT` in `core.py`). Split and unsplit runs gave bit-identical state. Kernels used only by
  earlier experiments are not split; add them to `_SPLIT` before running those with large chunks.
- **Private arrays.** Shared arrays that only their own thread touches are moved to private memory (same output, faster).
- **Switches.** `MLXCL_PROFILE=1` records GPU time per kernel, `MLXCL_SPLIT=0` disables splitting, `MLXCL_DEMOTE=0`
  disables the private-array rewrite, `MLXCL_EXP=native_exp` uses the driver's approximate `exp`.
- **Do not** pass `-cl-fast-relaxed-math`: it moves the coupled network further from the RK4 reference.
- **NPU.** Tested and not used: about 20x slower than the Adreno GPU on the same neuron step, with wrong spike counts.
  See `benchmarks/bench_npu_step.py` and the results in `docs/BENCHMARKS.md`.

# Running on an NVIDIA GPU (CUDA)

**Never yet run on an NVIDIA GPU.** All 23 kernels compile to CUDA PTX (`benchmarks/check_cuda_compile.py`), but the
results and the runtime in `_cuda.py` are untested. The same kernel strings are translated to CUDA C++ and compiled by NVRTC.

```bash
pip install numpy scipy nvidia-cuda-nvrtc-cu12     # plus an NVIDIA driver; the full CUDA toolkit is not needed
MLXCL_BACKEND=cuda python compat/run.py benchmarks/bench_port_parity.py --part p1     # then p2 and p34
```

Pass P1, P2 and P4 before trusting any experiment on it. `MLXCL_BACKEND` is `auto` by default: CUDA if a GPU and NVRTC
are found, otherwise OpenCL. `cuda` or `opencl` forces one.
