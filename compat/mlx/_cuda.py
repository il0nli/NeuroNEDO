"""Minimal ctypes binding to the CUDA driver and NVRTC, with the same interface as _cl.Runtime.

Needs an NVIDIA driver plus NVRTC, either from a CUDA toolkit or `pip install nvidia-cuda-nvrtc-cu12`.
"""

import ctypes as C
import glob
import os
import sys

_p, _sz, _i, _u, _u64 = C.c_void_p, C.c_size_t, C.c_int, C.c_uint, C.c_uint64
_WIN = sys.platform == "win32"


def _check(code, what):
    if code != 0:
        raise RuntimeError(f"CUDA error {code} in {what}")


def load_nvrtc():
    pats = [os.environ["NVRTC_PATH"]] if os.environ.get("NVRTC_PATH") else []
    for d in sys.path:
        pats += [os.path.join(d, "nvidia", "cuda_nvrtc", *t) for t in (("bin", "nvrtc64_*_0.dll"), ("lib*", "libnvrtc.so*"))]
    if os.environ.get("CUDA_PATH"):
        pats += [os.path.join(os.environ["CUDA_PATH"], *t) for t in (("bin", "nvrtc64_*_0.dll"), ("lib64", "libnvrtc.so*"))]
    found = [f for p in pats for f in sorted(glob.glob(p), reverse=True)]
    for f in found + ([] if _WIN else ["libnvrtc.so", "libnvrtc.so.13", "libnvrtc.so.12"]):
        try:
            if _WIN:  # NVRTC loads this helper by bare name, which only works if it is already in the process
                for b in glob.glob(os.path.join(os.path.dirname(f), "nvrtc-builtins*.dll")):
                    C.CDLL(b)
            return C.CDLL(f)
        except OSError:
            continue
    raise RuntimeError("NVRTC not found: install a CUDA toolkit or `pip install nvidia-cuda-nvrtc-cu12`")


def compile_ptx(rtc, src: str, name: str, opts: list[str]) -> bytes:
    """Compile CUDA C++ to PTX. Needs no GPU, so it also serves as a syntax check on any x64 machine."""
    prog = _p()
    _check(rtc.nvrtcCreateProgram(C.byref(prog), src.encode(), name.encode(), 0, None, None), "nvrtcCreateProgram")
    arr = (C.c_char_p * len(opts))(*[o.encode() for o in opts])
    err = rtc.nvrtcCompileProgram(prog, len(opts), arr)
    n = _sz()
    if err != 0:
        rtc.nvrtcGetProgramLogSize(prog, C.byref(n))
        log = C.create_string_buffer(max(1, n.value))
        rtc.nvrtcGetProgramLog(prog, log)
        raise RuntimeError(f"CUDA build of {name} failed:\n{log.value.decode(errors='replace')}")
    _check(rtc.nvrtcGetPTXSize(prog, C.byref(n)), "nvrtcGetPTXSize")
    ptx = C.create_string_buffer(n.value)
    _check(rtc.nvrtcGetPTX(prog, ptx), "nvrtcGetPTX")
    rtc.nvrtcDestroyProgram(C.byref(prog))
    return ptx.raw


class Runtime:
    """One context + one stream on GPU 0 (choose another with CUDA_VISIBLE_DEVICES)."""

    dialect = "cuda"
    default_opts = "--std=c++17"
    _FREE_LIMIT = 512 << 20

    def __init__(self):
        self.cu = cu = C.WinDLL("nvcuda.dll") if _WIN else C.CDLL("libcuda.so.1")
        cu.cuMemAlloc_v2.argtypes = [_p, _sz]
        cu.cuMemFree_v2.argtypes = [_u64]
        cu.cuMemcpyHtoD_v2.argtypes = [_u64, _p, _sz]
        cu.cuMemcpyDtoH_v2.argtypes = [_p, _u64, _sz]
        cu.cuMemcpyDtoDAsync_v2.argtypes = [_u64, _u64, _sz, _p]
        cu.cuMemsetD32Async.argtypes = [_u64, _u, _sz, _p]
        cu.cuStreamSynchronize.argtypes = [_p]
        cu.cuLaunchKernel.argtypes = [_p] + [_u] * 7 + [_p] * 3
        cu.cuFuncGetAttribute.argtypes = [_p, _i, _p]
        cu.cuEventRecord.argtypes = [_p, _p]
        cu.cuEventElapsedTime.argtypes = [_p, _p, _p]
        cu.cuEventDestroy_v2.argtypes = [_p]
        _check(cu.cuInit(0), "cuInit")
        n, dev, major, minor, drv = _i(), _i(), _i(), _i(), _i()
        _check(cu.cuDeviceGetCount(C.byref(n)), "cuDeviceGetCount")
        if n.value == 0:
            raise RuntimeError("No CUDA GPU found")
        _check(cu.cuDeviceGet(C.byref(dev), 0), "cuDeviceGet")
        nm = C.create_string_buffer(256)
        cu.cuDeviceGetName(nm, 256, dev)
        cu.cuDeviceGetAttribute(C.byref(major), 75, dev)
        cu.cuDeviceGetAttribute(C.byref(minor), 76, dev)
        cu.cuDriverGetVersion(C.byref(drv))
        self.platform, self.name, self.driver = "NVIDIA CUDA", nm.value.decode(), f"CUDA {drv.value}"
        self.arch = f"compute_{major.value}{minor.value}"
        self.rtc = load_nvrtc()
        self.ctx, self.stream = _p(), _p()
        _check(cu.cuCtxCreate_v2(C.byref(self.ctx), 0, dev), "cuCtxCreate")
        _check(cu.cuStreamCreate(C.byref(self.stream), 0), "cuStreamCreate")
        self.profile = bool(os.environ.get("MLXCL_PROFILE"))
        self.events, self._sizes, self._dead, self._dead_bytes = [], {}, [], 0

    def build(self, src: str, name: str, opts: str):
        ptx = compile_ptx(self.rtc, src, name, opts.split() + [f"--gpu-architecture={self.arch}"])
        mod, fn = _p(), _p()
        _check(self.cu.cuModuleLoadData(C.byref(mod), ptx), f"cuModuleLoadData({name})")
        _check(self.cu.cuModuleGetFunction(C.byref(fn), mod, name.encode()), f"cuModuleGetFunction({name})")
        return fn

    def max_wg(self, k) -> int:
        v = _i()
        _check(self.cu.cuFuncGetAttribute(k, 0, C.byref(v)), "cuFuncGetAttribute")
        return v.value

    def buffer(self, nbytes: int, host_ptr=None):
        m, nbytes = _u64(), max(4, nbytes)
        if self.cu.cuMemAlloc_v2(C.byref(m), nbytes) != 0:
            self.finish()  # give back buffers whose release is still deferred, then retry once
            _check(self.cu.cuMemAlloc_v2(C.byref(m), nbytes), f"cuMemAlloc({nbytes})")
        self._sizes[m.value] = nbytes
        if host_ptr:
            _check(self.cu.cuMemcpyHtoD_v2(m.value, host_ptr, nbytes), "cuMemcpyHtoD")
        return m.value

    def zero(self, m, nbytes: int):
        _check(self.cu.cuMemsetD32Async(m, 0, nbytes // 4, self.stream), "cuMemsetD32Async")

    def copy(self, src, dst, dst_off: int, nbytes: int):
        _check(self.cu.cuMemcpyDtoDAsync_v2(dst + dst_off, src, nbytes, self.stream), "cuMemcpyDtoDAsync")

    def release(self, m):
        """Queued kernels may still use `m`, so free it only once the stream has drained."""
        self._dead.append(m)
        self._dead_bytes += self._sizes.pop(m, 0)
        if self._dead_bytes > self._FREE_LIMIT:
            self.finish()

    def read(self, m, nbytes: int, ptr):
        self.finish()
        _check(self.cu.cuMemcpyDtoH_v2(ptr, m, nbytes), "cuMemcpyDtoH")

    def _mark(self):
        e = _p()
        _check(self.cu.cuEventCreate(C.byref(e), 0), "cuEventCreate")
        _check(self.cu.cuEventRecord(e, self.stream), "cuEventRecord")
        return e

    def run(self, k, name, mems, gsz, lsz):
        vals = [_u64(m) for m in mems]
        args = (_p * len(vals))(*[C.cast(C.pointer(v), _p) for v in vals])
        t0 = self._mark() if self.profile else None
        _check(self.cu.cuLaunchKernel(k, gsz // lsz, 1, 1, lsz, 1, 1, 0, self.stream, args, None),
               f"cuLaunchKernel({name}, {gsz}, {lsz})")
        if self.profile:
            self.events.append((name, t0, self._mark()))

    def finish(self):
        _check(self.cu.cuStreamSynchronize(self.stream), "cuStreamSynchronize")
        dead, self._dead, self._dead_bytes = self._dead, [], 0
        for m in dead:
            self.cu.cuMemFree_v2(m)

    def drain_profile(self):
        self.finish()
        out = []
        for name, a, b in self.events:
            ms = C.c_float()
            _check(self.cu.cuEventElapsedTime(C.byref(ms), a, b), "cuEventElapsedTime")
            out.append((name, ms.value * 1e-3))
            self.cu.cuEventDestroy_v2(a)
            self.cu.cuEventDestroy_v2(b)
        self.events.clear()
        return out
