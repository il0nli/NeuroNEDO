"""Minimal ctypes binding to the OpenCL ICD loader (no third-party packages)."""

import ctypes as C
import os
import sys

_vp, _sz, _u32, _u64, _i32 = C.c_void_p, C.c_size_t, C.c_uint32, C.c_uint64, C.c_int32
_PI32, _PSZ, _PVP = C.POINTER(_i32), C.POINTER(_sz), C.POINTER(_vp)

_lib = C.WinDLL("OpenCL.dll") if sys.platform == "win32" else C.CDLL("libOpenCL.so.1")


def _fn(name, res, *args):
    f = getattr(_lib, name)
    f.restype, f.argtypes = res, list(args)
    return f


_GetPlatformIDs = _fn("clGetPlatformIDs", _i32, _u32, _PVP, C.POINTER(_u32))
_GetPlatformInfo = _fn("clGetPlatformInfo", _i32, _vp, _u32, _sz, _vp, _PSZ)
_GetDeviceIDs = _fn("clGetDeviceIDs", _i32, _vp, _u64, _u32, _PVP, C.POINTER(_u32))
_GetDeviceInfo = _fn("clGetDeviceInfo", _i32, _vp, _u32, _sz, _vp, _PSZ)
_CreateContext = _fn("clCreateContext", _vp, _vp, _u32, _PVP, _vp, _vp, _PI32)
_CreateQueue = _fn("clCreateCommandQueue", _vp, _vp, _vp, _u64, _PI32)
_CreateProgram = _fn("clCreateProgramWithSource", _vp, _vp, _u32, C.POINTER(C.c_char_p), _PSZ, _PI32)
_BuildProgram = _fn("clBuildProgram", _i32, _vp, _u32, _PVP, C.c_char_p, _vp, _vp)
_BuildInfo = _fn("clGetProgramBuildInfo", _i32, _vp, _vp, _u32, _sz, _vp, _PSZ)
_CreateKernel = _fn("clCreateKernel", _vp, _vp, C.c_char_p, _PI32)
_WGInfo = _fn("clGetKernelWorkGroupInfo", _i32, _vp, _vp, _u32, _sz, _vp, _PSZ)
_SetArg = _fn("clSetKernelArg", _i32, _vp, _u32, _sz, _vp)
_CreateBuffer = _fn("clCreateBuffer", _vp, _vp, _u64, _sz, _vp, _PI32)
_Release = _fn("clReleaseMemObject", _i32, _vp)
_NDRange = _fn("clEnqueueNDRangeKernel", _i32, _vp, _vp, _u32, _PSZ, _PSZ, _PSZ, _u32, _vp, _PVP)
_Read = _fn("clEnqueueReadBuffer", _i32, _vp, _vp, _u32, _sz, _sz, _vp, _u32, _vp, _vp)
_Fill = _fn("clEnqueueFillBuffer", _i32, _vp, _vp, _vp, _sz, _sz, _sz, _u32, _vp, _vp)
_Copy = _fn("clEnqueueCopyBuffer", _i32, _vp, _vp, _vp, _sz, _sz, _sz, _u32, _vp, _vp)
_Flush = _fn("clFlush", _i32, _vp)
_Finish = _fn("clFinish", _i32, _vp)
_ProfInfo = _fn("clGetEventProfilingInfo", _i32, _vp, _u32, _sz, _vp, _PSZ)
_ReleaseEvent = _fn("clReleaseEvent", _i32, _vp)


def check(err, what):
    code = err.value if hasattr(err, "value") else err
    if code != 0:
        raise RuntimeError(f"OpenCL error {code} in {what}")


def _str(f, h, key):
    n = _sz()
    f(h, key, 0, None, C.byref(n))
    b = C.create_string_buffer(max(1, n.value))
    f(h, key, n.value, b, None)
    return b.value.decode(errors="replace").strip()


class Runtime:
    """One context + one in-order queue on the first native GPU (OpenCLOn12 only as a last resort)."""

    dialect = "opencl"
    default_opts = "-cl-std=CL1.2"

    def __init__(self):
        n = _u32()
        check(_GetPlatformIDs(0, None, C.byref(n)), "clGetPlatformIDs")
        plats = (_vp * n.value)()
        _GetPlatformIDs(n.value, plats, None)
        found = []
        for p in plats:
            m = _u32()
            if _GetDeviceIDs(p, 4, 0, None, C.byref(m)) != 0 or not m.value:  # CL_DEVICE_TYPE_GPU
                continue
            devs = (_vp * m.value)()
            _GetDeviceIDs(p, 4, m.value, devs, None)
            pn = _str(_GetPlatformInfo, p, 0x0902)
            found += [("OpenCLOn12" in pn, pn, d) for d in devs]
        if not found:
            raise RuntimeError("No OpenCL GPU device found")
        found.sort(key=lambda t: t[0])
        _, self.platform, self.dev = found[0]
        self.name = _str(_GetDeviceInfo, self.dev, 0x102B)
        self.driver = _str(_GetDeviceInfo, self.dev, 0x102D)
        e = _i32()
        self.ctx = _CreateContext(None, 1, C.byref(_vp(self.dev)), None, None, C.byref(e))
        check(e, "clCreateContext")
        self.profile = bool(os.environ.get("MLXCL_PROFILE"))
        self.q = _CreateQueue(self.ctx, self.dev, 2 if self.profile else 0, C.byref(e))
        check(e, "clCreateCommandQueue")
        self.events = []

    def build(self, src: str, name: str, opts: str):
        e = _i32()
        b = src.encode()
        prog = _CreateProgram(self.ctx, 1, C.byref(C.c_char_p(b)), C.byref(_sz(len(b))), C.byref(e))
        check(e, "clCreateProgramWithSource")
        if _BuildProgram(prog, 1, C.byref(_vp(self.dev)), opts.encode(), None, None) != 0:
            n = _sz()
            _BuildInfo(prog, self.dev, 0x1183, 0, None, C.byref(n))
            log = C.create_string_buffer(max(1, n.value))
            _BuildInfo(prog, self.dev, 0x1183, n.value, log, None)
            raise RuntimeError(f"OpenCL build of {name} failed:\n{log.value.decode(errors='replace')}")
        k = _CreateKernel(prog, name.encode(), C.byref(e))
        check(e, f"clCreateKernel({name})")
        return k

    def max_wg(self, k) -> int:
        v = _sz()
        check(_WGInfo(k, self.dev, 0x11B0, C.sizeof(v), C.byref(v), None), "clGetKernelWorkGroupInfo")
        return v.value

    def buffer(self, nbytes: int, host_ptr=None):
        e = _i32()
        m = _CreateBuffer(self.ctx, 1 | (32 if host_ptr else 0), max(4, nbytes), host_ptr, C.byref(e))
        check(e, f"clCreateBuffer({nbytes})")
        return m

    def zero(self, m, nbytes: int):
        check(_Fill(self.q, m, C.byref(_u32(0)), 4, 0, nbytes, 0, None, None), "clEnqueueFillBuffer")

    def copy(self, src, dst, dst_off: int, nbytes: int):
        check(_Copy(self.q, src, dst, 0, dst_off, nbytes, 0, None, None), "clEnqueueCopyBuffer")

    def release(self, m):
        _Release(m)

    def read(self, m, nbytes: int, ptr):
        check(_Read(self.q, m, 1, 0, nbytes, ptr, 0, None, None), "clEnqueueReadBuffer")

    def run(self, k, name, mems, gsz, lsz):
        for i, m in enumerate(mems):
            check(_SetArg(k, i, C.sizeof(_vp), C.byref(_vp(m))), f"clSetKernelArg({name}, {i})")
        ev = _vp()
        check(
            _NDRange(self.q, k, 1, None, C.byref(_sz(gsz)), C.byref(_sz(lsz)), 0, None, C.byref(ev) if self.profile else None),
            f"clEnqueueNDRangeKernel({name}, {gsz}, {lsz})",
        )
        if self.profile:
            self.events.append((name, ev.value))
        _Flush(self.q)

    def finish(self):
        check(_Finish(self.q), "clFinish")

    def drain_profile(self):
        """[(kernel_name, seconds)] since the last call (needs MLXCL_PROFILE=1)."""
        self.finish()
        out = []
        for name, ev in self.events:
            a, b = _u64(), _u64()
            _ProfInfo(ev, 0x1282, 8, C.byref(a), None)
            _ProfInfo(ev, 0x1283, 8, C.byref(b), None)
            _ReleaseEvent(ev)
            out.append((name, (b.value - a.value) * 1e-9))
        self.events.clear()
        return out
