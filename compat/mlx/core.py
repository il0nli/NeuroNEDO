"""The `mlx.core` names this repo uses, backed by NumPy (host) and OpenCL or CUDA (kernels)."""

import os
import types

import numpy as np

from ._translate import translate

float32, int32, uint32 = np.float32, np.int32, np.uint32
_rt = None


def runtime():
    """The GPU backend: CUDA when an NVIDIA GPU and NVRTC are present, else OpenCL. MLXCL_BACKEND=cuda|opencl forces one."""
    global _rt
    if _rt is None:
        want = os.environ.get("MLXCL_BACKEND", "auto")
        if want not in ("auto", "cuda", "opencl"):
            raise ValueError(f"MLXCL_BACKEND={want!r}: use auto, cuda or opencl")
        if want != "opencl":
            try:
                from ._cuda import Runtime
                _rt = Runtime()
            except (OSError, RuntimeError):
                if want == "cuda":
                    raise
        if _rt is None:
            from ._cl import Runtime
            _rt = Runtime()
    return _rt


class _Buf:
    """Owns one cl_mem."""

    def __init__(self, mem):
        self.mem = mem

    def __del__(self):
        try:
            runtime().release(self.mem)
        except Exception:
            pass  # interpreter shutdown


class array:
    """Immutable array living on the host, the device, or both (copied lazily)."""

    def __init__(self, data=None, dtype=None, *, _buf=None, _shape=None, _dtype=None):
        if _buf is not None:
            self._np, self._buf, self.shape, self.dtype = None, _buf, tuple(_shape), np.dtype(_dtype)
            return
        a = np.array(data, dtype=dtype)  # always a private copy, as in MLX
        if a.dtype == np.float64:
            a = a.astype(np.float32)
        elif dtype is None and a.dtype == np.int64 and not isinstance(data, np.ndarray):
            a = a.astype(np.int32)
        self._np, self._buf, self.shape, self.dtype = np.ascontiguousarray(a).reshape(a.shape), None, a.shape, a.dtype

    size = property(lambda s: int(np.prod(s.shape, dtype=np.int64)))
    ndim = property(lambda s: len(s.shape))
    nbytes = property(lambda s: s.size * s.dtype.itemsize)

    def _host(self):
        if self._np is None:
            out = np.empty(self.shape, dtype=self.dtype)
            runtime().read(self._buf.mem, self.nbytes, out.ctypes.data)
            self._np = out
        return self._np

    def _device(self):
        if self._buf is None:
            self._buf = _Buf(runtime().buffer(self.nbytes, self._np.ctypes.data))
        return self._buf

    def __array__(self, dtype=None, copy=None):
        return np.array(self._host(), dtype=dtype)

    def reshape(self, *shape):
        shape = shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape
        r = array.__new__(array)
        n = self.size
        known = int(np.prod([s for s in shape if s != -1], dtype=np.int64))
        r.shape = tuple(n // known if s == -1 else int(s) for s in shape)
        assert int(np.prod(r.shape, dtype=np.int64)) == n, (self.shape, shape)
        r.dtype, r._buf = self.dtype, self._buf
        r._np = None if self._np is None else self._np.reshape(r.shape)
        return r

    def __mul__(self, o):
        return array(self._host() * (o._host() if isinstance(o, array) else o))

    def __getitem__(self, i):
        return array(self._host()[i])

    def item(self):
        return self._host().item()

    def __len__(self):
        return self.shape[0]


def zeros(shape, dtype=np.float32):
    return array(np.zeros(shape, dtype=dtype))


def ones(shape, dtype=np.float32):
    return array(np.ones(shape, dtype=dtype))


def full(shape, v, dtype=np.float32):
    return array(np.full(shape, v, dtype=dtype))


def eval(*_arrays):  # noqa: A001 - mirrors mlx.core.eval
    if _rt is not None:
        _rt.finish()


# Windows resets a GPU whose dispatch runs for ~2 s, so long word loops are cut into several dispatches at word
# boundaries, where these kernels save and reload their complete state.
# name -> (words per dispatch, per-word inputs, {state output: state input})
_W32 = int(os.environ.get("MLXCL_WORDS", 32))  # lowered only to test that splitting changes nothing
_SPLIT = {
    "hh13_ltm_seg_apical_v1": (
        4,
        ("targets", "bin_act_cnt", "bin_act_ch", "bin_act_br", "bin_act_val", "bin_di_drv",
         "w_elig_cnt", "w_elig_ch", "w_elig_br", "w_elig_val", "w_elig_eta", "w_elig_mat"),
        {"st_out": "st_in", "W_out": "W_in", "p9_out": "p9_in"},
    ),
    "hh_fused_hier_atl96_v1": (
        _W32,
        ("words", "pw1", "pw2", "word_gain", "ant_cnt", "ant_ch", "ant_val", "c_cur", "c_p1", "c_p2"),
        {"st_out": "st_in", "W_sens_out": "W_sens_in", "p_sens_out": "p_sens_in",
         "W_c2c_out": "W_c2c_in", "W_wm2c_out": "W_wm2c_in", "W_w2c_out": "W_w2c_in"},
    ),
    "hh_l4_morphogen_spine_v1": (_W32, ("prev1_ids", "prev2_ids", "prev3_ids", "c_p1", "c_p2", "c_p3"), {"st_out": "st_in"}),
    "hh_morphogen_sheet_v2": (_W32, ("words", "word_gain", "codes"), {"sto": "st"}),
    "hh_hipp_ca3_ca1_v1": (
        2 * _W32, ("words", "pw1", "pw2", "ca3_sem_drv", "eat_gains", "c_cur", "c_p1", "c_p2"), {"st_out": "st_in", "W_out": "W_in"},
    ),
}


class _Kernel:
    def __init__(self, name, input_names, output_names, source, header=""):
        self.name, self.input_names, self.output_names = name, list(input_names), list(output_names)
        self.source, self.header = source, header
        self._built = {}

    def cl_source(self, in_types, out_types, template, wg=0, dialect=None):
        return translate(
            self.name, self.header, self.source,
            list(zip(self.input_names, in_types)), list(zip(self.output_names, out_types)),
            template, exp_fn=os.environ.get("MLXCL_EXP", "exp"), wg=wg, dialect=dialect or runtime().dialect,
        )

    def __call__(self, *, inputs, output_shapes, output_dtypes, **kw):
        spec = _SPLIT.get(self.name)
        if spec is None or os.environ.get("MLXCL_SPLIT") == "0":
            return self._dispatch(inputs=inputs, output_shapes=output_shapes, output_dtypes=output_dtypes, **kw)
        step, per_word, state = spec
        ins = dict(zip(self.input_names, inputs))
        iprm = ins["iprm"]._host()
        W = int(iprm[0])
        if W <= step:
            return self._dispatch(inputs=inputs, output_shapes=output_shapes, output_dtypes=output_dtypes, **kw)
        rt = runtime()
        # Inputs that are unused in a mode (e.g. eligibility lists at eval) arrive as (1,) dummies: pass them through.
        # Names a kernel version does not take are skipped (the hub's code arrays exist only from Exp 49 on).
        rows = {n: ins[n]._host().reshape(W, -1) for n in per_word if n in ins and ins[n].size % W == 0}
        full = {}
        for n, s, d in zip(self.output_names, output_shapes, output_dtypes):
            if n not in state:
                nb = int(np.prod(s, dtype=np.int64)) * np.dtype(d).itemsize
                assert nb % W == 0, (self.name, n, s)
                full[n] = array(_buf=_Buf(rt.buffer(nb)), _shape=s, _dtype=d)
        # State alternates between two generations of buffers. The queue is in-order, so a buffer can be rewritten once
        # the dispatch that reads it has been enqueued; allocating per dispatch would exhaust memory (L5 weights: 149 MB).
        spare, prev = {}, {}
        for lo in range(0, W, step):
            nw = min(step, W - lo)
            ip = iprm.copy()
            ip[0] = nw
            ins["iprm"] = array(ip)
            for n, r in rows.items():
                ins[n] = array(r[lo:lo + nw].reshape(-1))
            shapes = [s if n in state else (int(np.prod(s, dtype=np.int64)) // W * nw,) for n, s in zip(self.output_names, output_shapes)]
            outs = dict(zip(self.output_names, self._dispatch(
                inputs=[ins[n] for n in self.input_names], output_shapes=shapes, output_dtypes=output_dtypes, reuse=spare, **kw)))
            spare, prev = prev, {n: outs[n]._buf for n in state}
            for o, i in state.items():
                if outs[o].size == ins[i].size:  # read-only weights come back as a (1,) dummy when not learning
                    ins[i] = outs[o]
            for n, f in full.items():
                rt.copy(outs[n]._buf.mem, f._buf.mem, f.nbytes // W * lo, outs[n].nbytes)
        return [full[n] if n in full else outs[n] for n in self.output_names]

    def _dispatch(self, *, inputs, grid, threadgroup, output_shapes, output_dtypes, template=(), reuse=None):
        rt = runtime()
        in_t = tuple(a.dtype.name for a in inputs)
        out_t = tuple(np.dtype(d).name for d in output_dtypes)
        lsz, gsz = int(threadgroup[0]), int(grid[0])
        key = (in_t, out_t, tuple((k, int(v)) for k, v in template), lsz)
        assert tuple(grid[1:]) == (1, 1) and gsz % lsz == 0
        k = self._built.get(key)
        if k is None:
            k = rt.build(self.cl_source(in_t, out_t, template, lsz), self.name, os.environ.get("MLXCL_OPTS", rt.default_opts))
            if rt.max_wg(k) < lsz:
                raise RuntimeError(f"{self.name}: needs a work-group of {lsz}, device allows {rt.max_wg(k)}")
            self._built[key] = k
        outs = []
        for n, s, d in zip(self.output_names, output_shapes, output_dtypes):
            s = (s,) if isinstance(s, int) else s
            nb = int(np.prod(s, dtype=np.int64)) * np.dtype(d).itemsize
            buf = (reuse or {}).get(n) or _Buf(rt.buffer(nb))
            o = array(_buf=buf, _shape=s, _dtype=d)
            rt.zero(o._buf.mem, max(4, nb))
            outs.append(o)
        rt.run(k, self.name, [a._device().mem for a in inputs] + [o._buf.mem for o in outs], gsz, lsz)
        return outs


fast = types.SimpleNamespace(metal_kernel=_Kernel)
