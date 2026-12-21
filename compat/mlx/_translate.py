"""Translate the Metal Shading Language subset used by this repo into OpenCL C 1.2 or CUDA C++.

Only the dialect that appears in src/hh_cortex_lm is handled: address-space keywords, `thread T &x`
reference parameters, `template <int M>` helpers, relaxed atomics and threadgroup barriers.
Arithmetic expressions are passed through untouched, so the Metal strings stay the single source of truth.
"""

import os
import re

_CTYPES = {"float32": "float", "int32": "int", "uint32": "uint", "bool": "uchar"}

PRELUDE = """
#pragma OPENCL EXTENSION cl_khr_global_int32_base_atomics : enable
#pragma OPENCL EXTENSION cl_khr_local_int32_base_atomics : enable
#define atomic_int  volatile int
#define atomic_uint volatile uint
#define memory_order_relaxed 0
#define atomic_load_explicit(p, o)         (*(p))
#define atomic_store_explicit(p, v, o)     (*(p) = (v))
#define atomic_fetch_add_explicit(p, v, o) atomic_add((p), (v))
#define atomic_fetch_or_explicit(p, v, o)  atomic_or((p), (v))
#define atomic_exchange_explicit(p, v, o)  atomic_xchg((p), (v))
inline int mt_ctz(uint x) __attribute__((overloadable));
static inline int mt_ctz_impl(uint x) { return x ? 31 - (int)clz(x & (0u - x)) : 32; }
#define ctz(x) mt_ctz_impl(x)
""".replace("inline int mt_ctz(uint x) __attribute__((overloadable));\n", "")


def strip_comments(s: str) -> str:
    return re.sub(r"//[^\n]*", "", re.sub(r"/\*.*?\*/", " ", s, flags=re.S))


def _match(s: str, i: int, op: str, cl: str) -> int:
    """Index just past the bracket that closes s[i]."""
    depth = 0
    for j in range(i, len(s)):
        depth += (s[j] == op) - (s[j] == cl)
        if depth == 0:
            return j + 1
    raise ValueError("unbalanced " + op)


def _demote_private(src: str) -> str:
    """Turn `threadgroup T X[A][B]` into private `T X[A]` when every access is `X[..][tid]`.

    Such an array is never shared between threads, so this only changes where it is stored.
    """
    for m in list(re.finditer(r"\bthreadgroup\s+(float|int)\s+(\w+)\s*(\[[^\]]+\])\s*\[[^\]]+\]\s*;", src)):
        ty, name, dim = m.groups()
        rest = src.replace(m.group(0), "")
        own = re.findall(rf"\b{name}\[[^\[\]]+\]\[tid\]", rest)
        if own and len(own) == len(re.findall(rf"\b{name}\b", rest)):
            src = src.replace(m.group(0), f"{ty} {name}{dim};")
            src = re.sub(rf"\b({name}\[[^\[\]]+\])\[tid\]", r"\1", src)
    return src


def _tokens(s: str, exp_fn: str) -> str:
    s = re.sub(r"\bmetal::fast::exp\b", exp_fn, s)
    s = re.sub(r"\bmetal::", "", s)
    s = re.sub(r"\bas_type<\s*(\w+)\s*>", r"as_\1", s)
    s = re.sub(r"\bmem_flags::mem_threadgroup\b", "CLK_LOCAL_MEM_FENCE", s)
    s = re.sub(r"\bmem_flags::mem_device\b", "CLK_GLOBAL_MEM_FENCE", s)
    s = re.sub(r"\bthreadgroup_barrier\b", "barrier", s)
    s = re.sub(r"\bconstexpr\b", "const", s)
    s = re.sub(r"\bthreadgroup\b", "__local", s)
    s = re.sub(r"\bdevice\b", "__global", s)
    return re.sub(r"\bthread\s+", "", s)


_FN = re.compile(r"(template\s*<\s*int\s+(\w+)\s*>\s*)?\binline\s+(\w+)\s+(\w+)\s*\(")


def _header(h: str, insts: dict) -> str:
    """Rewrite helper functions; `insts` maps template function name -> set of integer arguments."""
    out, pos = [], 0
    for mt in iter(lambda: _FN.search(h, pos), None):
        out.append(h[pos:mt.start()])
        tparam, ret, name = mt.group(2), mt.group(3), mt.group(4)
        p1 = _match(h, mt.end() - 1, "(", ")")
        b0 = h.index("{", p1)
        b1 = _match(h, b0, "{", "}")
        params = [" ".join(p.split()) for p in h[mt.end():p1 - 1].split(",")]
        body = h[b0:b1]
        pnames, refs = [], []
        for k, p in enumerate(params):
            pn = re.search(r"(\w+)\s*(\[[^\]]*\])?$", p).group(1)
            pnames.append(pn)
            if "&" in p:
                refs.append(pn)
                params[k] = p.replace("&", "*")
                body = re.sub(rf"(?<![\w.]){pn}\b", f"(*{pn})", body)
        for m in sorted(insts.get(name, ())) if tparam else [None]:
            fn = name if m is None else f"{name}_{m}"
            b = body if m is None else re.sub(rf"\b{tparam}\b", str(m), body)
            impl = fn + "_impl" if refs else fn
            out.append(f"static inline {ret} {impl}({', '.join(params)}) {b}\n")
            if refs:
                call = ", ".join(f"&({p})" if p in refs else p for p in pnames)
                # Macro parameters are renamed so that they cannot capture tokens in `impl`.
                ren = {p: f"a{i}_" for i, p in enumerate(pnames)}
                call = ", ".join(f"&({ren[p]})" if p in refs else f"({ren[p]})" for p in pnames)
                out.append(f"\n#define {fn}({', '.join(ren.values())}) {impl}({call})\n")
        pos = b1
    out.append(h[pos:])
    return "".join(out)


CUDA_PRELUDE = """
typedef unsigned int uint;
#define atomic_int  int
#define atomic_uint uint
#define memory_order_relaxed 0
#define MT_FN __device__ __forceinline__
template <class T> MT_FN T atomic_load_explicit(T* p, int) { return *(volatile T*)p; }
template <class T, class V> MT_FN void atomic_store_explicit(T* p, V v, int) { *(volatile T*)p = (T)v; }
template <class T, class V> MT_FN T atomic_fetch_add_explicit(T* p, V v, int) { return atomicAdd(p, (T)v); }
template <class T, class V> MT_FN T atomic_fetch_or_explicit(T* p, V v, int) { return atomicOr(p, (T)v); }
template <class T, class V> MT_FN T atomic_exchange_explicit(T* p, V v, int) { return atomicExch(p, (T)v); }
MT_FN float mix(float a, float b, float t) { return a + (b - a) * t; }
MT_FN float4 mix(float4 a, float4 b, float t) {
    return make_float4(mix(a.x, b.x, t), mix(a.y, b.y, t), mix(a.z, b.z, t), mix(a.w, b.w, t));
}
MT_FN float clamp(float x, float lo, float hi) { return fminf(fmaxf(x, lo), hi); }
MT_FN int popcount(uint x) { return __popc(x); }
MT_FN int ctz(uint x) { return x ? __ffs((int)x) - 1 : 32; }
template <class T> MT_FN T mt_bits(float u);
template <> MT_FN uint mt_bits<uint>(float u) { return __float_as_uint(u); }
template <class T> MT_FN T mt_bits(uint u);
template <> MT_FN float mt_bits<float>(uint u) { return __uint_as_float(u); }
"""


def _translate_cuda(name, header, source, inputs, outputs, tdict):
    """CUDA C++ already has references, templates and constexpr, so only names and address spaces change."""
    def tok(s):
        s = re.sub(r"\bmetal::fast::exp\b", "expf", s)
        s = re.sub(r"\bmetal::", "", s)
        s = re.sub(r"\bas_type<", "mt_bits<", s)
        s = re.sub(r"\bthreadgroup_barrier\s*\([^)]*\)", "__syncthreads()", s)
        s = re.sub(r"\bthreadgroup\b", "__shared__", s)
        s = re.sub(r"\bdevice\s+", "", s)
        s = re.sub(r"\bthread\s+", "", s)
        return re.sub(r"\binline\b", "__device__ inline", s)

    defs = "".join(f"#define {k} {v}\n" for k, v in tdict.items())
    args = [f"const {_CTYPES[t]}* {n}" for n, t in inputs] + [f"{_CTYPES[t]}* {n}" for n, t in outputs]
    pre = "".join(
        f"    const uint3 {v} = make_uint3({x}, 0u, 0u);\n"
        for v, x in (
            ("thread_position_in_grid", "blockIdx.x * blockDim.x + threadIdx.x"),
            ("thread_position_in_threadgroup", "threadIdx.x"),
            ("threadgroup_position_in_grid", "blockIdx.x"),
        )
        if re.search(rf"\b{v}\b", source)
    )
    return (f'{CUDA_PRELUDE}\n{tok(header)}\n{defs}\nextern "C" __global__ void {name}(\n    '
            + ",\n    ".join(args) + f"\n) {{\n{pre}{tok(source)}\n}}\n")


def translate(name, header, source, inputs, outputs, template, exp_fn="exp", wg=0, dialect="opencl"):
    """inputs/outputs: [(arg_name, numpy_dtype_name)]; template: [(name, value)]."""
    header, source = strip_comments(header), strip_comments(source)
    if os.environ.get("MLXCL_DEMOTE", "1") == "1":
        source = _demote_private(source)
    tdict = {k: int(v) for k, v in template}
    if dialect == "cuda":
        return _translate_cuda(name, header, source, inputs, outputs, tdict)
    insts: dict = {}

    def inst(m):
        v = tdict[m.group(2)] if m.group(2) in tdict else int(m.group(2))
        insts.setdefault(m.group(1), set()).add(v)
        return f"{m.group(1)}_{v}("

    source = re.sub(r"\b(\w+_tpl)<\s*(\w+)\s*>\s*\(", inst, source)
    header = _tokens(_header(header, insts), exp_fn)
    source = _tokens(source, exp_fn)
    defs = "".join(f"#define {k} {v}\n" for k, v in tdict.items())
    args = [f"const __global {_CTYPES[t]}* {n}" for n, t in inputs]
    args += [f"__global {_CTYPES[t]}* {n}" for n, t in outputs]
    pre = "".join(
        f"    const uint3 {v} = (uint3)({f}(0), {f}(1), {f}(2));\n"
        for v, f in (
            ("thread_position_in_grid", "get_global_id"),
            ("thread_position_in_threadgroup", "get_local_id"),
            ("threadgroup_position_in_grid", "get_group_id"),
        )
        if re.search(rf"\b{v}\b", source)
    )
    # Declaring the size up front makes the driver budget registers for it (Adreno otherwise caps some kernels at 768).
    attr = f"__attribute__((reqd_work_group_size({wg}, 1, 1)))\n" if wg else ""
    return f"{PRELUDE}\n{header}\n{defs}\n{attr}__kernel void {name}(\n    " + ",\n    ".join(args) + f"\n) {{\n{pre}{source}\n}}\n"
