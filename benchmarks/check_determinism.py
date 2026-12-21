"""Race check: repeat identical Exp 24 kernel calls and count distinct outputs (criteria R1/R2 in docs/BENCHMARKS.md).

    python compat/run.py benchmarks/check_determinism.py capture inputs.pkl
    python compat/run.py benchmarks/check_determinism.py test inputs.pkl [--repeats 60] [--kernel SUBSTRING]
    python compat/run.py benchmarks/check_determinism.py stress inputs.pkl

`stress` delays some threads after every barrier (all but thread 0, then 32+, then 64+). That must not change a race-free kernel, whatever the GPU's timing.
"""

import argparse
import collections
import hashlib
import os
import pickle
import sys

import numpy as np
import mlx.core as mx

NAMES = ("hh13_ltm_seg_apical_v1", "hh_fused_hier_atl96_v1", "hh_l4_morphogen_spine_v1", "hh_morphogen_sheet_v2",
         "hh_hipp_ca3_ca1_v1", "hh_fef_saccade_wta_ior_v2", "hh_atl96_ripple_v1")


def capture(path: str, words: int = 24, call: int = 3):
    """Train Exp 24 on a few small chunks and store the inputs of the `call`-th dispatch of every kernel."""
    K = type(mx.fast.metal_kernel(name="x", input_names=[], output_names=[], source=""))
    orig, seen, got = K._dispatch, collections.Counter(), {}

    def hook(self, *, inputs, **kw):
        seen[self.name] += 1
        if seen[self.name] == call:
            kw_s = {k: v for k, v in kw.items() if k != "reuse"}
            got[self.name] = dict(inputs=[np.array(a) for a in inputs], kw=kw_s)
            if len(got) == len(NAMES):
                with open(path, "wb") as f:
                    pickle.dump(got, f)
                print("captured", sorted(got))
                sys.exit(0)
        return orig(self, inputs=inputs, **kw)

    K._dispatch = hook
    with open("experiments/exp24_lateral_segregated_cortex.py", encoding="utf-8") as f:
        src = f.read()
    assert src.count("chunk_size = 256") == 1
    sys.argv = ["exp24", "--scale", "16k"]
    exec(compile(src.replace("chunk_size = 256", f"chunk_size = {words}"), "exp24_capture", "exec"), {"__name__": "__main__"})


DELAY = """
    if (tid >= FROM) { float z_ = 0.1f; for (int q_ = 0; q_ < 100; q_++) z_ = metal::fast::exp(-z_ - 0.1f); if (z_ > 5.0f) Vs = z_; }
"""


def stress(path: str, only: str):
    ks, got = _load(path)
    bad = 0
    for n in NAMES:
        if only not in n:
            continue
        k, ins = ks[n], [mx.array(a) for a in got[n]["inputs"]]
        ref = [np.array(a) for a in k._dispatch(inputs=ins, **got[n]["kw"])]
        b = "threadgroup_barrier(mem_flags::mem_threadgroup);"
        # Only barriers inside the word loop, where `Vs` is already declared
        i = k.source.index("for (int ", k.source.index(b) if b in k.source else 0)
        out = []
        for lo in ("1u", "32u", "64u"):
            body = k.source[:i] + k.source[i:].replace(b, "{ " + b + DELAY.replace("FROM", lo) + " }")
            slow = type(k)(k.name, k.input_names, k.output_names, body, k.header)
            out += [[np.array(a) for a in slow._dispatch(inputs=ins, **got[n]["kw"])] for _ in range(2)]
        same = all(x.tobytes() == y.tobytes() for o in out for x, y in zip(o, ref))
        with np.errstate(invalid="ignore"):
            worst = max(float(np.nanmax(np.abs(x - y))) for o in out for x, y in zip(o, ref))
        bad += not same
        print(f"{n:28s} {'unaffected by delay' if same else 'CHANGED by delay'} | max |diff| {worst:.3g} | largest output {max(float(np.nanmax(np.abs(y))) for y in ref):.3g}", flush=True)
    print("RACE-FREE under stress" if not bad else f"{bad} kernel(s) depend on thread timing")


def _load(path: str):
    import experiments.exp24_lateral_segregated_cortex as X
    from hh_cortex_lm import active_word_eater, hierarchical_atl, hippocampal_ca3, laminar_morphogen_cortex, morphogen_cortex
    ks = {}
    for m in (X, active_word_eater, hierarchical_atl, hippocampal_ca3, laminar_morphogen_cortex, morphogen_cortex):
        ks.update({v.name: v for v in vars(m).values() if type(v).__name__ == "_Kernel"})
    with open(path, "rb") as f:
        return ks, pickle.load(f)


def test(path: str, repeats: int, only: str):
    ks, got = _load(path)
    bad = 0
    for n in NAMES:
        if only not in n:
            continue
        ins, h, first, worst = [mx.array(a) for a in got[n]["inputs"]], collections.Counter(), None, 0.0
        for _ in range(repeats):
            o = [np.array(a) for a in ks[n]._dispatch(inputs=ins, **got[n]["kw"])]
            h[hashlib.md5(b"".join(a.tobytes() for a in o)).hexdigest()[:10]] += 1
            first = first or o
            with np.errstate(invalid="ignore"):
                worst = max(worst, max(float(np.nanmax(np.abs(a - b))) for a, b in zip(o, first)))
        top, cnt = h.most_common(1)[0]
        bad += len(h) > 1
        print(f"{n:28s} most common {top} {cnt}/{repeats} | distinct {len(h)} | max |diff| vs first {worst:.3g}", flush=True)
    print("ALL IDENTICAL" if not bad else f"{bad} kernel(s) varied")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("capture", "test", "stress"))
    ap.add_argument("path")
    ap.add_argument("--repeats", type=int, default=60)
    ap.add_argument("--kernel", default="")
    a = ap.parse_args()
    sys.path.insert(0, os.getcwd())
    if a.mode == "capture":
        capture(a.path)
    elif a.mode == "stress":
        stress(a.path, a.kernel)
    else:
        test(a.path, a.repeats, a.kernel)
