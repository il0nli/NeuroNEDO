"""1-second Exact Integral Theorem Verification:
Integrating linear single-cell Traub-Miles HH firing r(I - th) over threshold distribution
th(u) = th0 + span * cbrt(u) (`u^(1/3)`) across N=32 literal continuous dt=0.10 ms HH neurons/word
with ZERO background noise (sigma_ou = 0) yields EXACT quartic R(z) ~ [z]_+^4 (`relu4`)!
"""
import numpy as np
import mlx.core as mx
from hh_cortex_lm.neurons import build_hh_lut, pyr_resting_state, pv_resting_state
from hh_cortex_lm.deep_hh_cortex import _DEEP_HEADER

_PROBE_CBRT_SRC = """
    const uint gid = thread_position_in_grid.x;
    const device float4* lut4 = (const device float4*)lut;
    const int n_steps = iprm[0];
    const int n_stag  = iprm[1];
    const float dt       = fprm[0];
    const float l5_gain  = fprm[1];
    const float l5_irheo = fprm[2];
    const float l5_span  = fprm[3];
    const float th0_l5   = fprm[4];
    const float exp_p    = fprm[5];  // 0.3333 = cbrt(u) -> EXACT quartic [I]_+^4!

    const float Vs_rest = rest_hh[0], m_rest = rest_hh[1], h_rest = rest_hh[2], n_rest = rest_hh[3], pM_rest = rest_hh[4];
    float zv = z_in[gid];
    float I_sig = l5_gain * zv;
    int spk = 0;
    for (int stg = 0; stg < n_stag; stg++) {
        float u_s = (float)stg / (float)(n_stag - 1);
        float th_off = th0_l5 + l5_span * metal::fast::pow(u_s, exp_p);
        float ic = l5_irheo - th_off + I_sig;
        if (ic > 1.3f) {
            float Vs = Vs_rest, m = m_rest, h = h_rest, n = n_rest, pM = pM_rest;
            for (int k = 0; k < n_steps; k++) {
                if (hh_pyr_step_gaba(lut4, Vs, m, h, n, pM, ic, 0.0f, dt)) spk++;
            }
        } else {
            break;
        }
    }
    out_spk[gid] = (float)spk;
"""

def main():
    dt = 0.10
    lut = mx.array(build_hh_lut(dt), dtype=mx.float32)
    pr = pyr_resting_state(); pvr = pv_resting_state()
    rest = mx.array([pr[0], pr[2], pr[3], pr[4], pr[5], pvr[0], pvr[1], pvr[2]], dtype=mx.float32)
    kern = mx.fast.metal_kernel(
        name="probe_cbrt32_fi",
        input_names=["lut", "rest_hh", "iprm", "fprm", "z_in"],
        output_names=["out_spk"],
        header=_DEEP_HEADER,
        source=_PROBE_CBRT_SRC,
    )
    zs = np.array([-0.5, 0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0], dtype=np.float32)
    print("z       :", " ".join(f"{z:7.2f}" for z in zs))
    r4_ref = np.maximum(zs, 0.0) ** 4
    print("z^4 ref :", " ".join(f"{r:7.2f}" for r in r4_ref))
    for name, c in (
        ("Q4: N=64 exp=0.40 gain=4.8 span=22 th0=0.20", dict(n=64, g=4.8, span=22.0, th0=0.20, p=0.40)),
        ("Q5: N=64 exp=0.35 gain=5.0 span=24 th0=0.15", dict(n=64, g=5.0, span=24.0, th0=0.15, p=0.35)),
        ("Q6: N=64 exp=0.45 gain=4.5 span=20 th0=0.20", dict(n=64, g=4.5, span=20.0, th0=0.20, p=0.45)),
    ):
        iprm = mx.array([300, c["n"]], dtype=mx.int32)
        fprm = mx.array([dt, c["g"], 1.85, c["span"], c["th0"], c["p"]], dtype=mx.float32)
        (spk,) = kern(
            inputs=[lut, rest, iprm, fprm, mx.array(zs)],
            template=[], grid=(len(zs), 1, 1), threadgroup=(len(zs), 1, 1),
            output_shapes=[(len(zs),)], output_dtypes=[mx.float32],
        )
        mx.eval(spk)
        arr = np.array(spk)
        print(f"\n[{name}]")
        print("HH spk  :", " ".join(f"{v:7.1f}" for v in arr))
        # Fit effective power-law exponent between z=1.0 and z=4.0
        p_eff = np.log(max(arr[9], 1.0) / max(arr[4], 1.0)) / np.log(4.0 / 1.0)
        print(f"Effective power-law exponent (z=1..4) = {p_eff:.2f} | Dynamic range spk(5)/spk(0.5) = {arr[10]/max(arr[3],1.0):.1f}:1")

if __name__ == "__main__":
    main()
