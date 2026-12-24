"""Canonical biophysical parameters and voltage lookup tables for hh-cortex-lm.

Single source of truth shared by:
  - reference_rk4.py (exact float64 RK4 at dt = 0.01 ms)
  - metal_hh.py      (fused Metal multi-step Rush-Larsen kernels)
  - cortex.py        (Step 2 multi-area STM/LTM circuit)

Neuron classes (unified across all cortical/hippocampal areas):
  1. Excitatory pyramidal cell: 2-compartment cortical RS Hodgkin-Huxley
     (Traub-Miles 1991 / Pospischil et al. 2008 soma + active NMDA/AMPA/GABA/I_CAN dendrite).
  2. Inhibitory PV interneuron: Wang-Buzsaki (1996) fast-spiking HH.
"""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class PyramidalParams:
    C_m: float = 1.0          # uF/cm^2
    g_Na: float = 50.0        # mS/cm^2
    g_K: float = 5.0          # mS/cm^2
    g_L_s: float = 0.10       # mS/cm^2 (somatic leak)
    g_L_d: float = 0.12       # mS/cm^2 (dendritic leak)
    g_M: float = 0.07         # mS/cm^2 (slow M-current adaptation)
    tau_M_max: float = 600.0  # ms
    E_Na: float = 50.0        # mV
    E_K: float = -90.0        # mV
    E_L: float = -70.0        # mV
    V_T: float = -55.0        # mV (Traub-Miles threshold shift)
    p_soma: float = 0.40      # somatic membrane area fraction
    g_ax: float = 0.072       # mS/cm^2 axial coupling (g_sd=0.18, g_ds=0.12)
    E_CAN: float = -20.0      # mV (I_CAN reversal for STM item memory)
    K_CAN: float = 1.0        # half-activation for I_CAN slow calcium

    @property
    def g_sd(self) -> float:
        """Coupling conductance seen by soma from dendrite: g_ax / p."""
        return self.g_ax / self.p_soma

    @property
    def g_ds(self) -> float:
        """Coupling conductance seen by dendrite from soma: g_ax / (1 - p)."""
        return self.g_ax / (1.0 - self.p_soma)


@dataclass(frozen=True)
class PVParams:
    """Wang-Buzsaki (1996) fast-spiking PV interneuron."""
    C_m: float = 1.0          # uF/cm^2
    g_Na: float = 35.0        # mS/cm^2
    g_K: float = 9.0          # mS/cm^2
    g_L: float = 0.10         # mS/cm^2
    E_Na: float = 55.0        # mV
    E_K: float = -90.0        # mV
    E_L: float = -65.0        # mV
    phi: float = 5.0          # temperature scaling factor


@dataclass(frozen=True)
class SynParams:
    E_exc: float = 0.0        # mV (AMPA / NMDA)
    E_GABA: float = -75.0     # mV (GABA_A)
    tau_AMPA: float = 5.0     # ms
    tau_GABA: float = 10.0    # ms
    tau_NMDA_fast: float = 100.0  # ms
    tau_NMDA_slow: float = 500.0  # ms (STM context NMDA)
    mg_conc: float = 1.0      # mM extracellular Mg2+
    spike_thresh: float = 0.0 # mV upward crossing threshold for spike detection


PYR_PARAMS = PyramidalParams()
PV_PARAMS = PVParams()
SYN_PARAMS = SynParams()

# LUT range & resolution for fused Metal kernels (1024 x 16 float32 = 64 KB, dV = 0.146 mV, float4 aligned)
LUT_V_MIN = -95.0
LUT_V_MAX = 55.0
LUT_SIZE = 1024


def _vtrap_1mexp(x: np.ndarray) -> np.ndarray:
    """Compute x / (1 - exp(-x)) smoothly around x = 0."""
    x = np.asarray(x, dtype=np.float64)
    small = np.abs(x) < 1e-5
    safe = np.where(small, 1.0, x)
    return np.where(small, 1.0 + 0.5 * x + (x * x) / 12.0, safe / (1.0 - np.exp(-safe)))


def _vtrap_expm1(x: np.ndarray) -> np.ndarray:
    """Compute x / (exp(x) - 1) smoothly around x = 0."""
    x = np.asarray(x, dtype=np.float64)
    small = np.abs(x) < 1e-5
    safe = np.where(small, 1.0, x)
    return np.where(small, 1.0 - 0.5 * x + (x * x) / 12.0, safe / np.expm1(safe))


def pyr_rates(V: np.ndarray, p: PyramidalParams = PYR_PARAMS):
    """Return (am, bm, ah, bh, an, bn, pM_inf, tau_M) for cortical RS pyramidal cell."""
    vt = p.V_T
    am = 1.28 * _vtrap_1mexp((V - vt - 13.0) * 0.25)
    bm = 1.40 * _vtrap_expm1((V - vt - 40.0) * 0.20)
    ah = 0.128 * np.exp(-(V - vt - 17.0) / 18.0)
    bh = 4.0 / (1.0 + np.exp(-(V - vt - 40.0) * 0.20))
    an = 0.16 * _vtrap_1mexp((V - vt - 15.0) * 0.20)
    bn = 0.5 * np.exp(-(V - vt - 10.0) / 40.0)
    z = (V + 35.0)
    pM_inf = 1.0 / (1.0 + np.exp(-z * 0.10))
    tau_M = p.tau_M_max / (3.3 * np.exp(z * 0.05) + np.exp(-z * 0.05))
    return am, bm, ah, bh, an, bn, pM_inf, tau_M


def pv_rates(V: np.ndarray, p: PVParams = PV_PARAMS):
    """Return (m_inf, ah, bh, an, bn) for Wang-Buzsaki (1996) PV cell (unscaled by phi)."""
    am = _vtrap_1mexp(0.1 * (V + 35.0))
    bm = 4.0 * np.exp(-(V + 60.0) / 18.0)
    m_inf = am / (am + bm)
    ah = 0.07 * np.exp(-(V + 58.0) / 20.0)
    bh = 1.0 / (np.exp(-0.1 * (V + 28.0)) + 1.0)
    an = 0.1 * _vtrap_1mexp(0.1 * (V + 34.0))
    bn = 0.125 * np.exp(-(V + 44.0) / 80.0)
    return m_inf, ah, bh, an, bn


def nmda_mg_block(Vd: np.ndarray, syn: SynParams = SYN_PARAMS) -> np.ndarray:
    """Jahr & Stevens (1990) voltage-dependent Mg2+ block of NMDA channels."""
    return 1.0 / (1.0 + (syn.mg_conc / 3.57) * np.exp(-0.062 * np.asarray(Vd, dtype=np.float64)))


def pyr_resting_state(V0: float = -70.0, p: PyramidalParams = PYR_PARAMS):
    """Return resting (Vs, Vd, m, h, n, pM) evaluated at V0."""
    am, bm, ah, bh, an, bn, pM_inf, _ = pyr_rates(np.array([V0], dtype=np.float64), p)
    return (
        float(V0),
        float(V0),
        float(am[0] / (am[0] + bm[0])),
        float(ah[0] / (ah[0] + bh[0])),
        float(an[0] / (an[0] + bn[0])),
        float(pM_inf[0]),
    )


def pv_resting_state(V0: float = -65.0, p: PVParams = PV_PARAMS):
    """Return resting (V, h, n) evaluated at V0."""
    _, ah, bh, an, bn = pv_rates(np.array([V0], dtype=np.float64), p)
    return (
        float(V0),
        float(ah[0] / (ah[0] + bh[0])),
        float(an[0] / (an[0] + bn[0])),
    )


def build_hh_lut(dt: float, size: int = LUT_SIZE, v_min: float = LUT_V_MIN, v_max: float = LUT_V_MAX) -> np.ndarray:
    """Precompute a single 32 KB float4-aligned 1D LUT (size x 16 float32) storing quarter-step (dt/4)
    Rush-Larsen decay factors so dt/4, dt/2 (d*(2-d)), and dt (dh*(2-dh)) are all exact from ONE lookup.

    Layout (size, 16) = 4 x float4 per voltage bin:
      vec0 [0..3]:  pyr m_inf,  pyr dm_q (dt/4),  pyr h_inf,  pyr dh_q (dt/4)
      vec1 [4..7]:  pyr n_inf,  pyr dn_q (dt/4),  pyr pM_inf, pyr dpM_q (dt/4)
      vec2 [8..11]: pv  m_inf,  pv  h_inf,        pv  dh_q,   pv  n_inf
      vec3 [12..15]:pv  dn_q,   nmda B(V),        0.0,        0.0
    """
    V = np.linspace(v_min, v_max, size, dtype=np.float64)
    am, bm, ah, bh, an, bn, pM_inf, tau_M = pyr_rates(V)
    pv_m, pv_ah, pv_bh, pv_an, pv_bn = pv_rates(V)
    phi = PV_PARAMS.phi
    dt_q = 0.25 * dt

    lut = np.zeros((size, 16), dtype=np.float32)
    lut[:, 0] = am / (am + bm)
    lut[:, 1] = -np.expm1(-dt_q * (am + bm))
    lut[:, 2] = ah / (ah + bh)
    lut[:, 3] = -np.expm1(-dt_q * (ah + bh))
    lut[:, 4] = an / (an + bn)
    lut[:, 5] = -np.expm1(-dt_q * (an + bn))
    lut[:, 6] = pM_inf
    lut[:, 7] = -np.expm1(-dt_q / tau_M)
    lut[:, 8] = pv_m
    lut[:, 9] = pv_ah / (pv_ah + pv_bh)
    lut[:, 10] = -np.expm1(-dt_q * phi * (pv_ah + pv_bh))
    lut[:, 11] = pv_an / (pv_an + pv_bn)
    lut[:, 12] = -np.expm1(-dt_q * phi * (pv_an + pv_bn))
    lut[:, 13] = nmda_mg_block(V)
    return lut
