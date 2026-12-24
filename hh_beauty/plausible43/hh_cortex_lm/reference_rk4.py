"""Exact float64 RK4 (dt = 0.01 ms) ground-truth reference for hh-cortex-lm.

Provides:
  1. `simulate_panel_rk4`: 16-cell biophysical test panel (8 pyramidal 2-comp HH + 8 Wang-Buzsaki PV HH)
     covering tonic, pulsed, and dendritic NMDA-coincidence regimes.
  2. `simulate_coupled_epv_rk4`: Deterministic coupled balanced E/PV population (e.g. 800E + 200PV)
     with sparse CSR E->E (NMDA), E->PV (AMPA), PV->E (GABA), word-onset pulses, and astrocyte brake.

Every fast Metal solver in `metal_hh.py` must pass 1-to-1 spike-timing parity against this file.
"""

from dataclasses import dataclass
import numpy as np
from .neurons import (
    PYR_PARAMS,
    PV_PARAMS,
    SYN_PARAMS,
    pyr_rates,
    pv_rates,
    nmda_mg_block,
    pyr_resting_state,
    pv_resting_state,
)


@dataclass
class PanelResult:
    dt: float
    t_ms: np.ndarray
    pyr_Vs: np.ndarray        # (n_steps_rec, n_pyr)
    pyr_Vd: np.ndarray        # (n_steps_rec, n_pyr)
    pv_V: np.ndarray          # (n_steps_rec, n_pv)
    pyr_spikes: list[np.ndarray]  # exact crossing times (ms) per pyr cell
    pv_spikes: list[np.ndarray]   # exact crossing times (ms) per pv cell


def _pyr_rhs(Vs, Vd, m, h, n, pM, I_soma, I_dend, g_AMPA_d, g_NMDA_d, g_GABA_s, g_GABA_d, p=PYR_PARAMS, syn=SYN_PARAMS):
    am, bm, ah, bh, an, bn, pM_inf, tau_M = pyr_rates(Vs, p)
    I_Na = p.g_Na * (m * m * m) * h * (Vs - p.E_Na)
    I_K = p.g_K * (n * n * n * n) * (Vs - p.E_K)
    I_L_s = p.g_L_s * (Vs - p.E_L)
    I_M = p.g_M * pM * (Vs - p.E_K)
    I_GABA_s = g_GABA_s * (Vs - syn.E_GABA)
    I_ax_s = p.g_sd * (Vd - Vs)

    dVs = (-I_Na - I_K - I_L_s - I_M - I_GABA_s + I_ax_s + I_soma) / p.C_m

    B = nmda_mg_block(Vd, syn)
    I_L_d = p.g_L_d * (Vd - p.E_L)
    I_AMPA_d = g_AMPA_d * (Vd - syn.E_exc)
    I_NMDA_d = g_NMDA_d * B * (Vd - syn.E_exc)
    I_GABA_d = g_GABA_d * (Vd - syn.E_GABA)
    I_ax_d = p.g_ds * (Vs - Vd)

    dVd = (-I_L_d - I_AMPA_d - I_NMDA_d - I_GABA_d + I_ax_d + I_dend) / p.C_m

    dm = am * (1.0 - m) - bm * m
    dh = ah * (1.0 - h) - bh * h
    dn = an * (1.0 - n) - bn * n
    dpM = (pM_inf - pM) / tau_M
    return dVs, dVd, dm, dh, dn, dpM


def _pv_rhs(V, h, n, I_ext, g_AMPA, p=PV_PARAMS, syn=SYN_PARAMS):
    m_inf, ah, bh, an, bn = pv_rates(V, p)
    I_Na = p.g_Na * (m_inf * m_inf * m_inf) * h * (V - p.E_Na)
    I_K = p.g_K * (n * n * n * n) * (V - p.E_K)
    I_L = p.g_L * (V - p.E_L)
    I_AMPA = g_AMPA * (V - syn.E_exc)
    dV = (-I_Na - I_K - I_L - I_AMPA + I_ext) / p.C_m
    dh = p.phi * (ah * (1.0 - h) - bh * h)
    dn = p.phi * (an * (1.0 - n) - bn * n)
    return dV, dh, dn


def make_test_panel_drives():
    """Return deterministic drive parameters for 8 pyramidal + 8 PV test cells.

    Each cell receives base current + periodic pulse modulation (every 250 ms, 100 ms ON)
    plus optional dendritic AMPA/NMDA conductance pulses to exercise Mg2+ block and bAPs.
    """
    # 8 pyramidal cells: low-to-high somatic, dendritic, and NMDA-coincidence regimes (~8 to ~65 Hz)
    # Note: 2-comp cortical RS rheobase with g_M=0.07 & g_sd=0.18 is ~3.9 uA/cm^2
    pyr_I_soma_base = np.array([4.15, 4.60, 5.60, 2.80, 2.20, 3.20, 2.00, 4.00], dtype=np.float64)
    pyr_I_soma_pulse = np.array([0.0, 1.20, 0.0, 2.60, 0.0, 2.40, 0.0, 1.80], dtype=np.float64)
    pyr_I_dend_base = np.array([0.0, 0.0, 0.50, 0.40, 3.20, 1.00, 2.40, 0.80], dtype=np.float64)
    pyr_g_NMDA_pulse = np.array([0.0, 0.0, 0.0, 0.0, 0.14, 0.16, 0.26, 0.15], dtype=np.float64)
    pyr_g_AMPA_pulse = np.array([0.0, 0.0, 0.0, 0.04, 0.05, 0.05, 0.08, 0.04], dtype=np.float64)

    # 8 PV cells: 5 Hz to ~110 Hz tonic & pulsed (cell 5 cleanly subthreshold between pulses)
    pv_I_base = np.array([0.25, 0.45, 0.80, 1.40, 2.20, 0.10, 0.30, 0.60], dtype=np.float64)
    pv_I_pulse = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.55, 1.00, 1.60], dtype=np.float64)

    return dict(
        pyr_I_soma_base=pyr_I_soma_base,
        pyr_I_soma_pulse=pyr_I_soma_pulse,
        pyr_I_dend_base=pyr_I_dend_base,
        pyr_g_NMDA_pulse=pyr_g_NMDA_pulse,
        pyr_g_AMPA_pulse=pyr_g_AMPA_pulse,
        pv_I_base=pv_I_base,
        pv_I_pulse=pv_I_pulse,
        period_ms=250.0,
        on_ms=100.0,
    )


def simulate_panel_rk4(duration_ms: float = 1000.0, dt: float = 0.01, record_dt: float = 0.5) -> PanelResult:
    """Integrate the 16-cell test panel with exact float64 RK4."""
    drv = make_test_panel_drives()
    n_pyr = len(drv["pyr_I_soma_base"])
    n_pv = len(drv["pv_I_base"])
    n_steps = int(round(duration_ms / dt))
    rec_every = max(1, int(round(record_dt / dt)))
    n_rec = n_steps // rec_every

    Vs0, Vd0, m0, h0, n0, pM0 = pyr_resting_state()
    Vs = np.full(n_pyr, Vs0, dtype=np.float64)
    Vd = np.full(n_pyr, Vd0, dtype=np.float64)
    m = np.full(n_pyr, m0, dtype=np.float64)
    h = np.full(n_pyr, h0, dtype=np.float64)
    n = np.full(n_pyr, n0, dtype=np.float64)
    pM = np.full(n_pyr, pM0, dtype=np.float64)
    zeros_pyr = np.zeros(n_pyr, dtype=np.float64)

    Vpv0, hpv0, npv0 = pv_resting_state()
    Vpv = np.full(n_pv, Vpv0, dtype=np.float64)
    hpv = np.full(n_pv, hpv0, dtype=np.float64)
    npv = np.full(n_pv, npv0, dtype=np.float64)
    zeros_pv = np.zeros(n_pv, dtype=np.float64)

    rec_Vs = np.empty((n_rec, n_pyr), dtype=np.float64)
    rec_Vd = np.empty((n_rec, n_pyr), dtype=np.float64)
    rec_Vpv = np.empty((n_rec, n_pv), dtype=np.float64)
    t_rec = np.empty(n_rec, dtype=np.float64)

    pyr_spikes = [[] for _ in range(n_pyr)]
    pv_spikes = [[] for _ in range(n_pv)]

    period_steps = int(round(drv["period_ms"] / dt))
    on_steps = int(round(drv["on_ms"] / dt))
    thresh = SYN_PARAMS.spike_thresh
    ri = 0

    for s in range(n_steps):
        on = (s % period_steps) < on_steps
        Is = drv["pyr_I_soma_base"] + (drv["pyr_I_soma_pulse"] if on else 0.0)
        Id = drv["pyr_I_dend_base"]
        gA = drv["pyr_g_AMPA_pulse"] if on else zeros_pyr
        gN = drv["pyr_g_NMDA_pulse"] if on else zeros_pyr
        Ipv = drv["pv_I_base"] + (drv["pv_I_pulse"] if on else 0.0)

        Vs_prev = Vs.copy()
        Vpv_prev = Vpv.copy()

        # RK4 for pyramidal 2-comp HH
        k1 = _pyr_rhs(Vs, Vd, m, h, n, pM, Is, Id, gA, gN, zeros_pyr, zeros_pyr)
        k2 = _pyr_rhs(
            Vs + 0.5 * dt * k1[0], Vd + 0.5 * dt * k1[1], m + 0.5 * dt * k1[2],
            h + 0.5 * dt * k1[3], n + 0.5 * dt * k1[4], pM + 0.5 * dt * k1[5],
            Is, Id, gA, gN, zeros_pyr, zeros_pyr,
        )
        k3 = _pyr_rhs(
            Vs + 0.5 * dt * k2[0], Vd + 0.5 * dt * k2[1], m + 0.5 * dt * k2[2],
            h + 0.5 * dt * k2[3], n + 0.5 * dt * k2[4], pM + 0.5 * dt * k2[5],
            Is, Id, gA, gN, zeros_pyr, zeros_pyr,
        )
        k4 = _pyr_rhs(
            Vs + dt * k3[0], Vd + dt * k3[1], m + dt * k3[2],
            h + dt * k3[3], n + dt * k3[4], pM + dt * k3[5],
            Is, Id, gA, gN, zeros_pyr, zeros_pyr,
        )
        c = dt / 6.0
        Vs += c * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
        Vd += c * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
        m += c * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])
        h += c * (k1[3] + 2.0 * k2[3] + 2.0 * k3[3] + k4[3])
        n += c * (k1[4] + 2.0 * k2[4] + 2.0 * k3[4] + k4[4])
        pM += c * (k1[5] + 2.0 * k2[5] + 2.0 * k3[5] + k4[5])

        # RK4 for Wang-Buzsaki PV HH
        p1 = _pv_rhs(Vpv, hpv, npv, Ipv, zeros_pv)
        p2 = _pv_rhs(Vpv + 0.5 * dt * p1[0], hpv + 0.5 * dt * p1[1], npv + 0.5 * dt * p1[2], Ipv, zeros_pv)
        p3 = _pv_rhs(Vpv + 0.5 * dt * p2[0], hpv + 0.5 * dt * p2[1], npv + 0.5 * dt * p2[2], Ipv, zeros_pv)
        p4 = _pv_rhs(Vpv + dt * p3[0], hpv + dt * p3[1], npv + dt * p3[2], Ipv, zeros_pv)
        Vpv += c * (p1[0] + 2.0 * p2[0] + 2.0 * p3[0] + p4[0])
        hpv += c * (p1[1] + 2.0 * p2[1] + 2.0 * p3[1] + p4[1])
        npv += c * (p1[2] + 2.0 * p2[2] + 2.0 * p3[2] + p4[2])

        # Upward threshold crossing with linear sub-step interpolation
        cross_e = (Vs_prev < thresh) & (Vs >= thresh)
        if np.any(cross_e):
            t_base = s * dt
            for idx in np.flatnonzero(cross_e):
                frac = (thresh - Vs_prev[idx]) / max(Vs[idx] - Vs_prev[idx], 1e-12)
                pyr_spikes[idx].append(t_base + frac * dt)

        cross_i = (Vpv_prev < thresh) & (Vpv >= thresh)
        if np.any(cross_i):
            t_base = s * dt
            for idx in np.flatnonzero(cross_i):
                frac = (thresh - Vpv_prev[idx]) / max(Vpv[idx] - Vpv_prev[idx], 1e-12)
                pv_spikes[idx].append(t_base + frac * dt)

        if (s + 1) % rec_every == 0 and ri < n_rec:
            rec_Vs[ri] = Vs
            rec_Vd[ri] = Vd
            rec_Vpv[ri] = Vpv
            t_rec[ri] = (s + 1) * dt
            ri += 1

    return PanelResult(
        dt=dt,
        t_ms=t_rec,
        pyr_Vs=rec_Vs,
        pyr_Vd=rec_Vd,
        pv_V=rec_Vpv,
        pyr_spikes=[np.array(sp, dtype=np.float64) for sp in pyr_spikes],
        pv_spikes=[np.array(sp, dtype=np.float64) for sp in pv_spikes],
    )


def build_epv_circuit(NE: int = 800, NI: int = 200, p_conn: float = 0.08, seed: int = 42):
    """Build deterministic sparse CSR connectivity with clustered E->E assembly recurrence."""
    rng = np.random.default_rng(seed)
    n_stim = NE // 5  # 20% stimulated word assembly (160 cells when NE=800)

    def sample_csr(n_pre: int, n_post: int, prob: float, no_self: bool = False, clustered_n: int = 0):
        ptrs = np.zeros(n_pre + 1, dtype=np.int32)
        cols = []
        for i in range(n_pre):
            if clustered_n > 0:
                p_vec = np.full(n_post, prob * 0.65, dtype=np.float64)
                if i < clustered_n:
                    p_vec[:clustered_n] = min(0.95, prob * 2.6)
                else:
                    p_vec[clustered_n:] = prob * 0.90
                mask = rng.random(n_post) < p_vec
            else:
                mask = rng.random(n_post) < prob
            if no_self and i < n_post:
                mask[i] = False
            idx = np.flatnonzero(mask).astype(np.int32)
            cols.append(idx)
            ptrs[i + 1] = ptrs[i] + len(idx)
        return ptrs, np.concatenate(cols) if cols else np.zeros(0, dtype=np.int32)

    e2e_ptr, e2e_idx = sample_csr(NE, NE, p_conn, no_self=True, clustered_n=n_stim)
    e2i_ptr, e2i_idx = sample_csr(NE, NI, p_conn * 1.5, no_self=False)
    i2e_ptr, i2e_idx = sample_csr(NI, NE, p_conn * 2.0, no_self=False)

    # Calibrated for physiological cortical balanced regime (~5-10 Hz E, ~15-30 Hz PV) with NMDA hold.
    # Scale synaptic weights inversely with fan-in so 250n, 500n, and 1000n pops share identical dynamics.
    scale_e = (800.0 * 0.08) / (NE * p_conn)
    scale_i = (200.0 * 0.08) / (NI * p_conn)
    I_bg_e = rng.normal(3.35, 0.45, size=NE).astype(np.float64)
    I_bg_i = rng.normal(0.16, 0.03, size=NI).astype(np.float64)
    stim_mask = np.zeros(NE, dtype=np.float64)
    stim_mask[:n_stim] = 1.0

    # Build reverse index for PV->E (by postsynaptic E cell) for online Vogels plasticity
    pre_of_edge = np.repeat(np.arange(NI, dtype=np.int32), np.diff(i2e_ptr))
    order = np.argsort(i2e_idx, kind="stable")
    in_ptr = np.zeros(NE + 1, dtype=np.int32)
    np.add.at(in_ptr[1:], i2e_idx, 1)
    np.cumsum(in_ptr, out=in_ptr)
    in_k = order.astype(np.int32)
    in_j = pre_of_edge[order].astype(np.int32)

    return dict(
        NE=NE,
        NI=NI,
        e2e_ptr=e2e_ptr,
        e2e_idx=e2e_idx,
        e2i_ptr=e2i_ptr,
        e2i_idx=e2i_idx,
        i2e_ptr=i2e_ptr,
        i2e_idx=i2e_idx,
        in_ptr=in_ptr,
        in_k=in_k,
        in_j=in_j,
        I_bg_e=I_bg_e,
        I_bg_i=I_bg_i,
        stim_mask=stim_mask,
        w_ee=0.0042 * scale_e,      # NMDA jump per E->E spike (mS/cm^2) -> sustained working-memory hold
        w_ei=0.0014 * scale_e,      # AMPA jump per E->PV spike (mS/cm^2)
        w_ie_init=0.025 * scale_i,  # GABA jump per PV->E spike (mS/cm^2)
        tau_NMDA=400.0,             # ms (slow cortical working-memory NMDA)
        pulse_I=3.20,               # uA/cm^2 somatic pulse during [100, 200] ms
        pulse_start_ms=100.0,
        pulse_end_ms=200.0,
        astro_th_hz=15.0,
        astro_beta=1.0,
        astro_tau_ms=1000.0,
    )


def simulate_coupled_epv_rk4(circuit: dict, duration_ms: float = 1000.0, dt: float = 0.01, bin_ms: float = 20.0):
    """Exact float64 RK4 simulation of a deterministic coupled E/PV 2-comp HH circuit."""
    NE, NI = circuit["NE"], circuit["NI"]
    n_steps = int(round(duration_ms / dt))
    bin_steps = int(round(bin_ms / dt))
    n_bins = n_steps // bin_steps

    Vs0, Vd0, m0, h0, n0, pM0 = pyr_resting_state()
    Vs = np.full(NE, Vs0, dtype=np.float64)
    Vd = np.full(NE, Vd0, dtype=np.float64)
    m = np.full(NE, m0, dtype=np.float64)
    h = np.full(NE, h0, dtype=np.float64)
    n = np.full(NE, n0, dtype=np.float64)
    pM = np.full(NE, pM0, dtype=np.float64)
    gN = np.zeros(NE, dtype=np.float64)
    gG = np.zeros(NE, dtype=np.float64)
    zeros_e = np.zeros(NE, dtype=np.float64)

    Vpv0, hpv0, npv0 = pv_resting_state()
    Vpv = np.full(NI, Vpv0, dtype=np.float64)
    hpv = np.full(NI, hpv0, dtype=np.float64)
    npv = np.full(NI, npv0, dtype=np.float64)
    gA = np.zeros(NI, dtype=np.float64)

    dN = np.exp(-dt / circuit["tau_NMDA"])
    dG = np.exp(-dt / SYN_PARAMS.tau_GABA)
    dA = np.exp(-dt / SYN_PARAMS.tau_AMPA)
    dAst = dt / circuit["astro_tau_ms"]
    astro = 0.0

    e2e_ptr, e2e_idx = circuit["e2e_ptr"], circuit["e2e_idx"]
    e2i_ptr, e2i_idx = circuit["e2i_ptr"], circuit["e2i_idx"]
    i2e_ptr, i2e_idx = circuit["i2e_ptr"], circuit["i2e_idx"]
    w_ee, w_ei, w_ie = circuit["w_ee"], circuit["w_ei"], circuit["w_ie_init"]
    I_bg_e, I_bg_i, stim_mask = circuit["I_bg_e"], circuit["I_bg_i"], circuit["stim_mask"]
    p0 = int(round(circuit["pulse_start_ms"] / dt))
    p1 = int(round(circuit["pulse_end_ms"] / dt))
    thresh = SYN_PARAMS.spike_thresh

    rate_E = np.zeros(n_bins, dtype=np.float64)
    rate_stim = np.zeros(n_bins, dtype=np.float64)
    rate_unstim = np.zeros(n_bins, dtype=np.float64)
    rate_I = np.zeros(n_bins, dtype=np.float64)
    n_stim = int(stim_mask.sum())
    n_unstim = NE - n_stim
    total_E_spikes = 0
    total_I_spikes = 0

    for s in range(n_steps):
        Is = I_bg_e + (circuit["pulse_I"] * stim_mask if (p0 <= s < p1) else 0.0)

        Vs_prev = Vs.copy()
        Vpv_prev = Vpv.copy()

        # Synaptic conductance decay (exact exponential)
        gN *= dN
        gG *= dG
        gA *= dA

        # RK4 step for E
        k1 = _pyr_rhs(Vs, Vd, m, h, n, pM, Is, zeros_e, zeros_e, gN, gG, zeros_e)
        k2 = _pyr_rhs(
            Vs + 0.5 * dt * k1[0], Vd + 0.5 * dt * k1[1], m + 0.5 * dt * k1[2],
            h + 0.5 * dt * k1[3], n + 0.5 * dt * k1[4], pM + 0.5 * dt * k1[5],
            Is, zeros_e, zeros_e, gN, gG, zeros_e,
        )
        k3 = _pyr_rhs(
            Vs + 0.5 * dt * k2[0], Vd + 0.5 * dt * k2[1], m + 0.5 * dt * k2[2],
            h + 0.5 * dt * k2[3], n + 0.5 * dt * k2[4], pM + 0.5 * dt * k2[5],
            Is, zeros_e, zeros_e, gN, gG, zeros_e,
        )
        k4 = _pyr_rhs(
            Vs + dt * k3[0], Vd + dt * k3[1], m + dt * k3[2],
            h + dt * k3[3], n + dt * k3[4], pM + dt * k3[5],
            Is, zeros_e, zeros_e, gN, gG, zeros_e,
        )
        c = dt / 6.0
        Vs += c * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
        Vd += c * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
        m += c * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])
        h += c * (k1[3] + 2.0 * k2[3] + 2.0 * k3[3] + k4[3])
        n += c * (k1[4] + 2.0 * k2[4] + 2.0 * k3[4] + k4[4])
        pM += c * (k1[5] + 2.0 * k2[5] + 2.0 * k3[5] + k4[5])

        # RK4 step for PV
        q1 = _pv_rhs(Vpv, hpv, npv, I_bg_i, gA)
        q2 = _pv_rhs(Vpv + 0.5 * dt * q1[0], hpv + 0.5 * dt * q1[1], npv + 0.5 * dt * q1[2], I_bg_i, gA)
        q3 = _pv_rhs(Vpv + 0.5 * dt * q2[0], hpv + 0.5 * dt * q2[1], npv + 0.5 * dt * q2[2], I_bg_i, gA)
        q4 = _pv_rhs(Vpv + dt * q3[0], hpv + dt * q3[1], npv + dt * q3[2], I_bg_i, gA)
        Vpv += c * (q1[0] + 2.0 * q2[0] + 2.0 * q3[0] + q4[0])
        hpv += c * (q1[1] + 2.0 * q2[1] + 2.0 * q3[1] + q4[1])
        npv += c * (q1[2] + 2.0 * q2[2] + 2.0 * q3[2] + q4[2])

        # Astrocyte adenosine release modulation
        fr = 1.0 - circuit["astro_beta"] * (astro - circuit["astro_th_hz"]) / circuit["astro_th_hz"]
        fr = min(1.0, max(0.0, fr)) if circuit["astro_beta"] > 0.0 else 1.0

        # Spike detection & CSR delivery
        spk_e = np.flatnonzero((Vs_prev < thresh) & (Vs >= thresh))
        spk_i = np.flatnonzero((Vpv_prev < thresh) & (Vpv >= thresh))

        for j in spk_e:
            gN[e2e_idx[e2e_ptr[j]:e2e_ptr[j + 1]]] += fr * w_ee
            gA[e2i_idx[e2i_ptr[j]:e2i_ptr[j + 1]]] += w_ei
        for j in spk_i:
            gG[i2e_idx[i2e_ptr[j]:i2e_ptr[j + 1]]] += w_ie

        # Update astrocyte running rate (Hz)
        inst_hz = (len(spk_e) * 1000.0) / (NE * dt)
        astro += dAst * (inst_hz - astro)

        bi = s // bin_steps
        if bi < n_bins:
            n_s = int(np.sum(stim_mask[spk_e])) if len(spk_e) else 0
            rate_E[bi] += len(spk_e)
            rate_stim[bi] += n_s
            rate_unstim[bi] += len(spk_e) - n_s
            rate_I[bi] += len(spk_i)
        total_E_spikes += len(spk_e)
        total_I_spikes += len(spk_i)

    scale_ms = 1000.0 / bin_ms
    return dict(
        dt=dt,
        rate_E_hz=rate_E * scale_ms / NE,
        rate_stim_hz=rate_stim * scale_ms / n_stim,
        rate_unstim_hz=rate_unstim * scale_ms / n_unstim,
        rate_I_hz=rate_I * scale_ms / NI,
        mean_E_hz=total_E_spikes * 1000.0 / (NE * duration_ms),
        mean_I_hz=total_I_spikes * 1000.0 / (NI * duration_ms),
        final_astro_hz=float(astro),
        Vs_end=Vs,
        Vd_end=Vd,
        Vpv_end=Vpv,
    )
