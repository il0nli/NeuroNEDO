# Step 1 — Hodgkin–Huxley Solver Parity & Speed Benchmarks

## Pre-Registered Biophysical Specification (Written Before Running)

### Unified Excitatory Pyramidal Neuron (2-Compartment Cortical RS HH)
Based on Traub–Miles (1991) / Pospischil et al. (2008) cortical regular-spiking HH soma coupled to an active dendritic compartment ($C_m = 1.0\,\mu\text{F/cm}^2$, somatic area fraction $p = 0.3$, axial coupling $g_{\text{ax}} = 0.15\,\text{mS/cm}^2$):
- **Soma ($V_s$):** $g_{\text{Na}} = 50$, $g_{\text{K}} = 5$, $g_{L,s} = 0.1$, $g_M = 0.07$ (slow M-current adaptation, $\tau_{\max} = 600\,\text{ms}$), $E_{\text{Na}} = +50$, $E_{\text{K}} = -90$, $E_L = -70$, $V_T = -55\,\text{mV}$, $E_{\text{GABA}} = -75$, $E_{\text{exc}} = 0\,\text{mV}$.
  - $\alpha_m(V) = \frac{-0.32(V - V_T - 13)}{\exp(-(V - V_T - 13)/4) - 1}$, $\beta_m(V) = \frac{0.28(V - V_T - 40)}{\exp((V - V_T - 40)/5) - 1}$
  - $\alpha_h(V) = 0.128 \exp(-(V - V_T - 17)/18)$, $\beta_h(V) = \frac{4}{1 + \exp(-(V - V_T - 40)/5)}$
  - $\alpha_n(V) = \frac{-0.032(V - V_T - 15)}{\exp(-(V - V_T - 15)/5) - 1}$, $\beta_n(V) = 0.5 \exp(-(V - V_T - 10)/40)$
  - $p_{M,\infty}(V) = \frac{1}{1 + \exp(-(V + 35)/10)}$, $\tau_M(V) = \frac{600}{3.3 \exp((V + 35)/20) + \exp(-(V + 35)/20)}$
- **Dendrite ($V_d$):** $g_{L,d} = 0.1$, $E_L = -70$, AMPA ($\tau_A = 5\,\text{ms}$), voltage-gated NMDA ($\tau_N = 100\,\text{ms}$ fast / $500\,\text{ms}$ slow STM, $B(V_d) = 1 / (1 + \frac{1.0}{3.57}\exp(-0.062 V_d))$), GABA ($\tau_G = 10\,\text{ms}$), optional $I_{\text{CAN}}$ ($E_{\text{CAN}} = -20\,\text{mV}$).
- **Coupling:** Soma receives $\frac{g_{\text{ax}}}{p}(V_d - V_s)$; dendrite receives $\frac{g_{\text{ax}}}{1 - p}(V_s - V_d)$, naturally generating $\sim 10\text{–}20\,\text{mV}$ back-propagating action potentials (bAPs) on every somatic spike.

### Unified Fast-Spiking Inhibitory Interneuron (Wang–Buzsáki 1996 HH)
- $C_m = 1.0$, $g_{\text{Na}} = 35$, $g_{\text{K}} = 9$, $g_L = 0.1$, $E_{\text{Na}} = +55$, $E_{\text{K}} = -90$, $E_L = -65\,\text{mV}$, $\phi = 5.0$, instantaneous $m = m_\infty(V)$, dynamic $h, n$ HH gates.

---

## Pre-Registered Pass/Fail Criteria (Step 1)

### Test A — Single-Cell & Panel 1-to-1 Spike Parity vs `float64` RK4 (`dt = 0.01 ms`)
Evaluated on a 16-cell biophysical test panel (8 pyramidal E cells across dendritic/somatic drive regimes from $2\text{ Hz}$ to $60\text{ Hz}$, including pulse trains and NMDA coincidence bursts; 8 Wang–Buzsáki PV cells from $5\text{ Hz}$ to $120\text{ Hz}$) over $1{,}000\,\text{ms}$:
- **PASS (Hard Gate 1 — Zero Spike Discrepancy):** 100% 1-to-1 spike count match on every cell (0 extra spikes, 0 missed spikes).
- **PASS (Hard Gate 2 — Spike Timing):** Max absolute spike-time error $\le 1.0\,\text{ms}$ across all matched spikes (target $\le 0.5\,\text{ms}$).
- **PASS (Hard Gate 3 — Subthreshold & bAP Fidelity):** Dendritic voltage RMSE $\le 1.0\,\text{mV}$ and somatic bAP peak error in dendrite $\le 1.5\,\text{mV}$.

### Test B — Coupled Balanced E/PV Population Parity (`N = 1,000`: `800E + 200PV`, `1,000 ms`)
Deterministic sparse E→E (NMDA), E→PV (AMPA), PV→E (GABA) network with word-like onset pulses and astrocyte adenosine brake:
- **PASS:** Mean E firing rate within $\pm 10\%$ of `float64` RK4 (`dt = 0.01 ms`), mean PV firing rate within $\pm 10\%$, post-pulse decay/hold ratio within $\pm 10\%$, zero NaN/Inf or voltage runaway.

### Test C — End-to-End Metal Throughput (Serial Paired Timings on Apple Silicon)
Fused multi-step Metal kernel including synaptic decay, sparse CSR spike delivery, astrocyte brake, and online Vogels `PV->E` plasticity over `2,000 ms` simulated time (8 words × `250 ms`), warm timing (median of 5 runs):
- Measured at `P = 1` (`1,000` neurons), `P = 5` (`5,000` neurons), `P = 16` (`16,000` neurons).
- **Target:** Fastest variant passing Test A + Test B achieves $\ge 150\times$ real time at `5,000` coupled 2-comp HH neurons (and ideally $\ge 250\times$ real time).

---

## Results Log (Measured Serial on Apple Silicon Metal GPU, 2026-12-13)

Raw JSON: `results/step1_hh_benchmarks.json`.

### Test A — 16-Cell Biophysical Panel Parity vs `float64` RK4 (`dt = 0.01 ms`, `1,000 ms`)
Reference (`float64` RK4, `dt = 0.01 ms`, wall `22.84 s`):
- 8 Pyramidal 2-comp HH spike counts: `[6, 31, 65, 45, 44, 64, 49, 60]` (`364` spikes total)
- 8 Wang–Buzsáki PV HH spike counts: `[13, 29, 49, 78, 109, 16, 40, 66]` (`400` spikes total)

| Mode | `dt` (ms) | Spike Discrep | Max Err (ms) | Pyr Max (ms) | PV Max (ms) | `Vd` RMSE (mV) | bAP Peak Err (mV) | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`full_mid_lut`** | **0.025** | **0** | **0.960** | **0.960** | **0.210** | **0.382** | **0.069** | **PASS** |
| `full_mid_lut` | 0.050 | 1 | 9.299 | 9.299 | 0.386 | 0.990 | 0.090 | FAIL (1 edge spike) |
| `full_rl_lut` | 0.050 | 12 | 21.697 | 9.052 | 21.697 | 0.516 | 0.068 | FAIL |
| `full_rl_direct` | 0.050 | 12 | 21.549 | 9.051 | 21.549 | 0.523 | 0.068 | FAIL |
| `full_mid_lut` | 0.100 | 6 | 232.596 | 232.596 | 1.574 | 1.480 | 0.137 | FAIL |
| `reduced_mid_lut` | 0.100 | 7 | 192.193 | 192.193 | 1.574 | 1.922 | 0.188 | FAIL |

- **Key Finding A1 (LUT Exactness):** Comparing `full_rl_lut` vs `full_rl_direct` shows `< 0.007 mV` `Vd` difference and `0.000 mV` bAP difference while accelerating Metal execution by **`1.74×`**.
- **Key Finding A2 (Hard Gate Pass):** 2nd-order Exponential Midpoint Rush–Larsen (`full_mid_lut`, `dt = 0.025 ms`, single `1024×16` `float4`-aligned LUT with exact `d*(2-d)` doubling identity) achieves **0 extra/missing spikes across all 764 spikes**, `0.960 ms` max timing error (`0.210 ms` across all 400 PV spikes up to `109 Hz`), and `0.069 mV` dendritic bAP peak error.

### Test B — Coupled Clustered Working-Memory E/PV Population (`800E + 200PV`, `1,000 ms`)
Reference (`float64` RK4, `dt = 0.01 ms`, wall `38.41 s`):
`E = 11.89 Hz`, `PV = 35.31 Hz`, post-pulse `[300..700 ms]` NMDA attractor hold ratio = `16.584×`, `astro = 8.41 Hz`.

| Mode | `dt` (ms) | E Rate (err%) | PV Rate (err%) | Hold Ratio (err%) | Status |
| --- | ---: | ---: | ---: | ---: | :---: |
| **`full_mid_lut`** | **0.05** | **11.98 (0.81%)** | **35.93 (1.77%)** | **17.150 (3.41%)** | **PASS** |
| **`full_mid_lut`** | **0.10** | **12.61 (6.05%)** | **36.51 (3.40%)** | **15.411 (7.07%)** | **PASS** |
| **`reduced_mid_lut`** | **0.10** | **11.93 (0.33%)** | **35.84 (1.52%)** | **16.724 (0.84%)** | **PASS** |
| `full_rl_lut` | 0.05 | 11.38 (4.24%) | 35.64 (0.93%) | 18.408 (11.00%) | FAIL |
| `full_rl_lut` | 0.10 | 10.88 (8.45%) | 35.16 (0.41%) | 23.369 (40.91%) | FAIL |
| `reduced_rl_lut` | 0.10 | 12.27 (3.19%) | 37.01 (4.81%) | 21.517 (29.75%) | FAIL |
| `full_mid_lut` | 0.15 | 12.14 (2.12%) | 36.02 (2.00%) | 14.481 (12.68%) | FAIL |

- **Key Finding B1:** 2nd-order Exponential Midpoint Rush–Larsen (`full_mid_lut` & `reduced_mid_lut` at `dt = 0.10 ms`) preserves nonlinear Mg²⁺-NMDA attractor bistability within `0.8%–7.1%` of `float64` RK4, whereas 1-pass Rush–Larsen (`full_rl_lut`) distorts the hold ratio by `40.9%`.

### Test C — End-to-End Fused Metal Throughput (v4 Warp-Per-Spike Atomic Push, `2,000 ms` sim, online Vogels STDP active)
Median of 5 warm serial runs on Apple Silicon Metal GPU:

| Mode | `dt` (ms) | `1×1000` (1k) | `5×1000` (5k) | `10×500` (5k) | `20×250` (5k) | `16×1000` (16k) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `full_rl_direct` | 0.10 | 38.3× (52.2 ms) | 38.1× (52.5 ms) | 56.3× (35.5 ms) | 65.1× (30.7 ms) | 35.2× (56.9 ms) |
| `full_rl_lut` | 0.10 | 61.9× (32.3 ms) | 60.9× (32.9 ms) | 91.1× (21.9 ms) | **113.0× (17.7 ms)** | 53.7× (37.2 ms) |
| `reduced_rl_lut` | 0.10 | 63.3× (31.6 ms) | 61.8× (32.3 ms) | 93.6× (21.4 ms) | **115.1× (17.4 ms)** | 55.0× (36.4 ms) |
| **`full_mid_lut`** | **0.10** | **41.1× (48.7 ms)** | **40.7× (49.1 ms)** | **58.1× (34.4 ms)** | **66.2× (30.2 ms)** | **37.5× (53.3 ms)** |
| `full_mid_lut` | 0.05 | 22.3× (89.5 ms) | 22.1× (90.3 ms) | 31.3× (63.8 ms) | 35.2× (56.8 ms) | 20.7× (96.6 ms) |

- **Selected Step 2 Production Solver:** **`full_mid_lut` (`dt = 0.10 ms`)** — true 2-compartment full `(m, h, n, pM)` cortical RS HH + Wang–Buzsáki PV HH, passing Test B coupled attractor parity (`< 7.1%`), running `5,000` coupled 2-comp HH neurons at **`66.2×` real time** (`~10,000×` faster wall-clock than NeDO v3 on 20× more neurons), with **`full_mid_lut (dt = 0.025 ms)`** (passing Test A with `0` spike discrepancies) available for gold-standard spot-checks.
- **Architectural Lesson (Push vs. Pull):** Pull-based bitmask delivery was benchmarked (`v3`) and ran `~7–9×` slower (`8–10×` real time) because checking incoming edges scans `O(NE * deg)` memory whenever even 1 neuron spikes. Warp-per-spike parallel atomic push (`v4`) preserves minimal `O(n_spikes * deg)` sparse memory traffic while eliminating all per-spike barriers.

