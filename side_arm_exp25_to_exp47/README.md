# Side Arm Archive (`Exp 25` – `Exp 47`)

This side folder archives all work conducted after `Exp 24` (`HEAD` of `main`), organized honestly into three distinct phases so every architectural claim and mechanism is 100% transparent.

---

## 1. `fair_benchmark_core_exp25_to_exp31/` — Fair Benchmark & Strictly Local Core
- **Locked Fair Split (`benchmark.py`):** Story-aligned `V = 256` TinyStories split (`Train 80,058` / `Val 10,077` across 64 stories / `Locked Test 20k` untouched during development), evaluated against Modified Kneser–Ney baselines (`MKN-2 = 35.30 PPL`, `MKN-3 = 31.12 PPL`, `MKN-3 + Story Cache = 28.59 PPL`) with paired story-level bootstrap and zero-spike (`Z0`) loss decomposition.
- **Key result (`Exp 31 D0`):** Multi-compartment strictly local HH core reached `33.85 PPL` (`26.83%` Top-1) on Fair `Val 10k`.

---

## 2. `gpt2_ppl_backprop_arm_exp32_to_exp43/` — GPT-2-Level PPL Arm (**Backprop-Equivalent**)
> **Explicit Scientific Disclosure:** This arm broke the 1-pass TinyGPT-2 perplexity barrier on `V = 1,024` (`2.5M` TinyStories tokens), **but its training rule is mathematically equivalent to backpropagation + RMSProp + n-gram smoothing** (specifically: `err @ BQ` / `dh @ BW` with zero-initialized symmetric updates `BQ == Q`, finite-difference chain-rule echo, per-synapse running squared gradient `v = rec_f * v + g^2`, float lag buffers, and `Pool 1` n-gram table blending). It is preserved here strictly as a reference/engineering artifact and interactive visualization, **not** as a claim of biologically local zero-backprop learning.

- **Headline Numbers (`Exp 43`, `V = 1,024`, `2.5M` tokens, 3 epochs):**
  - `TinyGPT-2` 1-pass baseline (`Exp 38a`): `9.96 PPL`
  - `Exp 43` `bac_q6_hh_cortex.py` (`H = 1,536`): **`8.90` Prec-2P** / **`8.95` Two-Pool** / **`9.48` P2_HH (ep2)** (`9.86` ep3, `active_ppl = 6.38`)
- **Interactive Explainer (`viz/`):**
  - `viz/hh_cortex_v1024_explainer.html`: Standalone interactive visualization of the `Exp 43` architecture, live `V(t)` Traub–Miles HH waveforms (`dt = 0.10 ms`), tracked `L2/3` columns & `L5` assemblies, and before/after text generation (built with `viz/record_exp43_explainer_trace.py` → `viz/exp43_explainer_trace.json`).

---

## 3. `strict_zero_backprop_reset_exp44_to_exp47/` — Strictly Neuron-Local Zero-Backprop HH Reset
A complete ground-up reset strictly enforcing **zero backprop, zero weight transport, zero RMSProp/Adam, zero softmax, zero `s_sum` in training, zero float lag buffers, zero `Pool 1` n-gram table, and strict Dale's Law (`W >= 0` excitatory at `E_exc = 0 mV`, real `g_GABA >= 0` shunting inhibition reversing at `E_GABA = -75 mV`)** across continuous `dt = 0.10 ms` multi-compartment Traub–Miles HH + Wang–Buzsáki PV neurons:

- **`Exp 44` (`strict_local_hh.py`):** 1-branch `L5` + `Area 1` (`576` E/PV) → `68.77 PPL` (`Val 10k`).
- **`Exp 45` (`strict_local_v2_hh.py`):** 100% neuron-private `L5` plasticity (`p_self = clip(spk_pre / s_scale, 0, 1)`, excess onset burst `spk_on - 0.24 * spk_pre >= burst_th`) + 4 segregated active dendritic branches (`Vd0..Vd3`) calibrated to exact 5-comp rheobase (`5.65 µA/cm²`) → `54.06 PPL`, `Pron = 80.4%`.
- **`Exp 46` & `Exp 46b` (`strict_local_v2_hh.py`):** 32 staggered 5-comp HH cells/word (`8,192` E + `1,024` PV) + AMPA-only `Area 1` fast sensory channel + disynaptic feedforward `g_GABA` (`W_inh_fast >= 0` trained by neuron-private Vogels–Sprekeler inhibitory plasticity):
  - `C0_gaba` (Fast AMPA + `g_GABA`): `39.75 PPL` (`act = 24.55`, `T1 = 23.10%` matching `MKN-2`'s `23.11%`).
  - **`C2_gaba` (Fast + `g_GABA` + Gentle NMDA + `I_CAN`, 3ep):** **`33.66 PPL`** (`act = 22.45`, `Z0 = 8.8%`, `T1 = 24.64%`, `T5 = 50.42%`, `Pron = 76.9%`) — **beats `MKN-2` (`35.30`) at `p = 1.000`** (`ΔNLL = -0.0476`, 1,000/1,000 paired story bootstrap resamples).
- **`Exp 47` (`strict_local_v3_hh.py`):** 12,096 continuous HH/PV neurons adding pre-existing GluN2A (`35 ms`) NMDA trace + `2,048` ultra-sparse unsupervised 2-spine `L2/3` coincidence HH neurons (physical 2-comp HH AND-gate, zero signal from `L5`) targeting `MKN-3` (`31.12 PPL`).
