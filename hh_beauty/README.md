> **hh_beauty** is our working copy of this repo (hh-cortex-lm), with added experiments. The newest work is in `plausible43/`: weight-transport-free feedback for Exp 43, including the full-size FULL_W1 / FULL_W1birth runs (`plausible43/logs/FULL_*.log`, `plausible43/results/run43w_FULL_*.json`), and calcium plasticity. See `plausible43/README.md`.

# hh-cortex-lm

A biophysically faithful, **4-area multi-compartment Hodgkin–Huxley (HH) + Wang–Buzsáki PV + Astrocyte** spiking cortical language model on Apple Silicon (MLX + fused Metal kernels saturating all 20 GPU cores).

## Core Architecture (Zero Backprop, Zero Softmax, Zero Learned Embeddings)
Every neuron across all 4 cortical areas continuously integrates Traub–Miles/Pospischil HH + $\text{Mg}^{2+}$-NMDA ODEs at `dt = 0.10 ms` (verified against `float64` RK4 `dt = 0.01 ms` and invariant at `dt = 0.05 ms`) throughout every `200 ms` word trial with strict zero-lookahead causality and Dale's Law ($w \ge 0$):

1. **Area 1 — STM Context (`2,000` 2-comp HH/PV + astrocytes):** Slow-NMDA ($\tau = 500\text{ ms}$) balanced recurrent attractors + $50\times$-slowed Vogels `PV->E` homeostasis (`64` sub-assembly channels).
2. **Area 2 — STM Item / Episodic Memory (`1,000` 2-comp HH/PV + astrocytes):** Heterogeneous $I_{\text{CAN}}$ ($5\text{–}60\text{ s}$ persistent currents), Tsodyks–Markram STP, and story-timescale (`15 s`) habituation (`32` channels).
3. **Area 3 — LTM Prediction (`40` Minicolumns = `2,560` 11-comp 10-branch HH pyramidal + `640` PV HH + astrocytes = `25,600` active $\text{Mg}^{2+}$-NMDA dendritic branches):**
   - **Basal (`0..3`):** proximal high-conductance (`g_sd = 0.080`) `w_{t-1}` bigram dendrites (`Corr(W, P_true) = 0.908`).
   - **Oblique (`4..7`):** `w_{t-2}` / Area-4 conjunctive trigram dendrites (`g_sd = 0.050`).
   - **Apical Tuft (`8..9`):** silent-synapse Dual-STM context/episodic dendrites (`g_sd = 0.035`).
   - **Learning:** Strictly local Payeur et al. (2021) somatic burst-gated (`teach_spk >= 4..5`) zone-segregated residual Urbanczik–Senn plasticity + intrinsic somatic excitability (`i_exc`, Zhang & Linden 2003) + tripartite astrocyte adenosine/TNF-$\alpha$/D-serine regulation.
4. **Area 4 — Layer-2/3 Rigotti (2013) Nonlinear Mixed-Selectivity Conjunctive HH (`256` 2-comp HH + `64` PV):** Strict biophysical NMDA AND-gate coincidence detectors (`0.00 Hz` on 0 or 1 input, `45.0 Hz` on coincident `w_{t-2} AND w_{t-1}`).

**Total scale:** **`6,520` continuous HH/PV neurons & `25,600` active NMDA branches running at `91–101 words/sec` (`~20×` real time) on Apple M5 Pro GPU.**

## Headline Results (TinyStories, `vocab = 256`, `<unk>` excluded)
| Milestone | Scale | Top-1 | Top-5 | MRR | Zero-Softmax LinPPL | Calib SmRt / LogRt PPL | Pronoun | Returning NameAUC | Speed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Exp 01** (`1-br` NoSTM, `6k`) | 3,640 HH | 10.12% | 27.88% | 0.181 | 191.30 | — | 43.1% | 61.8% | 175 w/s |
| **Exp 06** (`20mc` 10-br NoSTM, `16k`) | 4,600 HH | 14.22% | 29.15% | 0.217 | 161.48 | 130.12 | 58.3% | 76.2% | 97 w/s |
| **Exp 10** (`40mc` 3-Area `+STM`, `16k`) | 6,200 HH | 24.91% | 46.04% | 0.350 | 59.99 | 73.43 / 59.12 | 47.4% | 81.2% | 100 w/s |
| **Exp 11** (`40mc` 4-Area Conj `+STM`, `16k`) | 6,520 HH | **27.53%** | 44.13% | 0.356 | 64.60 | 74.76 / 62.52 | 52.6% | 72.9% | 91 w/s |
| **Exp 10** (`40mc` 3-Area `+STM`, `50k`) | 6,200 HH | 25.59% | **46.72%** | **0.357** | **57.75** | 67.91 / **55.78** | **66.6%** | 89.2% | 99 w/s |
| **Exp 11** (`40mc` 4-Area Conj `+STM`, `50k`) | **6,520 HH** | 24.54% | 45.72% | 0.352 | 57.90 | **60.26** / 56.34 | 47.5% | **96.4%** | 91 w/s |
| *Exact Ceilings (`50k/2.5k`)* | *Unigram / Bigram+Uni* | *— / 27.39%* | *— / 54.38%* | — | *111.95 / 25.58* | — | — | — | — |

## Quick Start
```bash
# Step 1: Verify float64 RK4 parity & Metal kernel throughput
PYTHONPATH=src .venv/bin/python benchmarks/bench_hh_solvers.py

# Step 2 (Flagship 3-Area 50k +STM vs NoSTM + autoregressive HH prose):
PYTHONPATH=src:. .venv/bin/python experiments/exp10_thermometer_stm_16k.py --mode scale50k

# Step 2 (Flagship 4-Area Conjunctive L2/3 HH 50k +STM + autoregressive HH prose):
PYTHONPATH=src:. .venv/bin/python experiments/exp11_4area_conjunctive_hh.py --scale50k
```

See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for Step 1 `float64` RK4 parity results and [docs/EVIDENCE.md](docs/EVIDENCE.md) for the complete Step 2 experimental progression (Exp 01–Exp 11) and modeling ledger.
