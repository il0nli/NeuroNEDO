# hh-cortex-lm

A fresh, biophysically faithful **2-compartment Hodgkin–Huxley (HH)** spiking cortical architecture for language memory and prediction on Apple Silicon (MLX + fused Metal kernels).

## Design Philosophy
1. **Speed without cheating the biophysics (Step 1):** Fuse multi-step Rush–Larsen exponential Euler + 1D voltage lookup tables + event-driven sparse CSR spike fanout inside single `mx.fast.metal_kernel` dispatches, verified 1-to-1 against `float64` RK4 (`dt = 0.01 ms`).
2. **Unified neuron model across specialized areas (Step 2):**
   - **One excitatory cell class:** 2-compartment cortical RS HH (Traub–Miles / Pospischil soma + coupled NMDA/AMPA/GABA/$I_{\text{CAN}}$ dendrite with physical bAPs).
   - **One inhibitory cell class:** Wang–Buzsáki (1996) fast-spiking PV HH interneuron.
   - **Specialized areas via biophysics & wiring, not ad-hoc algorithms:**
     - **STM Context Area (PFC-like):** Balanced E/PV with slow NMDA ($\tau \approx 500\text{ ms}$), $50\times$-slowed Vogels `PV->E` homeostasis, and astrocyte adenosine runaway brake ($>15\text{ Hz}$).
     - **STM Item/Episodic Memory Area (EC-V / CA3-like):** Same 2-comp HH cell with $g_{\text{CAN}} > 0$ (heterogeneous $5\text{–}60\text{ s}$ fades), excitability-based allocation, and Tsodyks–Markram output STP.
     - **LTM Semantic/Prediction Area (Cortical L2/3-like):** Same 2-comp HH cell ($g_{\text{CAN}} = 0$) with bottom-up sensory input to soma and $\sim 20\text{ ms}$ axonally delayed STM + previous-word context to dendrite.
3. **Head-to-head strictly local plasticity comparison:**
   - **Arm A:** 2-compartment voltage dendritic prediction (Clopath 2010 / Urbanczik–Senn 2014, Dale-constrained $w \ge 0$) + slow Vogels inhibitory STDP.
   - **Arm B:** bAP-segregated 2-compartment calcium plasticity (NMDA low-threshold LTD vs. real bAP + VGCC high-threshold LTP, Graupner–Brunel 2012).
   - **Control:** Plain pairwise STDP (saturation baseline).

## Quick Start
```bash
# Step 1: Verify float64 RK4 parity & Metal kernel throughput
PYTHONPATH=src .venv/bin/python benchmarks/bench_hh_solvers.py

# Step 2: Run unified HH STM/LTM + plasticity comparison
PYTHONPATH=src .venv/bin/python experiments/exp01_stm_ltm_plasticity.py
```

See `docs/BENCHMARKS.md` for Step 1 pre-registered pass/fail criteria and results, and `docs/EVIDENCE.md` for Step 2 experimental results and modeling ledger.
