# hh-cortex-lm — Scientific & Engineering Contract

## 1. Mission
Build a fast, biophysically faithful **2-compartment Hodgkin–Huxley (HH)** multi-area spiking cortical system on Apple Silicon Metal, with unified neuron dynamics across specialized Short-Term Memory (STM) and Long-Term Memory (LTM) areas and strictly local, biologically plausible plasticity rules.

## 2. Non-Negotiable Biological Invariants
Biological faithfulness always outranks benchmark scores. Every experiment must uphold:
1. **True HH Dynamics:** Every excitatory neuron across all areas uses the same 2-compartment HH model (Traub–Miles / Pospischil cortical RS soma + active NMDA/AMPA/GABA/$I_{\text{CAN}}$ dendrite with physical axial coupling $g_{\text{ax}}$ producing real back-propagating action potentials). Every fast-spiking inhibitory interneuron uses Wang–Buzsáki (1996) HH dynamics. No silent algebraic `topk`, rate-unit stand-ins, or surrogate ML shortcuts inside spiking claims.
2. **Strictly Local Plasticity:** Synapse $w_{ij}$ may update using ONLY local pre-synaptic activity/traces, post-synaptic dendritic/somatic voltage or calcium, and diffuse physiological neuromodulators (e.g., global surprise/ACh/DA scalar or local astrocyte rate). ZERO backprop/BPTT, ZERO weight transport, ZERO Adam/RMSProp-in-disguise, ZERO softmax-in-disguise.
3. **Dale's Law:** Excitatory synapses stay non-negative ($w \ge 0$); inhibitory synapses stay non-negative conductance ($g_{\text{GABA}} \ge 0$, reversing at $E_{\text{GABA}} = -75\text{ mV}$).
4. **Continuous Real-Time Stream:** No state resets between queries inside a story/stream; no lookahead or answer leaks; no token-indexed lookup tables posing as neural memory.
5. **Pre-Registration & Solver Verification:**
   - Every solver optimization must pass 1-to-1 spike-timing parity ($\le 1.0\text{ ms}$, zero extra/missing spikes) against exact `float64` RK4 (`dt = 0.01 ms`) before being used in any circuit experiment.
   - Pass/fail criteria for every benchmark and experiment must be recorded in `docs/BENCHMARKS.md` or `docs/EVIDENCE.md` *before* running the experiment.
   - Run heavy GPU/CPU benchmarks serially on Apple Silicon so timings are clean and reproducible.

## 3. Workspace & Commands
- Python environment: `.venv/bin/python` (MLX on Metal GPU + NumPy)
- Corpus: `data/tinystories/`
- Step 1 solver benchmark:
  `PYTHONPATH=src .venv/bin/python benchmarks/bench_hh_solvers.py`
- Step 2 STM/LTM + plasticity comparison:
  `PYTHONPATH=src .venv/bin/python experiments/exp01_stm_ltm_plasticity.py`
- Post-run error diagnosis / second-opinion audit (optional): GPT 6.3 on high effort is available via `codex` / `prime-agent` for post-run failure diagnosis when token quota is available.
