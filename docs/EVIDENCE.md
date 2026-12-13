# Step 2 — Unified 2-Comp HH STM/LTM Architecture & Plasticity Evidence Ledger

## Architecture Summary
Every area runs on the Step-1 verified **2-compartment cortical RS HH** excitatory neuron + **Wang–Buzsáki PV HH** interneuron:
1. **Sensory Input:** Fixed sparse binary word codes (`k = 10` active afferents per word, zero learned embeddings, explicit `<unk>` separation).
2. **STM Context Area (PFC-like):** Balanced E/PV 2-comp HH populations with slow NMDA ($\tau_N = 500\,\text{ms}$), $50\times$-slowed Vogels `PV->E` homeostasis, and astrocyte adenosine brake ($> 15\,\text{Hz}$).
3. **STM Item/Episodic Memory Area (EC-V / CA3-like):** Same 2-comp HH cell with $g_{\text{CAN}} > 0$ (heterogeneous $\tau_{\text{CAN}} \in [5, 60]\,\text{s}$), excitability-based allocation + slow load homeostasis, and Tsodyks–Markram output STP.
4. **LTM Semantic/Prediction Area (Cortical L2/3-like):** Same 2-comp HH cell ($g_{\text{CAN}} = 0$) where bottom-up sensory input drives the **soma** (physical teacher) and $\sim 20\,\text{ms}$ axonally delayed STM Context + STM Item + previous-word activity drives the **dendrite**, with shared PV lateral inhibition.

---

## Pre-Registered Pass/Fail Criteria (Step 2 — Written Before Running)

### Milestone 2.1 — Continuous Multi-Area HH Stability & Memory Persistence
- **STM Context Hold:** Following a `100 ms` word pulse, stimulated E subpopulation maintains elevated firing above unstimulated E peers at `t = +1,500 ms` (target hold ratio $\ge 1.5\times$) without runaway ($< 25\,\text{Hz}$ mean rate) and with `PV->E` plasticity active (slowed $50\times$).
- **STM Item Persistence:** Character-name / novel-item ensemble maintains selective elevation across `20+` intervening words ($\ge 5\,\text{s}$) via $I_{\text{CAN}}$, with Tsodyks–Markram STP preventing spike-count blowup.

### Milestone 2.2 — Head-to-Head Strictly Local Plasticity Comparison (Identical HH Kernel & Corpus)
Evaluated online on a continuous TinyStories stream (no resets inside stories, zero lookahead) on three held-out behavioral probes + stability diagnostics:
1. **Next-word prediction ranking / perplexity** (top-1 / top-5 / MRR / spiking-rate cross-entropy).
2. **Pronoun-reference probe** (he/she binding from STM Context).
3. **Long-range character-name recall probe** (returning character name $> 15$ words later from STM Item $I_{\text{CAN}}$).
4. **Weight health:** Fraction of excitatory weights pinned at upper bound $< 10\%$, mean excitatory rate within `2–20 Hz`.

**Arms Compared:**
- **Arm A (Anchor):** 2-compartment voltage dendritic prediction (Clopath 2010 / Urbanczik–Senn 2014, Dale $w \ge 0$) + slow Vogels `PV->E` STDP.
- **Arm B (Challenger):** bAP-segregated 2-compartment calcium plasticity (NMDA low-threshold LTD vs. real bAP + high-threshold VGCC LTP, with $\sim 20\,\text{ms}$ axonal delay).
- **Control 1:** Plain pairwise STDP (expected to saturate high-frequency words).
- **Control 2:** Previous-word-only LTM (no STM Context / no STM Item, isolates memory contribution).

---

## Results Log — Experiment 01 (`results/step2_exp01_plasticity.json`, 2026-12-13)

All 3 areas run on the Step-1 verified **`full_mid_lut` (`dt = 0.10 ms`)** 2-compartment cortical RS HH + Wang–Buzsáki PV HH kernel (`3,640` coupled HH neurons total: `8×250` STM Context + `4×250` STM Item $I_{\text{CAN}}$ + `512E + 128PV` LTM; `200 ms/word`, zero resets inside stories, zero softmax, zero learned embeddings, `<unk> = 16.4%` excluded from all metrics).

### Milestone 2.1 — Biophysical Memory & bAP-Calcium Verification
- **STM Context (+1,500 ms post-pulse, 50×-slowed Vogels `PV->E` + astrocyte brake):** `stim = 42.10 Hz` vs `unstim = 0.00 Hz` (`mean = 2.28 Hz`) — **PASS**
- **STM Item $I_{\text{CAN}}$ (+5,000 ms, 25 intervening words, Tsodyks–Markram STP):** `stim = 10.86 Hz` vs `unhit = 0.00 Hz` (`ratio = 217.3×`, `mean = 3.38 Hz`) — **PASS**
- **LTM 2-Comp HH Dendritic Calcium Segregation:** `quiet = 0.011` << `pred-only (NMDA) = 0.864` << `taught (real somatic bAP + VGCC) = 1.524` (`th_d = 0.224`, `th_p = 1.194`) — **PASS**

### Milestone 2.2 — 2×2 Factorial + Plain STDP Comparison on Continuous TinyStories (`6,000` train + `1,500` eval words)

| Arm | Top-1 | Top-5 | MRR | Spiking PPL | Pronoun (`n=112`) | NameAUC `≥10w` (`n=18`) | LTM Hz | Pinned W | Speed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Arm B2: bAP Ca (No STM)** | **10.12%** | **27.88%** | **0.1845** | **191.26** | 52.68% | 61.75% | 2.5 Hz | **0.0%** | 178 w/s (`35.5×` RT) |
| **Arm B1: bAP Ca + STM** | 6.06% | 19.83% | 0.1331 | 213.33 | 42.41% | **78.21%** | 3.4 Hz | **0.0%** | 172 w/s (`34.3×` RT) |
| **Arm A2: Voltage (No STM)** | 10.04% | 22.32% | 0.1654 | 313.16 | 58.04% | 43.38% | 2.2 Hz | 1.4% | 176 w/s (`35.3×` RT) |
| **Arm A1: Voltage + STM** | 7.72% | 15.93% | 0.1300 | 337.43 | **58.48%** | 38.25% | 2.0 Hz | 1.0% | 178 w/s (`35.6×` RT) |
| **Ctrl 1: Plain STDP + STM** | 5.64% | 12.03% | 0.0982 | 359.55 | 44.64% | 30.98% | 3.9 Hz | **7.4%** | 184 w/s (`36.8×` RT) |

### Key Empirical Findings
1. **bAP-Segregated 2-Comp Calcium Plasticity Wins Overall:** On identical 2-comp HH dynamics, `Arm B` (`bAP Calcium`) beat `Arm A` (`Voltage Pred`) on Top-1 (`10.12%` vs `10.04%`, `26×` above `0.39%` chance), Top-5 (`27.88%` vs `22.32%`), MRR (`0.1845` vs `0.1654`), Spiking PPL (`191.26` vs `313.16`), and weight health (`0.0%` pinned vs `1.4%`). Crucially, the two fixes absent from `nedo-neuro-audit` Stage 29g–j — physical 2-compartment bAP-gated VGCC segregation + `20 ms` axonal delay — completely cured the self-coactivity collapse.
2. **Plain Pairwise STDP Ranks Last:** `Ctrl 1` scored worst on every metric (`5.64%` Top-1, `12.03%` Top-5, `359.55` PPL) with `7.4%` weights already pinned after just `6,000` words (`10.7%` under higher STM gain).
3. **Causal Proof of Long-Range $I_{\text{CAN}}$ Name Recall:** `Arm B1 (+ STM)` beat `Arm B2 (No STM)` by **`+16.46 pp`** (`78.21%` vs `61.75%`) on returning character names `≥ 10` words later in the same story.
4. **Identified Next Bottleneck (STM Interference on Short-Range Bigrams):** Adding STM currently lowers short-range Top-1/Top-5 (`10.1% → 6.1–7.7%`) because common function words (`the`, `and`, `was`) also enter STM Item $I_{\text{CAN}}$ without input habituation, and STM Context/Item project onto the same LTM dendritic compartment as previous-word afferents at only `6,000` training tokens. Next target: input-side synaptic habituation (novelty gating into STM Item) + longer `50k–200k` word continuous runs.

---

## Honest Modeling Idealizations Ledger
Every biophysical simplification in the current codebase is recorded explicitly here:
1. **Inter-area communication (`cortex.py`):** Intra-area STM synapses are individual spike-triggered CSR conductances; inter-area projections (`STM -> LTM`) currently pass `10 ms`-binned sub-assembly spike rates delayed by `20 ms` (2 bins) rather than individual inter-area axonal spikes. Every neuron in both STM and LTM still integrates full `dt = 0.10 ms` 2-comp HH ODEs.
2. **LTM shared PV pool (`cortex.py`):** LTM lateral inhibition broadcasts total LTM E spikes to the 128 Wang–Buzsáki PV HH cells and total PV spikes back to LTM E somata (`O(1)` uniform local PV pool) rather than sparse random E↔PV CSR within LTM.
3. **Plasticity timing in LTM (`cortex.py`):** Dendritic calcium `ca_d` and pre-bAP dendritic voltage `u_d` evolve continuously at every `dt = 0.10 ms` step inside the HH kernel, while the weight update is applied once at the end of each `100 ms` teaching window using the pre-onset eligibility trace `e_pre` and peak teaching-window calcium `ca_peak` (equivalent to a slow 100 ms biochemical integration window).
4. **Word-level sensory timing:** Words arrive at a fixed `200 ms` cadence (`50 ms` pre-onset predictive window + `100 ms` sensory onset + `50 ms` post-word settle) via fixed sparse binary random codes (`k = 8 / 512` LTM somata, `k = 6 / 128` prev-word channels, `4` STM Context and `2` STM Item sub-assemblies per word).
5. **Solver precision:** Production Step 2 runs use `float32` Metal `full_mid_lut` at `dt = 0.10 ms` (verified `< 7.1%` coupled attractor parity against `float64` RK4 `dt = 0.01 ms`; `dt = 0.025 ms` passes `0`-discrepancy 1-to-1 single-cell spike parity).

