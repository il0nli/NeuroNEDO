# plausible43: plausible feedback and calcium plasticity for Exp 43

A separate copy of Exp 43 (`bac_q6_hh_cortex.py`, the sub-10-perplexity run). It replaces weight transport and tests calcium-based plasticity. Nothing outside this folder is changed.

- **Code:** `hh_cortex_lm/p43_cortex.py`, `p43w_cortex.py` and `p43c_cortex.py`, with runners `experiments/run43p.py`, `run43w.py` and `run43c.py`.
- **Pre-registered bars and predictions:** `PREREG.md`, Amendments 1–8.
- **Analysis of the original's weight-transport paths:** `ANALYSIS_exp43_transport.md`.

Run from this folder with `PYTHONPATH=.` and a `data/` link to `../data`, for example:
`PYTHONPATH=. python -m experiments.run43w --tag X --fb-mode kp --bw-mode kp`

## Results (P2 = HH-only validation perplexity, 20k-word split)

**300k words, H = 512.** The exact-copy reference scores 17.67 (their own run: 17.63).

| Arm | What changes | P2 |
|---|---|---|
| R | exact copy | 17.67 |
| C | readout feedback: random start + same local update (Kolen-Pollack, no decay) | 17.04 (seed 33: 17.20, vs. R 17.65) |
| D | C + sleep mirroring | 17.35 |
| E | D + noisy, unequal feedback rates | 17.25 |
| W1 | both feedback pathways Kolen-Pollack, no copying anywhere | **16.99** |
| W2 | W1 + sleep on both | 17.18 |
| W3 | W2 + noisy rates | 17.26 |
| B | readout feedback random and fixed (feedback alignment) | 22.04 |
| G1 | climbing-fibre all-or-none kick | 23.06 |
| A | word features frozen | 26.95 |
| K wired | same strength for all synapses, random wiring, at 0.1× / 0.5× / 0.9× birth size | 18.67 / 17.34 / 16.90 |
| ABS | every synapse born at exactly 0.1 / 0.5 / 0.9 | 206.82 / 223.20 / 223.68 (symmetry never breaks) |
| CONT_W1 | feedback enters the same ongoing cell (late − early firing) | 20.08 |
| CONT_G | CONT_W1 with the echo's global gain | 19.89 |
| CA4 | calcium rule on input → hidden only; feedback on soma / each compartment / apical | 36.39 / 37.83 / 33.05 |

**Full size, their sub-10 settings** (2.5M words × 3 epochs, H = 1536, 48 readers):

| Run | Epoch 1 | Epoch 2 |
|---|---|---|
| Their exact copy | 10.71 | 9.48 |
| FULL_W1 (no copying, harsh random feedback start) | 11.50 | 10.59 |
| FULL_W1birth (no copying, feedback born at forward birth size) | **10.71** | running |

## Calcium plasticity

- **Single-synapse theory** (`theory/calcium_*.py`): with the HH compartment, glutamate (70 ms), a voltage-tracking NMDA factor (rise 1 ms, relax 15 ms), calcium (25 ms) and two enzymes, the model shows STDP, NMDA-dependent LTP, pairing LTD and PTP.
- **Explainer** with every parameter: `explainer/calcium.html`.
- **Full-calcium network** (`p43c`): in progress.
