# Pre-registration: plausible feedback for hh-cortex Exp 43 (written 2026-12-24, before the arm runs)

What is tested: a copy of hh-cortex Exp 43 (code unchanged except switches in `hh_cortex_lm/p43_cortex.py`).
Their 300k proof settings: H=512, feat=128, 32 readers, 1 epoch, vleak 3.5e5, use_ind off. Score: P2 (HH pool alone)
perplexity on their 20k-word validation split. Exactly one pathway changes per arm.

Reference R (their code, reproduced 2026-12-24): **P2 17.67** (their own run with the final code: 17.63).
Equivalence check: `p43_cortex` with all switches off must give 17.67 ± 0.05.

**Pass bar for a plausible arm: P2 ≤ 18.55 (within 5% of R).**

| Arm | Change | Predicted P2 | Predicted alignment cos(B, Q) at end |
|---|---|---|---|
| A | word-feature table E frozen (removes the hidden→input feedback pathway) | 18.5–20.5 | 1.0 |
| B | readout feedback random, fixed (feedback alignment), RMS = trained Q RMS (0.065) | 23–27 | < 0.2 |
| C | random start (RMS 0.065) + same local update as Q (Kolen-Pollack, no decay) | 19–21 | ≈ 0.7 |
| D | C + sleep mirroring: every 8 steps, 32 noise samples (σ 0.3), dB = η(y−ȳ)x − λB, λ = 0.004/bout, η = 0.6 | ≤ 18.55 (pass) | ≥ 0.85 |
| E | D + each feedback synapse has its own fixed rate (log-normal sd 0.5) and 30% per-step noise | within 5% of D | ≥ 0.8 |
| G1 | climbing-fibre teaching: when the summed feedback current arriving at a hidden cell crosses a running threshold (apical plateau threshold, or equivalently a dedicated olive-like teacher cell), the cell gets one strong all-or-none depolarising kick (~15% of cells/word, apical one-sided), on exact feedback | 18.5–21 (graded size information is lost) | 1.0 |
| G2 | G1 on the best plausible feedback (D or E) | ≈ G1 + (D − R) | as D |

Theory behind D (`theory/sleep_surrogate.py`, using R's trained Q):
- Steady-state alignment is about 1/√(1 + H/N_eff), where N_eff = 1/λ samples.
- With N_eff = 8000 and H = 512 this is about 0.89, reached after about 16k samples. The run gives about 38k.
- Real L5 slope at baseline: about 5 spikes per unit of drive, and 5% of output cells are flat there.

At full size (H = 1536) the same alignment needs about 3× more sleep samples.

## Amendment 1 (2026-12-24, before the runs): hidden→input feedback (BWb, BWa)
Measured on R before running:
- In the original, BW starts at zero while W starts random. So BW mirrors only W's *learned changes*.
- The cosine between BW and W in R is therefore not 1: 0.962 basal, 0.948 apical.
- HH slope: about 1.0 for basal and about 0.36 for apical (per unit drive, at input noise σ = 0.1).
- Trained weight RMS: Wb 0.050, Wa 0.043.

Sleep settings, from theory:
- σ_u = 0.1, 64 samples every 8 steps, λ = 0.004 per bout (N_eff = 16k samples).
- η_b = λ/(σ²·slope_b) = 0.4 and η_a = 1.1.
- Predicted steady cosine is about 1/√(1 + 1792/16000) ≈ 0.95, minus spike-count quantisation.

| Arm | Change | Predicted P2 |
|---|---|---|
| W0 | BQ exact; BW random start (RMS = W RMS) + same local update | 17.5–19.5 |
| W1 | BQ and BW both random start + local update (no copying anywhere) | ≈ W0 − 0.5 (C beat R) |
| W2 | W1 + sleep on both (BQ as arm D; BW as above) | ≤ 18.55 (pass) |
| W3 | W2 + per-synapse rates (log-normal sd 0.5) + 30% noise on both | within 5% of W2 |

## Amendment 2 (2026-12-24, before the run): full-size test of the best no-copy arm
Settings are their sub-10 run's exactly: 2.5M words × 3 epochs, H = 1536, feat = 192, 48 readers, vleak 5e5, lr_mult 1.15, no induction head.
Reference: their exact-copy run on the same split, **P2 by epoch 10.71 / 9.48 / 9.86 (best 9.48)**. Our copy reproduced their 300k result to within 0.02, so it is not re-run.

The arm is whichever of W1, W2 and W3 scores best at 300k. Its sizes are rescaled from their full-size trained weights (read only):
- Random feedback starts as strong as the trained forward weights: BQ RMS 0.165, BWb 0.131, BWa 0.149.
- If it uses sleep, the noise is scaled so the drive spread matches the 300k runs:
  - readout: σ_h = 0.07, λ = 0.00133/bout (N_eff 24k), η = 3.5;
  - input: σ_u = 0.035, λ = 0.002/bout (N_eff 32k), η_b = 1.6, η_a = 4.5.

**Pass bar: best-epoch P2 ≤ 9.95 (within 5% of 9.48).**
Prediction: 9.2–9.9. At 300k the no-copy arms matched or beat the exact copy by 0.5–0.7.
The risk is that at this size alignment matters more, which is the case sleep exists for.

## Amendment 3 (2026-12-24, before the run): full size, feedback born like forward synapses
Same as Amendment 2 (W1: random start + local update on both feedback pathways, no sleep), with one change. Every feedback synapse is born like the forward input synapses:
- independent Dale pairs, each uniform(0, 1.4/√fan-in): BQ uses fan-in H, BWb/BWa use fan-in DU;
- net RMS is about 0.015 for BQ and 0.011 for BWb/BWa, against 0.165/0.13 in Amendment 2.

Forward synapses are unchanged from their code. Online per-word scores are logged.

| | Prediction |
|---|---|
| Readout alignment | > 0.9 within the first epoch |
| BW alignment | rises as the learned changes outgrow the forward synapses' own random birth values |
| Best-epoch P2 | ≤ 9.95 (pass); no worse than Amendment 2's run |

It may run in parallel with Amendment 2's run on the same GPU, which affects speed only.

## Amendment 4 (2026-12-24, before the runs): all synapses born with the same strength (300k, W1 settings)
Strength = c × the layer's normal birth size (1.4/√fan-in; 0.1 for the word-feature table), with c ∈ {0.1, 0.5, 0.9}.
- **Identical:** every synapse is the same. Zero-start synapses in the original (readout, recurrence, story) stay zero.
- **Wired:** each connection exists with probability 0.5 and is excitatory or inhibitory at random; every existing synapse has strength c × s.

Both feedback pathways use the same rule and the W1 local update (no sleep).

Theory check (`theory/symmetry_check.py`, 6k words):
- identical → spread between hidden cells' weights 1e-8 (all cells copies);
- wired → spread 0.016.

| Version | Predicted P2 |
|---|---|
| Identical | collapse, far above the 18.55 bar, for every c: the network acts as one hidden cell |
| Wired | near W1 (16.99) for c = 0.5–0.9; c = 0.1 may be slower to start (weak drive), within 10% |

These runs share the GPU with the two full-size runs.

## Amendment 5 (2026-12-24, before the run): continuous feedback in the same ongoing cell
Window 1 (prediction) is unchanged: forward drive from rest, 30 ms, bit-identical to the original forward kernels, with the final membrane state of every unit saved.
Window 2 (feedback):
- The same units continue from that state for 30 ms with forward drive plus the feedback current. No reset, no side simulations.
- Feedback size is set by a per-cell homeostatic gain (each cell's own running RMS of its feedback input). This replaces the global normalisation.
- Learning signal = (late − early firing of the same cell) / gain.
- Everything else is as in W1 (both feedback pathways: random start + local update, no sleep).

Theory:
- `theory/continuous_feedback.py` (CPU HH): late − early correlates 0.91 with the true slope × nudge (echo 0.98). The no-feedback drift has SD 0.08 against a signal SD of 0.8.
- Kernel check: correlation with the echo is 0.92 for basal and 0.92 for apical.

**Bar: P2 ≤ 17.84 (within 5% of W1's 16.99).** Prediction: 17.0–17.8.

## Amendment 6 (2026-12-24): every synapse born at exactly the same absolute weight
This replaces the queued "identical, c × birth size" runs; the random-wiring relative runs continue.
Every synapse, forward and feedback (word features, basal, apical, recurrence, story, readout, and all feedback), is born at net weight c ∈ {0.1, 0.5, 0.9}, with the excitatory half = c and the inhibitory half = 0. Biases keep their original values. W1 settings otherwise.

Seconds check of the first word, at every c:
- every hidden cell is driven to its maximum rate (1.25), and the spread across cells is 0;
- the readout drive is the same for all words (spread < 1e-4).

**Prediction: collapse at all three values, far above the 18.55 bar.** The cells start saturated and identical, and the symmetry check shows identical cells stay identical under learning.

## Amendment 7 (2026-12-24): continuous feedback, diagnosis
CONT_W1 scored 20.08 against the 17.84 bar (**fail**).
Diagnostic arm CONT_G: the same continuous cells, but with the echo's original global feedback gain instead of the per-cell gain.
- If CONT_G scores ≈ 17, the per-cell gain caused the loss.
- If CONT_G scores ≈ 20, the continuous cells themselves did (adapted state, one-sided late − early difference).

## Amendment 8 (2026-12-24): calcium network, feedback synapses with high maximum NMDA factor (user's design)
Feedback synapses are ordinary synapses whose maximum NMDA factor is 10× higher. They are driven by the output neurons' actual firing: prediction in window 1, and after the real next word arrives in window 2.
- One shared calcium per cell; one fixed pair of thresholds for all cells, set from early zero-learning calcium.
- Calcium time bins of 2 ms; influx scale κ = 0.001.
- Input → hidden synapses use the calcium rule; everything else is as W1.

16k-word smoke tests (alignment of calcium dW with the error direction):
- soma +0.32, compartment +0.31, apical +0.11;
- Hebbian component 0.43–0.49.

Runs: CA4_soma, CA4_dend, CA4_apical at 300k. Reference: W1 16.99.
Prediction: clearly worse than W1 (≈ 25–40). Soma and compartment better than apical.
