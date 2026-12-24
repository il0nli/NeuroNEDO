# What carries weights backwards in hh-cortex Exp 43 (their sub-10 run), and what can replace it

What this file is: a read-only analysis of hh-cortex-lm's best run
(`results/exp43_bac_q6_H1536_2500k_3ep.json`, code `src/bac_q6_hh_cortex.py`).
It lists every backward path in that exact configuration and matches a plausible replacement to each one.
Nothing in ~/hh-cortex-lm was changed.

## The run itself

- Settings: 2.5M words × 3 epochs, H=1536, feat=192, 48 readers sharing synapses, V=1024, vleak 5e5, lr_mult 1.15. **use_ind = false**, so the induction head was OFF.
- Their HH-only best is **P2 9.48** at epoch 2; epoch 3 overfits to 9.86.
- 8.90 ("Prec-2P") is the HH pool blended with an n-gram table (Pool 1). The blend weight and the K precision constant were both picked on the same 20k validation set the score is reported on.
- max|Q−BQ| = 0.0 every epoch, so the mirror was exact throughout.
- The forward chain:
  - word → E (192-d feature) → 8 word lags + 6 fading traces (u, 2688-d);
  - → basal a_b = Wb·u + Wrec·h_prev + Ws·q_st, and apical a_a = Wa·u + Ws·q_st;
  - → HH basal/apical rates h_b, h_a, with h = h_b·h_a;
  - → L5 z = Q·h + b + story drive → HH L5 rates → divisive normalisation p.
- Output error: e = (1−p) at the target (capped near ceiling rate) and −p at active non-targets.

## Backward paths, one by one

| # | Path | Code | What it does | Who uses it |
|---|---|---|---|---|
| 1 | **BQ** (1024 L5 → 1536 L2/3) | 568–591 | d = e·BQ. BQ starts at 0 and gets the same dQ as Q, so BQ ≡ Qᵀ | dh_b, dh_a → Wb, Wa, cb, ca, **Wrec, Ws** and everything below |
| 2 | **BWb, BWa** (1536 → 2688 inputs) | 598–612 | gu = dh_b·BWb + dh_a·BWa, an exact mirror of Wb/Wa | **only E** (the word-feature table) |
| 3 | **Delay-line credit to E** | 625–640 | gu for lag k is added to the word that sat k steps back. One E row gets credit from 14 positions (8 lags + 6 traces) | E |
| 4 | Two-copy echo | 177–224 | h(+δ) and h(−δ) come from two separate HH runs from rest, at the same moment | dh_b, dh_a |
| 5 | Global echo gain | 575–576 | gb_norm = RMS over **all readers × all cells** | dh_b, dh_a scale |
| 6 | 48 readers, one synapse set | whole loop | Gradients averaged over 48 parallel streams | all |

Parts that are already fine (no change needed):
- BAC gating (basal error × apical rate, apical error × basal rate). Each cell knows both of its compartments, so this is local.
- Wrec is a 1-step update with no BPTT.
- Dale p/m pairs (net = p − m).
- Per-synapse RMSProp history, which is the synapse's own history.

## Replacement matched to each path

**Path 1: BQ, the one that matters most.**
- The update BQ receives, Δ = e_j·h_i, is already local: the feedback synapse from L5 cell j onto L2/3 cell i sees j's error rate and i's activity. That is the Kolen-Pollack rule.
- So the implausible part is not the rule. It is the idealisation:
  - every one of the 1.57M forward pairs has a matching reverse synapse;
  - both synapses start at exactly 0;
  - both get noise-free, identical step sizes.
- Fix:
  - Give BQ a random sparse start and its own noisy rate (honest Kolen-Pollack).
  - Close the remaining gap with **sleep-time mirroring** (Akrout et al. 2019). Offline: noise drives L2/3, L5 answers through Q, and BQ learns Hebbian with decay **on BQ only**.
- Why not decay on both (textbook Kolen-Pollack): decay on Q fights RMSProp's shrinking steps. That is exactly what collapsed our stage 79 test at 2.57M.
- Why not plain feedback alignment: it collapsed in our tests (+47% and +43% ppl). The h_b·h_a sign gating makes direction errors worse.

**Path 2: BWb/BWa.**
- This path only feeds E. Wb, Wa, Wrec and Ws learn from dh_b/dh_a without it.
- Options, cheapest first:
  - (a) freeze E, random or seeded from our local meaning codes; this deletes the path;
  - (b) learn E with a local unsupervised rule (co-occurrence Hebbian);
  - (c) the same Kolen-Pollack + sleep fix as path 1.
- An ablation decides between these.

**Path 3: delay-line credit. Correction (2026-12-24): already eligibility-trace-like.**
- For the 6 fading traces, the credit is spread over past words by the same decay weights the forward trace used. That is exactly an eligibility trace on the E synapse (their own comment calls it the "fading-trace eligibility echo").
- For the 8 exact lags, credit reaches the word k steps back by the same exact-delay memory the forward lag buffer already assumes. That is no new idealisation.
- Our stage 79 does the same thing for its recurrent and input synapses.
- The only non-local part is the error's arrival through the BW mirror, which is path 2. No e-prop is needed.
- Dopamine: neither model has dopamine-gated traces here. A scalar dopamine signal could gate *when* traces are written in, but it cannot carry *which* cell erred.

**Path 4: two-copy echo. Keep it.**
- Every word is simulated from rest, so "two copies at once" and "two phases in a row" give identical numbers.
- It is the cheap alternative to differentiating through spikes.
- Optional speed-up: a one-sided echo that reuses the forward pass as the free phase. That is one nudged run instead of two, roughly halving echo cost, at some loss of accuracy from spike-count rounding.
- Make it sequential, on one cell: a free phase, then a nudged phase, storing the free-phase rate as a trace (Sacramento / GeneRec / EqProp style).
- Numerically it is the same if HH starts from rest each phase.

**Path 5: global gain.**
- Replace it with a per-cell running RMS of that cell's own apical drive (homeostatic apical gain).

**Path 6: 48 readers.**
- This is a speed device, not biology. We already measured 1 vs 16 readers as equivalent on our model (18.91 vs 18.77), so report it rather than change it.

## Test plan (300k words, H=512, ~4 min each on the Mac; their code is MLX/Metal, so it cannot run on the PC without a port)

Reference: their 300k / H512 / 1-epoch P2 runs scored 20.5–26.3. Reproduce one first.

| Arm | Change | Prediction (before running) |
|---|---|---|
| R | exact copy, reproduce | about 20.5 |
| A | freeze E (removes paths 2 and 3) | +5–15% ppl |
| B | BQ fixed random (feedback alignment) | +30–50% (as in our stage 79) |
| C | BQ random start + identical updates (Kolen-Pollack, no decay) | between R and B; the mismatch never shrinks |
| D | C + sleep mirroring on BQ only | within 5% of R; angle(BQ, Qᵀ) < 20° |
| E | D + noisy/unequal BQ rates | within 5% of R |
| F | D + E + per-cell echo gain + e-prop E | **bar: within 5% of R at 300k, then at 2.5M × 1 epoch** |
