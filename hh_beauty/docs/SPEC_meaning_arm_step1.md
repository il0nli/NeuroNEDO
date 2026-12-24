# Meaning arm (JEPA-like), step 1: rate model on real text

Status: pre-registered 2026-12-16, before any number was computed. Approved by the user 2026-12-16. Branch `semantic-hub`.

## Question
Does a meaning arm that LEARNS its predictions beat one whose predictions are fixed at birth (the step-0 hub)? If not, keep the hub.

## Model (rate, one pass over the text, all updates local and online)
- **Cells:** N = 1024, with inhibition letting 51 (5%) fire. Each word w has basal weights B[w], starting from a random code.
- **Code of a word:** the 51 cells with the largest normalised B[w] minus the cell's threshold.
- **Apical input from a neighbour word c** at position p in {-2, -1, +1, +2}, scaled by 1/sqrt(how often c has occurred):
  - variant **F (fixed):** a birth-fixed random tag, 10 cells per (position, word);
  - variant **S (fixed wiring, learned states):** c's current learned code sent through birth-fixed random wiring;
  - variant **J (learned predictions, the JEPA arm):** mix m of (c's code through LEARNED wiring W_p) and (1 - m) of S.
    W_p learns by a covariance rule: pre = c's code, post = the target word's code minus each cell's average rate.
  - Right-hand neighbours (+1, +2) act through a trace: the earlier word's synapses are still tagged when the later word arrives.
- **Burst:** a cell bursts if it wins the competition on basal + g x apical; burst size = its apical drive.
- **Encoder learning:** B[w] gains (burst - that cell's running average burst), with a slow leak.
- **Anti-collapse parts:** (1) subtraction of the running average (rate equivalent of Vogels inhibitory plasticity),
  (2) threshold homeostasis, (3) the frequency scaling above.
- Variant **N:** J with parts 1-3 removed; only the 5% inhibition remains.

## Data
- Train: the first 16k or 80k tokens, vocabulary 256, as in step 0.
- Text after the first 600k characters (3.7M tokens): the last 200k tokens are the probe text; the rest defines true similarity.
- **Payoff probe:** probe-text positions where (w[t-1], w[t]) never occurs in train, but a true top-5 neighbour u of w[t-1] has
  (u, w[t]) in train. No <unk>/<eos>.

## Next-word use
- Each cell learns P(next word | cell fires) by Hebbian association with a presynaptic normaliser; the arm's prediction is the
  average over the current word's 51 cells.
- Word arm stand-in: the interpolated trigram count model (as in the sweep test).
- Joint = (1 - L) x word arm + L x meaning arm. L is fitted for each code on the first half of the probe text, and scored on the
  second half. The same readout is applied to every code, including ATL-96 and exact statistics (top 51 entries kept).

## Tuning
g, leak, birth-code strength and m are tuned on the 16k text only, one seed (100), to maximise T2 AUC; F, S and J share the same grid
for the shared parameters. The 80k results use the chosen values, 5 new seeds (0-4).

## Bars (80k)
- **M1 no collapse:** J's participation ratio (effective number of dimensions across eligible word codes) >= half of F's.
- **M2 better links:** T2 AUC of J exceeds F by >= 0.01 on average, and in at least 4 of 5 seeds.
- **M3 payoff:** joint log-probability on probe positions (scoring half) is higher for J than F; bootstrap over positions of the
  seed-averaged difference, one-sided p < 0.05. Also F and J vs the word arm alone.
- **M4 no harm:** joint perplexity over ALL scoring positions is no worse than the word arm alone.

## Decision
- M1, M2 and M3 pass: learned predictions go to step 2 (spiking).
- Otherwise, if F beats the word arm on the probe: the fixed-prediction hub goes to step 2, and JEPA learning is dropped.
- If neither beats the word arm on the probe: the arm has no next-word payoff at this scale; stop and rethink.

## Reported, no bar
N vs J (are the anti-collapse parts needed?); S (do learned states alone suffice?); F and J with left context only.

## Clarifications (before any number)
- T2 is primary on the graded basal weights, so it is comparable with step 0; T2 on the fired codes is also reported.
- The participation ratio is computed on fired codes (collapse is about what fires).
- ATL-96 keeps 5 of its 96 cells (5%) in the readout. The readout is learned after the codes have settled.
- Grid: g {0.5, 2, 8}, leak {0, 0.003, 0.01}, birth-code strength {0, 0.3, 1}, m {0.3, 0.6, 1}.
- Code check first: on a planted toy language (8 classes x 10 words) F, S and J must each reach AUC > 0.95 for same-class pairs.

## Amendment 1 (2026-12-16; after the toy check, before any real-text number)
- The toy check failed for J as first coded: AUC 0.715, 3 effective dimensions (F 0.998, S 0.980).
- Cause: the predictor's target was the cells that won with the prediction's help, so it learned its own output.
- Fix: the predictor's target is the word-driven (basal-only) state. Encoder learning still uses bursts. This is JEPA's
  stop-gradient. Biological reading: ordinary spikes report the input, bursts report the match with the prediction, and the two
  teach different synapses.
- Toy after the fix, same parameters: J 0.979, 53 dimensions. N still collapses (0.539, 1 dimension).

## Amendment 2 (2026-12-16; AFTER the main test; post hoc, bars set before its numbers)
- **Flaw found in the main test:** random codes gain +3.37 nats on the probe over the word arm, and collapsed codes +3.26. The
  count model leaves almost no probability for unseen pairs, so any smoother looks good. "Beats the word arm" was therefore vacuous.
- **Fix:** word arm = interpolated Kneser-Ney trigram (discount 0.75), the standard strong count model. L on a 0.01 grid.
- **Second readout:** cells fire at graded rates (rectified drive of the 51 winners), because binary firing loses much of F's
  similarity (T2 0.92 graded, 0.74 binary). Each readout is reported for all codes. Same seeds (0-4), same halves.
- **Bars (80k, graded readout):** H1: F beats the Kneser-Ney word arm on the probe. H2: F beats random codes on the probe.
  H3: F beats the word arm on all scoring positions. One-sided bootstrap over positions, p < 0.05 each. J is reported against F.

## Results (semantic/meaning_test_*.log, meaning_kn_*.log; means of 5 seeds)
| 80k | T2 links | Dims | Probe gain over Kneser-Ney (graded) | PPL (Kneser-Ney alone 19.39) |
|---|---|---|---|---|
| exact statistics | 0.984 | 146 | +0.746 | 18.96 |
| **F fixed predictions** | **0.922** | 163 | **+0.556** | 19.11 |
| S fixed wiring, learned states | 0.838 | 65 | - | - |
| J learned predictions | 0.845 | 100 | +0.520 | 19.15 |
| N no anti-collapse parts | 0.559 | 1.5 | - | - |
| ATL-96 | 0.789 | 51 | +0.490 | 19.13 |
| random codes | 0.507 | 204 | +0.439 | 19.20 |
| plain bigram, no sharing | - | - | -0.288 | 18.95 |

- **M1 PASS. M2 FAIL** (J - F = -0.076; J lower in 5/5 seeds; 16k: -0.098). **M3 FAIL** (J - F = -0.018 nats; -0.036 with the strong
  baseline). M4 PASS, but against the weak baseline.
- **H1, H2, H3 PASS** at 80k; same pattern at 16k.
- **Decision per the pre-registered rule: the fixed-prediction hub goes to step 2; prediction does not reshape the word codes.**

### Reading
- S loses as much as J, so the damage comes from using learned states as context (they blur the codes), not from the learned wiring.
- N collapses to 1.5 dimensions with every word on the same cell: inhibition alone does not prevent collapse.
- Most of F's probe gain is generic smoothing: random codes give +0.44 of its +0.56. The part due to meaning is +0.117 nats at
  80k and +0.158 at 16k, i.e. 38% and 41% of what exact statistics add over random codes.
- **H3 is not evidence of meaning:** at 80k a plain bigram mix improves overall PPL more (18.95) than F (19.11).
- **Ceiling:** even codes built from the reference text only reach 18.86 at 80k. Perplexity with a 256-word vocabulary barely
  rewards a meaning arm, so it should be judged on links, unseen pairs and comprehension.

### Limits
- Contexts of two words either side, a 256-word vocabulary, one pass. Learned prediction over longer spans is untested.
- J's best m was the smallest on the grid (0.3): less learned prediction was better.
- Amendment 2 was designed after seeing the main test.
