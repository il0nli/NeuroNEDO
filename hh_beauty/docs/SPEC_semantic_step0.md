# Semantic hub, step 0: define "cross-context link", find the ceiling, audit ATL-96

Status: pre-registered 2026-12-15, before any number was computed. Branch `semantic-hub` (from `learned-synapse`; E -> PV STP off).

## Data
- **Exp 24's own split and vocabulary:** first 16k tokens = train, next 2.5k = eval, vocabulary of 256 (load_tinystories). Repeated
  at 80k.
- **Reference text, for the "true" similarity:** everything in TinyStories-valid after the first 600k characters, about 3.7M words.
  Disjoint from train and eval. Same tokenizer and vocabulary (OOV -> <unk>).

## Definitions
- **True similarity of two words:**
  - each word's context vector = counts of the words at offsets -2, -1, +1, +2 in the reference text, i.e. 4 x 256 dims;
  - PPMI weighting, then cosine.
- **Eligible words:** in vocabulary, not <unk>/<eos>, and >= 20 occurrences in train.
- **Hidden pairs:** eligible pairs that never occur within 5 tokens of each other in train. A link between them can only come from
  shared contexts, never from direct co-occurrence.
- **Payoff probe set** (fixed now, used in later steps): eval positions t where:
  - the bigram (w[t-1], w[t]) never occurs in train;
  - but some u among w[t-1]'s 5 truest neighbours (reference similarity) has (u, w[t]) in train.
  These are unseen sequences that a working hub should make predictable.

## Tests, for any word-code matrix (vocab x d; hub similarity = cosine)
- **T1 similarity fidelity:** Spearman rho between hub and true similarity over all eligible pairs.
- **T2 cross-context link (the key test):** among hidden pairs, positives = the top 10% by true similarity, negatives = the bottom
  50%; AUC of hub similarity.
- **T3 neighbours:** the mean overlap of each eligible word's hub top-5 neighbours with its true top-10.

## Codes scored
- **(A) direct statistics:** count-PPMI context vectors computed from the train text itself. This is the most any learner can
  extract from these words exactly; it is a ceiling, not a hub.
- **(B) surrogate hub, raw Hebbian:** each word has a fixed sparse random tag per context position (k = 10 of d entries, +-1). A
  word's code is the sum of its neighbours' tags at offsets -2..+2 (random indexing). d = 96 and d = 1024.
- **(C) surrogate hub, covariance Hebbian:** as (B), but each neighbour tag is weighted by 1/sqrt(frequency) and the
  frequency-expected tag mean is subtracted (co-activation minus chance). d = 96 and d = 1024.
- **(D) ATL-96 as trained inside Exp 24:** its learned word codes W_sens (vocab x 96), dumped after training.
- **(E) random codes:** the floor.

## Decision rules
- **"A hub can work on this data":** the best surrogate reaches T2 AUC >= 0.70.
- **"ATL-96 already does it":** ATL-96's T2 AUC is within 0.05 of the best surrogate. Then upgrade work is not justified on T2.
- **"Upgrade justified":** the best surrogate beats ATL-96 on T2 by >= 0.05. Which ingredient matters (size d, or the covariance
  fix) is read from (B) vs (C).

## Results, 16k (semantic/step0_16k.log)
- **Setup:** reference text 3.70M tokens; 138 eligible words; 9,453 pairs, of which 3,733 are hidden (never within 5 tokens in
  train). The payoff probe set has 174 eval positions (out of 267 unseen bigrams).

| Code | T1 rho | T2 AUC | T3 |
|---|---|---|---|
| A direct statistics (ceiling) | 0.639 | 0.956 | 0.754 |
| B raw Hebbian, d = 96 | 0.433 | 0.819 | 0.559 |
| C covariance, d = 96 | 0.248 | 0.739 | 0.441 |
| B raw Hebbian, d = 1024 | 0.479 | 0.847 | 0.593 |
| C covariance, d = 1024 | 0.450 | **0.898** | 0.651 |
| D ATL-96 (Exp 24, trained) | 0.219 | 0.744 | 0.443 |
| E random | -0.013 | 0.506 | 0.072 |

- **Hub can work:** YES (0.898 >= 0.70).
- **Upgrade justified:** YES. The best surrogate is 0.154 above ATL-96; ATL-96 is even below a plain 96-unit Hebbian average.
- **Ingredients:**
  - size helps (96 -> 1024);
  - the covariance/frequency fix helps only at large size; at d = 96 it hurts (0.82 -> 0.74), because subtracting the chance level
    adds noise when there are few dimensions.

## Addendum (2026-12-15, before any number): forward sweep with context-specific cells (surrogate only)
**Question:** can activity spread forward from the current word so that several future steps (t+1, t+2, t+3) are pre-activated at
once, without branches mixing ("flew a dog")?

**Model (rate surrogate, same corpus, split and vocabulary):**
- **Cells:** each word has a column of K cells. When a word arrives, the cell that fires depends on what came before:
  - if the previous active cell has a learned link to one of this word's cells, that cell fires;
  - otherwise the word's least-used cell is recruited;
  - in eval, if no cell is predicted, the whole column fires ("burst"), a natural fallback to word-level prediction.
- **Learning:** Hebbian; the link from previous cell to current cell grows by 1.
- **Sweep:**
  - state = the current cell(s);
  - step k+1 = the learned transitions applied to step k, with inhibition keeping the 64 strongest cells (k-WTA);
  - word score at step k = the summed activity of that word's cells.
- **Variants:**
  - K = 1, i.e. word-level spreading, which mixes branches;
  - K = 4;
  - K = 16.
- **Baseline:** a k-step count model. P(word at t+k | w[t-1], w[t]), interpolated with P(. | w[t]) and the unigram, weight
  n / (n + 5).

**Measures on eval, for k = 1, 2, 3:**
- recall@10: the true word at t+k is among the step-k top 10;
- MRR.

**Branch mixing:** the share of the top-10 three-step paths (beam over cells) whose 4-gram (w[t], x1, x2, x3) never occurs in train.

**Bars:**
- **W1 (context cells help):** K = 16 beats K = 1 on recall@10 at k = 2 and k = 3. Paired bootstrap over eval positions, one-sided
  p < 0.05.
- **W2 (works as well as counting):** the best K is within 0.05 of the count baseline's recall@10 at k = 2 and k = 3.
- **W3 (branches stay separate):** the best K's mixing rate is at most half of K = 1's.

## Results, 80k (semantic/step0_80k.log)
- 254 eligible words; 12,303 hidden pairs; payoff probe set of only 84 positions (133 unseen bigrams).
- T2 AUC: ceiling 0.984; B d=96 0.820; C d=96 0.777; B d=1024 0.820; **C d=1024 0.927**; **ATL-96 0.788**; random 0.505.
- Same verdict as 16k: the hub can work; upgrade justified (+0.139). The covariance rule again pays off only at large size.

## Addendum results: forward sweep (semantic/sweep_16k.log, sweep_80k.log)
| Scale | Model | R@10 t+1 | t+2 | t+3 | Branch mixing |
|---|---|---|---|---|---|
| 16k | counting | 0.737 | 0.611 | 0.538 | - |
| 16k | K = 1 / 4 / 16 | 0.755 / 0.777 / 0.777 | 0.561 / 0.564 / 0.562 | 0.500 / 0.514 / 0.493 | 0.434 / 0.392 / 0.410 |
| 80k | K = 1 / 4 / 16 | 0.699 / 0.711 / 0.719 | 0.583 / 0.583 / 0.573 | 0.545 / 0.542 / 0.527 | 0.217 / 0.215 / 0.247 |

- **W1 FAIL** at both scales (p 0.47 / 0.88 and 0.98 / 1.00): hand-built context cells do not improve look-ahead.
- **W2 PASS** (gaps +0.047 / +0.024 and +0.027 / +0.004): spreading over learned links gets close to counting.
- **W3 FAIL** (0.392 vs 0.434; 0.215 vs 0.217): they do not keep branches apart either.
- **Verdict:** do not build a dedicated sweep circuit. Plain learned next-word links already give the look-ahead. User decision
  2026-12-16: sweeps should emerge from the dynamics and be measured, not engineered.
