# Meaning arm, step 2: small spiking hub (approved 2026-12-16, with amendment 1)

Drafted 2026-12-16. Follows docs/SPEC_meaning_arm_step1.md: context predictions are fixed at birth, and the hub's own predictions do
not reshape the word codes.

## Questions
1. Do spikes and the slice-validated triplet rule reproduce the hub's cross-context links?
2. Do word codes stay distinct?
3. Does activity run ahead by itself in silent gaps?

## What is built
| Part | Design | Learns? |
|---|---|---|
| Hub cells | 256 two-compartment HH pyramidal cells (the model's existing cell, with its adaptation current) | - |
| Inhibition | 64 PV cells (existing cell); target about 5% of hub cells active per word | E->PV fixed; PV->E by the Vogels rule |
| Word -> hub | onto basal dendrites; starts as a weak random code | yes, triplet rule |
| Context tags | the previous two words, onto apical dendrites; sparse, random, set at birth | no |
| Hub -> hub forward links | onto basal dendrites; all start equal and weak | yes, same triplet rule |
| Stabilisers | fixed total weight per word; slow excitability homeostasis; context synapses weaken with frequent use | - |

- Word slot: 150 ms, as in Exp 24. Earlier-word activity runs until the new word arrives at 80 ms; the word burst lasts 50 ms.
- The word input is a scripted burst (5 spikes at 100 Hz) in this step. Real cortical input comes in step 3.
- Hand-set, and to be reported as such: slot timing, the 5% target, the tag wiring, the scripted input.
- Left context only. Right context would need a second, longer trace: the triplet rule gives +0.003% at one word's delay.

## Why this should work (semantic/step2_calc.log, step2_links_calc.log)
- **Triplet rule on word bursts:** 5 hub spikes at 100 Hz give +3.3%; 4 give about 0; 1-3 give -1.7 to -2.4%.
  So the hub works only if word + context yields >= 5 fast spikes and word alone yields <= 3. This is the main technical risk.
- **The triplet rule is enough.** In the rate hub (256 cells, left context, best setting) it links at 0.81 (16k) and 0.78 (80k).
  The idealised rule gives 0.75 and 0.74 there. ATL-96: 0.744 and 0.788-0.789.
- **Size matters:** 1024 cells reach 0.85 / 0.87 with left context only. 256 cells are a test of mechanism, not a better ATL-96.
- **Forward links:** +0.6% forward and -2.3% backward per pairing if the earlier cells fire at 40 Hz until the next word; only
  +0.03% if they stop 50 ms before. So sweeps depend on activity persisting between words.

## Tests, in order; each must pass before the next
**A. Motifs (seconds each)**
- A1 bursts: word + context >= 5 spikes at >= 80 Hz; word alone <= 3 spikes; context alone <= 1 spike.
- A2 direction: after 50 repeats of a three-word chain, forward links exceed backward links at least 2-fold.
- A3 stability: 60 s of random words; mean hub rate 0.5-10 Hz, no runaway, no silent network.
- A4 toy language (8 classes x 10 words): same-class AUC >= 0.90.

**B. Real text (16k words, 3 seeds)**
- B1 links: T2 AUC >= 0.76 on average (within 0.05 of the rate hub's 0.81).
- B2 distinct codes: effective dimensions >= half of the matching rate hub's, and no cell active for more than 30% of words.
- B3 forward links do not reshape codes: T2 with and without them differs by <= 0.02.

**C. Sweeps (plasticity stays on; nothing is added to produce them)**
- After a word, input stops for 300 ms. Hub activity is decoded in 10 ms bins as the best-matching word code.
- C1: the decoded next words are true followers (seen after that word in train) more often than in each control: untrained links,
  shuffled links, adaptation off. Bootstrap over gaps, p < 0.01 each (adaptation-off is reported, no bar).
- C2, reported: how many steps ahead it gets, how fast, and whether different gaps take different branches.
- If no sweep appears, that is the result. One follow-up is allowed: vary overall excitability over a fixed grid of 5 values, as
  neuromodulators do. Weights and wiring are not tuned towards sweeps.

## Decision
- A and B pass: step 3, the 1024-cell hub with real cortical input.
- A1 fails: fix the burst mechanism first; no text runs.
- B passes and C fails: the hub still goes forward, and sweeps are reported as not emerging at this size.

## Known limits
- Directional links producing sweeps is established theory; a pass validates the model and is not a discovery.
- Exp 31 (the other agent) added a spiking semantic area: perplexity got slightly worse than without it (NLL +0.017 for its
  fast stream), though it beat shuffled codes. This hub is therefore judged on links and sweeps, not perplexity.

## Amendment 1 (2026-12-16; before any step 2 simulation)
- **Correction:** the table says "two-compartment" cells. One soma plus one dendrite cannot separate basal from apical input.
  Hub cells have THREE compartments: soma, basal dendrite, apical dendrite.
- **What already existed:** ATL-96's cells have both dendrites, but the two are electrically near-identical (same leak, similar
  coupling, both with NMDA), and neither can fire a calcium spike. Exp 24's L5 cells have an apical calcium spike, but it is switched
  on only in a scripted time window.
- **What the hub gets:** an apical calcium spike (backpropagation-activated, Larkum 1999). It needs apical depolarisation AND a
  recent somatic spike. It is always available, not gated by a script.
- **Which input goes where:**
  - basal: the word (learned) and forward links from other hub cells (learned);
  - apical: context tags (fixed);
  - soma: PV inhibition.
- **A1 is tested first, on single cells,** over a grid of word and context strengths. Robustness = the share of the grid meeting A1.
- **A5 (does the split earn its place?):** the same inputs with (a) the calcium spike removed, (b) context moved onto the basal
  dendrite. The split is justified if the intact cell meets A1 on at least twice as much of the grid as (a) and (b).
  If not, I report that and use the simpler cell.
- **Simulator:** numba on the CPU, 0.1 ms steps, same channel equations as the model's cells. 320 cells do not need the GPU.

## A1 / A5 results and amendment 2 (2026-12-16; hub_cell*.log)
- **A1 PASS (single cell).** **A5 PASS**, for calcium conductance 0.2 and context arriving with the word. Share of the strength grid
  that works: intact 12.2%, no calcium spike 4.8%, both inputs on the basal dendrite 1.0%.
- At the strength Exp 24's L5 cells use (0.006) the calcium spike changes nothing (5.2%). 0.2 is chosen: the apical peak is about
  +2 mV, and larger values push it to +21 mV and above. The value was chosen after seeing the grid.
- With context 20-70 ms early (first design) the advantage at 0.2 was borderline: 1.9-2.4x across grids and background currents.
- **Timing change:** context tags arrive with the word (78-108 ms), not before it. Otherwise the previous word's still-active cells
  would learn that word's own "after me" tag, which differs for every word and would undo the sharing of codes.
- **Order:** A3 and A4 run without forward links first; A2 and the persistence it needs come after.

## Amendment 3 (2026-12-16, user decision)
- The user asked to go straight to TinyStories for comparable results, and to debug afterwards. The "each must pass before the next"
  gate is lifted for B1/B2. A1 is still failing in the trained network (context alone fires cells); A2 has not been run.
- Settings: hub_params.json as picked on the toy language, unchanged. No tuning on real text. Bars B1 and B2 stand as written.
- Added for comparison: next-word scores on Exp 24's own 2,500 evaluation words.

## Results, TinyStories 16k (hub_compare_16k.log; 3 seeds)
- **B1 FAIL:** links T2 0.678 +- 0.010 (bar 0.76). ATL-96 0.743; matching rate hub 0.807; random 0.499.
- **B2 PASS:** 68 effective dimensions in the cells that fired (matching rate hub 62); busiest cell active in 12% of words.
- **Two arms (late fusion, Exp 24's own eval words; mix cross-fitted on halves):** Exp 24 alone T1 33.99 / PPL 27.11; plus spiking hub
  34.01 / 26.04; plus random codes 34.01 / 26.13; plus ATL-96 34.04 / 25.78; plus a plain bigram 33.13 / 23.80.
  So nearly all of the hub's perplexity gain is generic smoothing.
- Third A1 fix (one context position per cell, stronger calcium spike): no setting passes both A1 and toy AUC 0.90
  (hub_a1_final.log). Wherever context alone stays at <= 1 spike, toy AUC is 0.57-0.63.

## Results, TinyStories 80k (hub_compare_80k.log), diagnosis and amendment 4 (2026-12-16)
- 80k: spiking hub links 0.734 +- 0.014; ATL-96 0.789; matching rate hub 0.783. Two arms: Exp 24 alone PPL 40.16; plus hub 37.42;
  plus random codes 37.74; plus a plain bigram 33.38.
- **Diagnosis (hub_diag.log):** the random birth wiring survives in the synapses (correlation with birth 0.49 at 16k, 0.36 at 80k;
  rare words 0.63 and 0.50). Scoring only the learned change gives 0.730 and 0.760. The rate hub discards its birth code at once.
- **Fix under test:** near-equal weak synapses at birth (log-normal spread 1 -> 0.2-0.5), together with the learning rate.
- **Procedure:** choose on the 16k text with seeds 10-11 (T2 of the synapses); then test on new seeds 20-22 at 16k and 80k.
  B1's bar stays 0.76 at 16k. 80k is reported against ATL-96 (0.789) and the rate hub (0.783). The 16k test reuses the text used for
  choosing; the 80k text is mostly new.

## Amendment 4 results and the size question (2026-12-16; hub_fix_birth.log, step2_size_calc.log, step2_rule_calc.log)
- Near-equal birth synapses (spread 0.2) with learning rate 8, new seeds 20-22: links 0.747 +- 0.002 (16k), 0.769 +- 0.007 (80k).
  Before the fix: 0.678 and 0.734. **B1 still FAILS narrowly** (bar 0.76). The choice sits at the edge of the grid.
- **Correction: size is not the next lever.** In the non-spiking hub with the triplet rule, 256 / 512 / 1024 cells score
  0.78 / 0.77 / 0.78 at 80k (contacts scaled with size). Step 1's 0.92 depended on its idealised rule, not on size alone.
- **What helps (non-spiking, 256 cells, 80k, 2 seeds):** triplet 0.784; + chance subtraction 0.797; + right context 0.806; both 0.821.
  Chance subtraction helps in all 12 comparisons against plain triplet. At 1024 cells, both give 0.826.
- **What hurts:** weakening common context words (0.784 -> 0.731). The spiking hub has a mild form of this; its removal is being run.

## Common-word weakening removed (2026-12-16; hub_nofreq.log, hub_compare_nofreq_*.log, hub_neighbours.log)
- Same seeds (20-22) and settings; context words keep full strength however common (HUB_FMIN = 1).
- Links: **0.828 +- 0.010 (16k), 0.830 +- 0.004 (80k)**, from 0.747 and 0.769. ATL-96: 0.743 and 0.789. **B1 PASS, B2 PASS**
  (50 / 63 dimensions in fired cells; busiest cell active in at most 14% of words).
- Larger than the non-spiking calculation predicted. Confound: removing the weakening also raises average context drive, which helped
  learning on the toy language. The two explanations are not separated.
- **No next-word payoff:** gain on unseen pairs at 80k is +0.451, against ATL-96 +0.506 and random codes +0.407 (16k: +0.534, +0.541,
  +0.432). Two arms at 80k: PPL 37.61, against 37.51 with ATL-96 codes and 37.74 with random codes.
- Nearest neighbours (80k, seed 20) are mostly words with the same grammatical role: happy -> proud, excited, sad; saw -> started,
  picked; but dog -> room, best, butterfly. Expected from left context only, which says what can follow "the".
- Still open: A1 fails in the trained network and has not been re-measured here; A2, B3 and C not run.
- The saved networks of the previous version (seeds 20-22) were overwritten by this run; the scores are in hub_fix_birth.log.

## Amendment 5 (2026-12-16; user's idea: repetition; pre-registered before any number)
- **Observation:** links are no better at 80k than at 16k words (0.830 vs 0.828). One 5-spike burst adds 0.26 at learning rate 8,
  against a synaptic maximum of 0.35. Synapses have no passive decay: they can only be overwritten by later encounters of the word.
- **Reading schedules,** from the same 16k words of text:
  - once (16k presentations);
  - massed: each sentence 5 times in a row (80k);
  - spaced: the whole text 5 times over (80k);
  - new text: 80k different words, once.
- Each is run at learning rates 8, 2 and 0.5, because repetition can only accumulate if one encounter does not overwrite the last.
- Repeated sentences keep their original preceding context, so repetition adds no false contexts. Sentence ends come from punctuation.
- **After-word hub:** a second hub of 256 cells. Basal input = a word's lingering activity, apical input = the one or two words that
  followed it. Same rule, no new tag (ATL-96 and Exp 31 use the same principle). Codes of the two hubs are joined.
- **Scoring:** the 16k vocabulary and words for every arm; pairs hidden in the full 80k text; 2 new seeds (30, 31). Also: share of a
  word's 5 nearest neighbours that are among its 10 true ones, and the gain on unseen pairs (readout from the 16k text).
- **Memory:** overlap of a word's 13 strongest synapses before and after about 20 further encounters.
- **Bars:** R1 repetition helps: best spaced or massed arm beats the best "once" arm by >= 0.02 in both seeds.
  R2 spacing matters: spaced beats massed at the same learning rate by >= 0.01 on average.
  R3 overwriting: memory overlap at rate 8 is < 0.5, and higher at rate 0.5.
  R4 after-word hub: joined codes beat the before-word hub alone by >= 0.02 in both seeds.

## Amendment 5 results: repetition (2026-12-17, 2 seeds, 16k words heard 1x or 5x, or 80k words of new text)
| Best rate per schedule | before-word hub | after-word hub | both joined |
|---|---|---|---|
| once | .842 | .803 | .927 |
| massed x5 | .826 | .773 | .888 |
| spaced x5 | .861 | .816 | .932 |
| new text (80k) | .836 | .863 | .957 |
- R1 repetition helps: FAIL, narrowly (+.028 and +.012; needed +.02 in both seeds). With slow learning it helps a lot (.688 -> .803), but only
  catches up with fast learning on one hearing.
- R2 spaced beats massed: PASS on average (+.042, +.007, -.010 at rates 8, 2, 0.5): the effect is at the fast rate only.
- R3 overwriting: PASS. Pattern kept: 37% / 57% / 79% at rates 8 / 2 / 0.5 on new text.
- R4 the after-word hub adds: PASS (+.07). Joined hubs on new text reach .957, the best links score so far.
