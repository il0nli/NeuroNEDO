# Exp 14 — Biophysical and GPU systems diagnosis

**My recommendation is to prioritize calibration of the existing HH prediction circuit, followed by context-dependent dendritic inhibition and local synaptic consolidation. Increasing the number of conjunctive neurons comes later.**

The strongest finding from this audit is that the current system already has access to most of the contexts responsible for the reference trigram's Top-1 advantage. Its difficulty is converting those contexts into appropriately calibrated, discriminative somatic spikes.

I inspected all six requested files, the imported evaluation functions, the underlying HH solver, the saved results, and the actual TinyStories token stream. I performed read-only corpus accounting and mathematical analysis. I made no code changes and ran no new neural experiments.

## Executive diagnosis

| Bottleneck | Confidence | Primary consequence |
|---|---|---|
| Somatic prediction and intrinsic excitability use a fundamentally different probability scale from the spike decoder | Very high | PPL, rare-word suppression |
| Additive excitation cannot directly cancel an incorrect basal prediction | Very high | Top-1 |
| Newly allocated conjunctive neurons often receive little or no subsequent training | Confirmed | Top-1, generalization |
| BTSP allocation excludes a substantial fraction of evaluation contexts | Confirmed | 80k scaling |
| Semantic and 4-gram projections interfere on the same dendritic branch | Confirmed structurally | Area 5 degradation |
| Fixed learning rates permit continual overwriting of established associations | High, magnitude unmeasured | 80k scaling |
| Widespread upper-bound weight pinning | **Unproven** | Requires weight distributions |
| Sparse-list truncation | Possible, unmeasured | Potential information loss |
| OU noise resets and repeats at chunk boundaries | Confirmed | Continuity and reproducibility |

There are also three scientific-contract issues that must be resolved before claiming full biological compliance. I cover them below.

---

# 1. Why 25.52% Top-1 despite 1,358 trigram detectors?

## 1.1 An allocated neuron is not necessarily a trained predictor

This is the most important new empirical finding.

In `src/hh_cortex_lm/conjunctive_hh.py:537–567,603–620`, allocation occurs **after** the current chunk's HH kernel has been constructed using the previous allocation state.

With `chunk_size=256` and `min_seen=2`, a trigram neuron requires:

1. A first occurrence of its context.
2. A second occurrence sufficient to allocate it.
3. Completion of the current chunk.
4. Another occurrence in a subsequent training chunk before its outgoing LTM synapses receive context-specific training.

The 4-gram neurons require three occurrences before allocation.

I reconstructed this bookkeeping directly from the corpus, using the existing tokenizer, vocabulary construction, chunk boundaries, and allocation rules.

### Actual allocation utilization

| Measurement | 16k trigram | 16k 4-gram | 80k trigram | 80k 4-gram |
|---|---:|---:|---:|---:|
| Allocated neurons | 1,358 | 484 | 2,048 | 512 |
| Zero subsequent exact-context training occurrences | **542** | **221** | 190 | 23 |
| Exactly one subsequent occurrence | 257 | 78 | 189 | 38 |
| At least two subsequent occurrences | 559 | 185 | 1,669 | 451 |
| Evaluation positions with allocated detector | 919 | 359 | 622 | 125 |
| Evaluation positions with previously exercised detector | **847** | **312** | **617** | **125** |
| Evaluation positions whose actual continuation was previously seen after allocation | **569** | **241** | **423** | **87** |

These are structural training opportunities. Actual effective training additionally requires early HH spikes and nonzero eligibility.

**At 16k, 39.9% of the allocated trigram neurons and 45.7% of the allocated 4-gram neurons have never subsequently encountered their exact training context.**

For the trigram pathway, only 569 of 1,983 scored evaluation positions have previously exposed the detector to the correct continuation after allocation.

That is just **28.7%**.

### How much of the reference trigram advantage is accessible?

I also decomposed the existing count-based reference models by those same context categories.

| 16k evaluation subset | Tokens | Bigram correct | Trigram correct | Net gain |
|---|---:|---:|---:|---:|
| Detector previously exercised | 847 | 311 | 396 | **+85** |
| No previously exercised detector | 1,136 | 239 | 257 | +18 |
| Total | 1,983 | 550 | 653 | **+103** |

The current exercised-detector population covers **82.5% of the reference trigram's net Top-1 advantage**.

This is why I would investigate signal utilization before spending additional GPU capacity on more detectors.

For example, the actual 16k corpus contains:

| Context | Bigram favorite | Correct trigram continuation | Post-allocation observations of continuation |
|---|---|---|---:|
| `was a` | time | little | 64 |
| `boy named` | lily | timmy | 16 |
| `went to` | play | the | 13 |
| `mommy and` | said | daddy | 1 |

The first three are excellent probes for whether strong context-specific associations can physically overcome generic predictions. The last exposes the few-example learning problem.

---

## 1.2 The exact plasticity equation

The relevant implementation is `cortex_5area.py:160–182,360–402`.

Define the presynaptic eligibility of channel \(j\) as

\[
e_j=\frac{1}{6}\sum_{b=2}^{7}x_j(b).
\]

The branch normalization is

\[
D_b =
\begin{cases}
0.25+\sum_{j\in b} e_j^2 & b<8,\\
1+\sum_{j\in b} e_j^2 & b\geq 8.
\end{cases}
\]

The local dendritic prediction is

\[
r_b=\sigma\left(\frac{\overline V_{d,b}+15}{5.5}\right).
\]

The somatic prediction is

\[
r_s=\max\left[
\sigma\left(\frac{\overline V_s+34}{2.5}\right),
\min(1,0.28N_s)
\right].
\]

Here the voltage averages use clipped samples, and \(N_s\) is the number of predictive spikes from one HH cell.

For `res_mix=1.0`:

\[
r_{\mathrm{use},b} =
\begin{cases}
r_b & b=0,\ldots,3,\\
\max(r_b,r_s) & b=4,\ldots,9.
\end{cases}
\]

The teaching observation and weight update are

\[
S_i=\mathbf1[N_{\mathrm{teach},i}\geq5],
\]

\[
\boxed{
\Delta W_{ij}=
\frac{\eta\,s_b\,e_j}{D_b}
(S_i-r_{\mathrm{use},b})
}
\]

followed by the nonnegative weight clamp.

The main distinction is that **basal synapses learn independently of the somatic prediction, while contextual synapses are penalized by the entire somatic prediction.**

That creates an asymmetric competition.

### Example of the asymmetry

Suppose a candidate continuation has relatively weak trigram synapses but receives enough basal and STM drive to produce two predictive spikes.

Then

\[
r_s\geq0.56.
\]

Assuming a weak local oblique prediction:

| Observation | Basal error if \(r_b=0.05\) | Trigram error |
|---|---:|---:|
| Correct continuation | +0.95 | +0.44 |
| Incorrect continuation | −0.05 | −0.56 |

The contextual pathway receives an LTD signal **11.2 times larger** than the basal pathway in this example.

This helps prevent double counting. It also makes contextual learning vulnerable to spikes caused by unrelated pathways.

At four predictive spikes,

\[
r_s=1.
\]

A correct teaching burst then produces **zero contextual LTP**, while an incorrect prediction produces maximal contextual LTD.

That is an extremely strong form of explaining-away.

The Exp 13b result supports retaining some form of it. Removing the somatic residual from branches 4–6 produced the documented collapse from 25.52% to 14.67% Top-1.

However, `res_mix=-1` still applies the somatic guard to branches 7–9. The experiment therefore does not isolate completely independent learning across every branch.

---

## 1.3 The dendritic sigmoid is strongly nonlinear

The current `us_v_half=-15`, `us_v_beta=5.5` imply:

| Mean dendritic voltage | \(r_b\) |
|---:|---:|
| −60 mV | 0.00028 |
| −50 mV | 0.00172 |
| −40 mV | 0.0105 |
| −35 mV | 0.0257 |
| −30 mV | 0.0614 |
| −25 mV | 0.1397 |
| −20 mV | 0.2872 |
| −15 mV | 0.5000 |

Under idealized stationary basal learning, ignoring clipping and correlations,

\[
E[\Delta W\mid x]\approx0
\quad\Longrightarrow\quad
E[r_b\mid x]\approx P(y\mid x).
\]

Consequently, the voltage targets implicitly required by the current plasticity curve are

\[
V_d^*(p)=-15+5.5\log\frac{p}{1-p}.
\]

| Desired conditional probability | Required mean \(V_d\) |
|---:|---:|
| 1% | −40.27 mV |
| 5% | −31.19 mV |
| 10% | −27.08 mV |
| 25% | −21.04 mV |
| 50% | −15.00 mV |
| 90% | −2.92 mV |

This is demanding. A synapse representing a highly reliable continuation must hold its dendrite extremely depolarized across most of the predictive window.

Moreover, `tg_vd_pre` accumulates `min(vb1,-2.0f)`, so

\[
r_{b,\max}=\sigma(13/5.5)=0.9140.
\]

For sufficiently deterministic contexts, the basal prediction rule has no unconstrained equilibrium. Continued positive expected error can drive the synapse toward its upper bound.

That is one mathematically identifiable mechanism for genuine saturation.

---

## 1.4 Is `tg_br_enorm` starving trigram plasticity?

For an isolated active channel, the effective learning coefficient is

\[
F(e)=\frac{e}{0.25+e^2}.
\]

The direct lexical basal trace has

\[
e_{\rm basal}
=\frac{2.5}{6}\sum_{k=0}^{5}e^{-k/9}
=1.928.
\]

Thus

\[
F(e_{\rm basal})=0.486.
\]

A single conjunctive spike in a 10 ms bin gives a rate of 100 Hz. The Area 4a projection in `cortex_5area.py:716–720` converts that into

\[
x_{\rm tri}=\frac{100}{60}\times2.2=3.667.
\]

For isolated one-spike bins:

| Trigram spikes arriving in predictive window | Eligibility | \(F(e)\) |
|---:|---:|---:|
| 0 | 0 | 0 |
| 1 | 0.611 | 0.980 |
| 2 | 1.222 | 0.701 |
| 3 | 1.833 | 0.508 |
| 4 | 2.444 | 0.393 |

**The normalization alone does not explain weak trigram learning.** Three timely trigram spikes give almost exactly the basal learning coefficient.

The critical unknown is how many conjunctive spikes actually arrive early enough.

The quoted 62.5 Hz detector verification does not establish the spike latency distribution during a continuous TinyStories stream.

Because of the 20 ms axonal delay, Area 4 spikes occurring between 60 and 80 ms after context presentation arrive after the predictive window. They can still influence teaching-window activity.

I would instrument first-spike latency, spikes during raw `[0,60)` ms, full-window spikes, and the fraction of exact matches yielding zero predictive eligibility.

---

## 1.5 Can `W_tri` override `W_basal`?

**Yes, electrically. There is no hard architectural prohibition.**

At the maximum configured weights, a single trigram spike can inject

\[
W_{\rm tri}x_{\rm tri}=0.35(3.667)=1.283,
\]

whereas the initial basal drive is bounded by

\[
W_{\rm basal}x_{\rm basal}=0.40(2.5)=1.0.
\]

Both pathways also use the same `g_sd=0.080` in the flagship configuration.

A strong trigram association can therefore generate greater instantaneous synaptic drive than a basal association.

The limitation concerns **negative evidence**.

The somatic axial current is

\[
I_{\rm axial}=
\sum_b g_{sd,b}(V_{d,b}-V_s).
\]

There is currently no context-selective inhibitory conductance on the basal dendrites.

A trigram neuron can increase the prediction for `little` after `was a`. It cannot directly suppress the basal prediction for `time`.

The only existing mechanism is indirect competition through relatively broad PV feedback within each 64-cell minicolumn.

This provides neither guaranteed nor selective cancellation of an inappropriate basal association.

That is the strongest architectural argument for testing dendrite-targeting inhibition.

---

# 2. Why is LinPPL still 52.53?

## 2.1 Most of the PPL deficit already exists at bigram level

PPL differences are best analyzed in log space.

\[
\Delta H=\ln\left(\frac{\mathrm{PPL}_{HH}}
{\mathrm{PPL}_{ref}}\right).
\]

| Cross-entropy difference | 16k | 80k |
|---|---:|---:|
| HH → Bigram | **0.531 nats** | **0.494 nats** |
| Bigram → Trigram | 0.092 nats | 0.104 nats |
| HH → Trigram | 0.623 nats | 0.598 nats |
| Fraction of gap already present against Bigram | **85.3%** | **82.6%** |

This decomposition is arithmetic, so it cannot establish causal contributions of individual mechanisms.

It does establish the scale of the problem.

Even if the existing HH system gained the same proportional PPL improvement that the reference trigram obtains over its bigram, 16k PPL would only fall approximately to

\[
52.53\frac{28.18}{30.89}=47.92.
\]

The central PPL objective is therefore a substantially better conversion of learned local associations into calibrated spike distributions.

---

## 2.2 The decoder is an extremely sparse integer measurement

The real decoder is defined in `experiments/exp04_code_sparsity_graded.py:111–114`.

With the disjoint code from `exp08_disjoint_calibrated_hh.py:48–85`:

\[
R_w=\frac{1}{10}\sum_{i\in A_w}N_i
=\frac{C_w}{10}.
\]

The experiment then computes

\[
P_{\rm HH}(w)=
\frac{R_w+0.015}{\sum_{v=1}^{255}(R_v+0.015)}.
\]

Equivalently,

\[
\boxed{
P_{\rm HH}(w)=
\frac{C_w+0.15}{C_{\rm total}+38.25}
}
\]

where \(C_{\rm total}\) excludes the unknown-word assembly.

At 1.12 Hz, the approximate total spike budget across all LTM excitatory cells is

\[
2560(0.060)(1.12)=172.03
\]

spikes per prediction.

At 1.21 Hz it is approximately 185.86 spikes.

That must represent a distribution over 255 candidate assemblies.

For an illustrative \(C_{\rm total}=172\):

| Assembly spikes | Predicted probability | Token-level surprisal |
|---:|---:|---:|
| 0 | 0.0713% | 7.25 nats |
| 1 | 0.547% | 5.21 nats |
| 2 | 1.023% | 4.58 nats |
| 5 | 2.45% | 3.71 nats |
| 10 | 4.83% | 3.03 nats |
| 20 | 9.58% | 2.35 nats |

The first spike changes the assigned probability by a factor

\[
\frac{1.15}{0.15}=7.67.
\]

Its surprisal difference is

\[
\ln(7.67)=2.037\text{ nats}.
\]

Recovering one valid spike for a currently silent target on approximately 31% of evaluation positions would, under a fixed-denominator approximation, close the entire 16k cross-entropy gap.

That illustrates the sensitivity to silent targets. The actual silent-target fraction is unavailable in the saved aggregates.

### The smoothing floor is much larger than it appears

With 172 counted spikes, approximately

\[
\frac{38.25}{172+38.25}=18.2\%
\]

of the predicted probability mass comes from uniform smoothing.

This smoothing is simultaneously:

- Essential for avoiding infinite loss on silent targets.
- Expensive for confident predictions.
- Unable to distinguish a frequent silent word from a rare silent word.

Reducing the floor globally could worsen PPL by making silent-target errors more expensive.

---

## 2.3 The somatic prediction signal has a serious scale mismatch

This is my highest-priority plasticity diagnosis.

The voltage term uses

```metal
vs_pre_sum += min(Vs, -40.0f);
```

Therefore,

\[
\overline V_s\leq-40\text{ mV},
\]

which implies

\[
r_{vs}\leq
\sigma\left(\frac{-40+34}{2.5}\right)
=0.08317.
\]

The full somatic teaching prediction behaves as follows.

| Cell's predictive spikes | \(r_{\rm pred,soma}\) |
|---:|---:|
| 0 | 0–0.0832 |
| 1 | 0.28 |
| 2 | 0.56 |
| 3 | 0.84 |
| ≥4 | 1.00 |

There is an abrupt gap between the largest possible silent-cell prediction and the smallest spiking-cell prediction.

The situation is more serious when considered against the population spike budget.

Every word has ten target cells among 2,560 excitatory cells. Under an ideal teacher,

\[
E[S_i]_{\rm population}=\frac{10}{2560}=0.00390625.
\]

At the observed 1.12 Hz,

\[
E[N_i]=0.0672.
\]

Ignoring spike saturation for a scale estimate,

\[
0.28E[N_i]=0.01882.
\]

This is **4.82 times the population-average teaching probability**.

At 1.21 Hz the analogous factor is 5.20.

The observed predictive rates are evaluation measurements, so this does not directly establish the training drift. It does identify a major mismatch between the two signal scales.

### Consequence for intrinsic excitability

The current equation is

```metal
i_exc = clamp(
    i_exc + 0.010f * (S_obs - r_pred_soma),
    -0.20f, 0.85f
);
```

An incorrectly predicted single spike produces

\[
\Delta i_{\rm exc}=-0.0028.
\]

Only 72 such events are sufficient to move a neuron from zero to its lower clamp, absent compensating positive updates.

A single correct teaching burst with no predictive spikes contributes approximately \(+0.010\).

Consequently, cooling can dominate for cells that spike intermittently while representing relatively infrequent words.

The same `r_pred_soma` controls both contextual synaptic LTD and intrinsic excitability. That couples two feedback loops with very different physical roles.

**I would separate these two feedback signals in Exp 14.**

---

## 2.4 The HH f–I curve and the desired probability distribution differ

The model effectively implements the cascade

\[
W\rightarrow g_A,g_N
\rightarrow V_d
\rightarrow I_{\rm axial}
\rightarrow V_s
\rightarrow N_{\rm spikes}.
\]

Every stage can be nonlinear.

In particular:

- NMDA magnesium unblock is voltage dependent.
- Somatic spike generation has a rheobase.
- M-current adaptation changes the response to sustained drive.
- PV inhibition changes gain with population activity.
- The finite measurement window discretizes output.
- Threshold heterogeneity and OU noise smooth the population response.

An approximately expansive, power-law population response is physiologically plausible under noisy threshold dynamics. [Miller and Troyer, 2002](https://journals.physiology.org/doi/full/10.1152/jn.00425.2001).

There is no mathematical reason for the current voltage sigmoid used during learning to produce an exactly linear probability response after this cascade.

The Exp 09 basal-weight correlation of 0.9083, alongside the much weaker spike-based results, already supplied evidence of this conversion problem.

I would directly measure

\[
E[C_y\mid W_{\rm basal},e_{\rm basal},V_d,i_{\rm exc}]
\]

and the corresponding conditional variance.

### Why SmRt is worse than LinPPL

The diagnostic SmRt computes a distribution proportional to

\[
\exp(\beta R_w).
\]

For \(\beta=2\), the ratio between a one-spike and silent assembly is only

\[
e^{2(0.1)}=1.221.
\]

The linear smoothed decoder gives a ratio of 7.67.

SmRt therefore requires much larger spike-count separations to distinguish low-count candidates. Large bursts can then become excessively dominant.

Meanwhile LogRt computes a distribution proportional to

\[
(R_w+0.015)^\beta.
\]

Its close agreement with LinPPL suggests that a simple power transformation has limited remaining benefit.

There is an evaluation caveat. `calibrated_softmax_ppl()` fits its temperature on the first 250 valid evaluation tokens and scores only the remainder. LinPPL uses the entire valid evaluation set. Their reported differences are therefore approximate comparisons across different scoring sets.

---

# 3. Why did 80k lose ground?

## 3.1 The splits differ materially

| Metric | 16k | 80k | Change |
|---|---:|---:|---:|
| HH Top-1 | 25.52% | 17.35% | −8.17 pp |
| Bigram Top-1 | 27.74% | 22.40% | −5.34 pp |
| Trigram Top-1 | 32.93% | 26.12% | −6.81 pp |
| HH deficit against Bigram | 2.22 pp | 5.05 pp | **+2.83 pp** |
| HH deficit against Trigram | 7.41 pp | 8.77 pp | **+1.36 pp** |

The raw decline overstates the scaling-specific problem.

I counted the following properties in the actual streams.

| Corpus property | 16k | 80k |
|---|---:|---:|
| Valid HH evaluation targets | 1,983 | 1,781 |
| Evaluation `<unk>` tokens | 498 | 700 |
| Previous word is `<unk>` | 415 | 523 |
| Either previous two words contains `<unk>` | 728 | 888 |
| Fraction with `<unk>` in two-word context | **36.7%** | **49.9%** |
| Previously exercised trigram context | 42.7% | 34.6% |
| Previously exercised 4-gram context | 15.7% | 7.0% |

Nearly half the 80k evaluation positions have an unknown word within their trigram context.

The existing allocator explicitly rejects those contexts:

```python
if p1 <= 1 or p2 <= 1:
    continue
```

The count-based trigram reference accepts `<unk>` as a previous context symbol.

On the common trigram evaluation mask at 80k, contexts containing `<unk>` account for approximately **89.1 of the reference trigram's 185.5 total nats of improvement over the bigram**.

That is an unusually consequential difference in available contextual representations.

---

## 3.2 Exact slot exhaustion occurs later than the ledger suggests

The reported approximation of both banks filling around 20k is inaccurate for the current tokenizer and allocator.

| Population | Capacity | Contexts meeting repetition criterion | Last allocation at training word | Usable from next chunk |
|---|---:|---:|---:|---:|
| Trigram | 2,048 | 3,809 | **29,673** | 29,697 |
| 4-gram | 512 | 2,432 | **17,268** | 17,409 |

The first-come allocation policy permanently excludes 1,761 otherwise qualifying trigram contexts and 1,920 qualifying 4-gram contexts.

However, simply doubling capacity has a less compelling immediate case than these totals suggest.

Only 102 scored 80k positions correspond to trigram contexts excluded specifically by capacity. For those positions, the existing reference bigram gets 29 correct and the trigram gets 32 correct.

The reference trigram also has worse PPL on that particular subset.

This substantially lowers my estimate of the immediate benefit of brute-force expansion.

---

## 3.3 Constant learning rates and weight pinning

The saved 80k four-area JSON confirms:

| Zone | Maximum observed | Configured cap |
|---|---:|---:|
| Basal | 0.400 | 0.400 |
| Previous-two | 0.154 | 0.350 |
| Trigram | 0.350 | 0.350 |
| 4-gram | 0.224 | 0.350 |
| STM | 0.017 | 0.080 |

At least some basal and trigram weights reach or approach their caps.

**The JSON does not establish widespread pinning.** It only records maxima rounded to three decimals.

There is also a useful analytical constraint.

At 80k, the maximum isolated basal increment is approximately

\[
0.011(0.486)=0.005346.
\]

Starting near 0.001 requires roughly 75 maximally positive updates to reach 0.40, even before accounting for LTD.

Only 149 distinct observed basal context-continuation pairs occur at least 75 times in the entire 80k training stream.

That makes pervasive basal saturation difficult to attribute solely to correct teaching events.

The more general fixed-rate problem is continual overwriting.

Near an equilibrium \(W^*\), a scalar approximation is

\[
\delta W_{n+1}
\approx(1-\eta_{\rm eff}r'(W^*))\delta W_n
+\eta_{\rm eff}\xi_n.
\]

A constant learning rate leaves persistent stochastic fluctuations around the equilibrium.

Using the Exp 08 local derivative estimate of 14.5 only as an illustration gives

\[
1-0.005346(14.5)\approx0.9225.
\]

The corresponding half-life is approximately 8.6 presentations of that association's presynaptic context.

The actual derivative must be measured again under the present voltage calibration.

This is consistent with a network that learns quickly but retains too little of the long-run conditional distribution.

---

## 3.4 Detailed implementation audit

| Suspected issue | Finding |
|---|---|
| `prev1/2/3` alignment | Correct, including chunks of one and two words |
| `delay_tail_5` | Correct two-bin carryover |
| Predictive window | Correctly uses delayed raw bins 0–5 |
| Current-word teacher leak | No direct same-word leak found in the HH prediction path |
| Allocation within chunk | Causal, but delays effective learning until the next chunk |
| `MAX_ACT=128` | Silent amplitude-based truncation exists |
| `MAX_ELIG=192` | Independent silent amplitude-based truncation exists |
| OU state continuity | **Defective across chunks** |
| `burst_th=5` | Plausible, insufficient saved evidence to verify current FP rate |
| `tnf_eta` | Passed into the sparse kernel but unused |
| `dser_gain` | Disabled in the flagship |
| Branch calcium state | Fourth branch array is written as zero in the sparse LTM kernel |
| Semantic branch mapping | Shares branch 7 with 4-gram afferents |

### Sparse-list truncation

`cortex_5area.py:549–590` uses `np.argpartition` to keep the strongest 128 or 192 inputs when limits are exceeded.

This is an algorithmic top-k selection inside the information path whenever overflow occurs.

It also permits a discrepancy between the delivered synaptic drive and the eligibility applied during learning because the two lists are truncated independently.

For the four-area configuration, if the conjunction populations really produce at most one active neuron per pathway and no residual off-target activity, the nominal channel maximum would be approximately 100, including all 96 STM channels.

Therefore I would assign this low probability as the primary cause of the four-area 80k decline.

With Area 5 enabled, overflow is considerably more plausible.

Exp 14 should preserve all active channels with an overflow path and record every overflow event.

### OU noise reset — confirmed bug

At `cortex_5area.py:107–110`:

```metal
float i_ou = 0.0f;
uint rng_st = (uint)(global_e * 747796405u + 2891336453u)
            ^ (uint)(n_words * 277803737u);
```

Neither value is persisted in `st_out`.

Every full 256-word chunk consequently:

- Restarts OU current at zero.
- Replays the same cell-specific noise sequence.
- Repeats stochastic fluctuations every 256 words.

During one-word generation, the same word-length-dependent noise realization is reused on every invocation.

The innovation also comes from two summed uniforms, giving a standardized triangular distribution instead of a Gaussian distribution.

The latter is a defensible approximation if documented. The state reset and repeated sequence should be fixed.

### Additional Metal synchronization issue

In `cortex.py:269,350–355`, STM spike counts are accumulated atomically and exchanged at bin boundaries. There is no explicit threadgroup barrier following the exchange before other SIMD groups can begin contributing to the next bin.

I would treat this as a synchronization hazard requiring verification and correction. Apple's [Metal synchronization guidance](https://developer.apple.com/documentation/apple-silicon/porting-your-metal-code-to-apple-silicon) explicitly requires ordered synchronization for shared-memory dependencies.

---

## 3.5 The burst teaching gate needs a fresh audit

The current experiment uses

\[
S_{\rm obs}=\mathbf1[N_{\rm teach}\geq5]
\]

during 50 ms with `I_teach=12.5`.

That corresponds to at least 100 Hz over the teaching window.

The Exp 08 audit demonstrated the importance of rejecting isolated predictive spikes, but its previous gate used different timing, noise, and teaching currents.

Even the current source comment's claimed FP rate of less than 0.08% needs careful interpretation.

With 2,550 non-target cells and ten target cells:

\[
2550(0.0008)=2.04
\]

expected false-positive teaching events per word at that rate, compared with ten intended target cells.

That would represent substantial contamination.

I would preregister a tighter teaching-gate criterion of:

- Target cell burst sensitivity ≥99.5%.
- Non-target cell burst probability ≤0.01%.
- Separate results for strong basal predictions, strong conjunctions, and ordinary contexts.

The current JSON does not contain sufficient information to establish these quantities.

---

# 4. Why did Area 5 hurt?

The clearest evidence is in `results/step2_exp13_btsp_scale80k.json`.

| Metric | Four areas | Five areas | Difference |
|---|---:|---:|---:|
| Top-1 | 17.35% | 16.34% | −1.01 pp |
| Top-5 | 41.89% | 40.71% | −1.18 pp |
| LinPPL | 63.63 | 65.69 | +2.06 |
| Pre Hz | 1.21 | 1.24 | +0.03 |
| 4-gram maximum weight | **0.224** | **0.045** | **−79.9%** |
| NameAUC | 63.64% | 65.45% | +1.81 pp |

The semantic pathway barely changes aggregate firing rates, yet the maximum 4-gram synaptic weight falls nearly fivefold.

## 4.1 Shared branch normalization creates direct interference

`cortex_5area.py:452–453` assigns both populations to branch 7.

\[
D_7=0.25+e_{4g}^2+\sum_{j\in sem}e_j^2.
\]

Consider a 4-gram eligibility of 2.

Without semantic activity:

\[
D_7=4.25.
\]

With 24 semantic features having eligibility 0.75:

\[
D_7=4.25+24(0.75)^2=17.75.
\]

The 4-gram learning coefficient falls by

\[
\frac{4.25}{17.75}=0.239.
\]

That is a 76.1% reduction.

This example is illustrative because actual semantic eligibility distributions were not saved. Its scale is consistent with the observed decline in 4-gram maximum weight.

There is a second interaction. Semantic excitation also depolarizes the shared dendrite, increasing \(r_7\) and consequently reducing available LTP for the 4-gram synapses.

## 4.2 The semantic learning rule differs from its description

At `semantic_hh.py:92–103,196–213`:

\[
d_i=W_{i,w_{t-1}}+0.45W_{i,w_{t-2}},
\]

\[
y_i=\min(1,0.35N_{{pre},i}).
\]

The positive update applies only to the current word:

\[
W_{i,w_t}\leftarrow
W_{i,w_t}+0.035(y_i-y_i^2W_{i,w_t}).
\]

All synapses on that winning neuron then decay according to

\[
W_{ij}\leftarrow
W_{ij}(1-0.0014y_i^2).
\]

The same matrix is used for context recognition and successor association.

That encourages temporal association, which can produce useful representations. It does not guarantee formation of substitutable semantic classes.

A feature activated by `little` may acquire strong afferents from `girl` and `boy`. Subsequent activation by `girl` can then bind `was`, and activation by `was` can bind `a`. High-frequency transitions can progressively dominate feature membership.

The implementation also has no measured demonstration that the advertised 6–12 winners are actually achieved in continuous operation.

At full activation, the homeostatic target of 0.12 corresponds nominally to approximately 31 active neurons across 256 semantic cells.

**For the primary Exp 14 arm, I would disable Area 5.** Bring it back only in an isolated-branch ablation.

---

# 5. Scientific-contract issues affecting Exp 14

These deserve explicit treatment independently of accuracy.

## 5.1 Production solver parity currently fails the required gate

`docs/BENCHMARKS.md:48–55` records:

| Solver | dt | Spike discrepancy | Maximum timing error | Status |
|---|---:|---:|---:|---|
| `full_mid_lut` | 0.025 ms | 0 | 0.960 ms | PASS |
| `full_mid_lut` | 0.050 ms | 1 | 9.299 ms | FAIL |
| `full_mid_lut` | **0.100 ms** | **6** | **232.596 ms** | **FAIL** |

The production 0.10 ms solver passed aggregate attractor tests. Its recorded individual spike parity fails the explicit AGENTS.md contract.

Additionally, the Exp 03 multibranch verification compares spike counts and peak dendritic voltages. It does not establish 1-to-1 spike timing for the current sparse 11-compartment configuration.

I cannot certify the current solver as fully compliant.

Exp 14 should retain the requested 0.10 ms external integration cadence while developing and verifying a higher-accuracy integration scheme against the exact RK4 reference before using any new solver optimization.

## 5.2 Area 3 is an 11-compartment HH extension

The current Area 3 genuinely integrates HH membrane equations and active dendritic compartments.

However, it has ten dendrites and one soma. AGENTS.md specifies the same two-compartment excitatory model across all areas.

The implemented extension and the literal specification are inconsistent. I would retain the 11-compartment system as a clearly labeled experimental architecture while resolving this specification explicitly. A strictly two-compartment comparison must be separately identified.

## 5.3 BTSP allocation still uses symbolic context memory

`conjunctive_hh.py:528–567` maintains:

```python
self.alloc_map = {}
self.seen_cnt = {}
```

The stored keys are exact word-ID tuples. The GPU subsequently receives their identities in `alloc_w`.

The neurons perform actual HH coincidence detection, but the mechanism assigning those neurons uses token-indexed context bookkeeping.

The evidence ledger acknowledges this idealization.

Under the strict biological contract, this cannot be considered a fully implemented BTSP mechanism. Biological BTSP involves local eligibility and plateau-dependent instructive signals, including bidirectional modifications over behavioral timescales. [Milstein et al., 2021](https://elifesciences.org/articles/73046).

A future fully compliant Area 4 needs synapse-local recruitment.

### Another evaluation leak

The tokenizer builds its vocabulary using training **and evaluation** tokens.

I found that 11 vocabulary entries at 16k and four entries at 80k differ from the vocabulary obtained from training data alone.

For future scientific reporting, freeze the vocabulary from training data and recompute all reference models on that vocabulary. Retain the legacy split separately for historical comparison.

---

# 6. Exp 14 blueprint — ranked interventions

The following proposals are mechanistic hypotheses with initial engineering parameters. Their numerical benefits remain unmeasured.

| Rank | Intervention | Expected PPL leverage | Expected Top-1 leverage | Compute cost |
|---:|---|---|---|---|
| 1 | Separate intrinsic excitability calibration from contextual LTD | Very high | High | Negligible |
| 2 | Explicit context-driven dendritic inhibition | High | Very high | Low–moderate |
| 3 | Local metaplastic consolidation | High at 80k | High at 80k | Low |
| 4 | Physiological conjunction recruitment and earlier eligibility | High | High | Moderate |
| 5 | Isolate and stabilize semantic features | Uncertain | Moderate | Existing Area 5 cost |

## Intervention 1 — Separate the two somatic feedback loops

I would initially preserve the existing contextual explaining-away protection while recalibrating intrinsic excitability independently.

The observed population scale suggests

\[
\alpha_{\rm exc}
\approx\frac{1/256}{0.060(1.12)}
=0.0581.
\]

Use 0.060 as a starting value.

### Proposed Metal pseudocode

```metal
float r_voltage =
    1.0f / (1.0f + exp(-(vs_pre_mean + 34.0f) / 2.5f));

float r_guard = max(
    r_voltage,
    min(1.0f, 0.28f * float(pred_spk))
);

float r_intrinsic = max(
    0.15f * r_voltage,
    min(1.0f, 0.060f * float(pred_spk))
);

i_exc = clamp(
    i_exc + 0.003f * (S_obs - r_intrinsic),
    -0.20f, 0.85f
);
```

Keep the contextual update initially unchanged:

```metal
float r_use = (br < 4)
    ? r_loc
    : max(r_loc, r_guard);
```

This preserves the successful residual competition while reducing the tendency toward excessive intrinsic cooling.

### Initial parameters

| Parameter | Current | Proposed |
|---|---:|---:|
| Intrinsic spike scale | 0.28 | **0.060** |
| Contextual spike scale | 0.28 | 0.28 |
| `eta_exc` | 0.010 | **0.003** |
| Intrinsic voltage contribution | 1.0 | **0.15** |
| `exc_min` | −0.20 | −0.20 |
| `exc_max` | 0.85 | 0.85 |
| OU standard deviation | 2.2 | 2.2 initially |

The population-scale calculation supplies an initialization, not an exact single-cell equilibrium.

Measure the resulting firing-rate and weight distributions before adjusting `I_bg_e`.

My initial target is approximately 1.1–1.7 Hz of predictive activity, with fewer silent true-target assemblies and limited clamp occupancy.

---

## Intervention 2 — Context-triggered dendritic GABA inhibition

This is my preferred Top-1 intervention.

Add explicit dendrite-targeting inhibitory HH neurons driven by the conjunctive population.

For the existing 40-minicolumn organization, begin with four additional inhibitory neurons per minicolumn, giving **160 new inhibitory HH neurons**.

Use the existing verified Wang–Buzsáki implementation as an initial dendrite-targeting inhibitory circuit model. A genuine SST/Martinotti phenotype would require separately parameterized and verified electrophysiology.

Compartment-selective inhibition is physiologically supported by evidence of localized GABAergic control of dendritic calcium signaling. [Chiu et al., 2013](https://pubmed.ncbi.nlm.nih.gov/23661763/).

### Circuit

```text
Area 4 conjunctive HH spikes
        ├──→ LTM oblique AMPA/NMDA
        └──→ Dendrite-targeting inhibitory HH
                    └──→ LTM basal GABA-A
```

### Proposed conductance equations

The inhibitory interneurons integrate their own HH dynamics continuously.

\[
\frac{dg_{A,I}}{dt}=-\frac{g_{A,I}}{5\text{ ms}},
\]

with excitatory jumps on delayed Area 4 spike arrival.

The basal GABA conductance obeys

\[
\frac{dg_{G,b}}{dt}=-\frac{g_{G,b}}{10\text{ ms}},
\]

with positive jumps from explicit inhibitory spikes.

```metal
gA_inh *= dA;
gA_inh += 0.035f * incoming_conj_spikes;

pv_step_tpl<1>(
    lut4, Vi, hi, ni,
    0.14f + I_jit_i,
    gA_inh, dt
);

gG_basal *= dG;
gG_basal += 0.004f * float(n_dend_inh_spikes);
```

For the multibranch experimental architecture, the dendritic update becomes:

```metal
float gGb = (br < 4) ? gG_basal : 0.0f;

float gtot_d =
    BR_GLD + BR_GDS + ga_b + gNb + gGb;

float Vinf_d = (
    BR_GLD * PYR_EL
    + (ga_b + gNb) * E_EXC
    + BR_GDS * Vs_mid
    + gGb * E_GABA
) / gtot_d;
```

All inhibitory conductances remain positive with \(E_{\rm GABA}=-75\) mV.

The existing quiet-branch shortcut must also account for `gGb`.

### Parameter sweep

| Parameter | Initial | Sweep |
|---|---:|---|
| Conjunction → inhibitory AMPA jump | 0.035 | 0.020, 0.035, 0.050 |
| Inhibitory → basal GABA jump | 0.004 | 0.002, 0.004, 0.008 |
| Inhibitory background | 0.14 | 0.10–0.25 |
| GABA decay | 10 ms | 10 ms initially |

The important quantity is the suppression of incorrect basal predictions without destroying useful fallback predictions.

A broadcast basal inhibitory pool will suppress correct and incorrect basal associations alike. Its benefit therefore depends on the contextual pathway being sufficiently informative.

I would first test the broad inhibitory mechanism, followed by selective local E→I learning if necessary.

For literal two-compartment compliance, the inhibitory conductance must instead target the unified dendrite, or basal and contextual prediction must be represented in distinct populations of two-compartment neurons.

---

## Intervention 3 — Activity-dependent synaptic consolidation

Introduce a slowly recovering local biochemical variable at each active presynaptic terminal or synapse.

The objective is to retain rapid acquisition on recently recruited pathways while reducing volatility on repeatedly activated pathways.

One inexpensive starting model is

\[
\frac{dc_j}{dt}=-\frac{c_j}{\tau_c},
\]

\[
c_j\leftarrow c_j+
A_c e_j(1-c_j),
\]

\[
\eta_j=\eta_{\min}
+(\eta_{\max}-\eta_{\min})(1-c_j).
\]

This uses local presynaptic activity alone. It does not track optimization gradients or squared prediction errors.

```metal
float c = consolidation[ch];

c *= exp(-elapsed_ms / 300000.0f);

float activation = min(1.0f, e * 0.5f);

c += 0.025f * activation * (1.0f - c);

float eta_local =
    0.003f + (0.016f - 0.003f) * (1.0f - c);

float dw =
    eta_local * zone_scale * e
    * (S_obs - r_use) / branch_norm;

W = clamp(W + dw, 0.0f, w_cap);
```

Use one update per eligible presynaptic channel per word. The trace must persist across chunks and decay over actual elapsed biological time.

| Parameter | Initial |
|---|---:|
| \(\eta_{\max}\) | 0.016 |
| \(\eta_{\min}\) | 0.003 |
| Consolidation time constant | 300 s |
| Increment | 0.025 |
| Basal cap | 0.40 |
| Oblique cap | 0.35 |

An axon-level trace is particularly inexpensive because every postsynaptic target sees the same presynaptic activation history for that channel.

This is a proposed phenomenological metaplasticity rule. Its biological and computational benefits require validation.

I would avoid raising the weight caps before measuring the fraction of synapses actually pinned.

---

## Intervention 4 — Replace symbolic allocation with local dendritic recruitment

This is necessary for the strict biological objective.

Use fixed sparse excitatory axons from the delayed sensory populations into candidate Area 4 neurons.

Each neuron maintains:

- Local presynaptic eligibility traces.
- Dendritic depolarization or calcium.
- A slowly varying intrinsic excitability variable.
- A local consolidation variable.
- Explicit PV-mediated competition.

An example plateau eligibility system is

\[
\tau_e\dot e_{ij}=-e_{ij}
\]

with positive spike-triggered increments, and

\[
\tau_p\dot p_i=-p_i+
H(V_{d,i}-\theta_p).
\]

Synaptic modification follows local overlap between eligibility and plateau activity.

```metal
elig *= exp(-dt / 150.0f);
elig += pre_spike;

plateau += (dt / 40.0f) *
    (float(Vd > -32.0f) - plateau);

float overlap = min(1.0f, elig) * plateau;

float ltp = 0.030f * overlap * (w_max - W);
float ltd = 0.002f * plateau * (1.0f - min(1.0f, elig)) * W;

W = clamp(W + ltp - ltd, 0.0f, w_max);
```

Apply the displayed plasticity increment at a defined 10 ms biochemical update interval during training. The eligibility and plateau traces evolve at the HH timestep.

Initial candidate settings:

- Trigram neurons receive sparse afferents from two distinct delay populations.
- 4-gram neurons receive sparse afferents from three delay populations.
- Presynaptic eligibility time constant of 150 ms.
- Plateau integration time constant of 40 ms.
- Explicit inhibitory competition limits simultaneous recruitment.
- Recently consolidated neurons gradually lose their initial recruitment bias.

For unknown words, fixed sensory novelty and contextual activity should still be available as causal neural inputs.

This removes the exact tuple dictionary and makes recruitment itself part of the physiological computation.

I would expect this intervention to require more calibration than the first three. Selectivity, collision rate, first-spike latency, and recruitment utilization must all be quantified before claiming equivalence to the current symbolic allocator.

---

## Intervention 5 — Separate semantic and 4-gram dendrites

The immediate Area 5 experiment should isolate the pathways.

One possible rearrangement of the current ten-branch model:

| Branch | Input |
|---|---|
| 0–3 | Direct previous word |
| 4 | Previous-two lexical trace |
| 5–6 | Trigram HH |
| 7 | 4-gram HH only |
| 8 | Semantic HH only |
| 9 | Dual STM |

This rearrangement introduces an STM congestion confound. A cleaner multibranch ablation would add a dedicated semantic branch while preserving all existing assignments and total axial loading.

Initial semantic settings:

```python
eta_oja = 0.008
semantic_projection_gain = 0.30
eta_semantic = 0.35
w_max_semantic = 0.025
```

Keep the semantic signal modulatory until its representation quality is established.

Before promoting Area 5 back into the flagship, measure whether neurons actually group words with similar continuation distributions, whether those groups remain stable over training, and whether they improve predictions on unseen contexts.

---

# 7. GPU speedups available in the current implementation

At 171 words/sec the existing system uses about 5.85 ms per processed word.

The 150 words/sec requirement permits 6.67 ms.

That leaves approximately **0.82 ms per word**, or 14% additional wall time.

## 7.1 Transpose the persistent LTM weight layout

Current layout:

```metal
W_out[global_e * NPRE + ch]
```

For a fixed channel accessed by adjacent HH threads, the memory stride is

\[
3424\times4=13,696\text{ bytes}.
\]

The sparse gather is poorly arranged for concurrent accesses.

Use a minicolumn-major transposed layout:

```metal
int wi =
    ((int(g) * NPRE + ch) * NE_MC) + int(tid);

float w = W_out[wi];
```

Adjacent excitatory threads then read adjacent floats.

This is my highest-priority memory-layout optimization candidate.

## 7.2 Eliminate the dense weight copy during evaluation

`cortex_5area.py:98–101` copies the entire weight matrix on every invocation, including `do_learn=False`.

The matrix contains

\[
2560\times3424=8,765,440
\]

FP32 weights, approximately 35.1 MB.

The copy adds approximately 70.1 MB of memory traffic per chunk.

Specialize the kernel at compile time:

```metal
if constexpr (LEARN) {
    // Copy and update weights.
} else {
    // Read directly from immutable W_in.
}
```

This should especially benefit short-chunk inference and generation.

## 7.3 Eliminate dense inter-area CPU materialization

For 256 words, `raw_pre` contains

\[
256\times15\times3424=13,148,160
\]

floats, approximately 52.6 MB.

`delayed_pre` creates another array of the same size.

The current implementation additionally transfers Area 4 outputs into NumPy, scans dense arrays, creates sparse lists, and returns them to MLX.

A GPU-side compact event-packing kernel can preserve the exact causal input stream while eliminating much of this host processing.

Use count, prefix-sum, and compact scatter with a lossless overflow path.

## 7.4 Specialize evaluation and training outputs

During evaluation:

- Skip plasticity eligibility construction.
- Skip branch pre-voltage accumulation when diagnostics are disabled.
- Remove the unused eligibility normalization.
- Keep prediction spike counts.
- Retain the physical teaching current for continuous teacher-forced evaluation.
- Disable optional plateau telemetry when measuring production throughput.

During training, avoid transferring `teach_spk`, `pred_spk`, and `n_plateaus` back to NumPy when the caller discards the result.

## 7.5 Reuse idle threadgroup lanes

The 128-thread LTM group currently simulates 64 excitatory and 16 inhibitory neurons.

There are 48 inactive logical lanes.

The proposed four additional dendrite-targeting inhibitory cells per minicolumn fit within the existing group size.

They will still incur instruction and state costs, and potentially additional SIMD divergence. The benefit is avoiding another separately dispatched cortical population.

All speedups require serial timing and parity validation. I would not promise a numerical throughput gain before profiling.

---

# 8. Proposed Exp 14 experimental sequence

I recommend recording the following criteria in `docs/EVIDENCE.md` before running anything.

## Phase A — Verification and instrumentation

Before modifying predictive learning:

1. Reproduce Exp 13b Arm A with a completely serialized configuration.
2. Persist OU and RNG state across chunks.
3. Verify chunk-size invariance with identical neural inputs and recruitment timing.
4. Establish the required RK4 spike-timing parity.
5. Record complete weight and intrinsic-excitability distributions.
6. Instrument pre-truncation active-list lengths.
7. Measure the actual burst confusion matrix.
8. Freeze a training-only vocabulary and recompute reference baselines.

There is a reproducibility discrepancy in the current repository. The saved `step2_exp13_btsp_abl16k.json` contains the earlier 12.91% and 9.43% arms, while the 25.52% result exists in the evidence ledger. The current 16k launcher also specifies `res_mix=0.55`. I could verify the 80k flagship configuration directly, but could not recover a complete serialized 13b Arm A configuration.

## Phase B — Controlled 16k ablations

| Arm | Change | Purpose |
|---|---|---|
| 14A | Reproduced flagship | Establish trustworthy anchor |
| 14B | Separate intrinsic feedback | Test spike calibration |
| 14C | Add dendritic inhibition | Test contextual override |
| 14D | Add local consolidation | Test stability |
| 14E | Combined successful changes | Primary accuracy candidate |
| 14F | Local physiological recruitment | Strict biological validation |
| 14G | Isolated semantic pathway | Test generalization |

Maintain the same seeds, corpus stream, timing, readout, and evaluation mask within each controlled comparison.

## Phase C — Scaling

Only advance successful mechanisms to 80k.

Also evaluate multiple training checkpoints against one common held-out stream occurring after the largest training prefix. This separates genuine scaling behavior from the differing difficulty of the historical evaluation slices.

### Suggested preregistered outcomes

| Metric | Intermediate milestone | Final 16k | Final 80k |
|---|---:|---:|---:|
| Top-1 | Beat matched Bigram | **>33%** | **>26.5%** |
| LinPPL | Beat matched Bigram | **<28** | **<35** |
| Throughput | ≥150 w/s | ≥150 w/s | ≥150 w/s |
| Teacher sensitivity | ≥99.5% | ≥99.5% | ≥99.5% |
| Non-target teacher FP | ≤0.01% | ≤0.01% | ≤0.01% |
| Lost active/eligible inputs | 0 | 0 | 0 |
| Solver discrepancy | 0 | 0 | 0 |
| Maximum matched spike error | ≤1 ms | ≤1 ms | ≤1 ms |

For historical continuity, report the original midrank Top-1 metric as well as a common tie policy shared with the count-based reference models. The existing references use optimistic ties while HH uses midranks. The reference Top-1 predictions on the audited splits happened to have no winning ties, but HH's integer readout still needs tie-frequency reporting.

---

# 9. The instrumentation that will settle this diagnosis

If I could add only one diagnostic output to the next run, it would be a per-token record containing:

```text
Context
    previous words
    conjunctive recruitment status
    prior activation count
    first conjunctive spike latency
    early conjunctive spike count

Target and winning competing assembly
    basal weight and mean Vd
    trigram weight and mean Vd
    4-gram weight and mean Vd
    STM and semantic drive
    intrinsic excitability
    somatic predictive spike count
    teaching spike count

Prediction
    total scored spikes
    target spike count
    target rank and tie count
    linear negative log likelihood
```

Then decompose the evaluation loss by:

- Silent versus spiking target.
- Seen versus unseen context.
- Unknown-word context.
- Exercised versus unexercised conjunction.
- Correct basal prediction overturned by context.
- Incorrect basal prediction rescued by context.
- Intrinsic excitability clamp occupancy.
- Weight saturation.

That would make it possible to assign measured contributions to the remaining 0.623 and 0.598 nats of cross-entropy deficit. The existing aggregate JSON files cannot support that exact causal decomposition.

---

# Final assessment

The evidence supports an encouraging conclusion.

**The current four-area circuit already contains useful higher-order predictive information.** Its main unresolved challenge is controlling how that information competes with basal excitation and becomes a calibrated population spike distribution.

The historical experiments trace a consistent progression:

- Exp 08 fixed catastrophic teaching contamination.
- Exp 09 demonstrated that local synapses can recover strong conditional associations.
- Exp 10 improved the conversion of those associations into spikes.
- Exp 11 demonstrated useful nonlinear context contributions.
- Exp 12 introduced efficient sparse multiarea execution.
- Exp 13 showed the importance of contextual explaining-away.

For Exp 14, I would focus first on **separating intrinsic feedback, introducing explicit dendritic inhibitory competition, and stabilizing frequently activated synapses**.

I would retain Area 5 as an independent research arm and postpone brute-force detector expansion.

Surpassing the historical trigram comparison remains an ambitious hypothesis. The current evidence does not justify promising that any particular parameter set will achieve it, especially under the simultaneous solver-parity, biological-locality, and throughput requirements.

The next decisive milestone is a genuinely calibrated, biologically compliant spiking predictor that reliably beats the matched bigram in both Top-1 and linear PPL. From there, the existing contextual representations provide a measurable opportunity to overtake the trigram.