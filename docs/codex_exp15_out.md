# Experiment 15 — Engineering plan

**My recommendation is to prioritize conditional memory, dendritic competition, and spike conversion before expanding cortical capacity.** Exp 14 has already demonstrated that the architecture can beat the bigram reference. The remaining problem is how effectively the cortex retrieves and expresses its more specific memories.

I inspected the current kernels, training runner, saved results, and reconstructed the causal allocation statistics directly from TinyStories. The coverage figures below are calculated from your actual splits. Proposed parameter values and performance targets are experimental hypotheses, pending HH simulation.

## 1. Quantifying the remaining gap

| Metric | 16k | 80k |
|---|---:|---:|
| Scored tokens | 1,983 | 1,781 |
| Current HH Top-1 | 29.55% | 22.80% |
| Trigram Top-1 | 32.93% | 26.12% |
| Exp 15 target | >33% | >26.5% |
| **Additional net correct predictions required** | **69** | **66** |
| Current LinPPL | 52.82 | 67.86 |
| Target LinPPL | <28–35 | <35–42 |
| Required NLL reduction | 0.412–0.635 nats | 0.480–0.662 nats |

Your direct-weight diagnostic at 32.02% corresponds to 635 correct predictions. Perfectly reproducing that ranking would still leave **20 additional correct predictions** necessary on 16k.

That establishes two separate engineering problems.

- Improve the information stored and retrieved by the synapses.
- Improve the conversion of that information into predictive HH spikes.

The first is essential to beating Trigram. The second is particularly important for perplexity.

---

# 2. Priority 1 — Fix conditional memory and basal competition

**Expected impact — highest Top-1 priority.**

There are three interacting problems here.

## 2.1 Your 160 DI neurons are effectively one synchronized inhibitory population

Examine `src/hh_cortex_lm/cortex_5area.py:215–228`:

```metal
if (ch >= 512 && ch < 3072)
    csum += tg_act_val[idx];

tg_conj_drv = csum;

if (isDI && w_conj_to_di > 0.0f && tg_conj_drv > 1e-4f)
    gAi += w_conj_to_di * tg_conj_drv;
```

Then lines `370–385`:

```metal
pv_step_tpl<1>(lut4, Vs, h, n, I_bg_i, gAi, dt);

if (nDIs > 0 && w_di_to_basal > 0.0f)
    gG_basal += (float)nDIs * w_di_to_basal;
```

Together with identical initial DI states at `588–590`, this produces a significant problem.

All 160 DI neurons have:

- Identical initial membrane and gating states.
- Identical excitatory conductance inputs.
- Identical background currents.
- Identical deterministic HH dynamics.
- No independent heterogeneity or OU perturbation.

Consequently, barring numerical divergence, they generate the same spike train.

Each minicolumn therefore receives synchronized inhibitory jumps of

\[
\Delta g_{\mathrm{GABA,basal}}
=4(0.012)=0.048.
\]

With \(\tau_{\mathrm{GABA}}=10\) ms, an isolated volley leaves only

\[
0.048e^{-20/10}=0.00650
\]

after 20 ms.

The circuit has neither graded recruitment nor a reliable mechanism for maintaining inhibition throughout predictive competition.

### A second problem is timing

`cortex_5area.py:821–837,862–865` injects the previous-word basal drive immediately into the first delayed prediction bin. Area 4 must first integrate its coincidence inputs and generate actual spikes.

This gives basal excitation a head start whenever the conjunctive detector fires late.

A DI spike arriving after the generic assembly has fired cannot remove a spike already counted by the decoder.

### A third problem is indiscriminate inhibition

At `314–327`, the same inhibitory conductance reaches all four basal branches of every excitatory neuron.

For a frozen NMDA magnesium block, adding inhibitory conductance changes the local equilibrium by

\[
\Delta V_\infty=
\frac{g_I(E_I-V_{\infty,0})}{G_0+g_I}.
\]

The effectiveness depends on the pre-existing branch conductance and voltage. A fixed inhibitory volley cannot guarantee suppression of a strongly driven generic branch.

Furthermore, the DI circuit receives the same excitation from a frequently reinforced conjunction and a newly allocated, effectively untrained conjunction.

**The circuit needs graded, familiarity-dependent recruitment and better temporal alignment.**

## 2.2 `res_mix=1.0` directly suppresses trigram learning

This is the most important plasticity issue.

`cortex_5area.py:412–452` implements

\[
S=\mathbf 1[N_{\mathrm{teach}}\ge5]
\]

\[
r_{\mathrm{guard}}
=\max\left(
\sigma\left(\frac{\overline V_s+34}{2.5}\right),
\min(1,0.28N_{\mathrm{pre}})
\right)
\]

and, for oblique branches,

\[
r_{\mathrm{use}}=\max(r_{\mathrm{loc}},r_{\mathrm{guard}}),
\]

where

\[
r_{\mathrm{loc}}=
\sigma\left(\frac{\overline V_d+20}{8}\right).
\]

The synaptic update is

\[
\Delta w_{ij}=
\frac{\eta_j\eta_{\mathrm{conj}}e_j}
{0.25+\sum_{k\in b}e_k^2}
(S_i-r_{\mathrm{use}}).
\]

Consider a correct target neuron whose trigram synapse is still weak.

| Predictive spikes | Minimum guard | Maximum positive teaching error |
|---:|---:|---:|
| 0 | 0 | 1.00 |
| 1 | 0.28 | 0.72 |
| 2 | 0.56 | 0.44 |
| 3 | 0.84 | 0.16 |
| 4+ | 1.00 | **0.00** |

A correct prediction produced by another pathway can completely veto potentiation of the trigram synapse.

Conversely, the basal branches always learn using `r_loc` alone. DI inhibition lowers their voltage, which can increase their subsequent positive learning error and decrease their depression on misses.

This creates a compensatory mechanism that can partially undo the intended shunt.

There is another implementation detail worth correcting. `eta_conj=1.60` currently boosts **all branches 4–7**, including the generic skip-bigram pathway on branch 4, as established by `494–503` and `439`.

## 2.3 The 97-token error bucket contains multiple failure mechanisms

I reconstructed your causal allocator from `conjunctive_hh.py:539–577,613–630`, including the 256-token chunk boundary.

Here are the actual training opportunities for your examples.

| Context → target | Context occurrences | Target occurrences | Context occurrences after allocation became active | Correct teaching opportunities after allocation |
|---|---:|---:|---:|---:|
| `mom can → i` | 2 | 1 | 0 | **0** |
| `saw a → big` | 49 | 16 | 46 | **16** |
| `that it → s` | 18 | 11 | 16 | **11** |
| `s not → nice` | 2 | 2 | 0 | **0** |
| `day she → saw` | 19 | 5 | 17 | **4** |
| `can i → touch` | 4 | 1 | 2 | **1** |

These are opportunities for learning, assuming the detector actually fired in time.

The distinction is critical.

`saw a → big` is an excellent experiment for diagnosing dendritic competition and residual learning.

`mom can → i` cannot be recovered through stronger DI alone. Its assigned trigram neuron never had an opportunity to learn that continuation after recruitment.

Across the entire 16k split:

- 1,687 trigram detectors allocated.
- **612 allocated detectors never encounter their context again during training.**
- 1,613 evaluation positions match allocated contexts.
- 89 match detectors with zero post-allocation training occurrences.
- **564 match contexts with zero post-allocation occurrences of the correct continuation.**

Therefore, the 97 misses cannot all be attributed to overpowering basal excitation.

## 2.4 Exp 15A — Familiarity-dependent DI and independent conditional learning

I would implement the following two interventions as separate arms, then combine them.

### A1. Presynaptic familiarity-controlled DI

Give each conjunctive axon a slow, bounded presynaptic facilitation trace \(F_j\), updated from its own actual early spikes.

```metal
// Continuous decay, time measured in seconds
F *= exp(-dt_s / 600.0f);

// At the end of predictive eligibility accumulation
float x = min(1.0f, 2.0f * eligibility);
F += 0.18f * x * (1.0f - F);
```

Use the **previously accumulated** trace for transmission. Never use the completed current-word eligibility to modify earlier bins.

At full activation, familiarity reaches approximately 0.33 after two exposures, 0.63 after five, and 0.86 after ten, ignoring decay.

Drive explicit DI neurons through heterogeneous excitatory synapses.

```metal
float maturity = F_pre * sensory_reliability;
float drive = 0.0f;

if (is_tri)
    drive = 0.045f * maturity * presyn_release;

if (is_fourgram)
    drive = 0.045f * 0.35f * maturity * presyn_release;

gAi += di_afferent_gain * drive;
```

Initial parameters:

| Parameter | Proposed value |
|---|---:|
| Four DI afferent gains per minicolumn | 0.65, 0.85, 1.05, 1.25 |
| DI background current heterogeneity | SD 0.04 |
| Additional fixed afferent heterogeneity across columns | ±10% |
| DI → basal conductance sweep | 0.012, 0.018, 0.024 |
| Basal GABA reversal | −75 mV |
| GABA decay sweep | 10, 15 ms |
| Known-word sensory reliability | 1.0 |
| Ambiguous sensory afferent reliability | 0.20–0.30 |

Implement ambiguous-input attenuation through fixed weaker afferents from the unresolved sensory population, propagated locally into conjunctive axon recruitment. No linguistic probability or answer-dependent signal is required.

Retain the existing Wang–Buzsáki HH integration and explicit GABAergic synapses.

**Primary diagnostic:** measure the first DI spike relative to the first generic competing assembly spike. If inhibition consistently arrives too late, increase the early Area 4 AMPA input from `0.028` to `0.036`, while measuring partial-match false positives.

The relevant Area 4 dynamics are at `conjunctive_hh.py:371–388,579–612`.

### A2. Remove the somatic veto selectively from trained trigram branches

Use the presynaptic familiarity trace to interpolate between residual and independent branch learning.

```metal
float rloc = sigmoid_voltage(vd_mean, -20.0f, 8.0f);
float guarded = max(rloc, r_guard);

if (is_basal)
    r_use = rloc;
else if (is_trigram) {
    float m = F_pre * sensory_reliability;
    r_use = mix(guarded, rloc, m);
}
else if (is_fourgram)
    r_use = mix(guarded, rloc, 0.5f * F_pre);
else
    r_use = guarded;
```

This must move inside the per-synapse update at `445–453`, because different presynaptic axons sharing a branch can have different familiarity.

Keep `r_intrinsic` completely independent.

Split the current learning multipliers:

```text
eta_basal  = 1.00
eta_skip2  = 0.75
eta_tri    = 1.60
eta_4gram  = 1.35
eta_apical = 1.00
```

I would also test an independent conditional-learning arm with a bounded efficacy rule on trigram synapses:

\[
\Delta w_{ij}=
\alpha_j x_j
\left(w_{\max}S_i-w_{ij}\right).
\]

Under stationary, equally weighted exposures, its expected fixed point is

\[
w_{ij}^{*}=w_{\max}P(S_i=1\mid j\text{ active}).
\]

This gives a much cleaner mathematical test of whether independent conditional learning fixes the interference. It uses only presynaptic activity, the local synaptic efficacy, and a postsynaptic burst signal.

Start with `α=0.08`, decreasing toward `0.015` through the existing presynaptic consolidation mechanism. Use `wmax=0.35` initially and retain familiarity-dependent DI.

The fixed-point interpretation applies to detector-conditioned burst probabilities. Actual detector selectivity and transmission reliability still determine how closely that approximates the linguistic conditional distribution.

---

# 3. Priority 2 — Close the spike gap and attack LinPPL

**Expected impact — highest PPL priority.**

## 3.1 Quantifying the silence penalty

The decoder at `experiments/exp04_code_sparsity_graded.py:111–113` and scorer at `exp14_calibrated_sst_consolidation.py:231–246` give, for disjoint ten-cell assemblies,

\[
P_i=\frac{C_i+0.15}{M+38.25},
\]

where \(C_i\) is the assembly's predictive spike count and \(M\) is the total predictive spike count across scored assemblies.

With a fixed denominator, improving a target from zero spikes to one spike saves

\[
\ln\frac{1.15}{0.15}
=\boxed{2.037\text{ nats}}.
\]

For the 16k split, 27.7% silent targets correspond to approximately 549 positions.

| Intervention, idealized fixed denominator | Resulting LinPPL |
|---|---:|
| Current | 52.82 |
| Recover 25% of silent targets with one spike | 45.87 |
| Recover 50% | 39.84 |
| Recover 75% | 34.59 |
| Recover 100% | 30.03 |

Even recovering every silent target with one additional spike would leave PPL around 30 under this idealization.

**Getting below 28 requires better probability mass allocation among already-active assemblies as well.**

The OU sweep provides particularly strong evidence. Reducing noise from 2.2 to 0.8 more than doubles silence. Noise is currently providing stochastic threshold crossing for legitimate weak synaptic memories.

## 3.2 Exp 15B — Increase weak synaptic transmission without raising tonic current

Keep the successful high-SNR operating point:

```text
I_bg_e       = 6.80
OU           = 2.20
pv_scale     = 0.60
tau_NMDA     = 30 ms
burst_th     = 5
I_teach      = 12.5
```

Test a saturating AMPA efficacy relationship at `cortex_5area.py:238–250`.

```metal
float K = 0.015f;
float gain = 1.0f + 0.60f * K / (K + wv);

float ampa_release = wv * r * gain;
float nmda_release = wv * r;

drv_A[br] += ampa_release;
drv_N[br] += nmda_release;
```

This represents an experimentally proposed nonlinear relationship between local synaptic efficacy and AMPA receptor-mediated conductance.

| Synaptic weight | AMPA multiplier |
|---:|---:|
| 0 | Zero transmitted current |
| 0.005 | 1.45× |
| 0.015 | 1.30× |
| 0.050 | 1.14× |
| 0.200 | 1.04× |

It preferentially boosts weak existing synapses without injecting independent background current.

Sweep `gain_max−1 ∈ {0.30, 0.60}` and `K ∈ {0.010, 0.020}`.

This can also increase weak incorrect activity, particularly from the widespread small initialized weights. Reject configurations that improve silence by substantially increasing competing spike mass.

### B2. Increase assembly size only if necessary

Test `p_ltm=48`, producing 12 cells per word.

Under independent spike variability, the relative standard deviation decreases by

\[
1-\sqrt{10/12}=8.7\%.
\]

The computational increase is substantial compared with that improvement.

The logarithmic floor associated with a one-spike event also changes with assembly size. Keep the original linear-rate scoring definition for comparisons.

I would prioritize the AMPA intervention and improved conditional retrieval first.

### Required diagnostics

Record these separately for correct and competing assemblies:

- Predictive spike counts and first-spike latencies.
- Basal and oblique mean voltage and plateau duration.
- Synaptic AMPA/NMDA drive.
- DI onset and integrated basal inhibition.
- Target silence partitioned by direct-weight rank.
- NLL contribution from silent and nonsilent targets.

The logged H-2 top-rank tie rate is 2.77%, approximately 55 tokens. Your scorer uses midrank, so tied winners lose Top-1. Preserve that scoring convention and measure how many ties are resolved through improved neural discrimination.

---

# 4. Priority 3 — Give Area 2 genuine story-specific memory

**This is the intervention I would pursue to exceed the statistical trigram reference.**

The existing Area 2 encoding is substantially more collision-prone than the nominal 8:1 compression suggests.

`src/hh_cortex_lm/cortex.py:686–706,741–751` assigns each word two random item channels out of 32.

Consequently,

\[
\frac{256\times2}{32}=16
\]

word associations per channel on average.

The probability that two distinct word codes share at least one item channel under this random scheme is

\[
1-\frac{\binom{30}{2}}{\binom{32}{2}}
=12.30\%.
\]

Persistent activity from multiple recent words rapidly produces ambiguous item evidence.

## 4.1 Exp 15C — Repartition the existing 800 excitatory item neurons

You already have four populations containing 200 excitatory and 50 inhibitory HH neurons each.

Use this existing population budget.

| Property | Exp 14 | Exp 15C |
|---|---:|---:|
| Item populations | 4 | 4 |
| Excitatory HH neurons | 800 | 800 |
| PV neurons | 200 | 200 |
| Item channels | 32 | **256** |
| Cells per channel | 25 | 3–4 |
| Channels driven per word | 2 random | 1 dedicated |
| Item identity collisions | Extensive | Zero for represented vocabulary |

Use fixed, randomly permuted sensory projections. Avoid host-side occurrence counts or a symbolic cache.

Implementation changes:

- Give Area 2 a separate `NGRP=64` specialization.
- Use `grp_id = tid * 64 / 200` for excitatory neurons.
- Normalize each population readout by its actual group size.
- Replace the fixed 96-channel STM reshape in `cortex_5area.py:841–847`.
- Preserve Area 1's existing context groups.
- Reuse the unused Area 5 channel bank `3072:3328` while semantic processing is disabled.

The relevant STM kernel parameters are at `cortex.py:225–269,350–355` and `cortex_5area.py:780–795`.

### Apical continuity pathway

Give dedicated item populations weak excitatory projections to Area 3 assemblies sharing the same fixed sensory afferent.

Start with:

```text
Item → matching apical synapse  = 0.006
Sweep                           = 0.003, 0.006, 0.012
Apical axial conductance        = 0.035, 0.045
Item release decay              = 300 ms
```

Use branch 9 for item identity and branch 8 for broader context.

Maintain a weak, locally plastic cross-assembly apical projection for associations such as character–pronoun and character–action.

The direct continuity pathway should provide subthreshold facilitation. It must not independently cause sustained prediction of every recently active word.

A suitable local control is presynaptic short-term depression, already partially implemented at `cortex.py:263–267`.

For the first arm:

```text
STP U             = 0.20
Recovery          = 500 ms
Item sensory gain = 4.2
g_CAN_max         = 0.22
Ca jump           = 0.70
```

Measure performance separately on repeated content words, repeated function words, and novel words.

Of particular interest, my reconstruction finds approximately **709 scored 16k targets and 635 scored 80k targets whose previous same-story occurrence was at least ten tokens earlier**. That provides a sizable test set for memory extending beyond immediate local context.

Graded persistent firing has experimental precedent in entorhinal cortex, although these specific parameter choices require validation in your model. [Egorov et al., 2002](https://www.nature.com/articles/nature01171)

## 4.2 Specialized boundary neurons and physiological STM clearing

`conjunctive_hh.py:546–560` explicitly rejects EOS in every context position, including when `allow_unk=True`.

Meanwhile, `cortex_5area.py:739–753` continuously carries preceding context across boundaries.

I would introduce **16 boundary-sensitive pyramidal HH cells and four inhibitory HH cells**, driven by the observed EOS sensory event.

Human medial temporal boundary-responsive neurons provide motivation for this circuit. Their existence does not establish that a specific global STM-clearing mechanism is biological. [Zheng et al., 2022](https://www.nature.com/articles/s41593-022-01020-w)

### An important biophysical obstacle

Your existing Area 2 calcium time constants are 5–60 seconds.

See `cortex.py:245–251,657–675`.

After 50 ms of perfect GABAergic silencing, the remaining calcium is

\[
e^{-0.05/5}=99.00\%
\]

to

\[
e^{-0.05/60}=99.92\%.
\]

A short inhibitory pulse alone therefore leaves essentially all the biochemical memory intact. The old assembly can resume firing when inhibition decays.

### Proposed boundary mechanism

Use a boundary-triggered inhibitory volley together with a continuously evolving inhibitory modulation of persistence.

```metal
// Additional conductance from actual boundary interneuron spikes
g_boundary *= exp(-dt / 30.0f);
g_boundary += 0.020f * n_boundary_I_spikes;

// Slow boundary-triggered modulatory trace
B *= exp(-dt / 300.0f);
B += 0.20f * boundary_release * (1.0f - B);

// Hypothesized modulation of calcium clearance
float clearance = 1.0f / tau_can_ms + B / 35.0f;
c_can *= exp(-dt * clearance);
```

The additional calcium-clearance term is a biological modeling hypothesis. Validate it independently against a simpler persistence mechanism sustained by recurrent firing with faster calcium decay.

Do not directly assign `c_can=0`, reset membrane states, or clear all synapses.

Use the boundary response to activate a decaying onset population with approximately 300 ms persistence.

Permit the following Area 4 conjunctions:

```text
BOS + once
BOS + once + upon
```

Prevent contexts that combine words from opposite stories. An EOS context is valid only in the oldest relevant position, with longer pre-boundary traces suppressed physiologically.

Trigger the boundary circuit when EOS is actually observed, including its sensory teaching onset. Never expose the upcoming EOS during its own prediction period.

### Expected coverage

Using the runner's evaluation mask, I count 54 boundary-context positions on 16k and 48 on 80k. The 16k set contains 18 occurrences of `once upon a` following EOS.

The bigram reference already predicts 36 of these 54 positions correctly. Boundary-specific improvement has limited direct headroom. Its greater potential is eliminating stale story activity throughout subsequent trials.

---

# 5. Priority 4 — Expand Area 4 selectively

## 5.1 Exact capacity and allocation analysis

I replayed the current causal allocation policy with alternative capacities and thresholds.

Each entry below gives **evaluation positions matching an allocated detector / positions with at least one correct post-allocation training continuation**.

| Area 4 configuration | 16k | 80k |
|---|---:|---:|
| Tri 2,048, min_seen=2 | 1,613 / 1,049 | 1,438 / 1,136 |
| Tri 4,096, min_seen=2 | 1,613 / 1,049 | 1,583 / 1,172 |
| Tri 2,048, min_seen=1 | 1,523 / 1,057 | 1,356 / 1,093 |
| Tri 4,096, min_seen=1 | 1,746 / 1,101 | 1,562 / 1,173 |
| 4-Gram 512, min_seen=3 | 629 / 372 | 499 / 372 |
| **4-Gram 1,024, min_seen=3** | **821 / 415** | **638 / 440** |
| 4-Gram 1,024, min_seen=2 | 745 / 428 | 603 / 416 |

Several conclusions follow immediately.

**Doubling trigram capacity alone produces zero additional coverage on 16k with the current threshold.** Only 1,687 of 2,048 slots are used.

On 80k, increasing trigram capacity to 4,096 gives 145 additional matching positions, but only 36 additional positions with correct post-allocation teaching support.

The existing 2,048-slot bank fills at approximately training token 23,396. With `min_seen=1`, it fills around token 6,950.

My recommended sequence is:

1. Increase 4-Gram capacity to 1,024, retaining `min_seen=3`.
2. Test 4,096 trigrams at `min_seen=2` on 80k.
3. Test 4,096 trigrams at `min_seen=1` on 16k.
4. Investigate faster causal neuron recruitment before further expansion.

As a sensitivity calculation, converting 10% of the additional correct-support positions into net wins would yield approximately +0.22 pp and +0.38 pp from wider 4-Grams on 16k and 80k respectively. These are scenario estimates, not measured accuracy gains.

### The larger opportunity is earlier recruitment

`conjunctive_hh.py:613–630` allocates only after completing an entire chunk.

This means a detector can miss several useful teaching events even after meeting its recruitment threshold.

A more physiological successor is local coincidence-dependent spine capture, with an eligibility trace from active afferents and a postsynaptic dendritic plateau recruiting the relevant synapses during the event.

This would also address a scientific limitation of the current implementation. `seen_cnt`, `alloc_map`, and tuple matching at `371–380,539–574` constitute externally managed exact-context bookkeeping. For a strict biological-memory claim, these should ultimately be replaced with local competitive recruitment and actual afferent synapses.

## 5.2 Why 80k TriCtx underperforms NoTri

This is substantially explained by **context composition**.

`exp14_calibrated_sst_consolidation.py:248–254` defines TriCtx through membership in `alloc_map`. It does not require a correct or timely HH detector spike.

I stratified your reference models using the same membership criterion.

| 80k stratum | Tokens | Bigram T1 | Trigram T1 | Bigram PPL | Trigram PPL |
|---|---:|---:|---:|---:|---:|
| Allocated, both context words known | 583 | 25.56% | **33.28%** | 26.52 | **21.32** |
| Allocated, contains `<unk>` | 855 | 19.42% | 20.82% | 52.00 | 46.68 |
| All allocated | 1,438 | 21.91% | 25.87% | 39.58 | 33.98 |
| Unallocated | 343 | 24.49% | — | 35.87 | — |

**59.46% of allocated contexts contain `<unk>`, compared with 9.62% of unallocated contexts.**

The reference trigram improvement on allocated known-word contexts is 45 net correct predictions. It is only 12 net predictions on the much larger ambiguous group.

On 16k, the corresponding reference advantage is even more concentrated:

- Known-word allocated contexts contribute **96 net wins**.
- Ambiguous allocated contexts contribute 11 net wins.

This strongly supports familiarity-dependent DI with attenuated recruitment from ambiguous sensory afferents.

The saved 80k saturation diagnostics also show that widespread weight saturation is unlikely to be the main explanation:

```text
Basal saturation       0.0015%
Trigram saturation     0.0001%
i_exc lower clamp      4.38%
Maximum active inputs  44 / 160
Maximum eligibility    49 / 224
Overflow               0
```

A maximum weight reaching its cap does not establish population-level saturation.

Also, 14H-2 and 14S differ in NMDA gain, learning rates, and consolidation parameters at `exp14_calibrated_sst_consolidation.py:439–462`. Their difference cannot be attributed solely to training length.

## 5.3 Skip-bigrams

You already have \(w_{t-2}\rightarrow w_t\).

See `cortex_5area.py:498,822–832`.

It occupies channels `256:512` and branch 4.

Adding \(w_{t-3}\rightarrow w_t\) provides some additional sparse coverage. I count 50 positions on 16k and 18 on 80k where that association has training support and neither of the preceding two individual-word associations does, excluding story crossings.

That makes it a relatively low-priority intervention.

If implemented, use a weak delayed sensory trace and independent local learning multiplier around `0.4–0.6`. Do not allow it to recruit DI.

---

# 6. GPU engineering and throughput

At 166.1 words/sec, the 80k flagship consumes approximately

\[
6.02\text{ ms/word}.
\]

The 140 words/sec requirement permits

\[
7.14\text{ ms/word}.
\]

**Your incremental budget is approximately 1.12 ms/word, or 18.6%.**

Doubling both conjunctive banks adds 3,200 HH neurons, approximately 26.2 MB of dense Area 3 weights, and approximately 39.3 MB of additional dense conjunctive rate output per 256-word chunk.

I would implement these optimizations first.

| Optimization | Relevant code |
|---|---|
| Perform sparse active-bin compaction directly on Metal and avoid dense CPU transfers | `cortex_5area.py:635–715,834–868` |
| Replace dense per-word consolidation decay with timestamped lazy decay on active axons | `686–711` |
| Generate shared DI input once during sparse packing instead of summing it independently in every minicolumn | `215–224` |
| Cache fixed decay envelopes and STM population parameters | `758–768,821–825` |
| Preserve `[mc,channel,tid]` weight layout | `238–245,606–608` |
| Skip learning-only reductions and output transfers throughout evaluation | `171–196,398–454` |

When widening Area 4, update every hardcoded channel boundary, initialization slice, DI range, branch mapping, sparse eligibility mapping and weight diagnostic. In particular, leaving the DI check at `ch < 3072` would silently exclude a substantial fraction of expanded conjunctive inputs.

Do not assume these optimizations guarantee the throughput target. Measure end-to-end synchronized training and evaluation separately.

---

# 7. Self-organizing Area 3 assemblies

**Defer this until after the Trigram sprint.**

The fixed disjoint representation gives you a controlled experimental substrate for studying retrieval and spike conversion.

Introducing learned overlapping assemblies immediately introduces additional sources of variability:

- Assembly recruitment failures.
- Unequal assembly size.
- Code overlap.
- Catastrophic interference.
- Changes to the meaning of the existing decoding metrics.

The clean biological follow-up would use sparse fixed sensory afferents, explicit HH PV competition, and local bounded Hebbian recruitment:

\[
\Delta w_{ij}
=
\eta x_j
\left[
y_i(w_{\max}-w_{ij})
-\lambda(1-y_i)w_{ij}
\right]
\]

where \(x_j\) is local sensory eligibility and \(y_i\) is a postsynaptic calcium or plateau response.

Use slow intrinsic homeostasis and inhibitory plasticity to prevent monopolization. No algebraic winner selection.

Evaluate frozen assemblies through independent sensory probes and measure stability, overlap, dead cells, and retrieval accuracy before integrating the language-learning task.

---

# 8. Recommended Exp 15 preregistration

I would run the following arms serially.

| Arm | Change | Main diagnostic |
|---|---|---|
| **15A0** | Exact H-2 reproduction plus detailed telemetry | Establish paired baseline |
| **15A1** | Independent mature trigram learning, separated skip learning rate | Correct post-allocation weight margins |
| **15A2** | Heterogeneous familiarity-scaled DI | Early generic spike suppression |
| **15A3** | A1 + A2 | Conditional retrieval and interference |
| **15B1** | A3 + weak-synapse AMPA gain | Silence and LinPPL |
| **15C1** | B1 + 256 dedicated item channels | Long-lag repeated-word prediction |
| **15C2** | C1 + physiological boundary circuit | Cross-story interference |
| **15D1** | Best arm + 1,024 4-Gram neurons | Higher-order retrieval |
| **15D2** | Best arm + 4,096 trigram neurons | 80k generalization |

Suggested intermediate engineering gates:

| Metric | 16k gate | 80k gate |
|---|---:|---:|
| Top-1 | >33% | >26.5% |
| Top-5 | >55% | >49% |
| First LinPPL milestone | <35 | <42 |
| Stretch LinPPL | <28 | <35 |
| Silent target | <12% | <15% |
| Burst sensitivity | ≥99% | ≥99% |
| Burst FP | ≤0.001% | ≤0.001% |
| Sparse overflows | 0 | 0 |
| Throughput | ≥140 w/s | ≥140 w/s |

Measure burst confusion across the entire training stream. The current runner samples only the final two chunks at `171–192`.

Preserve the legacy split for direct comparison, then confirm the winner using a training-only vocabulary and identical reference scoring masks. The current runner constructs its vocabulary over the combined training and evaluation prefix at line 377, and the trigram reference begins evaluation one token later than the HH scorer.

Finally, the repository's solver contract needs explicit attention. `docs/BENCHMARKS.md:50–54` records six spike discrepancies for the historical `full_mid_lut` solver at 0.10 ms. That result does not establish the parity of the current multibranch kernel. The 11-compartment architecture also extends the literal two-compartment contract in `AGENTS.md`. Document that architectural extension and verify the relevant solver against the high-precision reference before claiming full biological and numerical compliance.

## Bottom line

My ranking is:

1. **Independent conditional trigram learning plus familiarity-dependent, temporally effective DI.**
2. **Weak-synapse transmission calibration to eliminate legitimate silent predictions.**
3. **Dedicated persistent item assemblies with physiological story-boundary suppression.**
4. **Earlier conjunctive recruitment and wider 4-Gram capacity.**
5. **Additional trigram capacity on 80k.**

The strongest finding is that the known-word, allocated contexts alone contain a **96-token statistical trigram advantage on 16k**, while you need 69 net additional correct predictions. Your current cortex already wins on numerous positions where trigram fails.

Preserving those wins while recovering specific conditional memories is the most convincing route past the reference.

The PPL target is harder. I would treat `<35` on 16k as the first major calibration milestone. The available evidence does not yet justify promising `<28` from these interventions alone.

All analysis was read-only. No model code was changed or new HH benchmark run.