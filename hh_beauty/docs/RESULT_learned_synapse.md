# Result: data-learned E -> PV synapse in Exp 24 (16k), basic version

- Spec: docs/SPEC_learned_synapse.md on hh-beauty `main`.
- Basic version, at the user's request: plain Tsodyks–Markram fitted on all 749 in-vivo CA1 connections; no correction net.
  - Parameters: U 0.615, tau_D 44 ms, tau_F 36 ms.
  - Kernel update vs the trained synapse: max error 5e-14. Fixed-point summation error <= 0.002.
- Calibration: L5 cells fire in fast bursts, so the mean efficacy in the first training chunk was 0.362, giving c = 2.76. The mean
  E -> PV drive is unchanged; inhibition is stronger at burst onset and weaker within a burst.
- Runs: one run per arm, launched in parallel on the GPU, with the same seeds and data (runs/exp24_16k_{ctrl,stp}.log).

| Metric | Static control | Learned synapse | Delta |
|---|---|---|---|
| T1 (full model) | 34.09% | 34.19% | +0.10 pp |
| LinPPL (full model) | 27.33 | 27.76 | +0.43 |
| Re-check eval: T1 / LinPPL | 34.24% / 26.96 | 34.24% / 27.97 | 0.00 pp / +1.01 |
| Z0 (target got zero prediction) | 18.2% | 20.3% | +2.1 pp |
| Teach burst rate / false-positive bursts | 99.66% / 0.0022% | 99.12% / 0.0065% | no runaway |
| Speed | 62.9 w/s | 63.0 w/s | no cost |

- Within-run evaluation noise is about 0.4 PPL: the control failed Exp 24's own order-invariance assert with dPPL 0.37 > 0.30,
  after printing all its numbers.
- **I2 (stability) PASS:** no runaway, rates essentially unchanged.
- **I3 (no harm, delta PPL <= +0.3): FAIL on this single run.** Delta is +0.43 on the main eval and +0.72 on the mean of both evals.
  - T1 is unchanged.
  - The loss comes from more silent targets (Z0 +2.1 pp). Stronger inhibition at burst onset suppresses weakly driven targets.
  - With one run per arm, the difference is about one noise unit; it is not yet established.
- **Not adopted as default.** The switch stays off unless HB_STP=1.
