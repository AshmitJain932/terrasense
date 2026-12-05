# Product Differentiation: Scored Opportunities

Scores run from 1 (low) to 5 (high). For **Development difficulty** and **Existing competition**, a *higher* score is
*worse*. The total is the sum of the six favourable criteria minus difficulty and competition. Scores are
judgement calls informed by the evidence in COMPETITIVE_ANALYSIS.md. They are not measurements.

| # | Opportunity | Novelty | Commercial value | Customer pain | Difficulty ↓ | Training data available | Competition ↓ | Defensibility | Time to prototype (5=fast) | Net |
|---|---|---|---|---|---|---|---|---|---|---|
| O1 | **Three-axis output contract**: model confidence, evidence quality and verification status kept as separate, never-merged quantities, with abstention | 3 | 5 | 5 | 2 | 4 | 2 | 3 | 5 | **21** |
| O2 | **Object-level calibrated change probability** (post-hoc verifier on object features plus temperature scaling), published with ECE and risk–coverage | 3 | 4 | 4 | 3 | 3 (OSCD) | 2 | 3 | 4 | **16** |
| O3 | **Temporal persistence filter on a seasonal baseline**: harmonic per-pixel baseline plus k-of-n persistence confirmation, with the delay vs. false-alarm trade-off reported | 2 (CCDC prior art) | 4 | 5 | 3 | 3 (S2 archive is free; labels scarce) | 3 | 3 | 4 | **15** |
| O4 | **Independence-aware cross-sensor corroboration**: S1 and S2 corroboration that is reported only when observations are temporally and physically independent; disagreement kept as a first-class record | 4 | 4 | 4 | 3 | 3 (Sen1Floods11) | 2 | 4 | 3 | **17** |
| O5 | **Evidence chain / provenance ledger**: hash-linked inputs, model version, configuration and reviewer history, reproducible on re-run | 2 | 4 | 4 | 2 | 5 (n/a) | 2 | 3 | 5 | **19** |
| O6 | **Grounded geospatial assistant** that answers only from stored observations with verifiable citations, plus a citation checker | 3 | 3 | 3 | 3 | 4 | 3 | 2 | 4 | **13** |
| O7 | Fine-tuning a geospatial foundation model (Prithvi or IBM/ESA TerraMind) for change detection | 1 | 3 | 2 | 4 | 3 | 4 | 1 | 2 | **2** |

## What each opportunity improves over existing practice

* **O1.** Incumbents expose a single score or alert. We expose three axes and a policy that refuses to collapse
  them: *"model is 0.93 confident; evidence quality LOW (62 % of the polygon cloud-masked in the post image);
  status: UNVERIFIED → abstain"*. The improvement is a UX and contract change backed by metrics. We are not claiming
  a new algorithm.
* **O2.** Pixel-level ECE is common in papers. Object-level calibration, evaluated on held-out *cities*, is what an
  analyst actually needs. The measurable target: lower object-level ECE and Brier score than the uncalibrated model
  at equal recall.
* **O3.** CCDC-style baselines already exist. The improvement is to fuse them *with* a deep bi-temporal detector:
  the DL model proposes a change and the temporal memory confirms or rejects it. We will report detection delay
  next to false-alarm reduction, which most change products do not do publicly.
* **O4.** Fusion papers report accuracy. We additionally report *corroboration rate* and decline to call two
  observations "corroborating" if they are not independent. For example, we will not count the same S2 scene
  twice, or count S1 acquired before the event as evidence of an event.
* **O5.** Reproducibility is mundane engineering, but it decides auditability in government and insurance
  procurement.
* **O7** scored last. PANGAEA shows GFMs do not consistently beat a supervised UNet, and fine-tuning large GFMs on
  CPU is infeasible in our environment. It is deferred as a later experiment with a clear go/no-go metric.

## Positioning statement (only claims we can defend)

> TerraMind Verify does not sell pixels and does not claim the most accurate detector. It reports a change only
> when the evidence supports it, says why when it does not, and publishes the reliability metrics behind every
> decision.

Banned claims (see the brief §9): "better than Planet", "world's best", "first of its kind". Every comparative
statement in our materials must point to a row in `research/benchmark_results.csv`.
