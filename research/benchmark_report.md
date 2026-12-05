# Benchmark report: TerraMind Verify on OSCD (Experiments 1, 4, 5, 6)

**Bottom line.** On the 10 OSCD test cities, the verification layer roughly **triples the precision of what is
claimed**, compared with the detector it wraps:

- object precision 0.628 vs 0.415;
- false-positive objects 0.58 vs 1.62 per km²;
- pixel precision 0.733 vs 0.334.

The cost is recall: it finds 36.1% of ground-truth objects, against 41.4% for the raw ensemble and 85.5% for the
classical CVA baseline. The underlying detector is **weak in absolute terms**: pixel F1 is 0.26 for the ensemble
and 0.30 after verification, well below published OSCD results.

Several things did **not** work as designed:
- the policy-threshold selection;
- Platt calibration;
- the object verifier under clouds.

They are reported below.

All numbers come from one run of `research/experiments/run_benchmarks.py`:
- created 2026-12-05 17:08 UTC, code at commit `8e30d58`;
- data manifest sha256 `ee482cc8…`;
- ensemble version `21808029e914f4a7`;
- verifier sha256 `ef12581f…`.

They are rendered by `make_report_tables.py` into `benchmark_tables.md` (tables 1–5, reproduced below) and by
`error_breakdown.py` into `error_tables.md`. No number in this report was typed in by hand from memory; each one
can be traced to those files.

## 1. Protocol

| Item | Setting |
|---|---|
| Data | OSCD (Daudt et al., 2018), 13-band Sentinel-2 **L1C**, 24 cities. 10 bands used (B02–B08, B8A, B11, B12). |
| Split | 11 training cities; 3 validation cities (train_02, train_07, train_11), used for early stopping, Platt calibration, detection threshold, verifier fit and policy thresholds; the **10 official test cities, used once**. |
| Pixel metrics | P/R/F1/IoU pooled over test cities. 95% CIs from 2,000 city-level bootstrap resamples. |
| Object metrics | Connected components ≥ 6 px. An object is *true* if ≥ 25% of its pixels are labelled change. A ground-truth object counts as *found* if any detected pixel touches it. FP objects per km² with a bootstrap CI. |
| Conditions | `none`; `clouds` (synthetic opaque cloud blobs on date 2); `shift1.5` (date 2 shifted 1.5 px); `noise` (Gaussian noise on date 2). All are synthetic degradations of real imagery and are labelled as such. |
| Thresholds | Each learned method's detection threshold maximises validation F1. CVA uses Otsu per image. Policy: `tau_supported` maximises F0.5 of the full policy decision on leave-one-city-out **cross-fitted** validation verifier probabilities; `tau_reject` is the 5th percentile of true validation objects. |
| Hardware | CPU only, 3 torch threads. |

**Methods:**

| Method | What it is |
|---|---|
| CVA + Otsu | Classical change-vector analysis on the jointly normalised pair. |
| FC-EF | Early-fusion U-Net (Daudt et al., 2018 architecture), 0.97 M parameters, trained here; validation F1 0.241. |
| BIT-lite | Small CNN + transformer bitemporal model in the style of BIT (Chen et al., 2021), 0.20 M parameters, trained here; validation F1 0.266. A reduced re-implementation, not the published model. |
| FC-Siam-diff, 1 member | Seed 0 of the ensemble. |
| Ensemble ×5 | Five FC-Siam-diff seeds; validation F1 0.237–0.262; Platt-scaled mean. |
| **TerraMind Verify** | Ensemble → objects → evidence quality, alternative explanations, object verifier → abstaining policy. Exactly the product code path (`ai/evidence.py`, `ai/verifier.py`). |

Every model was trained for 2,500 iterations on CPU. The best validation F1 came at iteration 250–1,500, so the
models stop improving early on this tiny dataset.

## 2. Results

### Experiment 1: false-positive resistance (clean test imagery)

| Method | Pixel P | Pixel R | Pixel F1 [95% CI] | Objects | Object precision | FP obj / km² [95% CI] | GT objects found |
|---|---|---|---|---|---|---|---|
| CVA + Otsu | 0.174 | 0.596 | 0.270 [0.108, 0.450] | 4424 | 0.152 | 12.19 [7.80, 17.18] | **0.855** |
| FC-EF | 0.355 | 0.108 | 0.165 [0.031, 0.315] | 378 | 0.500 | 0.61 [0.08, 1.56] | 0.224 |
| BIT-lite | 0.390 | 0.102 | 0.161 [0.119, 0.213] | 526 | 0.527 | 0.81 [0.12, 2.08] | 0.239 |
| FC-Siam-diff ×1 | 0.331 | 0.182 | 0.235 [0.086, 0.422] | 790 | 0.448 | 1.42 [0.47, 2.99] | 0.391 |
| Ensemble ×5 | 0.334 | 0.212 | 0.259 [0.098, 0.460] | 851 | 0.415 | 1.62 [0.57, 3.38] | 0.414 |
| **TerraMind Verify** | **0.733** | 0.192 | **0.304** [0.123, 0.477] | 478 | **0.628** | **0.58** [0.31, 1.03] | 0.361 |

How to read this:

- **Same detector, more reliable claims.** TerraMind Verify claims 478 of the ensemble's 851 objects. Precision
  rises from 0.415 to 0.628, and false positives fall by about 64% (1.62 → 0.58 per km²). GT objects found fall by
  5.3 points.
- **FC-EF and BIT-lite** reach similar FP rates (0.61, 0.81) but find far fewer true objects (22–24%). Their
  validation-selected thresholds are very high (0.675, 0.925), so they are conservative detectors rather than better
  verifiers.
- **Overlapping intervals.** The pixel F1 confidence intervals of all learned methods overlap widely, because there
  are only 10 test cities. Differences in pixel F1 between them are not statistically resolved. The FP-per-km² gap
  between the ensemble and TerraMind Verify is the most robust result, and even that interval overlaps
  ([0.31, 1.03] vs [0.57, 3.38]).
- **CVA** finds 85% of objects but produces 12 false objects per km², about 21 times more than TerraMind Verify.

### Robustness to degraded inputs

Pixel F1 / object precision / FP objects per km² / GT objects found:

| Method | `none` | `clouds` | `shift1.5` | `noise` |
|---|---|---|---|---|
| CVA + Otsu | 0.270 / 0.152 / 12.19 / 0.855 | 0.141 / 0.372 / 1.75 / 0.444 | 0.241 / 0.108 / 16.69 / 0.867 | 0.281 / 0.165 / 11.53 / 0.844 |
| FC-EF | 0.165 / 0.500 / 0.61 / 0.224 | 0.111 / 0.253 / 1.54 / 0.375 | 0.178 / 0.487 / 0.69 / 0.236 | 0.161 / 0.532 / 0.53 / 0.211 |
| BIT-lite | 0.161 / 0.527 / 0.81 / 0.239 | 0.112 / 0.258 / 1.71 / 0.369 | 0.168 / 0.522 / 0.85 / 0.258 | 0.153 / 0.560 / 0.66 / 0.222 |
| FC-Siam-diff ×1 | 0.235 / 0.448 / 1.42 / 0.391 | 0.131 / 0.283 / 2.24 / 0.479 | 0.236 / 0.451 / 1.39 / 0.388 | 0.235 / 0.462 / 1.37 / 0.384 |
| Ensemble ×5 | 0.259 / 0.415 / 1.62 / 0.414 | 0.140 / 0.275 / 2.26 / 0.489 | 0.261 / 0.419 / 1.60 / 0.421 | 0.259 / 0.421 / 1.59 / 0.403 |
| **TerraMind Verify** | 0.304 / 0.628 / 0.58 / 0.361 | 0.154 / **0.586 / 0.40** / 0.225 | 0.307 / 0.616 / 0.61 / 0.367 | 0.301 / 0.612 / 0.62 / 0.352 |

- **Clouds.** Every learned detector fires on the clouds: ensemble FP rises 1.62 → 2.26 per km² and precision
  falls to 0.275. TerraMind Verify keeps precision at 0.586 and FP at 0.40 per km². The cost is recall, which drops
  to 22.5%: 643 of 958 candidates abstain, most of them on cloud.
  - *Caveat:* the clouds are synthetic, opaque and bright. That is close to the best case for a brightness-based
    cloud mask. Real thin cloud and haze are largely missed by the heuristic mask (`cloud_mask_eval.json`), so
    expect a smaller benefit on real cloudy imagery.
  - The CVA result under clouds is an artefact: the cloud dominates the magnitude histogram, so the Otsu threshold
    rises and CVA reports fewer objects.
- **Shift.** At 1.5 px, CVA's FP rate rises to 16.7 per km². The learned models barely change. Co-registration is
  applied only on the ensemble path (which also feeds FC-Siam-diff ×1), and FC-EF/BIT-lite are just as stable
  without it. **This experiment therefore does not isolate any benefit of co-registration**; it shows that learned
  models tolerate small shifts. Separately, the product pipeline refuses to co-register shifts above 3 px and
  abstains instead; see test_01 below.
- **Noise.** No method is materially affected at this noise level.

### Experiment 4: uncertainty and calibration (condition `none`)

| Method | Pixel ECE | Pixel Brier | Pixel NLL | Pixel AURC |
|---|---|---|---|---|
| FC-EF | 0.0340 | 0.0506 | 0.1896 | 0.0173 |
| BIT-lite | 0.0447 | 0.0508 | 0.2467 | 0.0092 |
| FC-Siam-diff ×1 | 0.0428 | 0.0498 | 0.2156 | 0.0118 |
| Ensemble ×5 (Platt-calibrated) | 0.0333 | **0.0471** | 0.1985 | 0.0191 |
| Ensemble ×5 before Platt | **0.0276** | – | **0.1816** | – |

**Platt calibration made test calibration worse.** Pixel ECE went 0.0276 → 0.0333 and NLL 0.182 → 0.199, although
validation NLL improved (0.129 → 0.087). The calibration fitted on 3 cities did not transfer to the 10 test cities.
The ensemble is still the best-calibrated learned model by Brier score, but the "calibrated" label in the product is
not supported by this test. Recommendation: fit calibration on a larger and more diverse held-out set, or ship the
uncalibrated mean with a stated reliability curve. Pixel AURC ranks BIT-lite best (0.0092) and the ensemble worst
(0.0191).

Object-level confidence for the candidates TerraMind Verify assesses:

| Condition | ECE verifier | ECE p_mean | Brier verifier | Brier p_mean | AURC verifier | AURC p_mean | AUC verifier | AUC p_mean |
|---|---|---|---|---|---|---|---|---|
| `none` | **0.096** | 0.255 | **0.196** | 0.303 | **0.369** | 0.515 | **0.756** | 0.594 |
| `clouds` | 0.487 | **0.229** | 0.529 | **0.251** | 0.832 | 0.839 | 0.364 | 0.348 |
| `shift1.5` | 0.093 | 0.258 | 0.193 | 0.305 | 0.362 | 0.506 | 0.763 | 0.605 |
| `noise` | 0.109 | 0.262 | 0.210 | 0.308 | 0.381 | 0.507 | 0.730 | 0.592 |

- **On clean, shifted and noisy imagery**, the object verifier is clearly better than the mean pixel probability
  on every measure: ECE 0.10 vs 0.26, AUC 0.76 vs 0.59.
- **Under clouds, the verifier fails.** AUC is 0.364, below chance, and ECE 0.487. Cloud-induced objects have the
  bright, compact, high-contrast features the verifier learned to associate with real construction. The policy still
  holds precision only because evidence quality and the cloud alternative explanation intercept most of these
  objects before the verifier's probability matters. The product must not rely on verifier confidence when evidence
  quality is low, and the policy already enforces this ordering.

### Policy-threshold selection did not work as intended

- **What was selected.** The pre-declared procedure chose `tau_supported` = 0.05 and `tau_reject` = 0.01, so the
  confidence-based abstention band is almost empty.
- **Why.** On the validation cities, the cross-fitted verifier probabilities had **AUC 0.366**: training on two
  cities and predicting the third did not generalise. Precision in the sweep stayed between 0.45 and 0.52 at every
  threshold, so F0.5 favoured the lowest one.
- **Where the gain actually comes from.** The verifier is not used to abstain. The precision gains in Experiment 1
  come from:
  - evidence quality (350 abstentions on `none`; see the error analysis);
  - alternative-explanation rules;
  - the verifier's ranking influencing nothing but the reported confidence.

**Post-hoc sensitivity, test set; NOT used for any choice.** These rows approximate the policy by keeping
candidates with evidence ≥ medium and no alternative explanation, then thresholding the verifier probability. They
are computed from `benchmark_objects.csv`.

| Verifier threshold | Claims | Claim precision | Share of true candidates claimed |
|---|---|---|---|
| 0.05 (the selected value) | 449 | 0.617 | 0.785 |
| 0.30 | 289 | 0.734 | 0.601 |
| 0.50 | 216 | 0.815 | 0.499 |
| 0.70 | 151 | 0.861 | 0.368 |
| 0.90 | 62 | 0.903 | 0.159 |

On test, the verifier does support a useful precision/coverage trade-off. The three-city validation set was too
small, with 85 true objects, and too unrepresentative to find it: one of its cities, train_11, is misregistered by
about 5 px. Choosing τ from this table would be test-set tuning, so we do **not** do it. The fix is a larger
validation pool, for example leave-one-city-out over all 14 training cities with nested training.

### Experiment 5: geographic generalisation (per test city, condition `none`)

Pixel F1 / FP objects per km²:

| City | km² | GT objects | CVA + Otsu | Ensemble ×5 | TerraMind Verify |
|---|---|---|---|---|---|
| test_00 | 15.0 | 34 | 0.328 / 20.81 | 0.175 / 0.66 | 0.168 / 0.66 |
| test_01 | 44.0 | 30 | 0.030 / 17.67 | 0.034 / 6.48 | **0.000 / 0.00** (abstained on all) |
| test_02 | 21.8 | 33 | 0.011 / 24.59 | 0.071 / 2.57 | 0.073 / 2.11 |
| test_03 | 39.7 | 94 | 0.449 / 11.10 | 0.311 / 0.71 | 0.249 / 0.43 |
| test_04 | 19.2 | 42 | 0.621 / 6.40 | 0.673 / 1.04 | 0.671 / 0.88 |
| test_05 | 20.3 | 44 | 0.066 / 7.39 | 0.573 / 1.08 | 0.568 / 1.08 |
| test_06 | 9.3 | 32 | 0.036 / 14.33 | 0.231 / 3.02 | 0.237 / 2.59 |
| test_07 | 49.1 | 127 | **0.491** / 11.82 | **0.021** / 0.20 | 0.020 / 0.20 |
| test_08 | 30.4 | 26 | 0.116 / 19.34 | 0.368 / 0.56 | 0.380 / 0.33 |
| test_09 | 59.0 | 200 | 0.690 / 1.90 | 0.465 / 0.37 | 0.451 / 0.37 |

Performance varies more **between cities** than between methods.

- **test_07: detector failure.** The learned detector finds almost nothing (F1 0.021; 31 candidates for 127
  ground-truth objects), while CVA scores 0.491. This is a bright, arid city (median blue reflectance 0.24, about
  twice the other cities). No training city resembles it, and the verification layer cannot recover changes the
  detector never proposes.
- **test_01: correct abstention, with a recall cost.** Phase correlation estimates a 5.7 px misregistration
  between the dates, with a weak peak (0.16). After shifting, edge correlation between dates rises only from 0.19 to
  0.24, against 0.63 for a well-registered city. This is more than the product will correct (3 px), so every object
  gets "low" evidence quality and TerraMind Verify **abstains on all 306 candidates**. That removes all 6.48 FP per km²
  but also 21 true changes.
- **test_02 and test_06** have high FP rates for every method (2–25 per km²).
- **No single model wins everywhere.** CVA beats the ensemble on F1 in 4 of 10 cities (test_00, test_03, test_07, test_09). A detector ensemble that includes a
  classical method is a candidate improvement.

The other generalisation result is in `exp3_cross_sensor.md` (Bolivia, out of distribution): corroborated water
precision 0.959 vs 0.983 in distribution.

### Experiment 6: traceability and reproducibility

**What is tested:**
- `tests/integration/test_analysis_e2e.py` runs the same analysis twice and checks that the config hash and the
  output fingerprint (a SHA-256 over the outputs) are identical. It uses the spectral-difference test double, not
  the trained ensemble;
- every observation's provenance names its imagery assets, model version and verifier;
- the audit-log hash chain detects tampering (test edits a row).

**What is recorded for this benchmark:**
- data manifest, ensemble member and verifier SHA-256 hashes, and thread count, in `benchmark_results.json`;
- the model cards record seeds, iterations, best iteration, torch and Python versions, and member hashes;
- the loader refuses weights whose hash does not match the card (`tests/ml`).

**Not tested:**
- bit-exact reproducibility of *training* across machines (CPU thread scheduling makes float sums
  non-deterministic);
- re-running the benchmark on another machine.

## 3. Limitations of this benchmark

1. **The detector is weak.** Absolute F1 is 0.26 (ensemble) and 0.30 (verified), against roughly 0.4–0.6 reported
   for OSCD in the literature (protocols differ). TerraMind's claim is about **verification relative to the same
   detector**, not state-of-the-art detection.
2. **OSCD is small:** 10 test cities, wide CIs, and labels that cover urban change only. "False positives" include
   real non-urban change. For example, `vegetation_gain` candidates have claim precision 0.35; many are probably real
   vegetation change that OSCD does not label.
3. **OSCD has no acquisition dates, no provider cloud masks, and is L1C.** So this benchmark does not test the
   temporal-persistence and SAR evidence; Experiments 2 and 3 cover those. Every object is capped at "medium"
   evidence quality because the masks are heuristic. The product runs on L2A, a radiometric domain shift that is not
   measured here.
4. **The degradations are synthetic** and the cloud model is simple (see above).
5. **Hyperparameters were not tuned.** Every model got the same short CPU training budget.
