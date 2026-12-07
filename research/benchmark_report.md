# Benchmark report: TerraMind Verify on OSCD (Experiments 1, 4, 5, 6, 7, 8, 9)

**Bottom line.**
- **Current product (Experiment 8, `docs/DECISIONS.md` D19).** The detector is now trained on all 14 OSCD
  training cities, with calibration, threshold, verifier and policy fitted on cross-validated (out-of-fold)
  predictions.
  - Detector, clean test: pixel F1 **0.508** (was 0.330), and it finds **62%** of ground-truth objects (was 38%).
  - Verify: finds **50%** of ground-truth objects (was 34%), with object precision **0.741** (was 0.839) and **0.37**
    false-positive objects per km² (was 0.17).
  - Cost: the review queue is much longer.
  - The sections below Experiment 8 describe the previous product (3 validation cities). They remain the reference
    for the baselines, which were not re-run.
- **What improved.** On the 10 OSCD test cities, TerraMind Verify now claims changes with **object precision
  0.839** and **0.17 false-positive objects per km²**. The previous release, with the same protocol, had 0.628 and
  0.58. It finds 33.8% of ground-truth objects (previously 36.1%).
- **Where the improvement comes from.** Mostly from a new detector: a Siamese ResNet-18 U-Net whose encoder starts
  from self-supervised Sentinel-2 weights (SSL4EO-S12). Its pixel F1 is **0.330** (previous detector 0.259).
  Absolute detection is still weak (see the limitations).
- **What the verification layer adds.** On clean imagery, almost all of its gain over the detector comes from
  abstaining on one misregistered city (test_01). The object verifier itself changes no decisions.
- **Clouds.** Under synthetic cloud, the redesigned verifier now ranks objects correctly (AUC 0.789; previously
  0.364). Claim precision is 0.743 (previously 0.586).
- **Classical candidates.** Adding classical CVA candidates to recover missed cities was tested. It **lowered**
  precision and was not adopted, as the validation rule predicted.
- **GPU re-run (Experiment 7).** A larger ResNet-50 detector lost to ResNet-18 on validation and test. Retraining
  everything reproduced Verify's precision (0.854) and false-positive rate (0.17 per km²) closely. Single-model scores
  did not reproduce, so one earlier ablation claim is withdrawn.

Except for Experiment 7, all numbers come from one run of `research/experiments/run_benchmarks.py`:
- created 2026-12-06 20:35 UTC, on top of commit `0a18bba` plus the changes described in `docs/DECISIONS.md` D16–D17
  and D20 (heuristic cloud masks cannot reject; the only decisions this changed are rejections);
- data manifest sha256 `ee482cc8…`;
- detector version `334be14e05fa167c`;
- verifier sha256 `3b5285b0…`.

They are rendered by `make_report_tables.py` into `benchmark_tables.md` (tables 1–5) and by `error_breakdown.py`
into `error_tables.md`; every number here can be traced to those files. The previous run's report is in the git
history (commit `0a18bba`).

## 1. Protocol

| Item | Setting |
|---|---|
| Data | OSCD (Daudt et al., 2018), 13-band Sentinel-2 **L1C**, 24 cities. 10 bands used (B02–B08, B8A, B11, B12). |
| Split | 11 training cities; 3 validation cities (train_02, train_07, train_11); the **10 official test cities, evaluated once**. |
| Validation use | Early stopping, Platt calibration, all detection thresholds, **detector selection**, verifier fit, policy thresholds, **candidate-pool selection**. |
| Selection rules (fixed before testing) | Detector: the ensemble with the best validation pixel F1. Candidate pool: the higher cross-fitted validation F0.5 of the full policy decision. `tau_supported`: maximises that F0.5. `tau_reject`: 5th percentile of true validation objects. |
| Pixel metrics | P/R/F1/IoU pooled over test cities. 95% CIs from 2,000 city-level bootstrap resamples. |
| Object metrics | Connected components ≥ 6 px. An object is *true* if ≥ 25% of its pixels are labelled change. A ground-truth object counts as *found* if any detected pixel touches it. |
| Conditions | `none`; `clouds` (synthetic opaque cloud blobs on date 2); `shift1.5`; `noise`. All synthetic, labelled as such. The verifier's training clouds use a **different** generator (`clouds_train`: random scale, coverage, opacity, spectrum, plus shadows), so `clouds` remains a held-out cloud model. |
| Hardware | CPU only (4 cores), no GPU. |

**Methods:**

| Method | What it is |
|---|---|
| CVA + Otsu | Classical change-vector analysis on the jointly normalised pair. |
| FC-EF, BIT-lite | Early-fusion U-Net (0.97 M parameters) and a reduced BIT-style transformer (0.20 M parameters), trained here. |
| FC-Siam-diff ensemble ×5 | The **previous** TerraMind detector. Here it runs without co-registration and with its own validation threshold (0.125), so its numbers differ slightly from the previous report (F1 0.227 here vs 0.259 there). |
| Siam-ResNet18, no pretraining ×1 | **Ablation:** the new architecture trained from random initialisation, 1 seed. |
| **TerraMind detector** | **Siam-ResNet18, SSL4EO-pretrained, ×3 seeds** (4.0 M parameters each). The encoder is ResNet-18 layers 1–3, initialised from SSL4EO-S12 MoCo weights (13-band S2 L1C, CC-BY-4.0, via torchgeo) and trained at 0.1× the learning rate. Feature differences at every scale; a full-resolution branch; Platt-scaled mean. Selected on validation (pixel F1 0.407 vs 0.262 for the previous detector). |
| **TerraMind Verify** (model candidates) | The product path: detector → objects → evidence quality, alternative explanations, verifier → abstaining policy. |
| **TerraMind Verify** (model + CVA candidates) | The same, plus CVA objects that the detector missed. Reported for comparison; not selected. |

All learned models trained for 2,500 iterations on CPU.

## 2. Results

### Experiment 1: false-positive resistance (clean test imagery)

| Method | Pixel P | Pixel R | Pixel F1 [95% CI] | Objects | Object precision | FP obj / km² [95% CI] | GT objects found |
|---|---|---|---|---|---|---|---|
| CVA + Otsu | 0.174 | 0.596 | 0.270 [0.108, 0.450] | 4424 | 0.152 | 12.19 [7.80, 17.18] | **0.855** |
| FC-EF | 0.355 | 0.108 | 0.165 [0.031, 0.315] | 378 | 0.500 | 0.61 [0.08, 1.56] | 0.224 |
| BIT-lite | 0.390 | 0.102 | 0.161 [0.119, 0.213] | 526 | 0.527 | 0.81 [0.12, 2.08] | 0.239 |
| FC-Siam-diff ×5 (previous detector) | 0.329 | 0.173 | 0.227 [0.085, 0.408] | 720 | 0.425 | 1.35 [0.43, 2.91] | 0.355 |
| Siam-ResNet18, no pretraining ×1 | 0.533 | 0.210 | 0.301 [0.157, 0.447] | 574 | 0.538 | 0.86 [0.25, 1.97] | 0.338 |
| **TerraMind detector** (pretrained ×3) | 0.651 | 0.221 | **0.330** [0.175, 0.489] | 514 | 0.599 | 0.67 [0.15, 1.61] | 0.379 |
| **TerraMind Verify** | **0.841** | 0.200 | 0.323 [0.161, 0.490] | 330 | **0.839** | **0.17** [0.09, 0.25] | 0.338 |
| Verify + CVA candidates | 0.221 | 0.279 | 0.247 [0.096, 0.408] | 402 | 0.488 | 0.67 [0.30, 1.32] | 0.363 |

How to read this:

- **The detector change is the main improvement.**
  - The pretrained ensemble beats the previous detector on every measure except GT objects found: pixel F1 0.330
    vs 0.227, precision 0.599 vs 0.425, FP per km² 0.67 vs 1.35.
  - *Corrected after the GPU re-run (Experiment 7):* this run's no-pretraining control (1 seed) reached F1 0.301,
    which suggested that most of the gain came from the architecture. Retrained with the same recipe, the same
    control reached only 0.172 on test. Single-seed test results vary too much to split the gain between
    architecture, pretraining and ensembling.
- **Verify vs its own detector.** Verify claims 330 of 514 candidates: precision rises from 0.599 to 0.839 and FP
  per km² falls from 0.67 to 0.17. This is the most robust result in the table: the FP interval [0.09, 0.25] does
  not overlap the previous release's [0.31, 1.03].
  - *Caveat:* 170 of the 184 abstentions come from a single misregistered city (test_01; see Experiment 5).
    Elsewhere Verify claims nearly everything the detector proposes. No object is rejected. Before D20, two real
    changes were rejected by the cloud/shadow rule (the heuristic mask flagged bright new surfaces as cloud); a
    heuristic mask can no longer reject on its own, and both are now claimed.
- **Pixel F1 intervals still overlap widely** across all learned methods (10 test cities). Differences in pixel F1
  are not statistically resolved.
- **Classical candidates (CVA pool) do not pay off overall.**
  - Adding 3,727 CVA-only candidates led to 262 CVA-only claims, mostly false. Precision falls to 0.488.
  - Recall barely rises (0.338 → 0.363). The validation rule rejected this pool (F0.5 0.22 vs 0.28) before the
    test set was seen.
  - It does help in the city the detector misses (test_07; see Experiment 5).

### Robustness to degraded inputs

Pixel F1 / object precision / FP objects per km² / GT objects found:

| Method | `none` | `clouds` | `shift1.5` | `noise` |
|---|---|---|---|---|
| CVA + Otsu | 0.270 / 0.152 / 12.19 / 0.855 | 0.141 / 0.372 / 1.75 / 0.444 | 0.241 / 0.108 / 16.69 / 0.867 | 0.281 / 0.165 / 11.53 / 0.844 |
| FC-Siam-diff ×5 (previous) | 0.227 / 0.425 / 1.35 / 0.355 | 0.126 / 0.267 / 2.18 / 0.452 | 0.235 / 0.414 / 1.55 / 0.379 | 0.225 / 0.424 / 1.33 / 0.341 |
| Siam-ResNet18, no pretraining | 0.301 / 0.538 / 0.86 / 0.338 | 0.176 / 0.296 / 1.86 / 0.465 | 0.314 / 0.510 / 0.99 / 0.366 | 0.313 / 0.575 / 0.75 / 0.332 |
| **TerraMind detector** | 0.330 / 0.599 / 0.67 / 0.379 | 0.215 / 0.285 / 2.23 / 0.455 | 0.336 / 0.603 / 0.67 / 0.390 | 0.337 / 0.625 / 0.62 / 0.376 |
| **TerraMind Verify** | 0.323 / 0.839 / 0.17 / 0.338 | 0.157 / **0.743 / 0.21** / 0.236 | 0.331 / 0.850 / 0.17 / 0.350 | 0.327 / 0.841 / 0.18 / 0.343 |
| Verify + CVA candidates | 0.247 / 0.488 / 0.67 / 0.363 | 0.144 / 0.808 / 0.06 / 0.127 | 0.237 / 0.481 / 0.67 / 0.335 | 0.251 / 0.492 / 0.65 / 0.343 |

FC-EF, BIT-lite and FC-Siam-diff ×1 are in `benchmark_tables.md`.

- **Clouds.**
  - Every detector fires on synthetic cloud: precision falls to 0.27–0.30 and FP rises above 1.8 per km².
  - Verify keeps precision at 0.743 and FP at 0.21 per km² (previous release: 0.586 and 0.40). The cost is recall
    (23.6%): 702 of 959 candidates abstain, nearly all on cloud.
  - *Caveat:* the clouds are synthetic, opaque and bright, close to the best case for a brightness-based mask. Real
    thin cloud and haze are largely missed (`cloud_mask_eval.json`).
- **Shift and noise.** No learned method is materially affected. As before, this does not isolate any benefit of
  co-registration.

### Experiment 4: uncertainty and calibration

**Pixel level (condition `none`):**

| Method | Pixel ECE | Pixel Brier | Pixel NLL | Pixel AURC |
|---|---|---|---|---|
| FC-Siam-diff ×5 (previous) | 0.0335 | 0.0473 | 0.1993 | 0.0192 |
| Siam-ResNet18, no pretraining | 0.0332 | 0.0433 | 0.1629 | 0.0069 |
| **TerraMind detector** (Platt-scaled) | 0.0365 | **0.0421** | **0.1600** | **0.0047** |
| TerraMind detector before Platt | **0.0292** | – | 0.1628 | – |

- **Better scores overall.** The new detector has the best Brier score, NLL and AURC of all methods; its confidence
  ranks pixels best.
- **Platt scaling again worsens ECE** (0.029 → 0.037), although it slightly improves NLL (0.163 → 0.160). As in the
  previous run, the 3-city calibration fit does not transfer cleanly; the "calibrated" label is not supported for
  ECE.

**Object level** (candidates TerraMind Verify assesses). The pooled AUC mixes cities whose true-change rates differ;
the per-city AUC is ranking quality within one scene.

| Condition | ECE verifier | ECE p_mean | AUC verifier | AUC p_mean | Per-city AUC verifier | Per-city AUC p_mean |
|---|---|---|---|---|---|---|
| `none` | 0.256 | 0.317 | 0.580 | 0.541 | 0.657 | 0.627 |
| `clouds` | **0.115** | 0.176 | **0.789** | 0.361 | **0.830** | 0.363 |
| `shift1.5` | 0.259 | 0.319 | 0.582 | 0.529 | 0.623 | 0.610 |
| `noise` | 0.283 | 0.344 | 0.604 | 0.566 | 0.656 | 0.630 |

- **The cloud inversion is fixed.** Under held-out synthetic cloud, the verifier ranks objects well (AUC 0.789,
  per-city 0.830), while the raw model confidence still inverts (0.361). The previous verifier scored 0.364.
- **On clean imagery, the verifier is only slightly better than raw confidence** (per-city AUC 0.657 vs 0.627). It
  is also **worse calibrated** than the previous verifier (ECE 0.256 vs 0.096): equal weighting of cities and
  conditions compresses its probabilities, so almost none exceed 0.5 although 60% of candidates are real. Treat its
  output as a ranking score, not a probability. Recalibrating it on a larger validation pool is open work.
- The previous verifier's clean-image AUC (0.756) was measured on a different detector's candidates, so the two are
  not directly comparable. Its leave-one-city-out validation AUC was 0.24, so the earlier test result was not
  predictable from validation.

### The policy still barely uses the verifier

- **Thresholds.** The selection procedure again chose `tau_supported` = 0.05 and `tau_reject` = 0.01. With 3
  validation cities, F0.5 favoured the lowest threshold.
- **Effect.** No object falls below `tau_reject`, so the verifier changes no decision. No clean-imagery object
  is rejected (D20), and claims are decided by evidence quality and alternative explanations.

**Post-hoc sensitivity, test set; NOT used for any choice.** The table applies a further confidence threshold to the
330 clean-imagery claims (computed from `benchmark_objects.csv`):

| Extra threshold | Score | Claims | Claim precision | Share of true candidates claimed |
|---|---|---|---|---|
| none (the selected policy) | – | 330 | 0.839 | 0.899 |
| 0.30 | verifier | 280 | 0.854 | 0.776 |
| 0.30 | p_mean | 93 | 0.946 | 0.286 |
| 0.50 | verifier | 1 | – | 0.003 |

Because the verifier's probabilities are compressed, no useful high-precision operating point exists at the usual
thresholds. A larger validation pool is still the fix: the cross-validation protocol (D19,
`notebooks/colab_cross_validation.ipynb`) fits on all 14 training cities.

### Experiment 5: geographic generalisation (per test city, condition `none`)

Pixel F1 / FP objects per km²:

| City | km² | GT objects | CVA + Otsu | FC-Siam-diff ×5 (previous) | TerraMind detector | TerraMind Verify | Verify + CVA |
|---|---|---|---|---|---|---|---|
| test_00 | 15.0 | 34 | 0.328 / 20.81 | 0.139 / 0.53 | 0.199 / 0.20 | 0.192 / 0.20 | 0.219 / 0.80 |
| test_01 | 44.0 | 30 | 0.030 / 17.67 | 0.031 / 5.66 | 0.139 / 3.46 | **0.000 / 0.00** | 0.000 / 0.00 |
| test_02 | 21.8 | 33 | 0.011 / 24.59 | 0.051 / 1.83 | 0.122 / 0.09 | 0.117 / 0.05 | 0.008 / 3.17 |
| test_03 | 39.7 | 94 | 0.449 / 11.10 | 0.243 / 0.58 | 0.242 / 0.18 | 0.233 / 0.18 | 0.238 / 0.53 |
| test_04 | 19.2 | 42 | 0.621 / 6.40 | 0.615 / 0.78 | 0.656 / 0.36 | 0.655 / 0.36 | 0.621 / 0.16 |
| test_05 | 20.3 | 44 | 0.066 / 7.39 | 0.574 / 0.59 | 0.576 / 0.15 | 0.575 / 0.15 | 0.115 / 0.94 |
| test_06 | 9.3 | 32 | 0.036 / 14.33 | 0.249 / 3.23 | 0.346 / 0.54 | 0.346 / 0.54 | 0.038 / 3.23 |
| test_07 | 49.1 | 127 | **0.491** / 11.82 | 0.014 / 0.14 | 0.111 / 0.26 | 0.096 / 0.26 | **0.230** / 0.67 |
| test_08 | 30.4 | 26 | 0.116 / 19.34 | 0.327 / 0.33 | 0.478 / 0.00 | 0.443 / 0.00 | 0.086 / 0.39 |
| test_09 | 59.0 | 200 | 0.690 / 1.90 | 0.407 / 0.34 | 0.496 / 0.24 | 0.463 / 0.24 | 0.577 / 0.12 |

- **The new detector reduces false positives in almost every city.** FP per km² is ≤ 0.54 everywhere except test_01.
- **test_07 (bright, arid city): partly recovered.**
  - The pretrained detector raises F1 from 0.014 to 0.111, and Verify claims 48 objects there, 35 of them real.
  - Adding CVA candidates raises it further to 0.230, still below CVA alone (0.491).
  - In the other cities, CVA candidates cost precision (e.g. test_02, test_05, test_06), which is why the pool was
    not adopted.
  - A city-level switch ("use CVA candidates when the detector proposes almost nothing") is a plausible next step.
    It would need validation data that contains such a city.
- **test_01: correct abstention, with a recall cost.** This city has a ~5.7 px misregistration, more than the
  product corrects (3 px). Verify abstains on all 170 candidates, removing 3.46 FP per km² and also 18 real changes.
  This is where nearly all of Verify's clean-imagery gain over its detector comes from.

The other generalisation result is in `exp3_cross_sensor.md` (Bolivia, out of distribution).

### Experiment 6: traceability and reproducibility

**What is tested:**
- `tests/integration/test_analysis_e2e.py` runs the same analysis twice and checks that the config hash and the
  output fingerprint (a SHA-256 over the outputs) are identical. It uses the spectral-difference test double, not
  the trained detector;
- every observation's provenance names its imagery assets, model version and verifier;
- the audit-log hash chain detects tampering.

**What is recorded:**
- data manifest, detector and verifier hashes, the detector-selection scores and both pools' policies, in
  `benchmark_results.json`;
- the model cards record seeds, iterations, best iteration, member hashes, and the pretrained checkpoint's source,
  licence and SHA-256 (`59bfdff9…`);
- the loader refuses weights whose hash does not match the card;
- the pipeline disables a verifier that was fitted for a different change model.

**Not tested:**
- bit-exact reproducibility of training across machines. An independent retraining on a GPU is reported in
  Experiment 7: ensembles and Verify reproduced closely, single models did not.

### Experiment 7: independent GPU re-run and a ResNet-50 candidate (Colab)

**What was run:** `notebooks/colab_train_detector.ipynb` at commit `923613d`, on a Colab GPU (CUDA, mixed precision).
- It retrained every model from scratch with the committed recipes.
- It added a candidate: a Siamese ResNet-50 with SSL4EO-S12 weights, ×5 seeds, 5000 iterations.
- It re-ran the unchanged benchmark.

Outputs are in `research/runs/colab_r50/`, with cards, training logs, tables and `RUN_INFO.json`. The weights are not
committed. **The product is unchanged:** it keeps the CPU-trained ResNet-18 ensemble and the results above.

**1. The ResNet-50 candidate lost, on validation and on test.**

| Detector candidate | Validation pixel F1 | Test pixel F1 [95% CI] | Object precision | FP / km² |
|---|---|---|---|---|
| FC-Siam-diff ×5 | 0.272 | 0.226 [0.081, 0.401] | 0.432 | 1.33 |
| **Siam-ResNet18, SSL4EO ×3 (selected)** | **0.413** | **0.304** [0.173, 0.448] | **0.593** | 0.75 |
| Siam-ResNet50, SSL4EO ×5 | 0.334 | 0.219 [0.148, 0.326] | 0.544 | 0.74 |

- The pre-registered rule picked ResNet-18, and test agrees.
- ResNet-50's members peaked late (best iteration 4500–5000 for 4 of 5) and varied widely (validation F1
  0.233–0.329). It may still have been under-trained, or poorly tuned at an encoder learning rate of 0.1 × 1e-3. We
  did not tune it further: with 3 validation cities, tuning until a model wins would overfit validation.

**2. Ensembles and Verify reproduced; single models did not.**

| Clean test | CPU run (main tables) | GPU re-run |
|---|---|---|
| Selected detector, pixel F1 / object precision | 0.330 / 0.599 | 0.304 / 0.593 |
| **Verify**: object precision / FP per km² / GT objects found | 0.839 / 0.17 / 0.338 | 0.854 / 0.17 / 0.350 |
| FC-Siam-diff ×5, pixel F1 | 0.227 | 0.226 |
| *Single models*, pixel F1: Siam-ResNet18 no pretraining / BIT-lite / FC-Siam-diff ×1 | 0.301 / 0.161 / 0.208 | 0.172 / 0.353 / 0.302 |

- Verify's precision gain is the most stable result in this report: it reproduced within 0.02 under retraining.
- Single-model test scores moved by up to 0.19 although their validation scores barely moved (the no-pretraining
  control: 0.345 and 0.352).
- In this run, a single BIT-lite member beat the selected detector on test pixel F1 (0.353 vs 0.304), with lower
  object precision (0.506) and its validation F1 was lower (0.322). The intervals overlap heavily. This shows
  validation's limited power to rank models on 3 cities, not a better model.
- **Correction:** Experiment 1 originally credited most of the detector gain to the architecture, based on a single
  no-pretraining seed (0.301). That seed is not reproducible (0.172 here), so the claim is withdrawn.

**Cost:** about 9 minutes per ResNet-50 member and 2.7 per ResNet-18 member on the Colab GPU; 74 minutes of
training in all, from the cards. The benchmark's own run time was not logged.

### Experiment 8: cross-validated fitting on all 14 training cities (current product)

**What was run:** `notebooks/colab_cross_validation.ipynb` at commit `68e2189`, on a Colab GPU. The protocol and
the adoption rule were recorded in D19 before the run. Outputs, cards, logs and checks are in `research/runs/cv5/`.

- **Training:**
  - 5 fold ensembles, each trained without its held-out cities (`research/cv_folds.json`);
  - the final detector, trained on all 14 cities;
  - all with the same recipe: Siamese ResNet-18, SSL4EO-pretrained, ×3, 1600 iterations, no early stopping.
- **Fitting:** Platt scaling, the threshold, the verifier and the policy are fitted on the out-of-fold predictions
  of all 14 cities, instead of 3 validation cities.
- **Test:** once, on the same 10 cities as before (identical data manifest; CVA reproduces exactly).

**1. The detector improved substantially.**

| Clean test | 3-city protocol (previous) | Cross-validation (current) |
|---|---|---|
| Pixel F1 [95% CI] | 0.330 | **0.508** [0.345, 0.657] |
| Object precision | 0.599 | 0.623 |
| Ground-truth objects found | 0.379 | **0.622** |
| False-positive objects / km² | 0.67 | 0.92 |
| Pixel ECE | 0.037 | 0.031 |

- Better in 9 of 10 test cities. Largest gains: test_07 0.11 → 0.34, test_00 0.20 → 0.42, test_09 0.50 → 0.71.
  Worse in one: test_06 0.35 → 0.30.
- Recomputed independently on CPU from the weights: 0.501. The benchmark gives 0.508 because it co-registers first.
- **What it does not show:** the run changes three things at once (3 more training cities, a fixed schedule
  without early stopping, GPU training). It cannot say which one caused the gain.

**2. Verify finds more changes, with lower precision.**

| Clean test | Previous product | Current product (pool `model+cva`) | Pool `model` (not selected) |
|---|---|---|---|
| Claims (correct / false) | 330 (277 / 53) | 444 (329 / 115) | 653 (437 / 216) |
| Object precision | **0.839** | 0.741 | 0.669 |
| False-positive objects / km² | **0.17** | 0.37 | 0.70 |
| Ground-truth objects found | 0.338 | **0.502** | 0.574 |
| Abstentions (review queue) | 184 | **3838** | 100 |

- The policy now decides something: tau_supported is 0.175, where it used to be the degenerate 0.05. The verifier
  claims 444 of the 753 detector objects and none of the 3531 classical (CVA) candidates.
- Those CVA-only candidates are not claimed, but they are not rejected either. They land in the review queue
  (12.5 objects per km² of clean imagery). This cost was not part of the pool selection rule. It is the main
  finding to fix next.
- Under synthetic clouds: Verify precision 0.621 (previously 0.743), ground-truth objects found 0.248 (previously
  0.127).
- **Decision (D19 result):** adopted, as fixed in advance. Pool `model` is shown for transparency only; choosing it
  now, after seeing test results, would be test-set tuning.

**3. Object-level confidence.** On clean imagery the verifier ranks objects slightly worse than the plain mean
probability (AUC 0.876 vs 0.901). Under cloud it ranks them much better (0.787 vs 0.438). The same pattern held
before.

### Experiment 9: extra training areas from Earth Engine (not adopted)

**What was run:** `notebooks/colab_earth_engine_extra_data.ipynb` (D21; outputs in `research/runs/obt1/`).
- **Export:** 49 areas of 3.84 km × 3.84 km on city edges in Africa, South Asia, South-East Asia and Latin America,
  all at least 50 km from any OSCD city.
  - Imagery: Sentinel-2 L1C yearly medians for 2018 and 2023.
  - Labels: "a building appeared" from Open Buildings Temporal.
- **Training:** the 3-city recipe, twice with the same seeds, without and with the new areas (30% of training
  patches).

| Detector | Validation pixel F1 | Test pixel F1 [95% CI] | Test pixel P / R | Object precision | GT objects found |
|---|---|---|---|---|---|
| Without new data | **0.413** | **0.304** [0.173, 0.448] | 0.636 / 0.199 | 0.593 | 0.387 |
| With new data (49 areas) | 0.369 | 0.212 [0.109, 0.330] | 0.593 / 0.129 | 0.510 | 0.344 |

- **Not adopted.** The pre-registered rule needed +0.03 on validation; the change was −0.045. Test agrees.
- **Clean comparison:** the baseline arm is bit-identical to Experiment 7's, so the difference is caused by the data.
- **Likely reason (a hypothesis, not tested):**
  - The new labels count only new buildings.
  - The model learned to stay silent on roads, cleared land and construction sites, which OSCD counts as change.
  - Recall fell by a third while precision barely moved.
- **What would test it:** labels that also mark new bare ground and roads, or using the areas for pretraining
  instead of mixing them into training. Each would need its own rule fixed before running.

## 3. Limitations of this benchmark

1. **Detection is still weak in absolute terms.** Pixel F1 is 0.33, against roughly 0.4–0.6 reported for OSCD in
   the literature (protocols differ). We do not claim state-of-the-art detection.
2. **Three validation cities decide too much:** detector selection, thresholds, verifier fit and policy. The policy
   thresholds remain degenerate, and the verifier is poorly calibrated on clean imagery.
3. **OSCD is small** (10 test cities, wide intervals) and labels urban change only.
4. **OSCD has no dates or provider cloud masks, and is L1C.** The pretrained encoder also saw L1C. The product runs
   on L2A, a domain shift this benchmark does not measure.
5. **The degradations are synthetic.** Both cloud generators are simple, even though they differ from each other.
6. **Single models are not reproducible enough to compare.** In the GPU re-run (Experiment 7), single-member test
   pixel F1 moved by up to 0.19 under the same recipe. Only ensemble-level comparisons should be read as evidence.
7. **Licences.** The pretrained encoder weights are CC-BY-4.0 (attribution in the model card and README). The
   fine-tuned weights are also derived from OSCD, whose licence restricts them to research use; they are not
   committed.
