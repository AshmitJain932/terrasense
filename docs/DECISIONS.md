# Engineering and research decisions

This is a short log of decisions that shape TerraMind Verify. Each entry gives the context, the decision, and its
consequences, including what the decision costs.

## D1. The first product is verification, not detection

- **Context:** change detectors are plentiful (see `COMPETITIVE_ANALYSIS.md`). The gap we found is not a lack of
  detections but the lack of *trustworthy* ones: separate trust measures, disagreement kept visible, and
  abstention.
- **Decision:** TerraMind Verify wraps an ordinary change detector in an evidence engine. Every observation carries
  three separate measures:
  - model confidence (calibrated probability);
  - evidence quality (cloud, coregistration, sensor and temporal coverage);
  - verification status (system assessment plus human review).
  The policy may abstain with the fixed text "Insufficient evidence for a reliable conclusion."
- **Consequence:** recall is lower than the raw detector's. The benchmark reports this rather than hiding it (see
  `research/benchmark_report.md`).

## D2. Three trust measures are stored separately and never merged

- **Decision:** no single "trust score" exists. `assess()` reads the measures but never changes them, and the UI,
  reports and assistant show all three.
- **Reason:** a merged score hides *why* a claim is weak. A low-quality image and an uncertain model call for
  different actions: get another image in the first case, send the claim to review in the second.

## D3. Corroboration needs independent, comparable evidence

- **Decision:** SAR evidence counts only if both of these hold:
  - the S1 pair has the same relative orbit and pass direction;
  - the S1 interval overlaps the optical change interval.
  Otherwise the result is `not_comparable`. SAR is `not_diagnostic` for vegetation phenology. Temporal evidence
  uses only acquisitions *after* the after-image. In flood mapping (`ai/water.py`), only pixels where both sensors
  agree count as corroborated.
- **Consequence:** "corroborated" is rare by design. Experiment 3 found it was wrong 1.7% of the time on the test
  split and 4.1% on Bolivia.

## D4. Disagreement is preserved, not averaged away

- **Decision:** sensors that disagree produce `contradicted` (change detection) or `disputed` (water). The
  disagreement is not resolved with a weighted mean.
- **Cost:** Experiment 3 shows that 66–78% of pixels where optical says water and SAR says dry are in fact water.
  An abstaining policy loses that recall. Disputed areas are shown and prioritised for review.

## D5. Thresholds are chosen on validation data only

- **Decision:** OSCD validation cities are train_02, train_07 and train_11. The detection threshold, Platt
  calibration, verifier and policy thresholds are fitted there; the verifier is cross-fitted leave-one-city-out.
  The 10 test cities are used once, for the final report.
- **Reason:** to avoid optimistic test numbers. This is also why the policy's tau_supported is selected by F0.5 of
  the *whole decision*. An earlier version that selected by verifier AUC gave a degenerate tau of 0.05.

## D6. Small CPU-trainable models, an ensemble, and honest absolute numbers

- **Context:** no GPU in development. OSCD is tiny (14 training cities).
- **Decision:** the detector is FC-Siam-diff, a 5-seed deep ensemble used for uncertainty, with FC-EF and a small
  BIT-style transformer as comparison models. All were trained from scratch on CPU with 2,500 iterations.
- **Consequence:** absolute F1 (~0.25–0.3 on validation) is well below published OSCD results, which depend on the
  protocol and are often around 0.4–0.6. We report it as is. The verification layer works on any detector, and
  `models/` can be replaced by a stronger detector without touching the evidence engine.

## D7. Heuristic cloud mask only as a fallback, and marked as such

- **Decision:** provider masks (Sen2Cor SCL, Landsat QA) are always preferred. Uploaded images without a mask use
  a Fmask-like heuristic with a bright-surface guard and a size guard. Such assets carry
  `mask_method="heuristic"` and their evidence quality is down-weighted.
- **Measured** (`research/cloud_mask_eval.json`, re-run after the reflectance-offset fix, see D13):
  - against SCL, precision ~0.8–1.0 and recall ~0.2–0.7 on cloudy scenes; recall ~0.01 on a hazy monsoon scene;
  - on clear desert scenes, the guards cut false cloud from 14% (Phoenix) and 62% (Dubai) to 2.0% and 0.4%.

  The guards were added because the first version flagged new concrete and deserts as cloud, which made 337 of 381
  true OSCD objects abstain.

## D8. The assistant is deterministic by default; the LLM is optional and checked

- **Decision:** the default assistant maps intents to structured, org-scoped queries and fills templates. With an
  API key, Claude can pick the same tools, but every `OBS-…` reference in its answer is checked against the tool
  output. On any mismatch the LLM answer is discarded.
- **Reason:** "never fabricate" has to hold without trusting the model.

## D9. PostgreSQL job queue instead of Celery/Redis

- **Decision:** a `processing_jobs` table claimed with `FOR UPDATE SKIP LOCKED`, and a separate worker process.
- **Reason:** one fewer service to run and secure, and transactional with the data it changes. Throughput needs
  are modest: analyses run for minutes.
- **Revisit** when there are many workers or a need for priority scheduling.

## D10. Only open data and public providers in demo mode

- **Decision:** Earth Search (S2 L2A, Cop-DEM), Planetary Computer (S1 RTC, Landsat C2 L2) and NASA POWER. No paid
  credentials are needed. CDSE is optional.
- **Safety:**
  - remote asset reads are limited to an exact allow-list of hosts;
  - scene references from clients are validated (`validate_scene_ref`);
  - the demo site is public civilian infrastructure (Navi Mumbai International Airport works).

## D11. The analysis grid is UTM at 10 m with a 200 m pad

- **Decision:** every analysis reprojects to the local UTM zone at 10 m and adds a 200 m pad so object edges and
  coregistration shifts are not clipped. Areas are computed geodesically.
- **Cost:** 20 m and 60 m bands are upsampled (bilinear). SAR is resampled from 10 m RTC.

## D12. Naming

- **Note:** "TerraMind" is also the name of an IBM/ESA geospatial foundation model (released April 2025). This project is not
  affiliated with it and does not use its weights.
- **Recommendation:** rename the product before any public release to avoid confusion.

## D13. Provider metadata is checked, not trusted, for radiometric scaling

- **Context:** Earth Search marks Sentinel-2 items of processing baseline 04.00+ with
  `earthsearch:boa_offset_applied: true` (the DNs are already shifted), while `raster:bands` still lists
  `offset: -0.1`. TerraMind applied the offset a second time. On clear desert pixels 12–28% of red reflectances became
  negative and NDVI left [-1, 1]. Experiment 2's first run, with near-zero persistence recall, exposed it.
- **Decision:** skip the offset when the provider says it was applied (`providers/stac.py`), with a regression test
  (`tests/unit/test_stac_offsets.py`).
- **Consequence:** the change model was unaffected, since per-pair median/IQR normalisation removes a constant
  offset. Spectral indices, temporal memory, the demo database, the Experiment 2 cache and the cloud-mask evaluation
  were all regenerated.


## D14. "Cannot tell" is a first-class temporal outcome

- **Context:** Experiment 2 showed that on cropland the seasonal NDVI swing exceeds most real changes. The
  persistence test then reported "transient" for 90–96% of lasting changes, and the policy turned that into
  "contradicted".
- **Decision:** if the after-date value is inside the seasonal envelope (|z| < 3), the temporal status is
  `not_diagnostic` and the policy ignores it.
- **Consequence:** wrong "transient" verdicts on lasting changes fell from 46% to 4.6% (pooled, δ = 0.30). The
  temporal engine now abstains on about 46% of objects; on cropland it abstains on 75–93%. After the D15 data fix,
  the figures are 5.8% wrong "transient", 41% abstention overall and 71–74% on cropland.


## D15. The offset flag itself is checked against the data

- **Context:** after D13, the demo's water map showed 0.49 km² of "SAR-only water (optical clouded)" on a 100%-clear
  Sentinel-2 scene. Those pixels had negative reflectance. Six Mumbai scenes between 2025-01-31 and 2025-03-07
  (S2B and S2C, baseline 05.11) are flagged `earthsearch:boa_offset_applied: false`, but their DNs are already
  harmonised. Applying the advertised −0.1 made 20–56% of clear pixels negative. Their neighbours, flagged `true`,
  were normal. The flag is not always wrong, though: baseline 04.00 items from early 2022 are also flagged `false`
  and do need the offset.
- **Decision:** after applying a negative offset, check the data (`offset_already_in_data` in `providers/stac.py`).
  If the median share of clear B02/B03/B04 pixels below −0.005 is above 5% (at least 1,000 clear pixels), remove the
  offset again. The asset's quality record keeps a `radiometry_notes` entry and the log has a warning.
  Offset-coded DNs store reflectance + 0.1, so after a correct offset almost no clear pixel is negative. We measured
  0.0% in the 151 unaffected demo scenes, and the check flagged exactly the 6 affected ones.
- **Limitations:**
  - The opposite error is not detected: if the offset is present in the data but flagged as applied, the data ends
    up 0.1 too bright.
  - Scenes dominated by very dark water could in principle exceed the 5% limit.
- **Consequence:**
  - The 6 demo scenes were re-ingested and Experiment 2 was re-fetched and re-run.
  - Unaffected: the cloud-mask evaluation (all 18 scenes flagged `true`, checked against the live catalogue), OSCD
    and Sen1Floods11 (which are not read from Earth Search), and the demo's before/after pair.


## D16. A smaller, constrained verifier and a classical second opinion for candidates

- **Context.**
  - **Cloud failure:** the 14-feature object verifier inverted under synthetic cloud (test AUC 0.36).
  - **No transfer between cities:** before any cloud work, a leave-one-city-out check on the 3 validation cities
    showed it does not transfer between cities at all (cross-fitted AUC 0.24 on clean imagery). The cities'
    true-change rates differ about 15× (83%, 29% and 5% of candidates), and with 3 cities a many-feature regression
    learns city quirks.
  - **Missed cities:** the detector misses whole cities such as test_07, and verification cannot recover changes
    that were never proposed.
- **What we checked on the validation cities only:**
  - The change model's mean probability alone ranks objects better than chance in every validation city on clean
    imagery (AUC 0.63–0.68). Under cloud it inverts, while cloud fraction carries the opposite signal.
  - Fitting on everything at once flips the sign of the confidence coefficient.
  - With classical CVA candidates added, a 4-feature, sign-constrained verifier beats chance in all six
    city/condition cells.
- **Decision:**
  - **Candidates:** the change-model objects, plus CVA+Otsu components that touch no model object
    (`ai/change.candidate_objects`). These are flagged `cva_only` and their reason text says where they came from.
  - **Verifier:** logistic regression on `p_mean`, `log_area`, `cloud_frac` and `p_mean × cloud_frac`.
    - Coefficients are sign-constrained: confidence ≥ 0, cloud ≤ 0.
    - Every (city, condition) cell gets equal weight.
    - Fitted on clean validation imagery plus 3 copies with a training-only cloud-and-shadow generator, which
      differs from the test cloud generator.
  - **Product pool:** the pool with the higher cross-fitted validation F0.5. Both pools are reported on test.
  - **Safety check:** the pipeline disables a verifier fitted for a different change model.
- **Rejected:**
  - Adding the CVA magnitude and the `cva_only` flag as features: no consistent gain on validation.
  - Further tuning on 3 cities, to avoid overfitting the design to them.
- **Result (test, evaluated once):**
  - Under held-out synthetic cloud, verifier AUC rose from 0.364 to 0.789 (per-city 0.830).
  - On clean imagery it is only slightly better than raw confidence (per-city 0.657 vs 0.627) and poorly calibrated
    (ECE 0.256; equal weighting compresses its probabilities).
  - The validation rule chose the model-only pool. On test the CVA pool had lower precision (0.488 vs 0.838),
    though it raised test_07 F1 from 0.096 to 0.230.
  - Policy thresholds are still degenerate (`tau_supported` 0.05): the verifier changes no decision. It provides the
    confidence shown to analysts.


## D17. Pretrained Siamese ResNet-18 detector

- **Context:** the FC-Siam-diff ensemble reached pixel F1 0.26 and missed a whole test city.
- **Decision:**
  - Add a Siamese U-Net on ResNet-18 layers 1–3, initialised from the SSL4EO-S12 MoCo weights (13-band Sentinel-2
    L1C, CC-BY-4.0, torchgeo checkpoint `59bfdff9…`).
  - Keep the first-layer filters of the 10 bands the product uses.
  - Train the encoder at 0.1× the learning rate, with a full-resolution branch for small objects; 3 seeds and Platt
    scaling.
  - The benchmark selects the detector by validation pixel F1, a rule fixed before testing: 0.407 vs 0.262. The
    product default (`config.change_model`) follows the selection, and the pipeline disables a verifier fitted for a
    different detector.
- **Result (test):**
  - Pixel F1 0.330 (previously 0.259 in the earlier run), object precision 0.599, FP 0.67 per km²; test_07 F1
    0.111 (previously 0.014).
  - Verify on top: precision 0.838, FP 0.17 per km².
  - A no-pretraining control of the same architecture reached 0.301, which first suggested that most of the gain
    came from the architecture. *Withdrawn after D18:* retrained on a GPU, the same control reached 0.172, so
    single-seed results cannot split the gain.
- **Not done (needs a GPU):** larger-scale training on more diverse labelled data, and self-supervised pretraining on
  the product's own L2A domain.


## D18. GPU training notebook and a ResNet-50 candidate

- **Context:** the next accuracy steps (a larger backbone, longer training, more training data) are too slow on the
  development machine's CPU.
- **Decision:**
  - `notebooks/colab_train_detector.ipynb` reproduces the comparison models on a Colab GPU and trains a Siamese
    ResNet-50 (SSL4EO-S12 MoCo encoder, torchgeo checkpoint `df8b932e…`, CC-BY-4.0, 1×1 projections to keep the
    decoder size; ×5, 5000 iterations). It then runs the unchanged benchmark.
  - Selection keeps the fixed validation rule. A new model that is not better on the 3 validation cities is not
    selected, however it does on test.
  - Optional extra training data (`--extra-data`) is added to training only, in a validated format. It must not
    overlap the OSCD test cities, which the files cannot prove (no coordinates), so the notebook asks the user to
    check.
  - Downloads are pinned by SHA-256. The public repository is cloned without credentials. Results and weights are
    offered as downloads (Drive and a `colab/<run>` results branch are opt-in). Weights are never pushed to git.
- **Result (Colab GPU run, `research/runs/colab_r50/`):**
  - ResNet-50 ×5 lost: validation pixel F1 0.334 vs 0.413 for ResNet-18 ×3; test 0.219 vs 0.304. The product
    detector is unchanged.
  - Retrained with the same recipes, ensembles and Verify reproduced closely: Verify precision 0.854, FP 0.17 per
    km². Single models did not reproduce: test pixel F1 moved by up to 0.19.
  - Consequence: compare ensembles only. Single-seed ablations are not evidence.
  - Not pursued: tuning ResNet-50 until it wins. With 3 validation cities, that would overfit validation. A larger
    backbone should be revisited together with more training data and a larger validation set.


## D19. Cross-validated fitting on all 14 training cities (recorded before any result)

- **Context:**
  - Three validation cities set the detection threshold, calibration, verifier and policy. The policy is degenerate:
    `tau_supported` is 0.05, so the verifier changes no decision.
  - The GPU re-run (D18) showed that 3 cities cannot reliably rank models.
- **Decision:**
  - The 14 OSCD training cities are split into 5 fixed folds (`research/cv_folds.json`, seed 0, written before any
    fold model existed).
  - Per fold, the current detector recipe is trained on the other cities: Siamese ResNet-18, SSL4EO-pretrained,
    ×3. It runs a fixed 1600 iterations, the median best iteration of the 6 early-stopped members trained so far,
    with no early stopping, so held-out cities influence nothing.
  - Platt scaling, the detection threshold, the verifier (with the same training-only cloud augmentation) and the
    policy are fitted on the out-of-fold predictions of all 14 cities. The verifier keeps its leave-one-city-out
    cross-fitting.
  - The final detector is trained the same way on all 14 cities and tested once (`run_benchmarks.py --cv-dir`,
    `notebooks/colab_cross_validation.ipynb`).
- **Adoption rule, fixed now:** this protocol replaces the 3-city one by design, because it fits on nearly 5 times
  more cities. Its test results are reported next to the current protocol's whatever they are. A clear regression
  in Verify's precision or false-positive rate would be reported and investigated before switching the product.
- **Known limitation:** out-of-fold models see 11–12 cities, while the final model sees 14. Thresholds fitted on
  the fold models may be slightly conservative for the final model.


## D20. Heuristic cloud masks cannot reject; small objects are flagged

- **Context:** on clean imagery, every rejected true change in the benchmark came from the `cloud_or_shadow`
  alternative raised by the heuristic mask, which flags bright new surfaces as cloud. Precision is also lower for
  objects under 20 pixels (error analysis).
- **Decision:**
  - A `cloud_or_shadow` explanation based only on the heuristic mask can lower confidence (masked pixels already
    lower evidence quality, and heavy masking leads to abstention), but it can no longer reject a change on its
    own. Provider masks (Sentinel-2 SCL) still can.
  - Objects under 20 pixels (0.2 ha at 10 m) get the reason "near the resolution limit". This informs the analyst
    and changes no decision.
- **Caveat:** both rules were motivated by test-set error analysis, so their effect on the same test set is not
  unbiased evidence. They are rules, not tuned thresholds, and are reported as such.
- **Result (benchmark re-run, same detector):**
  - Product pool: wrong rejections of true changes fell from 8 to 0 across conditions (clean 2, `shift1.5` 2,
    `noise` 4). Clean claims rose from 328 to 330; precision 0.838 → 0.839; GT objects found 0.335 → 0.338.
  - Cost: in the CVA-pool variant, 41 correctly rejected false objects (clean) became abstentions. They are still
    not claimed, but the review queue grows.


## D21. Extra training areas from Earth Engine (recorded before any result)

- **Context:** the detector learns from 11 OSCD cities. More and more varied training areas is the most direct
  route to better detection. Earth Engine hosts labels and matching imagery together.
- **Data** (`research/experiments/ee_export.py`, `notebooks/colab_earth_engine_extra_data.ipynb`):
  - 50 areas of 3.84 km × 3.84 km on fast-growing city edges in Africa, South Asia, South-East Asia and Latin
    America (the coverage of the label source), each seen in 2018 and 2023. Every OSCD city, including training,
    validation and test cities, is at least 50 km away; the exporter refuses anything closer.
  - Imagery: Sentinel-2 L1C, 13 bands, a per-pixel median of Cloud Score+ masked scenes per year (`cs_cdf` ≥ 0.60).
  - Labels: Open Buildings 2.5D Temporal (CC BY 4.0 / ODbL). Change = built fraction ≥ 0.5 in 2023 and ≤ 0.1 in
    2018, where "built" is `building_presence` ≥ 0.5 sampled at 2 m. Pixels without a clear observation or label
    coverage in either year are never labelled change; an area with more than 2% such pixels is skipped.
- **Experiment:** the current recipe (Siamese ResNet-18, SSL4EO-pretrained, ×3, 2500 iterations, seeds 0-2) is
  trained twice in the same run, without and with the new areas. The new areas supply 30% of training patches
  (`--extra-share 0.3`, fixed now). Validation and test stay OSCD-only.
- **Adoption rule, fixed now:** adopt the new data into the product only if the ensemble's validation pixel F1 beats
  the same-run baseline by at least 0.03 (single members varied by up to 0.19, so smaller gains are not credible
  with 3 validation cities). Test results are reported whatever they are and do not decide adoption.
  The experiment compares both arms under the 3-city protocol. Since D19 the product uses the cross-validation
  protocol, so if the data is adopted, the product detector is retrained under D19 with it.
- **Known mismatches, stated before the result:**
  - The labels are narrower than OSCD's: roads, cleared land and unfinished construction count as change in OSCD
    but not here.
  - `building_presence` is uncalibrated model output (itself derived from Sentinel-2), not survey truth.
  - Yearly medians are smoother than the single scenes in OSCD.
  - The areas are all in the Global South; OSCD's validation and test cities are mostly in Europe, the US, the Middle
    East, China and Brazil. A gain or loss on OSCD therefore says little about performance in the new regions.
- **Licence note:** the export uses an Earth Engine noncommercial project. Using the exported data or models
  trained on it in a paid product needs a commercial Earth Engine licence; check the terms before that step.


## D19 result. Cross-validation adopted; the detector improves, Verify trades precision for recall

- **Run:** `research/runs/cv5/` (Colab GPU). Weights were checked against their cards. The detector's test pixel F1
  was recomputed on CPU (0.501, against 0.508 in the benchmark, which co-registers first).
- **Detector, clean test:** pixel F1 **0.508** [0.345, 0.657] vs 0.330. Object precision 0.623 vs 0.599. Ground-truth
  objects found **0.622** vs 0.379. False-positive objects per km² 0.92 vs 0.67. Pixel ECE 0.031 vs 0.037. Better
  in 9 of 10 test cities (test_06: 0.35 → 0.30). The run cannot separate the effect of the 3 extra training cities
  from the fixed-iteration schedule or the GPU training.
- **Verify (product pool `model+cva`), clean test:** object precision **0.741** vs 0.839. False-positive objects
  per km² **0.37** vs 0.17. Ground-truth objects found **0.502** vs 0.338. That is 329 correct claims (previously 277)
  and 115 false ones (previously 53).
- **Investigation required by D19** (the precision and false-positive rate regressed):
  - The cause is the operating point, not a defect. The policy now actually decides (tau_supported 0.175 instead of
    the degenerate 0.05). The pre-registered F0.5 rule picked it on out-of-fold predictions, where 0.175 and 0.2 are
    effectively tied (F0.5 0.331 vs 0.330).
  - The verifier claims 444 of the 753 detector objects and none of the 3531 CVA-only candidates.
  - **Cost found:** those CVA-only candidates become abstentions, so the review queue on clean test imagery grows
    from 184 to 3838 objects (12.5 per km²). The pool rule did not consider review load.
  - Pool `model` (not selected) would give precision 0.669, 0.70 false positives per km², 57.4% of objects found
    and 100 abstentions. It is reported, not used: choosing it after seeing test would be test-set tuning.
- **Decision:** adopt, as D19 fixed in advance. `config.change_model` is now `s2_siam_resnet18_ssl4eo_cv14`, and
  `models/s2_object_verifier/verifier.json` is the cross-validated verifier. The detector gain is large,
  reproduced, and broad across cities. Verify finds about half of all ground-truth objects instead of a third, at
  roughly 2× the false claims per km². The CPU-trained 3-city detector stays in `models/s2_siam_resnet18_ssl4eo_ens`
  for comparison.
- **For the next run (to be pre-registered before it):** the candidate-pool rule should include review load, e.g.
  drop a pool whose extra candidates are never claimed.


## D21 result. The Earth Engine areas made the detector worse; not adopted

- **Run:** `research/runs/obt1/`. 49 of 50 areas were exported. The baseline arm is bit-identical to the earlier
  GPU run, so the difference comes from the data alone.
- **Validation (decides adoption):** ensemble pixel F1 **0.369** with the new data vs **0.413** without, a change
  of −0.045. The rule required +0.03, so the data is **not adopted**.
- **Test (reported, does not decide):** pixel F1 **0.212** [0.109, 0.330] vs 0.304 [0.173, 0.448]. Object precision
  0.510 vs 0.593. Ground-truth objects found 0.344 vs 0.387. The new-data model is worse under every degraded
  condition as well.
- **What the numbers show:**
  - With the new data, the model became much more conservative: pixel recall fell from 0.199 to 0.129, while pixel
    precision barely moved (0.593 vs 0.636).
  - This fits the label mismatch recorded before the run: roads, cleared land and construction sites are "change"
    in OSCD but "no change" in these labels. This is a hypothesis; the run did not test it.
- **Not tried, to avoid tuning on 3 validation cities:** other patch shares, thresholds or label rules. Any
  follow-up needs its own rule fixed in advance.
- **Product:** unchanged (the cross-validated detector from D19).
