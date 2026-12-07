# Run `cv5`: cross-validated fitting on all 14 OSCD training cities (D19)

- **Notebook:** `notebooks/colab_cross_validation.ipynb` at commit `68e2189`, Colab GPU (CUDA, mixed precision).
- **Benchmark:** created 2026-12-07 05:22 UTC; data manifest sha256 `ee482cc8…` (same test data as every other run).
- **Models:** 5 fold ensembles (`models/cv/fold_<k>`, each trained without its 2–3 held-out cities) and the final
  detector `s2_siam_resnet18_ssl4eo_cv14` (all 14 cities). Each is a Siamese ResNet-18, SSL4EO-pretrained, ×3
  seeds, 1600 iterations, with no early stopping.
- **Fitting:** Platt scaling (T 2.175, b −1.812), the detection threshold (0.15), the object verifier and the
  policy (tau_supported 0.175, tau_reject 0.05, pool `model+cva`) are fitted on out-of-fold predictions for all 14
  cities.
- **Test:** the final detector and its verifier were tested once on the 10 test cities.
- **Checks done on receipt:**
  - every weight file matches the SHA-256 in its card;
  - each fold card excludes exactly its held-out cities;
  - an independent CPU re-computation of the detector's clean test pixel F1 gave 0.501. The benchmark gives 0.508;
    the difference is that the benchmark co-registers the images first.

This is the **product** run since D19 was adopted: `models/s2_siam_resnet18_ssl4eo_cv14/card.json` and
`models/s2_object_verifier/verifier.json` come from here. The weights are not committed (OSCD is non-commercial).
They are reproduced by the notebook.

Files:
- `benchmark_tables.md`, `error_tables.md`: rendered tables;
- `benchmark_results.{json,csv}`, `benchmark_objects.csv`: raw results;
- `verifier/verifier.json`: the verifier, with the out-of-fold policy sweep;
- `models/`: cards and training logs;
- `RUN_INFO.json`: commit and exact training arguments.
