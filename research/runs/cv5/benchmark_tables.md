_Generated from `benchmark_results.json` (created 2026-12-07T05:22:31Z)._

Detector: `s2_siam_resnet18_ssl4eo_cv14`, fixed by the cross-validation protocol (cv-5fold; Platt T, b = 2.175, -1.812 on out-of-fold predictions). Product candidate pool: `model+cva`.

Fitted on out-of-fold predictions for train_00, train_01, train_02, train_03, train_04, train_05, train_06, train_07, train_08, train_09, train_10, train_11, train_12, train_13. Test cities: 10. Detection threshold 0.15; policy tau_supported 0.175, tau_reject 0.05; object match IoU-overlap >= 0.25; min object 6 px.

### Table 1 - clean test imagery (condition `none`)

| Method | Pixel P | Pixel R | Pixel F1 [95% CI] | IoU | Objects | Object precision | FP objects / km² [95% CI] | GT objects found | s / km² |
|---|---|---|---|---|---|---|---|---|---|
| CVA + Otsu (classical) | 0.174 | 0.596 | 0.270 [0.108, 0.450] | 0.156 | 4424 | 0.152 | 12.19 [7.80, 17.18] | 0.855 | 0.01 |
| TerraMind detector ensemble (calibrated; see detector line) | 0.670 | 0.409 | 0.508 [0.345, 0.657] | 0.340 | 753 | 0.623 | 0.92 [0.68, 1.20] | 0.622 | 0.01 |
| **TerraMind Verify**, model candidates | 0.706 | 0.368 | 0.484 [0.304, 0.644] | 0.319 | 653 | 0.669 | 0.70 [0.44, 1.02] | 0.574 | 0.01 |
| **TerraMind Verify**, model + CVA candidates | 0.718 | 0.354 | 0.475 [0.287, 0.643] | 0.311 | 444 | 0.741 | 0.37 [0.23, 0.58] | 0.502 | 0.01 |

### Table 2 - robustness to degraded inputs

Pixel F1 / object precision / FP objects per km² / GT objects found.

| Method | `none` | `clouds` | `shift1.5` | `noise` |
|---|---|---|---|---|
| CVA + Otsu (classical) | 0.270 / 0.152 / 12.19 / 0.855 | 0.141 / 0.372 / 1.75 / 0.444 | 0.241 / 0.108 / 16.69 / 0.867 | 0.281 / 0.165 / 11.53 / 0.844 |
| TerraMind detector ensemble (calibrated; see detector line) | 0.508 / 0.623 / 0.92 / 0.622 | 0.288 / 0.329 / 2.38 / 0.636 | 0.508 / 0.622 / 0.91 / 0.619 | 0.504 / 0.630 / 0.89 / 0.621 |
| **TerraMind Verify**, model candidates | 0.484 / 0.669 / 0.70 / 0.574 | 0.244 / 0.614 / 0.54 / 0.337 | 0.486 / 0.663 / 0.71 / 0.569 | 0.491 / 0.680 / 0.67 / 0.571 |
| **TerraMind Verify**, model + CVA candidates | 0.475 / 0.741 / 0.37 / 0.502 | 0.228 / 0.621 / 0.34 / 0.248 | 0.475 / 0.715 / 0.41 / 0.488 | 0.480 / 0.730 / 0.38 / 0.485 |

### Table 3 - calibration and selective prediction (condition `none`)

| Method | Pixel ECE | Pixel Brier | Pixel NLL | Pixel AURC |
|---|---|---|---|---|
| TerraMind detector ensemble (calibrated; see detector line) | 0.0309 | 0.0389 | 0.1446 | 0.0051 |
| ensemble before Platt scaling | 0.0244 | – | 0.1380 | – |

Object-level confidence (TerraMind Verify candidates): verifier vs mean pixel probability.

| Method | Condition | ECE verifier | ECE p_mean | Brier verifier | Brier p_mean | AUC verifier | AUC p_mean | per-city AUC verifier | per-city AUC p_mean |
|---|---|---|---|---|---|---|---|---|---|
| terramind_verify | `none` | 0.294 | 0.384 | 0.314 | 0.372 | 0.646 | 0.635 | 0.641 | 0.686 |
| terramind_verify_cva | `none` | 0.116 | 0.117 | 0.129 | 0.124 | 0.876 | 0.901 | 0.879 | 0.901 |
| terramind_verify | `clouds` | 0.142 | 0.183 | 0.195 | 0.258 | 0.798 | 0.410 | 0.797 | 0.413 |
| terramind_verify_cva | `clouds` | 0.212 | 0.189 | 0.237 | 0.258 | 0.787 | 0.438 | 0.804 | 0.448 |
| terramind_verify | `shift1.5` | 0.293 | 0.383 | 0.314 | 0.371 | 0.641 | 0.629 | 0.627 | 0.681 |
| terramind_verify_cva | `shift1.5` | 0.115 | 0.116 | 0.128 | 0.123 | 0.875 | 0.899 | 0.877 | 0.891 |
| terramind_verify | `noise` | 0.300 | 0.393 | 0.316 | 0.376 | 0.632 | 0.634 | 0.626 | 0.687 |
| terramind_verify_cva | `noise` | 0.117 | 0.125 | 0.136 | 0.132 | 0.866 | 0.891 | 0.872 | 0.894 |

### Table 4 - what the policy did with the candidates

| Method | Condition | Candidates (CVA-only) | Claimed (CVA-only) | Abstained | of which true | Rejected | of which true |
|---|---|---|---|---|---|---|---|
| terramind_verify | `none` | 753 (0) | 653 (0) | 100 | 32 | 0 | 0 |
| terramind_verify_cva | `none` | 4284 (3531) | 444 (0) | 3838 | 411 | 2 | 0 |
| terramind_verify | `clouds` | 1091 (0) | 433 (0) | 658 | 93 | 0 | 0 |
| terramind_verify_cva | `clouds` | 1224 (133) | 277 (0) | 947 | 226 | 0 | 0 |
| terramind_verify | `shift1.5` | 744 (0) | 652 (0) | 92 | 31 | 0 | 0 |
| terramind_verify_cva | `shift1.5` | 4299 (3555) | 439 (0) | 3857 | 421 | 3 | 0 |
| terramind_verify | `noise` | 741 (0) | 644 (0) | 97 | 29 | 0 | 0 |
| terramind_verify_cva | `noise` | 4128 (3387) | 434 (0) | 3694 | 433 | 0 | 0 |

### Table 5 - per test city (condition `none`): pixel F1 / FP objects per km²

| City | km² | GT objects | CVA + Otsu (classical) | TerraMind detector ensemble (calibrated; see detector line) | TerraMind Verify, model candidates | TerraMind Verify, model + CVA candidates |
|---|---|---|---|---|---|---|
| test_00 | 15.0 | 34 | 0.328 / 20.81 | 0.424 / 1.20 | 0.414 / 1.20 | 0.406 / 0.86 |
| test_01 | 44.0 | 30 | 0.030 / 17.67 | 0.318 / 1.43 | 0.000 / 0.00 | 0.000 / 0.00 |
| test_02 | 21.8 | 33 | 0.011 / 24.59 | 0.140 / 0.83 | 0.141 / 0.78 | 0.125 / 0.28 |
| test_03 | 39.7 | 94 | 0.449 / 11.10 | 0.283 / 0.58 | 0.278 / 0.58 | 0.253 / 0.33 |
| test_04 | 19.2 | 42 | 0.621 / 6.40 | 0.734 / 1.30 | 0.734 / 1.30 | 0.732 / 0.78 |
| test_05 | 20.3 | 44 | 0.066 / 7.39 | 0.639 / 1.23 | 0.640 / 1.23 | 0.636 / 0.84 |
| test_06 | 9.3 | 32 | 0.036 / 14.33 | 0.300 / 1.72 | 0.301 / 1.72 | 0.313 / 1.08 |
| test_07 | 49.1 | 127 | 0.491 / 11.82 | 0.344 / 1.12 | 0.290 / 1.08 | 0.269 / 0.45 |
| test_08 | 30.4 | 26 | 0.116 / 19.34 | 0.597 / 0.39 | 0.583 / 0.33 | 0.589 / 0.13 |
| test_09 | 59.0 | 200 | 0.690 / 1.90 | 0.707 / 0.49 | 0.680 / 0.49 | 0.676 / 0.25 |
