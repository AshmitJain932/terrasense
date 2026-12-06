_Generated from `benchmark_results.json` (created 2026-12-06T17:53:31Z)._

Detector: `s2_siam_resnet18_ssl4eo_ens` (validation pixel F1: s2_fc_siam_diff_ens 0.262, s2_siam_resnet18_ssl4eo_ens 0.407). Product candidate pool: `model`.

Validation cities: train_02, train_07, train_11. Test cities: 10. Detection threshold 0.2; policy tau_supported 0.05, tau_reject 0.01; object match IoU-overlap >= 0.25; min object 6 px.

### Table 1 - clean test imagery (condition `none`)

| Method | Pixel P | Pixel R | Pixel F1 [95% CI] | IoU | Objects | Object precision | FP objects / km² [95% CI] | GT objects found | s / km² |
|---|---|---|---|---|---|---|---|---|---|
| CVA + Otsu (classical) | 0.174 | 0.596 | 0.270 [0.108, 0.450] | 0.156 | 4424 | 0.152 | 12.19 [7.80, 17.18] | 0.855 | 0.00 |
| FC-EF (open-source baseline arch.) | 0.355 | 0.108 | 0.165 [0.031, 0.315] | 0.090 | 378 | 0.500 | 0.61 [0.08, 1.56] | 0.224 | 0.01 |
| BIT-lite (transformer, research) | 0.390 | 0.102 | 0.161 [0.119, 0.213] | 0.088 | 526 | 0.527 | 0.81 [0.12, 2.08] | 0.239 | 0.05 |
| FC-Siam-diff ensemble ×5 (previous detector) | 0.329 | 0.173 | 0.227 [0.085, 0.408] | 0.128 | 720 | 0.425 | 1.35 [0.43, 2.91] | 0.355 | 0.05 |
| Siam-ResNet18, no pretraining, 1 member (ablation) | 0.533 | 0.210 | 0.301 [0.157, 0.447] | 0.177 | 574 | 0.538 | 0.86 [0.25, 1.97] | 0.338 | 0.02 |
| FC-Siam-diff, 1 member | 0.324 | 0.153 | 0.208 [0.074, 0.379] | 0.116 | 685 | 0.457 | 1.21 [0.36, 2.71] | 0.338 | – |
| TerraMind detector ensemble (calibrated; see detector line) | 0.651 | 0.221 | 0.330 [0.175, 0.489] | 0.198 | 514 | 0.599 | 0.67 [0.15, 1.61] | 0.379 | 0.07 |
| **TerraMind Verify**, model candidates | 0.841 | 0.200 | 0.323 [0.161, 0.490] | 0.192 | 328 | 0.838 | 0.17 [0.09, 0.25] | 0.335 | 0.07 |
| **TerraMind Verify**, model + CVA candidates | 0.221 | 0.279 | 0.247 [0.096, 0.408] | 0.141 | 402 | 0.488 | 0.67 [0.30, 1.32] | 0.363 | 0.07 |

### Table 2 - robustness to degraded inputs

Pixel F1 / object precision / FP objects per km² / GT objects found.

| Method | `none` | `clouds` | `shift1.5` | `noise` |
|---|---|---|---|---|
| CVA + Otsu (classical) | 0.270 / 0.152 / 12.19 / 0.855 | 0.141 / 0.372 / 1.75 / 0.444 | 0.241 / 0.108 / 16.69 / 0.867 | 0.281 / 0.165 / 11.53 / 0.844 |
| FC-EF (open-source baseline arch.) | 0.165 / 0.500 / 0.61 / 0.224 | 0.111 / 0.253 / 1.54 / 0.375 | 0.178 / 0.487 / 0.69 / 0.236 | 0.161 / 0.532 / 0.53 / 0.211 |
| BIT-lite (transformer, research) | 0.161 / 0.527 / 0.81 / 0.239 | 0.112 / 0.258 / 1.71 / 0.369 | 0.168 / 0.522 / 0.85 / 0.258 | 0.153 / 0.560 / 0.66 / 0.222 |
| FC-Siam-diff, 1 member | 0.208 / 0.457 / 1.21 / 0.338 | 0.120 / 0.271 / 2.13 / 0.438 | 0.215 / 0.466 / 1.31 / 0.376 | 0.207 / 0.473 / 1.19 / 0.341 |
| FC-Siam-diff ensemble ×5 (previous detector) | 0.227 / 0.425 / 1.35 / 0.355 | 0.126 / 0.267 / 2.18 / 0.452 | 0.235 / 0.414 / 1.55 / 0.379 | 0.225 / 0.424 / 1.33 / 0.341 |
| Siam-ResNet18, no pretraining, 1 member (ablation) | 0.301 / 0.538 / 0.86 / 0.338 | 0.176 / 0.296 / 1.86 / 0.465 | 0.314 / 0.510 / 0.99 / 0.366 | 0.313 / 0.575 / 0.75 / 0.332 |
| TerraMind detector ensemble (calibrated; see detector line) | 0.330 / 0.599 / 0.67 / 0.379 | 0.215 / 0.285 / 2.23 / 0.455 | 0.336 / 0.603 / 0.67 / 0.390 | 0.337 / 0.625 / 0.62 / 0.376 |
| **TerraMind Verify**, model candidates | 0.323 / 0.838 / 0.17 / 0.335 | 0.157 / 0.743 / 0.21 / 0.236 | 0.330 / 0.849 / 0.17 / 0.349 | 0.326 / 0.839 / 0.18 / 0.340 |
| **TerraMind Verify**, model + CVA candidates | 0.247 / 0.488 / 0.67 / 0.363 | 0.144 / 0.808 / 0.06 / 0.127 | 0.237 / 0.481 / 0.67 / 0.335 | 0.251 / 0.492 / 0.65 / 0.343 |

### Table 3 - calibration and selective prediction (condition `none`)

| Method | Pixel ECE | Pixel Brier | Pixel NLL | Pixel AURC |
|---|---|---|---|---|
| FC-EF (open-source baseline arch.) | 0.0340 | 0.0506 | 0.1896 | 0.0173 |
| BIT-lite (transformer, research) | 0.0447 | 0.0508 | 0.2467 | 0.0092 |
| FC-Siam-diff ensemble ×5 (previous detector) | 0.0335 | 0.0473 | 0.1993 | 0.0192 |
| Siam-ResNet18, no pretraining, 1 member (ablation) | 0.0332 | 0.0433 | 0.1629 | 0.0069 |
| FC-Siam-diff, 1 member | 0.0430 | 0.0500 | 0.2154 | 0.0120 |
| TerraMind detector ensemble (calibrated; see detector line) | 0.0365 | 0.0421 | 0.1600 | 0.0047 |
| ensemble before Platt scaling | 0.0292 | – | 0.1628 | – |

Object-level confidence (TerraMind Verify candidates): verifier vs mean pixel probability.

| Method | Condition | ECE verifier | ECE p_mean | Brier verifier | Brier p_mean | AUC verifier | AUC p_mean | per-city AUC verifier | per-city AUC p_mean |
|---|---|---|---|---|---|---|---|---|---|
| terramind_verify | `none` | 0.256 | 0.317 | 0.306 | 0.339 | 0.580 | 0.541 | 0.657 | 0.627 |
| terramind_verify_cva | `none` | 0.030 | 0.124 | 0.137 | 0.132 | 0.690 | 0.884 | 0.704 | 0.905 |
| terramind_verify | `clouds` | 0.115 | 0.176 | 0.175 | 0.246 | 0.789 | 0.361 | 0.830 | 0.363 |
| terramind_verify_cva | `clouds` | 0.228 | 0.236 | 0.249 | 0.289 | 0.764 | 0.344 | 0.823 | 0.405 |
| terramind_verify | `shift1.5` | 0.259 | 0.319 | 0.306 | 0.342 | 0.582 | 0.529 | 0.623 | 0.610 |
| terramind_verify_cva | `shift1.5` | 0.029 | 0.123 | 0.137 | 0.132 | 0.682 | 0.882 | 0.700 | 0.897 |
| terramind_verify | `noise` | 0.283 | 0.344 | 0.311 | 0.351 | 0.604 | 0.566 | 0.656 | 0.630 |
| terramind_verify_cva | `noise` | 0.024 | 0.133 | 0.144 | 0.140 | 0.679 | 0.876 | 0.702 | 0.899 |

### Table 4 - what the policy did with the candidates

| Method | Condition | Candidates (CVA-only) | Claimed (CVA-only) | Abstained | of which true | Rejected | of which true |
|---|---|---|---|---|---|---|---|
| terramind_verify | `none` | 514 (0) | 328 (0) | 184 | 31 | 2 | 2 |
| terramind_verify_cva | `none` | 4241 (3727) | 402 (262) | 3793 | 527 | 46 | 5 |
| terramind_verify | `clouds` | 959 (0) | 257 (0) | 702 | 82 | 0 | 0 |
| terramind_verify_cva | `clouds` | 1219 (260) | 104 (10) | 1112 | 321 | 3 | 3 |
| terramind_verify | `shift1.5` | 522 (0) | 338 (0) | 181 | 26 | 3 | 2 |
| terramind_verify_cva | `shift1.5` | 4279 (3757) | 399 (253) | 3841 | 537 | 39 | 3 |
| terramind_verify | `noise` | 509 (0) | 342 (0) | 163 | 27 | 4 | 4 |
| terramind_verify_cva | `noise` | 4119 (3610) | 396 (252) | 3685 | 548 | 38 | 8 |

### Table 5 - per test city (condition `none`): pixel F1 / FP objects per km²

| City | km² | GT objects | CVA + Otsu (classical) | FC-Siam-diff ensemble ×5 (previous detector) | TerraMind detector ensemble (calibrated; see detector line) | TerraMind Verify, model candidates | TerraMind Verify, model + CVA candidates |
|---|---|---|---|---|---|---|---|
| test_00 | 15.0 | 34 | 0.328 / 20.81 | 0.139 / 0.53 | 0.199 / 0.20 | 0.192 / 0.20 | 0.219 / 0.80 |
| test_01 | 44.0 | 30 | 0.030 / 17.67 | 0.031 / 5.66 | 0.139 / 3.46 | 0.000 / 0.00 | 0.000 / 0.00 |
| test_02 | 21.8 | 33 | 0.011 / 24.59 | 0.051 / 1.83 | 0.122 / 0.09 | 0.117 / 0.05 | 0.008 / 3.17 |
| test_03 | 39.7 | 94 | 0.449 / 11.10 | 0.243 / 0.58 | 0.242 / 0.18 | 0.233 / 0.18 | 0.238 / 0.53 |
| test_04 | 19.2 | 42 | 0.621 / 6.40 | 0.615 / 0.78 | 0.656 / 0.36 | 0.655 / 0.36 | 0.621 / 0.16 |
| test_05 | 20.3 | 44 | 0.066 / 7.39 | 0.574 / 0.59 | 0.576 / 0.15 | 0.575 / 0.15 | 0.115 / 0.94 |
| test_06 | 9.3 | 32 | 0.036 / 14.33 | 0.249 / 3.23 | 0.346 / 0.54 | 0.346 / 0.54 | 0.038 / 3.23 |
| test_07 | 49.1 | 127 | 0.491 / 11.82 | 0.014 / 0.14 | 0.111 / 0.26 | 0.096 / 0.26 | 0.230 / 0.67 |
| test_08 | 30.4 | 26 | 0.116 / 19.34 | 0.327 / 0.33 | 0.478 / 0.00 | 0.443 / 0.00 | 0.086 / 0.39 |
| test_09 | 59.0 | 200 | 0.690 / 1.90 | 0.407 / 0.34 | 0.496 / 0.24 | 0.463 / 0.24 | 0.577 / 0.12 |
