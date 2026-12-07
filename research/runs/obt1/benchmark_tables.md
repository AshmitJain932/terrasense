_Generated from `benchmark_results.json` (created 2026-12-07T06:45:39Z)._

Detector: `s2_siam_resnet18_ssl4eo_ens` (validation pixel F1: s2_siam_resnet18_ssl4eo_obt 0.369, s2_siam_resnet18_ssl4eo_ens 0.413). Product candidate pool: `model`.

Validation cities: train_02, train_07, train_11. Test cities: 10. Detection threshold 0.2; policy tau_supported 0.05, tau_reject 0.01; object match IoU-overlap >= 0.25; min object 6 px.

### Table 1 - clean test imagery (condition `none`)

| Method | Pixel P | Pixel R | Pixel F1 [95% CI] | IoU | Objects | Object precision | FP objects / km² [95% CI] | GT objects found | s / km² |
|---|---|---|---|---|---|---|---|---|---|
| CVA + Otsu (classical) | 0.174 | 0.596 | 0.270 [0.108, 0.450] | 0.156 | 4424 | 0.152 | 12.19 [7.80, 17.18] | 0.855 | 0.01 |
| Siam-ResNet18, SSL4EO-pretrained, + Open Buildings Temporal areas | 0.593 | 0.129 | 0.212 [0.109, 0.330] | 0.118 | 577 | 0.510 | 0.92 [0.15, 2.38] | 0.344 | 0.01 |
| TerraMind detector ensemble (calibrated; see detector line) | 0.636 | 0.199 | 0.304 [0.173, 0.448] | 0.179 | 565 | 0.593 | 0.75 [0.15, 1.86] | 0.387 | 0.02 |
| **TerraMind Verify**, model candidates | 0.846 | 0.180 | 0.297 [0.160, 0.456] | 0.174 | 355 | 0.854 | 0.17 [0.09, 0.26] | 0.350 | 0.02 |
| **TerraMind Verify**, model + CVA candidates | 0.235 | 0.261 | 0.247 [0.101, 0.400] | 0.141 | 393 | 0.486 | 0.66 [0.29, 1.29] | 0.340 | 0.02 |

### Table 2 - robustness to degraded inputs

Pixel F1 / object precision / FP objects per km² / GT objects found.

| Method | `none` | `clouds` | `shift1.5` | `noise` |
|---|---|---|---|---|
| CVA + Otsu (classical) | 0.270 / 0.152 / 12.19 / 0.855 | 0.141 / 0.372 / 1.75 / 0.444 | 0.241 / 0.108 / 16.69 / 0.867 | 0.281 / 0.165 / 11.53 / 0.844 |
| Siam-ResNet18, SSL4EO-pretrained, + Open Buildings Temporal areas | 0.212 / 0.510 / 0.92 / 0.344 | 0.117 / 0.251 / 2.19 / 0.394 | 0.212 / 0.449 / 1.20 / 0.353 | 0.214 / 0.587 / 0.67 / 0.332 |
| TerraMind detector ensemble (calibrated; see detector line) | 0.304 / 0.593 / 0.75 / 0.387 | 0.181 / 0.273 / 2.23 / 0.441 | 0.311 / 0.596 / 0.73 / 0.390 | 0.312 / 0.619 / 0.64 / 0.364 |
| **TerraMind Verify**, model candidates | 0.297 / 0.854 / 0.17 / 0.350 | 0.152 / 0.762 / 0.19 / 0.231 | 0.305 / 0.856 / 0.17 / 0.355 | 0.299 / 0.842 / 0.18 / 0.335 |
| **TerraMind Verify**, model + CVA candidates | 0.247 / 0.486 / 0.66 / 0.340 | 0.139 / 0.757 / 0.08 / 0.124 | 0.247 / 0.478 / 0.67 / 0.340 | 0.237 / 0.494 / 0.64 / 0.341 |

### Table 3 - calibration and selective prediction (condition `none`)

| Method | Pixel ECE | Pixel Brier | Pixel NLL | Pixel AURC |
|---|---|---|---|---|
| Siam-ResNet18, SSL4EO-pretrained, + Open Buildings Temporal areas | 0.0388 | 0.0451 | 0.1846 | 0.0075 |
| TerraMind detector ensemble (calibrated; see detector line) | 0.0368 | 0.0427 | 0.1653 | 0.0055 |
| ensemble before Platt scaling | 0.0280 | – | 0.1645 | – |

Object-level confidence (TerraMind Verify candidates): verifier vs mean pixel probability.

| Method | Condition | ECE verifier | ECE p_mean | Brier verifier | Brier p_mean | AUC verifier | AUC p_mean | per-city AUC verifier | per-city AUC p_mean |
|---|---|---|---|---|---|---|---|---|---|
| terramind_verify | `none` | 0.256 | 0.321 | 0.308 | 0.346 | 0.553 | 0.495 | 0.566 | 0.569 |
| terramind_verify_cva | `none` | 0.028 | 0.127 | 0.141 | 0.137 | 0.673 | 0.871 | 0.682 | 0.903 |
| terramind_verify | `clouds` | 0.104 | 0.197 | 0.167 | 0.248 | 0.794 | 0.345 | 0.832 | 0.326 |
| terramind_verify_cva | `clouds` | 0.225 | 0.262 | 0.248 | 0.298 | 0.765 | 0.320 | 0.819 | 0.357 |
| terramind_verify | `shift1.5` | 0.257 | 0.319 | 0.306 | 0.345 | 0.570 | 0.510 | 0.574 | 0.589 |
| terramind_verify_cva | `shift1.5` | 0.029 | 0.125 | 0.140 | 0.135 | 0.679 | 0.870 | 0.685 | 0.894 |
| terramind_verify | `noise` | 0.283 | 0.345 | 0.311 | 0.354 | 0.623 | 0.560 | 0.631 | 0.628 |
| terramind_verify_cva | `noise` | 0.023 | 0.136 | 0.146 | 0.144 | 0.678 | 0.865 | 0.688 | 0.893 |

### Table 4 - what the policy did with the candidates

| Method | Condition | Candidates (CVA-only) | Claimed (CVA-only) | Abstained | of which true | Rejected | of which true |
|---|---|---|---|---|---|---|---|
| terramind_verify | `none` | 565 (0) | 355 (0) | 210 | 32 | 0 | 0 |
| terramind_verify_cva | `none` | 4309 (3744) | 393 (255) | 3914 | 569 | 2 | 0 |
| terramind_verify | `clouds` | 942 (0) | 240 (0) | 702 | 74 | 0 | 0 |
| terramind_verify_cva | `clouds` | 1208 (266) | 103 (7) | 1105 | 327 | 0 | 0 |
| terramind_verify | `shift1.5` | 554 (0) | 354 (0) | 200 | 27 | 0 | 0 |
| terramind_verify_cva | `shift1.5` | 4326 (3772) | 395 (254) | 3928 | 567 | 3 | 0 |
| terramind_verify | `noise` | 517 (0) | 349 (0) | 168 | 26 | 0 | 0 |
| terramind_verify_cva | `noise` | 4166 (3649) | 389 (249) | 3777 | 578 | 0 | 0 |

### Table 5 - per test city (condition `none`): pixel F1 / FP objects per km²

| City | km² | GT objects | CVA + Otsu (classical) | TerraMind detector ensemble (calibrated; see detector line) | TerraMind Verify, model candidates | TerraMind Verify, model + CVA candidates |
|---|---|---|---|---|---|---|
| test_00 | 15.0 | 34 | 0.328 / 20.81 | 0.196 / 0.27 | 0.189 / 0.27 | 0.245 / 0.60 |
| test_01 | 44.0 | 30 | 0.030 / 17.67 | 0.120 / 4.03 | 0.000 / 0.00 | 0.000 / 0.00 |
| test_02 | 21.8 | 33 | 0.011 / 24.59 | 0.089 / 0.14 | 0.091 / 0.09 | 0.008 / 3.12 |
| test_03 | 39.7 | 94 | 0.449 / 11.10 | 0.200 / 0.18 | 0.192 / 0.18 | 0.243 / 0.50 |
| test_04 | 19.2 | 42 | 0.621 / 6.40 | 0.625 / 0.36 | 0.622 / 0.36 | 0.598 / 0.16 |
| test_05 | 20.3 | 44 | 0.066 / 7.39 | 0.540 / 0.10 | 0.539 / 0.10 | 0.182 / 0.89 |
| test_06 | 9.3 | 32 | 0.036 / 14.33 | 0.419 / 0.75 | 0.420 / 0.75 | 0.042 / 3.34 |
| test_07 | 49.1 | 127 | 0.491 / 11.82 | 0.135 / 0.26 | 0.112 / 0.26 | 0.211 / 0.65 |
| test_08 | 30.4 | 26 | 0.116 / 19.34 | 0.447 / 0.00 | 0.431 / 0.00 | 0.076 / 0.36 |
| test_09 | 59.0 | 200 | 0.690 / 1.90 | 0.441 / 0.17 | 0.414 / 0.17 | 0.548 / 0.17 |
