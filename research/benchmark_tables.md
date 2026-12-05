_Generated from `benchmark_results.json` (created 2026-12-05T17:08:28Z)._

Validation cities: train_02, train_07, train_11. Test cities: 10. Detection threshold 0.1; policy tau_supported 0.05, tau_reject 0.01; object match IoU-overlap >= 0.25; min object 6 px.

### Table 1 - clean test imagery (condition `none`)

| Method | Pixel P | Pixel R | Pixel F1 [95% CI] | IoU | Objects | Object precision | FP objects / km² [95% CI] | GT objects found | s / km² |
|---|---|---|---|---|---|---|---|---|---|
| CVA + Otsu (classical) | 0.174 | 0.596 | 0.270 [0.108, 0.450] | 0.156 | 4424 | 0.152 | 12.19 [7.80, 17.18] | 0.855 | 0.00 |
| FC-EF (open-source baseline arch.) | 0.355 | 0.108 | 0.165 [0.031, 0.315] | 0.090 | 378 | 0.500 | 0.61 [0.08, 1.56] | 0.224 | 0.02 |
| BIT-lite (transformer, research) | 0.390 | 0.102 | 0.161 [0.119, 0.213] | 0.088 | 526 | 0.527 | 0.81 [0.12, 2.08] | 0.239 | 0.10 |
| FC-Siam-diff, 1 member | 0.331 | 0.182 | 0.235 [0.086, 0.422] | 0.133 | 790 | 0.448 | 1.42 [0.47, 2.99] | 0.391 | – |
| FC-Siam-diff ensemble ×5 (calibrated) | 0.334 | 0.212 | 0.259 [0.098, 0.460] | 0.149 | 851 | 0.415 | 1.62 [0.57, 3.38] | 0.414 | 0.11 |
| **TerraMind Verify** (ensemble + evidence + policy) | 0.733 | 0.192 | 0.304 [0.123, 0.477] | 0.179 | 478 | 0.628 | 0.58 [0.31, 1.03] | 0.361 | 0.11 |

### Table 2 - robustness to degraded inputs

Pixel F1 / object precision / FP objects per km² / GT objects found.

| Method | `none` | `clouds` | `shift1.5` | `noise` |
|---|---|---|---|---|
| CVA + Otsu (classical) | 0.270 / 0.152 / 12.19 / 0.855 | 0.141 / 0.372 / 1.75 / 0.444 | 0.241 / 0.108 / 16.69 / 0.867 | 0.281 / 0.165 / 11.53 / 0.844 |
| FC-EF (open-source baseline arch.) | 0.165 / 0.500 / 0.61 / 0.224 | 0.111 / 0.253 / 1.54 / 0.375 | 0.178 / 0.487 / 0.69 / 0.236 | 0.161 / 0.532 / 0.53 / 0.211 |
| BIT-lite (transformer, research) | 0.161 / 0.527 / 0.81 / 0.239 | 0.112 / 0.258 / 1.71 / 0.369 | 0.168 / 0.522 / 0.85 / 0.258 | 0.153 / 0.560 / 0.66 / 0.222 |
| FC-Siam-diff, 1 member | 0.235 / 0.448 / 1.42 / 0.391 | 0.131 / 0.283 / 2.24 / 0.479 | 0.236 / 0.451 / 1.39 / 0.388 | 0.235 / 0.462 / 1.37 / 0.384 |
| FC-Siam-diff ensemble ×5 (calibrated) | 0.259 / 0.415 / 1.62 / 0.414 | 0.140 / 0.275 / 2.26 / 0.489 | 0.261 / 0.419 / 1.60 / 0.421 | 0.259 / 0.421 / 1.59 / 0.403 |
| **TerraMind Verify** (ensemble + evidence + policy) | 0.304 / 0.628 / 0.58 / 0.361 | 0.154 / 0.586 / 0.40 / 0.225 | 0.307 / 0.616 / 0.61 / 0.367 | 0.301 / 0.612 / 0.62 / 0.352 |

### Table 3 - calibration and selective prediction (condition `none`)

| Method | Pixel ECE | Pixel Brier | Pixel NLL | Pixel AURC |
|---|---|---|---|---|
| FC-EF (open-source baseline arch.) | 0.0340 | 0.0506 | 0.1896 | 0.0173 |
| BIT-lite (transformer, research) | 0.0447 | 0.0508 | 0.2467 | 0.0092 |
| FC-Siam-diff, 1 member | 0.0428 | 0.0498 | 0.2156 | 0.0118 |
| FC-Siam-diff ensemble ×5 (calibrated) | 0.0333 | 0.0471 | 0.1985 | 0.0191 |
| ensemble before Platt scaling | 0.0276 | – | 0.1816 | – |

Object-level confidence (TerraMind Verify candidates): verifier vs mean pixel probability.

| Condition | ECE verifier | ECE p_mean | Brier verifier | Brier p_mean | AURC verifier | AURC p_mean | AUC verifier | AUC p_mean |
|---|---|---|---|---|---|---|---|---|
| `none` | 0.096 | 0.255 | 0.196 | 0.303 | 0.369 | 0.515 | 0.756 | 0.594 |
| `clouds` | 0.487 | 0.229 | 0.529 | 0.251 | 0.832 | 0.839 | 0.364 | 0.348 |
| `shift1.5` | 0.093 | 0.258 | 0.193 | 0.305 | 0.362 | 0.506 | 0.763 | 0.605 |
| `noise` | 0.109 | 0.262 | 0.210 | 0.308 | 0.381 | 0.507 | 0.730 | 0.592 |

### Table 4 - what the policy did with the candidates

| Condition | Candidates | Claimed | Abstained | of which true | Rejected | of which true |
|---|---|---|---|---|---|---|
| `none` | 851 | 478 | 350 | 44 | 23 | 9 |
| `clouds` | 958 | 297 | 643 | 78 | 18 | 11 |
| `shift1.5` | 850 | 492 | 336 | 46 | 22 | 7 |
| `noise` | 844 | 490 | 333 | 45 | 21 | 10 |

### Table 5 - per test city (condition `none`): pixel F1 / FP objects per km²

| City | km² | GT objects | CVA + Otsu (classical) | FC-Siam-diff ensemble ×5 (calibrated) | TerraMind Verify (ensemble + evidence + policy) |
|---|---|---|---|---|---|
| test_00 | 15.0 | 34 | 0.328 / 20.81 | 0.175 / 0.66 | 0.168 / 0.66 |
| test_01 | 44.0 | 30 | 0.030 / 17.67 | 0.034 / 6.48 | 0.000 / 0.00 |
| test_02 | 21.8 | 33 | 0.011 / 24.59 | 0.071 / 2.57 | 0.073 / 2.11 |
| test_03 | 39.7 | 94 | 0.449 / 11.10 | 0.311 / 0.71 | 0.249 / 0.43 |
| test_04 | 19.2 | 42 | 0.621 / 6.40 | 0.673 / 1.04 | 0.671 / 0.88 |
| test_05 | 20.3 | 44 | 0.066 / 7.39 | 0.573 / 1.08 | 0.568 / 1.08 |
| test_06 | 9.3 | 32 | 0.036 / 14.33 | 0.231 / 3.02 | 0.237 / 2.59 |
| test_07 | 49.1 | 127 | 0.491 / 11.82 | 0.021 / 0.20 | 0.020 / 0.20 |
| test_08 | 30.4 | 26 | 0.116 / 19.34 | 0.368 / 0.56 | 0.380 / 0.33 |
| test_09 | 59.0 | 200 | 0.690 / 1.90 | 0.465 / 0.37 | 0.451 / 0.37 |
