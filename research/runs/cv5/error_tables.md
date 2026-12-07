_Generated from `benchmark_objects.csv` (13935 candidate objects, product pool `model+cva`)._

### E1 - decision vs truth, per condition

| Condition | Claimed true | Claimed false | Abstained true | Abstained false | Rejected true | Rejected false |
|---|---|---|---|---|---|---|
| `none` | 329 | 115 | 411 | 3427 | 0 | 2 |
| `clouds` | 172 | 105 | 226 | 721 | 0 | 0 |
| `shift1.5` | 314 | 125 | 421 | 3436 | 0 | 3 |
| `noise` | 317 | 117 | 433 | 3261 | 0 | 0 |

### E2 - claim precision by object size (condition `none`)

| Size | Candidates | Share true | Claimed | Claim precision | Abstained | Rejected |
|---|---|---|---|---|---|---|
| 6-19 px (<0.2 ha) | 2012 | 0.11 | 60 | 0.57 | 1951 | 1 |
| 20-99 px | 1697 | 0.19 | 208 | 0.70 | 1489 | 0 |
| 100-499 px | 464 | 0.33 | 144 | 0.82 | 319 | 1 |
| >=500 px (>=5 ha) | 111 | 0.37 | 32 | 0.97 | 79 | 0 |

### E3 - claim precision by change category (condition `none`)

| Category | Candidates | Claimed | Claim precision |
|---|---|---|---|
| surface_change | 2433 | 293 | 0.77 |
| vegetation_gain | 797 | 26 | 0.50 |
| vegetation_to_built_or_bare | 413 | 41 | 0.80 |
| built_or_bare_increase | 349 | 23 | 0.61 |
| vegetation_loss | 105 | 23 | 0.70 |
| water_decrease | 103 | 13 | 0.38 |
| water_increase | 84 | 25 | 0.88 |

### E4 - alternative explanations raised, and how often the object was really a change

| Condition | Alternative | Objects flagged | Share true change |
|---|---|---|---|
| `none` | cloud_or_shadow | 519 | 0.11 |
| `none` | water_level_fluctuation | 87 | 0.21 |
| `none` | misregistration | 61 | 0.02 |
| `none` | snow | 13 | 0.00 |
| `clouds` | cloud_or_shadow | 669 | 0.17 |
| `clouds` | water_level_fluctuation | 174 | 0.11 |
| `clouds` | snow | 4 | 0.25 |
| `clouds` | misregistration | 1 | 0.00 |
| `shift1.5` | cloud_or_shadow | 529 | 0.11 |
| `shift1.5` | water_level_fluctuation | 85 | 0.18 |
| `shift1.5` | misregistration | 73 | 0.08 |
| `shift1.5` | snow | 14 | 0.00 |
| `noise` | cloud_or_shadow | 487 | 0.12 |
| `noise` | water_level_fluctuation | 108 | 0.22 |
| `noise` | misregistration | 64 | 0.05 |
| `noise` | snow | 15 | 0.07 |

### E5 - evidence level of abstained TRUE changes (recall lost to abstention)

| Condition | high | medium | low | unusable |
|---|---|---|---|---|
| `none` | 0 | 361 | 38 | 12 |
| `clouds` | 0 | 125 | 32 | 69 |
| `shift1.5` | 0 | 370 | 36 | 15 |
| `noise` | 0 | 385 | 37 | 11 |
