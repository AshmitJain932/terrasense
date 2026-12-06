_Generated from `benchmark_objects.csv` (2504 candidate objects, product pool `model`)._

### E1 - decision vs truth, per condition

| Condition | Claimed true | Claimed false | Abstained true | Abstained false | Rejected true | Rejected false |
|---|---|---|---|---|---|---|
| `none` | 275 | 53 | 31 | 153 | 2 | 0 |
| `clouds` | 191 | 66 | 82 | 620 | 0 | 0 |
| `shift1.5` | 287 | 51 | 26 | 155 | 2 | 1 |
| `noise` | 287 | 55 | 27 | 136 | 4 | 0 |

### E2 - claim precision by object size (condition `none`)

| Size | Candidates | Share true | Claimed | Claim precision | Abstained | Rejected |
|---|---|---|---|---|---|---|
| 6-19 px (<0.2 ha) | 158 | 0.49 | 88 | 0.75 | 68 | 2 |
| 20-99 px | 232 | 0.61 | 152 | 0.84 | 80 | 0 |
| 100-499 px | 105 | 0.70 | 76 | 0.91 | 29 | 0 |
| >=500 px (>=5 ha) | 19 | 0.79 | 12 | 1.00 | 7 | 0 |

### E3 - claim precision by change category (condition `none`)

| Category | Candidates | Claimed | Claim precision |
|---|---|---|---|
| surface_change | 207 | 163 | 0.85 |
| vegetation_gain | 95 | 16 | 0.50 |
| vegetation_to_built_or_bare | 70 | 46 | 0.91 |
| water_increase | 62 | 50 | 0.84 |
| vegetation_loss | 35 | 24 | 0.88 |
| water_decrease | 24 | 12 | 0.83 |
| built_or_bare_increase | 21 | 17 | 0.76 |

### E4 - alternative explanations raised, and how often the object was really a change

| Condition | Alternative | Objects flagged | Share true change |
|---|---|---|---|
| `none` | water_level_fluctuation | 34 | 0.62 |
| `none` | cloud_or_shadow | 28 | 0.89 |
| `none` | misregistration | 27 | 0.22 |
| `none` | snow | 2 | 0.50 |
| `clouds` | cloud_or_shadow | 602 | 0.14 |
| `clouds` | water_level_fluctuation | 167 | 0.18 |
| `clouds` | misregistration | 7 | 0.00 |
| `clouds` | snow | 1 | 0.00 |
| `shift1.5` | water_level_fluctuation | 35 | 0.60 |
| `shift1.5` | misregistration | 32 | 0.12 |
| `shift1.5` | cloud_or_shadow | 29 | 0.90 |
| `shift1.5` | snow | 2 | 0.50 |
| `noise` | water_level_fluctuation | 41 | 0.59 |
| `noise` | misregistration | 28 | 0.07 |
| `noise` | cloud_or_shadow | 25 | 0.88 |
| `noise` | snow | 2 | 0.50 |

### E5 - evidence level of abstained TRUE changes (recall lost to abstention)

| Condition | high | medium | low | unusable |
|---|---|---|---|---|
| `none` | 0 | 0 | 23 | 8 |
| `clouds` | 0 | 0 | 20 | 62 |
| `shift1.5` | 0 | 0 | 19 | 7 |
| `noise` | 0 | 0 | 21 | 6 |
