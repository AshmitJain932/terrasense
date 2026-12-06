_Generated from `benchmark_objects.csv` (2578 candidate objects, product pool `model`)._

### E1 - decision vs truth, per condition

| Condition | Claimed true | Claimed false | Abstained true | Abstained false | Rejected true | Rejected false |
|---|---|---|---|---|---|---|
| `none` | 303 | 52 | 32 | 178 | 0 | 0 |
| `clouds` | 182 | 57 | 74 | 628 | 1 | 0 |
| `shift1.5` | 301 | 51 | 27 | 173 | 2 | 0 |
| `noise` | 292 | 54 | 26 | 142 | 2 | 1 |

### E2 - claim precision by object size (condition `none`)

| Size | Candidates | Share true | Claimed | Claim precision | Abstained | Rejected |
|---|---|---|---|---|---|---|
| 6-19 px (<0.2 ha) | 215 | 0.55 | 136 | 0.82 | 79 | 0 |
| 20-99 px | 225 | 0.58 | 133 | 0.86 | 92 | 0 |
| 100-499 px | 114 | 0.69 | 79 | 0.90 | 35 | 0 |
| >=500 px (>=5 ha) | 11 | 0.73 | 7 | 1.00 | 4 | 0 |

### E3 - claim precision by change category (condition `none`)

| Category | Candidates | Claimed | Claim precision |
|---|---|---|---|
| surface_change | 232 | 187 | 0.87 |
| vegetation_gain | 103 | 18 | 0.50 |
| vegetation_to_built_or_bare | 81 | 45 | 0.89 |
| water_increase | 72 | 56 | 0.91 |
| vegetation_loss | 31 | 20 | 0.90 |
| water_decrease | 26 | 14 | 0.79 |
| built_or_bare_increase | 20 | 15 | 0.80 |

### E4 - alternative explanations raised, and how often the object was really a change

| Condition | Alternative | Objects flagged | Share true change |
|---|---|---|---|
| `none` | water_level_fluctuation | 45 | 0.53 |
| `none` | misregistration | 37 | 0.14 |
| `none` | cloud_or_shadow | 22 | 0.86 |
| `none` | snow | 2 | 0.50 |
| `clouds` | cloud_or_shadow | 601 | 0.12 |
| `clouds` | water_level_fluctuation | 176 | 0.15 |
| `clouds` | misregistration | 5 | 0.00 |
| `clouds` | snow | 1 | 0.00 |
| `shift1.5` | water_level_fluctuation | 40 | 0.57 |
| `shift1.5` | misregistration | 36 | 0.14 |
| `shift1.5` | cloud_or_shadow | 24 | 0.83 |
| `shift1.5` | snow | 2 | 0.50 |
| `noise` | water_level_fluctuation | 42 | 0.57 |
| `noise` | misregistration | 30 | 0.17 |
| `noise` | cloud_or_shadow | 24 | 0.83 |
| `noise` | snow | 2 | 0.50 |

### E5 - evidence level of abstained TRUE changes (recall lost to abstention)

| Condition | high | medium | low | unusable |
|---|---|---|---|---|
| `none` | 0 | 0 | 23 | 9 |
| `clouds` | 0 | 0 | 14 | 60 |
| `shift1.5` | 0 | 0 | 20 | 7 |
| `noise` | 0 | 0 | 21 | 5 |
