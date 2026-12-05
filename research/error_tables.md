_Generated from `benchmark_objects.csv` (3503 candidate objects)._

### E1 - decision vs truth, per condition

| Condition | Claimed true | Claimed false | Abstained true | Abstained false | Rejected true | Rejected false |
|---|---|---|---|---|---|---|
| `none` | 300 | 178 | 44 | 306 | 9 | 14 |
| `clouds` | 174 | 123 | 78 | 565 | 11 | 7 |
| `shift1.5` | 303 | 189 | 46 | 290 | 7 | 15 |
| `noise` | 300 | 190 | 45 | 288 | 10 | 11 |

### E2 - claim precision by object size (condition `none`)

| Size | Candidates | Share true | Claimed | Claim precision | Abstained | Rejected |
|---|---|---|---|---|---|---|
| 6-19 px (<0.2 ha) | 349 | 0.36 | 182 | 0.57 | 157 | 10 |
| 20-99 px | 337 | 0.44 | 201 | 0.62 | 125 | 11 |
| 100-499 px | 136 | 0.52 | 85 | 0.74 | 49 | 2 |
| >=500 px (>=5 ha) | 29 | 0.34 | 10 | 1.00 | 19 | 0 |

### E3 - claim precision by change category (condition `none`)

| Category | Candidates | Claimed | Claim precision |
|---|---|---|---|
| surface_change | 280 | 216 | 0.64 |
| vegetation_gain | 219 | 77 | 0.35 |
| vegetation_to_built_or_bare | 127 | 46 | 0.65 |
| built_or_bare_increase | 73 | 54 | 0.74 |
| water_increase | 68 | 41 | 0.88 |
| vegetation_loss | 55 | 35 | 0.66 |
| water_decrease | 29 | 9 | 0.56 |

### E4 - alternative explanations raised, and how often the object was really a change

| Condition | Alternative | Objects flagged | Share true change |
|---|---|---|---|
| `none` | water_level_fluctuation | 46 | 0.46 |
| `none` | misregistration | 41 | 0.10 |
| `none` | cloud_or_shadow | 29 | 0.55 |
| `none` | snow | 1 | 0.00 |
| `clouds` | cloud_or_shadow | 463 | 0.15 |
| `clouds` | water_level_fluctuation | 120 | 0.13 |
| `clouds` | misregistration | 7 | 0.00 |
| `shift1.5` | water_level_fluctuation | 40 | 0.45 |
| `shift1.5` | misregistration | 38 | 0.11 |
| `shift1.5` | cloud_or_shadow | 31 | 0.52 |
| `shift1.5` | snow | 1 | 0.00 |
| `noise` | water_level_fluctuation | 37 | 0.49 |
| `noise` | misregistration | 31 | 0.03 |
| `noise` | cloud_or_shadow | 23 | 0.61 |
| `noise` | snow | 1 | 0.00 |

### E5 - evidence level of abstained TRUE changes (recall lost to abstention)

| Condition | high | medium | low | unusable |
|---|---|---|---|---|
| `none` | 0 | 15 | 24 | 5 |
| `clouds` | 0 | 11 | 20 | 47 |
| `shift1.5` | 0 | 16 | 24 | 6 |
| `noise` | 0 | 19 | 21 | 5 |
