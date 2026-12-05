# Experiment 3: cross-sensor verification of surface water (Sentinel-1 vs Sentinel-2)

**Question.** If a "water" claim must be confirmed by two physically independent sensors, is it more reliable?
And does TerraMind avoid claiming corroboration that is not there?

**Script:** `research/experiments/exp3_cross_sensor.py`
**Results:** `research/exp3_cross_sensor.json` (1,000 chip-level bootstrap resamples, seed 0)
**Code under test:** `backend/terramind/ai/water.py` (sensor rules and state fusion) and
`backend/terramind/geo/quality.py` (heuristic cloud mask).

## Setup

**Data:** Sen1Floods11 hand-labelled chips (Bonafilia et al., 2020; CC BY 4.0). Each chip is 512×512 at
about 10 m, with:
- S1 VV/VH gamma0 (dB);
- S2 L1C, 13 bands;
- labels: −1 = no data, 0 = dry, 1 = water.

**Splits:**
- train, 252 chips: thresholds were fitted here only;
- test, 90 chips;
- Bolivia, 15 chips: a whole country excluded from the dataset's own splits, used as the out-of-distribution test.

**Sensor rules** (no learned model; the deliberately simple baselines that a quality-aware fusion policy has to
beat):
- S2: MNDWI > 0.15 on pixels the heuristic cloud/shadow mask marks clear. Fitted on train; F1 0.859.
- S1: VV < −15.5 dB after a 5×5 despeckle. Fitted on train; F1 0.608.

**Strategies compared:**
- `s2_clear_only`: S2 scored only on its clear pixels, which is a different denominator.
- `s2_naive`: S2 everywhere, as if clouds were ignored.
- `s1_only`.
- `or` and `and`.
- `quality_aware`: S2 where clear, otherwise S1.
- `terramind_claims`: claim water or dry where both sensors agree or only one sensor is valid. Disputed pixels get
  no claim, so this strategy abstains.

## Results — pixel water IoU (95% CI from chip bootstrap)

| Strategy | Test IoU | Test F1 | Test P / R | Bolivia (OOD) IoU | Bolivia F1 |
|---|---|---|---|---|---|
| s1_only (VV threshold) | 0.465 [0.336, 0.586] | 0.635 | 0.789 / 0.531 | 0.536 [0.420, 0.593] | 0.698 |
| s2_naive | 0.778 [0.688, 0.840] | 0.875 | 0.874 / 0.876 | 0.713 [0.526, 0.823] | 0.832 |
| or | 0.712 | 0.832 | 0.786 / 0.883 | 0.738 | 0.849 |
| and | 0.507 | 0.673 | **0.983** / 0.512 | 0.527 | 0.690 |
| quality_aware (S2, S1 under cloud) | 0.784 [0.702, 0.848] | 0.879 | 0.885 / 0.874 | 0.743 [0.580, 0.841] | 0.852 |
| s2_clear_only (clear pixels only) | 0.820 | 0.901 | 0.889 / 0.914 | 0.781 | 0.877 |
| **terramind_claims** (abstains on disputes) | **0.822** [0.726, 0.885] | **0.902** | 0.972 / 0.842 | **0.819** [0.647, 0.894] | **0.901** |

`terramind_claims` makes a claim on **92.4%** of labelled pixels (test) and **90.9%** (Bolivia). Its scores
cover only those pixels, so it is **not** directly comparable to the full-coverage rows. Its advantage comes
from declining the hardest 8–9% of pixels; it does not label those pixels better.

## Corroboration precision (the claim Engine B/C makes)

Fraction of pixels in each fusion state that the hand labels mark as water:

| State | Test: n px | Test: label water | Bolivia: n px | Bolivia: label water |
|---|---|---|---|---|
| corroborated_water (both sensors) | 1,336,402 | **0.983** | 255,499 | **0.959** |
| corroborated_dry | 17,169,595 | 0.011 | 2,039,502 | 0.006 |
| disputed: optical water, SAR dry | 1,157,093 | 0.781 | 243,637 | 0.656 |
| disputed: SAR water, optical dry | 347,596 | 0.066 | 12,320 | 0.306 |
| sar_only_water (optical masked) | 40,859 | 0.618 | 14,041 | 0.585 |
| optical_only_water (SAR missing) | 158 | 0.994 | 7,068 | 0.336 |

- **The false-corroboration rate is 1.7% on test and 4.1% on Bolivia.** This is the share of "corroborated
  water" pixels that are labelled dry. When only one sensor says water, precision is 0.58–0.62 for SAR alone.
  Requiring agreement is the main reason the corroborated state is reliable.
- The system never labels a pixel as corroborated unless both sensors are valid and agree. This is checked by
  `tests/unit/test_water_fusion.py`, and the purity numbers above match that definition.

## What this does *not* show (read before citing)

1. **Disputed pixels are not 50/50.** When optical says water and SAR says dry, the label is water 78% of the
   time on test and 66% on Bolivia. This is mostly flooded vegetation and wind-roughened water, which raise
   backscatter. Abstaining on these pixels costs recall (0.842 vs 0.914 for S2 on clear pixels). If a user needs
   a complete flood extent rather than verified claims, "prefer optical when clear" is the better rule on this
   data. TerraMind shows disputed pixels as their own map class so the analyst can see them.
2. **The S1 rule is weak** (IoU 0.46). It is a global threshold; a learned SAR model would do better. Its role
   here is to be an *independent* second opinion, not the best single mapper.
3. **Possible label bias towards optical.** The hand labels were drawn by annotators looking at the imagery. We
   have not verified how much they relied on S2, and S2 rules may be favoured.
4. **Cloud robustness is barely exercised.** The heuristic mask flags only 1.1% (test) and 1.9% (Bolivia) of
   labelled pixels as cloud, because most cloudy pixels in Sen1Floods11 are already labelled −1. On those pixels
   S1 beats S2 (test F1 0.509 vs 0.325; Bolivia 0.572 vs 0.299), but the sample is small (226k and 54k pixels).
   The mask's recall is known to be low (`research/cloud_mask_eval.json`), so undetected cloud remains in the S2
   inputs.
5. **Sensor timing:** S1 and S2 are near-coincident by the dataset's construction. We did not verify the gap per
   chip, so some disagreement may come from the flood itself changing between acquisitions.
6. **Bolivia has only 15 chips.** The CIs are wide, which shows in the [0.647, 0.894] interval for
   `terramind_claims`.

## Product consequence

- Flood-extent outputs report water as `corroborated` only where both sensors agree (precision ≥ 0.96 on both
  test sets). Single-sensor water is labelled as such, with lower stated reliability.
- Disputed pixels are shown as a separate class rather than hidden.
- The verification centre should send disputed areas to human review first, since 66–78% of
  "optical water / SAR dry" pixels are in fact water.
