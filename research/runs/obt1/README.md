# Run `obt1`: extra training areas from Earth Engine (D21)

- **Notebook:** `notebooks/colab_earth_engine_extra_data.ipynb` at commit `1146a86`, Colab GPU. The Earth Engine
  sign-in cell was edited by hand to request fewer permissions, the change later committed as `e100339`.
- **Export:** 50 areas requested, 49 exported.
  - `casablanca_bouskoura` was skipped: 100% of its pixels had no usable imagery or labels.
  - All 49 exported areas had no unusable pixels, 24 or more scenes per year, and a median of at least 12 clear
    observations per pixel.
  - Change (a building appeared between 2018 and 2023) covers 0.7%–5.3% of each area, median 2.4%.
  - Per-area details: `extra_data/manifest.json`. The imagery and labels themselves are not committed; they stay in
    the user's Colab or Drive.
- **Training:** the current 3-city recipe was trained twice with seeds 0–2, without (`s2_siam_resnet18_ssl4eo_ens`)
  and with (`s2_siam_resnet18_ssl4eo_obt`) the new areas, at a 30% patch share. Cards and logs are in `models/`.
- **Determinism:** the baseline arm is bit-identical to the one in `research/runs/colab_r50`: same weight SHA-256,
  same validation F1 per member. GPU training is deterministic for a given seed here, so the difference between
  the two arms comes from the data alone.
- **Benchmark:** OSCD only, the 3-city protocol. Tables are in `benchmark_tables.md`. The objects CSV is not
  included.

**Result: not adopted** (see `docs/DECISIONS.md` D21 result).
