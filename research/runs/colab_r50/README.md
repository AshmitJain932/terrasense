# Colab GPU run `r50` (2026-12-06)

Produced by `notebooks/colab_train_detector.ipynb` at commit `923613d` on a Colab GPU. `RUN_INFO.json` lists the
training arguments. It was uploaded by the user as the notebook's results zip and committed unchanged, except that
`benchmark_objects.csv` (2 MB of per-object rows) is left out.

- `benchmark_results.{json,csv}`, `benchmark_tables.md`, `error_tables.md`: the benchmark output of this run.
- `models/*/card.json`, `train_log.txt`: cards and logs of the GPU-trained models. These weights are **not** the
  product's: the product keeps the CPU-trained ensemble in `models/`, whose cards and results are the main tables.
- `verifier.json`: the verifier fitted in this run, for the GPU-trained ResNet-18 ensemble. It is not used by the
  product.

Write-up: `research/benchmark_report.md`, Experiment 7; `docs/DECISIONS.md` D18.
