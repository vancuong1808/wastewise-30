# SE-ResNeXt-50-D, seed 123 — metrics read from the training log

The Colab controller died while downloading the final artefacts, so this seed has no `results.csv`/predictions.
The metrics below are the benchmark line printed at the end of the training log (`attempt-0-train.log`), run time 99.5 min:

| val macro-F1 | test acc | test macro-F1 | test `default` acc | test `real_world` acc | params |
|---:|---:|---:|---:|---:|---:|
| 85.54 | 85.69 | 84.84 | 88.54 | 82.73 | 25.6M |

`history-*.csv` and `run-config.json` come from the periodic snapshot (`partial-a0.zip`). Not recomputed from a checkpoint.
