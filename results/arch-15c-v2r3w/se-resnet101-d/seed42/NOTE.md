# SE-ResNet-101-D, seed 42 — metrics read from the training log

Training finished (100 epochs, 150.1 min) but the controller restarted the job before the final artefacts were downloaded, so there is no `results.csv`.
Benchmark line from `attempt-1-train.log`:

| val macro-F1 | test acc | test macro-F1 | test `default` acc | test `real_world` acc | params |
|---:|---:|---:|---:|---:|---:|
| 85.10 | 84.08 | 83.69 | 87.54 | 80.48 | 47.3M |

Not recomputed from a checkpoint; single seed.
