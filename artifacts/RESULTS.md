# Measured results

All rates below are actual physical simulation rollouts. No robot success is claimed.

| Task | Expert collection (20) | RGB held-out (30) | RGB Wilson 95% |
|---|---:|---:|---|
| Lift | 20/20 (100%) | 30/30 (100%) | 88.6%-100.0% |
| Stack | 20/20 (100%) | 30/30 (100%) | 88.6%-100.0% |
| Sort | 20/20 (100%) | 30/30 (100%) | 88.6%-100.0% |

Development seeds 0-9. Collection seeds 100-119. Held-out RGB seeds 1000-1029. All attempts retained.

| Ordered obstacle sort | Successes / 20 | Mean episode seconds | Target joint path L1 (rad) |
|---|---:|---:|---:|
| Fixed 10.5 cm | 6/20 | 23.60 | 22.65 |
| Fixed safe 19 cm | 19/20 | 22.20 | 25.12 |
| RGB estimated clearance | 20/20 | 21.59 | 24.07 |

Barrier-height MAE 3.8 mm; maximum 10.5 mm. Paired seeds 2000-2019. Geometric size prior and known camera calibration are required.

| Real-data BC validation only | Chunk MAE | Shuffled RGB MAE | Hold-current MAE |
|---|---:|---:|---:|
| Lift | 3.355 | 7.024 | 5.838 |
| Stack | 3.620 | 5.992 | 5.398 |
| Sort | 3.494 | 7.948 | 6.544 |

MAE uses native dataset coordinates, not physical degrees/radians or rollout success. Validation was used for checkpoint selection. These checkpoints have not been executed on a robot or mapped into the simulation coordinate convention.

The first three rubric rows have local evidence if their measured rates satisfy the thresholds. The real-robot row remains entirely pending. Literature/custom task grades are instructor judgements.

Failure videos and detailed metrics are indexed by `artifacts/video_index.json` and `artifacts/final_metrics.json`. See `reports/scene_spec.md` for assumptions and limits.
