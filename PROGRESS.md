# Track 1 execution status

2026-11-28, Asia/Shanghai. Original checkout; no sub-agents or worktrees.

## Measured runs (only completed episodes counted)

| Run | Task | Successes / completed attempts |
|---|---|---:|
| collection | lift | 20 / 20 |
| collection | stack | 20 / 20 |
| collection | sort | 20 / 20 |
| eval_rgb | lift | 30 / 30 |
| eval_rgb | stack | 30 / 30 |
| eval_rgb | sort | 30 / 30 |
| custom_baseline | ordered_sort | 6 / 20 |
| custom_safe_baseline | ordered_sort | 19 / 20 |
| custom_method | ordered_sort | 20 / 20 |

Main benchmark targets: collection 20 episodes per task; held-out RGB 30 per task. Custom comparisons: 20 paired seeds each. All planned physical rollouts are complete.

- Three true-physics benchmarks and the ordered barrier task implemented. No object teleportation/attachment during rollout.
- Gymnasium, deterministic reset pixels, idle-negative success and policy-boundary checks passed.
- All 250 real demonstrations downloaded, checked and used for episode-disjoint training/validation. Three CNN chunk BC checkpoints saved.
- Real-data checkpoints passed offline shape/latency/guard checks; real-robot trials = 0.
- Real robot units/calibration and live interface must be verified at the actual course test. No physical score claimed.
- `doc/` is read-only; initial SHA-256 manifest in artifacts/doc_manifest_before.json. Final comparison will be recorded.
- Literature review, scene specification, onsite guide and report drafts are under reports/. Member identities remain explicit placeholders.
- Midterm due Dec 2 at 23:59 Beijing; presentation Dec 30; final report Jan 6, 2027. No course upload or external messages sent.

## Completion audit, release 0.2.0
- Sort now requires real two-jaw grasp history from both arms. All 111 affected dual-arm saved action streams were physics-replayed: identical object traces, termination steps and outcomes.
- Packaged native held-out RGB fixtures, audited DeploymentPolicy and append-only onsite recorder added. Interface/units arithmetic/negative cases pass. Actual real trials remain 0.
- Old ZIP cwd/cache failures reproduced. New extracted-package probes pass from a foreign cwd: clean core dependencies and an explicitly provided Torch runtime tested separately.
- See reports/completion_audit.md and artifacts/audit/portable_package.json. Remaining external needs: robot/course driver access, actual unit/calibration/camera verification, physical trials, team identities.
