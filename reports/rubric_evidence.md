# Track 1 reference-rubric evidence map

This maps completed work to the reference requirements. It is evidence for the
instructor's assessment, not a declaration that points have been awarded.

| Reference item | Local evidence | Status |
|---|---|---|
| Three Gym environments, 3 points | `eai/env.py`; `artifacts/contract_checks.json`; exact scene/reset/predicate specification in `reports/scene_spec.md` | Lift, Stack, Sort implemented in true rigid-body physics; repeatable reset, step, success and seeded evaluation checked |
| Collection >50% per task, 3 points | `artifacts/collection/{lift,stack,sort}/`; all NPZ/video attempts and episode records | Each task 20/20 on seeds 100-119; includes every attempt, no post-selection |
| Deployable-input simulation policy >50% per task, 3 points | `eai/policy.py`, `configs/policy_frozen.json`, `artifacts/eval_rgb/` | Each task 30/30 on independent seeds 1000-1029; only RGB, prompt and measured joint positions; Wilson 95% 88.6-100% |
| Real-robot policy >30% per task, 3 points | Adapter, real-data checkpoints, offline checks, calibration template, onsite guide | **Not completed: 0 real trials.** No robot success rate or points claimed |
| Related literature, up to 2 points | `reports/related_work.md`, ten primary papers and project-specific synthesis | Written; quality/grade is the instructor's judgement |
| Custom task/method, up to 6 points | Ordered obstacle Sort; paired raw data/videos in three custom experiment folders; metrics/report | RGB-size method 20/20, fixed low 6/20, fixed high 19/20; geometric extension, instruction-order groups, height error, efficiency and failure analysis provided; grade is not asserted |
| Optional real custom deployment | No real custom trial | Not attempted or claimed |

The nominal scene has deliberately documented limitations: simplified camera and
collision models, disabled robot self-collision, small yaw ranges, fixed lighting,
and color-specific subregions inside the shared Sort start region. Simulation
results apply to those stated conditions. They are not hardware or broad
generalization claims.

All 213 formal/stress videos have a decoded first frame and checked frame counts
against their saved action arrays. Both arms have nonzero motion in every dual
episode. Every recorded core-module SHA-256 matches the delivered source. The six
original `doc/` files and file set match the initial SHA-256 manifest.

The real-data CNN checkpoints are separate deployment candidates. Their validation
errors and shuffled-RGB ablation are not used as simulation or robot success rates.
Live joint units, calibration, camera mapping and the dual-state interface need
actual course-host verification during the scheduled test.
