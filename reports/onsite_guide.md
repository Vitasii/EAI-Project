# Course robot deployment candidate and 30-minute test plan

## Audited executable entry

Use `eai.host_adapter.DeploymentPolicy` for new inference integration, or
`eai.trials.RecordedCoursePolicy` to record course-host calls. The original
`eai.deploy.CoursePolicy` remains with the evaluated source. The new entry resolves
model/config paths from the extracted project, implements `auto`/`arm`/`split`
state layouts, and maps canonical RGB view names through `camera_map`. Required
cameras cannot map to the same key. Both function aliases return joint targets.
If host prompts do not contain the supported English task keywords, explicitly
set `task_override` for that task. The original prompt is still recorded. This
is task routing, not a claim of general language understanding.

`configs/onsite_deployment.json` remains an unverified candidate configuration.
Fill `joint_convention_template.json` only from measured host values: host names,
a dataset-from-host index permutation, scales/offsets and absolute host limits.
The equation is `dataset[i] = host[index[i]] * scale[i] + offset[i]`. Outputs use
its inverse, then absolute clipping and per-tick guards in **host units**.
Dataset joint names must match the checkpoint. A non-affine actual convention
needs a verified external transform; no units are guessed from numerical ranges.
Unverified templates and synthetic arithmetic-test maps are rejected for real
integration.
After actual verification, set `joint_convention_file` to the filled file,
`units` to its exact `host_units`, `camera_map` and `state_layout` to the observed
host keys/layout, and both verification flags to true. Set `host_hz` and the
host-unit `max_delta_per_tick` from actual controller limits. Locally these flags
remain false. Even an identity unit map must be verified rather than inferred.

After filling actual robot, calibration, camera and operator facts in a copy of
`hardware_context_template.json`, the recording workflow is:

```powershell
python scripts/onsite_eval.py create --directory artifacts/onsite/run01 --mode real --config configs/onsite_deployment.json --hardware-context configs/hardware_context_actual.json
python scripts/onsite_eval.py begin --directory artifacts/onsite/run01 --task lift --reset-description "Actual reset description"
```

The unfilled template is rejected. In the course host, use its existing driver:

```python
import json
from eai.host_adapter import DeploymentConfig, project_path
from eai.trials import TrialSession, RecordedCoursePolicy
config = DeploymentConfig(**json.loads(project_path('configs/onsite_deployment.json').read_text()))
session = TrialSession('/absolute/path/to/artifacts/onsite/run01')
policy = RecordedCoursePolicy(config, session, 'TRIAL_ID_PRINTED_BY_BEGIN')
policy.reset()
# The host calls get_action(real_observation) or get_actions(...)
# and executes returned target joints with its actual driver.
```

Calls record prompt, state, target chunk, model/config identity, latency and sparse
full-RGB snapshots. A returned chunk is not an execution acknowledgement. After
observing the trial, finish with actual video/host-log evidence:

```powershell
python scripts/onsite_eval.py finish --directory artifacts/onsite/run01 --trial-id TRIAL_ID --result success --evidence ACTUAL_VIDEO.mp4 --notes "Observed criterion and intervention details" --confirm-on-robot
python scripts/onsite_eval.py summary --directories artifacts/onsite/run01 --output artifacts/onsite/run01/summary.json
```

Use `failure`, `timeout` or `aborted` where appropriate. Finished results cannot
be overwritten. Evidence is copied and hashed. All finished attempts, including
timeouts and aborted/intervened trials, enter the denominator; pending trials are
separate. Rates are grouped by task, mode, checkpoint and config. Real outcomes
are operator/host-attested, not independently verified by this logger.
Offline sessions explicitly use `--mode offline` and never enter real rates.
The portable `scripts/check_offline_deployment.py` uses actual held-out 480x640
RGB/state frames and synthetic recorder outcome labels. It leaves real trials at
zero. Actual course drivers, calibration, camera mapping and robot observations
remain external requirements.

No SO-101 has been connected, calibrated, commanded or evaluated by this project.
The local serial inventory contained Bluetooth COM3/COM4 only. Do not infer robot
presence from a COM port. The three real-robot grading points remain unverified.

## Interface prepared

`eai.deploy.CoursePolicy` has both `get_action(obs)` and `get_actions(obs)`, plus
`reset()`. The default real-data backend outputs `(16,6)` for Lift/Stack or
`(16,12)` for Sort. Dual order is `[left,right]`, matching official data feature
names. RGB inputs are front/wrist (single) or front/left_wrist/right_wrist (dual).
They must be uint8 RGB, not OpenCV BGR. Native 480x640 images are resized inside
the learned model. Inputs may be supplied as `state.arm`, or explicit
`state.left_arm`/`state.right_arm`. Dual `arm` with six values is rejected rather
than padded or silently repeated. Both aliases run the same model.

The actual dataset has 12-D dual state, resolving the data specification. It
does not resolve the course host's live interface. The PDF says `get_actions`;
the dummy code calls `get_action`. The adapter supports both. The dummy script
generates random observations/rewards and is not a robot driver or valid task
evaluation. Its random termination must never be reported as robot success.

Native action/state values in the demonstrations range roughly around -100 to
100, with a different gripper range. The metadata does not declare physical
units or calibration. Do not call them radians or assume they are degrees.
LeRobot normalization versions and hardware calibration can differ. The model
outputs dataset-native coordinates. The geometric simulation policy outputs
URDF radians and needs a separately verified host conversion to run on hardware.

`configs/deployment.json` chooses real BC, 30 Hz host rate, horizon 16, a two-unit
per-tick change guard and `calibration_verified=false`. Frequency and this native
coordinate limit are configurable assumptions, not official final specifications.
The model predicts eight targets at 10 Hz; the adapter interpolates to the host
rate. Its output guard is checked offline. A motor driver and robot-specific
absolute limits are deliberately not supplied without actual hardware evidence.

## Before the scheduled session

Prepare the course host environment and copy `eai/`, `configs/`, the three
`artifacts/real_bc/*/best.pt` files and the dataset metadata. Run:

```powershell
.simvenv/Scripts/python.exe scripts/check_offline_deployment.py
```

This only checks shape, finite outputs, alias compatibility, step bounds and CPU
latency on held-out real frames. It sends nothing. It is not a physical rollout.
The checkpoints are ordinary small CNN action-chunk BC, not ACT, Diffusion Policy
or a pretrained generalist model. The task prompt selects the appropriate policy;
it is not open-ended language understanding.

Bring a human-readable mapping of the six joint names and twelve dual names;
verify actual camera identity and color order; record the exact course software
version, controller frequency, joint/state normalization, gripper convention,
calibration JSON and per-joint absolute limits. Supplied JSON files are examples,
not calibration for the actual robot. Do not overwrite course calibration files.
Check the host's emergency stop and work area with its operator before motion.

## One-session time budget

| Minutes | Action and evidence |
|---|---|
| 0-5 | Inspect live observations and identify all cameras/joints; confirm units, limits and naming with the course host configuration. Keep the robot idle. |
| 5-8 | Under operator control, test a small, bounded joint target and gripper opening, confirm direction/order. Save the actual mapping and frequency. |
| 8-14 | Lift: up to 10 independent resets/trials, starting with a conservative single-step chunk. Record videos and every attempt. |
| 14-21 | Stack: up to 10 trials under the same reset/success definition. Record failures and any interventions. |
| 21-28 | Sort: up to 10 trials, checking dual ordering before execution. Use both followers. |
| 28-30 | Export raw logs/videos and backups; summarize completed denominators and any aborted trials. |

The exact number of trials depends on safe reset time. Never fabricate a ten-trial
denominator if fewer were run. If mapping/debugging consumes the slot, report
that outcome. Do not sacrifice a baseline run to an unapproved custom task.
Custom-task real deployment is optional and requires the course's approval and
actual scene assets. No custom real-world test is currently claimed.

## Trial record and decisions

The legacy `artifacts/real_robot_trials.csv` header is an optional manual export;
the append-only JSONL recorder above is the primary entry. Equivalent fields are: timestamp, task, trial_id,
seed/reset description, policy checkpoint SHA-256, config SHA-256, camera mapping,
calibration identifier, controller Hz, success, timeout, intervention, failure
category, video path. `success` stays blank until observed on the robot. Count
intervened/aborted attempts separately and explain exclusion rules before testing.

For each task report successes/attempts with a confidence interval. The reference
rubric awards half credit at 10-30% and full credit above 30%; 3/10 is 30%, so it
does not establish the strict >30% tier. A small sample gives wide uncertainty.
No offline MAE, successful checkpoint load, random dummy reward, or simulation
rollout is a substitute for these actual trials.

## Deadline plan (Beijing time)

- Nov 28-Dec 1: finish seeded simulation evidence, checkpoint checks, literature
  synthesis and truthful midterm draft; team fills title/member details.
- Dec 2: team verifies the 1-2 page report and uploads by 23:59. The platform's
  team/per-person upload ambiguity remains for the team to resolve.
- Dec 3-7: compare stronger real-data policies if useful; improve robustness to
  lighting, calibration error and occlusion; preserve held-out episode splits.
- Dec 8-14: freeze the deployment candidate; rehearse offline integration and the
  scheduled Week 14 course slot once its actual date is announced.
- Dec 15-22: integrate honest robot outcomes, confidence intervals and failures;
  run focused improvements only where evidence justifies them.
- Dec 23-29: prepare the Dec 30 presentation and demonstration videos.
- Dec 31-Jan 5: finish final report, reproducibility audit and submission ZIP.
  Final report due Jan 6, 2027; exact cutoff time is not stated in the materials.
