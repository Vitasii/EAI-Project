# EAI 2026: physical SO-101 benchmarks

## Public repository and complete evidence

The public repository contains source, configurations, prepared robot assets,
three BC checkpoints, native RGB offline fixtures, reports and audit records.
The full frozen review snapshot, including episode trajectories and videos, is
available as `eai_track1_review.zip` in the
[v0.2.0 GitHub Release](https://github.com/Vitasii/EAI-Project/releases/tag/v0.2.0).
Its SHA-256 is
`209d11d1a6ed3c04fb7d51d5f9e6e393f7f14da46e468f27e09c77f4bb728dd9`.
Extract that ZIP into a separate directory for complete recorded-evidence audits;
bulk rollout NPZ/video files and raw downloaded demonstrations are omitted from
Git history. The ZIP is the audited snapshot before this publication note.
Raw official demonstration data can be obtained with the supplied downloader.

Completion-audited release 0.2.0 adds the verified host adapter and an executable
trial recorder. See `reports/completion_audit.md`. The original evaluated source
and initial ZIP are preserved; stricter Sort arm-use validation replays saved
actions rather than inventing new policy trials.

Implemented in the original project directory. The entire `doc/` directory is
read-only. Official files are extracted to `assets/official/`; converted working
meshes live in `assets/so101/`. No physical robot has been tested or commanded.

Frozen-seed measurements: expert collection **20/20 per task**; independent RGB
simulation evaluation **30/30 per task**. Custom ordered obstacle sorting is
20/20 versus 6/20 (fixed low) and 19/20 (fixed high). These apply to the documented
simulation/reset conditions. See `artifacts/RESULTS.md` and
`reports/rubric_evidence.md`; real-robot trials remain zero.

## Run on this machine

The working interpreter is `.simvenv/Scripts/python.exe`. It uses Python 3.11,
conda-forge Bullet 3.25, Gymnasium 1.2.3 and an existing PyTorch 2.5.1 CUDA runtime.
All simulation is PyBullet DIRECT with CPU rendering; it opens no desktop window.

```powershell
.simvenv/Scripts/python.exe -m eai.evaluate --policy rgb --seed 1000 --episodes 30 --config configs/policy_frozen.json --output artifacts/reproduction_rgb --videos --save-data
.simvenv/Scripts/python.exe -m eai.evaluate --policy expert --seed 100 --episodes 20 --config configs/policy_frozen.json --output artifacts/reproduction_collection --videos --save-data
.simvenv/Scripts/python.exe scripts/verify_contracts.py
.simvenv/Scripts/python.exe scripts/check_offline_deployment.py
```

Output directories must be new. Every attempted episode is counted, including
timeouts and detection failures. `summary.json` includes Wilson 95% intervals;
`episodes.jsonl` contains per-seed outcomes. See `artifacts/RESULTS.md` for the
completed measurements (generated after the runs finish).

## Fresh setup

On Windows, use `conda env create -f environment-windows.yml`, activate the env,
and run `python scripts/prepare_assets.py`. The Windows PyPI PyBullet source
distribution needs a C++ compiler; the pinned conda recipe avoids that build.
Alternatively, create a Python 3.11 `.simvenv`, install `.[train,dev,report]`, then
run `scripts/install_bullet_windows.py` with that environment. This local binary
installer downloads hash-checked conda packages into `.simvenv` only and requires
the Microsoft Visual C++ runtime. It does not alter a global Python installation.

On Linux, use Python 3.11, `pip install -e '.[train,dev,report]'`, and run
`python scripts/prepare_assets.py`. Linux installation is provided but has not
been executed on this Windows host. Bullet builds can differ numerically; report
fresh results rather than assuming bit-for-bit transfer across engines.

The project ships prepared meshes, so conversion is only necessary when rebuilding
assets. Originals, inertial parameters, joint origins and joint limits are retained;
visual meshes are decimated and the fixed/moving jaw collisions are VHACD convex
compounds. Preparation logs are in `work/prepare_assets.log`.

## Environments and policy boundary

```python
import gymnasium as gym
import eai.env
env = gym.make("SO101-Stack-v0")
obs, info = env.reset(seed=1000)
from eai.policy import RGBPolicy
policy = RGBPolicy()
actions = policy.get_action(obs)
obs, reward, terminated, truncated, info = env.step(actions[0])
env.close()
```

IDs: `SO101-Lift-v0`, `SO101-Stack-v0`, `SO101-Sort-v0`,
`SO101-OrderedSort-v0`. Actions are six URDF joint-position targets in radians per
arm, twelve in `[left,right]` order for dual tasks. Public observations contain
`images`, `state.arm`, and `prompt` only. `info` is for evaluation and is excluded
from the RGB policy call. Privileged object state is a separate expert/evaluator
API. There are no grasp welds, attachment constraints or object teleportation
during an episode. Contacts and friction carry the cubes.

The deployable simulation baseline is classical, calibrated RGB geometry plus
URDF IK and a joint-target sequence. It is not a learned VLA. It observes the
initial RGB image and then executes its plan without visual re-localization.
The front camera is used; optional wrist RGB is supported by the environments.
See `reports/scene_spec.md` for coordinates, distributions and exact predicates.

## Official real demonstrations and checkpoints

```powershell
python scripts/download_official_data.py
python scripts/prepare_real_data.py
.simvenv/Scripts/python.exe scripts/train_real_bc.py --steps 1800
.simvenv/Scripts/python.exe scripts/check_offline_deployment.py
```

The trainer refuses to overwrite existing `best.pt` files. Move the output folder
or choose a clean project copy before intentionally retraining. The original run
used 1,200 updates for Lift and 1,800 each for Stack/Sort, batch 64, seed 2026.
The data archive is 870,304,280 bytes, 250 episodes in LeRobot v3 format. RGB
videos were decoded and checked; splits are 80/20 by episode. The cached 10 Hz
samples use 72x96 RGB and eight future targets, staying within the same episode.

`artifacts/real_bc/{lift,stack,sort}/best.pt` are small multiview CNN + spatial
softmax action-chunk BC candidates trained on the real demonstrations. They are
separate from the geometric simulation policy. Offline MAE is a prediction metric,
not a physical success rate. No simulation rollout of these real-data checkpoints
is claimed: their native coordinates are not interchangeable with URDF radians.

The current host entry is `eai.host_adapter.DeploymentPolicy`, or
`eai.trials.RecordedCoursePolicy` when collecting trial evidence. It resolves
models/configuration from the extracted project rather than the current directory,
implements configured camera aliases and `auto`/`arm`/`split` state layouts, and
supports an explicitly verified permutation plus per-joint scale/offset map.
`configs/onsite_deployment.json` remains unverified. No units are guessed.
`eai.deploy.CoursePolicy` is retained as the original evaluated-version adapter;
use the audited entry for new host integration. Both implement `get_action` and `get_actions`, validate
six/twelve joint states, resamples the learned 10 Hz chunk to configurable host
frequency, and bounds changes in native coordinates. It is an inference adapter,
not a device driver. `configs/deployment.json` deliberately records unverified
calibration. See `reports/onsite_guide.md` before any actual deployment.

## Custom task and analysis

`ordered_sort` adds two physical barriers (uniform height 7-13 cm), a randomized
red-first/green-first prompt, and sequential dual-arm placement. Both cubes must
be released in the correct zones in the requested order. The RGB-size method
estimates barrier height using a known 14 cm width and pinhole calibration, then
adds a 4.5 cm clearance margin. It is a conventional geometric engineering
extension; no new learning algorithm or general language understanding is claimed.

```powershell
.simvenv/Scripts/python.exe -m eai.evaluate --tasks ordered_sort --policy rgb --seed 2000 --episodes 20 --config configs/policy_frozen.json --output artifacts/reproduction_custom --videos --save-data
.simvenv/Scripts/python.exe -m eai.evaluate --tasks ordered_sort --policy rgb --seed 2000 --episodes 20 --config configs/custom_baseline.json --output artifacts/reproduction_custom_baseline --videos --save-data
```

The paired baseline has the same detector, IK, prompt parser, physics and seeds,
with a fixed 10.5 cm transport height. See `reports/related_work.md` for primary
sources, relevant alternatives and limits on the contribution.

## Artifacts, reporting and submission

- `artifacts/collection/`: expert collection attempts, trajectories and videos.
- `artifacts/eval_rgb/`: held-out RGB physical rollouts, trajectories and videos.
- `artifacts/custom_{baseline,method}/`: paired custom-task experiments.
- `artifacts/real_bc/`: trained models, episode splits and validation curves.
- `reports/`: scene specification, literature review, deployment guide, and a
  truthful course midterm draft. Team members must be filled by the team.
- `PROGRESS.md`: current status for read-only monitoring.
- `scripts/build_submission.py`: builds an offline course review ZIP after checks.

The simulation, trajectory and simulation-policy criteria can be evidenced
locally. The three real-robot points require actual on-site rollouts. Literature
and custom-task grades are decided by the instructor; the repository does not
declare these points awarded. Midterm submission and the final course upload are
left to the team. Nothing is sent to instructors or other people.
