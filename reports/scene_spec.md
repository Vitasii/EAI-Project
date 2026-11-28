# Simulation specification

All lengths are metres, angles radians, world +z up. The table surface is z=0.
The base of each follower is fixed at `(0,+0.20,0)` (left) or `(0,-0.20,0)`
(right). Both official URDFs face +x. The scene contains both arms even in the
single-arm tasks; the unused left arm holds its reset pose. Only the required arm
targets appear in the action vector. No leader arms are simulated.

## Geometry and differences from the course scene

The table spans x=[-0.20,0.60], y=[-0.38,0.38]. Tape outlines the workspace at
x=0.158 and 0.342, y=-0.284,-0.101,+0.101,+0.284; tape width is 0.018 and it is
visual-only. The right target interior is approximately x=[0.167,0.333],
y=[-0.275,-0.110]; the left interior is its y reflection. Their goal centers are
`red=(0.250,-0.192)`, `green=(0.250,+0.192)`.

This is a similar scene, not an exact digital twin. The middle region is about
2.8 cm wider than the handout's 15.6 cm middle region. Front-camera height, field
of view, table extent and base placements are simplified. Blocks are solid color
instead of lettered. The handout explicitly permits reasonable scene differences
and non-photorealistic basic simulation. The 3 cm cubes and task logic are kept.

All cubes are dynamic rigid boxes of side 0.030 and mass 0.025 kg. Cube/robot
lateral friction=1.2; restitution=0. Cube spinning friction=0.002 and rolling
friction=0.0001. The table has Bullet's default friction. These are explicit
simulation assumptions, not measured course materials. Arm target motors use a
3 Nm force limit (URDF limit 10), the gripper 0.8 Nm. Physics is 240 Hz with 100
solver iterations; action rate is 20 Hz, 12 physics steps per action. Inter-arm,
object and table contacts are active. Robot self-collision is disabled by the
URDF loader default. No external forces or grasp attachments are applied.

The original jaw STL files are converted to OBJ without changing coordinates.
The ASCII fixed-jaw/camera-mount STL needs conversion for Bullet. VHACD yields
separate convex collisions for the fixed and moving jaws, preserving the gap.
Other mesh collisions use Bullet convex hulls. Visual meshes are simplified to
at most 1,200 faces per part; collision meshes are not visually decimated.

## Reset distributions

Independent uniforms below are multiplied by `randomization` (default 1). Cubes
start at center z=0.0155 and settle for 120 physics steps. Yaw is uniform
[-0.12,+0.12] radians; roll and pitch start at zero. The seed controls all draws.

| Task | Red center x,y | Green center x,y |
|---|---|---|
| Lift | x=0.226 +/- 0.015; y=-0.205 +/- 0.025 | absent |
| Stack | x=0.226 +/- 0.015; y=-0.235 +/- 0.010 | x=0.275 +/- 0.010; y=-0.150 +/- 0.012 |
| Sort | x=0.245 +/- 0.025; y=-0.036 +/- 0.012 | x=0.245 +/- 0.025; y=+0.036 +/- 0.012 |
| Ordered Sort | same shared initial region as Sort | same |

Stack uses separated subregions within the right start area to leave physical
space for the one-sided opening jaw. Sort colors occupy different subregions of
the common center region; color detection is still used but this is not a test
of arbitrary color-position permutations. There is no rejection sampling or
selection of favorable evaluation seeds. These limited distributions constrain
the interpretation of high success rates.

Reset installs object poses; after reset only joint target commands move the
robot and ordinary contacts move the cubes. `resetJointState` and object pose
reset calls occur only inside `reset`. Each episode starts a fresh world.

## Observations, actions and camera calibration

`reset(seed=...) -> (obs,info)` and `step(action) -> (obs,reward,terminated,truncated,info)`
follow Gymnasium. Actions are finite 6-D joint targets, or 12-D `[left,right]`,
ordered shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper.
Targets are clipped to official URDF limits. Malformed/nonfinite actions fail.
An action changes motor targets; it never resets joint or object states.

`obs` contains only RGB images, `state.arm` joint positions and a task prompt.
Default front RGB is 320x240; the front camera is at `(0.25,0,0.62)`, looking
straight down with image up along world +x and FOVy=62 degrees. It is an ideal
pinhole camera without the real camera's lens distortion. Image horizontal points
along world -y. TinyRenderer's vertical raster calibration uses principal row
`height/2-1`; the calibration was checked on development seeds 0-4.

Optional wrist RGB follows the official camera-link transform, 50 degree FOVy.
Render dimensions are configurable, including 640x480. `--wrists` includes both
wrist views for dual tasks, or `wrist` for single-arm tasks. All camera contract
checks use actual rendering. Formal geometric-policy runs use front RGB only.
Depth and segmentation are not exposed. The policy does not receive `info`,
seed, contacts, object positions, simulator handles, or success flags.

The RGB policy detects the brighter top face of each colored component and
projects its centroid through the calibrated pinhole camera onto z=0.030.
It uses known object size, robot geometry and calibration as fixed model priors.
It then solves URDF IK and executes a scripted joint path. It does not train on
evaluation seeds or re-localize during execution. There is no checkpoint for this
classical policy; `configs/policy_frozen.json` is its reproducible artifact.

## Success and termination

Every predicate must hold for 15 consecutive 20 Hz steps (0.75 s). Reward is 1
only on success, otherwise 0. Success terminates; otherwise timeout is 500 steps
(25 seconds). No dense reward is used to fabricate a success event.

- **Lift:** true lowest rotated-cube corner >=0.050 above the table. At least
  one prior simultaneous contact with fixed and moving jaw is required; current
  robot contact must remain. This is stricter than a center-height shortcut.
- **Stack:** red/green center distance in xy <0.006; vertical center separation
  within 0.004 of 0.030; real cube-cube contact; no current robot-red contact;
  both linear speeds <0.025 m/s and angular speeds <0.3 rad/s; red has previously
  had both jaw contacts. Stable release is required.
- **Sort:** both full rotated cube xy bounds fit inside their correct target
  rectangle (half extents 0.083,0.082 around each goal), center z is within 0.004
  of 0.015, linear speed <0.025 and angular speed <0.3, no robot contact, and a
  previous two-jaw grasp has been recorded for each cube. The audited predicate
  additionally requires both left and right arms to have made a two-jaw grasp;
  merely commanding joint motion on an unused arm is insufficient.
- **Ordered Sort:** Sort plus requested first-before-second placement, with
  irreversible failure of the order predicate if the second cube is stably
  released before the first. Prompt order is randomized at reset. Two physical
  barriers at y=+/-0.110 have width 0.140 (x), thickness 0.012, and common height
  uniform [0.070,0.130]. They force a higher transport path.

`ever_grasped` is derived from real contact normals/forces, not distance alone.
Evaluation logs may store privileged positions to audit the outcome; these are
separate from the policy input and are not used by the RGB planner.

## Seed protocol and records

Development: 0-9, including grasp/centroid/placement tuning. Final collection:
100-119 (20 attempts per task, all counted). Held-out RGB: 1000-1029 (30 per
task). Paired custom baseline/method: 2000-2019 (20 each). Frozen configs and
source SHA-256 hashes are saved with each run. Outcomes include Wilson 95%
binomial intervals; there is one evaluation run per frozen benchmark setup.

NPZ files store states/actions/object positions at 20 Hz and front RGB at 10 Hz
(sample indices 0,2,4,...), plus phase names. Object positions are audit labels.
Videos contain front and oblique views at 10 fps, with task/policy/seed/time.
They show real simulator rollouts, not reconstructed action predictions. All
attempts, successes and failures, are retained.

Completion audit: the original evaluated modules are preserved under
`artifacts/evaluated_source/eai/`. Sort's arm-history condition was strengthened
after the initial experiments. `artifacts/audit/dual_grasp_revalidation.json`
records deterministic physics replay of every affected dual-arm action stream,
physical trace differences and whether any outcome changed. This is a post-hoc
validation of the saved runs, not a second policy success-rate experiment.
