# RoboDojo

Dual ARX X5 tabletop from [RoboDojo](https://github.com/robodojo-benchmark/RoboDojo) on NVIDIA Isaac Sim 5.1 / Isaac Lab,
currently the `insert_tubes` task. The public API is the one documented in the
[API reference](api-reference.md); the extensions under `robodojo.*` return task and controller
metadata.

## Setup

RoboDojo is installed beside this checkout (upstream, unmodified) in its own conda environment,
with this checkout installed into it editable. On the reference host:

```bash
source ~/projects/aspire-robodojo/env.sh    # activates conda env RoboDojo, sets ROBODOJO_ROOT, cds here
```

`ROBODOJO_ROOT` points at the RoboDojo checkout (default: `../RoboDojo`). Only the
`insert_tubes` assets are downloaded. SAM3 must answer on port 8114; it is the only perception
service on this host. Contact-GraspNet (8115) is not running, and motion planning is cuRobo
in-process, so the PyRoKi and cuRobo services are not used.

**Run one simulator at a time.** On a 24 GB GPU with SAM3 resident, two Isaac processes running
real programs ran cuRobo out of CUDA memory. `cap-harness run-batch --benchmark robodojo` starts
one long-lived worker per seed folder (`seed // 100`) that launches Isaac once and resets the
environment to each seed's layout, as RoboDojo's own evaluation loop does; `--workers` above 1 is
reduced to 1. This saves Isaac start-up, scene loading and cuRobo warm-up (about 40-60 s per seed
after the first) with outcomes inside the run-to-run spread of fresh processes. A seed whose worker
died is re-run in a fresh process; `CAP_HARNESS_ROBODOJO_BATCH=fresh` runs every seed that way.
For `run_validation.py`, `--workers 2` (or more) routes the sweep through `run-batch` and so
through the long-lived worker; `--workers 1` starts a fresh `cap-harness run` per seed.

On a node with several GPUs, set `CAP_HARNESS_ROBODOJO_GPUS` to the cards to use (for example
`0,1`): `run-batch` then runs one long-lived worker per listed GPU, each seeing only its own card,
and `--workers` is capped at the number listed. SAM3 can share GPU 0 with one simulator (about
18.6 GB together); never put two simulators on one 24 GB card.

## Semantics

Arms are `primary` (left, base at world `(-0.3, -0.45, 0.765)`) and `secondary` (right, base at
`(0.3, -0.45, 0.765)`); `left` and `right` are accepted as aliases. Each has six joints and a
normalized gripper (0 = closed, 1 = open). The public frame is `world`: RoboDojo's per-environment
frame, z up, table top at z = 0.765 m.

The end-effector pose is **link6**, the wrist flange, not the fingertip: the approach axis is link6
+x, the fingers open and close along link6 y, the grasp centre is about 0.145 m along +x from link6
and the fingertips about 0.158 m. Joint limits are those of the real X5 (j1 [-3.14, 2.618],
j2 [-0.05, 3.5], j3 [-0.1, 3.2], j4 [-1.6, 1.55], j5 [-1.57, 1.57], j6 [-2.0, 2.0]); IK and
planning use them.

A `RobotAction` advances one 25 Hz RoboDojo policy step (10 physics substeps). The gripper moves at
most 20% of its stroke per step. A motion that does not reach its last waypoint within 0.01 rad
settles for up to 25 extra steps, then reports a timeout. Planned trajectories keep each arm's
commanded gripper value unless one is passed. cuRobo plans against the robot and a table slab only:
objects, the rack, the camera stand and the other arm are not obstacles, and trajectories report
`collision_aware=False`. `go_home()` interpolates both arms back to their post-reset joints.

Cameras are `head` (default), `left_wrist` and `right_wrist`, RGB-D at 640x480, with intrinsics and
extrinsics. The episode limit is RoboDojo's own: **500 steps** (`step_limit` in
`robodojo.get_controller_metadata()`); a larger `--max-steps` does not extend it. `task_success` is
RoboDojo's success check. The generated program never sees native simulator state, object poses or
the reward.

Seeds: ASPIRE seed `s` is RoboDojo evaluation seed `s // 100` and layout `s % 100`. Each evaluation
seed has 55 pre-generated `insert_tubes` layouts (0-54), and all of them are distinct scenes. For
the iterative-debugging skill, initialize the campaign with

```bash
--dev-seeds $(seq 101 125) --unseen-seeds $(seq 126 130) --heldout-count 50
```

so held-out seeds 1-50, development 101-125 and unseen-check 126-130 never share a layout. Pass
`--init-mode saved`.

## Validation

```bash
python -m pytest tests/test_robodojo_registry.py tests/test_robodojo_adapter.py tests/test_robodojo_batch.py
python scripts/robodojo_adapter_check.py --seed 0 --out outputs/check
```

The unit tests use a fake RoboDojo environment. The adapter check starts Isaac, resets a layout,
compares the camera calibration with RoboDojo's, checks IK against forward kinematics, executes a
planned motion, the grippers and `go_home()`, and writes keyframes.

## Recorded run

```bash
cap-harness run \
  --benchmark robodojo \
  --suite insert_tubes \
  --task-id 0 --seed 101 \
  --program examples/robodojo/insert_tubes_motion_smoke.py \
  --output-root outputs/runs
```

Isaac often ends the process while closing, so the final `run:` line may be missing; find the run
under the output root and read its `outcome.json`. An episode takes about 1.5-2 minutes, most of it
Isaac start-up.
