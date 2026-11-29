"""Typed, frame-explicit adapter for RoboDojo's dual ARX X5 tasks (Isaac Lab).

Frame model: every public pose is in ``world``, RoboDojo's per-environment frame (env origin,
z up, table top at z = 0.765 m). End-effector poses are RoboDojo's ``ee_link`` poses, the same
values its ``*_ee_pose`` observations report and its IK consumes. Cameras use the OpenCV
convention (+Z forward, +Y down).

Actuation model: every control period is one RoboDojo ``take_action`` in joint mode, i.e. one
25 Hz policy action that RoboDojo interpolates over its 10 physics sub-steps (250 Hz). Using
``take_action`` keeps the official step counter, step limit and success/failure bookkeeping
in charge, so an episode ends here exactly when it would end in RoboDojo's own evaluation.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import contextlib
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import traceback
from types import MappingProxyType
from typing import Any

import numpy as np

from cap_harness.contracts import (
    ArmCommand,
    CameraObservation,
    ExecutionResult,
    Observation,
    PlanningScene,
    Pose,
    RobotAction,
    RobotPlanningContext,
    RobotState,
    StepResult,
    SynchronizedTrajectory,
    TaskContext,
    Trajectory,
)
from cap_harness.errors import ApiError, ErrorCode
from cap_harness.robodojo.registry import (
    ROBODOJO_ARMS,
    ROBODOJO_NATIVE_ARMS,
    ROBODOJO_NATIVE_CAMERAS,
    RoboDojoTaskMetadata,
    RoboDojoTaskRegistry,
    split_seed,
)

BASE_FRAME = "world"
EMBODIMENT = "robodojo"
DEFAULT_CONTROL_FREQUENCY_HZ = 25.0
TRAJECTORY_TOLERANCE_RAD = 0.01
TRAJECTORY_START_TOLERANCE_RAD = 0.02
TRAJECTORY_SETTLE_MAX_STEPS = 25
GRIPPER_MAX_STEPS = 10
"""RoboDojo moves a gripper at most 20 % of its stroke per action, so a full stroke takes five
actions; the rest absorbs contact settling."""
GRIPPER_MIN_STEPS = 3
GRIPPER_TOLERANCE = 0.02
GRIPPER_STALL_DELTA = 0.002
HOME_MAX_STEP_RAD = 0.05
HOME_SETTLE_MAX_STEPS = 25


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    return np.asarray(value)


def _normalize_quaternion(quaternion: np.ndarray) -> np.ndarray:
    quaternion = np.asarray(quaternion, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(quaternion))
    if not np.isfinite(norm) or norm <= 0.0:
        raise ValueError("degenerate quaternion")
    quaternion = quaternion / norm
    return quaternion if quaternion[0] >= 0.0 else -quaternion


def pose_from_xyz_wxyz(values: Any, frame: str = BASE_FRAME) -> Pose:
    array = np.asarray(_to_numpy(values), dtype=np.float64).reshape(7)
    return Pose(array[:3].copy(), _normalize_quaternion(array[3:]), frame)


def pose_to_xyz_wxyz(pose: Pose) -> list[float]:
    return [float(v) for v in pose.position] + [float(v) for v in pose.quaternion_wxyz]


PRIVATE_DIR_ENV_VAR = "CAP_HARNESS_PRIVATE_DIR"
"""Directory for evaluator-only episode records (official score, final object state)."""
PRIVATE_RECORD_SCHEMA_VERSION = 1


def _private_record_name(run_dir: str | Path | None, seed: int | None) -> str:
    """``<seed>__<run-dir name>__<hash of its absolute path>.json``: unique and traceable."""
    seed_part = "seed-unknown" if seed is None else f"{int(seed):04d}"
    if run_dir is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        return f"{seed_part}__no-run-dir__{stamp}-{os.getpid()}.json"
    path = Path(run_dir).resolve()
    digest = hashlib.sha256(str(path).encode()).hexdigest()[:10]
    return f"{seed_part}__{path.name}__{digest}.json"


def _private_error(root: Path, context: str) -> None:
    try:
        root.mkdir(parents=True, exist_ok=True)
        with (root / "_errors.log").open("a", encoding="utf-8") as stream:
            stream.write(f"--- {datetime.now(timezone.utc).isoformat()} {context}\n")
            stream.write(traceback.format_exc())
    except Exception:
        pass


def _quat_wxyz_to_matrix(quaternion: Any) -> np.ndarray:
    w, x, y, z = (float(v) for v in np.asarray(quaternion, dtype=np.float64).reshape(4))
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _angle_deg(first: np.ndarray, second: np.ndarray) -> float:
    first = first / np.linalg.norm(first)
    second = second / np.linalg.norm(second)
    return float(np.degrees(np.arccos(np.clip(np.dot(first, second), -1.0, 1.0))))


class RoboDojoAdapter:
    """Normalize RoboDojo's dual ARX X5 without exposing native state to generated code."""

    BASE_FRAME = BASE_FRAME
    ARMS = ROBODOJO_ARMS

    def __init__(
        self,
        *,
        registry: RoboDojoTaskRegistry | None = None,
        run_observer: Any | None = None,
        camera_width: int = 640,
        camera_height: int = 480,
        horizon: int | None = None,
        gpu_id: int | None = None,
        env_factory: Callable[[str, int], Any] | None = None,
    ) -> None:
        if horizon is not None and horizon <= 0:
            raise ValueError("horizon must be positive")
        # RoboDojo renders at its own camera resolution (640x480); the requested size is kept
        # only for the run manifest.
        self.camera_width = int(camera_width)
        self.camera_height = int(camera_height)
        self.registry = registry or RoboDojoTaskRegistry()
        self.horizon = None if horizon is None else int(horizon)
        self.control_frequency = DEFAULT_CONTROL_FREQUENCY_HZ
        self.control_period_s = 1.0 / self.control_frequency
        self.controller = "JOINT_POSITION"
        self.gripper_holds_intermediate = True
        self._gpu_id = gpu_id
        self._env_factory = env_factory
        self._run_observer = run_observer
        self._env: Any | None = None
        self._env_key: tuple[str, int] | None = None
        self._metadata: RoboDojoTaskMetadata | None = None
        self._task_context: TaskContext | None = None
        self._seed: int | None = None
        self._eval_seed: int | None = None
        self._layout_id: int | None = None
        self._q_target: dict[str, np.ndarray] = {}
        self._gripper_target: dict[str, float] = {}
        self._home: dict[str, np.ndarray] = {}
        self._elapsed_steps = 0
        self._obs_cache: tuple[int, Mapping[str, Any]] | None = None
        self._success_latched = False
        self._success_observed_step: int | None = None
        self._closed = False
        self._planner: Any | None = None

    # ------------------------------------------------------------------ identity and hooks
    @property
    def embodiment(self) -> str:
        return EMBODIMENT

    @property
    def arms(self) -> tuple[str, ...]:
        return self.ARMS

    @property
    def current_time_s(self) -> float:
        return self._elapsed_steps * self.control_period_s

    @property
    def metadata(self) -> RoboDojoTaskMetadata:
        if self._metadata is None:
            raise RuntimeError("reset() must be called before task metadata is available")
        return self._metadata

    @property
    def native_env(self) -> Any:
        """Runtime-only RoboDojo ``EvalEnv``; never registered with generated programs."""
        return self._require_env()

    @property
    def success_observed_step(self) -> int | None:
        return self._success_observed_step

    @property
    def episode_seed(self) -> int | None:
        return self._seed

    def resolve_arm(self, arm: str) -> str:
        if arm in self.ARMS:
            return arm
        if arm == "left":
            return "primary"
        if arm == "right":
            return "secondary"
        return arm

    def planner(self) -> Any:
        """In-process cuRobo planner bound to RoboDojo's own X5 planners."""
        if self._planner is None:
            from cap_harness.robodojo.planning import RoboDojoCuroboPlanner

            self._planner = RoboDojoCuroboPlanner(self)
        return self._planner

    def _require_env(self) -> Any:
        if self._env is None:
            raise RuntimeError("reset() must be called before using the RoboDojo adapter")
        return self._env

    # ------------------------------------------------------------------ native access
    def native_robot(self, arm: str) -> Any:
        arm = self.resolve_arm(arm)
        if arm not in self.ARMS:
            raise KeyError(arm)
        manager = self._require_env().robot_manager
        return manager.get_robot_by_arm_name(f"{ROBODOJO_NATIVE_ARMS[arm]}_arm")

    def _articulation(self, robot: Any) -> Any:
        manager = self._require_env().robot_manager
        return manager.robot_key[manager.robot_list.index(robot)]

    def _measured_joints(self, arm: str) -> np.ndarray:
        manager = self._require_env().robot_manager
        robot = self.native_robot(arm)
        return np.asarray(manager.get_joint(robot, env_idx_list=[0])[0], dtype=np.float64).copy()

    def _measured_gripper(self, arm: str) -> float:
        manager = self._require_env().robot_manager
        robot = self.native_robot(arm)
        native = float(np.asarray(manager.get_end_effector_real_val(robot, env_idx_list=[0])[0])[0])
        low, high = (float(v) for v in robot.gripper_scale)
        fraction = (native - low) / (high - low)
        if robot.gripper_move["sign"] != 1:
            fraction = 1.0 - fraction
        return float(np.clip(fraction, 0.0, 1.0))

    def _env_origin(self) -> np.ndarray:
        origins = self._require_env().robot_manager.scene.env_origins
        return _to_numpy(origins[0]).astype(np.float64).reshape(3)

    # ------------------------------------------------------------------ lifecycle
    def _ensure_environment(self, metadata: RoboDojoTaskMetadata, eval_seed: int) -> None:
        key = (metadata.task_name, eval_seed)
        if self._env is not None and self._env_key == key:
            return
        if self._env is not None:
            raise RuntimeError(
                "RoboDojo needs a fresh process per task and seed folder; "
                f"this adapter already holds {self._env_key}"
            )
        if self._env_factory is not None:
            env = self._env_factory(metadata.task_name, eval_seed)
        else:
            from cap_harness.robodojo.native import create_environment

            env = create_environment(metadata.task_name, eval_seed, gpu_id=self._gpu_id)
        self._env = env
        self._env_key = key
        interval = float(getattr(env.obs_manager, "collect_interval", 0.0) or 1.0)
        self.control_frequency = 1.0 / (float(env.dt) * interval)
        self.control_period_s = 1.0 / self.control_frequency
        self._planner = None

    def reset(
        self,
        task_ref: str | tuple[str, int] | RoboDojoTaskMetadata,
        seed: int,
    ) -> Observation:
        metadata = self.registry.resolve(task_ref)
        eval_seed, layout_id = split_seed(seed)
        if self._env_factory is None:
            ids = self.registry.layout_ids(metadata, eval_seed)
            if not ids:
                raise FileNotFoundError(
                    f"no {metadata.task_name} layouts for seed folder {eval_seed}; "
                    "download RoboDojo's Eval_Layout assets"
                )
            if layout_id not in ids:
                raise ValueError(
                    f"seed {seed} -> layout {layout_id} of folder {eval_seed} does not exist; "
                    f"available layouts: {ids[0]}..{ids[-1]}"
                )
        self._ensure_environment(metadata, eval_seed)
        env = self._require_env()
        self._closed = False
        self._metadata = metadata
        self._seed = seed
        self._eval_seed = eval_seed
        self._layout_id = layout_id
        self._success_latched = False
        self._success_observed_step = None
        self._obs_cache = None
        # RoboDojo's own step limit is the task's; a caller's horizon (for example a generic
        # --max-steps 1000 from a LIBERO-oriented script) may shorten it but never extend it.
        official = int(metadata.horizon)
        env.step_lim = official if self.horizon is None else min(self.horizon, official)
        np.random.seed(seed)
        from utils.cluttered_generator import UnStableError

        with contextlib.redirect_stdout(io.StringIO()):
            try:
                env.reset(seed=[layout_id])
            except UnStableError as exc:
                raise RuntimeError(
                    f"RoboDojo layout {layout_id} in seed folder {eval_seed} settled unstably; "
                    "RoboDojo's own evaluation skips such layouts"
                ) from exc
            # The same two calls RoboDojo's run_eval makes before handing control to a policy.
            env.run_reward()
            if hasattr(env, "get_score"):
                env.get_score()
        if bool(env.end_flag[0]):
            raise RuntimeError(f"RoboDojo marked layout {layout_id} invalid at reset")
        self._elapsed_steps = 0
        self._home = {arm: self._measured_joints(arm) for arm in self.ARMS}
        self._q_target = {arm: joints.copy() for arm, joints in self._home.items()}
        self._gripper_target = {arm: self._measured_gripper(arm) for arm in self.ARMS}
        language = metadata.language
        instructions = getattr(env.obs_manager, "instruction", None)
        if instructions:
            candidate = instructions[0]
            if isinstance(candidate, (list, tuple)) and candidate:
                candidate = candidate[0]
            if isinstance(candidate, str) and candidate.strip():
                language = candidate.strip()
        self._task_context = TaskContext(
            suite=metadata.suite_name,
            task_id=metadata.task_id,
            task_name=metadata.task_name,
            language=language,
            family=metadata.family,
            metadata={
                "task_ref": metadata.task_ref,
                "eval_seed": eval_seed,
                "layout_id": layout_id,
            },
        )
        observation = self.get_observation()
        if self._run_observer is not None:
            record = dict(metadata.to_manifest_record())
            record.update({"eval_seed": eval_seed, "layout_id": layout_id, "seed": seed})
            self._run_observer.on_reset(observation, record)
        return observation

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        env, self._env = self._env, None
        self._env_key = None
        self._planner = None
        if env is None:
            return
        if self._env_factory is None:
            from cap_harness.robodojo.native import persistent

            if persistent():
                # The worker's next seed resets this same environment (see native.persistent).
                return
        try:
            env.close()
        finally:
            if self._env_factory is None:
                from cap_harness.robodojo.native import close_app

                close_app()

    # ------------------------------------------------------------------ observations
    def get_task_context(self) -> TaskContext:
        if self._task_context is None:
            raise RuntimeError("reset() must be called before the task context is available")
        return self._task_context

    def get_robot_state(self) -> RobotState:
        env = self._require_env()
        manager = env.robot_manager
        positions: dict[str, np.ndarray] = {}
        velocities: dict[str, np.ndarray] = {}
        poses: dict[str, Pose] = {}
        grippers: dict[str, float] = {}
        names: dict[str, tuple[str, ...]] = {}
        for arm in self.ARMS:
            robot = self.native_robot(arm)
            positions[arm] = self._measured_joints(arm)
            joint_velocity = _to_numpy(self._articulation(robot).data.joint_vel[0])
            velocities[arm] = joint_velocity[list(robot.arm_joint_indices)].astype(np.float64)
            ee = manager.get_real_endpose(robot, env_idx_list=[0], is_relative=True)[0]
            poses[arm] = pose_from_xyz_wxyz(ee)
            grippers[arm] = self._measured_gripper(arm)
            names[arm] = tuple(str(name) for name in robot.arm_joints_name)
        return RobotState(
            joint_positions=positions,
            joint_velocities=velocities,
            end_effector_poses=poses,
            gripper_positions=grippers,
            base_frame=self.BASE_FRAME,
            joint_names=names,
            timestamp_s=self.current_time_s,
            embodiment=self.embodiment,
        )

    def _native_observation(self) -> Mapping[str, Any]:
        cached = self._obs_cache
        if cached is not None and cached[0] == self._elapsed_steps:
            return cached[1]
        manager = self._require_env().obs_manager
        manager.render_for_capture()
        data = manager.get_obs(env_idx_list=[0])[0]
        self._obs_cache = (self._elapsed_steps, data)
        return data

    def _camera_observation(self, name: str, vision: Mapping[str, Any]) -> CameraObservation:
        env = self._require_env()
        native = ROBODOJO_NATIVE_CAMERAS[name]
        frame = vision.get(native)
        if frame is None:
            raise RuntimeError(f"RoboDojo produced no frame for camera {native!r}")
        rgb = np.asarray(_to_numpy(frame["color"]))[..., :3]
        if rgb.dtype != np.uint8:
            rgb = np.clip(rgb, 0, 255).astype(np.uint8)
        if "depth" not in frame:
            raise RuntimeError(f"camera {native!r} has no depth annotator enabled")
        depth = np.asarray(_to_numpy(frame["depth"]), dtype=np.float64)
        if depth.ndim == 3:
            depth = depth[..., 0]
        depth = np.where(np.isfinite(depth) & (depth > 0.0), depth, 0.0)
        cameras = env.camera_manager
        index = list(cameras.camera_names[0]).index(native)
        intrinsics = np.asarray(cameras.get_camera_intrinsics(index, 0), dtype=np.float64)
        position, quaternion = cameras.cameras[0][index].get_world_pose(camera_axes="ros")
        position = _to_numpy(position).astype(np.float64).reshape(3) - self._env_origin()
        camera_pose = Pose(position, _normalize_quaternion(_to_numpy(quaternion)), self.BASE_FRAME)
        return CameraObservation(
            rgb=np.ascontiguousarray(rgb),
            depth_m=np.ascontiguousarray(depth),
            intrinsics=intrinsics,
            frame=f"camera/{name}",
            camera_pose=camera_pose,
            timestamp_s=self.current_time_s,
        )

    def get_observation(self) -> Observation:
        data = self._native_observation()
        vision = data.get("vision", {})
        cameras = {
            name: self._camera_observation(name, vision) for name in self.metadata.camera_names
        }
        return Observation(
            cameras=cameras,
            robot_state=self.get_robot_state(),
            task_context=self.get_task_context(),
            timestamp_s=self.current_time_s,
        )

    # ------------------------------------------------------------------ stepping
    def _native_action(self) -> dict[str, np.ndarray]:
        action: dict[str, np.ndarray] = {}
        for arm in self.ARMS:
            prefix = ROBODOJO_NATIVE_ARMS[arm]
            action[f"{prefix}_arm_joint_state"] = np.asarray(self._q_target[arm], dtype=np.float64)
            action[f"{prefix}_ee_joint_state"] = np.asarray(
                [float(self._gripper_target[arm])], dtype=np.float64
            )
        return action

    def _episode_flags(self) -> tuple[bool, bool, bool]:
        """``(success, terminated, truncated)`` from RoboDojo's own bookkeeping."""
        env = self._require_env()
        ended = bool(env.end_flag[0])
        success = ended and bool(env.success[0])
        truncated = ended and not success and int(env.take_action_cnt[0]) >= int(env.step_lim)
        terminated = success or (ended and not truncated)
        return success, terminated, truncated

    def native_step(self, action: RobotAction) -> StepResult:
        self._require_env()
        if action.embodiment != self.embodiment:
            raise ValueError(
                f"action embodiment {action.embodiment!r} does not match {self.embodiment!r}"
            )
        unknown = set(action.arms) - set(self.ARMS)
        if unknown:
            return StepResult(
                ok=False,
                error=ApiError(ErrorCode.NOT_FOUND, f"unknown RoboDojo arms: {sorted(unknown)}"),
            )
        _, already_terminated, already_truncated = self._episode_flags()
        if already_terminated or already_truncated:
            # RoboDojo ignores actions once an episode has ended; report that without a tick.
            return StepResult(
                ok=True,
                observation=self.get_observation(),
                terminated=already_terminated,
                truncated=already_truncated,
                reward=1.0 if self._success_latched else 0.0,
                diagnostics={"episode_already_ended": True},
            )
        if self._run_observer is not None:
            self._run_observer.before_step(action)
        previous_targets = (
            {a: q.copy() for a, q in self._q_target.items()},
            dict(self._gripper_target),
        )
        for arm, command in action.arms.items():
            self._q_target[arm] = np.asarray(command.target, dtype=np.float64).copy()
            if command.gripper_position is not None:
                self._gripper_target[arm] = float(command.gripper_position)
        env = self._require_env()
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                env.take_action(self._native_action())
            self._elapsed_steps += 1
            success, terminated, truncated = self._episode_flags()
            if success and not self._success_latched:
                self._success_latched = True
                self._success_observed_step = self._elapsed_steps
            result = StepResult(
                ok=True,
                observation=self.get_observation(),
                terminated=terminated,
                truncated=truncated,
                reward=1.0 if success else 0.0,
                diagnostics={"native_action_count": int(env.take_action_cnt[0])},
            )
        except Exception as exc:
            # The command never ran; keep the cached targets (and commanded_gripper) truthful.
            self._q_target, self._gripper_target = previous_targets
            result = StepResult(
                ok=False,
                error=ApiError(
                    ErrorCode.ADAPTER_FAILED,
                    f"RoboDojo native step failed: {exc}",
                    details={"exception_type": type(exc).__name__},
                ),
            )
        if self._run_observer is not None:
            self._run_observer.after_step(action, result)
        return result

    def step(self, action: RobotAction) -> StepResult:
        runtime = self.native_step(action)
        return StepResult(
            ok=runtime.ok,
            observation=runtime.observation,
            terminated=runtime.terminated,
            truncated=runtime.truncated,
            error=runtime.public_view().error,
            diagnostics={
                "control_period_s": self.control_period_s,
                "step_index": self._elapsed_steps,
            },
        )

    def commanded_gripper(self, arm: str) -> float | None:
        """Last commanded normalized jaw target for ``arm`` (None before reset)."""
        value = self._gripper_target.get(self.resolve_arm(arm))
        return None if value is None else float(value)

    def _hold_commands(self, arms: tuple[str, ...] | None = None) -> dict[str, ArmCommand]:
        return {
            arm: ArmCommand(
                "joint_position",
                self._q_target[arm].copy(),
                float(self._gripper_target[arm]),
                embodiment=self.embodiment,
            )
            for arm in (arms or self.ARMS)
        }

    def check_success(self) -> bool:
        if self._success_latched:
            return True
        if self._env is None:
            return False
        success, _, _ = self._episode_flags()
        return success

    def compute_reward(self) -> float | None:
        return 1.0 if self.check_success() else 0.0

    def native_score(self) -> float | None:
        """RoboDojo's process score (0-100) for this episode; runtime-only."""
        env = self._env
        if env is None or not hasattr(env, "get_score"):
            return None
        scores = env.reward_manager.get_score()
        return None if scores is None else float(scores[0])

    # ------------------------------------------------------------------ private evaluation record
    def write_private_record(
        self,
        *,
        run_dir: str | Path | None,
        program_ok: bool | None,
        task_success: bool | None,
        termination_reason: str | None,
    ) -> Path | None:
        """Write RoboDojo's score and final object state to ``$CAP_HARNESS_PRIVATE_DIR``.

        Off unless the variable is set. Runtime-only evaluator bookkeeping: nothing is printed,
        nothing is returned to generated programs, and nothing lands in the run directory. Never
        raises; failures go to ``_errors.log`` in the private directory.
        """
        directory = os.environ.get(PRIVATE_DIR_ENV_VAR, "").strip()
        if not directory:
            return None
        root = Path(directory)
        try:
            sink = io.StringIO()
            with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
                record = self._private_record(
                    run_dir=run_dir,
                    program_ok=program_ok,
                    task_success=task_success,
                    termination_reason=termination_reason,
                )
            root.mkdir(parents=True, exist_ok=True)
            path = root / _private_record_name(run_dir, self._seed)
            temporary = path.with_name(path.name + ".tmp")
            temporary.write_text(json.dumps(record, indent=2, sort_keys=True, default=str) + "\n")
            temporary.replace(path)
            return path
        except Exception:
            _private_error(root, f"run_dir={run_dir} seed={self._seed}")
            return None

    def _private_record(
        self,
        *,
        run_dir: str | Path | None,
        program_ok: bool | None,
        task_success: bool | None,
        termination_reason: str | None,
    ) -> dict[str, Any]:
        errors: list[str] = []

        def attempt(label: str, compute: Callable[[], Any]) -> Any:
            try:
                return compute()
            except Exception as exc:
                errors.append(f"{label}: {type(exc).__name__}: {exc}")
                return None

        resolved_dir = None if run_dir is None else str(Path(run_dir).resolve())
        record: dict[str, Any] = {
            "schema_version": PRIVATE_RECORD_SCHEMA_VERSION,
            "written_at": datetime.now(timezone.utc).isoformat(),
            "run_dir": resolved_dir,
            "run_id": None if run_dir is None else Path(run_dir).name,
            "task": None if self._metadata is None else self._metadata.task_name,
            "seed": self._seed,
            "eval_seed": self._eval_seed,
            "layout_id": self._layout_id,
            "program_ok": program_ok,
            "task_success": task_success,
            "termination_reason": termination_reason,
            "steps": self._elapsed_steps,
            "success_observed_step": self._success_observed_step,
        }
        env = self._env
        if env is None:
            errors.append("no live RoboDojo environment")
            record["errors"] = errors
            return record
        native_success = attempt("native_success", self.check_success)
        record["native"] = attempt(
            "native_flags",
            lambda: {
                "success": bool(native_success),
                "end_flag": bool(env.end_flag[0]),
                "success_flag": bool(env.success[0]),
                "take_action_cnt": int(env.take_action_cnt[0]),
                "step_lim": int(env.step_lim),
            },
        )
        process_score = attempt("process_score", self.native_score)
        record["process_score"] = process_score
        # RoboDojo's run_eval: a successful episode scores 1.0 (100), otherwise the process
        # score / 100. Recorded here on the 0-100 scale.
        record["score"] = (
            100.0 if native_success else (None if process_score is None else float(process_score))
        )
        reward_manager = getattr(env, "reward_manager", None)

        def check(entry: Any) -> bool:
            return bool(reward_manager.check_once(entry, 0))

        record["tubes"] = attempt("tubes", lambda: self._private_object_states(env, check))
        record["grippers"] = attempt(
            "grippers",
            lambda: {
                arm: {
                    "measured_open_fraction": self._measured_gripper(arm),
                    "commanded_open_fraction": self.commanded_gripper(arm),
                }
                for arm in self.ARMS
            },
        )
        record["arms"] = attempt("arms", lambda: self._private_arm_states(env))
        checks: dict[str, Any] = {}
        if reward_manager is not None:
            checks["all_gripper_open_0.8"] = attempt(
                "all_gripper_open",
                lambda: check(reward_manager.is_all_gripper_open(open_threshold=0.8)),
            )
            checks["all_robot_back_to_origin"] = attempt(
                "back_to_origin", lambda: check(reward_manager.all_robot_back_to_origin())
            )
        record["checks"] = checks
        tubes = record["tubes"] or []
        record["tubes_inserted"] = sum(1 for tube in tubes if tube.get("inserted"))
        record["errors"] = errors
        return record

    def _private_object_states(
        self, env: Any, check: Callable[[Any], bool]
    ) -> list[dict[str, Any]]:
        """Per-item final state, using the task's own per-item score checks."""
        options = getattr(env, "_single_item_score_options", None)
        if not callable(options):
            return []
        parser = env.reward_manager.func_parser
        layout = parser.layout_manager
        helpers = sys.modules.get(type(parser).__module__)
        quat_to_mat = getattr(helpers, "quat_to_mat", None) or _quat_wxyz_to_matrix
        calc_polygon = getattr(helpers, "calc_polygon", None)

        def pose(label: str) -> tuple[np.ndarray, np.ndarray] | None:
            name = layout.get_instance_name(label=label, env_idx=0)
            if name is None:
                return None
            position, rotation = layout.get_instance_pose(inst_name=name, env_idx=0)
            return (
                np.asarray(_to_numpy(position), dtype=np.float64).reshape(-1)[:3],
                np.asarray(_to_numpy(rotation), dtype=np.float64).reshape(-1)[:4],
            )

        def z_range(label: str, pose_value: tuple[np.ndarray, np.ndarray]) -> tuple[float, float]:
            name = layout.get_instance_name(label=label, env_idx=0)
            bbox = layout.get_instance_bbox_vertices(inst_name=name, env_idx=0)
            if bbox is None or calc_polygon is None:
                raise ValueError(f"no bbox for {label!r}")
            _, low, high = calc_polygon(
                origin_pose=np.concatenate(pose_value),
                origin_bbox_points=np.asarray(bbox, dtype=float).reshape(-1, 3),
            )
            return float(low), float(high)

        states: list[dict[str, Any]] = []
        for index, group in enumerate(options()):
            state: dict[str, Any] = {"index": index, "checks": {}, "errors": []}
            label = None
            for entry in group:
                name, arguments = entry[0], entry[1]
                label = label or arguments.get("label_A") or arguments.get("label")
                try:
                    state["checks"][name] = check(entry)
                except Exception as exc:
                    state["checks"][name] = None
                    state["errors"].append(f"{name}: {type(exc).__name__}: {exc}")
            state["label"] = label
            state["inserted"] = bool(state["checks"]) and all(
                value is True for value in state["checks"].values()
            )
            try:
                current = pose(label) if label else None
                if current is not None:
                    state["position"] = [float(v) for v in current[0]]
                    state["quaternion_wxyz"] = [float(v) for v in current[1]]
                    for entry in group:
                        name, arguments = entry[0], entry[1]
                        if name == "is_axis_up":
                            axis = np.asarray(arguments["axis"], dtype=np.float64)
                            world = np.asarray(quat_to_mat(current[1])) @ axis
                            state["tilt_deg"] = _angle_deg(world, np.array([0.0, 0.0, 1.0]))
                            state["tilt_threshold_deg"] = float(arguments["threshold"])
                        elif name == "is_A_depth_in_B":
                            container = arguments["label_B"]
                            container_pose = pose(container)
                            if container_pose is None:
                                continue
                            bottom, _ = z_range(label, current)
                            _, top = z_range(container, container_pose)
                            state["container_label"] = container
                            state["container_position"] = [float(v) for v in container_pose[0]]
                            state["bottom_z"] = bottom
                            state["container_top_z"] = top
                            # How far the item's bottom sits below the container's top.
                            state["insertion_depth_m"] = top - bottom
                            state["required_depth_m"] = float(arguments["z_threshold"])
            except Exception as exc:
                state["errors"].append(f"pose: {type(exc).__name__}: {exc}")
            states.append(state)
        return states

    def _private_arm_states(self, env: Any) -> dict[str, Any]:
        states: dict[str, Any] = {}
        parser = getattr(getattr(env, "reward_manager", None), "func_parser", None)
        origins = getattr(parser, "robot_origin_endpose", None)
        for arm in self.ARMS:
            state: dict[str, Any] = {}
            if arm in self._home:
                delta = self._measured_joints(arm) - self._home[arm]
                state["joint_max_abs_from_home_rad"] = float(np.max(np.abs(delta)))
            try:
                robot = self.native_robot(arm)
                origin = None if not origins else origins[0].get(robot.arm_name)
                if origin is not None:
                    current = np.asarray(
                        _to_numpy(env.robot_manager.get_real_endpose(robot)[0]), dtype=np.float64
                    )
                    origin = np.asarray(_to_numpy(origin), dtype=np.float64)
                    state["ee_distance_from_origin_m"] = float(
                        np.linalg.norm(current[:3] - origin[:3])
                    )
            except Exception as exc:
                state["error"] = f"{type(exc).__name__}: {exc}"
            states[arm] = state
        return states

    @staticmethod
    def _terminal_error(terminated: bool, truncated: bool) -> ApiError:
        if truncated:
            return ApiError(
                ErrorCode.TRUNCATED, "episode was truncated before the motion completed"
            )
        return ApiError(ErrorCode.TERMINATED, "episode terminated before the motion completed")

    # ------------------------------------------------------------------ trajectories
    def execute_trajectory(
        self, trajectory: Trajectory | SynchronizedTrajectory
    ) -> ExecutionResult:
        if not isinstance(trajectory, Trajectory | SynchronizedTrajectory):
            raise ValueError("trajectory must be a Trajectory or SynchronizedTrajectory")
        if trajectory.embodiment != self.embodiment:
            raise ValueError(
                f"trajectory embodiment {trajectory.embodiment!r} does not match {self.embodiment!r}"
            )
        if not np.isclose(trajectory.dt_s, self.control_period_s, atol=1e-9, rtol=0.0):
            raise ValueError(
                f"trajectory dt_s must equal the RoboDojo control period ({self.control_period_s} s)"
            )
        state = self.get_robot_state()
        if isinstance(trajectory, Trajectory):
            positions = {trajectory.arm: trajectory.joint_positions}
            names = {trajectory.arm: trajectory.joint_names}
            grippers = (
                None
                if trajectory.gripper_positions is None
                else {trajectory.arm: trajectory.gripper_positions}
            )
            count = len(trajectory.joint_positions)
        else:
            positions = dict(trajectory.joint_positions)
            names = dict(trajectory.joint_names)
            grippers = (
                None if trajectory.gripper_positions is None else dict(trajectory.gripper_positions)
            )
            count = trajectory.waypoint_count
        if not set(positions).issubset(self.ARMS):
            raise ValueError("trajectory contains an unavailable arm")
        stale = self._stale_trajectory_result(trajectory, state)
        if stale is not None:
            return stale
        for arm, trajectory_names in names.items():
            if tuple(trajectory_names) != tuple(state.joint_names[arm]):
                raise ValueError(f"trajectory joint_names do not match arm {arm!r}")

        final: Observation | None = None
        steps = 0
        start_tick = self._elapsed_steps

        def commands(waypoint: int) -> RobotAction:
            return RobotAction(
                {
                    arm: ArmCommand(
                        mode="joint_position",
                        target=values[waypoint],
                        gripper_position=(
                            None if grippers is None else float(grippers[arm][waypoint])
                        ),
                        embodiment=self.embodiment,
                    )
                    for arm, values in positions.items()
                }
            )

        def joint_errors(observation: Observation) -> dict[str, float]:
            return {
                arm: float(
                    np.max(np.abs(observation.robot_state.joint_positions[arm] - values[-1]))
                )
                for arm, values in positions.items()
            }

        def terminal(result: StepResult, errors: dict[str, float]) -> ExecutionResult:
            return ExecutionResult(
                ok=False,
                steps_executed=steps,
                final_observation=final,
                terminated=result.terminated,
                truncated=result.truncated,
                error=self._terminal_error(result.terminated, result.truncated),
                final_errors=errors,
                diagnostics={"joint_error_rad": errors},
            )

        for waypoint in range(count):
            result = self.step(commands(waypoint))
            if not result.ok or result.observation is None:
                return ExecutionResult(
                    ok=False, steps_executed=steps, final_observation=final, error=result.error
                )
            steps = self._elapsed_steps - start_tick
            final = result.observation
            if result.terminated or result.truncated:
                return terminal(result, joint_errors(final))
        assert final is not None
        errors = joint_errors(final)
        for _ in range(TRAJECTORY_SETTLE_MAX_STEPS):
            if max(errors.values()) <= TRAJECTORY_TOLERANCE_RAD:
                break
            result = self.step(commands(count - 1))
            if not result.ok or result.observation is None:
                return ExecutionResult(
                    ok=False, steps_executed=steps, final_observation=final, error=result.error
                )
            steps = self._elapsed_steps - start_tick
            final = result.observation
            errors = joint_errors(final)
            if result.terminated or result.truncated:
                return terminal(result, errors)
        if max(errors.values()) > TRAJECTORY_TOLERANCE_RAD:
            return ExecutionResult(
                ok=False,
                steps_executed=steps,
                final_observation=final,
                error=ApiError(
                    ErrorCode.TIMEOUT,
                    "final trajectory waypoint did not converge",
                    details={"joint_error_rad": errors},
                ),
                final_errors=errors,
            )
        return ExecutionResult(
            ok=True,
            steps_executed=steps,
            final_observation=final,
            final_errors=errors,
            diagnostics={"joint_error_rad": errors},
        )

    @staticmethod
    def _stale_trajectory_result(
        trajectory: Trajectory | SynchronizedTrajectory, state: RobotState
    ) -> ExecutionResult | None:
        expected = trajectory.expected_start
        arms = (
            (trajectory.arm,)
            if isinstance(trajectory, Trajectory)
            else tuple(trajectory.joint_positions)
        )
        joint_errors: dict[str, float] = {}
        for arm in arms:
            if arm not in expected.joint_positions or arm not in state.joint_positions:
                return ExecutionResult(
                    ok=False,
                    steps_executed=0,
                    error=ApiError(ErrorCode.STALE_PLAN, f"trajectory arm {arm!r} is stale"),
                )
            joint_errors[arm] = float(
                np.max(np.abs(expected.joint_positions[arm] - state.joint_positions[arm]))
            )
        if max(joint_errors.values()) <= TRAJECTORY_START_TOLERANCE_RAD:
            return None
        return ExecutionResult(
            ok=False,
            steps_executed=0,
            error=ApiError(
                ErrorCode.STALE_PLAN,
                "trajectory start no longer matches measured robot state",
                details={
                    "joint_error_rad": joint_errors,
                    "tolerance": TRAJECTORY_START_TOLERANCE_RAD,
                },
            ),
            final_errors=joint_errors,
        )

    # ------------------------------------------------------------------ grippers
    @staticmethod
    def _validate_gripper(value: object) -> float:
        numeric = float(value)  # type: ignore[arg-type]
        if not np.isfinite(numeric) or not 0.0 <= numeric <= 1.0:
            raise ValueError("gripper position must be finite and in [0, 1]")
        return numeric

    def set_grippers(self, positions: Mapping[str, float]) -> ExecutionResult:
        if not isinstance(positions, Mapping) or set(positions) != set(self.ARMS):
            return ExecutionResult(
                ok=False,
                steps_executed=0,
                error=ApiError(ErrorCode.INVALID_REQUEST, "positions must name every RoboDojo arm"),
            )
        normalized: dict[str, float] = {}
        for arm in self.ARMS:
            try:
                normalized[arm] = self._validate_gripper(positions[arm])
            except (TypeError, ValueError):
                return ExecutionResult(
                    ok=False,
                    steps_executed=0,
                    error=ApiError(
                        ErrorCode.INVALID_REQUEST,
                        f"gripper position for {arm!r} must be finite and in [0, 1]",
                    ),
                )
        start_tick = self._elapsed_steps
        result = self.step(
            RobotAction(
                {
                    arm: ArmCommand(
                        "joint_position",
                        self._q_target[arm].copy(),
                        normalized[arm],
                        embodiment=self.embodiment,
                    )
                    for arm in self.ARMS
                }
            )
        )
        terminal = result.terminated or result.truncated
        return ExecutionResult(
            ok=result.ok and not terminal,
            steps_executed=self._elapsed_steps - start_tick,
            final_observation=result.observation,
            terminated=result.terminated,
            truncated=result.truncated,
            error=result.error
            or (self._terminal_error(result.terminated, result.truncated) if terminal else None),
        )

    def set_gripper(self, position: float, *, arm: str = "primary") -> ExecutionResult:
        arm = self.resolve_arm(arm)
        if arm not in self.ARMS:
            return ExecutionResult(
                ok=False,
                steps_executed=0,
                error=ApiError(ErrorCode.NOT_FOUND, f"unknown arm {arm!r}"),
            )
        try:
            numeric = self._validate_gripper(position)
        except (TypeError, ValueError):
            return ExecutionResult(
                ok=False,
                steps_executed=0,
                error=ApiError(ErrorCode.INVALID_REQUEST, "gripper position must be in [0, 1]"),
            )
        result: StepResult | None = None
        final: Observation | None = None
        steps = 0
        start_tick = self._elapsed_steps
        previous = self._measured_gripper(arm)
        for _ in range(GRIPPER_MAX_STEPS):
            result = self.step(
                RobotAction(
                    {
                        arm: ArmCommand(
                            "joint_position",
                            self._q_target[arm].copy(),
                            numeric,
                            embodiment=self.embodiment,
                        )
                    }
                )
            )
            if not result.ok or result.observation is None:
                break
            steps = self._elapsed_steps - start_tick
            final = result.observation
            if result.terminated or result.truncated:
                break
            current = float(final.robot_state.gripper_positions[arm])
            if steps >= GRIPPER_MIN_STEPS and (
                abs(current - numeric) <= GRIPPER_TOLERANCE
                or abs(current - previous) <= GRIPPER_STALL_DELTA
            ):
                break
            previous = current
        assert result is not None
        terminal = result.terminated or result.truncated
        return ExecutionResult(
            ok=result.ok and not terminal,
            steps_executed=steps,
            final_observation=final,
            terminated=result.terminated,
            truncated=result.truncated,
            error=result.error
            or (self._terminal_error(result.terminated, result.truncated) if terminal else None),
        )

    def close_gripper(self, *, arm: str = "primary") -> ExecutionResult:
        return self.set_gripper(0.0, arm=arm)

    def go_home(self, *, arm: str = "primary") -> ExecutionResult:
        """Return both arms to their post-reset joints (RoboDojo's ``back to origin`` pose).

        Both arms are homed whatever ``arm`` says: RoboDojo's tasks check both arms together.
        Grippers keep their current command so a held object is not dropped on the way.
        """
        if not self._home:
            raise RuntimeError("reset() must be called before go_home")
        start = {a: self._q_target[a].copy() for a in self.ARMS}
        distance = max(float(np.max(np.abs(self._home[a] - start[a]))) for a in self.ARMS)
        count = max(1, int(np.ceil(distance / HOME_MAX_STEP_RAD)))
        steps = 0
        start_tick = self._elapsed_steps
        final: Observation | None = None
        for index in range(1, count + 1):
            alpha = index / count
            for a in self.ARMS:
                self._q_target[a] = (1.0 - alpha) * start[a] + alpha * self._home[a]
            result = self.step(RobotAction(self._hold_commands()))
            if not result.ok or result.observation is None:
                return ExecutionResult(
                    ok=False, steps_executed=steps, final_observation=final, error=result.error
                )
            steps = self._elapsed_steps - start_tick
            final = result.observation
            if result.terminated or result.truncated:
                if result.terminated and self._success_latched:
                    # Reaching home is what completed the task.
                    return ExecutionResult(ok=True, steps_executed=steps, final_observation=final)
                return ExecutionResult(
                    ok=False,
                    steps_executed=steps,
                    final_observation=final,
                    terminated=result.terminated,
                    truncated=result.truncated,
                    error=self._terminal_error(result.terminated, result.truncated),
                )
        errors: dict[str, float] = {}
        for _ in range(HOME_SETTLE_MAX_STEPS):
            assert final is not None
            errors = {
                a: float(np.max(np.abs(final.robot_state.joint_positions[a] - self._home[a])))
                for a in self.ARMS
            }
            if max(errors.values()) <= TRAJECTORY_TOLERANCE_RAD:
                break
            result = self.step(RobotAction(self._hold_commands()))
            if not result.ok or result.observation is None:
                return ExecutionResult(
                    ok=False, steps_executed=steps, final_observation=final, error=result.error
                )
            steps = self._elapsed_steps - start_tick
            final = result.observation
            if result.terminated or result.truncated:
                if result.terminated and self._success_latched:
                    return ExecutionResult(ok=True, steps_executed=steps, final_observation=final)
                return ExecutionResult(
                    ok=False,
                    steps_executed=steps,
                    final_observation=final,
                    terminated=result.terminated,
                    truncated=result.truncated,
                    error=self._terminal_error(result.terminated, result.truncated),
                )
        return ExecutionResult(
            ok=True,
            steps_executed=steps,
            final_observation=final,
            final_errors=errors,
        )

    # ------------------------------------------------------------------ planning hooks
    def arm_base_transform(self, arm: str) -> np.ndarray:
        """``world_from_arm_base`` for one arm (RoboDojo ``default_root_pos``/``rot``)."""
        robot = self.native_robot(arm)
        return pose_from_xyz_wxyz(robot.entity_origin_pose).as_matrix().copy()

    def get_planning_context(self) -> RobotPlanningContext:
        return RobotPlanningContext(
            embodiment=self.embodiment,
            model="arx_x5",
            joint_names={
                arm: tuple(str(name) for name in self.native_robot(arm).arm_joints_name)
                for arm in self.ARMS
            },
            base_transforms={arm: self.arm_base_transform(arm) for arm in self.ARMS},
            end_effector_links={arm: str(self.native_robot(arm).ee_link_name) for arm in self.ARMS},
        )

    def ik_request(self, target_pose: Pose, state: RobotState, arm: str) -> tuple[Pose, RobotState]:
        return target_pose, state

    def planning_scene_request(self, scene: PlanningScene, arm: str) -> PlanningScene:
        return scene

    def _joint_limits(self, arm: str) -> tuple[np.ndarray, np.ndarray]:
        """ARX X5 joint ranges; the simulator's own limits are a placeholder +-10 rad."""
        from cap_harness.robodojo.planning import X5_JOINT_LIMITS

        self.native_robot(arm)  # validates the arm name
        limits = np.asarray(X5_JOINT_LIMITS, dtype=np.float64)
        return limits[:, 0].copy(), limits[:, 1].copy()

    @property
    def action_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        lows, highs = zip(*(self._joint_limits(arm) for arm in self.ARMS), strict=True)
        return np.concatenate(lows), np.concatenate(highs)

    # ------------------------------------------------------------------ metadata (public)
    def get_task_metadata(self) -> Mapping[str, object]:
        record = dict(self.metadata.to_manifest_record())
        record.update(
            {
                "seed": self._seed,
                "eval_seed": self._eval_seed,
                "layout_id": self._layout_id,
                "language": self.get_task_context().language,
            }
        )
        env = self._env
        describe = getattr(env, "gen_detailed_instruction", None)
        if callable(describe):
            try:
                record["detailed_instruction"] = str(describe(0))
            except Exception:
                pass
        return MappingProxyType(record)

    def get_controller_metadata(self) -> Mapping[str, object]:
        lower, upper = self.action_bounds
        env = self._require_env()
        return MappingProxyType(
            {
                "action_dimension": int(lower.size),
                "action_lower_bounds": tuple(float(v) for v in lower),
                "action_upper_bounds": tuple(float(v) for v in upper),
                "arm_names": self.ARMS,
                "native_arm_names": MappingProxyType(
                    {arm: f"{ROBODOJO_NATIVE_ARMS[arm]}_arm" for arm in self.ARMS}
                ),
                "base_frame": self.BASE_FRAME,
                "camera_names": self.metadata.camera_names,
                "control_frequency_hz": self.control_frequency,
                "control_period_s": self.control_period_s,
                "controller": self.controller,
                "controllable_gripper_arms": self.ARMS,
                "gripper_semantics": {
                    "normalized": "0=closed, 1=open",
                    "rate_limit": "at most 20% of the stroke per control period",
                },
                "step_limit": int(env.step_lim),
                "supported_action_modes": ("joint_position",),
            }
        )


__all__ = ["BASE_FRAME", "EMBODIMENT", "RoboDojoAdapter", "pose_from_xyz_wxyz", "pose_to_xyz_wxyz"]
